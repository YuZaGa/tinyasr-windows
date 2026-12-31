//! Pure-Rust audio decoding (Symphonia + pure-Rust Opus) and streaming
//! resampling to 16 kHz mono f32 for TinyASR.

use std::fs::File;
use std::path::Path;

use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::common::Tier;
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::formats::probe::Hint;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia_opus::OpusDecoder;

pub const TARGET_RATE: u32 = tinyasr::SAMPLE_RATE; // 16000

/// Decode an audio/video file to 16 kHz mono f32, streaming chunks to `feed`.
/// Returns the duration of the produced 16 kHz audio in seconds.
pub fn decode_file_to_16k<F: FnMut(&[f32])>(path: &Path, mut feed: F) -> Result<f64, String> {
    decode_inner(path, None, &mut feed)
}

/// Decode only the first `seconds` of an audio/video file to 16 kHz mono f32.
/// Used for spoken-language detection (tinylid only needs the opening speech).
pub fn decode_prefix_to_16k(path: &Path, seconds: f64) -> Result<Vec<f32>, String> {
    let limit = (seconds.max(0.1) * TARGET_RATE as f64) as usize;
    let mut out: Vec<f32> = Vec::with_capacity(limit + 8192);
    decode_inner(path, Some(limit), &mut |chunk: &[f32]| {
        out.extend_from_slice(chunk)
    })?;
    out.truncate(limit);
    Ok(out)
}

fn decode_inner<F: FnMut(&[f32])>(
    path: &Path,
    limit: Option<usize>,
    feed: &mut F,
) -> Result<f64, String> {
    let file = File::open(path).map_err(|e| format!("cannot open file: {e}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| format!("unsupported or unreadable media: {e}"))?;

    let mut codecs = CodecRegistry::new();
    symphonia::default::register_enabled_codecs(&mut codecs);
    codecs.register_audio_decoder_at_tier::<OpusDecoder>(Tier::Fallback);
    let dec_opts = AudioDecoderOptions::default();

    let mut chosen: Option<(u32, Box<dyn AudioDecoder>)> = None;
    for track in format.tracks() {
        if let Some(params) = track.codec_params.as_ref().and_then(|c| c.audio()) {
            if let Ok(dec) = codecs.make_audio_decoder(params, &dec_opts) {
                chosen = Some((track.id, dec));
                break;
            }
        }
    }
    let (track_id, mut decoder) =
        chosen.ok_or_else(|| "no decodable audio track found".to_string())?;

    let mut interleaved: Vec<f32> = Vec::new();
    let mut mono: Vec<f32> = Vec::new();
    let mut resampler: Option<PolyResampler> = None;
    let mut produced: u64 = 0;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymError::ResetRequired) => continue,
            Err(SymError::IoError(_)) => break,
            Err(e) => return Err(format!("read error: {e}")),
        };
        if packet.track_id != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymError::IoError(_)) | Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(format!("decode error: {e}")),
        };

        let spec = decoded.spec();
        let rate = spec.rate();
        let channels = spec.channels().count().max(1);

        interleaved.clear();
        decoded.copy_to_vec_interleaved(&mut interleaved);

        let frames = interleaved.len() / channels;
        if frames == 0 {
            continue;
        }

        mono.clear();
        mono.reserve(frames);
        if channels == 1 {
            mono.extend_from_slice(&interleaved[..frames]);
        } else {
            let inv = 1.0 / channels as f32;
            for f in 0..frames {
                let base = f * channels;
                let mut s = 0.0f32;
                for c in 0..channels {
                    s += interleaved[base + c];
                }
                mono.push(s * inv);
            }
        }

        if rate == TARGET_RATE {
            produced += mono.len() as u64;
            feed(&mono);
        } else {
            if resampler.is_none() {
                resampler = Some(PolyResampler::new(rate, TARGET_RATE));
            }
            let rs = resampler.as_mut().unwrap();
            rs.push(&mono, &mut *feed);
            produced = rs.total_out;
        }
        if let Some(lim) = limit {
            if produced as usize >= lim {
                break;
            }
        }
    }

    if limit.is_none() {
        if let Some(rs) = resampler.as_mut() {
            rs.finish(&mut *feed);
            produced = rs.total_out;
        }
    }

    Ok(produced as f64 / TARGET_RATE as f64)
}

/// Streaming polyphase windowed-sinc resampler (mono f32).
struct PolyResampler {
    up: usize,
    down: usize,
    half: usize, // H: taps = 2H+1
    taps: usize,
    coeffs: Vec<f32>, // up * taps, normalized per phase
    buf: Vec<f32>,
    buf_start: usize,
    next_k: u64,
    total_in: usize,
    total_out: u64,
}

impl PolyResampler {
    fn new(sr_in: u32, sr_out: u32) -> Self {
        let g = gcd(sr_in as u64, sr_out as u64) as usize;
        let up = (sr_out / g as u32) as usize;
        let down = (sr_in / g as u32) as usize;
        let half = 12usize;
        let taps = 2 * half + 1;

        // Ideal lowpass cutoff (cycles/input-sample), slightly below Nyquist of the lower rate.
        let ratio = sr_out as f32 / sr_in as f32;
        let fc = 0.5 * ratio.min(1.0) * 0.92;

        let mut coeffs = vec![0.0f32; up * taps];
        for p in 0..up {
            let frac = p as f32 / up as f32;
            let row = &mut coeffs[p * taps..(p + 1) * taps];
            let mut sum = 0.0f32;
            for (t, c) in row.iter_mut().enumerate() {
                let j = t as isize - half as isize;
                let d = j as f32 - frac;
                let win = if d.abs() < half as f32 {
                    0.5 * (1.0 + (std::f32::consts::PI * d / half as f32).cos())
                } else {
                    0.0
                };
                let x = 2.0 * fc * d;
                let sinc = if x.abs() < 1e-6 {
                    1.0
                } else {
                    let px = std::f32::consts::PI * x;
                    px.sin() / px
                };
                let v = 2.0 * fc * sinc * win;
                *c = v;
                sum += v;
            }
            if sum.abs() > 1e-9 {
                for c in row.iter_mut() {
                    *c /= sum;
                }
            }
        }

        PolyResampler {
            up,
            down,
            half,
            taps,
            coeffs,
            buf: Vec::new(),
            buf_start: 0,
            next_k: 0,
            total_in: 0,
            total_out: 0,
        }
    }

    fn push<F: FnMut(&[f32])>(&mut self, samples: &[f32], feed: &mut F) {
        self.buf.extend_from_slice(samples);
        self.total_in += samples.len();
        self.produce(false, feed);
    }

    fn finish<F: FnMut(&[f32])>(&mut self, feed: &mut F) {
        self.produce(true, feed);
    }

    fn produce<F: FnMut(&[f32])>(&mut self, flush: bool, feed: &mut F) {
        let half = self.half;
        let taps = self.taps;
        let up = self.up as u64;
        let down = self.down as u64;
        let mut out: Vec<f32> = Vec::new();

        loop {
            let pos_num = self.next_k * down;
            let p_int = (pos_num / up) as usize;
            if p_int >= self.total_in {
                break;
            }
            let need_last = p_int + half;
            if need_last >= self.total_in && !flush {
                break;
            }
            let phase = (pos_num % up) as usize;
            let row = &self.coeffs[phase * taps..(phase + 1) * taps];
            let base = self.buf_start as isize;
            let mut acc = 0.0f32;
            for (t, &c) in row.iter().enumerate() {
                let gi = p_int as isize + t as isize - half as isize;
                if gi < 0 {
                    continue;
                }
                let bi = gi - base;
                if bi >= 0 && (bi as usize) < self.buf.len() {
                    acc += c * self.buf[bi as usize];
                }
            }
            out.push(acc);
            self.next_k += 1;
            self.total_out += 1;
        }

        // Drop input samples no longer needed by any future output.
        let next_p = (self.next_k * down / up) as usize;
        let keep_from = next_p.saturating_sub(half);
        if keep_from > self.buf_start {
            let drop_n = (keep_from - self.buf_start).min(self.buf.len());
            self.buf.drain(..drop_n);
            self.buf_start += drop_n;
        }

        if !out.is_empty() {
            feed(&out);
        }
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}
