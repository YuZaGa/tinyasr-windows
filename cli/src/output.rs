//! Output writers: timestamped JSON, SRT and TXT.

use std::path::Path;

use serde_json::json;
use tinyasr::Word;

pub struct Segment {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

fn round3(x: f32) -> f64 {
    ((x as f64) * 1000.0).round() / 1000.0
}

/// Join words into text, honoring TinyASR's `join` flag (no space before the word).
pub fn join_words<'a, I: IntoIterator<Item = &'a Word>>(words: I) -> String {
    let mut out = String::new();
    let mut first = true;
    for w in words {
        let t = w.text.trim();
        if t.is_empty() {
            continue;
        }
        if first {
            out.push_str(t);
            first = false;
        } else if w.join {
            out.push_str(t);
        } else {
            out.push(' ');
            out.push_str(t);
        }
    }
    out
}

fn ends_sentence(text: &str) -> bool {
    let t = text
        .trim_end()
        .trim_end_matches(['"', '\'', '”', '’', ')', ']', '}', '»']);
    if t.ends_with("...") || t.ends_with('…') {
        return true;
    }
    matches!(
        t.chars().last(),
        Some('.' | '!' | '?' | '।' | '॥' | '。' | '？' | '！' | '؟' | '۔')
    )
}

/// Group words into subtitle-friendly segments (sentence / pause / length / duration driven).
pub fn build_segments(words: &[Word]) -> Vec<Segment> {
    let mut segs: Vec<Segment> = Vec::new();
    let mut cur: Vec<&Word> = Vec::new();
    let mut cur_start: f32 = 0.0;
    let mut cur_chars: usize = 0;

    for (i, w) in words.iter().enumerate() {
        if cur.is_empty() {
            cur_start = w.start.max(0.0);
            cur_chars = 0;
        }
        cur.push(w);
        cur_chars += w.text.trim().chars().count() + 1;

        let next = words.get(i + 1);
        let dur = (w.end - cur_start).max(0.0);
        let break_now = match next {
            None => true,
            Some(n) => {
                let gap = n.start - w.end;
                let sentence = ends_sentence(&w.text);
                (sentence && (dur >= 1.2 || cur_chars >= 24))
                    || gap > 1.2
                    || dur > 7.5
                    || cur_chars > 84
            }
        };

        if break_now {
            let text = join_words(cur.iter().copied()).trim().to_string();
            if !text.is_empty() {
                let end = w.end.max(cur_start);
                segs.push(Segment {
                    start: cur_start,
                    end,
                    text,
                });
            }
            cur.clear();
        }
    }
    segs
}

pub fn full_text(segments: &[Segment]) -> String {
    segments
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn build_json(
    input: &Path,
    lang: &str,
    model: &str,
    duration: f64,
    words: &[Word],
    segments: &[Segment],
) -> String {
    let words_json: Vec<_> = words
        .iter()
        .map(|w| {
            json!({
                "text": w.text,
                "start": round3(w.start),
                "end": round3(w.end),
                "join": w.join,
            })
        })
        .collect();
    let segs_json: Vec<_> = segments
        .iter()
        .map(|s| {
            json!({
                "start": round3(s.start),
                "end": round3(s.end),
                "text": s.text,
            })
        })
        .collect();
    let doc = json!({
        "file": input.display().to_string(),
        "language": lang,
        "model": model,
        "duration": (duration * 1000.0).round() / 1000.0,
        "text": full_text(segments),
        "segments": segs_json,
        "words": words_json,
    });
    serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "{}".to_string())
}

pub fn srt_time(t: f32) -> String {
    let ms = (t.max(0.0) as f64 * 1000.0).round() as u64;
    let h = ms / 3_600_000;
    let m = (ms % 3_600_000) / 60_000;
    let s = (ms % 60_000) / 1000;
    let milli = ms % 1000;
    format!("{h:02}:{m:02}:{s:02},{milli:03}")
}

pub fn build_srt(segments: &[Segment]) -> String {
    let mut out = String::new();
    let mut idx = 1usize;
    for s in segments {
        let start = s.start.max(0.0);
        let end = if s.end > start { s.end } else { start + 0.001 };
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            idx,
            srt_time(start),
            srt_time(end),
            s.text
        ));
        idx += 1;
    }
    out
}

pub fn build_txt(segments: &[Segment]) -> String {
    let mut out = String::new();
    let mut para = String::new();
    for s in segments {
        let t = s.text.trim();
        if t.is_empty() {
            continue;
        }
        if para.is_empty() {
            para.push_str(t);
        } else if para.chars().count() + t.chars().count() + 1 <= 480 {
            para.push(' ');
            para.push_str(t);
        } else {
            out.push_str(para.trim());
            out.push_str("\n\n");
            para.clear();
            para.push_str(t);
        }
    }
    if !para.is_empty() {
        out.push_str(para.trim());
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}
