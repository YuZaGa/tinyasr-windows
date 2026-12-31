//! tinyasr-windows - batch-transcribe lectures and videos to timestamped JSON, SRT, or TXT.

mod audio;
mod output;

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use flate2::read::GzDecoder;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use tinyasr::{Models, Transcription};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const MANIFEST_JSON: &str = include_str!("../models.json");

const MEDIA_EXTS: &[&str] = &[
    "mp4", "mkv", "webm", "mov", "m4v", "avi", "wmv", "flv", "mpg", "mpeg", "ts", "m2ts", "3gp",
    "mp3", "m4a", "m4b", "wav", "flac", "ogg", "oga", "opus", "aac", "aiff", "aif", "wma", "amr",
    "caf",
];

#[derive(Deserialize)]
struct Manifest {
    repository: String,
    revision: String,
    files: BTreeMap<String, FileInfo>,
}

#[derive(Deserialize)]
struct FileInfo {
    #[serde(default)]
    languages: Vec<String>,
    #[allow(dead_code)]
    size: u64,
    sha256: String,
}

struct Args {
    inputs: Vec<PathBuf>,
    lang: Option<String>,
    model: Option<String>,
    threads: usize,
    beam: usize,
    formats: Vec<String>,
    out: Option<PathBuf>,
    model_dir: Option<PathBuf>,
    hotwords: Option<String>,
    quiet: bool,
    list_languages: bool,
}

fn usage() -> String {
    format!(
        "tinyasr-windows {VERSION}
TinyASR for Windows - batch-transcribe lectures and videos to timestamped JSON, SRT, or TXT.

USAGE:
  tinyasr-windows transcribe <INPUT>... --lang <CODE> [OPTIONS]

INPUT:
  One or more audio/video files, or folders (scanned recursively for media files).

OPTIONS:
  -l, --lang <CODE>       Language to recognise, e.g. en, hi, es, ru, zh, or \"auto\" to detect it from the opening speech (required)
  -m, --model <PACK>      Force a model pack (e.g. en-ru-uk, hi-mr-ur). Default: picked from --lang
  -t, --threads <N>       CPU threads (default: 8)
  -b, --beam <N>          Beam width; higher is slower and more accurate (default: 4)
  -f, --format <LIST>     Output formats: json,srt,txt (default: json,srt,txt)
  -o, --out <DIR>         Output directory (default: current directory)
      --model-dir <DIR>   Model cache directory (default: ~/.cache/tinyasr/<revision>)
      --hotwords <LIST>   Comma-separated phrases to bias decoding
  -q, --quiet             Less progress output
      --list-languages    List languages and model packs, then exit
  -h, --help              Show this help
  -V, --version           Show version
"
    )
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

#[derive(Clone)]
enum LangMode {
    Fixed(String),
    Auto,
}

fn run() -> Result<ExitCode, String> {
    let args = parse_args()?;
    let manifest: Manifest =
        serde_json::from_str(MANIFEST_JSON).map_err(|e| format!("internal manifest error: {e}"))?;

    if args.list_languages {
        print_languages(&manifest);
        return Ok(ExitCode::SUCCESS);
    }

    let raw_lang = args
        .lang
        .as_deref()
        .ok_or_else(|| "missing --lang <CODE> or --lang auto (try --list-languages)".to_string())?;
    let mode = if raw_lang.trim().eq_ignore_ascii_case("auto") {
        LangMode::Auto
    } else {
        let l = normalize_lang(raw_lang);
        if l.is_empty() {
            return Err("--lang is empty".to_string());
        }
        LangMode::Fixed(l)
    };

    let forced_pack: Option<(String, &FileInfo)> = match &args.model {
        Some(_) => Some(resolve_pack(&manifest, "en", args.model.as_deref())?),
        None => None,
    };

    let fixed_pack: Option<(String, &FileInfo)> = match &mode {
        LangMode::Fixed(lang) => Some(match &forced_pack {
            Some((pf, pi)) => (pf.clone(), *pi),
            None => resolve_pack(&manifest, lang, None)?,
        }),
        LangMode::Auto => None,
    };

    let files = collect_files(&args.inputs)?;
    if files.is_empty() {
        return Err("no media files found in the given inputs".to_string());
    }

    let cache_dir = match &args.model_dir {
        Some(d) => d.clone(),
        None => {
            // Match the cache layout used by tinyasr-kit (short revision) so
            // already-downloaded model files are reused.
            let rev = &manifest.revision[..manifest.revision.len().min(12)];
            default_cache_base().join(rev)
        }
    };

    let vad_info = manifest
        .files
        .get("silero_vad.onnx")
        .ok_or_else(|| "manifest missing silero_vad.onnx".to_string())?;
    let vad_path = ensure_file(
        "silero_vad.onnx",
        &cache_dir,
        &manifest,
        vad_info,
        args.quiet,
    )?;

    let para_path = match manifest.files.get("tinypar.tpar") {
        Some(info) => match ensure_file("tinypar.tpar", &cache_dir, &manifest, info, args.quiet) {
            Ok(p) => Some(p),
            Err(e) => {
                if !args.quiet {
                    eprintln!("warning: paragraph model unavailable ({e}); continuing without it");
                }
                None
            }
        },
        None => None,
    };

    let out_dir = args.out.clone().unwrap_or_else(|| PathBuf::from("."));
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("cannot create output directory {}: {e}", out_dir.display()))?;

    let auto_candidates: Vec<String> = match &mode {
        LangMode::Auto => match &forced_pack {
            Some((_, pi)) => canonical_languages(&pi.languages),
            None => manifest_candidates(&manifest),
        },
        LangMode::Fixed(_) => Vec::new(),
    };

    let mut loaded: BTreeMap<String, Models> = BTreeMap::new();
    let mut lid_model: Option<tinyasr::lid::Model> = None;

    match &mode {
        LangMode::Fixed(lang) => {
            let (pf, pi) = fixed_pack.as_ref().unwrap();
            let m = load_models(
                pf,
                pi,
                &manifest,
                &cache_dir,
                &vad_path,
                para_path.as_deref(),
                args.threads,
                args.quiet,
            )?;
            loaded.insert(pf.clone(), m);
            if !args.quiet {
                eprintln!(
                    "tinyasr-windows v{VERSION} | model: {pf} | lang: {lang} | threads: {} | beam: {} | files: {}",
                    args.threads,
                    args.beam,
                    files.len()
                );
            }
        }
        LangMode::Auto => {
            let l = load_lid(&manifest, &cache_dir, &vad_path, args.threads, args.quiet)?;
            lid_model = Some(l);
            if !args.quiet {
                eprintln!(
                    "tinyasr-windows v{VERSION} | lang: auto (tinylid) | model: {} | threads: {} | beam: {} | files: {}",
                    forced_pack
                        .as_ref()
                        .map(|(p, _)| p.as_str())
                        .unwrap_or("auto"),
                    args.threads,
                    args.beam,
                    files.len()
                );
            }
        }
    }

    let started = Instant::now();
    let mut ok = 0usize;
    let mut failed = 0usize;
    for (i, file) in files.iter().enumerate() {
        let result: Result<(), String> = (|| {
            let (lang, pack_file) = match &mode {
                LangMode::Fixed(lang) => (lang.clone(), fixed_pack.as_ref().unwrap().0.clone()),
                LangMode::Auto => {
                    let lid = lid_model.as_ref().unwrap();
                    let prefix = audio::decode_prefix_to_16k(file, 60.0)?;
                    let cand_refs: Vec<&str> = auto_candidates.iter().map(|s| s.as_str()).collect();
                    let (det, p) = lid.detect(&prefix, &cand_refs).ok_or_else(|| {
                        "could not detect spoken language (no speech found?); pass --lang manually"
                            .to_string()
                    })?;
                    if !args.quiet {
                        eprintln!(
                            "[{}/{}] {} | language detected: {det} (p={:.2})",
                            i + 1,
                            files.len(),
                            file.display(),
                            p
                        );
                        if p < 0.7 && forced_pack.is_none() {
                            eprintln!(
                                "      warning: low language-detection confidence ({p:.2}); for Hinglish or mixed audio, pass --lang explicitly"
                            );
                        }
                    }
                    let pack_file = match &forced_pack {
                        Some((pf, _)) => pf.clone(),
                        None => find_pack(&manifest, &det)
                            .map(|(n, _)| n.clone())
                            .ok_or_else(|| {
                                format!(
                                    "detected language '{det}' has no matching model pack (use --model)"
                                )
                            })?,
                    };
                    (det, pack_file)
                }
            };

            if !loaded.contains_key(&pack_file) {
                // keep only the active pack in memory when switching languages
                loaded.clear();
                let pi = manifest
                    .files
                    .get(&pack_file)
                    .ok_or_else(|| format!("unknown model pack: {pack_file}"))?;
                let m = load_models(
                    &pack_file,
                    pi,
                    &manifest,
                    &cache_dir,
                    &vad_path,
                    para_path.as_deref(),
                    args.threads,
                    args.quiet,
                )?;
                loaded.insert(pack_file.clone(), m);
            }

            if matches!(mode, LangMode::Fixed(_)) && !args.quiet {
                eprintln!("[{}/{}] {} ...", i + 1, files.len(), file.display());
            }

            let models = loaded.get(&pack_file).unwrap();
            let model_name = pack_file.trim_end_matches(".tzf");
            let ctx = Ctx {
                models,
                lang: &lang,
                model_name,
                beam: args.beam,
                formats: &args.formats,
                out_dir: &out_dir,
                hotwords: args.hotwords.as_deref(),
                quiet: args.quiet,
            };
            process_one(&ctx, file)
        })();
        match result {
            Ok(()) => ok += 1,
            Err(e) => {
                failed += 1;
                eprintln!("error: {}: {e}", file.display());
            }
        }
    }
    if !args.quiet {
        eprintln!(
            "finished: {ok}/{} files ok, {failed} failed, {:.1}s total",
            files.len(),
            started.elapsed().as_secs_f64()
        );
    }
    Ok(if failed > 0 {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    })
}

fn load_lid(
    manifest: &Manifest,
    cache_dir: &Path,
    vad_path: &Path,
    threads: usize,
    quiet: bool,
) -> Result<tinyasr::lid::Model, String> {
    let info = manifest
        .files
        .get("tinylid.bin")
        .ok_or_else(|| "manifest missing tinylid.bin".to_string())?;
    let path = ensure_file("tinylid.bin", cache_dir, manifest, info, quiet)?;
    let bytes = fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut model = tinyasr::lid::Model::from_bytes(&bytes)
        .map_err(|e| format!("failed to load tinylid model: {e}"))?;
    let vad_bytes = fs::read(vad_path).map_err(|e| format!("cannot read VAD model: {e}"))?;
    model
        .set_vad(&vad_bytes)
        .map_err(|e| format!("failed to bind VAD to tinylid: {e}"))?;
    model.set_threads(threads);
    Ok(model)
}

#[allow(clippy::too_many_arguments)]
fn load_models(
    pack_file: &str,
    pack_info: &FileInfo,
    manifest: &Manifest,
    cache_dir: &Path,
    vad_path: &Path,
    para_path: Option<&Path>,
    threads: usize,
    quiet: bool,
) -> Result<Models, String> {
    let asr_path = ensure_file(pack_file, cache_dir, manifest, pack_info, quiet)?;
    let mut models = Models::load_file(&asr_path, vad_path)
        .map_err(|e| format!("failed to load model {pack_file}: {e}"))?;
    if let Some(p) = para_path {
        if let Err(e) = models.set_para_file(Some(p)) {
            if !quiet {
                eprintln!("warning: paragraph model not loaded: {e}");
            }
        }
    }
    models.set_threads(threads);
    Ok(models)
}

/// One representative code per base language (drops script/dialect variants like
/// `hi-Deva`, `ar-EG`, `sr_latn` when the pack also lists the base language).
fn canonical_languages(languages: &[String]) -> Vec<String> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut out = Vec::new();
    for l in languages {
        let n = normalize_lang(l);
        if n.is_empty() {
            continue;
        }
        let base = n.split('-').next().unwrap_or(&n).to_string();
        if seen.insert(base) {
            out.push(l.clone());
        }
    }
    out
}

fn manifest_candidates(manifest: &Manifest) -> Vec<String> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut out = Vec::new();
    for info in manifest.files.values() {
        for l in &info.languages {
            let n = normalize_lang(l);
            if n.is_empty() {
                continue;
            }
            let base = n.split('-').next().unwrap_or(&n).to_string();
            if seen.insert(base) {
                out.push(l.clone());
            }
        }
    }
    out
}

struct Ctx<'a> {
    models: &'a Models,
    lang: &'a str,
    model_name: &'a str,
    beam: usize,
    formats: &'a [String],
    out_dir: &'a Path,
    hotwords: Option<&'a str>,
    quiet: bool,
}

fn process_one(ctx: &Ctx, path: &Path) -> Result<(), String> {
    let t0 = Instant::now();

    let mut tr = Transcription::new(ctx.models, ctx.lang, ctx.beam).map_err(|e| e)?;
    if let Some(hw) = ctx.hotwords {
        let phrases: Vec<&str> = hw
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if !phrases.is_empty() {
            tr.set_context_phrases(&phrases, tinyasr::DEFAULT_CONTEXT_SCORE);
        }
    }

    let mut words: Vec<tinyasr::Word> = Vec::new();
    let duration = audio::decode_file_to_16k(path, |chunk| {
        tr.push(chunk);
        while let Some(piece) = tr.next() {
            words.extend(piece);
        }
    })?;
    tr.finish();
    while let Some(piece) = tr.next() {
        words.extend(piece);
    }
    let elapsed = t0.elapsed().as_secs_f64();

    let segments = output::build_segments(&words);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "invalid input file name".to_string())?;
    let mut written: Vec<String> = Vec::new();

    for fmt in ctx.formats {
        let (ext, content) = match fmt.as_str() {
            "json" => (
                "json",
                output::build_json(path, ctx.lang, ctx.model_name, duration, &words, &segments),
            ),
            "srt" => ("srt", output::build_srt(&segments)),
            "txt" => ("txt", output::build_txt(&segments)),
            other => return Err(format!("unknown format: {other}")),
        };
        let out_path = ctx.out_dir.join(format!("{stem}.{ext}"));
        fs::write(&out_path, content)
            .map_err(|e| format!("cannot write {}: {e}", out_path.display()))?;
        written.push(out_path.file_name().unwrap().to_string_lossy().to_string());
    }

    if !ctx.quiet {
        let rt = if elapsed > 0.0 {
            duration / elapsed
        } else {
            0.0
        };
        eprintln!(
            "      done in {:.1}s ({:.1}x realtime) | {:.0}s audio | {} words | {}",
            elapsed,
            rt,
            duration,
            words.len(),
            written.join(", ")
        );
    }
    Ok(())
}

fn normalize_lang(s: &str) -> String {
    s.trim().to_ascii_lowercase().replace('_', "-")
}

fn find_pack<'a>(manifest: &'a Manifest, lang: &str) -> Option<(&'a String, &'a FileInfo)> {
    let is_pack = |name: &str| {
        name.ends_with(".tzf")
            && !matches!(name, "silero_vad.onnx" | "tinypar.tpar" | "tinylid.bin")
    };
    // exact match first
    for (name, info) in &manifest.files {
        if !is_pack(name) {
            continue;
        }
        if info.languages.iter().any(|l| normalize_lang(l) == lang) {
            return Some((name, info));
        }
    }
    // base-language match (e.g. "zh" -> zh-Hans, "no" -> no-Bokmål)
    let want_base = lang.split('-').next().unwrap_or(lang);
    for (name, info) in &manifest.files {
        if !is_pack(name) {
            continue;
        }
        if info
            .languages
            .iter()
            .any(|l| normalize_lang(l).split('-').next() == Some(want_base))
        {
            return Some((name, info));
        }
    }
    None
}

fn resolve_pack<'a>(
    manifest: &'a Manifest,
    lang: &str,
    model: Option<&str>,
) -> Result<(String, &'a FileInfo), String> {
    if let Some(m) = model {
        let trimmed = m.trim();
        let name = if trimmed.ends_with(".tzf") {
            trimmed.to_string()
        } else {
            format!("{trimmed}.tzf")
        };
        let info = manifest
            .files
            .get(&name)
            .ok_or_else(|| format!("unknown model pack: {name} (see --list-languages)"))?;
        if info.languages.is_empty() {
            return Err(format!("{name} is not a speech model pack"));
        }
        return Ok((name, info));
    }
    find_pack(manifest, lang)
        .map(|(n, i)| (n.clone(), i))
        .ok_or_else(|| format!("no model pack contains language '{lang}' (see --list-languages)"))
}

fn print_languages(manifest: &Manifest) {
    let mut langs: BTreeSet<String> = BTreeSet::new();
    for info in manifest.files.values() {
        for l in &info.languages {
            langs.insert(l.clone());
        }
    }
    println!("Installed/cached model packs are downloaded on first use.\n");
    let mut current_pack = "";
    for (name, info) in &manifest.files {
        if info.languages.is_empty() {
            continue;
        }
        if name != current_pack {
            if !current_pack.is_empty() {
                println!();
            }
            current_pack = name.as_str();
            print!("{:24} ", name.trim_end_matches(".tzf"));
        }
        print!("{} ", info.languages.join(", "));
    }
    println!("\n");
    println!(
        "Languages ({}): {}",
        langs.len(),
        langs.iter().cloned().collect::<Vec<_>>().join(", ")
    );
}

fn default_cache_base() -> PathBuf {
    if let Ok(x) = env::var("XDG_CACHE_HOME") {
        if !x.is_empty() {
            return PathBuf::from(x).join("tinyasr");
        }
    }
    let home = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".cache").join("tinyasr")
}

fn ensure_file(
    name: &str,
    cache_dir: &Path,
    manifest: &Manifest,
    info: &FileInfo,
    quiet: bool,
) -> Result<PathBuf, String> {
    let dest = cache_dir.join(name);
    if dest.is_file() {
        return Ok(dest);
    }
    fs::create_dir_all(cache_dir)
        .map_err(|e| format!("cannot create cache directory {}: {e}", cache_dir.display()))?;

    let endpoint = env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string());
    let url = format!(
        "{}/{}/resolve/{}/models/{}.gz",
        endpoint.trim_end_matches('/'),
        manifest.repository,
        manifest.revision,
        name
    );
    let tmp_gz = cache_dir.join(format!("{name}.gz.part"));
    let tmp_out = cache_dir.join(format!("{name}.part"));

    if !quiet {
        eprintln!(
            "downloading {name}.gz ({:.1} MB) from huggingface ...",
            info.size as f64 / 1_048_576.0
        );
    }

    // curl.exe ships with Windows 10/11; avoid pulling a TLS stack into the binary.
    let mut cmd = Command::new("curl");
    cmd.args(["-L", "--fail", "--show-error"]);
    if quiet {
        cmd.arg("--silent");
    }
    cmd.arg("-o").arg(&tmp_gz).arg(&url);
    let status = cmd.status().map_err(|e| {
        format!(
            "could not run curl to download {url}: {e}. Download it manually and gunzip it to {}",
            dest.display()
        )
    })?;
    if !status.success() {
        let _ = fs::remove_file(&tmp_gz);
        return Err(format!("download failed ({status}): {url}"));
    }

    // Verify the checksum of the downloaded .gz before touching the cache.
    let mut f = File::open(&tmp_gz).map_err(|e| format!("cannot open download: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("cannot read download: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    drop(f);
    let hex: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if !hex.eq_ignore_ascii_case(&info.sha256) {
        let _ = fs::remove_file(&tmp_gz);
        return Err(format!(
            "checksum mismatch for {name}.gz (got {hex}, expected {})",
            info.sha256
        ));
    }

    // Gunzip to a temporary file, then move into place.
    let gz = File::open(&tmp_gz).map_err(|e| format!("cannot open download: {e}"))?;
    let mut dec = GzDecoder::new(gz);
    let mut out =
        File::create(&tmp_out).map_err(|e| format!("cannot create {}: {e}", tmp_out.display()))?;
    let mut buf = [0u8; 65536];
    loop {
        let n = dec
            .read(&mut buf)
            .map_err(|e| format!("gunzip failed for {name}: {e}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])
            .map_err(|e| format!("cannot write {}: {e}", tmp_out.display()))?;
    }
    out.flush().ok();
    drop(out);
    let _ = fs::remove_file(&tmp_gz);
    if dest.exists() {
        let _ = fs::remove_file(&dest);
    }
    fs::rename(&tmp_out, &dest)
        .map_err(|e| format!("cannot move {} into place: {e}", tmp_out.display()))?;
    Ok(dest)
}

fn is_media_ext(ext: &str) -> bool {
    MEDIA_EXTS.contains(&ext)
}

fn walk_dir(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let rd =
        fs::read_dir(dir).map_err(|e| format!("cannot read directory {}: {e}", dir.display()))?;
    for ent in rd {
        let ent = ent.map_err(|e| e.to_string())?;
        let p = ent.path();
        if p.is_dir() {
            walk_dir(&p, out)?;
        } else if p.is_file() {
            if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                if is_media_ext(&ext.to_ascii_lowercase()) {
                    out.push(p);
                }
            }
        }
    }
    Ok(())
}

fn collect_files(inputs: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    for p in inputs {
        if p.is_file() {
            files.push(p.clone());
        } else if p.is_dir() {
            walk_dir(p, &mut files)?;
        } else {
            return Err(format!("input not found: {}", p.display()));
        }
    }
    files.sort();
    files.dedup();
    Ok(files)
}

fn parse_args() -> Result<Args, String> {
    let raw: Vec<String> = env::args().skip(1).collect();
    let mut argv: Vec<String> = Vec::new();
    for a in raw {
        if a.starts_with("--") && a.contains('=') {
            if let Some((k, v)) = a.split_once('=') {
                argv.push(k.to_string());
                argv.push(v.to_string());
                continue;
            }
        }
        argv.push(a);
    }

    let mut out = Args {
        inputs: Vec::new(),
        lang: None,
        model: None,
        threads: 8,
        beam: 4,
        formats: vec!["json".into(), "srt".into(), "txt".into()],
        out: None,
        model_dir: None,
        hotwords: None,
        quiet: false,
        list_languages: false,
    };

    let mut i = 0usize;
    let mut positional_only = false;
    let mut saw_transcribe = false;
    while i < argv.len() {
        let a = argv[i].clone();
        if positional_only {
            out.inputs.push(PathBuf::from(a));
            i += 1;
            continue;
        }
        let next_val = |i: &mut usize, flag: &str| -> Result<String, String> {
            *i += 1;
            argv.get(*i)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match a.as_str() {
            "--" => {
                positional_only = true;
                i += 1;
            }
            "transcribe"
                if !saw_transcribe
                    && out.inputs.is_empty()
                    && out.lang.is_none()
                    && out.model.is_none() =>
            {
                saw_transcribe = true;
                i += 1;
            }
            "-h" | "--help" => {
                print!("{}", usage());
                std::process::exit(0);
            }
            "-V" | "--version" => {
                println!(
                    "tinyasr-windows {VERSION} (tinyasr engine API v{})",
                    tinyasr::version()
                );
                std::process::exit(0);
            }
            "--list-languages" => {
                out.list_languages = true;
                i += 1;
            }
            "-l" | "--lang" => {
                out.lang = Some(next_val(&mut i, &a)?);
                i += 1;
            }
            "-m" | "--model" => {
                out.model = Some(next_val(&mut i, &a)?);
                i += 1;
            }
            "-t" | "--threads" => {
                let v = next_val(&mut i, &a)?;
                let n: usize = v.parse().map_err(|_| format!("invalid --threads: {v}"))?;
                if n == 0 || n > 256 {
                    return Err(format!("--threads must be 1..=256 (got {n})"));
                }
                out.threads = n;
                i += 1;
            }
            "-b" | "--beam" => {
                let v = next_val(&mut i, &a)?;
                let n: usize = v.parse().map_err(|_| format!("invalid --beam: {v}"))?;
                if n == 0 {
                    return Err("--beam must be >= 1".to_string());
                }
                out.beam = n;
                i += 1;
            }
            "-f" | "--format" => {
                let v = next_val(&mut i, &a)?;
                let mut fmts = Vec::new();
                for part in v.split(',') {
                    let f = part.trim().to_ascii_lowercase();
                    if f.is_empty() {
                        continue;
                    }
                    if !matches!(f.as_str(), "json" | "srt" | "txt") {
                        return Err(format!("unknown format '{f}' (use json,srt,txt)"));
                    }
                    if !fmts.contains(&f) {
                        fmts.push(f);
                    }
                }
                if fmts.is_empty() {
                    return Err("--format is empty".to_string());
                }
                out.formats = fmts;
                i += 1;
            }
            "-o" | "--out" => {
                out.out = Some(PathBuf::from(next_val(&mut i, &a)?));
                i += 1;
            }
            "--model-dir" => {
                out.model_dir = Some(PathBuf::from(next_val(&mut i, &a)?));
                i += 1;
            }
            "--hotwords" => {
                out.hotwords = Some(next_val(&mut i, &a)?);
                i += 1;
            }
            "-q" | "--quiet" => {
                out.quiet = true;
                i += 1;
            }
            s if s.starts_with('-') && s != "-" => {
                return Err(format!("unknown option: {s} (try --help)"));
            }
            _ => {
                out.inputs.push(PathBuf::from(a));
                i += 1;
            }
        }
    }

    if !out.list_languages && out.inputs.is_empty() {
        return Err("no input files or folders given (try --help)".to_string());
    }
    Ok(out)
}
