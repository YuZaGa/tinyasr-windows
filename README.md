# TinyASR for Windows

A native Windows command-line build of [tinyasr](https://github.com/dkaraush/tinyasr) — the ~35 MB offline speech-to-text model. Pure Rust, one `.exe`, no Python and no WSL.

If you want to run TinyASR on Windows and can't use the Linux/macOS setup — or just don't want to set up WSL or Python — this is meant to be the straightforward alternative: unzip one exe and point it at a file or a folder. I built it for batch-transcribing recorded lectures into timestamped JSON / SRT / TXT for a note-taking pipeline, but any audio/video with speech works: meetings, interviews, podcasts, voice notes, screen recordings, downloaded talks — single files or whole folders.

> Unofficial Windows build of [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) (Apache-2.0). Not affiliated with or endorsed by the upstream project. Same engine and model files; this repo adds the Windows CLI, build and release setup. See [NOTICE](NOTICE).

## Download and run

Grab `tinyasr-windows-x64.zip` from the [latest release](../../releases/latest), unzip it, and run `tinyasr-windows.exe` from PowerShell:

```powershell
# one file
.\tinyasr-windows.exe transcribe "C:\Lectures\lecture.mp4" --lang en --out transcripts

# a whole folder (scanned recursively for audio/video files)
.\tinyasr-windows.exe transcribe "C:\Lectures\course" --lang hi --threads 8 --out transcripts
```

The first run downloads the model pack for the language (~30–38 MB) plus the VAD/paragraph models into `%USERPROFILE%\.cache\tinyasr\<revision>\`. Downloads go through `curl.exe` (built into Windows 10/11) from Hugging Face and are SHA-256 checked. With `--lang auto`, the language-ID model (`tinylid`, ~4 MB) is downloaded as well.

## What it does

- **Batch transcription** — pass files or folders; media files are collected recursively and processed one at a time.
- **Any speech audio/video** — recordings of meetings, interviews, podcasts, talks, voice memos, screen recordings, downloaded videos; MP4/M4A/AAC, WebM/MKV/Opus, MP3, WAV, FLAC, OGG/Vorbis and other formats.
- **Timestamped output** — `json` (segments + word timestamps), `srt`, `txt`. Pick formats with `--format`.
- **Self-contained** — decoding is built in and audio is resampled to 16 kHz mono in streaming mode so long recordings don't fill up RAM.
- **One language at a time — or auto-detect** — TinyASR recognises one language per file: `en`, `hi`, `es`, `ru`, `zh`, `ja`, … (37 model packs covering 94 language codes/variants including regional and script variants like `ar-EG`, `hi-Deva`, `zh-Hans`, `zh-Hant`; run `--list-languages`). Pass `--lang <code>` to choose it, or `--lang auto` to let the bundled `tinylid` model pick from the opening speech.
- **Same accuracy as upstream** — same model files, same beam default (4), same VAD; `--threads` does not change the text.

## Examples

```powershell
# English lecture, all three formats into an output folder
.\tinyasr-windows.exe transcribe "C:\Lectures\lecture-01.mp4" `
  --lang en --threads 8 --out transcripts

# Hinglish course folder, JSON only, with topic hotwords
.\tinyasr-windows.exe transcribe "C:\Lectures\course" `
  --lang hi --format json --out transcripts --hotwords "Load Balancer,Consistent Hashing"

# Detect the language automatically (downloads tinylid on first use)
.\tinyasr-windows.exe transcribe "C:\Lectures\course" --lang auto --out transcripts

# Force a specific model pack
.\tinyasr-windows.exe transcribe lecture.webm --lang hi --model hi-mr-ur

# See languages / packs
.\tinyasr-windows.exe --list-languages
```

## Options

| Option | Description |
|---|---|
| `-l, --lang <CODE>` | Language to recognise (required): `en`, `hi`, `es`, `ru`, `zh`, … or `auto` to detect it from the opening speech with `tinylid` (works per file; downloads `tinylid` on first use) |
| `-m, --model <PACK>` | Force a model pack (e.g. `en-ru-uk`, `hi-mr-ur`). Default: picked from `--lang` |
| `-t, --threads <N>` | CPU threads (default `8`; 8 was fastest on a 4P+4E hybrid laptop — 12 threads was slower) |
| `-b, --beam <N>` | Beam width (default `4`; `1` is greedy/faster) |
| `-f, --format <LIST>` | Output formats: `json,srt,txt` (default all three) |
| `-o, --out <DIR>` | Output directory (default: current directory) |
| `--model-dir <DIR>` | Model cache directory (default `~/.cache/tinyasr/<short-revision>`) |
| `--hotwords <LIST>` | Comma-separated phrases to bias decoding |
| `-q, --quiet` | Less progress output |
| `--list-languages` | List languages and model packs |
| `-h, --help` / `-V, --version` | Help / version |

## Output

For `lecture.mp4`, files are written to the `--out` directory as `lecture.json`, `lecture.srt`, `lecture.txt`.

`lecture.json`:

```json
{
  "file": "C:\\Lectures\\lecture.mp4",
  "language": "en",
  "model": "en-ru-uk",
  "duration": 928.043,
  "text": "This is the first sentence of the lecture. ...",
  "segments": [
    { "start": 0.72, "end": 2.68, "text": "This is the first sentence of the lecture." }
  ],
  "words": [
    { "text": "This", "start": 0.72, "end": 0.9, "join": false }
  ]
}
```

- `segments` are grouped by sentence / pause / length and used for SRT and TXT.
- `words` have start/end times in seconds and the model's `join` flag (true = no space before the word, used by scripts such as Khmer/Chinese).
- `duration` is the decoded audio duration in seconds.

## Performance

Measured on an Intel Core 5 210H (8 cores / 12 threads), Windows 11, `--threads 8 --beam 4`, including audio/video decode and resampling:

| Input | Audio | Time | Realtime factor |
|---|---:|---:|---:|
| English lecture, MP4 (AAC) | 15:28 | 21.5–22.3 s | 42–43× |
| Hinglish lecture, WebM (Opus) | 6:15 | 7.8–8.8 s | 43–48× |
| Same Hinglish audio in WSL `tinyasr --threads 8` (transcribe only, after ffmpeg extract) | 6:15 | 9.3 s | ~40× |

Model files are cached after the first download; a 3-hour lecture is roughly 4–5 minutes of CPU on this machine. Keep one transcription running at a time — running several in parallel splits the same cores and will not finish the batch faster.

## Build from source

Requirements: Windows 10/11 x64, Rust stable (edition 2024), MSVC Build Tools (`cargo` on Windows). Rust is the only build dependency — there are no C libraries to install.

```powershell
git clone <your-fork-url> tinyasr-windows
cd tinyasr-windows
cargo build --release -p tinyasr-windows
.\target\release\tinyasr-windows.exe --version
```

Optional per-machine tuning: set `RUSTFLAGS="-C target-cpu=native"` before building to let the compiler use this CPU's instruction set (benchmark locally before assuming it helps).

Release builds in CI are produced by [`.github/workflows/windows.yml`](.github/workflows/windows.yml): push a tag like `v0.1.0` and the workflow builds, smoke-tests, zips the exe with README/LICENSE/NOTICE, writes `SHA256SUMS.txt`, and attaches both to the GitHub Release.

## How it is put together

- `src/` — the upstream TinyASR Rust library (unchanged engine; see [upstream README](https://github.com/dkaraush/tinyasr)).
- `cli/` — the Windows command-line front end:
  - `cli/src/audio.rs` — Symphonia 0.6 decoding (plus the pure-Rust `symphonia-opus` decoder for WebM/Opus) and a streaming polyphase windowed-sinc resampler to 16 kHz mono. No ffmpeg, no C.
  - `cli/src/output.rs` — segment builder and JSON/SRT/TXT writers.
  - `cli/src/main.rs` — argument parsing, model pack resolution, cache/download/checksum, batch loop.
  - `cli/models.json` — model pack manifest (language → pack mapping, SHA-256 of downloads), taken from the upstream Hugging Face repository revision.
- `Cargo.toml` — adds a workspace member for `cli/` and turns on fat LTO for release builds.

## Limitations

- Windows x64 only for the prebuilt binary (the CLI is plain Rust and should build on other platforms, but only Windows is tested/packaged).
- One language per file. `--lang auto` detects it from the opening speech with `tinylid` (about a second of extra work per file), so mixed-language folders work; however heavily code-switched audio (e.g. Hinglish) may still be detected as English — pass `--lang hi` explicitly if that happens.
- TinyASR recognises speech; it does not do speaker diarization (no "who said what" labels) or non-speech audio. For technical lectures, keep the slides in the loop alongside the transcript.
- Model downloads need network access on first use. Set `HF_ENDPOINT` to use a Hugging Face mirror.
- 64-bit x86 CPU with AVX2 recommended for the full SIMD kernels; older CPUs fall back to safer kernels automatically (the engine dispatches at runtime).

## Credits and license

- [tinyasr](https://github.com/dkaraush/tinyasr) by dkaraush and contributors — Apache-2.0. All recognition engine code in `src/` is upstream's.
- Model files from [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (Apache-2.0). Models were trained primarily on YODAS v3 (CC BY 3.0); voice activity detection uses Silero VAD (MIT).
- Audio decoding: [Symphonia](https://github.com/pdeljanov/Symphonia) and [symphonia-opus](https://crates.io/crates/symphonia-opus) (MPL-2.0). CLI dependencies: `flate2`, `serde`, `serde_json`, `sha2`.

This repository is licensed under the Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
