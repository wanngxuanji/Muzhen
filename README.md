<div align="center">

<img src="src/muzhen/ui/assets/muzhen_icon.png" alt="Muzhen icon" width="80" height="80">

# Muzhen (`幕帧`)

Windows desktop application for extracting hardcoded Chinese/CJK subtitles from video into `.ass`, `.srt`, `.vtt`, and `.txt`.

[![CI](https://github.com/wanngxuanji/Muzhen/actions/workflows/ci.yml/badge.svg)](https://github.com/wanngxuanji/Muzhen/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/wanngxuanji/Muzhen?color=2D8CEB)](https://github.com/wanngxuanji/Muzhen/releases)
[![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-1D1D1D)](#requirements)
[![License: MIT](https://img.shields.io/badge/license-MIT-10B981)](LICENSE)

![Muzhen workbench](docs/screenshots/muzhen-v2-workbench.png)

</div>

Muzhen runs local OCR (`ch_PP-OCRv5` ONNX via RapidOCR) on a user-selected subtitle region, aligns subtitle boundaries to video frame timestamps, and provides an inline review table before export. Everything runs locally on your machine with no external APIs or telemetry.

## Download

1. Download `Muzhen-v2.3.1-win64-portable.zip` from [GitHub Releases](https://github.com/wanngxuanji/Muzhen/releases).
2. Extract the archive to any writable folder and run `Muzhen.exe`.

On the first run of **Extract** or **Test Frame**, Muzhen downloads the `ch_PP-OCRv5` ONNX models once into `./models` next to `Muzhen.exe` (or `%LOCALAPPDATA%\Muzhen\models` if the application folder is read-only). Subsequent runs work offline.

## Requirements

| Component | Requirement |
| :--- | :--- |
| OS | Windows 10 or Windows 11 (64-bit) |
| RAM | 4 GB minimum (8 GB recommended) |
| GPU | Optional DirectX 12 GPU for DirectML acceleration; falls back to CPU automatically |
| Disk | ~1 GB free space (application bundle + ONNX models) |
| Containers | `.mp4`, `.mkv`, `.ts`, `.avi`, `.mov`, `.webm` |

## Workflow

1. Open a video file or drag and drop it onto the Program Monitor.
2. Drag the green rectangle over the hardcoded subtitle area, or load a saved ROI preset.
3. Optional: set `In` (`I`) and `Out` (`O`) trim points to skip openings and endings.
4. Click **Test Frame** to preview OCR output on the current frame and verify the ROI.
5. Click **Extract**. A chime plays when extraction finishes (can be muted or previewed in Settings).
6. Review flagged rows in the **Subtitles** table: click any row to seek the monitor, inspect the cropped ROI thumbnail, edit text inline, merge/split rows, or nudge start/end times by `±1` frame.
7. Choose one or more output formats (`.ass`, `.srt`, `.vtt`, `.txt`) and export.

## How Extraction Works

Muzhen uses a two-stage pipeline built on PyAV, OpenCV, and RapidOCR (`ch_PP-OCRv5`).

1. Stage 1 decodes the ROI and scans coarse frames using aspect-preserving 4D batching (`BORDER_REPLICATE` padding to avoid stretching short CJK lines). When mobile detection returns empty on frames with stationary stroke masks, a rescue pass verifies the gap (`Server` detector in `Precision` mode, secondary 128 px `Mobile` scale in `Turbo` mode). Detected transitions are refined against actual video PTS timestamps, supporting CFR, NTSC (`23.976` / `29.97` fps), and VFR streams.
2. Stage 2 samples interior and boundary frames of each span, merges same-line fragments, and selects text by multi-frame consensus. Rows with low confidence, suspicious symbols, or confusable ASCII adjacent to Hanzi are flagged in the review table.

| Mode | Detection | Recognition | Intended use |
| :--- | :--- | :--- | :--- |
| `Precision` | Mobile + Server rescue | Server (`ch_PP-OCRv5`) | Default; highest CJK accuracy and recall on 480p–1080p video |
| `Turbo` | Mobile + secondary-scale rescue | Mobile (`ch_PP-OCRv5`) | Faster and lighter on CPU-only systems |

## Desktop Interface

- Off-main-thread video and audio preview via PyAV and `QtMultimedia`, with click-to-seek subtitle rows, live playhead row tracking, Find & Replace, and multi-step Undo/Redo.
- Windows 11 `Mica`, `Mica Alt`, `Acrylic`, and `Solid Dark` window backdrops selectable in Settings, native Snap Layouts on the custom titlebar, and automatic solid fallback on Windows 10 or remote sessions.
- UI and QA flag reasons localized in English, Tiếng Việt, and 中文 (简体) with system-locale auto-detection.
- Optional local Discord Rich Presence (with toggles to disable it or hide file names and GitHub links), completion chime with in-app preview, and GitHub Releases update checking.

## Storage & Environment Variables

| Path / Variable | Purpose |
| :--- | :--- |
| `%LOCALAPPDATA%\Muzhen\settings.json` | Persisted UI settings, window layout, export formats, and preferences |
| `%LOCALAPPDATA%\Muzhen\presets.json` | Saved ROI presets |
| `%LOCALAPPDATA%\Muzhen\crash.log` | Startup traceback log if initialization fails |
| `MUZHEN_DATA_DIR` | Override the directory used for settings, presets, and logs |
| `MUZHEN_MODELS_DIR` | Override the directory used for downloaded ONNX models |

## Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Space` / `M` | Play or pause preview / mute or unmute preview audio |
| `←` / `→` (or `,` / `.`) | Step `±1` frame (`Shift`: `±1s`, `Ctrl`: `±5s`) |
| `Home` / `End` | Seek to start or end of video |
| `I` / `O` | Set trim `In` or `Out` at playhead |
| `Alt+S` / `Alt+E` | Jump video to selected cue Start or End |
| `Ctrl+[` / `Ctrl+]` | Snap selected cue Start or End to current frame |
| `Ctrl+D` | Mark selected row as reviewed |
| `Ctrl+M` / `Ctrl+K` / `Delete` | Merge / split / delete selected subtitle rows |
| `Ctrl+F` / `Ctrl+H` / `Esc` | Open Find / Replace / close Find bar |
| `Ctrl+Z` / `Ctrl+Y` (`Ctrl+Shift+Z`) | Undo / Redo |

## Building from Source

Requires Python 3.11+ on Windows x64.

```powershell
git clone https://github.com/wanngxuanji/Muzhen.git
cd Muzhen
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,build]"
```

Run the application:

```powershell
.venv\Scripts\python -m muzhen
```

Run the test suite:

```powershell
$env:QT_QPA_PLATFORM='offscreen'
.venv\Scripts\pytest -q -W error
```

Build the portable Windows bundle (`dist/Muzhen/` and `release/Muzhen-v<version>-win64-portable.zip`) and run the frozen `--smoke-test`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_release.ps1
```

See [CHANGELOG.md](CHANGELOG.md) for version history and [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines.

## License

[MIT](LICENSE)
