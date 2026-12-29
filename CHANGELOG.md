# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.3.1] - 2026-12-29

### Added
- **Extraction Completion Chime (`sound_notify.py`)**: Synthesized three-note warm marimba completion chime played asynchronously via `PySide6.QtMultimedia.QAudioSink` when extraction finishes successfully, with a persistent Settings toggle and preview button (`EN`/`VI`/`ZH`).

### Fixed
- **High-Recall Stage 1 Aspect-Preserving 4D Detection (`ocr_engine.py`, `span_detector.py`)**: Replaced non-uniform vertical ROI stretching in `_detect_native_4d_batch()` (which distorted `512×77` 480p ROIs to `512×96` and caused `PP-OCRv5_mobile_det` to drop short 1–5 char cues) with uniform 1:1 aspect-preserving scaling (`_prepare_det_4d_roi`) + `cv2.BORDER_REPLICATE` multiple-of-32 padding, exact un-padded coordinate mapping, and a more sensitive Stage 1 threshold (`_DET_MOBILE_BOX_THRESH = 0.35`).
- **Stroke-Persistence Gap Rescue (`span_detector.py`, `ocr_engine.py`, `pipeline.py`)**: Added a lightweight stationary-stroke fallback during Stage 1 gaps (`fg_ratio >= 0.0025` & consecutive `mask_iou >= 0.40` scaled by `frame_h`) that verifies suspicious missed frames via `OcrEngine.detect_rescue_batch()` (Server Det 4D batch in `Precision` mode, secondary 128px Mobile Det in `Turbo` mode), lifting multi-episode Recall from `95.67%` to `100.00%` (`208/208` across 8 diverse 480p & 1080p episodes).
- **Stage 2 Boundary & Glare-Exit Hardening (`span_voter.py`)**: Guarded `clean_early_exit` with edge-vs-interior visual consistency checks (`_edge_samples_visually_consistent`) so short cues tucked at the start or end of a merged span are no longer swallowed, and prevented `empty_early_exit` from dropping glare-obscured short spans when clearer unprobed frames exist.

## [2.3.0] - 2026-12-22

### Added
- **Windows 11 Native Mica / Acrylic Backdrop (`win32_backdrop.py`, `UI-1`)**: Pure-`ctypes` `dwmapi.dll` integration applying `DWMWA_USE_IMMERSIVE_DARK_MODE`, `DWMWA_WINDOW_CORNER_PREFERENCE` (`DWMWCP_ROUND`), `DwmExtendFrameIntoClientArea`, and `DWMWA_SYSTEMBACKDROP_TYPE` (`Mica`, `Mica Alt`, `Acrylic`, `Solid Dark`) with automatic opaque fallback on Windows 10, disabled OS transparency, RDP, and headless offscreen mode.
- **Custom Frameless Fluent Titlebar & Win11 Snap Layouts (`titlebar.py`, `UI-2`)**: `32px` translucent titlebar with icon, `Muzhen` title, `V2.3.0` version badge, Fluent caption buttons, and native `WM_NCCALCSIZE` / `WM_NCHITTEST` handling (`HTCAPTION`, `HTMAXBUTTON` Snap Layouts, maximized monitor work-area insets).
- **Live Appearance Selector & Fluent Dark Mica Theme (`UI-3`, `UI-6`)**: Smoked-glass Fluent panels over Mica (`pt`-based typography, `1px` specular borders, cached SVG vector icons in `icons.py`) with live `Mica` / `Mica Alt` / `Acrylic` / `Solid Dark` switching in Settings while locking `RoiCanvas` and ROI thumbnails to 100% opaque `#0B0B0B`.
- **60fps Fluent Transitions & Smooth Subtitle Table (`UI-4`, `UI-5`)**: `QPropertyAnimation` (`OutCubic`) Settings sidebar and Find/Replace bar transitions (auto-disabled under reduced motion / offscreen), `ScrollPerPixel`, custom `_FluentSubtitleDelegate` with crisp amber left-accent indicators on flagged rows, and HiDPI `devicePixelRatioF()` thumbnail scaling.
- **Unified Persistent Settings (`AppSettingsStore`, `REF-1`)**: Coalesced atomic `settings.json` persistence covering window geometry, splitter sizes, sidebar visibility, Appearance backdrop, render provider, OCR model, confidence threshold, export formats, output folder mode, mute state, language, update skips, and Discord RPC preferences, with seamless migration from legacy `update_prefs.json`.
- **Off-Main-Thread Preview Playback & Bidirectional Sync (`REF-2`)**: Dedicated `PlaybackController` background frame prefetch / async step-back worker with monotonic generation tokens, automatic video-FPS timer fallback on audio drop, debounced keyboard row-seek, and non-reentrant `ReviewTable.highlight_row_for_pts_ms()` highlighting during playback.
- **Localized QA Flag Reasons (`REF-3`)**: Structured `format_flag_reason()` reasons (`Low confidence`, `Suspicious chars`, `Confusable ASCII`) localized live across **EN / VI / ZH** via `i18n.localize_flag_reason()`.

### Changed
- **Modular Core & UI Architecture (`REF-4`)**: Split `deep_extractor.py` into `span_detector.py` (Stage 1) and `span_voter.py` (Stage 2) behind a backward-compatible facade; extracted `playback_controller.py`, `worker_manager.py`, `update_dialog.py`, and shared atomic file helpers (`fs_utils.py`); upgraded `RoiCanvas` to zero-copy `QImage.Format_BGR888` with `SmoothPixmapTransform` and 4-rect scrim painting; relaxed compact button sizing for Vietnamese labels and cleared stale `test_result_label` on seek/step.
- **Slim Portable PyInstaller Bundle & Hardened Smoke Test (`CI-4`)**: Excluded unused RapidOCR inference engines (`mnn`, `openvino`, `paddle`, `pytorch`, `tensorrt`), `onnxruntime` datasets/mobile helpers, unused Qt `.qm` translations (retaining EN/VI/ZH-CN), duplicate Qt FFmpeg DLLs (`ffmpegmediaplugin.dll` + Qt-private `av*`/`sw*` DLLs while preserving `av.libs/` and `windowsmediaplugin.dll`), `opencv_videoio_ffmpeg*.dll`, and unneeded Qt Quick/QML/PDF/VirtualKeyboard binaries; extended `--smoke-test` to verify `cv2` image ops (`imencode`/`resize`) and `PySide6.QtMultimedia` (`QAudioFormat`, `QAudioSink`, `QMediaDevices.audioOutputs()`).

### Removed
- Removed deprecated legacy v1 hardsub segmenter (`src/muzhen/core/segmenter.py`, `tests/test_segmenter.py`, and `segment_roi_frames` export from `muzhen.core`) and cleaned unused `sys` import in `src/muzhen/__main__.py`.

## [2.2.1] - 2026-12-21

### Fixed
- **480p OCR Edge-Character Recovery & GPU Fallback**: Raised the Stage 2 low-resolution ROI upscale floor to `96 px` (`_MIN_OCR_HEIGHT = 96`), decoupled Stage 2 into `Det → same-line fragment merging (zero outer background expansion) → Rec`, preserved inline baseline flat Hanzi (`一`, `二`, `三`) in `_is_outlier_tiny_hanzi`, and added runtime DirectML-to-CPU fallback in both `recognize_roi()` and `detect_grid_batch()`.
- **QA Flagging & Core Pipeline Robustness**: Flagged visually confusable ASCII characters directly touching Hanzi (`Confusable ASCII: ...`, e.g. `+字键`) outside protected tokens (`C++`, `3/4`, etc.), fixed WebVTT escaping order (`&` → `&amp;`, `<` → `&lt;`, `-->` → `--&gt;`), hardened `VideoReader` against trailing corrupt FFmpeg packets and backward PTS resets, corrected 4-wedge directional outline filtering and `uint16` temporal mask accumulation in `subtitle_mask.py`, and backed up corrupt `presets.json` / `update_prefs.json` atomically to `.corrupt` instead of silently overwriting on transient I/O errors.
- **Discord RPC & Audio Preview Stability**: Eliminated the 100% CPU busy-wait reconnect spin in `DiscordRpcClient._worker_loop`, unblocked hung Windows Named Pipe reads on `stop()` via `CancelIoEx`, hardened multi-`PING` and `ERROR` IPC handling + Unix socket UID verification; isolated `AudioPreviewPlayer` decoder threads by `_session_id`, synchronized `_audio_origin_ms`, aligned PCM sink writes to `_bytes_per_frame`, and deactivated stalled/errored sinks cleanly so video preview never hangs.
- **Updater URL & SemVer Security**: Enforced HTTPS-only allowlisted GitHub hosts (`is_safe_update_url`), pre-redirect hop validation (`_SafeRedirectHandler`), a `1 MiB` response cap, and SemVer 2.0.0 pre-release ordering (`2.2.0 > 2.2.0-rc1`).
- **UI Focus, Timeline Seek & Destructive Action Guards**: Fixed the Settings focus trap when clicking the Program Monitor or transport controls, restored `StrongFocus` on `UpdateDialog` buttons, enabled direct groove click-to-seek and drag on `TrimRangeSlider`, rejected `set_trim_in() >= duration_ms` (`status_trim_in_end` across EN/VI/ZH), added confirmation before deleting ROI presets or discarding fresh unexported extractions (preserving `ReviewTable.is_dirty()` Undo-to-clean semantics), and preserved `Low confidence` flags during `Replace All`.
- **Non-Blocking Shutdown, Frozen Smoke-Test & CI/Release Security**: Isolated retiring update-check threads from `_is_running()`, replaced unbounded `closeEvent()` thread waits with bounded waits + safe detachment, added `enable_discord_rpc=False` and RapidOCR module/YAML verification to `--smoke-test`, isolated `pytest` from host `%LOCALAPPDATA%`, and enforced version parity + scoped `contents: write` permissions in `.github/workflows/release.yml`.

## [2.2.0] - 2026-11-28

### Added
- **Discord Rich Presence (`Discord RPC`)**: Zero-dependency pure-Python local IPC client over Windows Named Pipe / Unix socket displaying live workbench activity (`Idle`, `Previewing video`, `Extracting subtitles` with progress & elapsed timer, and `Editing subtitles` with cue/flagged counts), 15-second progress throttling, and silent auto-reconnect.
- **Discord RPC Settings & Privacy Controls**: Segmented **`On` / `Off`** toggle (enabled by default) inside **Settings**, plus conditional **`Hide file name`** (enabled by default) and **`Show GitHub button`** checkboxes persisted in `update_prefs.json` and localized across **EN / VI / ZH**.
- **Module Entry Point (`python -m muzhen`)**: Added `src/muzhen/__main__.py` for direct module execution.

### Changed
- Updated the Settings footer GitHub Star button label to **`★ Muzhen`** (with `wanngxuanji/Muzhen` tooltip) and bumped the native window title to `Muzhen - V2.2.0`.

## [2.1.0] - 2026-11-28

### Added
- Multi-format export support: **`.vtt`** (WebVTT) and **`.txt`** (clean single-line plain-text script) alongside `.ass` and `.srt`.
- Built-in **3-language interface (`English`, `Tiếng Việt`, `中文 (简体)`)** with automatic OS locale detection, instant live switching without restart, and persistent preference storage.
- Click-to-open directly on the empty **Program Monitor** canvas.
- Compact **Updates** and **`★ wanngxuanji`** GitHub Star footer inside the Settings panel.

### Changed
- Removed the redundant top bar chrome and moved version display into the native window title (`Muzhen - V2.1.0`), moving active video filename, resolution/FPS metadata, and the Open button into the **Program Monitor** header.
- Relocated the collapsible **Settings** toggle inline with Program Monitor trim controls (`In | Full episode | Out | × | Settings | Test Frame`).
- Streamlined the **Settings** panel: segmented **Render Method** (`GPU` / `CPU` with automatic GPU detection), branded **Model** selector (**`Precision`** / **`Turbo`**), inline **ROI Preset** row, 4 compact format chips (`.ass`, `.srt`, `.vtt`, `.txt`), conditional **Custom** output folder input, and removed legacy `ASS Style` controls.

## [2.0.0] - 2026-11-28

### Added
- Adobe Premiere Pro / After Effects inspired Type-A docked 3-pane workbench UI (`Settings | Program Monitor | Subtitles`) with collapsible Settings pane, active-panel `#2D8CEB` focus outline, and live blue monospace timecode + frame index readout.
- Two-stage `ch_PP-OCRv5` OCR pipeline with mobile detection screening, DirectML 4D batch inference, and CPU fallback.
- Aegisub-aligned midpoint snapping and video-frame timing quantization for crisp subtitle boundaries.
- OP/ED In/Out trim range controls on the Program Monitor to skip intros and outros during extraction.
- ReviewTable power-user editing tools: search & replace, undo/redo history, merge/split/delete rows, QA confidence flagging, and `-1f`/`+1f` frame-accurate timing adjustments.
- Portable Windows release packaging via `PyInstaller --onedir` (`build/muzhen.spec`, `scripts/build_release.ps1`) producing `Muzhen-v2.0.0-win64-portable.zip` and `SHA256SUMS.txt`.
- Frozen runtime asset and portable `models/` directory resolution plus `--smoke-test` startup verification flag.
- GitHub Actions CI (`ci.yml`) and tag-triggered Release (`release.yml`) workflows, `LICENSE` (MIT), `CHANGELOG.md`, and `CONTRIBUTING.md`.

### Changed
- Hardened core video decoding, ROI handling, OCR worker lifecycle, and UI state management following a full codebase audit.
- Enforced zero-warning test execution (`pytest -q -W error`) across unit and Qt UI suites.

## [1.0.0] - 2025-12-01

### Added
- Initial Windows desktop release of Muzhen for extracting hardcoded Chinese/CJK subtitles from video files.
- Interactive ROI canvas, basic timeline scrubbing, RapidOCR integration, subtitle review table, and ASS/SRT export.
