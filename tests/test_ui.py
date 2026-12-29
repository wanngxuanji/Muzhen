from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import threading
import time

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QPixmap

from muzhen.core.models import ExtractResult, RoiRect, SubtitleEvent
from muzhen.core.ocr_engine import OcrEngine
from muzhen.core.pipeline import ExtractionPipeline
from muzhen.core.presets import PresetStore, RoiPreset
from muzhen.exporters import export_ass, export_srt


def _load_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        Path("C:/Windows/Fonts/msyhbd.ttc"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/simsun.ttc"),
    ):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def _make_synthetic_subtitle_mp4(
    path: Path,
    *,
    width: int = 640,
    height: int = 360,
    fps: int = 25,
    duration_sec: float = 1.6,
    start_pts_ms: int = 0,
    cues: tuple[tuple[int, int, str], ...] = ((200, 1200, "你好世界"),),
) -> None:
    total_frames = int(round(duration_sec * fps))
    font = _load_cjk_font(size=32)

    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 1000)

        for idx in range(total_frames):
            pts_ms = int(round(idx * 1000.0 / fps))
            img = Image.new("RGB", (width, height), (35, 70, 120))
            draw = ImageDraw.Draw(img)
            active_text = next(
                (text for start_ms, end_ms, text in cues if start_ms <= pts_ms < end_ms),
                None,
            )
            if active_text is not None:
                draw.text(
                    (width // 2, int(height * 0.84)),
                    active_text,
                    font=font,
                    anchor="mm",
                    fill=(250, 250, 250),
                    stroke_width=3,
                    stroke_fill=(8, 8, 8),
                )

            bgr = np.asarray(img, dtype=np.uint8)[:, :, ::-1].copy()
            frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            frame.pts = start_pts_ms + pts_ms
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)


def _make_png_bytes(color_bgr: tuple[int, int, int] = (240, 240, 240)) -> bytes:
    img = np.full((32, 120, 3), color_bgr, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_roi_canvas_drag_normalizes_clamps_and_handles_set_roi(qtbot):
    from muzhen.ui.roi_canvas import RoiCanvas

    canvas = RoiCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(640, 360)
    canvas.show()

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[280:330, 100:540] = (200, 200, 200)
    canvas.set_frame(frame)

    canvas.set_roi(RoiRect(-0.2, 0.75, 1.5, 0.5))
    clamped = canvas.roi()
    assert clamped.x == pytest.approx(0.0)
    assert clamped.y == pytest.approx(0.75)
    assert clamped.w == pytest.approx(1.0)
    assert clamped.h == pytest.approx(0.25)

    canvas.set_roi(RoiRect(0.10, 0.80, 0.80, 0.15))

    emitted: list[RoiRect] = []
    canvas.roi_changed.connect(emitted.append)

    start_pos = QPoint(64, 36)
    end_pos = QPoint(720, 180)
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start_pos)
    qtbot.mouseMove(canvas, pos=end_pos)
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end_pos)

    dragged = canvas.roi()
    assert 0.0 <= dragged.x <= 1.0
    assert 0.0 <= dragged.y <= 1.0
    assert dragged.x + dragged.w <= 1.0 + 1e-6
    assert dragged.y + dragged.h <= 1.0 + 1e-6
    assert dragged.x == pytest.approx(0.10, abs=0.02)
    assert dragged.y == pytest.approx(0.10, abs=0.02)
    assert dragged.w == pytest.approx(0.90, abs=0.02)
    assert dragged.h == pytest.approx(0.40, abs=0.02)
    assert len(emitted) >= 1
    assert emitted[-1] == dragged

    x1, y1, x2, y2 = dragged.to_pixels(640, 360)
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    mask[:, :10] = 255
    canvas.set_frame(frame, mask=mask)
    canvas.repaint()


def test_review_table_filtering_thumbnail_and_inline_edits(qtbot, tmp_path: Path):
    from muzhen.ui.review_table import ReviewTable

    table = ReviewTable()
    qtbot.addWidget(table)
    table.resize(900, 420)
    table.show()

    ev1 = SubtitleEvent(
        index=1,
        start_ms=500,
        end_ms=1200,
        text="第一句",
        confidence=0.96,
        flagged=False,
        thumbnail_png=_make_png_bytes((40, 200, 40)),
    )
    ev2 = SubtitleEvent(
        index=2,
        start_ms=1500,
        end_ms=2600,
        text="第二句误识",
        confidence=0.72,
        flagged=True,
        thumbnail_png=_make_png_bytes((40, 40, 220)),
    )

    table.set_events([ev1, ev2])
    assert table.table.rowCount() == 2

    table.set_filter_mode("flagged_only")
    assert table.table.rowCount() == 1
    assert table.table.item(0, 4).text() == "第二句误识"

    table.table.selectRow(0)
    pixmap = table.preview_label.pixmap()
    assert isinstance(pixmap, QPixmap)
    assert not pixmap.isNull()

    table.table.item(0, 4).setText("第二句已修正")
    table.table.item(0, 1).setText("00:00:01,650")
    table.table.item(0, 2).setText("0:00:02.85")

    before_start = table.table.item(0, 1).text()
    table.table.item(0, 1).setText("99:99:99.99")
    assert table.table.item(0, 1).text() == before_start

    updated_events = table.events()
    assert len(updated_events) == 2
    assert updated_events[0].text == "第一句"
    assert updated_events[1].text == "第二句已修正"
    assert updated_events[1].start_ms == 1650
    assert updated_events[1].end_ms == 2850

    ass_path = tmp_path / "edited.ass"
    srt_path = tmp_path / "edited.srt"
    export_ass(updated_events, ass_path, video_width=640, video_height=360)
    export_srt(updated_events, srt_path)
    assert "第二句已修正" in ass_path.read_text(encoding="utf-8")
    assert "00:00:01,650 --> 00:00:02,850\n第二句已修正" in srt_path.read_text(encoding="utf-8")

    table.clear()
    assert table.events() == []
    assert table.table.rowCount() == 0
    cleared_pm = table.preview_label.pixmap()
    assert cleared_pm is None or cleared_pm.isNull()


def test_main_window_overwrite_guard_and_video_switch_clears_memory(qtbot, tmp_path: Path):
    from muzhen.ui.main_window import MainWindow

    ep1 = tmp_path / "ep01_测试.mp4"
    ep2 = tmp_path / "ep02_测试.mp4"
    _make_synthetic_subtitle_mp4(ep1, duration_sec=1.5, cues=((200, 1200, "你好世界"),))
    _make_synthetic_subtitle_mp4(ep2, duration_sec=1.0, cues=((200, 800, "下集预告"),))

    existing_ass = tmp_path / "ep01_测试.ass"
    existing_srt = tmp_path / "ep01_测试.srt"
    existing_ass.write_text("ORIGINAL ASS\n", encoding="utf-8")
    existing_srt.write_text("ORIGINAL SRT\n", encoding="utf-8")

    fake_ocr = OcrEngine(
        ocr_callable=lambda _img: (
            [[[[0, 0], [80, 0], [80, 24], [0, 24]], "你好世界", 0.93]],
            [0.01],
        )
    )
    pipeline = ExtractionPipeline(ocr_engine=fake_ocr)
    store = PresetStore(config_dir=tmp_path / "config")

    prompt_calls: list[list[Path]] = []
    confirm_answer = {"allow": False}

    def fake_confirm(paths: list[Path]) -> bool:
        prompt_calls.append(list(paths))
        return confirm_answer["allow"]

    window = MainWindow(
        preset_store=store,
        pipeline=pipeline,
        overwrite_confirm_fn=fake_confirm,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    window.load_video(ep1)
    window.roi_canvas.set_roi(RoiRect(0.10, 0.72, 0.80, 0.22))

    window.btn_start.click()
    qtbot.waitUntil(lambda: len(window.review_table.events()) > 0, timeout=10000)
    qtbot.waitUntil(lambda: window.btn_export.isEnabled(), timeout=5000)

    confirm_answer["allow"] = False
    exported = window.export_subtitles()
    assert exported is False
    assert len(prompt_calls) == 1
    assert set(prompt_calls[0]) == {existing_ass, existing_srt}
    assert existing_ass.read_text(encoding="utf-8") == "ORIGINAL ASS\n"
    assert existing_srt.read_text(encoding="utf-8") == "ORIGINAL SRT\n"

    confirm_answer["allow"] = True
    exported = window.export_subtitles()
    assert exported is True
    assert len(prompt_calls) == 2
    assert "Dialogue:" in existing_ass.read_text(encoding="utf-8")
    assert "你好世界" in existing_srt.read_text(encoding="utf-8")

    window.load_video(ep2)
    assert window.review_table.events() == []
    assert window.review_table.table.rowCount() == 0
    assert window.current_result is None
    window.close()


def test_main_window_presets_test_frame_and_worker_cancel(qtbot, tmp_path: Path):
    from muzhen.ui.main_window import MainWindow

    video_path = tmp_path / "cancel_ep.mp4"
    _make_synthetic_subtitle_mp4(
        video_path,
        duration_sec=2.0,
        cues=((200, 900, "第一句"), (1100, 1800, "第二句")),
    )

    ocr_started = threading.Event()
    release_ocr = threading.Event()

    def slow_ocr(_img: np.ndarray):
        ocr_started.set()
        release_ocr.wait(timeout=3.0)
        return ([[[[0, 0], [80, 0], [80, 24], [0, 24]], "第一句", 0.91]], [0.01])

    pipeline = ExtractionPipeline(ocr_engine=OcrEngine(ocr_callable=slow_ocr))
    store = PresetStore(config_dir=tmp_path / "cfg")
    store.save(
        RoiPreset(
            name="Donghua_Test",
            roi=RoiRect(0.10, 0.72, 0.80, 0.22),
            conf_threshold=0.80,
        )
    )

    window = MainWindow(preset_store=store, pipeline=pipeline, language="en")
    qtbot.addWidget(window)
    window.show()
    window.load_video(video_path)

    idx = window.preset_combo.findText("Donghua_Test")
    assert idx >= 0
    window.preset_combo.setCurrentIndex(idx)
    assert window.roi_canvas.roi().y == pytest.approx(0.72)
    assert window.spin_conf.value() == pytest.approx(0.80)

    window.seek_to_ms(500)
    release_ocr.set()
    window.btn_test_frame.click()
    qtbot.waitUntil(lambda: "第一句" in window.test_result_label.text(), timeout=5000)
    qtbot.waitUntil(lambda: window.btn_start.isEnabled(), timeout=5000)

    release_ocr.clear()
    ocr_started.clear()
    window.btn_start.click()
    assert ocr_started.wait(timeout=5.0)
    window.btn_stop.click()
    release_ocr.set()

    qtbot.waitUntil(lambda: window.btn_start.isEnabled(), timeout=5000)
    assert window.current_result is None
    assert window.review_table.events() == []
    window.close()


def test_roi_canvas_letterbox_move_and_handle_resize(qtbot):
    from muzhen.ui.roi_canvas import RoiCanvas

    canvas = RoiCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(800, 360)
    canvas.show()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    canvas.set_frame(frame)

    canvas.set_roi(RoiRect(0.25, 0.25, 0.50, 0.50))
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(400, 180))
    qtbot.mouseMove(canvas, pos=QPoint(464, 216))
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(464, 216))

    moved = canvas.roi()
    assert moved.x == pytest.approx(0.35, abs=0.02)
    assert moved.y == pytest.approx(0.35, abs=0.02)
    assert moved.w == pytest.approx(0.50, abs=0.01)
    assert moved.h == pytest.approx(0.50, abs=0.01)

    se_x = round(80 + (moved.x + moved.w) * 640)
    se_y = round((moved.y + moved.h) * 360)
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(se_x, se_y))
    qtbot.mouseMove(canvas, pos=QPoint(795, 355))
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(795, 355))

    resized = canvas.roi()
    assert resized.x == pytest.approx(moved.x, abs=0.02)
    assert resized.x + resized.w == pytest.approx(1.0, abs=0.01)
    assert resized.y + resized.h == pytest.approx(1.0, abs=0.02)


def test_review_table_readonly_cols_and_switch_back_to_all(qtbot):
    from muzhen.ui.review_table import ReviewTable

    table = ReviewTable()
    qtbot.addWidget(table)
    ev1 = SubtitleEvent(1, 100, 500, "普通", 0.95, False, _make_png_bytes())
    ev2 = SubtitleEvent(2, 600, 1200, "可疑", 0.70, True, _make_png_bytes())
    table.set_events([ev1, ev2])

    assert not (table.table.item(0, 0).flags() & Qt.ItemFlag.ItemIsEditable)
    assert not (table.table.item(0, 3).flags() & Qt.ItemFlag.ItemIsEditable)

    table.set_filter_mode("flagged_only")
    table.table.item(0, 4).setText("已修正")
    table.set_filter_mode("all")
    assert table.table.rowCount() == 2
    assert table.table.item(1, 4).text() == "已修正"


def test_main_window_custom_dir_ass_template_presets_scrubber_and_close_while_running(
    qtbot, tmp_path: Path, monkeypatch
):
    from PySide6.QtWidgets import QApplication
    import muzhen.app as app_mod
    from muzhen.ui.main_window import MainWindow

    video_path = tmp_path / "ep_tpl.mp4"
    _make_synthetic_subtitle_mp4(video_path, duration_sec=1.2, cues=((200, 1000, "模板测试"),))
    out_dir = tmp_path / "exported_subs"

    ocr_entered = threading.Event()
    release_ocr = threading.Event()

    def controllable_ocr(_img: np.ndarray):
        ocr_entered.set()
        release_ocr.wait(timeout=3.0)
        return ([[[[0, 0], [80, 0], [80, 24], [0, 24]], "模板测试", 0.94]], [0.01])

    pipeline = ExtractionPipeline(ocr_engine=OcrEngine(ocr_callable=controllable_ocr))
    store = PresetStore(config_dir=tmp_path / "preset_cfg")
    window = MainWindow(
        preset_store=store,
        pipeline=pipeline,
        delete_preset_confirm_fn=lambda _name: True,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(video_path)

    window.btn_step_fwd.click()
    assert window._current_frame_ms > 0
    window.btn_seek_start.click()
    assert window._current_frame_ms == 0
    window.btn_seek_end.click()
    assert window._current_frame_ms > 0

    window.roi_canvas.set_roi(RoiRect(0.15, 0.70, 0.70, 0.20))
    assert window.save_preset("MyAnime") is True
    assert "MyAnime" in store.list_names()
    assert window.delete_current_preset() is True
    assert "MyAnime" not in store.list_names()

    release_ocr.set()
    window.btn_start.click()
    assert window._preview_reader is None
    qtbot.waitUntil(lambda: window.btn_export.isEnabled(), timeout=8000)

    window.btn_out_custom.setChecked(True)
    window.custom_dir_edit.setText(str(out_dir))
    assert window.export_subtitles() is True

    ass_out = (out_dir / "ep_tpl.ass").read_text(encoding="utf-8")
    srt_out = (out_dir / "ep_tpl.srt").read_text(encoding="utf-8")
    assert "Dialogue:" in ass_out
    assert "模板测试" in ass_out
    assert "模板测试" in srt_out

    release_ocr.clear()
    ocr_entered.clear()
    window.btn_start.click()
    assert ocr_entered.wait(timeout=5.0)
    release_ocr.set()
    window.close()
    assert window._worker_thread is None
    assert window._preview_reader is None
    assert window.current_result is None

    monkeypatch.delenv("MUZHEN_DATA_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "isolated_appdata"))
    monkeypatch.setattr(QApplication, "exec", lambda _self: 0)
    before_widgets = set(QApplication.topLevelWidgets())
    assert app_mod.main() == 0
    created_windows = [
        w
        for w in QApplication.topLevelWidgets()
        if w not in before_widgets and isinstance(w, MainWindow)
    ]
    assert len(created_windows) == 1
    assert created_windows[0]._preset_store.config_dir == tmp_path / "isolated_appdata" / "Muzhen"
    created_windows[0].close()


def test_main_window_load_video_during_active_extraction_stops_fast_and_ignores_stale_worker(
    qtbot, tmp_path: Path, monkeypatch
):
    from PySide6.QtWidgets import QMessageBox
    from muzhen.ui.main_window import MainWindow, _ExtractionWorker

    ep1 = tmp_path / "active_ep1.mp4"
    ep2 = tmp_path / "active_ep2.mp4"
    _make_synthetic_subtitle_mp4(ep1, duration_sec=1.2, cues=((200, 900, "第一集"),))
    _make_synthetic_subtitle_mp4(ep2, duration_sec=1.0, cues=((200, 800, "第二集"),))

    ocr_entered = threading.Event()

    def quick_cancel_ocr(_img: np.ndarray):
        ocr_entered.set()
        time.sleep(0.05)
        return ([[[[0, 0], [80, 0], [80, 24], [0, 24]], "第一集", 0.90]], [0.01])

    pipeline = ExtractionPipeline(ocr_engine=OcrEngine(ocr_callable=quick_cancel_ocr))
    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        pipeline=pipeline,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep1)

    window.btn_start.click()
    assert ocr_entered.wait(timeout=5.0)

    t0 = time.perf_counter()
    window.load_video(ep2)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert window._worker_thread is None
    assert window._worker is None
    assert window.current_result is None
    assert window.review_table.events() == []
    assert window.status_label.text() == "Ready"

    critical_calls: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda _parent, _title, text: critical_calls.append(text),
    )
    stale_worker = _ExtractionWorker(
        pipeline=pipeline,
        video_path=ep1,
        roi=RoiRect(0.1, 0.7, 0.8, 0.2),
        config=window.build_config(),
        cancel_event=threading.Event(),
    )
    stale_worker.progress.connect(window._on_worker_progress)
    stale_worker.finished.connect(window._on_worker_finished)
    stale_worker.cancelled.connect(window._on_worker_cancelled)
    stale_worker.failed.connect(window._on_worker_failed)

    stale_result = ExtractResult(
        video_path=ep1,
        width=640,
        height=360,
        duration_ms=1000,
        events=[SubtitleEvent(1, 100, 500, "STALE", 0.99, False, _make_png_bytes())],
        elapsed_sec=0.1,
    )
    stale_worker.progress.emit("ocr", 1, 1)
    stale_worker.finished.emit(stale_result)
    stale_worker.cancelled.emit()
    stale_worker.failed.emit("stale error")

    assert window.current_result is None
    assert window.review_table.events() == []
    assert window.status_label.text() == "Ready"
    assert critical_calls == []
    window.close()


def test_main_window_export_oserror_shows_warning_without_crashing(
    qtbot, tmp_path: Path, monkeypatch
):
    from PySide6.QtWidgets import QMessageBox
    import muzhen.ui.main_window as mw_mod
    from muzhen.ui.main_window import MainWindow

    video_path = tmp_path / "locked_ep.mp4"
    _make_synthetic_subtitle_mp4(video_path, duration_sec=1.2, cues=((200, 900, "锁定测试"),))

    pipeline = ExtractionPipeline(
        ocr_engine=OcrEngine(
            ocr_callable=lambda _img: (
                [[[[0, 0], [80, 0], [80, 24], [0, 24]], "锁定测试", 0.95]],
                [0.01],
            )
        )
    )
    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        pipeline=pipeline,
        unsaved_confirm_fn=lambda: True,
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(video_path)

    window.btn_start.click()
    qtbot.waitUntil(lambda: window.btn_export.isEnabled(), timeout=8000)

    def raise_locked(*_args, **_kwargs):
        raise PermissionError("Locked by another process")

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(mw_mod, "export_srt", raise_locked)
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text: warnings.append((title, text)),
    )

    assert window.export_subtitles() is False
    assert len(warnings) == 1
    assert "Locked by another process" in warnings[0][1]
    assert "Locked by another process" in window.status_label.text()
    window.close()


def test_review_table_rejects_inverted_start_end_and_rescales_preview_on_resize(qtbot):
    from muzhen.ui.review_table import ReviewTable

    table = ReviewTable()
    qtbot.addWidget(table)
    table.resize(620, 320)
    table.show()

    ev = SubtitleEvent(
        index=1,
        start_ms=1000,
        end_ms=2000,
        text="台词",
        confidence=0.95,
        flagged=False,
        thumbnail_png=_make_png_bytes((20, 180, 220)),
    )
    table.set_events([ev])
    qtbot.waitUntil(
        lambda: table.preview_label.pixmap() is not None and not table.preview_label.pixmap().isNull(),
        timeout=2000,
    )
    initial_w = table.preview_label.pixmap().width()

    emitted_count = 0
    table.events_changed.connect(lambda: nonlocal_inc())

    def nonlocal_inc():
        nonlocal emitted_count
        emitted_count += 1

    orig_start_text = table.table.item(0, 1).text()
    table.table.item(0, 1).setText("00:00:02,000")
    assert table.table.item(0, 1).text() == orig_start_text
    assert table.events()[0].start_ms == 1000
    table.table.item(0, 1).setText("00:00:02,500")
    assert table.table.item(0, 1).text() == orig_start_text
    assert table.events()[0].start_ms == 1000

    orig_end_text = table.table.item(0, 2).text()
    table.table.item(0, 2).setText("00:00:01,000")
    assert table.table.item(0, 2).text() == orig_end_text
    assert table.events()[0].end_ms == 2000
    table.table.item(0, 2).setText("00:00:00,500")
    assert table.table.item(0, 2).text() == orig_end_text
    assert table.events()[0].end_ms == 2000
    assert emitted_count == 0

    table.resize(1200, 620)
    qtbot.waitUntil(
        lambda: table.preview_label.pixmap() is not None
        and table.preview_label.pixmap().width() > initial_w,
        timeout=2000,
    )


def test_main_window_nonzero_start_pts_scrubbing_slider_tracking_and_single_decode(
    qtbot, tmp_path: Path, monkeypatch
):
    from muzhen.core.video_reader import VideoReader
    from muzhen.ui.main_window import MainWindow

    video_path = tmp_path / "nonzero_start.mp4"
    _make_synthetic_subtitle_mp4(
        video_path,
        duration_sec=0.4,
        fps=25,
        start_pts_ms=5000,
        cues=((40, 360, "偏移测试"),),
    )

    pipeline = ExtractionPipeline(
        ocr_engine=OcrEngine(
            ocr_callable=lambda _img: (
                [[[[0, 0], [80, 0], [80, 24], [0, 24]], "偏移测试", 0.94]],
                [0.01],
            )
        )
    )
    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        pipeline=pipeline,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(video_path)

    assert window._start_pts_ms == 5000
    assert window._duration_ms > 0
    assert window.frame_slider.hasTracking() is False
    assert window.frame_slider.minimum() == 0
    assert window.frame_slider.maximum() == window._duration_ms
    assert window._current_frame_ms == 5000
    assert window.time_label.text().startswith("0:00:00.00 / ")

    read_calls: list[int] = []
    iter_calls: list[int] = []
    init_calls: list[Path] = []
    real_read = VideoReader.read_frame_at_ms
    real_iter = VideoReader.iter_full_frames_from_ms
    real_init = VideoReader.__init__

    def spy_read(self, target_ms: int):
        read_calls.append(target_ms)
        return real_read(self, target_ms)

    def spy_iter(self, start_raw_ms: int):
        iter_calls.append(start_raw_ms)
        return real_iter(self, start_raw_ms)

    def spy_init(self, path):
        init_calls.append(Path(path))
        return real_init(self, path)

    monkeypatch.setattr(VideoReader, "read_frame_at_ms", spy_read)
    monkeypatch.setattr(VideoReader, "iter_full_frames_from_ms", spy_iter)
    monkeypatch.setattr(VideoReader, "__init__", spy_init)

    window.frame_slider.sliderMoved.emit(120)
    assert read_calls == []
    assert window.time_label.text().startswith("0:00:00.12 / ")

    window.frame_slider.setValue(120)
    assert read_calls == [5120]
    assert window._current_frame_ms == 5120
    assert window.time_label.text().startswith("0:00:00.12 / ")

    read_calls.clear()
    iter_calls.clear()
    window.btn_step_fwd.click()
    assert window._current_frame_ms > 5120
    assert len(read_calls) + len(iter_calls) == 1
    prev_ms = window._current_frame_ms
    window.btn_step_fwd.click()
    assert window._current_frame_ms > prev_ms
    assert len(read_calls) + len(iter_calls) == 1

    window.btn_seek_end.click()
    assert window._current_frame_ms >= 5160
    assert window.frame_slider.value() > 0

    window.btn_seek_start.click()
    assert window._current_frame_ms == 5000
    assert window.frame_slider.value() == 0

    read_calls.clear()
    window.seek_to_ms(0)
    assert read_calls[-1] == 5000
    window.seek_to_ms(999_999)
    assert read_calls[-1] == 5000 + window._duration_ms

    init_calls.clear()
    read_calls.clear()
    assert window.test_current_frame() is True
    qtbot.waitUntil(lambda: "偏移测试" in window.test_result_label.text(), timeout=5000)
    qtbot.waitUntil(lambda: not window._is_frame_testing(), timeout=5000)
    assert len(init_calls) == 0
    assert len(read_calls) == 0

    window._close_preview_reader()
    window._current_frame_bgr = None
    assert window.test_current_frame() is True
    qtbot.waitUntil(lambda: "偏移测试" in window.test_result_label.text(), timeout=5000)
    qtbot.waitUntil(lambda: not window._is_frame_testing(), timeout=5000)
    assert len(init_calls) == 1
    assert len(read_calls) == 1

    window._close_preview_reader()
    video_path.unlink()
    window.seek_to_ms(5040)
    assert "Frame seek error:" in window.status_label.text()
    window.close()


def test_main_window_retires_slow_qthread_and_waits_on_close(
    qtbot, tmp_path: Path, monkeypatch
):
    from muzhen.ui.main_window import MainWindow

    ep1 = tmp_path / "slow_ep1.mp4"
    ep2 = tmp_path / "slow_ep2.mp4"
    _make_synthetic_subtitle_mp4(ep1, duration_sec=1.0, cues=((200, 800, "第一集"),))
    _make_synthetic_subtitle_mp4(ep2, duration_sec=1.0, cues=((200, 800, "第二集"),))

    ocr_entered = threading.Event()
    release_ocr = threading.Event()

    def slow_ocr(_img: np.ndarray):
        ocr_entered.set()
        release_ocr.wait(timeout=5.0)
        return ([[[[0, 0], [80, 0], [80, 24], [0, 24]], "第一集", 0.92]], [0.01])

    pipeline = ExtractionPipeline(ocr_engine=OcrEngine(ocr_callable=slow_ocr))
    window = MainWindow(preset_store=PresetStore(config_dir=tmp_path / "cfg"), pipeline=pipeline)
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep1)

    window.btn_start.click()
    assert ocr_entered.wait(timeout=5.0)

    old_thread = window._worker_thread
    old_worker = window._worker
    assert old_thread is not None and old_worker is not None

    delete_events: list[tuple[str, bool]] = []
    orig_thread_delete = old_thread.deleteLater
    orig_worker_delete = old_worker.deleteLater
    orig_wait = old_thread.wait

    monkeypatch.setattr(
        old_thread,
        "deleteLater",
        lambda: (delete_events.append(("thread", old_thread.isRunning())), orig_thread_delete())[1],
    )
    monkeypatch.setattr(
        old_worker,
        "deleteLater",
        lambda: (delete_events.append(("worker", old_thread.isRunning())), orig_worker_delete())[1],
    )
    monkeypatch.setattr(
        old_thread,
        "wait",
        lambda *args: False if args == (5000,) else orig_wait(*args),
    )

    window.load_video(ep2)
    assert window._worker_thread is None
    assert window._worker is None
    assert old_thread in window._retiring_threads
    assert delete_events == []

    import shiboken6

    release_ocr.set()
    qtbot.waitUntil(lambda: old_thread not in window._retiring_threads, timeout=5000)
    assert ("worker", False) in delete_events
    assert ("thread", False) in delete_events
    assert (not shiboken6.isValid(old_thread)) or (not old_thread.isRunning())

    release_ocr.clear()
    ocr_entered.clear()
    window.btn_start.click()
    assert ocr_entered.wait(timeout=5.0)

    second_thread = window._worker_thread
    assert second_thread is not None
    orig_second_wait = second_thread.wait
    monkeypatch.setattr(
        second_thread,
        "wait",
        lambda *args: False if args == (5000,) else orig_second_wait(*args),
    )

    timer = threading.Timer(0.15, release_ocr.set)
    timer.start()
    try:
        window.close()
    finally:
        timer.cancel()
        release_ocr.set()

    assert (not shiboken6.isValid(second_thread)) or (not second_thread.isRunning())
    assert window._retiring_threads == []


def test_main_window_browse_buttons_screen_clamp_and_corrupt_presets(
    qtbot, tmp_path: Path, monkeypatch
):
    from PySide6.QtCore import QRect
    from PySide6.QtGui import QScreen
    from muzhen.ui.main_window import MainWindow

    cfg_dir = tmp_path / "corrupt_cfg"
    cfg_dir.mkdir()
    (cfg_dir / "presets.json").write_text('{"bad": ', encoding="utf-8")

    monkeypatch.setattr(QScreen, "availableGeometry", lambda _self: QRect(0, 0, 1280, 672))

    window = MainWindow(preset_store=PresetStore(config_dir=cfg_dir), language="en")
    qtbot.addWidget(window)
    assert window.width() <= 1160
    assert window.height() <= 672

    assert window.btn_out_same.isChecked()
    assert window.custom_dir_row_widget.isVisible() is False
    window.btn_out_custom.setChecked(True)
    assert window.btn_browse_out_dir.isEnabled() is True
    assert not hasattr(window, "radio_ass_default")
    assert not hasattr(window, "btn_browse_ass_template")
    window.close()


def test_review_table_delete_selected_row_and_reindex_under_filter(qtbot, tmp_path: Path):
    from muzhen.ui.review_table import ReviewTable

    table = ReviewTable()
    qtbot.addWidget(table)
    table.resize(900, 420)
    table.show()

    assert table.btn_delete_row.isEnabled() is False

    ev1 = SubtitleEvent(1, 500, 1200, "第一句", 0.96, False, _make_png_bytes((40, 200, 40)))
    ev2 = SubtitleEvent(2, 1300, 1600, "VNY", 0.65, True, _make_png_bytes((40, 40, 220)))
    ev3 = SubtitleEvent(3, 1700, 2400, "第三句", 0.78, True, _make_png_bytes((200, 40, 40)))

    emitted: list[int] = []
    table.events_changed.connect(lambda: emitted.append(len(table.events())))

    table.set_events([ev1, ev2, ev3])
    table.set_filter_mode("flagged_only")
    assert table.table.rowCount() == 2
    assert table.btn_delete_row.isEnabled() is True

    table.table.selectRow(0)
    table.btn_delete_row.click()

    remaining = table.events()
    assert [(e.index, e.text) for e in remaining] == [(1, "第一句"), (2, "第三句")]
    assert table.radio_all.text() == "All (2)"
    assert table.radio_flagged.text() == "Flagged (1)"
    assert table.table.rowCount() == 1
    assert table.table.item(0, 0).text() == "2 !"
    assert len(emitted) == 1

    qtbot.keyClick(table.table, Qt.Key.Key_Delete)
    assert [(e.index, e.text) for e in table.events()] == [(1, "第一句")]
    assert table.table.rowCount() == 0
    assert table.btn_delete_row.isEnabled() is False

    srt_path = tmp_path / "after_delete.srt"
    export_srt(table.events(), srt_path)
    srt_text = srt_path.read_text(encoding="utf-8")
    assert "第一句" in srt_text
    assert "VNY" not in srt_text
    assert "第三句" not in srt_text


def test_main_window_prefers_directml_when_available(qtbot, tmp_path: Path, monkeypatch):
    from muzhen.ui.main_window import MainWindow

    monkeypatch.setattr(OcrEngine, "available_providers", staticmethod(lambda: ["cpu", "directml"]))
    window = MainWindow(preset_store=PresetStore(config_dir=tmp_path / "cfg"), language="en")
    qtbot.addWidget(window)

    assert window.btn_render_gpu.isEnabled() is True
    assert window.btn_render_gpu.isChecked() is True
    assert window.selected_provider() == "directml"
    assert window.build_config().provider == "directml"

    window.btn_render_cpu.click()
    assert window.btn_render_cpu.isChecked() is True
    assert window.selected_provider() == "cpu"
    assert window.build_config().provider == "cpu"

    assert window.ocr_model_combo.count() == 2
    assert window.ocr_model_combo.currentText() == "Precision"
    assert window.ocr_model_combo.currentData() == "accurate"
    assert window.build_config().ocr_model == "accurate"
    fast_idx = window.ocr_model_combo.findData("fast")
    assert fast_idx >= 0
    window.ocr_model_combo.setCurrentIndex(fast_idx)
    assert window.ocr_model_combo.currentText() == "Turbo"
    assert window.build_config().ocr_model == "fast"
    window.close()


def test_studio_theme_icons_and_video_meta_badge(qtbot, tmp_path: Path):
    from PySide6.QtWidgets import QApplication
    from muzhen.app import load_app_icon
    from muzhen.ui.icons import ICON_NAMES, make_icon
    from muzhen.ui.main_window import MainWindow
    from muzhen.ui.theme import STUDIO_DARK_QSS, apply_studio_theme

    app = QApplication.instance()
    assert app is not None
    assert len(STUDIO_DARK_QSS.strip()) > 200
    apply_studio_theme(app)
    assert "QMainWindow" in app.styleSheet()

    app_icon = load_app_icon()
    assert not app_icon.isNull()
    assert not app_icon.pixmap(32, 32).isNull()

    assert {
        "win_minimize",
        "win_maximize",
        "win_restore",
        "win_close",
    }.issubset(ICON_NAMES)

    for name in ICON_NAMES:
        icon = make_icon(name)
        assert not icon.isNull()
        pm = icon.pixmap(16, 16)
        assert not pm.isNull()

    video = tmp_path / "badge_test.mp4"
    _make_synthetic_subtitle_mp4(video, width=640, height=360, fps=25, duration_sec=1.0)

    window = MainWindow(preset_store=PresetStore(config_dir=tmp_path / "cfg"))
    qtbot.addWidget(window)
    assert window.video_meta_badge.isVisible() is False

    window.load_video(video)
    assert "640" in window.video_meta_badge.text()
    assert "360" in window.video_meta_badge.text()
    assert "25" in window.video_meta_badge.text()
    window.close()


def test_main_window_trim_in_out_controls_and_reset_on_video_switch(
    qtbot, tmp_path: Path, monkeypatch
):
    from PySide6.QtWidgets import QSlider
    import muzhen.ui.main_window as mw_mod
    from muzhen.ui.main_window import MainWindow, TrimRangeSlider

    ep1 = tmp_path / "trim_ep1.mp4"
    ep2 = tmp_path / "trim_ep2.mp4"
    _make_synthetic_subtitle_mp4(ep1, width=640, height=360, fps=25, duration_sec=2.0, cues=((200, 1600, "测试字幕"),))
    _make_synthetic_subtitle_mp4(ep2, width=640, height=360, fps=25, duration_sec=1.2, cues=((200, 800, "下集字幕"),))

    fake_ocr = OcrEngine(
        ocr_callable=lambda _img: (
            [[[[0, 0], [80, 0], [80, 24], [0, 24]], "测试字幕", 0.95]],
            [0.01],
        )
    )
    pipeline = ExtractionPipeline(ocr_engine=fake_ocr)
    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        pipeline=pipeline,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    assert isinstance(window.frame_slider, QSlider)
    assert isinstance(window.frame_slider, TrimRangeSlider)
    assert window.frame_slider.maximum() == 0
    window.frame_slider.set_trim_range(100, 500)
    window.frame_slider.repaint()
    window.frame_slider.set_trim_range(None, None)
    assert window.lbl_trim_range.text() == "Full episode"
    assert window.btn_set_in.isEnabled() is False
    assert window.btn_set_out.isEnabled() is False
    assert window.btn_clear_trim.isEnabled() is False

    window.load_video(ep1)
    assert window.btn_set_in.isEnabled() is True
    assert window.btn_set_out.isEnabled() is True
    assert window.btn_clear_trim.isEnabled() is False
    assert "px" in window.roi_label.text()
    assert "×" in window.roi_label.text()

    window.seek_to_ms(400)
    window.btn_set_in.click()
    cfg = window.build_config()
    assert cfg.trim_start_ms is not None and abs(cfg.trim_start_ms - 400) <= 60
    assert cfg.trim_end_ms is None
    assert window.btn_clear_trim.isEnabled() is True
    assert "→" in window.lbl_trim_range.text()
    window.frame_slider.repaint()

    window.seek_to_ms(1400)
    window.btn_set_out.click()
    cfg = window.build_config()
    assert cfg.trim_start_ms is not None and abs(cfg.trim_start_ms - 400) <= 60
    assert cfg.trim_end_ms is not None and abs(cfg.trim_end_ms - 1400) <= 60
    assert window.frame_slider.trim_range() == (cfg.trim_start_ms, cfg.trim_end_ms)
    window.frame_slider.repaint()

    window.seek_to_ms(1600)
    window.btn_set_in.click()
    cfg = window.build_config()
    assert cfg.trim_start_ms is not None and abs(cfg.trim_start_ms - 1600) <= 60
    assert cfg.trim_end_ms is None

    window.seek_to_ms(800)
    window.btn_set_out.click()
    cfg = window.build_config()
    assert cfg.trim_start_ms is None
    assert cfg.trim_end_ms is not None and abs(cfg.trim_end_ms - 800) <= 60
    window.frame_slider.repaint()

    window.roi_canvas.setFocus()
    window.seek_to_ms(320)
    qtbot.keyClick(window.roi_canvas, Qt.Key.Key_I)
    cfg = window.build_config()
    assert cfg.trim_start_ms is not None and abs(cfg.trim_start_ms - 320) <= 60

    window.seek_to_ms(1200)
    qtbot.keyClick(window.roi_canvas, Qt.Key.Key_O)
    cfg = window.build_config()
    assert cfg.trim_end_ms is not None and abs(cfg.trim_end_ms - 1200) <= 60

    prev_in, prev_out = cfg.trim_start_ms, cfg.trim_end_ms
    window.btn_out_custom.setChecked(True)
    window.custom_dir_edit.setFocus()
    window.seek_to_ms(600)
    qtbot.keyClick(window.custom_dir_edit, Qt.Key.Key_I)
    qtbot.keyClick(window.custom_dir_edit, Qt.Key.Key_O)
    assert window.build_config().trim_start_ms == prev_in
    assert window.build_config().trim_end_ms == prev_out
    assert "i" in window.custom_dir_edit.text().lower()
    window.btn_out_same.setChecked(True)
    window.custom_dir_edit.clear()

    window.ocr_model_combo.setFocus()
    qtbot.keyClick(window.ocr_model_combo, Qt.Key.Key_I)
    qtbot.keyClick(window.ocr_model_combo, Qt.Key.Key_O)
    assert window.build_config().trim_start_ms == prev_in
    assert window.build_config().trim_end_ms == prev_out

    window.spin_conf.setFocus()
    qtbot.keyClick(window.spin_conf, Qt.Key.Key_I)
    qtbot.keyClick(window.spin_conf, Qt.Key.Key_O)
    assert window.build_config().trim_start_ms == prev_in
    assert window.build_config().trim_end_ms == prev_out

    window.review_table.set_events(
        [SubtitleEvent(1, 200, 800, "测试", 0.95, False, _make_png_bytes())]
    )
    edit_item = window.review_table.table.item(0, 4)
    assert edit_item is not None
    window.review_table.table.setCurrentCell(0, 4)
    window.review_table.table.editItem(edit_item)
    editor = window.focusWidget()
    assert editor is not None
    qtbot.keyClick(editor, Qt.Key.Key_I)
    qtbot.keyClick(editor, Qt.Key.Key_O)
    assert window.build_config().trim_start_ms == prev_in
    assert window.build_config().trim_end_ms == prev_out
    qtbot.keyClick(editor, Qt.Key.Key_Escape)
    window.review_table.clear()

    window.btn_clear_trim.click()
    assert window.build_config().trim_start_ms is None
    assert window.build_config().trim_end_ms is None
    assert window.lbl_trim_range.text() == "Full episode"
    assert window.btn_clear_trim.isEnabled() is False

    window.seek_to_ms(320)
    window.btn_set_in.click()
    window.seek_to_ms(1400)
    window.btn_set_out.click()
    window.roi_canvas.set_roi(RoiRect(0.10, 0.72, 0.80, 0.22))

    window.btn_start.click()
    qtbot.waitUntil(lambda: window.btn_export.isEnabled(), timeout=10000)
    assert window.current_result is not None
    assert len(window.current_result.frame_pts_ms) > 0

    captured_ass_kwargs: list[dict[str, object]] = []
    real_export_ass = mw_mod.export_ass

    def spy_export_ass(*args, **kwargs):
        captured_ass_kwargs.append(dict(kwargs))
        return real_export_ass(*args, **kwargs)

    monkeypatch.setattr(mw_mod, "export_ass", spy_export_ass)
    assert window.export_subtitles() is True
    assert len(captured_ass_kwargs) == 1
    assert captured_ass_kwargs[0].get("frame_pts_ms") == window.current_result.frame_pts_ms

    window.load_video(ep2)
    assert window.build_config().trim_start_ms is None
    assert window.build_config().trim_end_ms is None
    assert window.lbl_trim_range.text() == "Full episode"
    assert window.btn_clear_trim.isEnabled() is False
    assert window.frame_slider.trim_range() == (None, None)
    window.close()


def test_main_window_playback_autorepeat_and_keyboard_scrubbing(qtbot, tmp_path: Path):
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "playback_test.mp4"
    _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=1.6)
    fake_ocr = OcrEngine(
        ocr_callable=lambda _img: (
            [[[[0, 0], [80, 0], [80, 24], [0, 24]], "你好世界", 0.95]],
            [0.01],
        )
    )
    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        pipeline=ExtractionPipeline(ocr_engine=fake_ocr),
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)

    assert window.btn_step_back.autoRepeat() is True
    assert window.btn_step_fwd.autoRepeat() is True
    assert window.btn_play_pause.isEnabled() is True
    assert window.btn_play_pause.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert window.frame_slider.focusPolicy() == Qt.FocusPolicy.NoFocus

    start_ms = window._current_frame_ms
    qtbot.keyClick(window, Qt.Key.Key_Right)
    after_right = window._current_frame_ms
    assert after_right > start_ms

    qtbot.keyClick(window, Qt.Key.Key_Period)
    after_period = window._current_frame_ms
    assert after_period > after_right

    qtbot.keyClick(window, Qt.Key.Key_Greater, Qt.KeyboardModifier.ShiftModifier)
    after_gt = window._current_frame_ms
    assert after_gt > after_period

    qtbot.keyClick(window, Qt.Key.Key_Less, Qt.KeyboardModifier.ShiftModifier)
    assert window._current_frame_ms < after_gt

    qtbot.keyClick(window, Qt.Key.Key_Comma)
    qtbot.keyClick(window, Qt.Key.Key_Left)
    assert window._current_frame_ms <= after_right

    qtbot.keyClick(window, Qt.Key.Key_Home)
    assert window._current_frame_ms == window._start_pts_ms
    qtbot.keyClick(window, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    assert window._current_frame_ms >= window._start_pts_ms + 900
    qtbot.keyClick(window, Qt.Key.Key_End)
    end_ms = window._current_frame_ms
    assert end_ms >= window._start_pts_ms + 1000
    qtbot.keyClick(window, Qt.Key.Key_Home)

    qtbot.keyClick(window, Qt.Key.Key_Space)
    assert window._is_playing is True
    t_before = window._current_frame_ms
    window._on_playback_tick()
    window._on_playback_tick()
    assert window._current_frame_ms > t_before

    qtbot.keyClick(window, Qt.Key.Key_Space)
    assert window._is_playing is False

    window._seek_to_end()
    window.start_playback()
    assert window._is_playing is True
    for _ in range(60):
        if not window._is_playing:
            break
        window._on_playback_tick()
    assert window._is_playing is False

    window._seek_to_start()
    window.btn_out_custom.setChecked(True)
    window.custom_dir_edit.setFocus()
    qtbot.keyClick(window.custom_dir_edit, Qt.Key.Key_Space)
    qtbot.keyClick(window.custom_dir_edit, Qt.Key.Key_Period)
    assert window._is_playing is False
    assert window._current_frame_ms == window._start_pts_ms
    window.close()


def test_review_table_jump_sync_nudge_and_flag_reason_auto_clear_in_place(qtbot):
    from muzhen.ui.review_table import ReviewTable

    table = ReviewTable()
    qtbot.addWidget(table)
    table.resize(940, 440)
    table.show()

    ev1 = SubtitleEvent(
        index=1,
        start_ms=1000,
        end_ms=2200,
        text="第一行\n第二行",
        confidence=0.96,
        flagged=False,
        thumbnail_png=_make_png_bytes((40, 200, 40)),
    )
    ev2 = SubtitleEvent(
        index=2,
        start_ms=2500,
        end_ms=3700,
        text="可疑字幕",
        confidence=0.68,
        flagged=True,
        thumbnail_png=_make_png_bytes((40, 40, 220)),
        flag_reason="Low confidence (0.68 < 0.85)",
    )
    ev3 = SubtitleEvent(
        index=3,
        start_ms=4000,
        end_ms=4080,
        text="短",
        confidence=0.71,
        flagged=True,
        thumbnail_png=_make_png_bytes((200, 40, 40)),
        flag_reason="",
    )

    jumps: list[int] = []
    snap_starts: list[bool] = []
    snap_ends: list[bool] = []
    modified_hits: list[bool] = []
    table.jump_requested.connect(jumps.append)
    table.snap_start_requested.connect(lambda: snap_starts.append(True))
    table.snap_end_requested.connect(lambda: snap_ends.append(True))
    table.events_modified.connect(lambda: modified_hits.append(True))

    table.set_frame_step_ms(40)
    table.set_events([ev1, ev2, ev3])

    assert table.table.item(0, 1).text() == "00:00:01.000"
    assert table.table.item(0, 2).text() == "00:00:02.200"
    assert table.table.item(0, 4).text() == r"第一行\N第二行"
    assert table.flag_banner.isVisible() is False
    assert "1.20s" in table.lbl_cue_meta.text()

    table.table.item(0, 4).setText(r"第一行改\N第二行改")
    assert table.events()[0].text == "第一行改\n第二行改"
    assert len(modified_hits) == 1

    table.table.selectRow(1)
    assert table.flag_banner.isVisible() is True
    assert "Low confidence (0.68 < 0.85)" in table.lbl_flag_reason.text()
    assert table.table.item(1, 4).toolTip() == "Low confidence (0.68 < 0.85)"

    table.btn_jump_start.click()
    table.btn_jump_end.click()
    assert jumps == [2500, 3700]

    qtbot.keyClick(table.table, Qt.Key.Key_S, Qt.KeyboardModifier.AltModifier)
    qtbot.keyClick(table.table, Qt.Key.Key_E, Qt.KeyboardModifier.AltModifier)
    assert jumps == [2500, 3700, 2500, 3700]

    table.btn_snap_in.click()
    table.btn_snap_out.click()
    qtbot.keyClick(table.table, Qt.Key.Key_BracketLeft, Qt.KeyboardModifier.ControlModifier)
    qtbot.keyClick(table.table, Qt.Key.Key_BracketRight, Qt.KeyboardModifier.ControlModifier)
    assert len(snap_starts) == 2
    assert len(snap_ends) == 2

    assert table.apply_playhead_to_selected_start(2600) is True
    assert table.events()[1].start_ms == 2600
    assert table.apply_playhead_to_selected_start(4000) is False
    assert table.apply_playhead_to_selected_end(3600) is True
    assert table.events()[1].end_ms == 3600
    assert table.apply_playhead_to_selected_end(2500) is False

    table.btn_nudge_fwd.click()
    assert (table.events()[1].start_ms, table.events()[1].end_ms) == (2640, 3640)
    table.btn_nudge_back.click()
    assert (table.events()[1].start_ms, table.events()[1].end_ms) == (2600, 3600)
    assert table.nudge_selected_timing(-5000) is True
    assert (table.events()[1].start_ms, table.events()[1].end_ms) == (0, 1000)
    assert table.nudge_selected_timing(2500) is True
    assert (table.events()[1].start_ms, table.events()[1].end_ms) == (2500, 3500)

    table.set_filter_mode("flagged_only")
    assert table.table.rowCount() == 2
    assert table.radio_flagged.text() == "Flagged (2)"

    table.table.selectRow(0)
    table.table.item(0, 4).setText("已人工校对")
    assert table.table.rowCount() == 2
    assert table.radio_flagged.text() == "Flagged (1)"
    assert table.events()[1].flagged is False
    assert table.events()[1].flag_reason == ""
    assert table.table.item(0, 0).text() == "2"
    assert table.table.item(0, 4).toolTip() == ""
    assert table.flag_banner.isVisible() is False

    table.table.selectRow(1)
    assert table.flag_banner.isVisible() is True
    assert table.lbl_flag_reason.text() == "Needs review"
    assert bool(table.lbl_cue_meta.property("warning")) is True
    table.btn_mark_ok.click()
    assert table.table.rowCount() == 2
    assert table.radio_flagged.text() == "Flagged (0)"
    assert table.events()[2].flagged is False
    assert table.flag_banner.isVisible() is False

    table.set_filter_mode("all")
    table.set_filter_mode("flagged_only")
    assert table.table.rowCount() == 0


def test_main_window_unsaved_edits_guard_dynamic_export_and_drag_drop(
    qtbot, tmp_path: Path, monkeypatch
):
    from PySide6.QtCore import QMimeData, QPointF, QUrl
    from PySide6.QtGui import QDesktopServices, QDragEnterEvent, QDropEvent
    from PySide6.QtWidgets import QMessageBox
    from muzhen.ui.main_window import MainWindow

    ep1 = tmp_path / "guard_ep1.mp4"
    ep2 = tmp_path / "guard_ep2.mp4"
    _make_synthetic_subtitle_mp4(
        ep1, width=640, height=360, fps=25, duration_sec=1.6, start_pts_ms=2000, cues=((200, 1200, "第一句"),)
    )
    _make_synthetic_subtitle_mp4(
        ep2, width=640, height=360, fps=25, duration_sec=1.0, cues=((200, 800, "第二集"),)
    )

    fake_ocr = OcrEngine(
        ocr_callable=lambda _img: (
            [[[[0, 0], [80, 0], [80, 24], [0, 24]], "第一句", 0.94]],
            [0.01],
        )
    )
    pipeline = ExtractionPipeline(ocr_engine=fake_ocr)
    store = PresetStore(config_dir=tmp_path / "cfg")

    unsaved_prompts: list[bool] = []
    unsaved_allow = {"value": False}

    def fake_unsaved_confirm() -> bool:
        unsaved_prompts.append(True)
        return unsaved_allow["value"]

    window = MainWindow(
        preset_store=store,
        pipeline=pipeline,
        unsaved_confirm_fn=fake_unsaved_confirm,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    assert window.btn_export.text() == "Export .ass + .srt"
    assert window.btn_open_out_dir.isEnabled() is False
    window.chk_srt.setChecked(False)
    assert window.btn_export.text() == "Export .ass"
    window.chk_ass.setChecked(False)
    assert window.btn_export.isEnabled() is False
    window.chk_srt.setChecked(True)
    assert window.btn_export.text() == "Export .srt"
    window.chk_ass.setChecked(True)
    assert window.btn_export.text() == "Export .ass + .srt"

    bad_mime = QMimeData()
    bad_mime.setUrls([QUrl.fromLocalFile(str(tmp_path / "notes.txt"))])
    bad_enter = QDragEnterEvent(
        QPointF(20.0, 20.0),
        Qt.DropAction.CopyAction,
        bad_mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    window.dragEnterEvent(bad_enter)
    assert bad_enter.isAccepted() is False

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(ep1))])
    drag_enter = QDragEnterEvent(
        QPointF(20.0, 20.0),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    window.dragEnterEvent(drag_enter)
    assert drag_enter.isAccepted() is True

    drop_event = QDropEvent(
        QPointF(20.0, 20.0),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    window.dropEvent(drop_event)
    assert drop_event.isAccepted() is True
    assert window._video_path == ep1
    assert window._start_pts_ms == 2000

    window.roi_canvas.set_roi(RoiRect(0.10, 0.72, 0.80, 0.22))
    window.btn_start.click()
    qtbot.waitUntil(lambda: len(window.review_table.events()) > 0, timeout=10000)
    qtbot.waitUntil(lambda: window.btn_export.isEnabled(), timeout=5000)
    assert window._has_unexported_edits is False

    ev0 = window.review_table.events()[0]
    window.review_table.jump_requested.emit(ev0.start_ms)
    assert abs(window._current_frame_ms - (2000 + ev0.start_ms)) <= 60

    window.seek_to_ms(2000 + ev0.start_ms + 80)
    snapped_rel = window._current_rel_ms()
    window.review_table.snap_start_requested.emit()
    assert window.review_table.events()[0].start_ms == snapped_rel
    assert window._has_unexported_edits is True

    window.review_table.table.item(0, 4).setText("第一句手动修正")
    assert window._has_unexported_edits is True

    unsaved_allow["value"] = False
    window.load_video(ep2)
    assert window._video_path == ep1
    assert len(unsaved_prompts) == 1

    window.start_extraction()
    assert window._is_running() is False
    assert len(unsaved_prompts) == 2

    window.close()
    assert window.isVisible() is True
    assert len(unsaved_prompts) == 3

    info_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, title, text: info_calls.append((title, text)),
    )
    window.review_table.table.item(0, 4).setText("   ")
    assert window.export_subtitles() is False
    assert len(info_calls) == 1
    assert not (tmp_path / "guard_ep1.ass").exists()
    assert not (tmp_path / "guard_ep1.srt").exists()

    window.review_table.table.item(0, 4).setText("第一句手动修正")
    assert window.export_subtitles() is True
    assert window._has_unexported_edits is False
    assert window.btn_open_out_dir.isEnabled() is True

    opened_urls: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: (opened_urls.append(url), True)[1])
    window.btn_open_out_dir.click()
    assert len(opened_urls) == 1
    assert Path(opened_urls[0].toLocalFile()) == tmp_path

    prev_prompts = len(unsaved_prompts)
    mime2 = QMimeData()
    mime2.setUrls([QUrl.fromLocalFile(str(ep2))])
    canvas_enter = QDragEnterEvent(
        QPointF(10.0, 10.0),
        Qt.DropAction.CopyAction,
        mime2,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    window.roi_canvas.dragEnterEvent(canvas_enter)
    assert canvas_enter.isAccepted() is True
    canvas_drop = QDropEvent(
        QPointF(10.0, 10.0),
        Qt.DropAction.CopyAction,
        mime2,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    window.roi_canvas.dropEvent(canvas_drop)
    assert canvas_drop.isAccepted() is True
    assert window._video_path == ep2
    assert len(unsaved_prompts) == prev_prompts
    assert window.btn_open_out_dir.isEnabled() is False

    window.close()


def test_review_table_multi_delete_merge_split_and_undo_redo(qtbot):
    from PySide6.QtCore import QItemSelectionModel
    from PySide6.QtWidgets import QAbstractItemView
    from muzhen.ui.review_table import ReviewTable

    table = ReviewTable()
    qtbot.addWidget(table)
    table.resize(980, 440)
    table.show()

    assert table.table.selectionMode() == QAbstractItemView.SelectionMode.ExtendedSelection
    triggers = table.table.editTriggers()
    assert bool(triggers & QAbstractItemView.EditTrigger.DoubleClicked)
    assert bool(triggers & QAbstractItemView.EditTrigger.EditKeyPressed)
    assert not bool(triggers & QAbstractItemView.EditTrigger.AnyKeyPressed)
    assert table.btn_nudge_back.autoRepeat() is True
    assert table.btn_nudge_fwd.autoRepeat() is True
    assert table.can_undo() is False
    assert table.can_redo() is False
    assert table.btn_undo.isEnabled() is False
    assert table.btn_redo.isEnabled() is False

    thumb1 = _make_png_bytes((30, 180, 30))
    thumb2 = _make_png_bytes((30, 30, 180))
    thumb3 = _make_png_bytes((180, 30, 30))
    thumb4 = _make_png_bytes((180, 180, 30))

    ev1 = SubtitleEvent(1, 500, 1500, "我们今天一起去吃饭", 0.96, False, thumb1)
    ev2 = SubtitleEvent(2, 1550, 2400, "我们今天一起去吃", 0.82, True, thumb2, "Low confidence")
    ev3 = SubtitleEvent(3, 3000, 3900, "第一句", 0.85, False, thumb3)
    ev4 = SubtitleEvent(4, 4000, 5000, "第二句", 0.95, False, thumb4)
    table.set_events([ev1, ev2, ev3, ev4])

    def _select_rows(rows: list[int]) -> None:
        sel = table.table.selectionModel()
        sel.clearSelection()
        flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
        for r in rows:
            idx = table.table.model().index(r, 0)
            sel.select(idx, flags)
        if rows:
            table.table.setCurrentCell(rows[-1], 0, QItemSelectionModel.SelectionFlag.NoUpdate)

    _select_rows([0, 2])
    assert table.btn_merge.isEnabled() is False
    assert table.merge_selected_rows() is False
    assert len(table.events()) == 4

    assert table.delete_selected_rows() is True
    assert [(e.index, e.text) for e in table.events()] == [
        (1, "我们今天一起去吃"),
        (2, "第二句"),
    ]
    assert table.can_undo() is True
    assert table.btn_undo.isEnabled() is True

    table.table.setFocus()
    qtbot.keyClick(table.table, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    restored = table.events()
    assert [(e.index, e.text) for e in restored] == [
        (1, "我们今天一起去吃饭"),
        (2, "我们今天一起去吃"),
        (3, "第一句"),
        (4, "第二句"),
    ]
    assert restored[0].thumbnail_png is thumb1
    assert restored[1].thumbnail_png is thumb2
    assert restored[2].thumbnail_png is thumb3
    assert restored[3].thumbnail_png is thumb4
    assert table.can_redo() is True

    qtbot.keyClick(table.table, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    assert len(table.events()) == 2
    qtbot.keyClick(table.table, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert len(table.events()) == 4

    _select_rows([0, 1])
    assert table.btn_merge.isEnabled() is True
    qtbot.keyClick(table.table, Qt.Key.Key_M, Qt.KeyboardModifier.ControlModifier)
    after_dup_merge = table.events()
    assert len(after_dup_merge) == 3
    assert after_dup_merge[0].start_ms == 500
    assert after_dup_merge[0].end_ms == 2400
    assert after_dup_merge[0].text == "我们今天一起去吃饭"
    assert after_dup_merge[0].confidence == pytest.approx(0.96)
    assert after_dup_merge[0].thumbnail_png is thumb1
    assert [e.index for e in after_dup_merge] == [1, 2, 3]

    assert table.undo() is True
    assert len(table.events()) == 4
    assert table.events()[1].thumbnail_png is thumb2

    _select_rows([2, 3])
    assert table.merge_selected_rows() is True
    after_distinct_merge = table.events()
    assert len(after_distinct_merge) == 3
    merged_cue = after_distinct_merge[2]
    assert merged_cue.start_ms == 3000
    assert merged_cue.end_ms == 5000
    assert merged_cue.text == "第一句\n第二句"
    assert merged_cue.confidence == pytest.approx(0.95)
    assert merged_cue.thumbnail_png is thumb4
    assert merged_cue.flagged is False

    _select_rows([2])
    assert table.btn_split.isEnabled() is True
    assert table.split_selected_row(playhead_rel_ms=3650) is True
    after_split = table.events()
    assert len(after_split) == 4
    assert (after_split[2].start_ms, after_split[2].end_ms, after_split[2].text) == (3000, 3650, "第一句")
    assert (after_split[3].start_ms, after_split[3].end_ms, after_split[3].text) == (3650, 5000, "第二句")
    assert after_split[2].thumbnail_png is thumb4
    assert after_split[3].thumbnail_png is thumb4

    _select_rows([0])
    assert table.split_selected_row(playhead_rel_ms=100) is True
    after_mid = table.events()
    assert len(after_mid) == 5
    assert (after_mid[0].start_ms, after_mid[0].end_ms, after_mid[0].text) == (500, 1000, "我们今天一起去吃饭")
    assert (after_mid[1].start_ms, after_mid[1].end_ms, after_mid[1].text) == (1000, 1500, "我们今天一起去吃饭")
    assert after_mid[0].thumbnail_png is thumb1
    assert after_mid[1].thumbnail_png is thumb1

    qtbot.keyClick(table.table, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert len(table.events()) == 4
    qtbot.keyClick(
        table.table,
        Qt.Key.Key_Z,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
    )
    assert len(table.events()) == 5
    assert table.events()[0].thumbnail_png is thumb1
    assert table.events()[1].thumbnail_png is thumb1

    table.set_events([SubtitleEvent(1, 1000, 1001, "极短", 0.90, False, thumb1)])
    assert table.btn_split.isEnabled() is False
    assert table.split_selected_row() is False


def test_review_table_find_replace_all_undoable_and_template_style_selector(
    qtbot, tmp_path: Path, monkeypatch
):
    from PySide6.QtWidgets import QAbstractItemView
    import muzhen.ui.main_window as mw_mod
    from muzhen.ui.main_window import MainWindow
    from muzhen.ui.review_table import ReviewTable

    table = ReviewTable()
    qtbot.addWidget(table)
    table.resize(980, 440)
    table.show()

    assert not bool(table.table.editTriggers() & QAbstractItemView.EditTrigger.AnyKeyPressed)
    assert table.find_bar.isVisible() is False

    thumb = _make_png_bytes((90, 160, 220))
    table.set_events(
        [
            SubtitleEvent(1, 100, 900, "萧炎向前一步", 0.96, False, thumb),
            SubtitleEvent(2, 1000, 1800, "普通对白", 0.95, False, thumb),
            SubtitleEvent(3, 2000, 2900, "萧炎大喝一声", 0.72, True, thumb, "Low confidence"),
            SubtitleEvent(4, 3000, 3900, "又是萧炎", 0.75, True, thumb, "Suspicious chars"),
        ]
    )

    table.table.setFocus()
    qtbot.keyClick(table.table, Qt.Key.Key_F, Qt.KeyboardModifier.ControlModifier)
    assert table.find_bar.isVisible() is True

    table.find_edit.setText("萧炎")
    assert table.find_next() is True
    assert table.selected_event() is not None and table.selected_event().index == 3
    assert table.find_next() is True
    assert table.selected_event().index == 4
    assert table.find_prev() is True
    assert table.selected_event().index == 3

    qtbot.keyClick(table.table, Qt.Key.Key_H, Qt.KeyboardModifier.ControlModifier)
    assert table.find_bar.isVisible() is True
    table.replace_edit.setText("药老")
    assert table.replace_current() is True
    assert table.events()[2].text == "药老大喝一声"
    assert table.events()[2].flagged is False

    assert table.undo() is True
    assert table.events()[2].text == "萧炎大喝一声"
    assert table.events()[2].flagged is True

    modified_calls: list[bool] = []
    table.events_modified.connect(lambda: modified_calls.append(True))
    count = table.replace_all()
    assert count == 3
    assert [e.text for e in table.events()] == [
        "药老向前一步",
        "普通对白",
        "药老大喝一声",
        "又是药老",
    ]
    assert table.events()[2].flagged is True
    assert table.events()[2].flag_reason == "Low confidence"
    assert table.events()[3].flagged is False
    assert table.events()[3].flag_reason == ""
    assert len(modified_calls) == 1

    table.table.selectRow(2)
    assert table.mark_selected_ok() is True
    assert table.events()[2].flagged is False
    assert table.events()[2].flag_reason == ""
    assert table.undo() is True
    assert table.events()[2].flagged is True
    assert table.events()[2].flag_reason == "Low confidence"

    assert table.undo() is True
    assert [e.text for e in table.events()] == [
        "萧炎向前一步",
        "普通对白",
        "萧炎大喝一声",
        "又是萧炎",
    ]
    assert table.events()[2].flagged is True
    assert table.events()[3].flagged is True

    qtbot.keyClick(table.find_edit, Qt.Key.Key_Escape)
    assert table.find_bar.isVisible() is False

    video_path = tmp_path / "style_ep.mp4"
    _make_synthetic_subtitle_mp4(
        video_path,
        width=640,
        height=360,
        fps=25,
        duration_sec=1.6,
        cues=((200, 1400, "第一行\n第二行"),),
    )

    fake_ocr = OcrEngine(
        ocr_callable=lambda _img: (
            [[[[0, 0], [80, 0], [80, 24], [0, 24]], "第一行\n第二行", 0.95]],
            [0.01],
        )
    )
    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        pipeline=ExtractionPipeline(ocr_engine=fake_ocr),
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    assert not hasattr(window, "ass_style_row_widget")

    window.load_video(video_path)
    window.roi_canvas.set_roi(RoiRect(0.10, 0.72, 0.80, 0.22))
    window.btn_start.click()
    qtbot.waitUntil(lambda: window.btn_export.isEnabled(), timeout=10000)

    ev0 = window.review_table.events()[0]
    target_split = (ev0.start_ms + ev0.end_ms) // 2 + 80
    if not (ev0.start_ms < target_split < ev0.end_ms):
        target_split = (ev0.start_ms + ev0.end_ms) // 2
    window.seek_to_ms(window._start_pts_ms + target_split)
    actual_rel = window._current_rel_ms()
    assert ev0.start_ms < actual_rel < ev0.end_ms

    window.review_table.table.selectRow(0)
    window.review_table.table.setFocus()
    qtbot.keyClick(window.review_table.table, Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
    split_events = window.review_table.events()
    assert len(split_events) == 2
    assert split_events[0].end_ms == actual_rel
    assert split_events[1].start_ms == actual_rel

    captured_kwargs: list[dict[str, object]] = []
    real_export_ass = mw_mod.export_ass

    def spy_export_ass(*args, **kwargs):
        captured_kwargs.append(dict(kwargs))
        return real_export_ass(*args, **kwargs)

    monkeypatch.setattr(mw_mod, "export_ass", spy_export_ass)
    assert window.export_subtitles() is True
    assert len(captured_kwargs) == 1

    ass_content = (tmp_path / "style_ep.ass").read_text(encoding="utf-8")
    assert "Dialogue:" in ass_content
    window.close()


def test_transport_and_trim_shortcuts_work_when_review_table_has_focus(qtbot, tmp_path: Path):
    from PySide6.QtWidgets import QAbstractItemView
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "focus_transport.mp4"
    _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=2.0)

    window = MainWindow(preset_store=PresetStore(config_dir=tmp_path / "cfg"))
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)

    hint = window.minimumSizeHint()
    assert hint.width() <= 1280
    assert hint.height() <= 672

    for ctrl in (
        window.btn_test_frame,
        window.btn_browse_video,
        window.btn_export,
        window.review_table.radio_all,
        window.review_table.radio_flagged,
    ):
        assert ctrl.focusPolicy() == Qt.FocusPolicy.NoFocus

    thumb = _make_png_bytes((60, 140, 220))
    window.review_table.set_events(
        [
            SubtitleEvent(1, 200, 600, "第一行", 0.95, False, thumb),
            SubtitleEvent(2, 700, 1100, "第二行", 0.95, False, thumb),
            SubtitleEvent(3, 1200, 1600, "第三行", 0.95, False, thumb),
        ]
    )
    window.review_table.table.selectRow(0)
    window.review_table.table.setFocus()

    start_ms = window._current_frame_ms
    qtbot.keyClick(window.review_table.table, Qt.Key.Key_Right)
    after_right = window._current_frame_ms
    assert after_right > start_ms

    qtbot.keyClick(window.review_table.table, Qt.Key.Key_Period)
    after_period = window._current_frame_ms
    assert after_period > after_right

    qtbot.keyClick(
        window.review_table.table,
        Qt.Key.Key_Greater,
        Qt.KeyboardModifier.ShiftModifier,
    )
    after_gt = window._current_frame_ms
    assert after_gt > after_period

    qtbot.keyClick(
        window.review_table.table,
        Qt.Key.Key_Less,
        Qt.KeyboardModifier.ShiftModifier,
    )
    assert window._current_frame_ms < after_gt

    qtbot.keyClick(window.review_table.table, Qt.Key.Key_Comma)
    qtbot.keyClick(window.review_table.table, Qt.Key.Key_Left)
    assert window._current_frame_ms <= after_right

    qtbot.keyClick(window.review_table.table, Qt.Key.Key_Home)
    assert window._current_frame_ms == window._start_pts_ms
    qtbot.keyClick(
        window.review_table.table,
        Qt.Key.Key_Right,
        Qt.KeyboardModifier.ShiftModifier,
    )
    assert window._current_frame_ms >= window._start_pts_ms + 900
    qtbot.keyClick(window.review_table.table, Qt.Key.Key_End)
    assert window._current_frame_ms >= window._start_pts_ms + 1400

    window.seek_to_ms(window._start_pts_ms + 400)
    qtbot.keyClick(window.review_table.table, Qt.Key.Key_I)
    assert window.build_config().trim_start_ms is not None
    assert abs(window.build_config().trim_start_ms - 400) <= 60

    window.seek_to_ms(window._start_pts_ms + 1400)
    qtbot.keyClick(window.review_table.table, Qt.Key.Key_O)
    assert window.build_config().trim_end_ms is not None
    assert abs(window.build_config().trim_end_ms - 1400) <= 60

    qtbot.keyClick(window.review_table.table, Qt.Key.Key_Home)
    qtbot.keyClick(window.review_table.table, Qt.Key.Key_Space)
    assert window._is_playing is True
    qtbot.keyClick(window.review_table.table, Qt.Key.Key_Space)
    assert window._is_playing is False

    window.review_table.table.selectRow(0)
    qtbot.keyClick(window.review_table.table, Qt.Key.Key_Down)
    assert window.review_table.selected_event() is not None
    assert window.review_table.selected_event().index == 2
    qtbot.keyClick(window.review_table.table, Qt.Key.Key_Up)
    assert window.review_table.selected_event().index == 1

    prev_in = window.build_config().trim_start_ms
    prev_out = window.build_config().trim_end_ms
    window.seek_to_ms(window._start_pts_ms + 800)
    window.review_table.open_find_bar(focus_replace=False)
    qtbot.keyClick(window.review_table.find_edit, Qt.Key.Key_Space)
    qtbot.keyClick(window.review_table.find_edit, Qt.Key.Key_I)
    qtbot.keyClick(window.review_table.find_edit, Qt.Key.Key_O)
    assert window._is_playing is False
    assert window.build_config().trim_start_ms == prev_in
    assert window.build_config().trim_end_ms == prev_out
    assert window.review_table.find_edit.text().lower() == " io"
    window.review_table.close_find_bar()

    item = window.review_table.table.item(0, 4)
    assert item is not None
    window.review_table.table.setCurrentCell(0, 4)
    window.review_table.table.editItem(item)
    assert window.review_table.table.state() == QAbstractItemView.State.EditingState
    editor = window.focusWidget()
    assert editor is not None
    qtbot.keyClick(editor, Qt.Key.Key_Space)
    qtbot.keyClick(editor, Qt.Key.Key_I)
    qtbot.keyClick(editor, Qt.Key.Key_O)
    assert window._is_playing is False
    assert window.build_config().trim_start_ms == prev_in
    assert window.build_config().trim_end_ms == prev_out
    qtbot.keyClick(editor, Qt.Key.Key_Escape)
    window.close()


def test_nudge_uses_exact_frame_pts_ms_and_exports_1_frame_step_on_ntsc(qtbot, tmp_path: Path):
    from muzhen.ui.review_table import ReviewTable, parse_subtitle_time

    frame_pts_ms = [int(round(i * 1000.0 * 1001.0 / 24000.0)) for i in range(60)]

    table = ReviewTable()
    qtbot.addWidget(table)
    table.resize(900, 400)
    table.show()

    table.set_frame_step_ms(42)
    table.set_frame_pts_ms(frame_pts_ms)
    table.set_events(
        [
            SubtitleEvent(
                index=1,
                start_ms=frame_pts_ms[10],
                end_ms=frame_pts_ms[22],
                text="精确帧微调",
                confidence=0.95,
                flagged=False,
                thumbnail_png=_make_png_bytes(),
            )
        ]
    )

    def _exported_visible_frames(ass_file: Path) -> list[int]:
        export_ass(
            table.events(),
            ass_file,
            video_width=1920,
            video_height=1080,
            frame_pts_ms=frame_pts_ms,
        )
        dialogue = next(
            line for line in ass_file.read_text(encoding="utf-8").splitlines()
            if line.startswith("Dialogue:")
        )
        parts = dialogue.split(",", 3)
        start_ms_ass = parse_subtitle_time(parts[1])
        end_ms_ass = parse_subtitle_time(parts[2])
        assert start_ms_ass is not None and end_ms_ass is not None
        return [
            idx
            for idx, pts in enumerate(frame_pts_ms)
            if start_ms_ass <= pts < end_ms_ass
        ]

    assert _exported_visible_frames(tmp_path / "step0.ass") == list(range(10, 22))

    for step in range(1, 13):
        assert table.nudge_selected_timing(+1) is True
        ev = table.events()[0]
        assert (ev.start_ms, ev.end_ms) == (frame_pts_ms[10 + step], frame_pts_ms[22 + step])
        assert _exported_visible_frames(tmp_path / f"step_{step}.ass") == list(
            range(10 + step, 22 + step)
        )

    assert table.nudge_selected_timing(-1) is True
    ev = table.events()[0]
    assert (ev.start_ms, ev.end_ms) == (frame_pts_ms[21], frame_pts_ms[33])
    assert _exported_visible_frames(tmp_path / "step_back.ass") == list(range(21, 33))

    table.set_events(
        [
            SubtitleEvent(
                index=1,
                start_ms=frame_pts_ms[-3],
                end_ms=frame_pts_ms[-1],
                text="尾帧测试",
                confidence=0.95,
                flagged=False,
                thumbnail_png=_make_png_bytes(),
            )
        ]
    )
    assert table.nudge_selected_timing(+1) is True
    tail_ev = table.events()[0]
    assert tail_ev.start_ms == frame_pts_ms[-2]
    assert tail_ev.end_ms > frame_pts_ms[-1]
    assert table.nudge_selected_timing(-1) is True
    tail_back = table.events()[0]
    assert (tail_back.start_ms, tail_back.end_ms) == (frame_pts_ms[-3], frame_pts_ms[-1])

    table.set_frame_pts_ms(None)
    before_s, before_e = table.events()[0].start_ms, table.events()[0].end_ms
    assert table.nudge_selected_timing(+1) is True
    assert (table.events()[0].start_ms, table.events()[0].end_ms) == (
        before_s + 42,
        before_e + 42,
    )


def test_active_cell_editor_commits_cleanly_before_nofocus_toolbar_ops_and_close(
    qtbot, tmp_path: Path
):
    from PySide6.QtWidgets import QAbstractItemView, QLineEdit
    from muzhen.ui.main_window import MainWindow
    from muzhen.ui.review_table import ReviewTable

    table = ReviewTable()
    qtbot.addWidget(table)
    table.resize(900, 420)
    table.show()
    table.set_frame_step_ms(40)
    thumb = _make_png_bytes()
    table.set_events(
        [
            SubtitleEvent(1, 500, 1200, "OLD_0", 0.95, False, thumb),
            SubtitleEvent(2, 1500, 2200, "OLD_1", 0.95, False, thumb),
        ]
    )

    def _open_editor_and_type(row: int, new_text: str) -> None:
        item = table.table.item(row, 4)
        assert item is not None
        table.table.setCurrentCell(row, 4)
        table.table.editItem(item)
        assert table.table.state() == QAbstractItemView.State.EditingState
        editors = table.table.viewport().findChildren(QLineEdit)
        assert editors
        editors[-1].setText(new_text)

    _open_editor_and_type(0, "EDITED")
    assert table.undo() is True
    assert table.table.state() != QAbstractItemView.State.EditingState
    assert [e.text for e in table.events()] == ["OLD_0", "OLD_1"]
    assert table.redo() is True
    assert [e.text for e in table.events()] == ["EDITED", "OLD_1"]

    assert table.btn_undo.isEnabled() is True
    _open_editor_and_type(0, "EDITED_TWICE")
    table.btn_undo.click()
    assert table.table.state() != QAbstractItemView.State.EditingState
    assert [e.text for e in table.events()] == ["EDITED", "OLD_1"]

    _open_editor_and_type(0, "EDITED_NUDGE")
    table.btn_nudge_fwd.click()
    assert table.table.state() != QAbstractItemView.State.EditingState
    assert table.events()[0].text == "EDITED_NUDGE"
    assert (table.events()[0].start_ms, table.events()[0].end_ms) == (540, 1240)
    assert table.events()[1].text == "OLD_1"

    _open_editor_and_type(0, "TO_DELETE")
    table.btn_delete_row.click()
    assert table.table.state() != QAbstractItemView.State.EditingState
    assert [e.text for e in table.events()] == ["OLD_1"]

    ep = tmp_path / "editor_guard.mp4"
    _make_synthetic_subtitle_mp4(ep, duration_sec=1.2, cues=((200, 900, "原始字幕"),))
    fake_ocr = OcrEngine(
        ocr_callable=lambda _img: (
            [[[[0, 0], [80, 0], [80, 24], [0, 24]], "原始字幕", 0.95]],
            [0.01],
        )
    )
    unsaved_prompts: list[bool] = []
    unsaved_allow = {"value": False}

    def fake_unsaved_confirm() -> bool:
        unsaved_prompts.append(True)
        return unsaved_allow["value"]

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        pipeline=ExtractionPipeline(ocr_engine=fake_ocr),
        unsaved_confirm_fn=fake_unsaved_confirm,
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)
    window.roi_canvas.set_roi(RoiRect(0.10, 0.72, 0.80, 0.22))
    window.btn_start.click()
    qtbot.waitUntil(lambda: window.btn_export.isEnabled(), timeout=10000)
    assert window._has_unexported_edits is False

    item = window.review_table.table.item(0, 4)
    assert item is not None
    window.review_table.table.setCurrentCell(0, 4)
    window.review_table.table.editItem(item)
    assert window.review_table.table.state() == QAbstractItemView.State.EditingState
    editors = window.review_table.table.viewport().findChildren(QLineEdit)
    assert editors
    editors[-1].setText("未回车修改")

    window.close()
    assert len(unsaved_prompts) == 1
    assert window.isVisible() is True
    assert window.review_table.table.state() != QAbstractItemView.State.EditingState
    assert window.review_table.events()[0].text == "未回车修改"

    item = window.review_table.table.item(0, 4)
    assert item is not None
    window.review_table.table.setCurrentCell(0, 4)
    window.review_table.table.editItem(item)
    editors = window.review_table.table.viewport().findChildren(QLineEdit)
    assert editors
    editors[-1].setText("导出前自动提交")

    assert window.export_subtitles() is True
    assert window.review_table.table.state() != QAbstractItemView.State.EditingState
    assert "导出前自动提交" in (tmp_path / "editor_guard.srt").read_text(encoding="utf-8")
    assert window._has_unexported_edits is False
    window.close()


def test_autorepeat_nudge_coalesces_into_single_undo_step_and_undo_to_clean_clears_dirty(
    qtbot, tmp_path: Path
):
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "coalesce_ep.mp4"
    _make_synthetic_subtitle_mp4(ep, duration_sec=1.4, cues=((200, 1000, "连按微调"),))
    fake_ocr = OcrEngine(
        ocr_callable=lambda _img: (
            [[[[0, 0], [80, 0], [80, 24], [0, 24]], "连按微调", 0.95]],
            [0.01],
        )
    )
    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        pipeline=ExtractionPipeline(ocr_engine=fake_ocr),
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)
    window.roi_canvas.set_roi(RoiRect(0.10, 0.72, 0.80, 0.22))
    window.btn_start.click()
    qtbot.waitUntil(lambda: window.btn_export.isEnabled(), timeout=10000)

    dirty_events: list[bool] = []
    window.review_table.dirty_changed.connect(dirty_events.append)

    assert window._has_unexported_edits is False
    orig_start = window.review_table.events()[0].start_ms
    orig_end = window.review_table.events()[0].end_ms
    assert len(window.review_table._undo_stack) == 0

    for _ in range(10):
        assert window.review_table.nudge_selected_timing(+1) is True

    assert len(window.review_table._undo_stack) == 1
    assert window.review_table.events()[0].start_ms > orig_start
    assert window._has_unexported_edits is True
    assert dirty_events[-1] is True

    assert window.review_table.undo() is True
    assert (
        window.review_table.events()[0].start_ms,
        window.review_table.events()[0].end_ms,
    ) == (orig_start, orig_end)
    assert window._has_unexported_edits is False
    assert dirty_events[-1] is False

    assert window.review_table.redo() is True
    assert window._has_unexported_edits is True
    assert window.export_subtitles() is True
    assert window._has_unexported_edits is False
    assert window.review_table.undo() is True
    assert window._has_unexported_edits is True
    assert window.review_table.redo() is True
    assert window._has_unexported_edits is False
    window.close()


def test_review_table_minor_polish_cloning_find_status_multiselection_and_overlap(qtbot):
    from PySide6.QtCore import QItemSelectionModel
    from muzhen.ui.review_table import ReviewTable

    table = ReviewTable()
    qtbot.addWidget(table)
    table.resize(960, 440)
    table.show()

    thumb = _make_png_bytes()
    ev0 = SubtitleEvent(1, 500, 1200, "长剑出鞘", 0.96, False, thumb)
    ev1 = SubtitleEvent(2, 1300, 2000, "普通台词", 0.94, False, thumb)
    ev2 = SubtitleEvent(3, 2100, 2800, "断剑重铸", 0.72, True, thumb, "Low confidence")

    table.set_events([ev0, ev1, ev2])
    assert table.events()[0] is not ev0
    table.table.item(0, 4).setText("长剑已改")
    assert ev0.text == "长剑出鞘"
    assert table.events()[0].text == "长剑已改"

    table.open_find_bar(focus_replace=False)
    table.find_edit.setText("剑")
    table.table.selectRow(2)
    assert table.lbl_find_status.text() == "2/2"
    table.table.selectRow(1)
    assert table.lbl_find_status.text() == "0/2"
    table.table.selectRow(0)
    assert table.lbl_find_status.text() == "1/2"
    table.close_find_bar()

    single_row_buttons = (
        table.btn_jump_start,
        table.btn_jump_end,
        table.btn_snap_in,
        table.btn_snap_out,
        table.btn_nudge_back,
        table.btn_nudge_fwd,
        table.btn_mark_ok,
    )
    table.table.selectRow(2)
    assert all(btn.isEnabled() for btn in single_row_buttons)

    sel = table.table.selectionModel()
    sel.clearSelection()
    flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
    sel.select(table.table.model().index(0, 0), flags)
    sel.select(table.table.model().index(1, 0), flags)
    table.table.setCurrentCell(1, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
    assert all(not btn.isEnabled() for btn in single_row_buttons)

    table.set_events(
        [
            SubtitleEvent(1, 5000, 6000, "后段", 0.95, False, thumb),
            SubtitleEvent(2, 1000, 2000, "前段", 0.95, False, thumb),
        ]
    )
    table.table.selectRow(0)
    assert "Overlap" not in table.lbl_cue_meta.text()
    table.table.selectRow(1)
    assert "Overlap" not in table.lbl_cue_meta.text()

    table.set_events(
        [
            SubtitleEvent(1, 1000, 2000, "甲", 0.95, False, thumb),
            SubtitleEvent(2, 2000, 3000, "乙", 0.95, False, thumb),
        ]
    )
    table.table.selectRow(0)
    assert "Overlap" not in table.lbl_cue_meta.text()
    table.table.selectRow(1)
    assert "Overlap" not in table.lbl_cue_meta.text()

    table.set_events(
        [
            SubtitleEvent(1, 1000, 2000, "甲", 0.95, False, thumb),
            SubtitleEvent(2, 5000, 6000, "丙", 0.95, False, thumb),
            SubtitleEvent(3, 1500, 2500, "乙", 0.95, False, thumb),
        ]
    )
    table.table.selectRow(0)
    assert "Overlap" in table.lbl_cue_meta.text()
    table.table.selectRow(1)
    assert "Overlap" not in table.lbl_cue_meta.text()
    table.table.selectRow(2)
    assert "Overlap" in table.lbl_cue_meta.text()


def test_playback_and_step_handle_missing_video_file_gracefully(
    qtbot, tmp_path: Path, monkeypatch
):
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "missing_ep.mp4"
    _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=0.8)

    window = MainWindow(preset_store=PresetStore(config_dir=tmp_path / "cfg"))
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)

    window._close_preview_reader()

    def raise_missing():
        raise FileNotFoundError("video moved away")

    monkeypatch.setattr(window, "_ensure_preview_reader", raise_missing)

    window.start_playback()
    assert window._is_playing is False
    assert "video moved away" in window.status_label.text()

    window.status_label.setText("Ready")
    window._step_frame(1)
    assert window._is_playing is False
    assert "video moved away" in window.status_label.text()

    window.status_label.setText("Ready")
    window._step_frame(-1)
    assert window._is_playing is False
    assert "video moved away" in window.status_label.text()
    window.close()


def test_step_back_uses_read_prev_frame_before_ms_and_eof_step_fwd_does_not_double_decode(
    qtbot, tmp_path: Path, monkeypatch
):
    from muzhen.core.video_reader import VideoReader
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "vfr_eof_ep.mp4"
    _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=0.4)

    window = MainWindow(preset_store=PresetStore(config_dir=tmp_path / "cfg"))
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)

    window._step_frame(1)
    window._step_frame(1)
    before_back_ms = window._current_frame_ms
    assert before_back_ms > window._start_pts_ms

    prev_calls: list[int] = []
    seek_calls: list[int] = []
    iter_calls: list[int] = []
    real_prev = VideoReader.read_prev_frame_before_ms
    real_seek = window.seek_to_ms
    real_iter = VideoReader.iter_full_frames_from_ms

    def spy_prev(self, current_pts_ms: int):
        prev_calls.append(current_pts_ms)
        return real_prev(self, current_pts_ms)

    def spy_seek(target_ms: int):
        seek_calls.append(target_ms)
        return real_seek(target_ms)

    def spy_iter(self, start_raw_ms: int):
        iter_calls.append(start_raw_ms)
        return real_iter(self, start_raw_ms)

    monkeypatch.setattr(VideoReader, "read_prev_frame_before_ms", spy_prev)
    monkeypatch.setattr(window, "seek_to_ms", spy_seek)
    monkeypatch.setattr(VideoReader, "iter_full_frames_from_ms", spy_iter)

    window._step_frame(-1)
    assert prev_calls == [before_back_ms]
    assert seek_calls == []
    assert window._current_frame_ms < before_back_ms
    assert window._at_eof is False

    for _ in range(30):
        window._step_frame(1)
        if window._at_eof:
            break
    assert window._at_eof is True
    assert seek_calls == []

    iter_count_at_eof = len(iter_calls)
    window._step_frame(1)
    assert seek_calls == []
    assert len(iter_calls) == iter_count_at_eof

    window._duration_ms = (window._current_frame_ms - window._start_pts_ms) + 5000
    window.start_playback()
    assert window._is_playing is True
    assert window._at_eof is False
    assert iter_calls[-1] == window._start_pts_ms
    window.stop_playback()
    window.close()


def test_roi_canvas_disabled_during_extraction_and_retiring_thread_recovery(
    qtbot, tmp_path: Path, monkeypatch
):
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "lock_style_ep.mp4"
    _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=1.0)

    ocr_entered = threading.Event()
    release_ocr = threading.Event()

    def slow_ocr(_img: np.ndarray):
        ocr_entered.set()
        release_ocr.wait(timeout=5.0)
        return ([[[[0, 0], [80, 0], [80, 24], [0, 24]], "锁定画布", 0.95]], [0.01])

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        pipeline=ExtractionPipeline(ocr_engine=OcrEngine(ocr_callable=slow_ocr)),
        unsaved_confirm_fn=lambda: True,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)

    assert window.roi_canvas.isEnabled() is True

    try:
        window.btn_start.click()
        assert ocr_entered.wait(timeout=5.0)
        assert window.roi_canvas.isEnabled() is False
        assert window.btn_start.isEnabled() is False
        assert window.btn_test_frame.isEnabled() is False
    finally:
        release_ocr.set()
    qtbot.waitUntil(lambda: window.btn_start.isEnabled(), timeout=8000)
    assert window.roi_canvas.isEnabled() is True

    from PySide6.QtCore import QThread

    dummy_retiring = QThread(window)
    running_checks = {"remaining": 2}
    monkeypatch.setattr(
        dummy_retiring,
        "isRunning",
        lambda: (
            running_checks.__setitem__("remaining", running_checks["remaining"] - 1) or True
            if running_checks["remaining"] > 0
            else False
        ),
    )
    monkeypatch.setattr(dummy_retiring, "wait", lambda *_args: False)
    window._retiring_threads.append(dummy_retiring)
    window.status_label.setText("Cleaning up background worker...")
    window._update_controls_state()
    assert window.btn_start.isEnabled() is False
    assert window.btn_test_frame.isEnabled() is False
    assert window.roi_canvas.isEnabled() is False

    dummy_retiring.finished.connect(window._on_retiring_thread_finished)
    dummy_retiring.finished.emit()
    assert dummy_retiring in window._retiring_threads
    qtbot.waitUntil(lambda: dummy_retiring not in window._retiring_threads, timeout=2000)
    assert window.status_label.text() == "Ready"
    assert window.btn_start.isEnabled() is True
    assert window.btn_test_frame.isEnabled() is True
    assert window.roi_canvas.isEnabled() is True
    window.close()


def test_test_current_frame_runs_asynchronously_and_preset_oserror_warns(
    qtbot, tmp_path: Path, monkeypatch
):
    from PySide6.QtWidgets import QMessageBox
    from muzhen.ui.main_window import FrameTestWorker, MainWindow

    ep = tmp_path / "async_frame_ep.mp4"
    _make_synthetic_subtitle_mp4(
        ep,
        width=640,
        height=360,
        fps=25,
        duration_sec=1.0,
        cues=((100, 900, "异步测试"),),
    )

    ocr_started = threading.Event()
    release_ocr = threading.Event()
    ocr_thread_ids: list[int] = []

    def blocking_ocr(_img: np.ndarray):
        ocr_thread_ids.append(threading.get_ident())
        ocr_started.set()
        release_ocr.wait(timeout=5.0)
        return ([[[[0, 0], [80, 0], [80, 24], [0, 24]], "异步测试", 0.96]], [0.01])

    store = PresetStore(config_dir=tmp_path / "cfg")
    pipeline = ExtractionPipeline(ocr_engine=OcrEngine(ocr_callable=blocking_ocr))
    window = MainWindow(
        preset_store=store,
        pipeline=pipeline,
        delete_preset_confirm_fn=lambda _name: True,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)
    window.seek_to_ms(400)

    main_tid = threading.get_ident()
    try:
        t0 = time.perf_counter()
        started = window.test_current_frame()
        call_elapsed = time.perf_counter() - t0

        assert started is True
        assert call_elapsed < 0.5
        assert ocr_started.wait(timeout=5.0)
        assert len(ocr_thread_ids) == 1
        assert ocr_thread_ids[0] != main_tid
        assert window.btn_test_frame.isEnabled() is False
        assert window.btn_start.isEnabled() is False
        assert window.roi_canvas.isEnabled() is False
    finally:
        release_ocr.set()
    qtbot.waitUntil(lambda: window.btn_test_frame.isEnabled(), timeout=5000)
    assert "异步测试" in window.test_result_label.text()
    assert "异步测试" in window.status_label.text()
    assert window.roi_canvas._mask_pixmap is not None
    assert window.roi_canvas.isEnabled() is True

    stale = FrameTestWorker(
        pipeline=pipeline,
        frame_bgr=np.zeros((360, 640, 3), dtype=np.uint8),
        frame_index=0,
        pts_ms=0,
        roi=window.roi_canvas.roi(),
        config=window.build_config(),
    )
    stale.failed.connect(window._on_frame_test_failed)
    stale.failed.emit("stale frame error")
    assert "stale frame error" not in window.test_result_label.text()

    real_test_frame_bgr = pipeline.test_frame_bgr
    monkeypatch.setattr(
        pipeline,
        "test_frame_bgr",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("ocr exploded")),
    )
    assert window.test_current_frame() is True
    qtbot.waitUntil(lambda: window.btn_test_frame.isEnabled(), timeout=5000)
    assert "ocr exploded" in window.status_label.text()
    assert "ocr exploded" in window.test_result_label.text()
    assert window.btn_start.isEnabled() is True
    assert window.roi_canvas.isEnabled() is True
    monkeypatch.setattr(pipeline, "test_frame_bgr", real_test_frame_bgr)

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text: warnings.append((title, text)),
    )

    real_save = store.save
    monkeypatch.setattr(store, "save", lambda _preset: (_ for _ in ()).throw(PermissionError("disk full")))
    assert window.save_preset("FailPreset") is False
    assert len(warnings) == 1
    assert "disk full" in warnings[0][1]

    monkeypatch.setattr(store, "save", real_save)
    assert window.save_preset("RealPreset") is True
    monkeypatch.setattr(store, "delete", lambda _name: (_ for _ in ()).throw(OSError("read-only")))
    assert window.delete_current_preset() is False
    assert len(warnings) == 2
    assert "read-only" in warnings[1][1]

    window.close()


def test_theme_uses_premiere_graphite_tokens_and_active_panel_selectors(qtbot):
    from muzhen.ui.icons import ICON_NAMES, make_icon
    from muzhen.ui.theme import PALETTE_TOKENS, STUDIO_DARK_QSS, build_studio_dark_qss

    assert PALETTE_TOKENS["bg_gutter"] == "#191919"
    assert PALETTE_TOKENS["bg_root"] == "#191919"
    assert PALETTE_TOKENS["bg_panel"] == "#202020"
    assert PALETTE_TOKENS["bg_panel_translucent"] == "rgba(28, 28, 28, 0.68)"
    assert PALETTE_TOKENS["bg_header"] == "#262626"
    assert PALETTE_TOKENS["bg_header_translucent"] == "rgba(38, 38, 38, 0.56)"
    assert PALETTE_TOKENS["bg_control"] == "#2D2D2D"
    assert PALETTE_TOKENS["border_hairline"] == "rgba(255, 255, 255, 0.08)"
    assert PALETTE_TOKENS["accent"] == "#2D8CEB"
    assert PALETTE_TOKENS["accent_fluent"] == "#4CC2FF"
    assert PALETTE_TOKENS["timecode_blue"] == "#3EA6FF"
    assert PALETTE_TOKENS["roi_emerald"] == "#10B981"
    assert PALETTE_TOKENS["media_opaque_bg"] == "#0B0B0B"

    qss = build_studio_dark_qss()
    assert qss == STUDIO_DARK_QSS
    assert 'QFrame[panel="true"][activePanel="true"]' in STUDIO_DARK_QSS
    assert "QFrame#panelHeader" in STUDIO_DARK_QSS
    assert "QLabel#panelTitle" in STUDIO_DARK_QSS
    assert 'QPushButton[variant="toggle"]' in STUDIO_DARK_QSS
    assert "#3EA6FF" in STUDIO_DARK_QSS
    assert "letter-spacing: 0.9px" not in STUDIO_DARK_QSS
    assert "/*" not in STUDIO_DARK_QSS

    assert "sidebar" in ICON_NAMES
    sidebar_icon = make_icon("sidebar")
    assert not sidebar_icon.isNull()
    assert not sidebar_icon.pixmap(16, 16).isNull()


def test_type_a_workbench_three_panes_collapsible_settings_and_active_panel_border(
    qtbot, tmp_path: Path
):
    from PySide6.QtWidgets import QSplitter
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "workbench_ep.mp4"
    _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=1.2)

    window = MainWindow(preset_store=PresetStore(config_dir=tmp_path / "cfg"))
    qtbot.addWidget(window)
    window.show()

    assert isinstance(window.workbench_splitter, QSplitter)
    assert window.workbench_splitter.orientation() == Qt.Orientation.Horizontal
    assert window.workbench_splitter.handleWidth() == 6
    assert window.workbench_splitter.childrenCollapsible() is False
    assert window.workbench_splitter.count() == 3
    assert window.workbench_splitter.widget(0) is window.settings_panel
    assert window.workbench_splitter.widget(1) is window.monitor_panel
    assert window.workbench_splitter.widget(2) is window.subtitles_panel

    for pane in (window.settings_panel, window.monitor_panel, window.subtitles_panel):
        assert bool(pane.property("panel")) is True

    assert bool(window.monitor_panel.property("activePanel")) is True
    assert bool(window.settings_panel.property("activePanel")) is False
    assert bool(window.subtitles_panel.property("activePanel")) is False

    assert window.btn_toggle_settings.isCheckable() is True
    assert window.btn_toggle_settings.isChecked() is True
    assert window.btn_toggle_settings.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert window.btn_toggle_settings.property("variant") == "toggle"
    assert window.settings_panel.isVisible() is True

    expanded_hint = window.minimumSizeHint()
    assert expanded_hint.width() <= 1280
    assert expanded_hint.height() <= 672

    window.btn_toggle_settings.click()
    assert window.btn_toggle_settings.isChecked() is False
    assert window.settings_panel.isVisible() is False
    collapsed_hint = window.minimumSizeHint()
    assert collapsed_hint.width() <= 1280
    assert collapsed_hint.height() <= 672

    window.btn_toggle_settings.click()
    assert window.btn_toggle_settings.isChecked() is True
    assert window.settings_panel.isVisible() is True
    restored_hint = window.minimumSizeHint()
    assert restored_hint.width() <= 1280
    assert restored_hint.height() <= 672

    window.review_table.table.setFocus()
    qtbot.waitUntil(
        lambda: bool(window.subtitles_panel.property("activePanel")) is True,
        timeout=2000,
    )
    assert bool(window.monitor_panel.property("activePanel")) is False
    assert bool(window.settings_panel.property("activePanel")) is False

    window.spin_conf.setFocus()
    qtbot.waitUntil(
        lambda: bool(window.settings_panel.property("activePanel")) is True,
        timeout=2000,
    )
    assert bool(window.monitor_panel.property("activePanel")) is False
    assert bool(window.subtitles_panel.property("activePanel")) is False

    qtbot.mousePress(window.btn_play_pause, Qt.MouseButton.LeftButton)
    qtbot.mouseRelease(window.btn_play_pause, Qt.MouseButton.LeftButton)
    assert bool(window.monitor_panel.property("activePanel")) is True
    assert bool(window.settings_panel.property("activePanel")) is False
    assert bool(window.subtitles_panel.property("activePanel")) is False

    window.load_video(ep)
    window.seek_to_ms(400)
    assert f"· #{window._current_frame_index}" in window.time_label.text()
    assert window._current_frame_index > 0

    window.close()


def test_ui_is_100_percent_english_without_vietnamese_diacritics(qtbot, tmp_path: Path):
    import re
    from PySide6.QtWidgets import (
        QAbstractButton,
        QComboBox,
        QLabel,
        QLineEdit,
        QTabBar,
        QWidget,
    )
    from muzhen import __version__
    from muzhen.core.models import ExtractConfig, OcrSegment
    from muzhen.core.postprocess import postprocess_segments
    from muzhen.ui.main_window import MainWindow

    vi_diacritic_re = re.compile(
        r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
        r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
    )

    window = MainWindow(preset_store=PresetStore(config_dir=tmp_path / "cfg"), language="en")
    qtbot.addWidget(window)
    window.show()

    assert window.windowTitle() == f"Muzhen - V{__version__}"
    assert window.btn_browse_video.toolTip() == "Open video file"
    assert window.btn_toggle_settings.text() == "Settings"
    assert window.btn_start.text() == "Extract"
    assert window.btn_stop.text() == "Stop"
    assert window.btn_test_frame.text() == "Test Frame"
    assert window.btn_export.text() == "Export .ass + .srt"
    assert window.status_label.text() == "Ready"
    assert window.lbl_trim_range.text() == "Full episode"
    assert window.preset_combo.itemText(0) == "(None)"
    assert [
        window.ocr_model_combo.itemText(i) for i in range(window.ocr_model_combo.count())
    ] == ["Precision", "Turbo"]

    panel_titles = [
        window._panel_titles[pane].text()
        for pane in (window.settings_panel, window.monitor_panel, window.subtitles_panel)
    ]
    assert panel_titles == ["Settings", "Program Monitor", "Subtitles"]

    headers = [
        window.review_table.table.horizontalHeaderItem(c).text()
        for c in range(window.review_table.table.columnCount())
    ]
    assert headers == ["#", "Start", "End", "Conf", "Subtitle Text"]
    assert window.review_table.radio_all.text() == "All (0)"
    assert window.review_table.radio_flagged.text() == "Flagged (0)"
    assert window.review_table.btn_merge.text() == "Merge"
    assert window.review_table.btn_split.text() == "Split"
    assert window.review_table.btn_mark_ok.text() == "Mark OK"

    collected_strings: list[str] = [window.windowTitle(), window.toolTip()]
    for widget in window.findChildren(QWidget):
        if widget.toolTip():
            collected_strings.append(widget.toolTip())
        if isinstance(widget, (QLabel, QAbstractButton)):
            collected_strings.append(widget.text())
        elif isinstance(widget, QLineEdit):
            collected_strings.append(widget.text())
            collected_strings.append(widget.placeholderText())
        elif isinstance(widget, QComboBox) and widget is not window.language_combo:
            for idx in range(widget.count()):
                collected_strings.append(widget.itemText(idx))
        elif isinstance(widget, QTabBar):
            for idx in range(widget.count()):
                collected_strings.append(widget.tabText(idx))
                collected_strings.append(widget.tabToolTip(idx))
    collected_strings.extend(headers)

    flagged_events = postprocess_segments(
        [
            OcrSegment(0, 500, "停下来了", 0.72, b"low"),
            OcrSegment(1000, 1500, "大家|怎么^样", 0.95, b"noise"),
        ],
        ExtractConfig(conf_threshold=0.85),
    )
    assert flagged_events[0].flag_reason == "Low confidence (0.72)"
    assert flagged_events[1].flag_reason == "Suspicious chars: | ^"
    collected_strings.extend(ev.flag_reason for ev in flagged_events)

    offenders = [text for text in collected_strings if text and vi_diacritic_re.search(text)]
    assert offenders == []

    assert window.settings_panel.minimumWidth() == 244
    assert window.settings_panel.maximumWidth() == 380

    expanded_hint = window.minimumSizeHint()
    assert expanded_hint.width() <= 1280
    assert expanded_hint.height() <= 672

    window.btn_toggle_settings.click()
    collapsed_hint = window.minimumSizeHint()
    assert collapsed_hint.width() <= 1280
    assert collapsed_hint.height() <= 672

    window.close()


def test_auto_update_shows_badge_opens_changelog_dialog_and_persists_skip(
    qtbot, tmp_path: Path, monkeypatch
):
    from muzhen import __version__
    from muzhen.core.updater import UpdateInfo, UpdatePrefsStore
    from muzhen.ui.icons import ICON_NAMES, make_icon
    from muzhen.ui.main_window import MainWindow, UpdateDialog
    from muzhen.ui.theme import STUDIO_DARK_QSS

    assert "refresh" in ICON_NAMES
    assert not make_icon("refresh", size=14).isNull()
    assert 'QPushButton[variant="update"]' in STUDIO_DARK_QSS
    assert "QPlainTextEdit#updateChangelog" in STUDIO_DARK_QSS
    assert "/*" not in STUDIO_DARK_QSS

    update_info = UpdateInfo(
        current_version=__version__,
        latest_version="2.1.0",
        tag_name="v2.1.0",
        release_url="https://github.com/wanngxuanji/Muzhen/releases/tag/v2.1.0",
        download_url=(
            "https://github.com/wanngxuanji/Muzhen/releases/download/"
            "v2.1.0/Muzhen-v2.1.0-win64-portable.zip"
        ),
        changelog="## What's New\n- Faster CJK OCR batching\n- Improved timeline snapping",
        published_at="2026-12-01T10:00:00Z",
    )
    check_calls: list[str] = []
    opened_urls: list[str] = []
    prefs_store = UpdatePrefsStore(tmp_path / "update_prefs.json")

    def fake_check(current_version: str) -> UpdateInfo | None:
        check_calls.append(current_version)
        return update_info

    def fake_open_url(url: str) -> bool:
        opened_urls.append(url)
        return True

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        auto_check_updates=False,
        update_prefs_store=prefs_store,
        update_check_fn=fake_check,
        open_url_fn=fake_open_url,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    assert window.btn_update_available.isVisible() is False
    assert window.btn_check_update.isVisible() is True
    assert window.btn_check_update.toolTip() == "Check for updates"

    assert window.check_for_updates_async(manual=False) is True
    qtbot.waitUntil(lambda: window.btn_update_available.isVisible(), timeout=5000)
    qtbot.waitUntil(lambda: window._update_thread is None, timeout=5000)
    assert check_calls == [__version__]
    assert window.btn_update_available.text() == "Update v2.1.0"
    assert window.minimumSizeHint().width() <= 1280
    assert window.minimumSizeHint().height() <= 672

    captured_dialogs: list[dict[str, object]] = []
    next_button = {"name": "btn_later"}

    def fake_dialog_exec(dialog: UpdateDialog) -> int:
        captured_dialogs.append(
            {
                "title": dialog.windowTitle(),
                "version_text": dialog.version_pill.text(),
                "changelog": dialog.changelog_edit.toPlainText(),
                "read_only": dialog.changelog_edit.isReadOnly(),
                "update_text": dialog.btn_update_now.text(),
                "skip_text": dialog.btn_skip_version.text(),
                "later_text": dialog.btn_later.text(),
            }
        )
        getattr(dialog, next_button["name"]).click()
        return int(dialog.result())

    monkeypatch.setattr(UpdateDialog, "exec", fake_dialog_exec)

    next_button["name"] = "btn_later"
    window.btn_update_available.click()
    assert len(captured_dialogs) == 1
    assert captured_dialogs[0]["title"] == "Update Available — Muzhen"
    assert f"v{__version__}" in str(captured_dialogs[0]["version_text"])
    assert "v2.1.0" in str(captured_dialogs[0]["version_text"])
    assert "Faster CJK OCR batching" in str(captured_dialogs[0]["changelog"])
    assert captured_dialogs[0]["read_only"] is True
    assert captured_dialogs[0]["update_text"] == "Update Now"
    assert captured_dialogs[0]["skip_text"] == "Skip This Version"
    assert captured_dialogs[0]["later_text"] == "Later"
    assert opened_urls == []
    assert prefs_store.get_skipped_version() is None
    assert window.btn_update_available.isVisible() is True

    next_button["name"] = "btn_update_now"
    window.btn_update_available.click()
    assert opened_urls == [update_info.download_url]
    assert window.btn_update_available.isVisible() is True

    next_button["name"] = "btn_skip_version"
    window.btn_update_available.click()
    assert window.btn_update_available.isVisible() is False
    assert prefs_store.is_version_skipped("v2.1.0") is True

    assert window.check_for_updates_async(manual=False) is True
    qtbot.waitUntil(lambda: len(check_calls) == 2 and window._update_thread is None, timeout=5000)
    assert window.btn_update_available.isVisible() is False

    next_button["name"] = "btn_later"
    window.btn_check_update.click()
    qtbot.waitUntil(lambda: len(check_calls) == 3 and window._update_thread is None, timeout=5000)
    assert len(captured_dialogs) == 4
    assert window.btn_update_available.isVisible() is True

    window.close()


def test_auto_update_offline_failure_is_silent_and_manual_up_to_date_informs_user(
    qtbot, tmp_path: Path, monkeypatch
):
    from PySide6.QtWidgets import QMessageBox
    from muzhen import __version__
    from muzhen.core.updater import UpdatePrefsStore
    from muzhen.ui.main_window import MainWindow

    info_calls: list[tuple[str, str]] = []
    warn_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, title, text: info_calls.append((title, text)),
    )
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text: warn_calls.append((title, text)),
    )

    mode = {"behavior": "offline"}
    check_calls: list[str] = []

    def controllable_check(current_version: str):
        check_calls.append(current_version)
        if mode["behavior"] == "offline":
            raise OSError("Network unreachable")
        if mode["behavior"] == "manual_error":
            raise OSError("GitHub API timed out")
        return None

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        auto_check_updates=False,
        update_prefs_store=UpdatePrefsStore(tmp_path / "update_prefs.json"),
        update_check_fn=controllable_check,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    assert window.status_label.text() == "Ready"
    assert window.check_for_updates_async(manual=False) is True
    qtbot.waitUntil(lambda: len(check_calls) == 1 and window._update_thread is None, timeout=5000)
    assert info_calls == []
    assert warn_calls == []
    assert window.status_label.text() == "Ready"
    assert window.btn_update_available.isVisible() is False

    mode["behavior"] = "up_to_date"
    window.btn_check_update.click()
    qtbot.waitUntil(lambda: len(check_calls) == 2 and window._update_thread is None, timeout=5000)
    assert len(info_calls) == 1
    assert info_calls[0][0] == "Check for Updates"
    assert f"Muzhen is up to date (v{__version__})." in info_calls[0][1]
    assert f"Muzhen is up to date (v{__version__})" in window.status_label.text()
    assert warn_calls == []
    assert window.btn_check_update.isEnabled() is True

    mode["behavior"] = "manual_error"
    window.btn_check_update.click()
    qtbot.waitUntil(lambda: len(check_calls) == 3 and window._update_thread is None, timeout=5000)
    assert len(warn_calls) == 1
    assert warn_calls[0][0] == "Check for Updates"
    assert "GitHub API timed out" in warn_calls[0][1]
    assert window.status_label.text() == "Update check failed"
    assert window.btn_check_update.isEnabled() is True

    window.close()


def test_no_top_bar_window_title_version_and_clickable_empty_monitor(
    qtbot, tmp_path: Path, monkeypatch
):
    from PySide6.QtWidgets import QFileDialog, QFrame
    from muzhen import __version__
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "clickable_monitor_ep01.mp4"
    _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=0.8)

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    assert window.findChild(QFrame, "topBar") is None
    assert not hasattr(window, "video_path_edit")
    assert window.windowTitle() == f"Muzhen - V{__version__}"
    assert window.monitor_panel.isAncestorOf(window.btn_toggle_settings)
    assert window.monitor_panel.isAncestorOf(window.btn_browse_video)
    assert window.monitor_panel.isAncestorOf(window.video_name_label)
    assert window.monitor_panel.isAncestorOf(window.video_meta_badge)
    assert window.video_name_label.isVisible() is False
    assert window.video_meta_badge.isVisible() is False
    assert window.roi_canvas.cursor().shape() == Qt.CursorShape.PointingHandCursor
    assert window.roi_canvas.empty_prompt_text() == "Click to open a video or drop a file here"

    dialog_calls: list[str] = []
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda _parent, title, _dir, _flt: (dialog_calls.append(title), (str(ep), ""))[1],
    )

    open_hits: list[bool] = []
    window.roi_canvas.open_requested.connect(lambda: open_hits.append(True))

    qtbot.mouseClick(
        window.roi_canvas,
        Qt.MouseButton.LeftButton,
        pos=QPoint(window.roi_canvas.width() // 2, window.roi_canvas.height() // 2),
    )
    assert len(open_hits) == 1
    assert dialog_calls == ["Open Video"]
    assert window._video_path == ep
    assert window.video_name_label.isVisible() is True
    assert "clickable_monitor" in window.video_name_label.text() or ep.name in window.video_name_label.toolTip()
    assert window.video_meta_badge.isVisible() is True

    qtbot.mouseClick(
        window.roi_canvas,
        Qt.MouseButton.LeftButton,
        pos=QPoint(window.roi_canvas.width() // 2, window.roi_canvas.height() // 2),
    )
    assert len(open_hits) == 1
    assert len(dialog_calls) == 1
    window.close()


def test_compact_settings_render_method_precision_turbo_4_formats_and_conditional_custom_output(
    qtbot, tmp_path: Path, monkeypatch
):
    from muzhen.ui.main_window import MainWindow

    monkeypatch.setattr(OcrEngine, "available_providers", staticmethod(lambda: ["cpu"]))
    cpu_window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg_cpu"),
        language="en",
    )
    qtbot.addWidget(cpu_window)
    cpu_window.show()

    assert cpu_window.btn_render_cpu.isChecked() is True
    assert cpu_window.btn_render_gpu.isChecked() is False
    assert cpu_window.btn_render_gpu.isEnabled() is False
    assert "DirectML" in cpu_window.btn_render_gpu.toolTip()
    assert cpu_window.selected_provider() == "cpu"
    assert cpu_window.build_config().provider == "cpu"
    cpu_window.close()

    monkeypatch.setattr(OcrEngine, "available_providers", staticmethod(lambda: ["cpu", "directml"]))
    ep = tmp_path / "four_formats.mp4"
    _make_synthetic_subtitle_mp4(ep, duration_sec=1.2, cues=((200, 1000, "四格式测试"),))
    fake_ocr = OcrEngine(
        ocr_callable=lambda _img: (
            [[[[0, 0], [80, 0], [80, 24], [0, 24]], "四格式测试", 0.95]],
            [0.01],
        )
    )
    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg_gpu"),
        pipeline=ExtractionPipeline(ocr_engine=fake_ocr),
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    assert window.settings_panel.minimumWidth() == 244
    assert window.settings_panel.maximumWidth() == 380
    assert window.btn_render_gpu.isEnabled() is True
    assert window.btn_render_gpu.isChecked() is True
    assert window.selected_provider() == "directml"
    window.btn_render_cpu.click()
    assert window.selected_provider() == "cpu"
    window.btn_render_gpu.click()
    assert window.selected_provider() == "directml"

    model_labels = [
        window.ocr_model_combo.itemText(i) for i in range(window.ocr_model_combo.count())
    ]
    assert model_labels == ["Precision", "Turbo"]
    assert all("(" not in lbl and ")" not in lbl for lbl in model_labels)

    for chip, expected_ext in (
        (window.chk_ass, ".ass"),
        (window.chk_srt, ".srt"),
        (window.chk_vtt, ".vtt"),
        (window.chk_txt, ".txt"),
    ):
        assert chip.text() == expected_ext
        assert "(" not in chip.text() and ")" not in chip.text()

    assert window.chk_ass.isChecked() is True
    assert window.chk_srt.isChecked() is True
    assert window.chk_vtt.isChecked() is False
    assert window.chk_txt.isChecked() is False

    assert not hasattr(window, "radio_ass_default")
    assert not hasattr(window, "radio_ass_template")
    assert not hasattr(window, "ass_template_edit")
    assert not hasattr(window, "ass_style_combo")

    assert window.btn_out_same.isChecked() is True
    assert window.custom_dir_row_widget.isVisible() is False
    window.btn_out_custom.click()
    assert window.custom_dir_row_widget.isVisible() is True
    window.btn_out_same.click()
    assert window.custom_dir_row_widget.isVisible() is False

    window.chk_vtt.setChecked(True)
    window.chk_txt.setChecked(True)
    assert window.btn_export.text() == "Export (4)"

    out_dir = tmp_path / "all_four_out"
    window.btn_out_custom.click()
    window.custom_dir_edit.setText(str(out_dir))

    window.load_video(ep)
    window.roi_canvas.set_roi(RoiRect(0.10, 0.72, 0.80, 0.22))
    window.btn_start.click()
    qtbot.waitUntil(lambda: window.btn_export.isEnabled(), timeout=10000)

    assert window.export_subtitles() is True
    assert "Dialogue:" in (out_dir / "four_formats.ass").read_text(encoding="utf-8")
    assert "-->" in (out_dir / "four_formats.srt").read_text(encoding="utf-8")
    vtt_text = (out_dir / "four_formats.vtt").read_text(encoding="utf-8")
    assert vtt_text.startswith("WEBVTT")
    assert "四格式测试" in vtt_text
    txt_text = (out_dir / "four_formats.txt").read_text(encoding="utf-8")
    assert "四格式测试" in txt_text
    window.close()


def test_live_language_switching_en_vi_zh_persistence_and_layout_floor(
    qtbot, tmp_path: Path
):
    from muzhen.core.updater import UpdatePrefsStore
    from muzhen.ui.i18n import tr
    from muzhen.ui.main_window import MainWindow

    prefs_path = tmp_path / "prefs" / "update_prefs.json"
    prefs_store = UpdatePrefsStore(prefs_path)

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        update_prefs_store=prefs_store,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    thumb = _make_png_bytes()
    window.review_table.set_events(
        [
            SubtitleEvent(1, 500, 1200, "第一句", 0.96, False, thumb),
            SubtitleEvent(2, 1000, 1080, "第二句", 0.72, True, thumb, ""),
        ]
    )
    window.review_table.table.selectRow(1)

    for lang_code in ("vi", "zh", "en"):
        idx = window.language_combo.findData(lang_code)
        assert idx >= 0
        window.language_combo.setCurrentIndex(idx)

        assert window.active_language() == lang_code
        assert prefs_store.get_language() == lang_code
        assert window._panel_titles[window.settings_panel].text() == tr(lang_code, "panel_settings")
        assert window._panel_titles[window.monitor_panel].text() == tr(lang_code, "panel_monitor")
        assert window._panel_titles[window.subtitles_panel].text() == tr(lang_code, "panel_subtitles")
        assert window.btn_start.text() == tr(lang_code, "btn_extract")
        assert window.btn_stop.text() == tr(lang_code, "btn_stop")
        assert window.btn_toggle_settings.text() == tr(lang_code, "btn_settings")
        assert window.btn_test_frame.text() == tr(lang_code, "btn_test_frame")
        assert window.ocr_model_combo.itemText(0) == tr(lang_code, "model_precision")
        assert window.ocr_model_combo.itemText(1) == tr(lang_code, "model_turbo")
        assert window.roi_canvas.empty_prompt_text() == tr(lang_code, "monitor_empty_prompt")
        assert window.review_table.radio_all.text() == tr(lang_code, "filter_all", count=2)
        assert window.review_table.radio_flagged.text() == tr(lang_code, "filter_flagged", count=1)
        assert window.review_table.table.horizontalHeaderItem(4).text() == tr(lang_code, "col_text")
        assert window.review_table.lbl_inspector_title.text() == tr(lang_code, "inspector_title")
        assert tr(lang_code, "badge_too_short") in window.review_table.lbl_cue_meta.text()
        assert tr(lang_code, "badge_overlap") in window.review_table.lbl_cue_meta.text()
        assert window.review_table.lbl_flag_reason.text() == tr(lang_code, "flag_needs_review")

        window.btn_toggle_settings.setChecked(True)
        expanded_hint = window.minimumSizeHint()
        assert expanded_hint.width() <= 1280
        assert expanded_hint.height() <= 672

        window.btn_toggle_settings.setChecked(False)
        collapsed_hint = window.minimumSizeHint()
        assert collapsed_hint.width() <= 1280
        assert collapsed_hint.height() <= 672

        window.btn_toggle_settings.setChecked(True)

    vi_idx = window.language_combo.findData("vi")
    window.language_combo.setCurrentIndex(vi_idx)
    window.close()

    reloaded = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        update_prefs_store=UpdatePrefsStore(prefs_path),
    )
    qtbot.addWidget(reloaded)
    reloaded.show()
    assert reloaded.active_language() == "vi"
    assert reloaded.language_combo.currentData() == "vi"
    assert reloaded.btn_start.text() == tr("vi", "btn_extract")
    assert reloaded.status_label.text() == tr("vi", "status_ready")
    reloaded.close()


def test_settings_footer_author_star_opens_github_and_update_controls_in_settings(
    qtbot, tmp_path: Path
):
    from muzhen import __version__
    from muzhen.core.updater import UpdateInfo, UpdatePrefsStore
    from muzhen.ui.i18n import tr
    from muzhen.ui.icons import ICON_NAMES, make_icon
    from muzhen.ui.main_window import MainWindow, UpdateDialog
    from muzhen.ui.theme import STUDIO_DARK_QSS

    assert "star" in ICON_NAMES
    assert not make_icon("star", size=12).isNull()
    assert 'QPushButton[variant="segment"]' in STUDIO_DARK_QSS
    assert 'QPushButton[variant="formatChip"]' in STUDIO_DARK_QSS
    assert 'QPushButton[variant="ghost"]' in STUDIO_DARK_QSS
    assert "QFrame#topBar" not in STUDIO_DARK_QSS
    assert "/*" not in STUDIO_DARK_QSS

    opened_urls: list[str] = []
    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        auto_check_updates=False,
        update_prefs_store=UpdatePrefsStore(tmp_path / "update_prefs.json"),
        open_url_fn=lambda url: (opened_urls.append(url), True)[1],
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    assert window.settings_panel.isAncestorOf(window.btn_check_update)
    assert window.settings_panel.isAncestorOf(window.btn_update_available)
    assert window.settings_panel.isAncestorOf(window.btn_author_star)
    assert window.btn_check_update.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert window.btn_author_star.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert window.btn_author_star.text() == "Muzhen"
    assert "wanngxuanji/Muzhen" in window.btn_author_star.toolTip()

    window.btn_author_star.click()
    assert opened_urls == ["https://github.com/wanngxuanji/Muzhen"]

    info = UpdateInfo(
        current_version=__version__,
        latest_version="2.2.0",
        tag_name="v2.2.0",
        release_url="https://github.com/wanngxuanji/Muzhen/releases/tag/v2.2.0",
        download_url="https://github.com/wanngxuanji/Muzhen/releases/download/v2.2.0/Muzhen.zip",
        changelog="",
        published_at="2026-12-05T12:00:00Z",
    )
    for lang_code in ("en", "vi", "zh"):
        dlg = UpdateDialog(info, lang=lang_code, parent=window)
        qtbot.addWidget(dlg)
        assert dlg.windowTitle() == tr(lang_code, "update_dialog_title")
        assert dlg.btn_update_now.text() == tr(lang_code, "btn_update_now")
        assert dlg.btn_skip_version.text() == tr(lang_code, "btn_skip_version")
        assert dlg.btn_later.text() == tr(lang_code, "btn_later")
        assert dlg.changelog_edit.toPlainText() == tr(lang_code, "update_dialog_fallback_notes")
        dlg.close()

    window.close()


def test_subtitle_row_click_auto_seeks_program_monitor_and_stops_playback(
    qtbot, tmp_path: Path
):
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "row_sync.mp4"
    _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=2.0)

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        language="en",
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)

    thumb = _make_png_bytes((60, 140, 220))
    window.review_table.set_events(
        [
            SubtitleEvent(1, 200, 520, "第一行", 0.96, False, thumb),
            SubtitleEvent(2, 800, 1120, "第二行", 0.96, False, thumb),
            SubtitleEvent(3, 1400, 1760, "第三行", 0.96, False, thumb),
        ]
    )
    assert window._current_rel_ms() == 0

    window.start_playback()
    assert window._is_playing is True

    window.review_table.table.selectRow(1)
    assert window._is_playing is False
    assert abs(window._current_rel_ms() - 800) <= 45
    assert abs(window.frame_slider.value() - 800) <= 45

    window.review_table.table.selectRow(2)
    assert abs(window._current_rel_ms() - 1400) <= 45
    assert abs(window.frame_slider.value() - 1400) <= 45

    window.seek_to_ms(window._start_pts_ms + 120)
    assert abs(window._current_rel_ms() - 120) <= 45

    item2 = window.review_table.table.item(2, 4)
    assert item2 is not None
    window.review_table.table.itemClicked.emit(item2)
    assert abs(window._current_rel_ms() - 1400) <= 45
    window.close()


def test_mute_button_shortcut_and_audio_master_clock_pacing(
    qtbot, tmp_path: Path, monkeypatch
):
    from muzhen.ui.i18n import tr
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "audio_clock.mp4"
    _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=1.2)

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        language="en",
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)

    assert window.btn_mute.isEnabled() is True
    assert window.btn_mute.isCheckable() is True
    assert window.btn_mute.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert window.btn_mute.isChecked() is False
    assert window.btn_mute.toolTip() == tr("en", "tip_mute")

    window.btn_mute.click()
    assert window._audio_player.is_muted() is True
    assert window.btn_mute.toolTip() == tr("en", "tip_unmute")

    window.review_table.table.setFocus()
    qtbot.keyClick(window.review_table.table, Qt.Key.Key_M)
    assert window._audio_player.is_muted() is False
    assert window.btn_mute.isChecked() is False

    clock_state = {"pts": 0}
    monkeypatch.setattr(window._audio_player, "start", lambda _p, _ms: True)
    monkeypatch.setattr(window._audio_player, "playback_pts_ms", lambda: clock_state["pts"])

    window.start_playback()
    assert window._is_playing is True

    clock_state["pts"] = window._start_pts_ms + 240
    window._on_playback_tick()
    assert abs(window._current_frame_ms - (window._start_pts_ms + 240)) <= 60

    before_hold = window._current_frame_ms
    clock_state["pts"] = before_hold
    window._on_playback_tick()
    assert window._current_frame_ms == before_hold

    window.stop_playback()
    assert window._is_playing is False
    window.close()


def test_minimum_size_hint_fits_1280x672_without_stylesheet_across_languages(
    qtbot, tmp_path: Path
):
    from PySide6.QtWidgets import QApplication
    from muzhen.ui.main_window import MainWindow

    app = QApplication.instance()
    assert app is not None
    prev_qss = app.styleSheet()
    app.setStyleSheet("")
    try:
        ep = tmp_path / "no_qss_fit.mp4"
        _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=0.5)
        window = MainWindow(
            preset_store=PresetStore(config_dir=tmp_path / "cfg"),
            language="en",
        )
        qtbot.addWidget(window)
        window.show()
        window.load_video(ep)
        for lang_code in ("en", "vi", "zh"):
            window.set_language(lang_code, persist=False)
            hint = window.minimumSizeHint()
            assert hint.width() <= 1280, f"{lang_code} width={hint.width()}"
            assert hint.height() <= 672, f"{lang_code} height={hint.height()}"
        window.close()
    finally:
        app.setStyleSheet(prev_qss)


def test_discord_rpc_settings_privacy_persistence_i18n_and_state_sync(
    qtbot, tmp_path: Path
):
    from muzhen import __version__
    from muzhen.core.discord_rpc import DiscordRpcClient
    from muzhen.core.updater import UpdatePrefsStore
    from muzhen.ui.i18n import tr
    from muzhen.ui.main_window import MainWindow

    prefs_path = tmp_path / "prefs" / "update_prefs.json"
    prefs = UpdatePrefsStore(prefs_path)

    ep = tmp_path / "Episode_07.mp4"
    _make_synthetic_subtitle_mp4(ep, duration_sec=0.8, cues=((150, 650, "你好世界"),))
    fake_ocr = OcrEngine(
        ocr_callable=lambda _img: (
            [[[[0, 0], [80, 0], [80, 24], [0, 24]], "你好世界", 0.72]],
            [0.01],
        )
    )
    rpc = DiscordRpcClient(
        app_version=__version__,
        transport_factory=lambda: None,
        reconnect_interval_sec=60.0,
    )

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        pipeline=ExtractionPipeline(ocr_engine=fake_ocr),
        unsaved_confirm_fn=lambda: True,
        update_prefs_store=prefs,
        language="en",
        discord_rpc=rpc,
    )
    qtbot.addWidget(window)
    window.show()

    assert window.btn_rpc_on.isChecked() is True
    assert window.btn_rpc_off.isChecked() is False
    assert window.rpc_privacy_widget.isVisible() is True
    assert window.chk_rpc_hide_filename.isChecked() is True
    assert window.chk_rpc_show_github.isChecked() is True
    assert rpc.is_running is True
    assert rpc.current_activity_payload()["details"] == "Idle"

    window.load_video(ep)
    preview_payload = rpc.current_activity_payload()
    assert preview_payload["details"] == "Previewing video"
    assert "Episode_07" not in preview_payload["details"]
    assert "buttons" in preview_payload

    window.chk_rpc_hide_filename.setChecked(False)
    assert prefs.get_discord_rpc_hide_filename() is False
    assert rpc.current_activity_payload()["details"] == "Previewing Episode_07.mp4"

    window.chk_rpc_show_github.setChecked(False)
    assert prefs.get_discord_rpc_show_github_button() is False
    assert "buttons" not in rpc.current_activity_payload()

    window.roi_canvas.set_roi(RoiRect(0.10, 0.72, 0.80, 0.22))
    window.btn_start.click()
    qtbot.waitUntil(lambda: window.btn_export.isEnabled(), timeout=10000)

    review_payload = rpc.current_activity_payload()
    assert review_payload["details"] == "Editing Episode_07.mp4"
    assert "1 cues" in review_payload["state"]
    assert "1 flagged" in review_payload["state"]

    window.review_table.table.selectRow(0)
    window.review_table.mark_selected_ok()
    assert rpc.current_activity_payload()["state"] == "1 cues"

    for lang_code in ("vi", "zh", "en"):
        window.set_language(lang_code, persist=False)
        assert window.lbl_discord_rpc.text() == tr(lang_code, "discord_rpc")
        assert window.btn_rpc_on.text() == tr(lang_code, "rpc_on")
        assert window.btn_rpc_off.text() == tr(lang_code, "rpc_off")
        assert window.chk_rpc_hide_filename.text() == tr(lang_code, "rpc_hide_filename")
        assert window.chk_rpc_show_github.text() == tr(lang_code, "rpc_show_github")

    window.btn_rpc_off.click()
    assert window.rpc_privacy_widget.isVisible() is False
    assert prefs.get_discord_rpc_enabled() is False
    assert rpc.enabled is False

    window.close()
    assert rpc.is_running is False

    reloaded = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        update_prefs_store=UpdatePrefsStore(prefs_path),
        language="en",
    )
    qtbot.addWidget(reloaded)
    reloaded.show()
    assert reloaded.btn_rpc_off.isChecked() is True
    assert reloaded.rpc_privacy_widget.isVisible() is False
    assert reloaded.chk_rpc_hide_filename.isChecked() is False
    assert reloaded.chk_rpc_show_github.isChecked() is False
    reloaded.close()


def test_shortcuts_still_work_after_clicking_settings_combo_then_monitor(
    qtbot, tmp_path: Path
):
    from PySide6.QtWidgets import QApplication
    from muzhen import __version__
    from muzhen.core.updater import UpdateInfo
    from muzhen.ui.main_window import MainWindow, UpdateDialog

    ep = tmp_path / "focus_trap_ep.mp4"
    _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=2.0)

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        language="en",
    )
    qtbot.addWidget(window)
    window.show()
    window.activateWindow()
    QApplication.processEvents()
    window.load_video(ep)

    assert window.roi_canvas.focusPolicy() == Qt.FocusPolicy.ClickFocus

    info = UpdateInfo(
        current_version=__version__,
        latest_version="9.9.9",
        tag_name="v9.9.9",
        release_url="https://github.com/wanngxuanji/Muzhen/releases/tag/v9.9.9",
        download_url="",
        changelog="Release notes",
        published_at="2026-12-21T00:00:00Z",
    )
    dlg = UpdateDialog(info, lang="en", parent=window)
    qtbot.addWidget(dlg)
    assert dlg.btn_skip_version.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert dlg.btn_later.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert dlg.btn_update_now.focusPolicy() == Qt.FocusPolicy.StrongFocus
    dlg.close()

    window.ocr_model_combo.setFocus()
    QApplication.processEvents()
    assert QApplication.focusWidget() is window.ocr_model_combo
    assert window._is_text_input_focused() is False

    qtbot.mouseClick(window.roi_canvas, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    assert QApplication.focusWidget() is window.roi_canvas

    qtbot.keyClick(window.roi_canvas, Qt.Key.Key_Space)
    assert window._is_playing is True
    qtbot.keyClick(window.roi_canvas, Qt.Key.Key_Space)
    assert window._is_playing is False

    before_ms = window._current_frame_ms
    qtbot.keyClick(window.roi_canvas, Qt.Key.Key_Right)
    assert window._current_frame_ms > before_ms

    qtbot.keyClick(window.roi_canvas, Qt.Key.Key_I)
    assert window._trim_start_ms == window._current_rel_ms()

    window.spin_conf.setFocus()
    QApplication.processEvents()
    focus_spin = QApplication.focusWidget()
    assert focus_spin is not None and window.settings_panel.isAncestorOf(focus_spin)
    assert window._is_text_input_focused() is True

    qtbot.mouseClick(window.btn_play_pause, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    focus_after_btn = QApplication.focusWidget()
    assert focus_after_btn is None or not window.settings_panel.isAncestorOf(focus_after_btn)
    if window._is_playing:
        window.stop_playback()

    before_spin_step = window._current_frame_ms
    qtbot.keyClick(window, Qt.Key.Key_Right)
    assert window._current_frame_ms > before_spin_step

    window.btn_out_custom.setChecked(True)
    window.custom_dir_edit.setFocus()
    QApplication.processEvents()
    assert QApplication.focusWidget() is window.custom_dir_edit
    assert window._is_text_input_focused() is True

    qtbot.mouseClick(
        window.monitor_panel,
        Qt.MouseButton.LeftButton,
        pos=QPoint(4, 4),
    )
    QApplication.processEvents()
    assert QApplication.focusWidget() is not window.custom_dir_edit

    qtbot.keyClick(window, Qt.Key.Key_Space)
    assert window._is_playing is True
    qtbot.keyClick(window, Qt.Key.Key_Space)
    assert window._is_playing is False

    window.review_table.open_find_bar(focus_replace=False)
    QApplication.processEvents()
    assert QApplication.focusWidget() is window.review_table.find_edit
    qtbot.mouseClick(
        window.monitor_panel,
        Qt.MouseButton.LeftButton,
        pos=QPoint(4, 4),
    )
    QApplication.processEvents()
    assert QApplication.focusWidget() is not window.review_table.find_edit

    window.close()


def test_timeline_slider_groove_click_seeks_directly_to_clicked_ms(
    qtbot, tmp_path: Path, monkeypatch
):
    from PySide6.QtWidgets import QApplication, QMessageBox
    from muzhen.ui.main_window import MainWindow, TrimRangeSlider

    ep = tmp_path / "slider_seek_ep.mp4"
    _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=2.0)

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        language="en",
    )
    qtbot.addWidget(window)
    window.resize(1440, 720)
    window.show()
    window.workbench_splitter.setSizes([260, 760, 420])
    QApplication.processEvents()
    window.load_video(ep)
    QApplication.processEvents()

    assert window.frame_slider.hasTracking() is False
    assert window.frame_slider.singleStep() == 40
    assert window.frame_slider.pageStep() >= 1000
    assert window.frame_slider.width() >= 120

    seek_calls: list[int] = []
    real_seek_to_ms = window.seek_to_ms

    def spy_seek_to_ms(target_ms: int) -> None:
        seek_calls.append(target_ms)
        real_seek_to_ms(target_ms)

    monkeypatch.setattr(window, "seek_to_ms", spy_seek_to_ms)

    mid_x = window.frame_slider.width() // 2
    snap_x = mid_x
    for dx in range(0, 30):
        cand_x = mid_x + dx
        if (window.frame_slider._value_from_x(cand_x) % 40) not in (0, 39):
            snap_x = cand_x
            break
    mid_pt = QPoint(snap_x, window.frame_slider.height() // 2)
    qtbot.mouseClick(window.frame_slider, Qt.MouseButton.LeftButton, pos=mid_pt)
    QApplication.processEvents()
    expected_mid = window._duration_ms // 2
    assert len(seek_calls) == 1
    assert abs(window.frame_slider.value() - expected_mid) <= 200
    assert abs(window._current_rel_ms() - expected_mid) <= 200

    slider = TrimRangeSlider(Qt.Orientation.Horizontal)
    qtbot.addWidget(slider)
    slider.setTracking(False)
    slider.setRange(0, 60000)
    slider.setPageStep(max(1000, 60000 // 20))
    slider.resize(400, 24)
    slider.show()
    QApplication.processEvents()

    assert slider.pageStep() == 3000

    moved_values: list[int] = []
    slider.sliderMoved.connect(moved_values.append)

    pt_mid = QPoint(slider.width() // 2, slider.height() // 2)
    pt_three_quarter = QPoint((slider.width() * 3) // 4, slider.height() // 2)
    pt_quarter = QPoint(slider.width() // 4, slider.height() // 2)

    qtbot.mousePress(slider, Qt.MouseButton.LeftButton, pos=pt_mid)
    assert abs(slider.value() - 30000) <= 2500
    assert slider.isSliderDown() is True
    pressed_val = slider.value()

    qtbot.mouseMove(slider, pos=pt_three_quarter)
    assert abs(slider.sliderPosition() - 45000) <= 2500
    assert slider.value() == pressed_val
    assert moved_values and abs(moved_values[-1] - 45000) <= 2500

    qtbot.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=pt_three_quarter)
    assert abs(slider.value() - 45000) <= 2500
    assert slider.isSliderDown() is False
    after_release = slider.value()

    qtbot.mouseClick(slider, Qt.MouseButton.RightButton, pos=pt_quarter)
    assert slider.value() == after_release

    monkeypatch.setattr(QMessageBox, "warning", lambda *_args, **_kwargs: None)
    window.load_video(tmp_path / "does_not_exist.mp4")
    assert window.frame_slider.maximum() == 0
    assert window.frame_slider.singleStep() == 1
    assert window.frame_slider.pageStep() == 1000

    slider.close()
    window.close()


def test_set_trim_in_rejects_end_of_video_timestamp(qtbot, tmp_path: Path):
    from muzhen.ui.i18n import tr
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "trim_end_ep.mp4"
    _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=1.2)

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        language="en",
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)
    assert window._duration_ms > 0

    window.set_trim_in(window._duration_ms)
    assert window._trim_start_ms is None
    assert window.status_label.text() == tr(window.active_language(), "status_trim_in_end")

    for lang_code in ("vi", "zh", "en"):
        window.set_language(lang_code, persist=False)
        assert window.status_label.text() == tr(lang_code, "status_trim_in_end")

    window.set_trim_in(window._duration_ms + 500)
    assert window._trim_start_ms is None
    window.close()


def test_delete_preset_requires_confirmation_and_cancels_when_declined(
    qtbot, tmp_path: Path
):
    from muzhen.ui.main_window import MainWindow

    store = PresetStore(config_dir=tmp_path / "cfg")
    confirm_calls: list[str] = []
    allow_delete = {"value": False}

    def fake_confirm(name: str) -> bool:
        confirm_calls.append(name)
        return allow_delete["value"]

    window = MainWindow(
        preset_store=store,
        delete_preset_confirm_fn=fake_confirm,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    assert window.save_preset("GuardPreset") is True
    assert "GuardPreset" in store.list_names()
    assert window.preset_combo.currentText() == "GuardPreset"

    allow_delete["value"] = False
    assert window.delete_current_preset() is False
    assert confirm_calls == ["GuardPreset"]
    assert "GuardPreset" in store.list_names()
    assert window.preset_combo.currentText() == "GuardPreset"

    allow_delete["value"] = True
    assert window.delete_current_preset() is True
    assert confirm_calls == ["GuardPreset", "GuardPreset"]
    assert "GuardPreset" not in store.list_names()
    assert window.preset_combo.currentIndex() == 0

    window.close()


def test_unexported_fresh_extraction_prompts_before_close_without_breaking_undo_clean_dirty_flag(
    qtbot, tmp_path: Path
):
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "unexported_ep.mp4"
    _make_synthetic_subtitle_mp4(
        ep,
        width=640,
        height=360,
        fps=25,
        duration_sec=1.0,
        cues=((200, 800, "未导出测试"),),
    )

    fake_ocr = OcrEngine(
        ocr_callable=lambda _img: (
            [[[[0, 0], [80, 0], [80, 24], [0, 24]], "未导出测试", 0.95]],
            [0.01],
        )
    )
    prompts: list[bool] = []
    allow_discard = {"value": False}

    def fake_unsaved_confirm() -> bool:
        prompts.append(True)
        return allow_discard["value"]

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        pipeline=ExtractionPipeline(ocr_engine=fake_ocr),
        unsaved_confirm_fn=fake_unsaved_confirm,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)
    window.roi_canvas.set_roi(RoiRect(0.10, 0.72, 0.80, 0.22))

    window.btn_start.click()
    qtbot.waitUntil(lambda: window.btn_export.isEnabled(), timeout=10000)

    assert len(window.review_table.events()) > 0
    assert window._has_unexported_edits is False
    assert window._has_unexported_extraction is True
    assert window.review_table.is_dirty() is False

    window.close()
    assert len(prompts) == 1
    assert window.isVisible() is True

    text_item = window.review_table.table.item(0, 4)
    assert text_item is not None
    text_item.setText("临时修改")
    assert window.review_table.is_dirty() is True
    assert window._has_unexported_edits is True

    assert window.review_table.undo() is True
    assert window.review_table.is_dirty() is False
    assert window._has_unexported_edits is False
    assert window._has_unexported_extraction is True

    window.close()
    assert len(prompts) == 2
    assert window.isVisible() is True

    assert window.export_subtitles() is True
    assert window._has_unexported_extraction is False
    assert window._has_unexported_edits is False
    assert window.review_table.is_dirty() is False

    window.close()
    assert len(prompts) == 2
    assert window.isVisible() is False


def test_review_table_find_replace_all_preserves_low_confidence_compound_flags(qtbot):
    from muzhen.ui.review_table import ReviewTable

    table = ReviewTable()
    qtbot.addWidget(table)
    table.resize(960, 440)
    table.show()

    thumb = _make_png_bytes((100, 180, 220))
    table.set_events(
        [
            SubtitleEvent(
                1,
                100,
                900,
                "+字键",
                0.72,
                True,
                thumb,
                "Low confidence (0.72); Confusable ASCII: +",
            ),
            SubtitleEvent(
                2,
                1000,
                1800,
                "+字键",
                0.98,
                True,
                thumb,
                "Confusable ASCII: +",
            ),
            SubtitleEvent(
                3,
                2000,
                2800,
                "+字键§",
                0.96,
                True,
                thumb,
                "Suspicious chars: §; Confusable ASCII: +",
            ),
            SubtitleEvent(
                4,
                3000,
                3800,
                "+§¤¶†‡普通",
                0.96,
                True,
                thumb,
                "Suspicious chars: § ¤ ¶ †; Confusable ASCII: +",
            ),
            SubtitleEvent(
                5,
                4000,
                4800,
                "+字-键/盘",
                0.96,
                True,
                thumb,
                "Confusable ASCII: + - /",
            ),
        ]
    )

    replaced = table.replace_all("+", "十")
    assert replaced == 5

    ev0, ev1, ev2, ev3, ev4 = table.events()
    assert ev0.text == "十字键"
    assert ev0.flagged is True
    assert ev0.flag_reason == "Low confidence (0.72)"

    assert ev1.text == "十字键"
    assert ev1.flagged is False
    assert ev1.flag_reason == ""

    assert ev2.text == "十字键§"
    assert ev2.flagged is True
    assert ev2.flag_reason == "Suspicious chars: §"

    assert ev3.text == "十§¤¶†‡普通"
    assert ev3.flagged is True
    assert ev3.flag_reason == "Suspicious chars: § ¤ ¶ †"

    assert ev4.text == "十字-键/盘"
    assert ev4.flagged is True
    assert ev4.flag_reason == "Confusable ASCII: - /"

    table.table.selectRow(0)
    assert table.mark_selected_ok() is True
    assert table.events()[0].flagged is False
    assert table.events()[0].flag_reason == ""

    table.set_events(
        [
            SubtitleEvent(
                1,
                100,
                900,
                "旧+字-键/盘I测l试",
                0.96,
                True,
                thumb,
                "Confusable ASCII: + - / I",
            ),
            SubtitleEvent(
                2,
                1000,
                1800,
                "旧+字|键",
                0.96,
                True,
                thumb,
                "Suspicious chars: |; Confusable ASCII: +",
            ),
        ]
    )
    assert table.replace_all("旧", "新") == 2
    ev_a, ev_b = table.events()
    assert ev_a.text == "新+字-键/盘I测l试"
    assert ev_a.flagged is True
    assert ev_a.flag_reason == "Confusable ASCII: + - / I"
    assert ev_b.text == "新+字|键"
    assert ev_b.flagged is True
    assert ev_b.flag_reason == "Suspicious chars: |; Confusable ASCII: +"


def test_retiring_update_thread_does_not_lock_workbench_controls(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shiboken6
    from muzhen.core.updater import UpdatePrefsStore
    from muzhen.ui.i18n import tr
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "update_retire_ep.mp4"
    _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=0.8)

    check_started = threading.Event()
    release_check = threading.Event()

    def slow_check(_current_version: str):
        check_started.set()
        release_check.wait(timeout=10.0)
        return None

    cfg_dir = tmp_path / "cfg"
    window = MainWindow(
        preset_store=PresetStore(config_dir=cfg_dir),
        update_prefs_store=UpdatePrefsStore(path=cfg_dir / "settings.json"),
        update_check_fn=slow_check,
        auto_check_updates=False,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)

    update_thread = None
    orig_wait = None
    try:
        assert window.check_for_updates_async(manual=False) is True
        assert check_started.wait(timeout=5.0)

        update_thread = window._update_thread
        update_worker = window._update_worker
        assert update_thread is not None and update_worker is not None

        delete_events: list[tuple[str, bool]] = []
        wait_calls: list[tuple[object, ...]] = []
        orig_thread_delete = update_thread.deleteLater
        orig_worker_delete = update_worker.deleteLater
        orig_wait = update_thread.wait

        monkeypatch.setattr(
            update_thread,
            "deleteLater",
            lambda: (
                delete_events.append(("thread", update_thread.isRunning())),
                orig_thread_delete(),
            )[1],
        )
        monkeypatch.setattr(
            update_worker,
            "deleteLater",
            lambda: (
                delete_events.append(("worker", update_thread.isRunning())),
                orig_worker_delete(),
            )[1],
        )

        def tracked_wait(*args):
            wait_calls.append(args)
            if args == (5000,):
                return False
            return orig_wait(*args)

        monkeypatch.setattr(update_thread, "wait", tracked_wait)

        window._cleanup_update_worker()
        window._update_controls_state()

        assert wait_calls
        assert all(
            len(call) == 1 and isinstance(call[0], int) and 0 < call[0] <= 300
            for call in wait_calls
        )
        assert window._update_thread is None
        assert window._update_worker is None
        assert update_thread in window._retiring_update_threads
        assert update_thread not in window._retiring_threads
        assert window._is_running() is False
        assert window.btn_start.isEnabled() is True
        assert window.btn_play_pause.isEnabled() is True
        assert window.btn_test_frame.isEnabled() is True
        assert window.roi_canvas.isEnabled() is True
        assert window._status_key != "status_cleaning_worker"
        assert window.status_label.text() != tr("en", "status_cleaning_worker")
        assert delete_events == []

        window.load_video(ep)
        assert window._status_key != "status_cleaning_worker"
        assert window.btn_start.isEnabled() is True
        assert window.btn_play_pause.isEnabled() is True
        assert window.btn_test_frame.isEnabled() is True
        assert window.roi_canvas.isEnabled() is True

        release_check.set()
        qtbot.waitUntil(
            lambda: update_thread not in window._retiring_update_threads,
            timeout=5000,
        )
        assert ("worker", False) in delete_events
        assert ("thread", False) in delete_events
        assert (not shiboken6.isValid(update_thread)) or (not update_thread.isRunning())
    finally:
        release_check.set()
        if update_thread is not None and orig_wait is not None and shiboken6.isValid(update_thread):
            if update_thread.isRunning():
                orig_wait(5000)
        window.close()


def test_close_event_uses_bounded_wait_for_retiring_threads(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shiboken6
    from muzhen.core.updater import UpdatePrefsStore
    import muzhen.ui.main_window as mw_mod
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "bounded_close_ep.mp4"
    _make_synthetic_subtitle_mp4(
        ep,
        width=640,
        height=360,
        fps=25,
        duration_sec=0.8,
        cues=((100, 700, "关闭测试"),),
    )

    ocr_entered = threading.Event()
    release_ocr = threading.Event()
    update_entered = threading.Event()
    release_update = threading.Event()

    def slow_ocr(_img: np.ndarray):
        ocr_entered.set()
        release_ocr.wait(timeout=10.0)
        return ([[[[0, 0], [80, 0], [80, 24], [0, 24]], "关闭测试", 0.96]], [0.01])

    def slow_update(_current_version: str):
        update_entered.set()
        release_update.wait(timeout=10.0)
        return None

    cfg_dir = tmp_path / "cfg"
    pipeline = ExtractionPipeline(ocr_engine=OcrEngine(ocr_callable=slow_ocr))
    window = MainWindow(
        preset_store=PresetStore(config_dir=cfg_dir),
        pipeline=pipeline,
        update_prefs_store=UpdatePrefsStore(path=cfg_dir / "settings.json"),
        update_check_fn=slow_update,
        auto_check_updates=False,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)

    extract_thread = None
    update_thread = None
    orig_extract_wait = None
    orig_update_wait = None
    try:
        window.btn_start.click()
        assert ocr_entered.wait(timeout=5.0)
        assert window.check_for_updates_async(manual=False) is True
        assert update_entered.wait(timeout=5.0)

        extract_thread = window._worker_thread
        update_thread = window._update_thread
        assert extract_thread is not None and update_thread is not None

        orig_extract_wait = extract_thread.wait
        orig_update_wait = update_thread.wait

        monkeypatch.setattr(extract_thread, "wait", lambda *_args: False)
        monkeypatch.setattr(update_thread, "wait", lambda *_args: False)

        window._cleanup_worker()
        window._cleanup_update_worker()
        assert extract_thread in window._retiring_threads

        extract_close_waits: list[tuple[object, ...]] = []
        update_close_waits: list[tuple[object, ...]] = []

        def record_extract_wait(*args):
            extract_close_waits.append(args)
            return False

        def record_update_wait(*args):
            update_close_waits.append(args)
            return False

        monkeypatch.setattr(extract_thread, "wait", record_extract_wait)
        monkeypatch.setattr(update_thread, "wait", record_update_wait)

        window.close()

        assert extract_close_waits
        assert all(
            len(call) == 1 and isinstance(call[0], int) and 0 < call[0] <= 1500
            for call in extract_close_waits
        )
        assert update_close_waits
        assert all(
            len(call) == 1 and isinstance(call[0], int) and 0 < call[0] <= 300
            for call in update_close_waits
        )
        assert window._retiring_threads == []
        assert window._retiring_update_threads == []
        assert extract_thread.parent() is None
        assert update_thread.parent() is None
        assert extract_thread in mw_mod._DETACHED_THREADS
        assert update_thread in mw_mod._DETACHED_THREADS

        monkeypatch.setattr(extract_thread, "wait", orig_extract_wait)
        monkeypatch.setattr(update_thread, "wait", orig_update_wait)
        release_ocr.set()
        release_update.set()

        qtbot.waitUntil(
            lambda: (
                extract_thread not in mw_mod._DETACHED_THREADS
                and update_thread not in mw_mod._DETACHED_THREADS
            ),
            timeout=5000,
        )
        assert extract_thread not in mw_mod._DETACHED_WORKERS
        assert update_thread not in mw_mod._DETACHED_WORKERS
        assert (not shiboken6.isValid(extract_thread)) or (not extract_thread.isRunning())
        assert (not shiboken6.isValid(update_thread)) or (not update_thread.isRunning())
    finally:
        release_ocr.set()
        release_update.set()
        if extract_thread is not None and orig_extract_wait is not None and shiboken6.isValid(extract_thread):
            if extract_thread.isRunning():
                orig_extract_wait(5000)
        if update_thread is not None and orig_update_wait is not None and shiboken6.isValid(update_thread):
            if update_thread.isRunning():
                orig_update_wait(5000)


def test_enable_discord_rpc_false_does_not_start_rpc_client(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from muzhen.core.discord_rpc import DiscordRpcClient
    from muzhen.core.updater import UpdatePrefsStore
    from muzhen.ui.main_window import MainWindow

    rpc = DiscordRpcClient(transport_factory=lambda: None)
    cfg1 = tmp_path / "cfg1"
    window1 = MainWindow(
        preset_store=PresetStore(config_dir=cfg1),
        update_prefs_store=UpdatePrefsStore(path=cfg1 / "settings.json"),
        discord_rpc=rpc,
        auto_check_updates=False,
        enable_discord_rpc=False,
    )
    qtbot.addWidget(window1)
    assert rpc.is_running is False
    assert window1._discord_rpc.is_running is False
    window1.close()

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    cfg2 = tmp_path / "cfg2"
    window2 = MainWindow(
        preset_store=PresetStore(config_dir=cfg2),
        update_prefs_store=UpdatePrefsStore(path=cfg2 / "settings.json"),
        auto_check_updates=False,
        enable_discord_rpc=False,
    )
    qtbot.addWidget(window2)
    assert window2._discord_rpc.is_running is False
    window2.close()


def test_bidirectional_playback_highlight_selects_active_cue_without_re_seeking_or_pausing(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "bidir_sync.mp4"
    _make_synthetic_subtitle_mp4(ep, width=640, height=360, fps=25, duration_sec=2.0)

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        auto_check_updates=False,
        enable_discord_rpc=False,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)

    thumb = _make_png_bytes((50, 120, 200))
    window.review_table.set_events(
        [
            SubtitleEvent(1, 100, 500, "第一句", 0.96, False, thumb),
            SubtitleEvent(2, 600, 1100, "第二句", 0.95, False, thumb),
            SubtitleEvent(3, 1200, 1700, "第三句", 0.94, False, thumb),
        ]
    )

    monkeypatch.setattr(window._audio_player, "start", lambda _p, _ms: False)
    monkeypatch.setattr(window._audio_player, "playback_pts_ms", lambda: None)

    seek_calls: list[int] = []
    orig_seek = window.seek_to_ms
    monkeypatch.setattr(
        window,
        "seek_to_ms",
        lambda target_ms: (seek_calls.append(target_ms), orig_seek(target_ms))[1],
    )

    window.start_playback()
    assert window._is_playing is True

    seen_indices: list[int] = []
    for _ in range(45):
        if not window._is_playing:
            break
        window._on_playback_tick()
        rel = window._current_rel_ms()
        sel = window.review_table.selected_event()
        if sel is not None and (not seen_indices or seen_indices[-1] != sel.index):
            if sel.start_ms <= rel < sel.end_ms:
                seen_indices.append(sel.index)
        if seen_indices == [1, 2, 3]:
            break

    assert seen_indices == [1, 2, 3]
    assert window._is_playing is True
    assert seek_calls == []
    window.stop_playback()
    window.close()


def test_keyboard_arrow_navigation_debounces_row_seek_while_click_seeks_immediately(
    qtbot,
) -> None:
    from muzhen.ui.review_table import ReviewTable

    table = ReviewTable()
    qtbot.addWidget(table)
    table.resize(900, 420)
    table.show()

    thumb = _make_png_bytes((80, 160, 240))
    table.set_events(
        [
            SubtitleEvent(1, 100, 400, "第一行", 0.96, False, thumb),
            SubtitleEvent(2, 600, 900, "第二行", 0.95, False, thumb),
            SubtitleEvent(3, 1200, 1500, "第三行", 0.94, False, thumb),
            SubtitleEvent(4, 1800, 2100, "第四行", 0.93, False, thumb),
        ]
    )

    emitted: list[int] = []
    table.row_seek_requested.connect(emitted.append)

    table.table.selectRow(0)
    emitted.clear()
    table.table.setFocus()

    qtbot.keyClick(table.table, Qt.Key.Key_Down)
    qtbot.keyClick(table.table, Qt.Key.Key_Down)
    qtbot.keyClick(table.table, Qt.Key.Key_Down)
    assert emitted == []

    qtbot.waitUntil(lambda: len(emitted) == 1, timeout=1000)
    qtbot.wait(80)
    assert emitted == [1800]

    emitted.clear()
    row1_item = table.table.item(1, 4)
    assert row1_item is not None
    click_pos = table.table.visualItemRect(row1_item).center()
    qtbot.mouseClick(table.table.viewport(), Qt.MouseButton.LeftButton, pos=click_pos)
    assert emitted == [600]


def test_main_window_persists_and_restores_model_formats_output_and_mute_via_app_settings(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import muzhen.core.settings as settings_mod
    from muzhen.core.settings import AppSettingsStore
    from muzhen.ui.main_window import MainWindow

    cfg_dir = tmp_path / "cfg"
    store = AppSettingsStore(path=cfg_dir / "settings.json")
    custom_out_dir = tmp_path / "custom_subs"

    window = MainWindow(
        preset_store=PresetStore(config_dir=cfg_dir),
        settings_store=store,
        auto_check_updates=False,
        enable_discord_rpc=False,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    fast_idx = window.ocr_model_combo.findData("fast")
    assert fast_idx >= 0
    window.ocr_model_combo.setCurrentIndex(fast_idx)
    window.spin_conf.setValue(0.90)

    window.chk_ass.setChecked(True)
    window.chk_srt.setChecked(False)
    window.chk_vtt.setChecked(True)
    window.chk_txt.setChecked(False)

    window.btn_out_custom.click()
    window.custom_dir_edit.setText(str(custom_out_dir))
    window.custom_dir_edit.editingFinished.emit()

    window.toggle_mute()
    assert window.btn_mute.isChecked() is True
    window.btn_toggle_settings.click()
    assert window.btn_toggle_settings.isChecked() is False

    write_calls: list[Path] = []
    real_write_text_atomic = settings_mod.write_text_atomic

    def tracked_write(path: Path, text: str) -> None:
        write_calls.append(path)
        real_write_text_atomic(path, text)

    monkeypatch.setattr(settings_mod, "write_text_atomic", tracked_write)
    window.btn_rpc_off.click()
    assert len(write_calls) == 1

    monkeypatch.setattr(settings_mod, "write_text_atomic", real_write_text_atomic)
    window.close()

    restored = MainWindow(
        preset_store=PresetStore(config_dir=cfg_dir),
        settings_store=store,
        auto_check_updates=False,
        enable_discord_rpc=False,
        language="en",
    )
    qtbot.addWidget(restored)
    restored.show()

    assert restored.ocr_model_combo.currentData() == "fast"
    assert restored.spin_conf.value() == pytest.approx(0.90)
    assert restored.chk_ass.isChecked() is True
    assert restored.chk_srt.isChecked() is False
    assert restored.chk_vtt.isChecked() is True
    assert restored.chk_txt.isChecked() is False
    assert restored.btn_out_custom.isChecked() is True
    assert restored.custom_dir_edit.text() == str(custom_out_dir)
    assert restored.btn_mute.isChecked() is True
    assert restored._audio_player.is_muted() is True
    assert restored.btn_toggle_settings.isChecked() is False
    assert restored.settings_panel.isVisible() is False
    assert restored.btn_rpc_off.isChecked() is True
    restored.close()


def test_seek_clears_stale_test_result_label_and_retranslate_updates_flag_reasons(
    qtbot, tmp_path: Path
) -> None:
    from muzhen.ui.i18n import localize_flag_reason, tr
    from muzhen.ui.main_window import MainWindow

    ep = tmp_path / "retranslate_test_result.mp4"
    _make_synthetic_subtitle_mp4(
        ep,
        width=640,
        height=360,
        fps=25,
        duration_sec=1.2,
        cues=((100, 1000, "测试字幕"),),
    )

    fake_ocr = OcrEngine(
        ocr_callable=lambda _img: (
            [[[[0, 0], [80, 0], [80, 24], [0, 24]], "测试字幕", 0.94]],
            [0.01],
        )
    )
    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        pipeline=ExtractionPipeline(ocr_engine=fake_ocr),
        auto_check_updates=False,
        enable_discord_rpc=False,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()
    window.load_video(ep)

    raw_reason = "Low confidence (0.72); Suspicious chars: §"
    window.review_table.set_events(
        [
            SubtitleEvent(
                index=1,
                start_ms=100,
                end_ms=900,
                text="测试字幕§",
                confidence=0.72,
                flagged=True,
                thumbnail_png=_make_png_bytes((200, 100, 50)),
                flag_reason=raw_reason,
            )
        ]
    )

    assert window.test_current_frame() is True
    qtbot.waitUntil(lambda: not window._is_frame_testing(), timeout=5000)

    for lang_code in ("en", "vi", "zh"):
        window.set_language(lang_code, persist=False)
        expected_test = tr(
            lang_code, "status_frame_test_ocr", text="测试字幕", conf=0.94
        )
        assert window.test_result_label.text() == expected_test
        assert window.test_result_label.toolTip() == expected_test
        assert window.status_label.toolTip() == window.status_label.text()

        expected_flag = localize_flag_reason(lang_code, raw_reason)
        assert window.review_table.lbl_flag_reason.text() == expected_flag
        row_item = window.review_table.table.item(0, 4)
        assert row_item is not None
        assert row_item.toolTip() == expected_flag

    window.seek_to_ms(window._start_pts_ms + 400)
    assert window.test_result_label.text() == ""
    assert window.test_result_label.toolTip() == ""
    window.close()


def test_close_before_show_does_not_overwrite_persisted_splitter_or_geometry(
    qtbot, tmp_path: Path
) -> None:
    from muzhen.core.settings import AppSettingsStore
    from muzhen.ui.main_window import MainWindow

    cfg_dir = tmp_path / "cfg"
    store = AppSettingsStore(path=cfg_dir / "settings.json")
    sentinel_geom = "AQIDBA=="
    store.update(
        splitter_sizes=[268, 456, 436],
        window_geometry_b64=sentinel_geom,
        settings_visible=False,
    )

    window = MainWindow(
        preset_store=PresetStore(config_dir=cfg_dir),
        settings_store=store,
        auto_check_updates=False,
        enable_discord_rpc=False,
        language="en",
    )
    qtbot.addWidget(window)
    assert window.isVisible() is False
    window.close()

    after = store.load()
    assert after.splitter_sizes == [268, 456, 436]
    assert after.window_geometry_b64 == sentinel_geom
    assert after.settings_visible is False


def test_build_studio_dark_qss_supports_translucent_and_solid_modes_with_pt_fonts(
    qtbot,
) -> None:
    import re
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtWidgets import QApplication
    from muzhen.ui.theme import (
        STUDIO_DARK_QSS,
        _escape_qss_url,
        apply_studio_theme,
        build_studio_dark_qss,
        build_studio_palette,
    )

    solid_qss = build_studio_dark_qss(translucent=False)
    mica_qss = build_studio_dark_qss(translucent=True)

    assert solid_qss == STUDIO_DARK_QSS
    assert solid_qss != mica_qss

    assert "QMainWindow {\n    background-color: #191919;" in solid_qss
    assert "QMainWindow {\n    background-color: transparent;" in mica_qss
    assert "QDialog {\n    background-color: #191919;" in solid_qss
    assert "QDialog {\n    background-color: #191919;" in mica_qss

    assert (
        "QWidget#centralWidget, QWidget#workbenchGutter {\n    background-color: #191919;"
        in solid_qss
    )
    assert (
        "QWidget#centralWidget, QWidget#workbenchGutter {\n    background-color: transparent;"
        in mica_qss
    )

    assert 'QFrame[panel="true"], QFrame[card="true"] {\n    background-color: #202020;' in solid_qss
    assert (
        'QFrame[panel="true"], QFrame[card="true"] {\n    background-color: rgba(28, 28, 28, 0.68);'
        in mica_qss
    )
    assert "QFrame#panelHeader {\n    background-color: #262626;" in solid_qss
    assert (
        "QFrame#panelHeader {\n    background-color: rgba(38, 38, 38, 0.56);"
        in mica_qss
    )

    for qss in (solid_qss, mica_qss):
        assert "QToolTip {\n    background-color: #2C2C2C;" in qss
        assert "QComboBox QAbstractItemView {\n    background-color: #242424;" in qss
        assert "RoiCanvas {\n    background-color: #0B0B0B;" in qss
        assert "QLabel#roiPreviewLabel {\n    background-color: #0B0B0B;" in qss
        assert '"Segoe UI Variable Text"' in qss
        assert re.findall(r"font-size\s*:\s*[^;]*px", qss) == []
        assert re.search(r"font-size\s*:\s*[0-9.]+pt", qss) is not None
        assert "/*" not in qss
        assert "letter-spacing: 0.9px" not in qss
        assert "QFrame#topBar" not in qss

    assert _escape_qss_url(Path("C:/tmp/assets/check.svg")) == "C:/tmp/assets/check.svg"

    class _FakeQuotedPath:
        def as_posix(self) -> str:
            return 'C:/tmp/a\\b/"icon".svg'

    assert _escape_qss_url(_FakeQuotedPath()) == 'C:/tmp/a\\\\b/\\"icon\\".svg'

    palette = build_studio_palette()
    assert palette.color(QPalette.ColorRole.Window) == QColor("#191919")
    assert palette.color(QPalette.ColorRole.WindowText) == QColor("#F3F3F3")
    assert palette.color(QPalette.ColorRole.Base) == QColor("#202020")
    assert palette.color(QPalette.ColorRole.AlternateBase) == QColor("#1A1A1A")
    assert palette.color(QPalette.ColorRole.ToolTipBase) == QColor("#2C2C2C")
    assert palette.color(QPalette.ColorRole.Button) == QColor("#2D2D2D")
    assert palette.color(QPalette.ColorRole.Highlight) == QColor("#2D8CEB")
    assert palette.color(QPalette.ColorRole.Shadow) == QColor("#0B0B0B")

    app = QApplication.instance()
    assert isinstance(app, QApplication)
    try:
        apply_studio_theme(app, translucent=True)
        assert app.property("_muzhen_translucent_qss") is True
        assert "rgba(28, 28, 28, 0.68)" in app.styleSheet()
        assert "Segoe UI Variable Text" in app.font().families()
    finally:
        apply_studio_theme(app, translucent=False)
    assert app.property("_muzhen_translucent_qss") is False
    assert "#202020" in app.styleSheet()


def test_make_icon_caches_rendered_pixmaps_across_calls(
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    import muzhen.ui.icons as icons_mod

    icons_mod.clear_icon_cache()
    render_calls: list[tuple[str, str, int]] = []
    real_render = icons_mod._render_svg_pixmap_uncached

    def spy_render(svg_body: str, color: str, size: int) -> QPixmap:
        render_calls.append((svg_body, color, size))
        return real_render(svg_body, color, size)

    monkeypatch.setattr(icons_mod, "_render_svg_pixmap_uncached", spy_render)

    icon1 = icons_mod.make_icon("play", size=14)
    assert not icon1.isNull()
    assert not icon1.pixmap(14, 14).isNull()
    assert len(render_calls) == 2

    icon2 = icons_mod.make_icon("play", size=14)
    assert not icon2.isNull()
    assert len(render_calls) == 2

    icon3 = icons_mod.make_icon("play", color="#FFFFFF", size=14)
    assert not icon3.isNull()
    assert len(render_calls) == 3

    icon4 = icons_mod.make_icon("play", size=16)
    assert not icon4.isNull()
    assert len(render_calls) == 5

    icons_mod.clear_icon_cache()
    icon5 = icons_mod.make_icon("play", size=14)
    assert not icon5.isNull()
    assert len(render_calls) == 7


def test_backdrop_selector_switches_mode_live_persists_and_falls_back_cleanly_offscreen(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QApplication
    from muzhen.core.settings import AppSettingsStore
    from muzhen.ui.i18n import tr
    import muzhen.ui.main_window as mw_mod
    from muzhen.ui.main_window import MainWindow
    from muzhen.ui.theme import apply_studio_theme

    cfg_dir = tmp_path / "cfg"
    store = AppSettingsStore(path=cfg_dir / "settings.json")

    window = MainWindow(
        preset_store=PresetStore(config_dir=cfg_dir),
        settings_store=store,
        auto_check_updates=False,
        enable_discord_rpc=False,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    combo_modes = [
        window.backdrop_combo.itemData(i) for i in range(window.backdrop_combo.count())
    ]
    assert combo_modes == ["mica", "mica_alt", "acrylic", "solid"]
    assert window.backdrop_combo.currentData() == "mica"
    assert window._translucent_active is False
    assert window.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground) is False

    acrylic_idx = window.backdrop_combo.findData("acrylic")
    assert acrylic_idx >= 0
    window.backdrop_combo.setCurrentIndex(acrylic_idx)
    assert window._backdrop_mode == "acrylic"
    assert store.load().backdrop_mode == "acrylic"
    assert window._translucent_active is False
    assert window.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground) is False

    assert window.set_backdrop_mode("unknown_glass", persist=False) is False
    assert window._backdrop_mode == "mica"
    assert window.backdrop_combo.currentData() == "mica"

    alt_idx = window.backdrop_combo.findData("mica_alt")
    assert alt_idx >= 0
    window.backdrop_combo.setCurrentIndex(alt_idx)
    assert store.load().backdrop_mode == "mica_alt"
    window.close()

    reloaded = MainWindow(
        preset_store=PresetStore(config_dir=cfg_dir),
        settings_store=store,
        auto_check_updates=False,
        enable_discord_rpc=False,
        language="en",
    )
    qtbot.addWidget(reloaded)
    reloaded.show()
    assert reloaded._backdrop_mode == "mica_alt"
    assert reloaded.backdrop_combo.currentData() == "mica_alt"

    for lang_code in ("en", "vi", "zh"):
        reloaded.set_language(lang_code, persist=False)
        assert reloaded.lbl_appearance.text() == tr(lang_code, "appearance_label")
        assert [
            reloaded.backdrop_combo.itemText(i)
            for i in range(reloaded.backdrop_combo.count())
        ] == [
            tr(lang_code, "backdrop_mica"),
            tr(lang_code, "backdrop_mica_alt"),
            tr(lang_code, "backdrop_acrylic"),
            tr(lang_code, "backdrop_solid"),
        ]
        assert reloaded.backdrop_combo.currentData() == "mica_alt"

    app = QApplication.instance()
    assert isinstance(app, QApplication)
    dwm_calls: list[tuple[int, str]] = []

    def fake_apply_backdrop(hwnd: int, mode: str) -> bool:
        dwm_calls.append((hwnd, mode))
        return mode != "solid"

    monkeypatch.setattr(mw_mod, "apply_window_backdrop", fake_apply_backdrop)
    reloaded._custom_frame_enabled = True
    try:
        assert reloaded.set_backdrop_mode("mica", persist=False) is True
        assert reloaded._translucent_active is True
        assert reloaded.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground) is True
        assert app.property("_muzhen_translucent_qss") is True
        assert "rgba(28, 28, 28, 0.68)" in app.styleSheet()

        assert reloaded.set_backdrop_mode("solid", persist=False) is False
        assert reloaded._translucent_active is False
        assert reloaded.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground) is False
        assert app.property("_muzhen_translucent_qss") is False
        assert "#202020" in app.styleSheet()
        assert [mode for _hwnd, mode in dwm_calls] == ["mica", "solid"]
    finally:
        reloaded._custom_frame_enabled = False
        reloaded.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
        apply_studio_theme(app, translucent=False)
        reloaded.close()


def test_minimum_size_hint_stays_within_1280x672_across_all_languages_and_backdrop_modes(
    qtbot, tmp_path: Path
) -> None:
    from PySide6.QtWidgets import QWidget
    from muzhen.core.settings import AppSettingsStore
    from muzhen.ui.main_window import MainWindow

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        settings_store=AppSettingsStore(tmp_path / "settings.json"),
        auto_check_updates=False,
        enable_discord_rpc=False,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    assert window.centralWidget() is not None
    assert window.centralWidget().objectName() == "centralWidget"
    gutter = window.findChild(QWidget, "workbenchGutter")
    assert gutter is not None
    assert gutter.styleSheet() == ""

    assert window.review_table.preview_label.objectName() == "roiPreviewLabel"
    assert "#0B0B0B" in window.review_table.preview_label.styleSheet()

    for lang_code in ("en", "vi", "zh"):
        window.set_language(lang_code, persist=False)
        for mode in ("mica", "mica_alt", "acrylic", "solid"):
            window.set_backdrop_mode(mode, persist=False)
            window.btn_toggle_settings.setChecked(True)
            expanded = window.minimumSizeHint()
            assert expanded.width() <= 1280, f"{lang_code}/{mode} w={expanded.width()}"
            assert expanded.height() <= 672, f"{lang_code}/{mode} h={expanded.height()}"

            window.btn_toggle_settings.setChecked(False)
            collapsed = window.minimumSizeHint()
            assert collapsed.width() <= 1280, f"{lang_code}/{mode} w={collapsed.width()}"
            assert collapsed.height() <= 672, f"{lang_code}/{mode} h={collapsed.height()}"

    window.close()


def test_review_table_uses_scroll_per_pixel_and_fluent_delegate_preserving_table_api(
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QAbstractItemView
    import muzhen.ui.review_table as rt_mod
    from muzhen.ui.review_table import ReviewTable, _SubtitleTableWidget
    from muzhen.ui.theme import build_studio_dark_qss

    for translucent in (False, True):
        qss = build_studio_dark_qss(translucent=translucent)
        assert "QHeaderView {\n    background: transparent;\n    border: none;\n}" in qss

    table = ReviewTable()
    qtbot.addWidget(table)
    table.resize(640, 420)
    table.show()

    assert isinstance(table.table, _SubtitleTableWidget)
    assert table.table.verticalScrollMode() == QAbstractItemView.ScrollMode.ScrollPerPixel
    assert table.table.horizontalScrollMode() == QAbstractItemView.ScrollMode.ScrollPerPixel

    delegate_cls = getattr(rt_mod, "_FluentSubtitleDelegate", None)
    flagged_role = getattr(rt_mod, "_FLAGGED_ROLE", None)
    assert delegate_cls is not None
    assert flagged_role is not None
    assert isinstance(table.table.itemDelegate(), delegate_cls)

    ev_flagged = SubtitleEvent(
        index=1,
        start_ms=100,
        end_ms=900,
        text="你好\n世界",
        confidence=0.68,
        flagged=True,
        thumbnail_png=_make_png_bytes((220, 140, 60)),
        flag_reason="Low confidence (0.68)",
    )
    ev_clean = SubtitleEvent(
        index=2,
        start_ms=1000,
        end_ms=2200,
        text="清晰字幕",
        confidence=0.97,
        flagged=False,
        thumbnail_png=_make_png_bytes((60, 180, 120)),
        flag_reason="",
    )
    table.set_events([ev_flagged, ev_clean])

    stt0 = table.table.item(0, 0)
    stt1 = table.table.item(1, 0)
    assert stt0 is not None and stt1 is not None
    assert stt0.data(flagged_role) is True
    assert stt1.data(flagged_role) is False

    rendered = table.table.viewport().grab()
    assert not rendered.isNull()
    assert rendered.width() > 0 and rendered.height() > 0

    assert table.mark_selected_ok() is True
    assert table.table.item(0, 0).data(flagged_role) is False
    assert table.undo() is True
    assert table.table.item(0, 0).data(flagged_role) is True

    captured_pixmaps: list[QPixmap] = []
    orig_set_pixmap = table.preview_label.setPixmap

    def spy_set_pixmap(pm: QPixmap) -> None:
        captured_pixmaps.append(QPixmap(pm))
        orig_set_pixmap(pm)

    monkeypatch.setattr(table.preview_label, "devicePixelRatioF", lambda: 2.0)
    monkeypatch.setattr(table.preview_label, "setPixmap", spy_set_pixmap)
    table._update_preview_pixmap()
    assert len(captured_pixmaps) == 1
    scaled_pm = captured_pixmaps[0]
    assert not scaled_pm.isNull()
    target_size = table.preview_label.size()
    expected = table._raw_pixmap.scaled(
        max(1, int(round(target_size.width() * 2.0))),
        max(1, int(round(target_size.height() * 2.0))),
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    assert scaled_pm.size() == expected.size()
    assert scaled_pm.devicePixelRatio() == pytest.approx(2.0)
    assert not table.preview_label.pixmap().isNull()


def test_review_table_vietnamese_buttons_not_clipped_and_find_status_retranslates(
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtCore import QAbstractAnimation
    from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout
    from muzhen.ui.i18n import tr
    import muzhen.ui.review_table as rt_mod
    from muzhen.ui.review_table import ReviewTable

    table = ReviewTable()
    qtbot.addWidget(table)
    table.resize(640, 420)
    table.show()

    table.set_language("vi")
    for btn in (table.btn_mark_ok, table.btn_replace_all):
        btn.ensurePolished()
        text_w = btn.fontMetrics().horizontalAdvance(btn.text())
        icon_w = btn.iconSize().width() + 4 if not btn.icon().isNull() else 0
        assert btn.minimumSizeHint().width() >= text_w + icon_w + 8
        assert btn.minimumSizeHint().width() > 84

    find_layout = table.find_bar.layout()
    assert isinstance(find_layout, QVBoxLayout)
    assert find_layout.count() == 2
    assert isinstance(find_layout.itemAt(0).layout(), QHBoxLayout)
    assert isinstance(find_layout.itemAt(1).layout(), QHBoxLayout)

    table.set_language("en")
    table.set_events(
        [
            SubtitleEvent(1, 0, 500, "foo one", 0.95, False, None),
            SubtitleEvent(2, 600, 1200, "foo two", 0.95, False, None),
        ]
    )

    table.open_find_bar(focus_replace=False)
    assert table.find_bar.isVisible() is True
    assert hasattr(table, "_find_bar_anim")
    assert table._find_bar_anim.state() == QAbstractAnimation.State.Stopped

    table.find_edit.setText("foo")
    table.replace_edit.setText("bar")
    assert table.replace_all() == 2
    assert table.lbl_find_status.text() == tr("en", "find_replaced_count", count=2)

    table.set_language("vi")
    assert table.lbl_find_status.text() == tr("vi", "find_replaced_count", count=2)

    table.set_language("zh")
    assert table.lbl_find_status.text() == tr("zh", "find_replaced_count", count=2)

    table.close_find_bar()
    assert table.find_bar.isVisible() is False
    assert table._find_bar_anim.state() == QAbstractAnimation.State.Stopped

    monkeypatch.setattr(rt_mod, "is_os_animations_enabled", lambda: True)
    table.open_find_bar(focus_replace=True)
    assert table.find_bar.isVisible() is True
    qtbot.waitUntil(
        lambda: table._find_bar_anim.state() == QAbstractAnimation.State.Stopped,
        timeout=2000,
    )
    assert table.find_bar.isVisible() is True
    assert table.find_bar.maximumHeight() == rt_mod._QWIDGETSIZE_MAX

    table.close_find_bar()
    qtbot.waitUntil(
        lambda: table._find_bar_anim.state() == QAbstractAnimation.State.Stopped,
        timeout=2000,
    )
    assert table.find_bar.isVisible() is False
    assert table.find_bar.maximumHeight() == rt_mod._QWIDGETSIZE_MAX


def test_roi_canvas_renders_bgr888_smoothly_and_clears_drag_on_disable(qtbot) -> None:
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QFocusEvent
    from PySide6.QtWidgets import QApplication
    import muzhen.ui.roi_canvas as rc_mod
    from muzhen.ui.roi_canvas import RoiCanvas

    assert not hasattr(rc_mod, "cv2")

    canvas = RoiCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 300)
    canvas.show()

    blue_bgr = np.zeros((180, 640, 3), dtype=np.uint8)
    blue_bgr[:, :] = (255, 0, 0)
    canvas.set_frame(blue_bgr)
    assert canvas._frame_pixmap is not None
    blue_px = canvas._frame_pixmap.toImage().pixelColor(10, 10)
    assert (blue_px.red(), blue_px.green(), blue_px.blue()) == (0, 0, 255)

    red_bgr = np.zeros((180, 640, 3), dtype=np.uint8)
    red_bgr[:, :] = (0, 0, 255)
    canvas.set_frame(red_bgr)
    assert canvas._frame_pixmap is not None
    red_px = canvas._frame_pixmap.toImage().pixelColor(10, 10)
    assert (red_px.red(), red_px.green(), red_px.blue()) == (255, 0, 0)

    gray_2d = np.full((180, 640), 128, dtype=np.uint8)
    mask_3ch = np.zeros((180, 640, 3), dtype=np.uint8)
    mask_3ch[40:80, 100:200, 1] = 255
    canvas.set_frame(gray_2d, mask=mask_3ch)
    assert canvas._frame_pixmap is not None and not canvas._frame_pixmap.isNull()
    assert canvas._mask_pixmap is not None and not canvas._mask_pixmap.isNull()
    assert canvas._mask_is_full_frame is True

    mask_1ch = np.zeros((60, 120, 1), dtype=np.uint8)
    mask_1ch[10:30, 10:50, 0] = 255
    canvas.set_frame(blue_bgr, mask=mask_1ch)
    assert canvas._mask_pixmap is not None and not canvas._mask_pixmap.isNull()
    assert canvas._mask_is_full_frame is False

    grabbed = canvas.grab().toImage()
    assert not grabbed.isNull()
    border_px = grabbed.pixelColor(200, 5)
    assert (border_px.red(), border_px.green(), border_px.blue()) == (11, 11, 11)

    drag_pt = QPoint(200, 150)
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=drag_pt)
    assert canvas._drag_mode is not None
    canvas.setEnabled(False)
    assert canvas._drag_mode is None

    canvas.setEnabled(True)
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=drag_pt)
    assert canvas._drag_mode is not None
    QApplication.sendEvent(canvas, QFocusEvent(QEvent.Type.FocusOut))
    assert canvas._drag_mode is None


def test_settings_toggle_animation_completes_synchronously_in_offscreen_mode(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtCore import QAbstractAnimation, QEasingCurve, QPropertyAnimation
    from muzhen.core.settings import AppSettingsStore
    import muzhen.ui.main_window as mw_mod
    from muzhen.ui.main_window import MainWindow

    dwm_calls: list[str] = []
    monkeypatch.setattr(
        mw_mod,
        "apply_window_backdrop",
        lambda _hwnd, mode: (dwm_calls.append(mode), mode != "solid")[1],
    )

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        settings_store=AppSettingsStore(tmp_path / "settings.json"),
        auto_check_updates=False,
        enable_discord_rpc=False,
        language="en",
    )
    qtbot.addWidget(window)

    window._custom_frame_enabled = True
    assert window.set_backdrop_mode("acrylic", persist=False) is False
    assert dwm_calls == []
    window._custom_frame_enabled = False

    window.show()

    assert hasattr(window, "_settings_anim")
    assert isinstance(window._settings_anim, QPropertyAnimation)
    assert 150 <= window._settings_anim.duration() <= 180
    assert window._settings_anim.easingCurve().type() == QEasingCurve.Type.OutCubic

    window.btn_toggle_settings.click()
    assert window.settings_panel.isVisible() is False
    assert window._settings_anim.state() == QAbstractAnimation.State.Stopped
    assert window.settings_panel.minimumWidth() == 244
    assert window.settings_panel.maximumWidth() == 380

    window.btn_toggle_settings.click()
    assert window.settings_panel.isVisible() is True
    assert window._settings_anim.state() == QAbstractAnimation.State.Stopped
    assert window.settings_panel.minimumWidth() == 244
    assert window.settings_panel.maximumWidth() == 380

    monkeypatch.setattr(mw_mod, "is_os_animations_enabled", lambda: True)
    window.btn_toggle_settings.click()
    assert window._settings_anim.state() == QAbstractAnimation.State.Running

    window.btn_toggle_settings.click()
    qtbot.waitUntil(
        lambda: window._settings_anim.state() == QAbstractAnimation.State.Stopped,
        timeout=2000,
    )
    assert window.settings_panel.isVisible() is True
    assert window.settings_panel.minimumWidth() == 244
    assert window.settings_panel.maximumWidth() == 380
    assert window._saved_settings_width >= 244

    window.btn_toggle_settings.click()
    qtbot.waitUntil(
        lambda: window._settings_anim.state() == QAbstractAnimation.State.Stopped,
        timeout=2000,
    )
    assert window.settings_panel.isVisible() is False
    assert window.settings_panel.minimumWidth() == 244
    assert window.settings_panel.maximumWidth() == 380

    window.close()


def test_main_window_paint_event_clears_translucent_backing_store_without_trails(
    qtbot, tmp_path: Path
):
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QColor, QImage, QPainter, QRegion
    from PySide6.QtWidgets import QApplication
    from muzhen.core.settings import AppSettingsStore
    from muzhen.ui.main_window import MainWindow
    from muzhen.ui.theme import apply_studio_theme

    app = QApplication.instance()
    assert isinstance(app, QApplication)
    prev_qss = app.styleSheet()
    prev_prop = app.property("_muzhen_translucent_qss")
    try:
        apply_studio_theme(app, translucent=True)
        window = MainWindow(
            preset_store=PresetStore(config_dir=tmp_path / "cfg"),
            settings_store=AppSettingsStore(tmp_path / "cfg" / "settings.json"),
            auto_check_updates=False,
            enable_discord_rpc=False,
            language="en",
        )
        qtbot.addWidget(window)
        window.resize(1160, 680)
        window._translucent_active = True
        window.show()
        QApplication.processEvents()

        target = QImage(window.size(), QImage.Format.Format_ARGB32_Premultiplied)
        target.fill(QColor(76, 194, 255, 220))
        painter = QPainter(target)
        try:
            window.render(
                painter,
                QPoint(0, 0),
                QRegion(window.rect()),
                window.RenderFlag.DrawWindowBackground,
            )
        finally:
            painter.end()

        sample = target.pixelColor(window.width() // 2, window.height() // 2)
        assert sample.getRgb() == (0, 0, 0, 0)

        window._translucent_active = False
        apply_studio_theme(app, translucent=False)
        solid_target = QImage(window.size(), QImage.Format.Format_ARGB32_Premultiplied)
        solid_target.fill(QColor(76, 194, 255, 220))
        solid_painter = QPainter(solid_target)
        try:
            window.render(
                solid_painter,
                QPoint(0, 0),
                QRegion(window.rect()),
                window.RenderFlag.DrawWindowBackground,
            )
        finally:
            solid_painter.end()

        solid_sample = solid_target.pixelColor(window.width() // 2, window.height() // 2)
        assert solid_sample.alpha() == 255
        assert solid_sample.red() == 25
        assert solid_sample.green() == 25
        assert solid_sample.blue() == 25

        window.close()
    finally:
        app.setProperty("_muzhen_translucent_qss", prev_prop)
        app.setStyleSheet(prev_qss)


def test_completion_sound_plays_on_extraction_finish_respects_toggle_and_preview_button(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from PySide6.QtWidgets import QMessageBox
    from muzhen.core.settings import AppSettingsStore
    from muzhen.ui.main_window import MainWindow

    settings_store = AppSettingsStore(tmp_path / "cfg" / "settings.json")
    played: list[str] = []

    def _spy_sound() -> bool:
        played.append("chime")
        return True

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        settings_store=settings_store,
        unsaved_confirm_fn=lambda: True,
        auto_check_updates=False,
        enable_discord_rpc=False,
        language="en",
        completion_sound_fn=_spy_sound,
    )
    qtbot.addWidget(window)
    assert window.chk_completion_sound.isChecked() is True
    assert window.btn_test_sound.isEnabled() is True

    fake_result = ExtractResult(
        video_path=tmp_path / "ep01.mp4",
        width=640,
        height=360,
        duration_ms=1000,
        elapsed_sec=0.5,
        events=[
            SubtitleEvent(
                index=1,
                start_ms=100,
                end_ms=900,
                text="你好",
                confidence=0.99,
                flagged=False,
                thumbnail_png=_make_png_bytes(),
            )
        ],
        frame_pts_ms=[0, 100, 900],
    )
    window._worker_manager.extraction_finished.emit(fake_result)
    assert len(played) == 1

    window._worker_manager.extraction_cancelled.emit()
    assert len(played) == 1

    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **kw: None))
    window._worker_manager.extraction_failed.emit("boom")
    assert len(played) == 1

    window.chk_completion_sound.setChecked(False)
    assert settings_store.load().completion_sound_enabled is False

    window._worker_manager.extraction_finished.emit(fake_result)
    assert len(played) == 1

    window.btn_test_sound.click()
    assert len(played) == 2

    window.close()

    reopened = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "cfg"),
        settings_store=settings_store,
        auto_check_updates=False,
        enable_discord_rpc=False,
        language="vi",
        completion_sound_fn=_spy_sound,
    )
    qtbot.addWidget(reopened)
    assert reopened.chk_completion_sound.isChecked() is False
    assert reopened.chk_completion_sound.text() == "Âm báo hoàn tất"
    reopened.close()

