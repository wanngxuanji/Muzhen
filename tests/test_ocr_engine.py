from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import pytest

from muzhen.core.models import ExtractionCancelled, OcrSegment, RawSegment
from muzhen.core.ocr_engine import OcrEngine

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load_bgr(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    assert img is not None, f"Failed to decode fixture: {path}"
    return img


def _make_bgr(h: int, w: int, color: tuple[int, int, int] = (20, 20, 20)) -> np.ndarray:
    return np.full((h, w, 3), color, dtype=np.uint8)


def test_ocr_engine_reexported_from_core_package():
    from muzhen.core import OcrEngine as ReexportedOcrEngine

    assert ReexportedOcrEngine is OcrEngine


def test_prepare_roi_for_ocr_normalizes_scale_without_synthetic_borders():
    from muzhen.core.ocr_engine import _prepare_roi_for_ocr

    small_roi = _make_bgr(28, 160, color=(200, 180, 160))
    prep_small = _prepare_roi_for_ocr(small_roi)
    assert prep_small.shape[0] == 96
    assert prep_small.shape[1] == 549
    assert int(prep_small[0, 0, 0]) == 200

    normal_roi = _make_bgr(96, 160, color=(120, 120, 120))
    prep_norm = _prepare_roi_for_ocr(normal_roi)
    assert prep_norm.shape == (96, 160, 3)

    wide_roi = _make_bgr(170, 1536, color=(80, 80, 80))
    prep_wide = _prepare_roi_for_ocr(wide_roi)
    assert prep_wide.shape[1] == 960
    assert prep_wide.shape[0] == 106


def test_recognize_roi_sorts_multiline_boxes_and_uses_min_confidence():
    def fake_ocr(_img: np.ndarray):
        items = [
            [[[200.0, 60.0], [300.0, 60.0], [300.0, 80.0], [200.0, 80.0]], "world", 0.95],
            [[[150.0, 12.0], [250.0, 12.0], [250.0, 32.0], [150.0, 32.0]], "B", 0.91],
            [[[20.0, 63.0], [120.0, 63.0], [120.0, 83.0], [20.0, 83.0]], "hello", 0.73],
            [[[20.0, 10.0], [100.0, 10.0], [100.0, 30.0], [20.0, 30.0]], "A", 0.99],
        ]
        return (items, [0.01])

    engine = OcrEngine(ocr_callable=fake_ocr)
    text, conf = engine.recognize_roi(_make_bgr(96, 360))

    assert text == "A B\nhello world"
    assert conf == pytest.approx(0.73)


def test_recognize_roi_empty_and_confidence_clipping():
    empty_engine = OcrEngine(ocr_callable=lambda _img: (None, None))
    assert empty_engine.recognize_roi(_make_bgr(64, 160)) == ("", 0.0)
    assert empty_engine.recognize_roi(np.empty((0, 0, 3), dtype=np.uint8)) == ("", 0.0)

    high_conf_engine = OcrEngine(
        ocr_callable=lambda _img: (
            [[[[0, 0], [10, 0], [10, 20], [0, 20]], "好", 1.15]],
            [0.01],
        )
    )
    assert high_conf_engine.recognize_roi(_make_bgr(64, 160)) == ("好", 1.0)

    low_conf_engine = OcrEngine(
        ocr_callable=lambda _img: (
            [[[[0, 0], [10, 0], [10, 20], [0, 20]], "好", -0.2]],
            [0.01],
        )
    )
    assert low_conf_engine.recognize_roi(_make_bgr(64, 160)) == ("好", 0.0)


def test_encode_thumbnail_png_valid_and_empty_raises():
    engine = OcrEngine(ocr_callable=lambda _img: (None, None))
    roi = _make_bgr(50, 120, color=(40, 120, 200))

    png_bytes = engine.encode_thumbnail_png(roi)
    assert isinstance(png_bytes, bytes)
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    decoded = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == roi.shape

    with pytest.raises(ValueError):
        engine.encode_thumbnail_png(np.empty((0, 0, 3), dtype=np.uint8))


def test_process_segments_emits_progress_and_respects_cancellation():
    calls = 0

    def fake_ocr(_img: np.ndarray):
        nonlocal calls
        calls += 1
        return ([[[[0, 0], [40, 0], [40, 20], [0, 20]], f"line{calls}", 0.9]], [0.01])

    engine = OcrEngine(ocr_callable=fake_ocr)
    segments = [
        RawSegment(start_ms=0, end_ms=500, peak_bgr=_make_bgr(56, 160), frame_index=0),
        RawSegment(start_ms=500, end_ms=1000, peak_bgr=_make_bgr(56, 160), frame_index=12),
        RawSegment(start_ms=1000, end_ms=1500, peak_bgr=_make_bgr(56, 160), frame_index=24),
    ]
    progress: list[tuple[int, int]] = []

    out = engine.process_segments(
        segments,
        progress_cb=lambda cur, tot: progress.append((cur, tot)),
    )
    assert len(out) == 3
    assert all(isinstance(seg, OcrSegment) for seg in out)
    assert [seg.text for seg in out] == ["line1", "line2", "line3"]
    assert all(seg.thumbnail_png.startswith(b"\x89PNG\r\n\x1a\n") for seg in out)
    assert progress == [(1, 3), (2, 3), (3, 3)]

    calls = 0
    cancel_progress: list[tuple[int, int]] = []
    check_count = 0

    def cancel_on_second() -> bool:
        nonlocal check_count
        check_count += 1
        return check_count >= 2

    with pytest.raises(ExtractionCancelled):
        engine.process_segments(
            segments,
            progress_cb=lambda cur, tot: cancel_progress.append((cur, tot)),
            cancel_check=cancel_on_second,
        )
    assert calls == 1
    assert cancel_progress == [(1, 3)]


def test_recognize_roi_parses_rapidocr_v3_output_object():
    class FakeRapidOCROutput:
        def __init__(self, boxes, txts, scores):
            self.boxes = boxes
            self.txts = txts
            self.scores = scores

    def fake_v3_ocr(_img: np.ndarray):
        boxes = np.array(
            [
                [[120.0, 50.0], [220.0, 50.0], [220.0, 74.0], [120.0, 74.0]],
                [[10.0, 52.0], [100.0, 52.0], [100.0, 76.0], [10.0, 76.0]],
            ],
            dtype=np.float32,
        )
        return FakeRapidOCROutput(boxes=boxes, txts=("米娜", "筱语"), scores=(0.98, 0.94))

    engine = OcrEngine(ocr_callable=fake_v3_ocr)
    text, conf = engine.recognize_roi(_make_bgr(64, 300))
    assert text == "筱语 米娜"
    assert conf == pytest.approx(0.94)

    empty_v3 = OcrEngine(ocr_callable=lambda _img: FakeRapidOCROutput(None, None, None))
    assert empty_v3.recognize_roi(_make_bgr(64, 300)) == ("", 0.0)


def test_ocr_engine_rejects_invalid_model_preset():
    with pytest.raises(ValueError, match="Unsupported OCR model preset"):
        OcrEngine(provider="cpu", ocr_model="unknown")


def test_available_providers_and_directml_fallback(monkeypatch, caplog):
    import onnxruntime
    import rapidocr

    monkeypatch.setattr(
        onnxruntime,
        "get_available_providers",
        lambda: ["AzureExecutionProvider", "CPUExecutionProvider"],
    )
    assert OcrEngine.available_providers() == ["cpu"]

    monkeypatch.setattr(
        onnxruntime,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    assert OcrEngine.available_providers() == ["cpu", "directml"]

    init_params: list[dict] = []

    class FakeRapidOCR:
        def __init__(self, params=None):
            init_params.append(dict(params or {}))
            if (params or {}).get("EngineConfig.onnxruntime.use_dml"):
                raise RuntimeError("DirectML init failed")

        def __call__(self, _img):
            return ([[[[0, 0], [30, 0], [30, 20], [0, 20]], "回退成功", 0.92]], [0.01])

    monkeypatch.setattr(rapidocr, "RapidOCR", FakeRapidOCR)
    monkeypatch.setattr(
        onnxruntime,
        "get_available_providers",
        lambda: ["CPUExecutionProvider"],
    )

    caplog.set_level(logging.WARNING)
    engine = OcrEngine(provider="directml")
    assert init_params == []
    text, conf = engine.recognize_roi(_make_bgr(64, 160))
    assert (text, conf) == ("回退成功", pytest.approx(0.92))
    assert len(init_params) == 1
    assert init_params[0]["Global.use_cls"] is False
    assert init_params[0]["Global.use_vertical_padding"] is False
    assert init_params[0]["Global.width_height_ratio"] == -1
    assert init_params[0]["Det.ocr_version"] == rapidocr.OCRVersion.PPOCRV5
    assert init_params[0]["Det.model_type"] == rapidocr.ModelType.SERVER
    assert init_params[0]["Rec.model_type"] == rapidocr.ModelType.SERVER
    assert init_params[0]["Det.lang_type"] == rapidocr.LangDet.CH
    assert init_params[0]["Rec.lang_type"] == rapidocr.LangRec.CH
    assert init_params[0]["Det.limit_type"] == "max"
    assert init_params[0]["Det.limit_side_len"] == 960
    assert "EngineConfig.onnxruntime.use_dml" not in init_params[0]
    assert any("directml" in rec.message.lower() for rec in caplog.records)

    caplog.clear()
    init_params.clear()
    monkeypatch.setattr(
        onnxruntime,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    engine2 = OcrEngine(provider="directml", ocr_model="fast")
    text2, conf2 = engine2.recognize_roi(_make_bgr(64, 160))
    assert (text2, conf2) == ("回退成功", pytest.approx(0.92))
    assert len(init_params) == 2
    assert init_params[0]["EngineConfig.onnxruntime.use_dml"] is True
    assert init_params[0]["Det.model_type"] == rapidocr.ModelType.MOBILE
    assert init_params[0]["Rec.model_type"] == rapidocr.ModelType.MOBILE
    assert "EngineConfig.onnxruntime.use_dml" not in init_params[1]
    assert init_params[1]["Det.model_type"] == rapidocr.ModelType.MOBILE
    assert any("directml" in rec.message.lower() for rec in caplog.records)

    init_params.clear()
    cpu_engine = OcrEngine(provider="cpu", ocr_model="accurate")
    assert cpu_engine.recognize_roi(_make_bgr(64, 160)) == ("回退成功", pytest.approx(0.92))
    assert len(init_params) == 1
    assert init_params[0]["Det.model_type"] == rapidocr.ModelType.SERVER
    assert init_params[0]["Rec.model_type"] == rapidocr.ModelType.SERVER
    assert "EngineConfig.onnxruntime.use_dml" not in init_params[0]


@pytest.mark.parametrize(
    ("fixture_name", "expected_text"),
    [
        ("sample_dark_bg.png", "不用亲眼看见即将开始的地狱"),
        ("sample_bright_bg.png", "大家都怎么样了"),
    ],
)
def test_real_rapidocr_recognizes_sample_fixtures(fixture_name: str, expected_text: str):
    roi = _load_bgr(FIXTURES_DIR / fixture_name)
    engine = OcrEngine(provider="cpu")

    text, conf = engine.recognize_roi(roi)

    assert text == expected_text
    assert conf >= 0.80


def test_group_boxes_drops_detached_low_conf_non_hanzi_noise_and_keeps_grid_mapping():
    def fake_noisy(_img: np.ndarray):
        items = [
            [[[120.0, 20.0], [240.0, 20.0], [240.0, 50.0], [120.0, 50.0]], "停下来了", 0.99],
            [[[360.0, 22.0], [490.0, 22.0], [490.0, 50.0], [360.0, 50.0]], "1X1- TO X1-", 0.76],
        ]
        return (items, [0.01])

    engine = OcrEngine(ocr_callable=fake_noisy)
    text, conf = engine.recognize_roi(_make_bgr(76, 512))
    assert text == "停下来了"
    assert conf == pytest.approx(0.99)

    class FakeDetGrid:
        def __call__(self, canvas: np.ndarray):
            class _DetOut:
                boxes = np.array(
                    [
                        [[50.0, 28.0], [250.0, 28.0], [250.0, 68.0], [50.0, 68.0]],
                        [[80.0, 190.0], [300.0, 190.0], [300.0, 226.0], [80.0, 226.0]],
                    ],
                    dtype=np.float32,
                )

            return _DetOut()

    det_only_engine = OcrEngine(det_callable=FakeDetGrid())
    rois = [_make_bgr(64, 400) for _ in range(3)]
    mapped = det_only_engine.detect_grid_batch(rois)
    assert len(mapped) == 3
    assert len(mapped[0]) == 1
    assert mapped[1] == []
    assert len(mapped[2]) == 1


def test_det_mobile_params_and_batch_size(monkeypatch):
    import onnxruntime
    import rapidocr
    from muzhen.core.ocr_engine import _build_det_mobile_params

    cpu_params = _build_det_mobile_params(use_dml=False)
    assert cpu_params["Det.box_thresh"] == pytest.approx(0.35)
    assert cpu_params["Det.thresh"] == pytest.approx(0.30)
    assert cpu_params["Det.use_dilation"] is True
    assert cpu_params["Det.score_mode"] == "fast"
    assert "EngineConfig.onnxruntime.use_dml" not in cpu_params

    dml_params = _build_det_mobile_params(use_dml=True)
    assert dml_params["Det.box_thresh"] == pytest.approx(0.35)
    assert dml_params["Det.thresh"] == pytest.approx(0.30)
    assert dml_params["Det.use_dilation"] is True
    assert dml_params["Det.score_mode"] == "fast"
    assert dml_params["EngineConfig.onnxruntime.use_dml"] is True

    assert OcrEngine(provider="directml").det_batch_size == 16
    assert OcrEngine(provider="cpu").det_batch_size == 8

    seen_shapes: list[tuple[int, ...]] = []

    class FakePerRoiRapidOCR:
        def __init__(self, params=None):
            self.params = params or {}

        def __call__(self, img: np.ndarray):
            seen_shapes.append(img.shape)

            class _Out:
                boxes = np.array(
                    [[[20.0, 10.0], [180.0, 10.0], [180.0, 40.0], [20.0, 40.0]]],
                    dtype=np.float32,
                )

            return _Out()

    monkeypatch.setattr(rapidocr, "RapidOCR", FakePerRoiRapidOCR)
    monkeypatch.setattr(
        onnxruntime,
        "get_available_providers",
        lambda: ["CPUExecutionProvider"],
    )
    fallback_engine = OcrEngine(provider="directml")
    assert fallback_engine.det_batch_size == 16
    rois = [_make_bgr(64, 320), _make_bgr(64, 320)]
    out = fallback_engine.detect_grid_batch(rois)
    assert fallback_engine.det_batch_size == 8
    assert seen_shapes == [(64, 320, 3), (64, 320, 3)]
    assert len(out) == 2
    assert len(out[0]) == 1 and len(out[1]) == 1


def test_detect_batch_4d_native_tensor_and_empty_map_short_circuit():
    dark_roi = _load_bgr(FIXTURES_DIR / "sample_dark_bg.png")
    bright_roi = _load_bgr(FIXTURES_DIR / "sample_bright_bg.png")
    blank_bright_orange = _make_bgr(dark_roi.shape[0], dark_roi.shape[1], color=(40, 165, 255))

    engine = OcrEngine(provider="cpu")
    det_engine = engine._ensure_det_engine()
    det_model = det_engine._load_det_model()

    session_shapes: list[tuple[int, ...]] = []
    orig_session = det_model.session

    def spy_session(batch_tensor: np.ndarray) -> np.ndarray:
        session_shapes.append(tuple(batch_tensor.shape))
        return orig_session(batch_tensor)

    postprocess_calls = 0
    orig_postprocess = det_model.postprocess_op

    def spy_postprocess(pred: np.ndarray, ori_shape: tuple[int, int]):
        nonlocal postprocess_calls
        postprocess_calls += 1
        return orig_postprocess(pred, ori_shape)

    det_model.session = spy_session
    det_model.postprocess_op = spy_postprocess

    results = engine.detect_grid_batch([dark_roi, blank_bright_orange, bright_roi])

    assert len(results) == 3
    assert len(results[0]) >= 1, "Expected subtitle box on sample_dark_bg.png"
    assert results[1] == [], "Blank bright orange ROI must produce zero boxes"
    assert len(results[2]) >= 1, "Expected subtitle box on sample_bright_bg.png"
    assert len(session_shapes) == 1
    assert len(session_shapes[0]) == 4
    assert session_shapes[0][0] == 3
    assert session_shapes[0][1] == 3
    assert postprocess_calls == 2


def test_detect_batch_preserves_small_subtitle_in_tall_roi():
    from muzhen.core.ocr_engine import _polys_to_normalized_boxes

    poly_3pct = np.array([[100.0, 900.0], [500.0, 900.0], [500.0, 930.0], [100.0, 930.0]], dtype=np.float32)
    poly_1pct = np.array([[100.0, 100.0], [500.0, 100.0], [500.0, 115.0], [100.0, 115.0]], dtype=np.float32)
    kept = _polys_to_normalized_boxes([poly_3pct, poly_1pct], orig_w=1000, orig_h=1000)
    assert len(kept) == 1
    assert (kept[0][3] - kept[0][1]) == pytest.approx(0.03)

    dark_roi = _load_bgr(FIXTURES_DIR / "sample_dark_bg.png")
    h_sub, w_sub = dark_roi.shape[:2]
    bg_color = tuple(int(c) for c in np.median(dark_roi[0, :, :], axis=0))
    tall_roi = _make_bgr(1800, w_sub, color=bg_color)
    y_top = 1800 - h_sub - 40
    tall_roi[y_top : y_top + h_sub, 0:w_sub] = dark_roi

    engine = OcrEngine(provider="cpu")
    results = engine.detect_grid_batch([tall_roi])

    assert len(results) == 1
    assert len(results[0]) >= 1
    assert any(0.02 < (y2 - y1) < 0.05 for (_x1, y1, _x2, y2) in results[0])


def test_det_directml_lazy_load_failure_and_silent_cpu_fallback(monkeypatch, caplog):
    import onnxruntime
    import rapidocr

    monkeypatch.setattr(
        onnxruntime,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )

    init_flags: list[bool] = []

    class FakeLazyFailRapidOCR:
        def __init__(self, params=None):
            self._use_dml = bool((params or {}).get("EngineConfig.onnxruntime.use_dml"))
            init_flags.append(self._use_dml)

        def _load_det_model(self):
            if self._use_dml:
                raise RuntimeError("DirectML session creation failed lazily")

            class _FakeOrtSession:
                def get_providers(self):
                    return ["CPUExecutionProvider"]

            class _FakeSession:
                session = _FakeOrtSession()

                def __call__(self, tensor: np.ndarray) -> np.ndarray:
                    n, _c, h, w = tensor.shape
                    return np.zeros((n, 1, h, w), dtype=np.float32)

            class _FakeDetModel:
                mean = [0.5, 0.5, 0.5]
                std = [0.5, 0.5, 0.5]
                session = _FakeSession()

                @staticmethod
                def postprocess_op(_pred, _shape):
                    return np.empty((0, 4, 2), dtype=np.float32), []

            return _FakeDetModel()

    monkeypatch.setattr(rapidocr, "RapidOCR", FakeLazyFailRapidOCR)
    caplog.set_level(logging.WARNING)
    eng1 = OcrEngine(provider="directml")
    assert eng1.det_batch_size == 16
    assert eng1.detect_grid_batch([_make_bgr(64, 320)]) == [[]]
    assert init_flags == [True, False]
    assert eng1.det_batch_size == 8
    assert any("directml" in rec.message.lower() for rec in caplog.records)

    class FakeSilentCpuFallbackRapidOCR:
        def __init__(self, params=None):
            self.params = params or {}

        def _load_det_model(self):
            class _FakeOrtSession:
                def get_providers(self):
                    return ["CPUExecutionProvider"]

            class _FakeSession:
                session = _FakeOrtSession()

                def __call__(self, tensor: np.ndarray) -> np.ndarray:
                    n, _c, h, w = tensor.shape
                    return np.zeros((n, 1, h, w), dtype=np.float32)

            class _FakeDetModel:
                mean = [0.5, 0.5, 0.5]
                std = [0.5, 0.5, 0.5]
                session = _FakeSession()

                @staticmethod
                def postprocess_op(_pred, _shape):
                    return np.empty((0, 4, 2), dtype=np.float32), []

            return _FakeDetModel()

    monkeypatch.setattr(rapidocr, "RapidOCR", FakeSilentCpuFallbackRapidOCR)
    eng2 = OcrEngine(provider="directml")
    assert eng2.det_batch_size == 16
    assert eng2.detect_grid_batch([_make_bgr(64, 320)]) == [[]]
    assert eng2.det_batch_size == 8


def test_detect_batch_empty_zero_size_dtype_and_portrait_height_cap():
    dark_roi = _load_bgr(FIXTURES_DIR / "sample_dark_bg.png")
    empty_roi = np.empty((0, 0, 3), dtype=np.uint8)
    float_roi = dark_roi.astype(np.float32)

    engine = OcrEngine(provider="cpu")
    assert engine.detect_grid_batch([]) == []

    mixed = engine.detect_grid_batch([empty_roi, dark_roi, float_roi])
    assert len(mixed) == 3
    assert mixed[0] == []
    assert len(mixed[1]) >= 1
    assert len(mixed[2]) >= 1

    det_model = engine._ensure_det_engine()._load_det_model()
    seen_shapes: list[tuple[int, ...]] = []
    orig_session = det_model.session

    def spy_session(batch_tensor: np.ndarray) -> np.ndarray:
        seen_shapes.append(tuple(batch_tensor.shape))
        return orig_session(batch_tensor)

    det_model.session = spy_session
    portrait_roi = _make_bgr(2400, 400, color=(20, 20, 20))
    assert engine.detect_grid_batch([portrait_roi]) == [[]]
    assert len(seen_shapes) == 1
    assert seen_shapes[0][2] <= 960

    called = 0

    def fake_det(_canvas: np.ndarray):
        nonlocal called
        called += 1

        class _Out:
            boxes = None

        return _Out()

    det_mock = OcrEngine(det_callable=fake_det)
    assert det_mock.detect_grid_batch([empty_roi]) == [[]]
    assert called == 0
    assert det_mock.detect_grid_batch([empty_roi, _make_bgr(64, 320)]) == [[], []]
    assert called == 1


def test_ocr_engine_drops_offband_tiny_hanzi_and_serializes_concurrent_calls():
    import threading
    import time

    def fake_spatial_outliers(_img: np.ndarray):
        items = [
            [[[80.0, 35.0], [340.0, 35.0], [340.0, 65.0], [80.0, 65.0]], "不用亲眼看见", 0.98],
            [[[20.0, 0.0], [45.0, 0.0], [45.0, 20.0], [20.0, 20.0]], "生", 0.62],
            [[[360.0, 44.0], [375.0, 44.0], [375.0, 56.0], [360.0, 56.0]], "人", 0.70],
        ]
        return (items, [0.01])

    outlier_engine = OcrEngine(ocr_callable=fake_spatial_outliers)
    text, conf = outlier_engine.recognize_roi(_make_bgr(80, 420))
    assert text == "不用亲眼看见"
    assert conf == pytest.approx(0.98)

    def fake_two_line(_img: np.ndarray):
        items = [
            [[[80.0, 10.0], [320.0, 10.0], [320.0, 38.0], [80.0, 38.0]], "第一行台词", 0.96],
            [[[180.0, 46.0], [210.0, 46.0], [210.0, 74.0], [180.0, 74.0]], "嗯", 0.93],
        ]
        return (items, [0.01])

    two_line_engine = OcrEngine(ocr_callable=fake_two_line)
    text2, conf2 = two_line_engine.recognize_roi(_make_bgr(84, 420))
    assert text2 == "第一行台词\n嗯"
    assert conf2 == pytest.approx(0.93)

    active = 0
    max_active = 0
    state_lock = threading.Lock()
    barrier = threading.Barrier(2)

    def slow_ocr(_img: np.ndarray):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.05)
            return ([[[[10, 10], [80, 10], [80, 34], [10, 34]], "并发测试", 0.97]], [0.05])
        finally:
            with state_lock:
                active -= 1

    def slow_det(_canvas: np.ndarray):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.05)

            class _Out:
                boxes = np.array(
                    [[[20.0, 24.0], [180.0, 24.0], [180.0, 52.0], [20.0, 52.0]]],
                    dtype=np.float32,
                )

            return _Out()
        finally:
            with state_lock:
                active -= 1

    shared_engine = OcrEngine(ocr_callable=slow_ocr, det_callable=slow_det)
    assert hasattr(shared_engine, "_inference_lock")

    results: list[object] = []

    def run_rec():
        barrier.wait()
        results.append(shared_engine.recognize_roi(_make_bgr(64, 240)))

    def run_det():
        barrier.wait()
        results.append(shared_engine.detect_grid_batch([_make_bgr(64, 240)]))

    t1 = threading.Thread(target=run_rec)
    t2 = threading.Thread(target=run_det)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert max_active == 1, f"Expected serialized ONNX/DirectML calls, saw {max_active} overlapping"
    assert len(results) == 2


def test_ensure_engine_eagerly_verifies_rec_model_and_falls_back_to_cpu_on_dml_error(
    monkeypatch, caplog
):
    import onnxruntime
    import rapidocr

    monkeypatch.setattr(
        onnxruntime,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )

    init_flags: list[bool] = []
    rec_load_flags: list[bool] = []

    def _make_fake_model(providers: list[str]):
        class _FakeOrtSession:
            def get_providers(self):
                return list(providers)

        class _FakeSession:
            session = _FakeOrtSession()

        class _FakeModel:
            session = _FakeSession()

        return _FakeModel()

    class FakeLazyRecFailRapidOCR:
        def __init__(self, params=None):
            self._use_dml = bool((params or {}).get("EngineConfig.onnxruntime.use_dml"))
            init_flags.append(self._use_dml)

        def _load_det_model(self):
            return _make_fake_model(
                ["DmlExecutionProvider", "CPUExecutionProvider"]
                if self._use_dml
                else ["CPUExecutionProvider"]
            )

        def _load_rec_model(self):
            rec_load_flags.append(self._use_dml)
            if self._use_dml:
                raise RuntimeError("DML session failed")
            return _make_fake_model(["CPUExecutionProvider"])

        def __call__(self, _img):
            self._load_det_model()
            self._load_rec_model()
            return ([[[[0, 0], [40, 0], [40, 20], [0, 20]], "回退识别成功", 0.96]], [0.01])

    monkeypatch.setattr(rapidocr, "RapidOCR", FakeLazyRecFailRapidOCR)
    caplog.set_level(logging.WARNING)

    engine = OcrEngine(provider="directml")
    text, conf = engine.recognize_roi(_make_bgr(64, 320))

    assert (text, conf) == ("回退识别成功", pytest.approx(0.96))
    assert init_flags == [True, False]
    assert True in rec_load_flags
    assert any("directml" in rec.message.lower() for rec in caplog.records)

    class FakeSilentRecCpuRapidOCR:
        def __init__(self, params=None):
            self._use_dml = bool((params or {}).get("EngineConfig.onnxruntime.use_dml"))

        def _load_det_model(self):
            return _make_fake_model(["DmlExecutionProvider", "CPUExecutionProvider"])

        def _load_rec_model(self):
            return _make_fake_model(["CPUExecutionProvider"])

    monkeypatch.setattr(rapidocr, "RapidOCR", FakeSilentRecCpuRapidOCR)
    engine2 = OcrEngine(provider="directml")
    _inst, dml_active = engine2._init_rapidocr_with_fallback(
        lambda *, use_dml: {"Global.use_det": True, "Global.use_rec": True, "EngineConfig.onnxruntime.use_dml": use_dml}
        if use_dml
        else {"Global.use_det": True, "Global.use_rec": True},
        eager_check=True,
    )
    assert dml_active is False


def test_detect_native_4d_batch_preserves_min_64px_height_for_1080p_roi():
    seen_shapes: list[tuple[int, ...]] = []

    class _FakeDetModel:
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]

        @staticmethod
        def session(batch_tensor: np.ndarray) -> np.ndarray:
            seen_shapes.append(tuple(batch_tensor.shape))
            n, _c, h, w = batch_tensor.shape
            return np.zeros((n, 1, h, w), dtype=np.float32)

        class postprocess_op:
            box_thresh = 0.55

            def __call__(self, _pred, _shape):
                return np.empty((0, 4, 2), dtype=np.float32), []

    det_model = _FakeDetModel()
    det_model.postprocess_op = _FakeDetModel.postprocess_op()
    engine = OcrEngine(provider="cpu")

    for roi_h, roi_w in ((108, 1536), (90, 1920)):
        seen_shapes.clear()
        out = engine._detect_native_4d_batch(det_model, [_make_bgr(roi_h, roi_w)])
        assert out == [[]]
        assert len(seen_shapes) == 1
        _n, _c, rh, rw = seen_shapes[0]
        assert rh >= 64, f"Expected rh >= 64 for {roi_w}x{roi_h} ROI, got {rh}"
        assert rh % 32 == 0
        assert rw % 32 == 0


def test_prepare_roi_for_ocr_single_resize_on_wide_1080p_roi(monkeypatch):
    from muzhen.core.ocr_engine import _prepare_roi_for_ocr

    orig_resize = cv2.resize
    calls: list[tuple[tuple[int, int], int]] = []

    def spy_resize(src, dsize, *args, **kwargs):
        interp = kwargs.get("interpolation", args[2] if len(args) >= 3 else cv2.INTER_LINEAR)
        calls.append((tuple(dsize), interp))
        return orig_resize(src, dsize, *args, **kwargs)

    monkeypatch.setattr(cv2, "resize", spy_resize)

    roi_1080p = _make_bgr(86, 1920, color=(100, 120, 140))
    out = _prepare_roi_for_ocr(roi_1080p)

    assert len(calls) == 1, f"Expected single cv2.resize call, saw {len(calls)}: {calls}"
    assert out.shape[0] >= 96
    assert out.shape[1] <= 960
    assert out.shape == (96, 960, 3)
    assert calls[0][1] == cv2.INTER_CUBIC

    calls.clear()
    roi_short_wide = _make_bgr(40, 1200, color=(90, 90, 90))
    out2 = _prepare_roi_for_ocr(roi_short_wide)
    assert len(calls) == 1
    assert out2.shape == (96, 960, 3)
    assert calls[0][1] == cv2.INTER_CUBIC


def test_prepare_roi_for_ocr_upscales_480p_77px_roi_without_downscaling():
    from muzhen.core.ocr_engine import _prepare_roi_for_ocr

    roi_480p = _make_bgr(77, 512, color=(120, 120, 120))
    prep_480p = _prepare_roi_for_ocr(roi_480p)
    assert prep_480p.shape[0] >= 96
    assert prep_480p.shape[0] == 96
    assert prep_480p.shape[1] <= 960
    assert prep_480p.shape[1] == 638

    roi_1080p = _make_bgr(173, 1536, color=(80, 80, 80))
    prep_1080p = _prepare_roi_for_ocr(roi_1080p)
    assert prep_1080p.shape == (108, 960, 3)


def test_expand_det_boxes_horizontally_clamps_bounds_and_avoids_neighbor_overlap():
    from muzhen.core.ocr_engine import _expand_det_boxes_horizontally

    single = np.array(
        [[[4.0, 20.0], [104.0, 20.0], [104.0, 60.0], [4.0, 60.0]]],
        dtype=np.float32,
    )
    expanded_single = _expand_det_boxes_horizontally(single, img_w=115, img_h=80, expand_ratio=0.45)
    assert len(expanded_single) == 1
    assert expanded_single[0].dtype == np.float32
    assert expanded_single[0].shape == (4, 2)
    assert expanded_single[0][:, 0].min() == pytest.approx(0.0)
    assert expanded_single[0][:, 0].max() == pytest.approx(114.0)

    mid_box = np.array(
        [[[100.0, 20.0], [200.0, 20.0], [200.0, 60.0], [100.0, 60.0]]],
        dtype=np.float32,
    )
    expanded_mid = _expand_det_boxes_horizontally(mid_box, img_w=500, img_h=100, expand_ratio=0.45)
    assert expanded_mid[0][:, 0].min() == pytest.approx(82.0)
    assert expanded_mid[0][:, 0].max() == pytest.approx(218.0)

    adjacent = np.array(
        [
            [[100.0, 20.0], [200.0, 20.0], [200.0, 60.0], [100.0, 60.0]],
            [[210.0, 20.0], [310.0, 20.0], [310.0, 60.0], [210.0, 60.0]],
        ],
        dtype=np.float32,
    )
    expanded_adj = _expand_det_boxes_horizontally(adjacent, img_w=500, img_h=100, expand_ratio=0.45)
    assert expanded_adj[0][:, 0].max() == pytest.approx(205.0)
    assert expanded_adj[1][:, 0].min() == pytest.approx(205.0)
    assert expanded_adj[0][:, 0].max() <= expanded_adj[1][:, 0].min()

    overlapping = np.array(
        [
            [[100.0, 20.0], [204.0, 20.0], [204.0, 60.0], [100.0, 60.0]],
            [[196.0, 20.0], [300.0, 20.0], [300.0, 60.0], [196.0, 60.0]],
        ],
        dtype=np.float32,
    )
    expanded_ov = _expand_det_boxes_horizontally(overlapping, img_w=500, img_h=100, expand_ratio=0.45)
    assert expanded_ov[0][:, 0].max() == pytest.approx(204.0)
    assert expanded_ov[1][:, 0].min() == pytest.approx(196.0)

    two_lines = np.array(
        [
            [[100.0, 10.0], [200.0, 10.0], [200.0, 40.0], [100.0, 40.0]],
            [[210.0, 60.0], [310.0, 60.0], [310.0, 90.0], [210.0, 90.0]],
        ],
        dtype=np.float32,
    )
    expanded_lines = _expand_det_boxes_horizontally(two_lines, img_w=500, img_h=120, expand_ratio=0.45)
    assert expanded_lines[0][:, 0].max() == pytest.approx(213.5)
    assert expanded_lines[1][:, 0].min() == pytest.approx(196.5)


def test_group_and_format_boxes_preserves_inline_flat_hanzi_yi():
    from muzhen.core.ocr_engine import _group_and_format_boxes

    items = [
        [[[100.0, 30.0], [128.0, 30.0], [128.0, 44.0], [100.0, 44.0]], "一", 0.70],
        [[[135.0, 17.0], [380.0, 17.0], [380.0, 57.0], [135.0, 57.0]], "下子变成零分了", 0.99],
        [[[10.0, 0.0], [30.0, 0.0], [30.0, 10.0], [10.0, 10.0]], "口", 0.65],
        [[[400.0, 6.0], [420.0, 6.0], [420.0, 20.0], [400.0, 20.0]], "一", 0.65],
        [[[440.0, 25.0], [460.0, 25.0], [460.0, 49.0], [440.0, 49.0]], "1", 0.70],
    ]
    text, conf = _group_and_format_boxes((items, [0.01]))
    assert text == "一 下子变成零分了"
    assert conf == pytest.approx(0.70)


def test_detect_native_4d_batch_runtime_error_falls_back_to_per_roi(monkeypatch, caplog):
    import onnxruntime
    import rapidocr

    class _FakeDetModelFail:
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]

        @staticmethod
        def session(_tensor: np.ndarray) -> np.ndarray:
            raise RuntimeError("DML OOM")

        class postprocess_op:
            box_thresh = 0.55

            def __call__(self, _pred, _shape):
                return np.empty((0, 4, 2), dtype=np.float32), []

    class _FakeCpuRapidOCR:
        def __init__(self, params=None):
            self.use_dml = bool((params or {}).get("EngineConfig.onnxruntime.use_dml"))

        def _load_det_model(self):
            return _FakeDetModelFail()

        def __call__(self, _roi: np.ndarray):
            class _Out:
                boxes = np.array(
                    [[[20.0, 10.0], [180.0, 10.0], [180.0, 40.0], [20.0, 40.0]]],
                    dtype=np.float32,
                )

            return _Out()

    monkeypatch.setattr(rapidocr, "RapidOCR", _FakeCpuRapidOCR)
    caplog.set_level(logging.WARNING)
    cpu_engine = OcrEngine(provider="cpu")
    out = cpu_engine.detect_grid_batch([_make_bgr(64, 320)])
    assert len(out) == 1 and len(out[0]) == 1
    assert any("dml oom" in rec.message.lower() for rec in caplog.records)

    caplog.clear()
    init_flags: list[bool] = []

    class _FakeDetModelOk:
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]

        class _OrtSess:
            @staticmethod
            def get_providers():
                return ["CPUExecutionProvider"]

        class _Sess:
            session = None

            def __call__(self, tensor: np.ndarray) -> np.ndarray:
                n, _c, h, w = tensor.shape
                preds = np.zeros((n, 1, h, w), dtype=np.float32)
                preds[:, :, 10:40, 20:180] = 0.9
                return preds

        def __init__(self):
            self.session = self._Sess()
            self.session.session = self._OrtSess()

        @staticmethod
        def postprocess_op(_pred, _shape):
            return (
                np.array(
                    [[[20.0, 10.0], [180.0, 10.0], [180.0, 40.0], [20.0, 40.0]]],
                    dtype=np.float32,
                ),
                [0.9],
            )

    class _FakeDmlThenCpuDetRapidOCR:
        def __init__(self, params=None):
            self.use_dml = bool((params or {}).get("EngineConfig.onnxruntime.use_dml"))
            init_flags.append(self.use_dml)

        def _load_det_model(self):
            if self.use_dml:
                return _FakeDetModelFail()
            return _FakeDetModelOk()

        def __call__(self, _roi: np.ndarray):
            class _Out:
                boxes = None

            return _Out()

    monkeypatch.setattr(
        onnxruntime,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(rapidocr, "RapidOCR", _FakeDmlThenCpuDetRapidOCR)
    dml_engine = OcrEngine(provider="directml")
    dml_out = dml_engine.detect_grid_batch([_make_bgr(64, 320)])
    assert init_flags == [True, False]
    assert dml_engine.det_batch_size == 8
    assert len(dml_out) == 1 and len(dml_out[0]) == 1
    assert any("directml" in rec.message.lower() for rec in caplog.records)


def test_recognize_roi_runtime_dml_error_falls_back_to_cpu(monkeypatch, caplog):
    import onnxruntime
    import rapidocr

    monkeypatch.setattr(
        onnxruntime,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    init_flags: list[bool] = []

    class _FakeRuntimeFailRapidOCR:
        def __init__(self, params=None):
            self._use_dml = bool((params or {}).get("EngineConfig.onnxruntime.use_dml"))
            init_flags.append(self._use_dml)

        def __call__(self, _img: np.ndarray):
            if self._use_dml:
                raise RuntimeError("DML TDR")
            return ([[[[10.0, 10.0], [120.0, 10.0], [120.0, 40.0], [10.0, 40.0]], "回退识别", 0.95]], [0.01])

    monkeypatch.setattr(rapidocr, "RapidOCR", _FakeRuntimeFailRapidOCR)
    caplog.set_level(logging.WARNING)
    engine = OcrEngine(provider="directml")
    text, conf = engine.recognize_roi(_make_bgr(77, 512))
    assert (text, conf) == ("回退识别", pytest.approx(0.95))
    assert init_flags == [True, False]
    assert any("directml" in rec.message.lower() for rec in caplog.records)


def test_merge_same_line_det_fragments_bridges_inline_splits_without_outer_expansion():
    from muzhen.core.ocr_engine import _DET_HORIZONTAL_EXPAND_RATIO, _merge_same_line_det_fragments

    assert _DET_HORIZONTAL_EXPAND_RATIO == pytest.approx(0.0)

    fragmented_line = np.array(
        [
            [[166.0, 26.0], [354.0, 26.0], [354.0, 68.0], [166.0, 68.0]],
            [[371.0, 36.0], [393.0, 36.0], [393.0, 57.0], [371.0, 57.0]],
            [[405.0, 28.0], [476.0, 28.0], [476.0, 68.0], [405.0, 68.0]],
        ],
        dtype=np.float32,
    )
    merged = _merge_same_line_det_fragments(fragmented_line, img_w=638, img_h=96)
    assert len(merged) == 1
    assert merged[0][:, 0].min() == pytest.approx(166.0)
    assert merged[0][:, 0].max() == pytest.approx(476.0)
    assert merged[0][:, 1].min() == pytest.approx(26.0)
    assert merged[0][:, 1].max() == pytest.approx(68.0)

    rotated_single = np.array(
        [[[285.0, 27.0], [356.0, 26.0], [355.0, 67.0], [284.0, 68.0]]],
        dtype=np.float32,
    )
    kept_single = _merge_same_line_det_fragments(rotated_single, img_w=638, img_h=96)
    assert len(kept_single) == 1
    assert np.allclose(kept_single[0], rotated_single[0])

    subtitle_and_tall_bg_blob = np.array(
        [
            [[127.0, 29.0], [518.0, 29.0], [518.0, 65.0], [127.0, 65.0]],
            [[506.0, 26.0], [590.0, 26.0], [590.0, 95.0], [506.0, 95.0]],
        ],
        dtype=np.float32,
    )
    unmerged_blob = _merge_same_line_det_fragments(subtitle_and_tall_bg_blob, img_w=638, img_h=96)
    assert len(unmerged_blob) == 2

    two_lines = np.array(
        [
            [[100.0, 10.0], [200.0, 10.0], [200.0, 40.0], [100.0, 40.0]],
            [[210.0, 60.0], [310.0, 60.0], [310.0, 90.0], [210.0, 90.0]],
        ],
        dtype=np.float32,
    )
    assert len(_merge_same_line_det_fragments(two_lines, img_w=500, img_h=120)) == 2

    wide_gap_same_line = np.array(
        [
            [[40.0, 20.0], [140.0, 20.0], [140.0, 60.0], [40.0, 60.0]],
            [[260.0, 20.0], [360.0, 20.0], [360.0, 60.0], [260.0, 60.0]],
        ],
        dtype=np.float32,
    )
    assert len(_merge_same_line_det_fragments(wide_gap_same_line, img_w=500, img_h=100)) == 2


def test_recognize_roi_decoupled_merges_fragments_and_filters_text_score(monkeypatch, caplog):
    import rapidocr

    captured_boxes: list[np.ndarray] = []

    class _FakeDetModel:
        def __call__(self, _img: np.ndarray):
            class _DetOut:
                boxes = np.array(
                    [
                        [[100.0, 20.0], [200.0, 20.0], [200.0, 60.0], [100.0, 60.0]],
                        [[210.0, 20.0], [310.0, 20.0], [310.0, 60.0], [210.0, 60.0]],
                        [[410.0, 20.0], [490.0, 20.0], [490.0, 60.0], [410.0, 60.0]],
                    ],
                    dtype=np.float32,
                )

            return _DetOut()

    class _FakeRecModel:
        def __call__(self, rec_input):
            assert hasattr(rec_input, "img")
            assert len(rec_input.img) == 2

            class _RecOut:
                txts = ("测试", "噪声")
                scores = (0.94, 0.40)

            return _RecOut()

    class _FakeDecoupledRapidOCR:
        text_score = 0.5

        def __init__(self, params=None):
            self.params = params or {}

        def _load_det_model(self):
            return _FakeDetModel()

        def _load_rec_model(self):
            return _FakeRecModel()

        def crop_text_regions(self, img: np.ndarray, det_boxes: np.ndarray):
            captured_boxes.extend(list(det_boxes))
            return [img[:, 0:10], img[:, 10:20]]

        def __call__(self, _img: np.ndarray):
            raise AssertionError("Black-box __call__ should not be invoked when decoupled hooks work")

    monkeypatch.setattr(rapidocr, "RapidOCR", _FakeDecoupledRapidOCR)
    engine = OcrEngine(provider="cpu")
    text, conf = engine.recognize_roi(_make_bgr(96, 512))
    assert text == "测试"
    assert conf == pytest.approx(0.94)
    assert len(captured_boxes) == 2
    assert captured_boxes[0][:, 0].min() == pytest.approx(100.0)
    assert captured_boxes[0][:, 0].max() == pytest.approx(310.0)
    assert captured_boxes[1][:, 0].min() == pytest.approx(410.0)
    assert captured_boxes[1][:, 0].max() == pytest.approx(490.0)

    class _FakeBrokenHookRapidOCR:
        def __init__(self, params=None):
            self.params = params or {}

        def _load_det_model(self):
            return _FakeDetModel()

        def _load_rec_model(self):
            return _FakeRecModel()

        def crop_text_regions(self, _img: np.ndarray, _det_boxes: np.ndarray):
            raise AttributeError("API changed")

        def __call__(self, _img: np.ndarray):
            return ([[[[10.0, 10.0], [100.0, 10.0], [100.0, 40.0], [10.0, 40.0]], "兜底成功", 0.91]], [0.01])

    monkeypatch.setattr(rapidocr, "RapidOCR", _FakeBrokenHookRapidOCR)
    caplog.set_level(logging.WARNING)
    fallback_engine = OcrEngine(provider="cpu")
    assert fallback_engine.recognize_roi(_make_bgr(96, 512)) == ("兜底成功", pytest.approx(0.91))
    assert any("decoupled" in rec.message.lower() for rec in caplog.records)


@pytest.mark.integration
def test_episode22_480p_recovers_leading_yi_and_avoids_edge_hallucinations():
    from muzhen.core.models import RoiRect
    from muzhen.core.postprocess import normalize_cjk_text
    from muzhen.core.video_reader import VideoReader

    video_path = (
        Path(__file__).resolve().parent.parent
        / "Resource"
        / "【官方Official】战斗王之飓风战魂2_第22集 — Infinity Nado 2 _ Episode 22.mp4"
    )
    if not video_path.exists():
        pytest.skip(f"Episode 22 video fixture not available: {video_path}")

    roi = RoiRect(0.10, 0.78, 0.80, 0.16)
    engine = OcrEngine(provider="cpu", ocr_model="accurate")
    expected_cases = (
        (198800, "一下子变成零分了", False),
        (391600, "会的", False),
        (356500, "当然是你的事了", False),
        (1209800, "精灵的运动跟陀螺一样迅速", False),
        (174500, "然后长按这个+字键", True),
    )
    with VideoReader(video_path) as reader:
        meta = reader.metadata
        x1, y1, x2, y2 = roi.to_pixels(meta.width, meta.height)
        for rel_ms, expected_text, reencode_jpeg in expected_cases:
            _fidx, _pts, frame_bgr = reader.read_frame_at_ms(meta.start_pts_ms + rel_ms)
            roi_bgr = np.ascontiguousarray(frame_bgr[y1:y2, x1:x2])
            if reencode_jpeg:
                ok, encoded = cv2.imencode(".jpg", roi_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                assert ok
                roi_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            raw_text, conf = engine.recognize_roi(roi_bgr)
            assert normalize_cjk_text(raw_text) == expected_text
            assert conf >= 0.90


def test_prepare_det_4d_roi_preserves_aspect_ratio_with_replicate_padding_and_exact_unpad():
    from muzhen.core.ocr_engine import (
        _polys_to_normalized_boxes_padded,
        _prepare_det_4d_roi,
    )

    roi_480p = _make_bgr(77, 512, color=(40, 90, 140))
    padded, cw, ch, pad_top, pad_left = _prepare_det_4d_roi(roi_480p, min_h=96, max_w=640)
    assert padded.shape == (96, 640, 3)
    assert ch == 96
    assert cw == 638
    assert pad_top == 0
    assert pad_left == 1
    assert abs((cw / ch) - (512 / 77)) < 0.03
    assert tuple(int(v) for v in padded[0, 0]) == (40, 90, 140)
    assert tuple(int(v) for v in padded[0, -1]) == (40, 90, 140)

    roi_1080p_wide = _make_bgr(90, 1920, color=(20, 30, 40))
    padded_w, cw_w, ch_w, pt_w, pl_w = _prepare_det_4d_roi(roi_1080p_wide, min_h=96, max_w=640)
    assert padded_w.shape == (64, 640, 3)
    assert cw_w == 640
    assert ch_w == 30
    assert pt_w == 17
    assert pl_w == 0
    assert tuple(int(v) for v in padded_w[0, 10]) == (20, 30, 40)

    poly_in_padded = np.array(
        [[[101.0, 24.0], [320.0, 24.0], [320.0, 72.0], [101.0, 72.0]]],
        dtype=np.float32,
    )
    norm_boxes = _polys_to_normalized_boxes_padded(poly_in_padded, cw, ch, pad_top, pad_left)
    assert len(norm_boxes) == 1
    nx1, ny1, nx2, ny2 = norm_boxes[0]
    assert nx1 == pytest.approx(100.0 / 638.0)
    assert nx2 == pytest.approx(319.0 / 638.0)
    assert ny1 == pytest.approx(24.0 / 96.0)
    assert ny2 == pytest.approx(72.0 / 96.0)


def test_detect_rescue_batch_uses_server_det_in_accurate_and_secondary_mobile_in_fast(
    monkeypatch,
):
    import rapidocr

    det_calls: list[tuple[str, tuple[int, ...], float]] = []

    class _FakePostprocess:
        def __init__(self, bt: float) -> None:
            self.box_thresh = bt

        def __call__(self, _pred, shape):
            rh, rw = shape
            poly = np.array(
                [[[rw * 0.2, rh * 0.2], [rw * 0.8, rh * 0.2], [rw * 0.8, rh * 0.8], [rw * 0.2, rh * 0.8]]],
                dtype=np.float32,
            )
            return poly, [0.88]

    class _FakeDetModel:
        def __init__(self, tag: str, bt: float) -> None:
            self.tag = tag
            self.mean = [0.5, 0.5, 0.5]
            self.std = [0.5, 0.5, 0.5]
            self.postprocess_op = _FakePostprocess(bt)

        def session(self, tensor: np.ndarray) -> np.ndarray:
            det_calls.append((self.tag, tuple(tensor.shape), float(self.postprocess_op.box_thresh)))
            n, _c, h, w = tensor.shape
            return np.ones((n, 1, h, w), dtype=np.float32)

    class _FakeRapidOCR:
        def __init__(self, params=None) -> None:
            params = params or {}
            is_det_only = not bool(params.get("Global.use_rec", True))
            tag = "mobile_det" if is_det_only else "server_det"
            bt = float(params.get("Det.box_thresh", 0.50))
            self.text_det = _FakeDetModel(tag, bt)

        def _load_det_model(self):
            return self.text_det

        def _load_rec_model(self):
            return object()

    monkeypatch.setattr(rapidocr, "RapidOCR", _FakeRapidOCR)

    acc_engine = OcrEngine(provider="cpu", ocr_model="accurate")
    roi_480 = _make_bgr(77, 512, color=(60, 60, 60))
    res_acc = acc_engine.detect_rescue_batch([roi_480])
    assert len(res_acc) == 1
    assert len(res_acc[0]) == 1
    assert det_calls[-1][0] == "server_det"
    assert det_calls[-1][1] == (1, 3, 96, 640)
    assert det_calls[-1][2] == pytest.approx(0.45)

    det_calls.clear()
    fast_engine = OcrEngine(provider="cpu", ocr_model="fast")
    res_fast = fast_engine.detect_rescue_batch([roi_480])
    assert len(res_fast) == 1
    assert len(res_fast[0]) == 1
    assert det_calls[-1][0] == "mobile_det"
    assert det_calls[-1][1][2] == 128
    assert det_calls[-1][1][3] >= 832
    assert fast_engine._engine is None

