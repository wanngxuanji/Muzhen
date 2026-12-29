"""RapidOCR (v3+ / ch_PP-OCRv5) Chinese text detection, recognition, and PNG thumbnail encoder."""

from __future__ import annotations

import logging
import math
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

from muzhen.core import paths as runtime_paths
from muzhen.core.models import ExtractionCancelled, OcrSegment, RawSegment

logger = logging.getLogger(__name__)

_MIN_OCR_HEIGHT = 96
_MAX_OCR_WIDTH = 960
_DET_LIMIT_TYPE = "max"
_DET_LIMIT_SIDE_LEN = 960
_DET_HORIZONTAL_EXPAND_RATIO = 0.0
_DET_FRAGMENT_MERGE_GAP_RATIO = 0.85
_DEFAULT_TEXT_SCORE = 0.5
_DET_MOBILE_THRESH = 0.30
_DET_MOBILE_BOX_THRESH = 0.35
_DET_RESCUE_BOX_THRESH = 0.45
_DET_BATCH_MIN_HEIGHT = 96
_DET_BATCH_MAX_WIDTH = 640
_DET_RESCUE_MOBILE_MIN_HEIGHT = 128
_DET_RESCUE_MOBILE_MAX_WIDTH = 960
_DET_BATCH_SIZE_DML = 16
_DET_BATCH_SIZE_CPU = 8
_MIN_DET_BOX_W_RATIO = 0.01
_MIN_DET_BOX_H_RATIO = 0.02
_GRID_PAD_X = 12
_GRID_PAD_Y = 20
_GRID_MAX_WIDTH = 640
_GRID_MAX_HEIGHT = 960
_SUPPORTED_PROVIDERS = ("cpu", "directml")
_MODEL_PRESETS: dict[str, tuple[str, str]] = {
    "accurate": ("PP-OCRv5", "server"),
    "fast": ("PP-OCRv5", "mobile"),
}
_SUPPORTED_MODELS = tuple(_MODEL_PRESETS.keys())
_HANZI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_FLAT_HANZI_CHARS = frozenset("一二三")


@dataclass(frozen=True, slots=True)
class _OcrBox:
    cx: float
    cy: float
    height: float
    text: str
    score: float


def _prepare_roi_for_ocr(bgr_roi: np.ndarray) -> np.ndarray:
    """Normalize ROI scale for ch_PP-OCRv5 in at most one resize pass without synthetic borders."""
    h, w = bgr_roi.shape[:2]
    target_w, target_h = w, h

    if target_w > _MAX_OCR_WIDTH:
        scale = _MAX_OCR_WIDTH / float(target_w)
        target_w = _MAX_OCR_WIDTH
        target_h = max(1, round(target_h * scale))

    if target_h < _MIN_OCR_HEIGHT:
        scale = _MIN_OCR_HEIGHT / float(target_h)
        target_w = min(_MAX_OCR_WIDTH, max(1, round(target_w * scale)))
        target_h = _MIN_OCR_HEIGHT

    if target_w == w and target_h == h:
        return bgr_roi

    interp = cv2.INTER_AREA if (target_w <= w and target_h <= h) else cv2.INTER_CUBIC
    return cv2.resize(bgr_roi, (target_w, target_h), interpolation=interp)


def _expand_det_boxes_horizontally(
    boxes_arr: Any,
    img_w: int,
    img_h: int,
    *,
    expand_ratio: float = _DET_HORIZONTAL_EXPAND_RATIO,
) -> list[np.ndarray]:
    """Expand detected 4-point text polygons horizontally while clamping bounds and preventing neighbor overlap."""
    if boxes_arr is None or len(boxes_arr) == 0:
        return []

    max_x = float(max(0, img_w - 1))
    max_y = float(max(0, img_h - 1))

    if expand_ratio <= 0.0:
        clamped: list[np.ndarray] = []
        for box in boxes_arr:
            pts = np.asarray(box, dtype=np.float32).copy()
            pts[:, 0] = np.clip(pts[:, 0], 0.0, max_x)
            pts[:, 1] = np.clip(pts[:, 1], 0.0, max_y)
            clamped.append(pts)
        return clamped

    meta: list[tuple[np.ndarray, float, float, float, float, float, float, float]] = []
    for box in boxes_arr:
        pts = np.asarray(box, dtype=np.float32).copy()
        x1 = float(pts[:, 0].min())
        x2 = float(pts[:, 0].max())
        y1 = float(pts[:, 1].min())
        y2 = float(pts[:, 1].max())
        bh = max(1.0, y2 - y1)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        meta.append((pts, x1, x2, y1, y2, bh, cx, cy))

    count = len(meta)
    left_limits = [0.0] * count
    right_limits = [max_x] * count

    for i in range(count):
        _pts_a, ax1, ax2, ay1, ay2, abh, acx, acy = meta[i]
        for j in range(count):
            if i == j:
                continue
            _pts_b, bx1, bx2, by1, by2, bbh, bcx, bcy = meta[j]
            y_inter = max(0.0, min(ay2, by2) - max(ay1, by1))
            min_h = max(1.0, min(abh, bbh))
            if (y_inter / min_h) < 0.4 and abs(acy - bcy) > 0.5 * min_h:
                continue
            if bcx < acx and bx1 < ax1 and bx2 < ax2:
                mid = 0.5 * (bx2 + ax1)
                left_limits[i] = max(left_limits[i], min(ax1, mid))
            elif bcx > acx and bx1 > ax1 and bx2 > ax2:
                mid = 0.5 * (ax2 + bx1)
                right_limits[i] = min(right_limits[i], max(ax2, mid))

    expanded: list[np.ndarray] = []
    for i in range(count):
        pts, x1, x2, _y1, _y2, bh, cx, _cy = meta[i]
        left_limit = max(0.0, min(max_x, left_limits[i]))
        right_limit = max(0.0, min(max_x, right_limits[i]))
        margin = expand_ratio * bh
        new_x1 = max(left_limit, min(max_x, x1 - margin))
        new_x2 = min(right_limit, max(0.0, x2 + margin))
        shift_left = max(0.0, x1 - new_x1)
        shift_right = max(0.0, new_x2 - x2)
        for k in range(len(pts)):
            if pts[k, 0] <= cx:
                pts[k, 0] = max(left_limit, min(max_x, pts[k, 0] - shift_left))
            else:
                pts[k, 0] = max(0.0, min(right_limit, pts[k, 0] + shift_right))
            pts[k, 1] = max(0.0, min(max_y, pts[k, 1]))
        expanded.append(pts)
    return expanded


def _is_outlier_tiny_hanzi(box: _OcrBox, main_cy: float, main_h: float) -> bool:
    """Return True for detached or out-of-band low-score single Hanzi noise while keeping inline flat glyphs."""
    if len(box.text) != 1 or not _HANZI_RE.search(box.text) or box.score >= 0.75:
        return False
    dy = abs(box.cy - main_cy)
    if dy > 0.8 * main_h:
        return True
    if box.height >= 0.55 * main_h:
        return False
    if box.text in _FLAT_HANZI_CHARS and dy <= 0.45 * main_h:
        return False
    return True


def _can_use_decoupled_ocr(engine: Any) -> bool:
    """Return True when a RapidOCR engine exposes detached Det, crop, and Rec hooks."""
    return (
        callable(getattr(engine, "_load_det_model", None))
        and callable(getattr(engine, "_load_rec_model", None))
        and callable(getattr(engine, "crop_text_regions", None))
    )


def _merge_same_line_det_fragments(
    boxes_arr: Any,
    img_w: int,
    img_h: int,
    *,
    max_gap_ratio: float = _DET_FRAGMENT_MERGE_GAP_RATIO,
) -> list[np.ndarray]:
    """Merge horizontally adjacent same-line Det fragments without expanding outer boundaries."""
    if boxes_arr is None or len(boxes_arr) == 0:
        return []

    max_x = float(max(0, img_w - 1))
    max_y = float(max(0, img_h - 1))
    items: list[tuple[float, float, float, float, np.ndarray]] = []
    for box in boxes_arr:
        pts = np.asarray(box, dtype=np.float32).copy()
        pts[:, 0] = np.clip(pts[:, 0], 0.0, max_x)
        pts[:, 1] = np.clip(pts[:, 1], 0.0, max_y)
        x1 = float(pts[:, 0].min())
        x2 = float(pts[:, 0].max())
        y1 = float(pts[:, 1].min())
        y2 = float(pts[:, 1].max())
        items.append((x1, y1, x2, y2, pts))

    items.sort(key=lambda it: (it[0], it[1]))
    groups: list[list[Any]] = []
    for x1, y1, x2, y2, pts in items:
        rw = max(1.0, x2 - x1)
        rh = max(1.0, y2 - y1)
        rcy = 0.5 * (y1 + y2)
        best_idx = -1
        for idx, grp in enumerate(groups):
            gx1, gy1, gx2, gy2, _pts_list = grp
            gw = max(1.0, gx2 - gx1)
            gh = max(1.0, gy2 - gy1)
            gcy = 0.5 * (gy1 + gy2)
            min_h = min(gh, rh)
            max_h = max(gh, rh)
            gap = x1 - gx2
            if gap < -0.25 * min_h or gap > max_gap_ratio * max_h:
                continue
            if abs(gcy - rcy) > 0.25 * max_h:
                continue
            uy1 = min(gy1, y1)
            uy2 = max(gy2, y2)
            uh = uy2 - uy1
            similar_height = uh <= 1.25 * min_h
            small_in_group = (
                rh < gh
                and rw <= 1.3 * gh
                and y1 >= gy1 - 0.15 * gh
                and y2 <= gy2 + 0.15 * gh
            )
            small_in_curr = (
                gh < rh
                and gw <= 1.3 * rh
                and gy1 >= y1 - 0.15 * rh
                and gy2 <= y2 + 0.15 * rh
            )
            if similar_height or small_in_group or small_in_curr:
                best_idx = idx
                break
        if best_idx >= 0:
            grp = groups[best_idx]
            grp[0] = min(grp[0], x1)
            grp[1] = min(grp[1], y1)
            grp[2] = max(grp[2], x2)
            grp[3] = max(grp[3], y2)
            grp[4].append(pts)
        else:
            groups.append([x1, y1, x2, y2, [pts]])

    merged: list[np.ndarray] = []
    for x1, y1, x2, y2, pts_list in groups:
        if len(pts_list) == 1:
            merged.append(pts_list[0])
        else:
            merged.append(
                np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
            )
    return merged


def _run_decoupled_ocr(engine: Any, prepared: np.ndarray) -> Any:
    """Run decoupled Det, same-line fragment merge, optional expansion, crop, and Rec with text_score filtering."""
    from rapidocr.ch_ppocr_rec import TextRecInput

    det_model = engine._load_det_model()
    rec_model = engine._load_rec_model()
    det_res = det_model(prepared)
    det_boxes = getattr(det_res, "boxes", None)
    if det_boxes is None or len(det_boxes) == 0:
        return None
    img_h, img_w = prepared.shape[:2]
    merged_boxes = _merge_same_line_det_fragments(det_boxes, img_w, img_h)
    expanded_boxes = _expand_det_boxes_horizontally(
        merged_boxes,
        img_w,
        img_h,
        expand_ratio=_DET_HORIZONTAL_EXPAND_RATIO,
    )
    boxes_arr = np.asarray(expanded_boxes, dtype=np.float32)
    crops = engine.crop_text_regions(prepared, boxes_arr)
    if not crops:
        return None
    rec_res = rec_model(TextRecInput(img=crops))
    txts = getattr(rec_res, "txts", None)
    scores = getattr(rec_res, "scores", None)
    if not txts or not scores:
        return None
    text_score = float(getattr(engine, "text_score", _DEFAULT_TEXT_SCORE))
    filtered: list[tuple[np.ndarray, str, float]] = []
    for box, txt, score in zip(expanded_boxes, txts, scores):
        text_val = str(txt)
        score_val = float(score)
        if not text_val.strip() or score_val < text_score:
            continue
        filtered.append((box, text_val, score_val))
    if not filtered:
        return None
    return (filtered, [0.0])


def _extract_raw_items(raw_output: Any) -> list[tuple[Any, str, float]]:
    """Normalize RapidOCR v3+ RapidOCROutput or legacy (items, elapse) output into (coords, text, score)."""
    if raw_output is None:
        return []

    if hasattr(raw_output, "boxes") and hasattr(raw_output, "txts") and hasattr(raw_output, "scores"):
        boxes_arr = raw_output.boxes
        txts = raw_output.txts
        scores = raw_output.scores
        if boxes_arr is None or not txts or not scores:
            return []
        return [
            (coords, str(txt), float(score))
            for coords, txt, score in zip(boxes_arr, txts, scores)
        ]

    items = raw_output[0] if isinstance(raw_output, tuple) and len(raw_output) == 2 else raw_output
    if not items:
        return []

    parsed: list[tuple[Any, str, float]] = []
    for item in items:
        if not item or len(item) < 3:
            continue
        parsed.append((item[0], str(item[1]), float(item[2])))
    return parsed


def _group_and_format_boxes(raw_output: Any) -> tuple[str, float]:
    """Group OCR boxes into horizontal lines, filter detached low-score non-Hanzi noise, and compute min score."""
    items = _extract_raw_items(raw_output)
    if not items:
        return ("", 0.0)

    boxes: list[_OcrBox] = []
    for coords, raw_text, raw_score in items:
        text = raw_text.strip()
        if not text or coords is None or len(coords) == 0:
            continue
        xs = [float(pt[0]) for pt in coords]
        ys = [float(pt[1]) for pt in coords]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        height = max(1.0, max(ys) - min(ys))
        boxes.append(_OcrBox(cx=cx, cy=cy, height=height, text=text, score=float(raw_score)))

    if not boxes:
        return ("", 0.0)

    has_strong_hanzi = any(_HANZI_RE.search(b.text) and b.score >= 0.85 for b in boxes)
    if has_strong_hanzi:
        filtered = [b for b in boxes if _HANZI_RE.search(b.text) or b.score >= 0.85]
        if filtered:
            boxes = filtered

    main_boxes = [b for b in boxes if _HANZI_RE.search(b.text) and b.score >= 0.90]
    if main_boxes:
        main_cy = float(np.median([b.cy for b in main_boxes]))
        main_h = float(np.median([b.height for b in main_boxes]))
        filtered = [b for b in boxes if not _is_outlier_tiny_hanzi(b, main_cy, main_h)]
        if filtered:
            boxes = filtered

    median_height = float(np.median([box.height for box in boxes]))
    line_tol = 0.5 * median_height

    lines: list[list[_OcrBox]] = []
    line_centers: list[float] = []
    for box in sorted(boxes, key=lambda b: b.cy):
        if lines and abs(box.cy - line_centers[-1]) <= line_tol:
            current = lines[-1]
            current.append(box)
            line_centers[-1] = sum(b.cy for b in current) / len(current)
        else:
            lines.append([box])
            line_centers.append(box.cy)

    ordered_lines = [
        " ".join(b.text for b in sorted(line, key=lambda b: b.cx))
        for _, line in sorted(zip(line_centers, lines), key=lambda pair: pair[0])
    ]
    confidence = max(0.0, min(1.0, float(min(box.score for box in boxes))))
    return ("\n".join(ordered_lines), confidence)


def _build_rapidocr_params(ocr_model: str, *, use_dml: bool) -> dict[str, Any]:
    from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion

    ocr_version_str, model_type_str = _MODEL_PRESETS[ocr_model]
    ocr_version = OCRVersion(ocr_version_str)
    model_type = ModelType(model_type_str)
    params: dict[str, Any] = {
        "Global.use_det": True,
        "Global.use_cls": False,
        "Global.use_rec": True,
        "Global.use_vertical_padding": False,
        "Global.width_height_ratio": -1,
        "Global.log_level": "error",
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.ocr_version": ocr_version,
        "Det.model_type": model_type,
        "Det.lang_type": LangDet.CH,
        "Det.limit_type": _DET_LIMIT_TYPE,
        "Det.limit_side_len": _DET_LIMIT_SIDE_LEN,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.ocr_version": ocr_version,
        "Rec.model_type": model_type,
        "Rec.lang_type": LangRec.CH,
    }
    if use_dml:
        params["EngineConfig.onnxruntime.use_dml"] = True
    models_dir = runtime_paths.get_models_dir()
    if models_dir is not None:
        models_dir_str = str(models_dir)
        params["Global.model_root_dir"] = models_dir_str
        params["Det.model_root_dir"] = models_dir_str
        params["Rec.model_root_dir"] = models_dir_str
    return params


def _build_det_mobile_params(*, use_dml: bool) -> dict[str, Any]:
    from rapidocr import EngineType, LangDet, ModelType, OCRVersion

    params: dict[str, Any] = {
        "Global.use_det": True,
        "Global.use_cls": False,
        "Global.use_rec": False,
        "Global.use_vertical_padding": False,
        "Global.log_level": "error",
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.ocr_version": OCRVersion.PPOCRV5,
        "Det.model_type": ModelType.MOBILE,
        "Det.lang_type": LangDet.CH,
        "Det.limit_type": _DET_LIMIT_TYPE,
        "Det.limit_side_len": _DET_LIMIT_SIDE_LEN,
        "Det.thresh": _DET_MOBILE_THRESH,
        "Det.box_thresh": _DET_MOBILE_BOX_THRESH,
        "Det.use_dilation": True,
        "Det.score_mode": "fast",
    }
    if use_dml:
        params["EngineConfig.onnxruntime.use_dml"] = True
    models_dir = runtime_paths.get_models_dir()
    if models_dir is not None:
        models_dir_str = str(models_dir)
        params["Global.model_root_dir"] = models_dir_str
        params["Det.model_root_dir"] = models_dir_str
    return params


def _dim_dark_background(bgr_roi: np.ndarray, brightness_min: int = 175) -> np.ndarray:
    """Softly attenuate dark background pixels while preserving bright text anti-aliasing."""
    v = cv2.max(cv2.max(bgr_roi[:, :, 0], bgr_roi[:, :, 1]), bgr_roi[:, :, 2])
    bright = (v >= brightness_min).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    keep = cv2.dilate(bright, kernel)
    alpha = cv2.GaussianBlur(keep.astype(np.float32), (5, 5), 0.0)
    scale = 0.18 + 0.82 * alpha[:, :, None]
    return np.clip(bgr_roi.astype(np.float32) * scale, 0, 255).astype(np.uint8)


def _normalize_det_roi(roi: np.ndarray | None) -> np.ndarray | None:
    """Validate and coerce an ROI into a 3-channel uint8 BGR array for Det Mobile."""
    if roi is None or not isinstance(roi, np.ndarray) or roi.size == 0 or roi.ndim < 2:
        return None
    if roi.dtype != np.uint8:
        roi = np.clip(roi, 0, 255).astype(np.uint8)
    if roi.ndim == 2:
        return cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
    if roi.ndim == 3:
        channels = roi.shape[2]
        if channels == 3:
            return roi
        if channels == 4:
            return roi[:, :, :3]
        if channels == 1:
            return cv2.cvtColor(roi[:, :, 0], cv2.COLOR_GRAY2BGR)
    return None


def _polys_to_normalized_boxes(
    boxes_arr: Any,
    orig_w: int,
    orig_h: int,
) -> list[tuple[float, float, float, float]]:
    """Convert polygon detections in ROI pixel coordinates into normalized [0, 1] boxes."""
    return _polys_to_normalized_boxes_padded(boxes_arr, orig_w, orig_h, 0, 0)


def _polys_to_normalized_boxes_padded(
    boxes_arr: Any,
    content_w: int,
    content_h: int,
    pad_top: int,
    pad_left: int,
) -> list[tuple[float, float, float, float]]:
    """Map polygon coordinates in replicate-padded space back into [0, 1] content bounds."""
    if boxes_arr is None or len(boxes_arr) == 0:
        return []
    cw = max(1.0, float(content_w))
    ch = max(1.0, float(content_h))
    inv_w = 1.0 / cw
    inv_h = 1.0 / ch
    normalized: list[tuple[float, float, float, float]] = []
    for poly in boxes_arr:
        xs = [max(0.0, min(cw, float(p[0]) - float(pad_left))) for p in poly]
        ys = [max(0.0, min(ch, float(p[1]) - float(pad_top))) for p in poly]
        nx1 = max(0.0, min(1.0, min(xs) * inv_w))
        nx2 = max(0.0, min(1.0, max(xs) * inv_w))
        ny1 = max(0.0, min(1.0, min(ys) * inv_h))
        ny2 = max(0.0, min(1.0, max(ys) * inv_h))
        if (nx2 - nx1) > _MIN_DET_BOX_W_RATIO and (ny2 - ny1) > _MIN_DET_BOX_H_RATIO:
            normalized.append((nx1, ny1, nx2, ny2))
    return normalized


def _prepare_det_4d_roi(
    roi: np.ndarray,
    *,
    min_h: int = _DET_BATCH_MIN_HEIGHT,
    max_w: int = _DET_BATCH_MAX_WIDTH,
    max_h: int = _DET_LIMIT_SIDE_LEN,
) -> tuple[np.ndarray, int, int, int, int]:
    """Scale an ROI uniformly preserving aspect ratio and replicate-pad to a multiple of 32."""
    h0, w0 = roi.shape[:2]
    target_scale = float(min_h) / float(h0) if h0 < min_h else 1.0
    max_scale = min(float(max_w) / float(w0), float(max_h) / float(h0))
    scale = min(target_scale, max_scale)

    cw = max(1, int(round(w0 * scale)))
    ch = max(1, int(round(h0 * scale)))
    if cw != w0 or ch != h0:
        interp = cv2.INTER_AREA if (cw < w0 or ch < h0) else cv2.INTER_LINEAR
        resized = cv2.resize(roi, (cw, ch), interpolation=interp)
    else:
        resized = roi

    rw = max(32, int(math.ceil(cw / 32.0)) * 32)
    rh = max(32, int(math.ceil(ch / 32.0)) * 32)
    if h0 >= 48:
        rh = max(64, rh)

    pad_w = max(0, rw - cw)
    pad_h = max(0, rh - ch)
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    if pad_w > 0 or pad_h > 0:
        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_REPLICATE,
        )
    else:
        padded = resized
    return (padded, cw, ch, pad_top, pad_left)


class OcrEngine:
    """Lazy RapidOCR v3+ wrapper using ch_PP-OCRv5 (Server/Mobile) + native 4D Det Mobile."""

    def __init__(
        self,
        provider: str = "cpu",
        ocr_model: str = "accurate",
        ocr_callable: Callable[[np.ndarray], Any] | None = None,
        det_callable: Callable[[np.ndarray], Any] | None = None,
    ) -> None:
        normalized_provider = (provider or "cpu").strip().lower()
        if normalized_provider not in _SUPPORTED_PROVIDERS:
            raise ValueError(f"Unsupported OCR provider: {provider!r}")

        normalized_model = (ocr_model or "accurate").strip().lower()
        if normalized_model not in _SUPPORTED_MODELS:
            raise ValueError(f"Unsupported OCR model preset: {ocr_model!r}")

        self.provider = normalized_provider
        self.ocr_model = normalized_model
        self._engine: Callable[[np.ndarray], Any] | None = ocr_callable
        self._det_engine: Callable[[np.ndarray], Any] | None = det_callable
        self._injected_callable: bool = ocr_callable is not None
        self._injected_det_callable: bool = det_callable is not None
        self._det_dml_active: bool | None = None
        self._engine_dml_active: bool | None = None
        self._inference_lock = threading.RLock()

    @property
    def det_batch_size(self) -> int:
        """Optimal native 4D Det Mobile batch size (16 for active DirectML, 8 for CPU)."""
        if self._det_dml_active is not None:
            return _DET_BATCH_SIZE_DML if self._det_dml_active else _DET_BATCH_SIZE_CPU
        return _DET_BATCH_SIZE_DML if self.provider == "directml" else _DET_BATCH_SIZE_CPU

    @staticmethod
    def available_providers() -> list[str]:
        """Return supported Muzhen OCR providers available in the current ONNX Runtime."""
        try:
            import onnxruntime

            ort_providers = set(onnxruntime.get_available_providers())
        except Exception:
            return []

        providers: list[str] = []
        if "CPUExecutionProvider" in ort_providers:
            providers.append("cpu")
        if "DmlExecutionProvider" in ort_providers:
            providers.append("directml")
        return providers

    @staticmethod
    def supported_models() -> tuple[str, ...]:
        """Return supported OCR model preset keys."""
        return _SUPPORTED_MODELS

    def _init_rapidocr_with_fallback(
        self,
        params_builder: Callable[..., dict[str, Any]],
        *,
        eager_check: bool = False,
    ) -> tuple[Any, bool]:
        import rapidocr

        cpu_params = params_builder(use_dml=False)
        if self.provider == "directml":
            if "directml" not in self.available_providers():
                logger.warning(
                    "DirectML execution provider is unavailable; falling back to CPU OCR."
                )
                return rapidocr.RapidOCR(params=cpu_params), False
            try:
                dml_params = params_builder(use_dml=True)
                engine = rapidocr.RapidOCR(params=dml_params)
                dml_active = True
                if eager_check:
                    use_det = dml_params.get("Global.use_det", True)
                    use_rec = dml_params.get("Global.use_rec", True)
                    loaders: list[Callable[[], Any]] = []
                    if use_det:
                        load_det = getattr(engine, "_load_det_model", None)
                        if callable(load_det):
                            loaders.append(load_det)
                    if use_rec:
                        load_rec = getattr(engine, "_load_rec_model", None)
                        if callable(load_rec):
                            loaders.append(load_rec)
                    for loader in loaders:
                        model = loader()
                        ort_sess = getattr(getattr(model, "session", None), "session", None)
                        get_providers = getattr(ort_sess, "get_providers", None)
                        if callable(get_providers):
                            if "DmlExecutionProvider" not in get_providers():
                                dml_active = False
                return engine, dml_active
            except Exception as exc:
                logger.warning(
                    "Failed to initialize RapidOCR with DirectML (%s); falling back to CPU OCR.",
                    exc,
                )
        return rapidocr.RapidOCR(params=cpu_params), False

    def _ensure_engine(self) -> Callable[[np.ndarray], Any]:
        with self._inference_lock:
            if self._engine is not None:
                return self._engine
            self._engine, self._engine_dml_active = self._init_rapidocr_with_fallback(
                lambda *, use_dml: _build_rapidocr_params(self.ocr_model, use_dml=use_dml),
                eager_check=True,
            )
            return self._engine

    def _ensure_det_engine(self) -> Callable[[np.ndarray], Any]:
        with self._inference_lock:
            if self._det_engine is not None:
                return self._det_engine
            self._det_engine, self._det_dml_active = self._init_rapidocr_with_fallback(
                lambda *, use_dml: _build_det_mobile_params(use_dml=use_dml),
                eager_check=True,
            )
            return self._det_engine

    def _detect_injected_grid_batch(
        self,
        det_engine: Callable[[np.ndarray], Any],
        rois: list[np.ndarray],
    ) -> list[list[tuple[float, float, float, float]]]:
        """Legacy vertical grid path retained exclusively for injected mock det_callable tests."""
        first_valid: np.ndarray | None = None
        for raw_roi in rois:
            normalized = _normalize_det_roi(raw_roi)
            if normalized is not None:
                first_valid = normalized
                break
        if first_valid is None:
            return [[] for _ in rois]

        h0, w0 = first_valid.shape[:2]
        if w0 > _GRID_MAX_WIDTH:
            scale = _GRID_MAX_WIDTH / float(w0)
            cell_w = _GRID_MAX_WIDTH
            cell_h = max(16, round(h0 * scale))
        else:
            cell_w = w0
            cell_h = h0

        if cell_h < 32:
            up = 32.0 / float(cell_h)
            cell_h = 32
            cell_w = min(_GRID_MAX_WIDTH, max(16, round(cell_w * up)))

        stride_y = cell_h + _GRID_PAD_Y
        max_per_grid = max(1, min(8, (_GRID_MAX_HEIGHT - _GRID_PAD_Y) // stride_y))
        out_boxes: list[list[tuple[float, float, float, float]]] = [[] for _ in rois]

        for start in range(0, len(rois), max_per_grid):
            chunk = rois[start : start + max_per_grid]
            grid_h = _GRID_PAD_Y + len(chunk) * stride_y
            grid_w = cell_w + 2 * _GRID_PAD_X
            canvas = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
            for idx, raw_roi in enumerate(chunk):
                roi = _normalize_det_roi(raw_roi)
                if roi is None:
                    continue
                if roi.shape[0] != cell_h or roi.shape[1] != cell_w:
                    interp = cv2.INTER_AREA if roi.shape[1] > cell_w else cv2.INTER_CUBIC
                    resized = cv2.resize(roi, (cell_w, cell_h), interpolation=interp)
                else:
                    resized = roi
                y_off = _GRID_PAD_Y + idx * stride_y
                canvas[y_off : y_off + cell_h, _GRID_PAD_X : _GRID_PAD_X + cell_w] = resized

            det_res = det_engine(canvas)
            boxes_arr = getattr(det_res, "boxes", None)
            if boxes_arr is None:
                continue

            for poly in boxes_arr:
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                bx1, bx2 = min(xs) - _GRID_PAD_X, max(xs) - _GRID_PAD_X
                by1, by2 = min(ys), max(ys)
                cy = 0.5 * (by1 + by2)
                cell_idx = int((cy - _GRID_PAD_Y) // stride_y)
                if not (0 <= cell_idx < len(chunk)):
                    continue
                cell_y0 = _GRID_PAD_Y + cell_idx * stride_y
                cell_y1 = cell_y0 + cell_h
                if by2 <= cell_y0 + 1.0 or by1 >= cell_y1 - 1.0:
                    continue
                nx1 = max(0.0, min(1.0, bx1 / float(cell_w)))
                nx2 = max(0.0, min(1.0, bx2 / float(cell_w)))
                ny1 = max(0.0, min(1.0, (by1 - cell_y0) / float(cell_h)))
                ny2 = max(0.0, min(1.0, (by2 - cell_y0) / float(cell_h)))
                if (nx2 - nx1) > _MIN_DET_BOX_W_RATIO and (ny2 - ny1) > _MIN_DET_BOX_H_RATIO:
                    out_boxes[start + cell_idx].append((nx1, ny1, nx2, ny2))

        return out_boxes

    def _detect_per_roi_fallback(
        self,
        det_engine: Callable[[np.ndarray], Any],
        rois: list[np.ndarray],
    ) -> list[list[tuple[float, float, float, float]]]:
        """Borderless per-ROI fallback when a RapidOCR double does not expose _load_det_model."""
        out_boxes: list[list[tuple[float, float, float, float]]] = [[] for _ in rois]
        for idx, raw_roi in enumerate(rois):
            roi = _normalize_det_roi(raw_roi)
            if roi is None:
                continue
            orig_h, orig_w = roi.shape[:2]
            det_res = det_engine(roi)
            boxes_arr = getattr(det_res, "boxes", None)
            out_boxes[idx] = _polys_to_normalized_boxes(boxes_arr, orig_w, orig_h)
        return out_boxes

    def _detect_native_4d_batch(
        self,
        det_model: Any,
        rois: list[np.ndarray],
        *,
        min_h: int = _DET_BATCH_MIN_HEIGHT,
        max_w: int = _DET_BATCH_MAX_WIDTH,
        box_thresh_override: float | None = None,
    ) -> list[list[tuple[float, float, float, float]]]:
        """Run DBNet Det natively on aspect-preserving replicate-padded 4D NCHW batches."""
        out_boxes: list[list[tuple[float, float, float, float]]] = [[] for _ in rois]
        batch_size = self.det_batch_size

        raw_mean = getattr(det_model, "mean", None)
        raw_std = getattr(det_model, "std", None)
        mean = np.array(raw_mean if raw_mean is not None else [0.5, 0.5, 0.5], dtype=np.float32).reshape(
            1, 1, 1, 3
        )
        std = np.array(raw_std if raw_std is not None else [0.5, 0.5, 0.5], dtype=np.float32).reshape(
            1, 1, 1, 3
        )
        post_op = det_model.postprocess_op
        orig_box_thresh = getattr(post_op, "box_thresh", _DET_MOBILE_BOX_THRESH)
        has_box_thresh_attr = hasattr(post_op, "box_thresh")
        box_thresh = float(
            box_thresh_override if box_thresh_override is not None else orig_box_thresh
        )
        if box_thresh_override is not None and has_box_thresh_attr:
            post_op.box_thresh = box_thresh

        try:
            for start in range(0, len(rois), batch_size):
                chunk = rois[start : start + batch_size]
                valid_entries: list[tuple[int, np.ndarray]] = []
                for offset, raw_roi in enumerate(chunk):
                    roi = _normalize_det_roi(raw_roi)
                    if roi is None:
                        continue
                    valid_entries.append((start + offset, roi))

                if not valid_entries:
                    continue

                first_pad, cw0, ch0, pt0, pl0 = _prepare_det_4d_roi(
                    valid_entries[0][1],
                    min_h=min_h,
                    max_w=max_w,
                )
                rh, rw = first_pad.shape[:2]

                batch_uint8 = np.empty((len(valid_entries), rh, rw, 3), dtype=np.uint8)
                entry_metas: list[tuple[int, int, int, int, int]] = []
                for idx, (orig_idx, roi) in enumerate(valid_entries):
                    if idx == 0:
                        padded, cw, ch, pt, pl = first_pad, cw0, ch0, pt0, pl0
                    else:
                        padded, cw, ch, pt, pl = _prepare_det_4d_roi(
                            roi,
                            min_h=min_h,
                            max_w=max_w,
                        )
                        if padded.shape[:2] != (rh, rw):
                            interp = (
                                cv2.INTER_AREA
                                if (roi.shape[1] > rw or roi.shape[0] > rh)
                                else cv2.INTER_LINEAR
                            )
                            padded = cv2.resize(roi, (rw, rh), interpolation=interp)
                            cw, ch, pt, pl = rw, rh, 0, 0
                    batch_uint8[idx] = padded
                    entry_metas.append((orig_idx, cw, ch, pt, pl))

                batch_f32 = batch_uint8.astype(np.float32) * (1.0 / 255.0)
                batch_f32 -= mean
                batch_f32 /= std
                batch_tensor = np.ascontiguousarray(batch_f32.transpose((0, 3, 1, 2)))

                preds = det_model.session(batch_tensor)
                for idx, (orig_idx, cw, ch, pt, pl) in enumerate(entry_metas):
                    pred_map = preds[idx : idx + 1]
                    if float(pred_map.max()) < box_thresh:
                        continue
                    boxes, _scores = post_op(pred_map, (rh, rw))
                    out_boxes[orig_idx] = _polys_to_normalized_boxes_padded(
                        boxes, cw, ch, pt, pl
                    )
        finally:
            if box_thresh_override is not None and has_box_thresh_attr:
                post_op.box_thresh = orig_box_thresh

        return out_boxes

    def _resolve_det_model_for_engine(self, engine: Any) -> Any | None:
        text_det = getattr(engine, "text_det", None)
        if (
            text_det is not None
            and callable(getattr(text_det, "session", None))
            and callable(getattr(text_det, "postprocess_op", None))
        ):
            return text_det
        load_det = getattr(engine, "_load_det_model", None)
        if callable(load_det):
            try:
                loaded = load_det()
            except Exception as exc:
                logger.warning("Failed to load Det model for 4D rescue batching (%s).", exc)
                return None
            if (
                loaded is not None
                and callable(getattr(loaded, "session", None))
                and callable(getattr(loaded, "postprocess_op", None))
            ):
                return loaded
        return None

    def detect_rescue_batch(
        self,
        rois: list[np.ndarray],
    ) -> list[list[tuple[float, float, float, float]]]:
        """Verify suspicious gap ROIs using Server Det (Precision) or 128px Mobile Det (Turbo)."""
        if not rois:
            return []
        if self._injected_callable or self._injected_det_callable:
            return self.detect_grid_batch(rois)

        with self._inference_lock:
            if self.ocr_model == "accurate":
                engine = self._ensure_engine()
                det_model = self._resolve_det_model_for_engine(engine)
                if det_model is not None:
                    try:
                        return self._detect_native_4d_batch(
                            det_model,
                            rois,
                            min_h=_DET_BATCH_MIN_HEIGHT,
                            max_w=_DET_BATCH_MAX_WIDTH,
                            box_thresh_override=_DET_RESCUE_BOX_THRESH,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Server Det rescue batch failed (%s); falling back to per-ROI detection.",
                            exc,
                        )
                return self._detect_per_roi_fallback(engine, rois)

            det_engine = self._ensure_det_engine()
            det_model = self._resolve_det_model_for_engine(det_engine)
            if det_model is not None:
                try:
                    return self._detect_native_4d_batch(
                        det_model,
                        rois,
                        min_h=_DET_RESCUE_MOBILE_MIN_HEIGHT,
                        max_w=_DET_RESCUE_MOBILE_MAX_WIDTH,
                        box_thresh_override=_DET_MOBILE_BOX_THRESH,
                    )
                except Exception as exc:
                    logger.warning(
                        "Secondary-scale Mobile Det rescue batch failed (%s); falling back to per-ROI.",
                        exc,
                    )
            return self._detect_per_roi_fallback(det_engine, rois)

    def detect_grid_batch(
        self,
        rois: list[np.ndarray],
    ) -> list[list[tuple[float, float, float, float]]]:
        """Run fast ch_PP-OCRv5 Det Mobile on a batch of ROIs using native 4D ONNX tensors.

        Returns per-ROI list of normalized text boxes (x1, y1, x2, y2) in [0.0, 1.0].
        """
        if not rois:
            return []

        if self._injected_callable and not self._injected_det_callable:
            from muzhen.core.models import ExtractConfig
            from muzhen.core.subtitle_mask import build_stroke_mask, mask_fg_ratio

            cfg = ExtractConfig()
            results: list[list[tuple[float, float, float, float]]] = []
            for roi in rois:
                if roi is None or roi.size == 0:
                    results.append([])
                    continue
                mask = build_stroke_mask(roi, cfg)
                if mask_fg_ratio(mask) < cfg.fg_ratio_min:
                    results.append([])
                    continue
                ys, xs = np.where(mask > 0)
                h, w = roi.shape[:2]
                results.append(
                    [
                        (
                            float(xs.min()) / max(1.0, float(w)),
                            float(ys.min()) / max(1.0, float(h)),
                            float(xs.max() + 1) / max(1.0, float(w)),
                            float(ys.max() + 1) / max(1.0, float(h)),
                        )
                    ]
                )
            return results

        with self._inference_lock:
            det_engine = self._ensure_det_engine()
            if self._injected_det_callable:
                return self._detect_injected_grid_batch(det_engine, rois)

            load_det = getattr(det_engine, "_load_det_model", None)
            if callable(load_det):
                try:
                    det_model = load_det()
                except Exception as exc:
                    logger.warning(
                        "Failed to load Det Mobile model for 4D batching (%s); falling back to per-ROI detection.",
                        exc,
                    )
                    det_model = None
                if (
                    det_model is not None
                    and callable(getattr(det_model, "session", None))
                    and callable(getattr(det_model, "postprocess_op", None))
                ):
                    try:
                        return self._detect_native_4d_batch(det_model, rois)
                    except Exception as exc:
                        dml_active = (
                            self._det_dml_active
                            if self._det_dml_active is not None
                            else (self.provider == "directml")
                        )
                        if dml_active:
                            logger.warning(
                                "Native 4D Det batch failed on DirectML (%s); rebuilding Det engine on CPU and retrying.",
                                exc,
                            )
                            import rapidocr

                            cpu_det_engine = rapidocr.RapidOCR(
                                params=_build_det_mobile_params(use_dml=False)
                            )
                            self._det_engine = cpu_det_engine
                            self._det_dml_active = False
                            retry_load_det = getattr(cpu_det_engine, "_load_det_model", None)
                            if callable(retry_load_det):
                                try:
                                    cpu_det_model = retry_load_det()
                                    if (
                                        cpu_det_model is not None
                                        and callable(getattr(cpu_det_model, "session", None))
                                        and callable(getattr(cpu_det_model, "postprocess_op", None))
                                    ):
                                        return self._detect_native_4d_batch(cpu_det_model, rois)
                                except Exception as retry_exc:
                                    logger.warning(
                                        "CPU 4D Det batch retry failed (%s); falling back to per-ROI detection.",
                                        retry_exc,
                                    )
                            return self._detect_per_roi_fallback(cpu_det_engine, rois)
                        logger.warning(
                            "Native 4D Det batch failed (%s); falling back to per-ROI detection.",
                            exc,
                        )
                        return self._detect_per_roi_fallback(det_engine, rois)

            return self._detect_per_roi_fallback(det_engine, rois)

    def _invoke_engine_once(
        self,
        engine: Callable[[np.ndarray], Any],
        prepared: np.ndarray,
    ) -> Any:
        if not self._injected_callable and _can_use_decoupled_ocr(engine):
            try:
                return _run_decoupled_ocr(engine, prepared)
            except (AttributeError, TypeError, ImportError) as exc:
                logger.warning(
                    "Decoupled RapidOCR pipeline unavailable (%s); falling back to black-box OCR call.",
                    exc,
                )
        return engine(prepared)

    def recognize_roi(
        self,
        bgr_roi: np.ndarray,
        *,
        brightness_filter: bool = False,
    ) -> tuple[str, float]:
        """Run OCR on a cropped BGR ROI and return (text, confidence in [0.0, 1.0])."""
        if bgr_roi is None or not isinstance(bgr_roi, np.ndarray) or bgr_roi.size == 0 or bgr_roi.ndim < 2:
            return ("", 0.0)

        source = _dim_dark_background(bgr_roi) if brightness_filter else bgr_roi
        prepared = source if self._injected_callable else _prepare_roi_for_ocr(source)
        with self._inference_lock:
            engine = self._ensure_engine()
            try:
                raw_output = self._invoke_engine_once(engine, prepared)
            except Exception as exc:
                dml_active = (
                    self._engine_dml_active
                    if self._engine_dml_active is not None
                    else (self.provider == "directml")
                )
                if self._injected_callable or not dml_active:
                    raise
                logger.warning(
                    "Runtime DirectML OCR failure (%s); rebuilding OCR engine on CPU and retrying once.",
                    exc,
                )
                import rapidocr

                cpu_engine = rapidocr.RapidOCR(
                    params=_build_rapidocr_params(self.ocr_model, use_dml=False)
                )
                self._engine = cpu_engine
                self._engine_dml_active = False
                raw_output = self._invoke_engine_once(cpu_engine, prepared)
        return _group_and_format_boxes(raw_output)

    def encode_thumbnail_png(self, bgr_roi: np.ndarray) -> bytes:
        """Encode a BGR ROI image as in-memory PNG bytes."""
        if (
            bgr_roi is None
            or not isinstance(bgr_roi, np.ndarray)
            or bgr_roi.size == 0
            or bgr_roi.ndim not in (2, 3)
        ):
            raise ValueError("bgr_roi must be a non-empty 2D or 3D numpy array")

        ok, buffer = cv2.imencode(".png", bgr_roi)
        if not ok:
            raise ValueError("Failed to encode ROI thumbnail as PNG")
        return buffer.tobytes()

    def process_segments(
        self,
        segments: list[RawSegment],
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[OcrSegment]:
        """Recognize text and encode PNG thumbnails for each detected raw segment."""
        total = len(segments)
        results: list[OcrSegment] = []

        for idx, segment in enumerate(segments):
            if cancel_check is not None and cancel_check():
                raise ExtractionCancelled("OCR processing cancelled")

            text, confidence = self.recognize_roi(segment.peak_bgr)
            thumbnail_png = self.encode_thumbnail_png(segment.peak_bgr)
            results.append(
                OcrSegment(
                    start_ms=segment.start_ms,
                    end_ms=segment.end_ms,
                    text=text,
                    confidence=confidence,
                    thumbnail_png=thumbnail_png,
                )
            )
            if progress_cb is not None:
                progress_cb(idx + 1, total)

        return results
