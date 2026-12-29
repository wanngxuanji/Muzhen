"""Stage 1 deep subtitle span detection, tight visual signatures, and boundary refinement."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
import math
import time

import cv2
import numpy as np

from muzhen.core.models import ExtractConfig, ExtractionCancelled
from muzhen.core.ocr_engine import OcrEngine
from muzhen.core.subtitle_mask import build_stroke_mask, mask_iou
from muzhen.core.video_reader import FrameSlice

__all__ = [
    "TightSignature",
    "_CompressedSample",
    "_DetectedSpan",
    "_compute_median_frame_ms",
    "_compute_tight_signature",
    "_extract_patch_features",
    "_tight_signatures_same_cue",
    "detect_subtitle_spans",
]

_MAX_SPAN_SAMPLES = 24
_DET_BATCH_SIZE = 8
_RECT_SIMILARITY_TOL = 0.08
_SIG_W = 64
_SIG_H = 16
_ROI_GRAY_W = 640
_ROI_GRAY_H = 64
_PROGRESS_INTERVAL_SEC = 0.08
_PROGRESS_UNTHROTTLED_FRAMES = 16
_GAP_RESCUE_FG_RATIO_MIN = 0.0025
_GAP_RESCUE_STROKE_IOU_MIN = 0.40


@dataclass(slots=True)
class TightSignature:
    """Visual & geometric signature computed strictly inside Det Mobile's union text box."""

    boxes: list[tuple[float, float, float, float]]
    union_rect: tuple[float, float, float, float]
    edge_mask: np.ndarray
    luma_patch: np.ndarray
    roi_gray: np.ndarray | None = None


@dataclass(slots=True)
class _CompressedSample:
    frame_idx: int
    pts_ms: int
    jpeg_bytes: bytes


@dataclass(slots=True)
class _DetectedSpan:
    start_idx: int
    end_idx: int
    start_ms: int
    end_ms: int
    union_rect: tuple[float, float, float, float]
    samples: list[_CompressedSample] = field(default_factory=list)
    total_seen: int = 0
    hit_count: int = 0
    last_sig: TightSignature | None = None

    def add_sample(self, frame_idx: int, pts_ms: int, bgr_roi: np.ndarray) -> None:
        if self.samples and self.samples[-1].frame_idx == frame_idx:
            return
        self.hit_count += 1
        self.total_seen += 1
        ok, buf = cv2.imencode(".jpg", bgr_roi, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            return
        new_sample = _CompressedSample(frame_idx=frame_idx, pts_ms=pts_ms, jpeg_bytes=buf.tobytes())
        if len(self.samples) < _MAX_SPAN_SAMPLES:
            self.samples.append(new_sample)
            return

        candidates = self.samples + [new_sample]
        best_drop = 1
        best_span = candidates[2].frame_idx - candidates[0].frame_idx
        for k in range(2, len(candidates) - 1):
            gap = candidates[k + 1].frame_idx - candidates[k - 1].frame_idx
            if gap < best_span:
                best_span = gap
                best_drop = k
        del candidates[best_drop]
        self.samples = candidates


def _merge_boxes_to_union_rect(
    boxes: list[tuple[float, float, float, float]],
) -> tuple[float, float, float, float]:
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    return (x1, y1, x2, y2)


def _rect_geometry_metrics(
    r1: tuple[float, float, float, float],
    r2: tuple[float, float, float, float],
) -> tuple[float, float]:
    x_inter = max(0.0, min(r1[2], r2[2]) - max(r1[0], r2[0]))
    x_union = max(1e-3, max(r1[2], r2[2]) - min(r1[0], r2[0]))
    x_iou = x_inter / x_union

    y_inter = max(0.0, min(r1[3], r2[3]) - max(r1[1], r2[1]))
    min_h = max(1e-3, min(r1[3] - r1[1], r2[3] - r2[1]))
    y_overlap = min(1.0, y_inter / min_h)
    return (x_iou, y_overlap)


def _rects_similar(
    r1: tuple[float, float, float, float],
    r2: tuple[float, float, float, float],
    tol: float = _RECT_SIMILARITY_TOL,
) -> bool:
    """Compare horizontal span stability + vertical overlap (tolerant of DBNet vertical jitter)."""
    x_iou, y_overlap = _rect_geometry_metrics(r1, r2)
    if y_overlap < 0.45:
        return False

    if x_iou >= 0.78:
        return True

    w1 = max(1e-3, r1[2] - r1[0])
    w2 = max(1e-3, r2[2] - r2[0])
    cx1 = 0.5 * (r1[0] + r1[2])
    cx2 = 0.5 * (r2[0] + r2[2])
    max_w = max(w1, w2)
    return abs(w1 - w2) <= max(0.06, tol * 2.0 * max_w) and abs(cx1 - cx2) <= tol * 1.25


def _boundary_rects_compatible(
    r1: tuple[float, float, float, float],
    r2: tuple[float, float, float, float],
) -> bool:
    """Return True when two boxes spatially overlap in the same subtitle band."""
    x_inter = max(0.0, min(r1[2], r2[2]) - max(r1[0], r2[0]))
    if x_inter <= 0.0:
        return False
    y_inter = max(0.0, min(r1[3], r2[3]) - max(r1[1], r2[1]))
    min_h = max(1e-3, min(r1[3] - r1[1], r2[3] - r2[1]))
    y_overlap = min(1.0, y_inter / min_h)
    if y_overlap < 0.45:
        return False
    w1 = max(1e-3, r1[2] - r1[0])
    w2 = max(1e-3, r2[2] - r2[0])
    return 0.45 <= (w1 / w2) <= 2.2


def _extract_patch_features(
    gray_img: np.ndarray,
    rect: tuple[float, float, float, float],
    *,
    pad_px: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute stroke edge mask and high-pass zero-mean luma patch inside normalized rect."""
    h, w = gray_img.shape[:2]
    nx1, ny1, nx2, ny2 = rect
    x1 = max(0, min(w - 1, int(math.floor(nx1 * w)) - pad_px))
    y1 = max(0, min(h - 1, int(math.floor(ny1 * h)) - pad_px))
    x2 = max(x1 + 1, min(w, int(math.ceil(nx2 * w)) + pad_px))
    y2 = max(y1 + 1, min(h, int(math.ceil(ny2 * h)) + pad_px))

    crop = gray_img[y1:y2, x1:x2]
    interp = (
        cv2.INTER_LINEAR
        if crop.shape[1] < _SIG_W or crop.shape[0] < _SIG_H
        else cv2.INTER_AREA
    )
    small = cv2.resize(crop, (_SIG_W, _SIG_H), interpolation=interp).astype(np.float32)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    local_mean = cv2.GaussianBlur(small, (5, 5), 0)
    bright_stroke = np.maximum(0.0, small - local_mean)
    sig_map = bright_stroke * 2.5 + grad_mag * 0.25

    max_val = float(sig_map.max())
    if max_val < 8.0:
        edge_mask = np.zeros((_SIG_H, _SIG_W), dtype=np.uint8)
    else:
        thresh = max(10.0, float(np.percentile(sig_map, 72)), 0.30 * max_val)
        edge_mask = (sig_map >= thresh).astype(np.uint8)

    luma = small - cv2.GaussianBlur(small, (7, 7), 0)
    luma -= float(luma.mean())
    luma_norm = float(np.linalg.norm(luma))
    if luma_norm > 1e-3:
        luma /= luma_norm
    else:
        luma.fill(0.0)

    return (edge_mask, luma)


def _compute_tight_signature(
    bgr_roi: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
) -> TightSignature:
    """Compute edge-stroke mask and normalized luma patch strictly inside the union text box."""
    if not boxes:
        return TightSignature(
            boxes=[],
            union_rect=(0.0, 0.0, 0.0, 0.0),
            edge_mask=np.zeros((_SIG_H, _SIG_W), dtype=np.uint8),
            luma_patch=np.zeros((_SIG_H, _SIG_W), dtype=np.float32),
            roi_gray=None,
        )
    union_rect = _merge_boxes_to_union_rect(boxes)
    if bgr_roi is None or bgr_roi.size == 0 or bgr_roi.ndim < 2:
        return TightSignature(
            boxes=list(boxes),
            union_rect=union_rect,
            edge_mask=np.zeros((_SIG_H, _SIG_W), dtype=np.uint8),
            luma_patch=np.zeros((_SIG_H, _SIG_W), dtype=np.float32),
            roi_gray=None,
        )

    if bgr_roi.ndim == 3 and bgr_roi.shape[2] >= 3:
        full_gray = cv2.cvtColor(bgr_roi[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        full_gray = bgr_roi if bgr_roi.ndim == 2 else bgr_roi[:, :, 0]

    if full_gray.shape[:2] == (_ROI_GRAY_H, _ROI_GRAY_W):
        roi_gray = full_gray.copy()
    else:
        interp = (
            cv2.INTER_LINEAR
            if full_gray.shape[1] < _ROI_GRAY_W or full_gray.shape[0] < _ROI_GRAY_H
            else cv2.INTER_AREA
        )
        roi_gray = cv2.resize(full_gray, (_ROI_GRAY_W, _ROI_GRAY_H), interpolation=interp)

    return TightSignature(
        boxes=list(boxes),
        union_rect=union_rect,
        edge_mask=np.zeros((_SIG_H, _SIG_W), dtype=np.uint8),
        luma_patch=np.zeros((_SIG_H, _SIG_W), dtype=np.float32),
        roi_gray=roi_gray,
    )


def _compare_tight_visual(
    sig_a: TightSignature,
    sig_b: TightSignature,
) -> tuple[float, float, bool, bool]:
    """Compare edge_mask IoU and luma_patch NCC at the best shared alignment shift on 64x16.

    When both signatures retain compact ROI grayscale thumbnails, extract both patches from the
    exact same shared ROI coordinate rectangle so stationary hardsubs remain pixel-aligned even
    when DBNet's predicted bounding box jitters by +/-10-15px on moving backgrounds.
    """
    if sig_a.roi_gray is not None and sig_b.roi_gray is not None:
        ra, rb = sig_a.union_rect, sig_b.union_rect
        shared_rect = (
            min(ra[0], rb[0]),
            min(ra[1], rb[1]),
            max(ra[2], rb[2]),
            max(ra[3], rb[3]),
        )
        ea_u8, la = _extract_patch_features(sig_a.roi_gray, shared_rect, pad_px=1)
        eb_u8, lb = _extract_patch_features(sig_b.roi_gray, shared_rect, pad_px=1)
        ea = ea_u8 > 0
        eb = eb_u8 > 0
    else:
        if sig_a.roi_gray is not None:
            ea_u8, la = _extract_patch_features(sig_a.roi_gray, sig_a.union_rect, pad_px=1)
            ea = ea_u8 > 0
        else:
            ea = sig_a.edge_mask > 0
            la = sig_a.luma_patch
        if sig_b.roi_gray is not None:
            eb_u8, lb = _extract_patch_features(sig_b.roi_gray, sig_b.union_rect, pad_px=1)
            eb = eb_u8 > 0
        else:
            eb = sig_b.edge_mask > 0
            lb = sig_b.luma_patch

    a_flat = (not bool(ea.any())) and float(np.linalg.norm(la)) <= 1e-3
    b_flat = (not bool(eb.any())) and float(np.linalg.norm(lb)) <= 1e-3
    if a_flat and b_flat:
        return (1.0, 1.0, True, True)
    if a_flat != b_flat:
        return (0.0, 0.0, a_flat, b_flat)

    best_score = -2.0
    best_edge_iou = 0.0
    best_luma_ncc = -1.0
    h, w = ea.shape

    for dy in (-1, 0, 1):
        ya0 = max(0, dy)
        ya1 = min(h, h + dy)
        yb0 = max(0, -dy)
        yb1 = min(h, h - dy)
        for dx in (-2, -1, 0, 1, 2):
            xa0 = max(0, dx)
            xa1 = min(w, w + dx)
            xb0 = max(0, -dx)
            xb1 = min(w, w - dx)

            sub_ea = ea[ya0:ya1, xa0:xa1]
            sub_eb = eb[yb0:yb1, xb0:xb1]
            union = int(np.count_nonzero(sub_ea | sub_eb))
            iou = (int(np.count_nonzero(sub_ea & sub_eb)) / float(union)) if union > 0 else 0.0

            sub_la = la[ya0:ya1, xa0:xa1]
            sub_lb = lb[yb0:yb1, xb0:xb1]
            denom = float(np.linalg.norm(sub_la) * np.linalg.norm(sub_lb))
            ncc = (float(np.sum(sub_la * sub_lb)) / denom) if denom > 1e-6 else 0.0
            ncc = max(-1.0, min(1.0, ncc))

            combined = iou + max(0.0, ncc)
            if combined > best_score:
                best_score = combined
                best_edge_iou = iou
                best_luma_ncc = ncc

    return (best_edge_iou, best_luma_ncc, False, False)


def _tight_signature_score(sig_a: TightSignature, sig_b: TightSignature) -> float:
    """Return a [0.0, 1.0] visual+geometric similarity score between two tight signatures."""
    x_iou, y_overlap = _rect_geometry_metrics(sig_a.union_rect, sig_b.union_rect)
    geom_sim = 0.5 * x_iou + 0.5 * y_overlap
    if y_overlap <= 0.0 or x_iou <= 0.0:
        return 0.0

    edge_iou, luma_ncc, a_flat, b_flat = _compare_tight_visual(sig_a, sig_b)
    if a_flat and b_flat:
        return geom_sim if _rects_similar(sig_a.union_rect, sig_b.union_rect) else 0.5 * geom_sim
    if a_flat != b_flat:
        return 0.0

    luma_sim = max(0.0, luma_ncc)
    visual_score = 0.55 * edge_iou + 0.45 * luma_sim
    if not _rects_similar(sig_a.union_rect, sig_b.union_rect):
        return visual_score * geom_sim
    return 0.20 * geom_sim + 0.80 * visual_score


def _tight_signatures_same_cue(sig_a: TightSignature, sig_b: TightSignature) -> bool:
    """Return True only when both tight box geometry AND inner text strokes match."""
    if not _rects_similar(sig_a.union_rect, sig_b.union_rect):
        return False
    edge_iou, luma_ncc, a_flat, b_flat = _compare_tight_visual(sig_a, sig_b)
    if a_flat and b_flat:
        return True
    if a_flat != b_flat:
        return False
    return (
        (edge_iou >= 0.45 and luma_ncc >= 0.55)
        or (edge_iou >= 0.55 and luma_ncc >= 0.30)
        or (luma_ncc >= 0.72 and edge_iou >= 0.30)
    )


def _compute_median_frame_ms(frame_pts_ms: list[int], fallback_fps: float = 25.0) -> int:
    deltas = [
        frame_pts_ms[i + 1] - frame_pts_ms[i]
        for i in range(len(frame_pts_ms) - 1)
        if frame_pts_ms[i + 1] > frame_pts_ms[i]
    ]
    if deltas:
        return max(1, int(round(float(np.median(deltas)))))
    return max(1, int(round(1000.0 / max(1.0, float(fallback_fps)))))


def _open_span(
    start_idx: int,
    curr_idx: int,
    curr_rel_ms: int,
    curr_bgr: np.ndarray,
    curr_sig: TightSignature,
    onset_frames: list[tuple[int, int, np.ndarray]],
    frame_pts_ms: list[int],
) -> _DetectedSpan:
    span = _DetectedSpan(
        start_idx=start_idx,
        end_idx=curr_idx,
        start_ms=frame_pts_ms[start_idx],
        end_ms=curr_rel_ms,
        union_rect=curr_sig.union_rect,
        last_sig=curr_sig,
    )
    for f_idx, f_rel_ms, f_bgr in onset_frames:
        span.add_sample(f_idx, f_rel_ms, f_bgr)
    span.add_sample(curr_idx, curr_rel_ms, curr_bgr)
    return span


def detect_subtitle_spans(
    frames: Iterable[FrameSlice],
    fps: float,
    start_pts_ms: int,
    ocr_engine: OcrEngine,
    config: ExtractConfig,
    *,
    scan_progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    frame_h: int | None = None,
) -> tuple[list[_DetectedSpan], list[int]]:
    """Stage 1: Single-pass streaming 4D Det Mobile + stroke-persistence rescue + boundary refinement."""
    safe_fps = max(1.0, float(fps))
    if config.coarse_step == 1:
        sample_step = 1
    elif config.coarse_step > 2:
        sample_step = int(config.coarse_step)
    elif safe_fps <= 30.5:
        sample_step = 2
    else:
        sample_step = max(2, int(round(safe_fps / 12.5)))

    det_batch_size = max(1, int(getattr(ocr_engine, "det_batch_size", _DET_BATCH_SIZE)))
    rescue_fn = getattr(ocr_engine, "detect_rescue_batch", None)
    uses_default_rescue = (
        type(ocr_engine).detect_rescue_batch is OcrEngine.detect_rescue_batch
        if hasattr(type(ocr_engine), "detect_rescue_batch")
        else False
    )
    is_injected_double = bool(
        getattr(ocr_engine, "_injected_callable", False)
        or getattr(ocr_engine, "_injected_det_callable", False)
    )
    can_rescue = callable(rescue_fn) and not (uses_default_rescue and is_injected_double)

    spans: list[_DetectedSpan] = []
    frame_pts_ms: list[int] = []
    frame_buf: dict[int, tuple[int, np.ndarray]] = {}
    batch_coarse_idxs: list[int] = []

    active: _DetectedSpan | None = None
    prev_coarse_idx: int | None = None
    last_queued_coarse_idx = -1
    prev_empty_mask: np.ndarray | None = None
    active_was_rescued = False

    last_progress_ts = 0.0
    last_emitted_idx = -1
    last_frame_index = -1
    last_raw_pts_ms = 0

    def detect_mid_frames(mid_rois: list[np.ndarray], *, prefer_rescue: bool) -> list[list[tuple[float, float, float, float]]]:
        if prefer_rescue and can_rescue and rescue_fn is not None:
            return rescue_fn(mid_rois)
        return ocr_engine.detect_grid_batch(mid_rois)

    def process_batch() -> None:
        nonlocal active, prev_coarse_idx, prev_empty_mask, active_was_rescued
        if not batch_coarse_idxs:
            return

        rois = [frame_buf[idx][1] for idx in batch_coarse_idxs]
        batch_boxes = list(ocr_engine.detect_grid_batch(rois))
        rescued_positions: set[int] = set()

        if can_rescue and rescue_fn is not None:
            rescue_candidates: list[int] = []
            for pos, boxes in enumerate(batch_boxes):
                if boxes:
                    prev_empty_mask = None
                    continue
                roi = rois[pos]
                if roi is None or roi.size == 0:
                    prev_empty_mask = None
                    continue
                mask = build_stroke_mask(roi, config, frame_h=frame_h)
                fg_ratio = float(np.count_nonzero(mask)) / float(max(1, mask.size))
                if fg_ratio >= _GAP_RESCUE_FG_RATIO_MIN:
                    if (
                        prev_empty_mask is not None
                        and prev_empty_mask.shape == mask.shape
                        and mask_iou(prev_empty_mask, mask) >= _GAP_RESCUE_STROKE_IOU_MIN
                    ):
                        rescue_candidates.append(pos)
                        if pos > 0 and not batch_boxes[pos - 1]:
                            rescue_candidates.append(pos - 1)
                    prev_empty_mask = mask
                else:
                    prev_empty_mask = None

            if rescue_candidates:
                unique_pos = sorted(set(rescue_candidates))
                rescue_results = rescue_fn([rois[p] for p in unique_pos])
                for p, r_boxes in zip(unique_pos, rescue_results):
                    if r_boxes:
                        batch_boxes[p] = r_boxes
                        rescued_positions.add(p)

        for pos, (curr_idx, boxes) in enumerate(zip(batch_coarse_idxs, batch_boxes)):
            curr_rel_ms, curr_bgr = frame_buf[curr_idx]
            curr_sig = _compute_tight_signature(curr_bgr, boxes) if boxes else None
            curr_rescued = pos in rescued_positions
            prev_idx = prev_coarse_idx

            if active is None:
                if curr_sig is not None:
                    start_idx = curr_idx
                    onset_sig = curr_sig
                    onset_frames_rev: list[tuple[int, int, np.ndarray]] = []
                    if prev_idx is not None and curr_idx - prev_idx > 1:
                        mid_idxs = list(range(prev_idx + 1, curr_idx))
                        mid_boxes_list = detect_mid_frames(
                            [frame_buf[i][1] for i in mid_idxs],
                            prefer_rescue=curr_rescued,
                        )
                        for i, m_boxes in reversed(list(zip(mid_idxs, mid_boxes_list))):
                            if not m_boxes:
                                break
                            m_rel_ms, m_bgr = frame_buf[i]
                            m_sig = _compute_tight_signature(m_bgr, m_boxes)
                            same_visual = _tight_signatures_same_cue(m_sig, onset_sig)
                            if same_visual or _boundary_rects_compatible(
                                m_sig.union_rect, onset_sig.union_rect
                            ):
                                start_idx = i
                                if same_visual:
                                    onset_sig = m_sig
                                onset_frames_rev.append((i, m_rel_ms, m_bgr))
                            else:
                                break
                    onset_frames_rev.reverse()
                    active = _open_span(
                        start_idx,
                        curr_idx,
                        curr_rel_ms,
                        curr_bgr,
                        curr_sig,
                        onset_frames_rev,
                        frame_pts_ms,
                    )
                    active_was_rescued = curr_rescued
            else:
                if curr_sig is None:
                    if prev_idx is not None and curr_idx - prev_idx > 1:
                        mid_idxs = list(range(prev_idx + 1, curr_idx))
                        mid_boxes_list = detect_mid_frames(
                            [frame_buf[i][1] for i in mid_idxs],
                            prefer_rescue=active_was_rescued,
                        )
                        for i, m_boxes in zip(mid_idxs, mid_boxes_list):
                            if not m_boxes:
                                break
                            m_rel_ms, m_bgr = frame_buf[i]
                            m_sig = _compute_tight_signature(m_bgr, m_boxes)
                            same_visual = (
                                active.last_sig is None
                                or _tight_signatures_same_cue(active.last_sig, m_sig)
                            )
                            if same_visual or (
                                active.last_sig is not None
                                and _boundary_rects_compatible(
                                    active.last_sig.union_rect, m_sig.union_rect
                                )
                            ):
                                active.end_idx = i
                                active.end_ms = m_rel_ms
                                if same_visual:
                                    active.last_sig = m_sig
                                active.add_sample(i, m_rel_ms, m_bgr)
                            else:
                                break
                    spans.append(active)
                    active = None
                    active_was_rescued = False
                elif active.last_sig is None or _tight_signatures_same_cue(
                    active.last_sig, curr_sig
                ):
                    active.end_idx = curr_idx
                    active.end_ms = curr_rel_ms
                    active.last_sig = curr_sig
                    if curr_rescued:
                        active_was_rescued = True
                    alpha = 0.35
                    r_prev = active.union_rect
                    u_rect = curr_sig.union_rect
                    active.union_rect = (
                        (1.0 - alpha) * r_prev[0] + alpha * u_rect[0],
                        (1.0 - alpha) * r_prev[1] + alpha * u_rect[1],
                        (1.0 - alpha) * r_prev[2] + alpha * u_rect[2],
                        (1.0 - alpha) * r_prev[3] + alpha * u_rect[3],
                    )
                    active.add_sample(curr_idx, curr_rel_ms, curr_bgr)
                else:
                    sig_a = active.last_sig
                    sig_b = curr_sig
                    b_start_idx = curr_idx
                    b_onset_frames: list[tuple[int, int, np.ndarray]] = []

                    if prev_idx is not None and curr_idx - prev_idx > 1:
                        mid_idxs = list(range(prev_idx + 1, curr_idx))
                        mid_boxes_list = detect_mid_frames(
                            [frame_buf[i][1] for i in mid_idxs],
                            prefer_rescue=(active_was_rescued or curr_rescued),
                        )
                        classified: list[tuple[int, str, TightSignature | None]] = []
                        for i, m_boxes in zip(mid_idxs, mid_boxes_list):
                            if not m_boxes:
                                classified.append((i, "EMPTY", None))
                                continue
                            m_sig = _compute_tight_signature(frame_buf[i][1], m_boxes)
                            score_a = _tight_signature_score(m_sig, sig_a)
                            score_b = _tight_signature_score(m_sig, sig_b)
                            if max(score_a, score_b) < 0.25:
                                classified.append((i, "EMPTY", None))
                            else:
                                label = "A" if score_a >= score_b else "B"
                                classified.append((i, label, m_sig))

                        a_end_pos = 0
                        for pos_c, (i, label, m_sig) in enumerate(classified):
                            if label != "A":
                                break
                            m_rel_ms, m_bgr = frame_buf[i]
                            active.end_idx = i
                            active.end_ms = m_rel_ms
                            active.last_sig = m_sig
                            active.add_sample(i, m_rel_ms, m_bgr)
                            a_end_pos = pos_c + 1

                        b_onset_rev: list[tuple[int, int, np.ndarray]] = []
                        for pos_c in range(len(classified) - 1, a_end_pos - 1, -1):
                            i, label, _m_sig = classified[pos_c]
                            if label != "B":
                                break
                            m_rel_ms, m_bgr = frame_buf[i]
                            b_start_idx = i
                            b_onset_rev.append((i, m_rel_ms, m_bgr))
                        b_onset_rev.reverse()
                        b_onset_frames = b_onset_rev

                    spans.append(active)
                    active = _open_span(
                        b_start_idx,
                        curr_idx,
                        curr_rel_ms,
                        curr_bgr,
                        curr_sig,
                        b_onset_frames,
                        frame_pts_ms,
                    )
                    active_was_rescued = curr_rescued

            prev_coarse_idx = curr_idx

        batch_coarse_idxs.clear()
        if prev_coarse_idx is not None:
            stale = [k for k in frame_buf if k < prev_coarse_idx]
            for k in stale:
                del frame_buf[k]

    for frame_slice in frames:
        if cancel_check is not None and cancel_check():
            raise ExtractionCancelled("Deep subtitle scan cancelled")

        idx = len(frame_pts_ms)
        rel_ms = max(0, frame_slice.pts_ms - start_pts_ms)
        frame_pts_ms.append(rel_ms)
        frame_buf[idx] = (rel_ms, frame_slice.bgr_roi)
        last_frame_index = frame_slice.frame_index
        last_raw_pts_ms = frame_slice.pts_ms

        if scan_progress_cb is not None:
            now = time.monotonic()
            if idx < _PROGRESS_UNTHROTTLED_FRAMES or (now - last_progress_ts) >= _PROGRESS_INTERVAL_SEC:
                scan_progress_cb(frame_slice.frame_index, frame_slice.pts_ms)
                last_progress_ts = now
                last_emitted_idx = idx

        if idx % sample_step == 0:
            batch_coarse_idxs.append(idx)
            last_queued_coarse_idx = idx
            if len(batch_coarse_idxs) >= det_batch_size:
                process_batch()

    if cancel_check is not None and cancel_check():
        raise ExtractionCancelled("Deep subtitle scan cancelled")

    if frame_pts_ms:
        last_idx = len(frame_pts_ms) - 1
        if scan_progress_cb is not None and last_emitted_idx != last_idx:
            scan_progress_cb(last_frame_index, last_raw_pts_ms)
        if last_idx > last_queued_coarse_idx:
            batch_coarse_idxs.append(last_idx)

    process_batch()
    frame_buf.clear()

    if active is not None:
        spans.append(active)

    if not frame_pts_ms:
        return ([], [])

    median_frame_ms = _compute_median_frame_ms(frame_pts_ms, safe_fps)
    total_frames = len(frame_pts_ms)
    trim_end_ms = max(0, int(config.trim_end_ms)) if config.trim_end_ms is not None else None
    for sp in spans:
        sp.start_ms = frame_pts_ms[sp.start_idx]
        if sp.end_idx + 1 < total_frames:
            sp.end_ms = max(sp.start_ms + 1, frame_pts_ms[sp.end_idx + 1])
        else:
            sp.end_ms = max(sp.start_ms + 1, frame_pts_ms[sp.end_idx] + median_frame_ms)
        if trim_end_ms is not None:
            sp.end_ms = min(sp.end_ms, trim_end_ms)
        sp.last_sig = None

    neighbor_gap = max(config.merge_gap_ms, config.flash_bridge_max_ms)
    eligible: list[_DetectedSpan] = []
    for idx, sp in enumerate(spans):
        dur = sp.end_ms - sp.start_ms
        if not sp.samples or dur <= 0:
            continue
        if dur >= config.min_duration_ms:
            eligible.append(sp)
            continue
        near_prev = idx > 0 and (sp.start_ms - spans[idx - 1].end_ms) <= neighbor_gap
        near_next = idx + 1 < len(spans) and (spans[idx + 1].start_ms - sp.end_ms) <= neighbor_gap
        if near_prev or near_next:
            eligible.append(sp)

    return (eligible, frame_pts_ms)
