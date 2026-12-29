"""2-Stage Deep Learning hardsub extractor facade (Stage 1 span detection + Stage 2 voting)."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from muzhen.core.models import ExtractConfig, OcrSegment
from muzhen.core.ocr_engine import OcrEngine
from muzhen.core.span_detector import (
    TightSignature,
    _CompressedSample,
    _DetectedSpan,
    _compute_tight_signature,
    _extract_patch_features,
    _tight_signatures_same_cue,
    detect_subtitle_spans,
)
from muzhen.core.span_voter import (
    _FrameVote,
    _VoteCluster,
    _choose_majority_vote,
    _find_sandwich_noise,
    _is_strict_same_cue,
    recognize_spans_with_voting,
)
from muzhen.core.video_reader import FrameSlice

__all__ = [
    "TightSignature",
    "_CompressedSample",
    "_DetectedSpan",
    "_FrameVote",
    "_VoteCluster",
    "_choose_majority_vote",
    "_compute_tight_signature",
    "_extract_patch_features",
    "_find_sandwich_noise",
    "_is_strict_same_cue",
    "_tight_signatures_same_cue",
    "detect_subtitle_spans",
    "extract_subtitles_deep",
    "recognize_spans_with_voting",
]


def extract_subtitles_deep(
    frames: Iterable[FrameSlice],
    fps: float,
    start_pts_ms: int,
    ocr_engine: OcrEngine,
    config: ExtractConfig,
    *,
    scan_progress_cb: Callable[[int, int], None] | None = None,
    ocr_progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    frame_h: int | None = None,
) -> list[OcrSegment]:
    """Convenience wrapper executing Stage 1 detection followed by Stage 2 Majority Voting."""
    spans, frame_pts_ms = detect_subtitle_spans(
        frames,
        fps,
        start_pts_ms,
        ocr_engine,
        config,
        scan_progress_cb=scan_progress_cb,
        cancel_check=cancel_check,
        frame_h=frame_h,
    )
    return recognize_spans_with_voting(
        spans,
        frame_pts_ms,
        ocr_engine,
        config,
        ocr_progress_cb=ocr_progress_cb,
        cancel_check=cancel_check,
    )
