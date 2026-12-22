"""Core data models, ROI presets, settings, and extraction pipeline."""

from muzhen.core.deep_extractor import extract_subtitles_deep
from muzhen.core.fs_utils import write_bytes_atomic, write_text_atomic
from muzhen.core.models import (
    ExtractConfig,
    ExtractionCancelled,
    ExtractResult,
    FrameTestResult,
    OcrSegment,
    RawSegment,
    RoiRect,
    SubtitleEvent,
)
from muzhen.core.ocr_engine import OcrEngine
from muzhen.core.pipeline import ExtractionPipeline
from muzhen.core.postprocess import (
    find_confusable_ascii_in_cjk,
    find_suspicious_chars,
    format_flag_reason,
    normalize_cjk_text,
    postprocess_segments,
    text_similarity,
)
from muzhen.core.presets import PresetStore, RoiPreset
from muzhen.core.settings import AppSettings, AppSettingsStore
from muzhen.core.subtitle_mask import (
    build_stroke_mask,
    frame_sharpness,
    mask_fg_ratio,
    mask_iou,
)
from muzhen.core.video_reader import FrameSlice, VideoMetadata, VideoReader

__all__ = [
    "AppSettings",
    "AppSettingsStore",
    "ExtractConfig",
    "ExtractResult",
    "ExtractionCancelled",
    "ExtractionPipeline",
    "FrameSlice",
    "FrameTestResult",
    "OcrEngine",
    "OcrSegment",
    "PresetStore",
    "RawSegment",
    "RoiPreset",
    "RoiRect",
    "SubtitleEvent",
    "VideoMetadata",
    "VideoReader",
    "build_stroke_mask",
    "extract_subtitles_deep",
    "find_confusable_ascii_in_cjk",
    "find_suspicious_chars",
    "format_flag_reason",
    "frame_sharpness",
    "mask_fg_ratio",
    "mask_iou",
    "normalize_cjk_text",
    "postprocess_segments",
    "text_similarity",
    "write_bytes_atomic",
    "write_text_atomic",
]
