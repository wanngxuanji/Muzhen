"""Stage 2 adaptive probing, binary-search span splitting, and weighted consensus voting."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
import difflib
import re

import cv2
import numpy as np

from muzhen.core.models import ExtractConfig, ExtractionCancelled, OcrSegment
from muzhen.core.ocr_engine import OcrEngine
from muzhen.core.postprocess import (
    _has_suspicious_noise,
    _strip_for_similarity,
    normalize_cjk_text,
    text_similarity,
)
from muzhen.core.span_detector import (
    _CompressedSample,
    _DetectedSpan,
    _compute_median_frame_ms,
)

__all__ = [
    "_FrameVote",
    "_VoteCluster",
    "_choose_majority_vote",
    "_find_sandwich_noise",
    "_is_strict_same_cue",
    "recognize_spans_with_voting",
]

_PROGRESS_INTERVAL_SEC = 0.08
_HANZI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_DIGIT_CHAR_RE = re.compile(r"[0-9\uff10-\uff19]")
_EDGE_NOISE_RE = re.compile(
    r"(?:^[#|/\\_^~`]{1,3}[\u4e00-\u9fff]|[\u4e00-\u9fff][#|/\\_^~`]{1,3}$)"
)
_EDGE_NOISE_PREFIX_RE = re.compile(r"^[#|/\\_^~`]{1,3}(?=[\u4e00-\u9fff])")
_EDGE_NOISE_SUFFIX_RE = re.compile(r"(?<=[\u4e00-\u9fff])[#|/\\_^~`]{1,3}$")
_LOW_CONF_ASCII_EDGE_RE = re.compile(
    r"(?:^[A-Za-z]{1,2}[\u4e00-\u9fff]|[\u4e00-\u9fff][A-Za-z]{1,2}$)"
)
_LOW_CONF_ASCII_EDGE_PREFIX_RE = re.compile(r"^[A-Za-z]{1,2}(?=[\u4e00-\u9fff])")
_LOW_CONF_ASCII_EDGE_SUFFIX_RE = re.compile(r"(?<=[\u4e00-\u9fff])[A-Za-z]{1,2}$")


@dataclass(slots=True)
class _FrameVote:
    pts_ms: int
    text: str
    conf: float
    bgr: np.ndarray
    frame_idx: int = -1


@dataclass(slots=True)
class _VoteCluster:
    start_ms: int
    end_ms: int
    votes: list[_FrameVote] = field(default_factory=list)


def _decode_sample(sample: _CompressedSample) -> np.ndarray | None:
    arr = np.frombuffer(sample.jpeg_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _has_edge_noise(text: str) -> bool:
    return bool(_EDGE_NOISE_RE.search(text))


def _strip_edge_noise(text: str) -> str:
    stripped = _EDGE_NOISE_PREFIX_RE.sub("", text)
    stripped = _EDGE_NOISE_SUFFIX_RE.sub("", stripped)
    return stripped


def _has_low_conf_ascii_edge_noise(
    text: str, conf: float, conf_threshold: float = 0.85
) -> bool:
    """True only when confidence is below threshold and stray ASCII letters touch Hanzi at edges."""
    return conf < conf_threshold and bool(_LOW_CONF_ASCII_EDGE_RE.search(text))


def _strip_low_conf_ascii_edge_noise(text: str) -> str:
    stripped = _LOW_CONF_ASCII_EDGE_PREFIX_RE.sub("", text)
    stripped = _LOW_CONF_ASCII_EDGE_SUFFIX_RE.sub("", stripped)
    return stripped


def _is_clean_truncation_pair(a: str, b: str) -> bool:
    """True when two clean cues form a strict prefix/suffix truncation pair (not identical)."""
    if (
        _has_edge_noise(a)
        or _has_edge_noise(b)
        or _has_suspicious_noise(a)
        or _has_suspicious_noise(b)
    ):
        return False
    sa = _strip_for_similarity(a)
    sb = _strip_for_similarity(b)
    if not sa or not sb or sa == sb:
        return False
    short, long_ = (sa, sb) if len(sa) < len(sb) else (sb, sa)
    diff = len(long_) - len(short)
    if len(short) < 4 or not (1 <= diff <= 2):
        return False
    return long_.startswith(short) or long_.endswith(short)


def _is_strict_same_cue(
    a: str,
    b: str,
    conf_a: float = 1.0,
    conf_b: float = 1.0,
) -> bool:
    """Strict cue equivalence that protects 1-char minimal pairs and short distinct lines."""
    if a == b:
        return True
    if text_similarity(a, b) == 1.0:
        return True

    ca = _strip_edge_noise(a)
    cb = _strip_edge_noise(b)
    sca = _strip_for_similarity(ca)
    scb = _strip_for_similarity(cb)
    if not sca or not scb:
        return False
    if sca == scb:
        return True

    both_clean = not (
        _has_edge_noise(a)
        or _has_edge_noise(b)
        or _has_suspicious_noise(a)
        or _has_suspicious_noise(b)
    )

    short, long_ = (sca, scb) if len(sca) <= len(scb) else (scb, sca)
    diff_len = len(long_) - len(short)
    if len(short) >= 4 and 1 <= diff_len <= 2:
        if long_.startswith(short) or long_.endswith(short):
            if diff_len == 2 and both_clean and min(conf_a, conf_b) >= 0.93:
                return False
            return True

    is_same_len_one_char_sub = (
        len(sca) == len(scb) and sum(1 for x, y in zip(sca, scb) if x != y) == 1
    )
    if is_same_len_one_char_sub and len(sca) >= 4:
        diff_idx = next(i for i, (x, y) in enumerate(zip(sca, scb)) if x != y)
        ch_a, ch_b = sca[diff_idx], scb[diff_idx]
        both_hanzi = bool(_HANZI_RE.match(ch_a) and _HANZI_RE.match(ch_b))
        both_digits = bool(_DIGIT_CHAR_RE.match(ch_a) and _DIGIT_CHAR_RE.match(ch_b))
        min_conf = min(conf_a, conf_b)
        if len(sca) < 10:
            if both_digits:
                return False
            if both_clean and min_conf >= 0.85:
                return False
            return True
        if both_digits and both_clean and min_conf >= 0.85:
            return False
        if (both_hanzi or both_digits) and both_clean and min_conf >= 0.90:
            return False

    if min(len(sca), len(scb)) >= 10:
        return text_similarity(ca, cb) >= 0.88

    return False


def _score_vote_candidates(
    votes: list[_FrameVote],
    conf_threshold: float = 0.85,
) -> tuple[
    Counter[str],
    dict[str, list[float]],
    dict[str, _FrameVote],
    dict[str, float],
    Counter[str],
]:
    """Tally votes with symbol & low-conf ASCII edge-noise weight pooling onto clean candidates."""
    counts: Counter[str] = Counter()
    confs: dict[str, list[float]] = defaultdict(list)
    best_vote_for_text: dict[str, _FrameVote] = {}

    for v in votes:
        counts[v.text] += 1
        confs[v.text].append(v.conf)
        prev = best_vote_for_text.get(v.text)
        if prev is None or v.conf > prev.conf:
            best_vote_for_text[v.text] = v

    pooled_bonus: dict[str, float] = defaultdict(float)
    pooled_counts: Counter[str] = Counter(counts)
    for txt, cnt in counts.items():
        stripped = ""
        if _has_edge_noise(txt):
            stripped = _strip_edge_noise(txt)
        elif _has_low_conf_ascii_edge_noise(txt, max(confs[txt]), conf_threshold):
            stripped = _strip_low_conf_ascii_edge_noise(txt)
        else:
            continue
        if (
            stripped
            and stripped != txt
            and stripped in counts
            and not _has_edge_noise(stripped)
            and not _has_low_conf_ascii_edge_noise(stripped, max(confs[stripped]), conf_threshold)
        ):
            pooled_bonus[stripped] += 0.85 * sum(confs[txt])
            pooled_counts[stripped] += cnt

    return (counts, confs, best_vote_for_text, pooled_bonus, pooled_counts)


def _rank_candidate_key(
    txt: str,
    confs: dict[str, list[float]],
    pooled_bonus: dict[str, float],
    pooled_counts: Counter[str],
    conf_threshold: float = 0.85,
) -> tuple[float, int, int, float, int]:
    max_c = max(confs[txt])
    is_edge_noisy = _has_edge_noise(txt) or _has_low_conf_ascii_edge_noise(
        txt, max_c, conf_threshold
    )
    total_w = (sum(confs[txt]) + pooled_bonus[txt]) * (0.72 if is_edge_noisy else 1.0)
    clean_bonus = 0 if (is_edge_noisy or _has_suspicious_noise(txt)) else 1
    avg_c = sum(confs[txt]) / len(confs[txt])
    return (round(total_w, 4), clean_bonus, pooled_counts[txt], round(avg_c, 3), len(txt))


def _group_representative_vote(
    votes: list[_FrameVote],
    conf_threshold: float = 0.85,
) -> _FrameVote:
    """Select the cleanest majority representative vote of a group without running OCR retries."""
    counts, confs, best_vote_for_text, pooled_bonus, pooled_counts = _score_vote_candidates(
        votes, conf_threshold
    )
    winner = max(
        counts.keys(),
        key=lambda t: _rank_candidate_key(
            t, confs, pooled_bonus, pooled_counts, conf_threshold
        ),
    )
    return best_vote_for_text[winner]


def _char_level_consensus(
    votes: list[_FrameVote],
    conf_threshold: float = 0.85,
) -> tuple[str, _FrameVote] | None:
    """Reconstruct character-level consensus via SequenceMatcher alignment when no candidate repeats."""
    clean_votes = [
        v
        for v in votes
        if not _has_edge_noise(v.text)
        and not _has_suspicious_noise(v.text)
        and not _has_low_conf_ascii_edge_noise(v.text, v.conf, conf_threshold)
    ]
    pivot_pool = clean_votes if clean_votes else votes
    pivot_vote = max(pivot_pool, key=lambda v: (v.conf, len(v.text)))
    pivot = pivot_vote.text
    if not pivot:
        return None

    n_chars = len(pivot)
    pos_char_weights: list[dict[str, float]] = [defaultdict(float) for _ in range(n_chars)]
    ins_weights: list[dict[str, float]] = [defaultdict(float) for _ in range(n_chars + 1)]
    total_weight = 0.0

    for v in votes:
        is_noisy = (
            _has_edge_noise(v.text)
            or _has_suspicious_noise(v.text)
            or _has_low_conf_ascii_edge_noise(v.text, v.conf, conf_threshold)
        )
        w = max(0.05, float(v.conf)) * (0.72 if is_noisy else 1.0)
        total_weight += w
        sm = difflib.SequenceMatcher(None, pivot, v.text, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    pos_char_weights[i1 + k][pivot[i1 + k]] += w
            elif tag == "replace":
                len_p = i2 - i1
                len_v = j2 - j1
                m = min(len_p, len_v)
                for k in range(m):
                    pos_char_weights[i1 + k][v.text[j1 + k]] += w
                if len_p > m:
                    for k in range(m, len_p):
                        pos_char_weights[i1 + k][""] += w
                elif len_v > m:
                    ins_weights[i2][v.text[j1 + m : j2]] += w
            elif tag == "delete":
                for i in range(i1, i2):
                    pos_char_weights[i][""] += w
            elif tag == "insert":
                ins_weights[i1][v.text[j1:j2]] += w

    if total_weight <= 0.0:
        return None

    out_chars: list[str] = []
    for g in range(n_chars + 1):
        if ins_weights[g]:
            best_ins, best_ins_w = max(ins_weights[g].items(), key=lambda kv: kv[1])
            if best_ins and best_ins_w >= 0.60 * total_weight:
                out_chars.append(best_ins)

        if g < n_chars:
            orig_ch = pivot[g]
            if pos_char_weights[g]:
                best_ch, best_w = max(pos_char_weights[g].items(), key=lambda kv: kv[1])
                if best_ch != orig_ch and best_w >= 0.60 * total_weight:
                    if best_ch:
                        out_chars.append(best_ch)
                else:
                    out_chars.append(orig_ch)
            else:
                out_chars.append(orig_ch)

    reconstructed = normalize_cjk_text("".join(out_chars))
    if not reconstructed:
        return None
    return (reconstructed, pivot_vote)


def _choose_majority_vote(
    votes: list[_FrameVote],
    ocr_engine: OcrEngine,
    config: ExtractConfig,
) -> tuple[str, float, np.ndarray]:
    counts, confs, best_vote_for_text, pooled_bonus, pooled_counts = _score_vote_candidates(
        votes, config.conf_threshold
    )

    winner = max(
        counts.keys(),
        key=lambda t: _rank_candidate_key(
            t, confs, pooled_bonus, pooled_counts, config.conf_threshold
        ),
    )
    win_vote = best_vote_for_text[winner]

    if len(votes) >= 3 and max(pooled_counts.values()) < 2:
        cons = _char_level_consensus(votes, config.conf_threshold)
        if cons is not None:
            cons_text, pivot_vote = cons
            if cons_text and cons_text != winner:
                winner = cons_text
                win_vote = best_vote_for_text.get(winner, pivot_vote)

    best_fuller: tuple[tuple[float, int, int], str] | None = None
    for cand, cnt in counts.items():
        if (
            cand == winner
            or _has_edge_noise(cand)
            or _has_suspicious_noise(cand)
            or _has_low_conf_ascii_edge_noise(cand, max(confs[cand]), config.conf_threshold)
        ):
            continue
        if len(cand) > len(winner) and (cand.startswith(winner) or cand.endswith(winner)):
            added = cand[: len(cand) - len(winner)] if cand.endswith(winner) else cand[len(winner) :]
            if 1 <= len(added) <= 2 and all(_HANZI_RE.match(ch) for ch in added):
                max_c = max(confs[cand])
                if max_c >= 0.92 or (max_c >= 0.90 and cnt >= max(1, pooled_counts.get(winner, 1) // 2)):
                    cand_key = (max_c, cnt, len(cand))
                    if best_fuller is None or cand_key > best_fuller[0]:
                        best_fuller = (cand_key, cand)
    if best_fuller is not None:
        winner = best_fuller[1]
        win_vote = best_vote_for_text[winner]

    win_conf, win_bgr = win_vote.conf, win_vote.bgr

    def _needs_retry(txt: str, conf: float) -> bool:
        return (
            conf < config.conf_threshold
            or _has_edge_noise(txt)
            or _has_suspicious_noise(txt)
            or _has_low_conf_ascii_edge_noise(txt, conf, config.conf_threshold)
        )

    if _needs_retry(winner, win_conf):
        retry_candidates: list[_FrameVote] = [win_vote]
        interior_pool = votes[1:-1] if len(votes) >= 3 else votes
        other_votes = sorted(
            [
                v
                for v in interior_pool
                if v.bgr is not win_bgr
                and not (v.frame_idx >= 0 and win_vote.frame_idx >= 0 and v.frame_idx == win_vote.frame_idx)
            ],
            key=lambda v: v.conf,
            reverse=True,
        )
        if not other_votes and interior_pool is not votes:
            other_votes = sorted(
                [
                    v
                    for v in votes
                    if v.bgr is not win_bgr
                    and not (
                        v.frame_idx >= 0 and win_vote.frame_idx >= 0 and v.frame_idx == win_vote.frame_idx
                    )
                ],
                key=lambda v: v.conf,
                reverse=True,
            )
        if other_votes:
            retry_candidates.append(other_votes[0])

        for rv in retry_candidates:
            retry_raw, retry_conf = ocr_engine.recognize_roi(rv.bgr, brightness_filter=True)
            retry_text = normalize_cjk_text(retry_raw)
            if retry_text and _HANZI_RE.search(retry_text):
                winner_low_conf_ascii = _has_low_conf_ascii_edge_noise(
                    winner, win_conf, config.conf_threshold
                )
                winner_noisy = (
                    _has_edge_noise(winner)
                    or _has_suspicious_noise(winner)
                    or winner_low_conf_ascii
                )
                retry_noisy = (
                    _has_edge_noise(retry_text)
                    or _has_suspicious_noise(retry_text)
                    or _has_low_conf_ascii_edge_noise(retry_text, retry_conf, config.conf_threshold)
                )
                clean_base = _strip_edge_noise(winner)
                if winner_low_conf_ascii:
                    clean_base = _strip_low_conf_ascii_edge_noise(clean_base)
                clean_base_len = len(clean_base) or len(winner)
                cleaned_edge = (
                    winner_noisy
                    and not retry_noisy
                    and retry_conf >= max(0.78, win_conf - 0.05)
                    and len(retry_text) >= max(1, int(0.70 * clean_base_len))
                )
                higher_conf = (
                    (not retry_noisy)
                    and (retry_conf >= win_conf + 0.05)
                    and (len(retry_text) >= max(1, int(0.70 * len(winner))))
                )
                if cleaned_edge or higher_conf:
                    winner = retry_text
                    win_conf = retry_conf
                    win_bgr = rv.bgr
            if not _needs_retry(winner, win_conf):
                break

    return (winner, win_conf, win_bgr)


def _find_sandwich_noise(evaluated: list[tuple[int, _FrameVote]]) -> set[int]:
    """Identify isolated middle noise votes sandwiched between two identical-cue votes."""
    absorbed: set[int] = set()
    for k in range(1, len(evaluated) - 1):
        if (k - 1) in absorbed:
            continue
        v_prev = evaluated[k - 1][1]
        v_curr = evaluated[k][1]
        v_next = evaluated[k + 1][1]
        if (
            _is_strict_same_cue(v_prev.text, v_next.text, v_prev.conf, v_next.conf)
            and not _is_strict_same_cue(v_prev.text, v_curr.text, v_prev.conf, v_curr.conf)
            and not _is_strict_same_cue(v_curr.text, v_next.text, v_curr.conf, v_next.conf)
        ):
            absorbed.add(k)
    return absorbed


def _sample_mean_luma(bgr: np.ndarray | None) -> float | None:
    if bgr is None or bgr.size == 0:
        return None
    if bgr.ndim == 3 and bgr.shape[2] >= 3:
        gray = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2GRAY)
        return float(gray.mean())
    return float(bgr.mean())


def _compact_highpass_luma(bgr: np.ndarray | None) -> tuple[np.ndarray, bool]:
    if bgr is None or bgr.size == 0 or bgr.ndim < 2:
        return (np.zeros((16, 64), dtype=np.float32), True)
    if bgr.ndim == 3 and bgr.shape[2] >= 3:
        gray = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        gray = bgr if bgr.ndim == 2 else bgr[:, :, 0]
    small = cv2.resize(gray, (64, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    luma = small - cv2.GaussianBlur(small, (7, 7), 0)
    luma -= float(luma.mean())
    norm = float(np.linalg.norm(luma))
    if norm < 25.0:
        return (np.zeros((16, 64), dtype=np.float32), True)
    return (luma / norm, False)


def _edge_samples_visually_consistent(
    n: int,
    initial_probes: list[int],
    get_bgr: Callable[[int], np.ndarray | None],
) -> bool:
    """Verify span start/end samples visually match the nearest initial interior probe."""
    if n < 6 or not initial_probes:
        return True
    first_probe = initial_probes[0]
    last_probe = initial_probes[-1]
    pairs: list[tuple[int, int]] = []
    if first_probe > 0:
        pairs.append((0, first_probe))
    if last_probe < n - 1:
        pairs.append((n - 1, last_probe))
    for edge_idx, ref_idx in pairs:
        edge_patch, edge_flat = _compact_highpass_luma(get_bgr(edge_idx))
        ref_patch, ref_flat = _compact_highpass_luma(get_bgr(ref_idx))
        if edge_flat and ref_flat:
            continue
        if edge_flat != ref_flat:
            return False
        ncc = float(np.sum(edge_patch * ref_patch))
        if ncc < 0.55:
            return False
    return True


def _has_clearer_unprobed_sample(
    n: int,
    initial_probes: list[int],
    get_bgr: Callable[[int], np.ndarray | None],
) -> bool:
    """Return True if all initial probes appear glare-obscured compared to an unprobed frame."""
    probed_set = set(initial_probes)
    probed_lumas = [
        val
        for i in initial_probes
        if (val := _sample_mean_luma(get_bgr(i))) is not None
    ]
    if not probed_lumas:
        return False
    min_probed_luma = min(probed_lumas)
    if min_probed_luma < 185.0:
        return False
    for i in range(n):
        if i in probed_set:
            continue
        cand_luma = _sample_mean_luma(get_bgr(i))
        if cand_luma is not None and (min_probed_luma - cand_luma) >= 35.0:
            return True
    return False


def _select_initial_probes(
    n: int,
    get_bgr: Callable[[int], np.ndarray | None],
) -> list[int]:
    """Pick interior-first probe indices, dodging glare/white-flash frames when n >= 8."""
    if n < 4:
        return list(range(n))

    raw_anchors = [
        max(1, round(0.18 * (n - 1))),
        (n - 1) // 2,
        min(n - 2, round(0.82 * (n - 1))),
    ]
    anchors = sorted(dict.fromkeys(raw_anchors))
    if n < 8:
        return anchors

    lumas: dict[int, float] = {}
    for i in range(n):
        val = _sample_mean_luma(get_bgr(i))
        if val is not None:
            lumas[i] = val
    if not lumas:
        return anchors

    median_luma = float(np.median(list(lumas.values())))
    chosen: list[int] = []
    chosen_set: set[int] = set()
    for a in anchors:
        window = [c for c in (a - 1, a, a + 1) if 1 <= c <= n - 2 and c not in chosen_set]
        if not window:
            window = [c for c in (a - 1, a, a + 1) if 1 <= c <= n - 2]
        if window:
            best_c = min(
                window,
                key=lambda c: (abs(lumas.get(c, median_luma) - median_luma), abs(c - a)),
            )
            if best_c not in chosen_set:
                chosen.append(best_c)
                chosen_set.add(best_c)
    return sorted(chosen) if chosen else anchors


def _pick_expansion_probes(n: int, already_evaluated: set[int], max_votes: int) -> list[int]:
    """Pick additional evenly spaced sample indices up to max_votes, preferring interior frames."""
    needed = max_votes - len(already_evaluated)
    if needed <= 0:
        return []

    evaluated = set(already_evaluated)
    picked: list[int] = []
    primary_pool = list(range(1, n - 1)) if n >= 5 else list(range(n))
    fallback_pool = [0, n - 1] if n >= 5 else []

    for pool in (primary_pool, fallback_pool):
        while len(picked) < needed:
            candidates = [idx for idx in pool if idx not in evaluated]
            if not candidates:
                break
            if not evaluated:
                best = candidates[len(candidates) // 2]
            else:
                best = max(
                    candidates,
                    key=lambda c: (min(abs(c - e) for e in evaluated), -abs(c - (n - 1) / 2.0)),
                )
            picked.append(best)
            evaluated.add(best)
    return picked


def recognize_spans_with_voting(
    eligible: list[_DetectedSpan],
    frame_pts_ms: list[int],
    ocr_engine: OcrEngine,
    config: ExtractConfig,
    *,
    ocr_progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> list[OcrSegment]:
    """Stage 2: Interior-first weighted consensus OCR with adaptive early-exit & binary-search split."""
    total_spans = len(eligible)
    if total_spans == 0:
        return []

    total_frames = len(frame_pts_ms)
    ocr_segments: list[OcrSegment] = []
    pending_cluster: _VoteCluster | None = None

    def _flush_cluster(cl: _VoteCluster | None) -> None:
        if cl is None or not cl.votes:
            return
        if cancel_check is not None and cancel_check():
            raise ExtractionCancelled("Deep OCR recognition cancelled")
        win_text, win_conf, win_bgr = _choose_majority_vote(cl.votes, ocr_engine, config)
        dur_cl = cl.end_ms - cl.start_ms
        stripped = _strip_for_similarity(win_text)
        keep = not (
            (len(cl.votes) == 1 and dur_cl < config.min_duration_ms and win_conf < config.conf_threshold)
            or (len(cl.votes) <= 2 and len(stripped) <= 2 and win_conf < 0.72)
        )
        if keep:
            thumb_png = ocr_engine.encode_thumbnail_png(win_bgr)
            ocr_segments.append(
                OcrSegment(
                    start_ms=cl.start_ms,
                    end_ms=max(cl.start_ms + 1, cl.end_ms),
                    text=win_text,
                    confidence=win_conf,
                    thumbnail_png=thumb_png,
                )
            )
        cl.votes.clear()

    for sp_idx, span in enumerate(eligible):
        if cancel_check is not None and cancel_check():
            raise ExtractionCancelled("Deep OCR recognition cancelled")

        if (
            pending_cluster is not None
            and (span.start_ms - pending_cluster.end_ms) > config.flash_bridge_max_ms
        ):
            _flush_cluster(pending_cluster)
            pending_cluster = None

        samples = span.samples
        n = len(samples)
        dur = max(0, span.end_ms - span.start_ms)

        decoded_cache: dict[int, np.ndarray | None] = {}
        eval_cache: dict[int, _FrameVote | None] = {}

        def get_bgr(sample_idx: int) -> np.ndarray | None:
            if sample_idx not in decoded_cache:
                decoded_cache[sample_idx] = _decode_sample(samples[sample_idx])
            return decoded_cache[sample_idx]

        def eval_sample(sample_idx: int) -> _FrameVote | None:
            if sample_idx in eval_cache:
                return eval_cache[sample_idx]
            if cancel_check is not None and cancel_check():
                raise ExtractionCancelled("Deep OCR recognition cancelled")
            bgr = get_bgr(sample_idx)
            if bgr is None:
                eval_cache[sample_idx] = None
                return None
            raw_text, conf = ocr_engine.recognize_roi(bgr)
            norm = normalize_cjk_text(raw_text)
            if norm:
                s = samples[sample_idx]
                vote = _FrameVote(
                    pts_ms=s.pts_ms,
                    text=norm,
                    conf=conf,
                    bgr=bgr,
                    frame_idx=s.frame_idx,
                )
                eval_cache[sample_idx] = vote
                return vote
            eval_cache[sample_idx] = None
            return None

        if n > 0:
            initial_probes = _select_initial_probes(n, get_bgr)
            for idx in initial_probes:
                eval_sample(idx)

            init_votes = [eval_cache[i] for i in initial_probes if eval_cache.get(i) is not None]
            edges_consistent = (
                _edge_samples_visually_consistent(n, initial_probes, get_bgr)
                if (n >= 4 and len(init_votes) == len(initial_probes) and len(initial_probes) >= 3)
                else True
            )
            clean_early_exit = (
                n >= 4
                and len(initial_probes) >= 3
                and len(init_votes) == len(initial_probes)
                and len({v.text for v in init_votes}) == 1
                and min(v.conf for v in init_votes) >= 0.93
                and dur <= 2800
                and not _has_edge_noise(init_votes[0].text)
                and not _has_suspicious_noise(init_votes[0].text)
                and not _has_low_conf_ascii_edge_noise(
                    init_votes[0].text, min(v.conf for v in init_votes), config.conf_threshold
                )
                and edges_consistent
            )
            empty_early_exit = (
                n >= 4
                and len(initial_probes) >= 2
                and len(init_votes) == 0
                and dur <= 1200
                and not _has_clearer_unprobed_sample(n, initial_probes, get_bgr)
            )

            if n >= 4 and not clean_early_exit and not empty_early_exit:
                max_votes = min(n, max(5, min(9, int(dur // 700) + 2)))
                if not edges_consistent:
                    for edge_idx in (0, n - 1):
                        if edge_idx not in eval_cache:
                            eval_sample(edge_idx)
                for idx in _pick_expansion_probes(n, set(eval_cache.keys()), max_votes):
                    eval_sample(idx)
                if not any(v is not None for v in eval_cache.values()):
                    for edge_idx in (0, n - 1):
                        if edge_idx not in eval_cache:
                            eval_sample(edge_idx)

            evaluated = sorted((idx, v) for idx, v in eval_cache.items() if v is not None)
            if evaluated:
                absorbed = _find_sandwich_noise(evaluated)
                anchors = [(idx, v) for k, (idx, v) in enumerate(evaluated) if k not in absorbed]

                pending_intervals: list[tuple[int, _FrameVote, int, _FrameVote]] = []
                for pair_idx in range(len(anchors) - 1, 0, -1):
                    lo_idx, lo_vote = anchors[pair_idx - 1]
                    hi_idx, hi_vote = anchors[pair_idx]
                    if hi_idx - lo_idx > 1 and not _is_strict_same_cue(
                        lo_vote.text, hi_vote.text, lo_vote.conf, hi_vote.conf
                    ):
                        pending_intervals.append((lo_idx, lo_vote, hi_idx, hi_vote))

                max_extra_probes = 16
                extra_probes_used = 0
                while pending_intervals and extra_probes_used < max_extra_probes:
                    lo_idx, lo_vote, hi_idx, hi_vote = pending_intervals.pop()
                    if hi_idx - lo_idx <= 1:
                        continue
                    if _is_strict_same_cue(lo_vote.text, hi_vote.text, lo_vote.conf, hi_vote.conf):
                        continue

                    mid = (lo_idx + hi_idx) // 2
                    probe_idx = mid
                    if probe_idx not in eval_cache:
                        extra_probes_used += 1
                    mid_vote = eval_sample(probe_idx)
                    if mid_vote is None:
                        max_offset = max(mid - lo_idx - 1, hi_idx - mid - 1)
                        for offset in range(1, max_offset + 1):
                            for cand in (mid - offset, mid + offset):
                                if extra_probes_used >= max_extra_probes:
                                    break
                                if lo_idx < cand < hi_idx:
                                    if cand in eval_cache and eval_cache[cand] is None:
                                        continue
                                    if cand not in eval_cache:
                                        extra_probes_used += 1
                                    cand_vote = eval_sample(cand)
                                    if cand_vote is not None:
                                        probe_idx = cand
                                        mid_vote = cand_vote
                                        break
                            if mid_vote is not None or extra_probes_used >= max_extra_probes:
                                break
                        if mid_vote is None:
                            continue

                    if _is_strict_same_cue(
                        lo_vote.text, mid_vote.text, lo_vote.conf, mid_vote.conf
                    ):
                        if hi_idx - probe_idx > 1:
                            pending_intervals.append((probe_idx, mid_vote, hi_idx, hi_vote))
                    elif _is_strict_same_cue(
                        mid_vote.text, hi_vote.text, mid_vote.conf, hi_vote.conf
                    ):
                        if probe_idx - lo_idx > 1:
                            pending_intervals.append((lo_idx, lo_vote, probe_idx, mid_vote))
                    else:
                        if hi_idx - probe_idx > 1:
                            pending_intervals.append((probe_idx, mid_vote, hi_idx, hi_vote))
                        if probe_idx - lo_idx > 1:
                            pending_intervals.append((lo_idx, lo_vote, probe_idx, mid_vote))

                evaluated = sorted((idx, v) for idx, v in eval_cache.items() if v is not None)
                absorbed = _find_sandwich_noise(evaluated)

                sub_groups: list[list[tuple[int, _FrameVote]]] = [[evaluated[0]]]
                anchor_vote = evaluated[0][1]
                for k in range(1, len(evaluated)):
                    if k in absorbed:
                        continue
                    idx_k, v_k = evaluated[k]
                    if _is_strict_same_cue(anchor_vote.text, v_k.text, anchor_vote.conf, v_k.conf):
                        sub_groups[-1].append((idx_k, v_k))
                        v_k_noisy = _has_edge_noise(v_k.text) or _has_low_conf_ascii_edge_noise(
                            v_k.text, v_k.conf, config.conf_threshold
                        )
                        anchor_noisy = _has_edge_noise(
                            anchor_vote.text
                        ) or _has_low_conf_ascii_edge_noise(
                            anchor_vote.text, anchor_vote.conf, config.conf_threshold
                        )
                        if (not v_k_noisy and anchor_noisy) or (
                            not v_k_noisy and v_k.conf >= anchor_vote.conf
                        ):
                            anchor_vote = v_k
                    else:
                        sub_groups.append([(idx_k, v_k)])
                        anchor_vote = v_k

                prev_g_end: int | None = None
                for g_idx, grp_items in enumerate(sub_groups):
                    grp_votes = [v for _, v in grp_items]
                    first_vote = grp_votes[0]
                    if g_idx == 0:
                        g_start = span.start_ms
                    elif 0 <= first_vote.frame_idx < total_frames:
                        g_start = frame_pts_ms[first_vote.frame_idx]
                    else:
                        g_start = first_vote.pts_ms
                    if prev_g_end is not None and g_start < prev_g_end:
                        g_start = prev_g_end

                    if g_idx == len(sub_groups) - 1:
                        g_end = max(g_start + 1, span.end_ms)
                    else:
                        last_sample_idx = grp_items[-1][0]
                        next_sample_idx, next_first = sub_groups[g_idx + 1][0]
                        if 0 <= next_first.frame_idx < total_frames:
                            next_start_ms = frame_pts_ms[next_first.frame_idx]
                        else:
                            next_start_ms = next_first.pts_ms
                        none_idxs = [
                            idx
                            for idx, vote in eval_cache.items()
                            if vote is None and last_sample_idx < idx < next_sample_idx
                        ]
                        if none_idxs:
                            first_none_sample = samples[min(none_idxs)]
                            if 0 <= first_none_sample.frame_idx < total_frames:
                                none_pts_ms = frame_pts_ms[first_none_sample.frame_idx]
                            else:
                                none_pts_ms = first_none_sample.pts_ms
                            next_start_ms = min(next_start_ms, none_pts_ms)
                        g_end = max(g_start + 1, next_start_ms)
                    prev_g_end = g_end

                    grp_rep = _group_representative_vote(grp_votes, config.conf_threshold)
                    if pending_cluster is not None:
                        gap_ms = g_start - pending_cluster.end_ms
                        prev_rep = _group_representative_vote(
                            pending_cluster.votes, config.conf_threshold
                        )
                        should_merge_cluster = False
                        if gap_ms <= config.merge_gap_ms:
                            should_merge_cluster = _is_strict_same_cue(
                                prev_rep.text, grp_rep.text, prev_rep.conf, grp_rep.conf
                            )
                        elif gap_ms <= config.flash_bridge_max_ms:
                            should_merge_cluster = _is_clean_truncation_pair(
                                prev_rep.text, grp_rep.text
                            )
                        if should_merge_cluster:
                            pending_cluster.end_ms = max(pending_cluster.end_ms, g_end)
                            pending_cluster.votes.extend(grp_votes)
                            continue
                        _flush_cluster(pending_cluster)
                    pending_cluster = _VoteCluster(
                        start_ms=g_start, end_ms=g_end, votes=list(grp_votes)
                    )

        eval_cache.clear()
        decoded_cache.clear()
        span.samples.clear()
        span.last_sig = None
        if ocr_progress_cb is not None:
            ocr_progress_cb(sp_idx + 1, total_spans)

    _flush_cluster(pending_cluster)
    return ocr_segments
