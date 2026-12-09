"""Where a known voice speaks, by time rather than by cluster (TASK-rav-clips.md).

Since ~2023 the Rav is in most lessons only as recorded inserts (minutes to an hour and more) of different years and
quality; pyannote splits such a voice into several clusters, and a cluster is named only as a whole (mapping), so
part of the insert stays anonymous. Here no clustering is trusted: pyannote embeds every local speaker of every
chunk anyway (10 s chunks every 1 s; its hook hands the segmentation and the embeddings over, no extra GPU time),
each such embedding is compared with the speaker's voice samples, and the similarities, weighted by how active the
local speaker is, give a curve per second: how much whoever speaks then sounds like the speaker. Hysteresis turns
the curve into regions; a word inside a region whose own stretch of the curve is high (WORD_MIN, above the
hysteresis' EXIT) is the speaker's, whatever its cluster.

Model-free (numpy): the engine passes the arrays in.

On 69tFaC6L and l8CHNcfg (2026-12-09) the regions match those of 3 s windows embedded separately within ~5 s, and
the clusters inside them 86-100% of their time, the hosts' clusters 0%. In 69tFaC6L the second cluster inside the
inserts is not the Rav but another voice of the recording (heard by the user): the regions show where the inserts
are, the words inside them still need a high curve (WORD_MIN).
"""
from typing import Optional

import numpy as np

from .mapping import cosine_similarity

# Speakers whose regions are found (their voice samples are needed)
SPEAKERS = ("Rav",)
# hysteresis on the per-second curve: a region starts at ENTER, goes on while the curve is >= EXIT (a stretch below
# it shorter than GAP_S is bridged); regions GAP_S apart are joined; shorter than MIN_S dropped
ENTER = 0.55
EXIT = 0.4
GAP_S = 5.0
MIN_S = 25.0
BIN_S = 1.0
# a word inside a region is the speaker's if the curve around it (WORD_PAD_S on each side) is >= WORD_MIN on
# average: someone else inside the region keeps their own speaker. 69tFaC6L, heard by the user: another voice
# speaks between the Rav's pieces inside his inserts at 0.47-0.56 (the Rav's own turns 0.54-0.75); on the heard
# 5 minutes WORD_MIN 0.4 gave 39 s of false Rav, 0.5 -- 14 s, 0.55 -- 4 s (6 s missed), 0.6 -- 0 s (16 s missed)
WORD_PAD_S = 0.5
WORD_MIN = 0.55


def curve(segmentation: np.ndarray, embeddings: np.ndarray, samples: np.ndarray, chunk_start: float,
          chunk_step: float, chunk_duration: float, duration: float, bin_s: float = BIN_S) -> np.ndarray:
    """segmentation [chunks, frames, local speakers] (activity 0..1), embeddings [chunks, local speakers, dim]
    (nan or zero for an inactive one), samples [n, dim] of one speaker -> per bin of bin_s seconds the
    activity-weighted similarity to the closest sample of whoever speaks; nan where nobody does"""
    n_chunks, n_frames, n_local = segmentation.shape
    n_bins = int(np.ceil(duration / bin_s)) + 1
    num, den = np.zeros(n_bins), np.zeros(n_bins)
    if not n_chunks or not len(samples):
        return np.full(n_bins, np.nan)
    flat = embeddings.reshape(n_chunks * n_local, -1)
    valid = (np.isfinite(flat).all(axis=1) & (np.abs(np.nan_to_num(flat)).sum(axis=1) > 0)).reshape(n_chunks, n_local)
    sim = cosine_similarity(flat, samples).max(axis=1).reshape(n_chunks, n_local)
    frame_offsets = (np.arange(n_frames) + 0.5) * chunk_duration / n_frames
    for c in range(n_chunks):
        bins = np.clip(((chunk_start + c * chunk_step + frame_offsets) / bin_s).astype(int), 0, n_bins - 1)
        for k in np.flatnonzero(valid[c]):
            activity = segmentation[c, :, k]
            np.add.at(num, bins, activity * sim[c, k])
            np.add.at(den, bins, activity)
    out = np.full(n_bins, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def find(values: np.ndarray, bin_s: float = BIN_S, enter: float = ENTER, exit: float = EXIT,
         gap_s: float = GAP_S, min_s: float = MIN_S) -> list[tuple[float, float]]:
    """[(start, end)] in seconds where the curve is high (hysteresis; a nan bin -- silence -- does not vote)"""
    found, cur = [], None
    for i, v in enumerate(values):
        if np.isnan(v):
            continue
        t = i * bin_s
        if cur is None:
            if v >= enter:
                cur = [t, t + bin_s]
        elif v >= exit:
            cur[1] = t + bin_s
        elif t - cur[1] > gap_s:
            found.append(cur)
            cur = None
    if cur:
        found.append(cur)
    merged = []
    for start, end in found:
        if merged and start - merged[-1][1] <= gap_s:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(float(a), float(b)) for a, b in merged if b - a >= min_s]


def mean_between(values: np.ndarray, start: float, end: float, bin_s: float = BIN_S) -> Optional[float]:
    """Mean of the curve over [start, end] (None if nobody speaks there)"""
    a = max(0, int(start / bin_s))
    b = min(len(values), max(a + 1, int(np.ceil(end / bin_s))))
    v = values[a:b]
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else None


def owns(values: np.ndarray, found: list[tuple[float, float]], start: float, end: float,
         bin_s: float = BIN_S, word_min: float = WORD_MIN, pad_s: float = WORD_PAD_S) -> bool:
    """Is the word [start, end] the speaker's: its middle inside a region and the curve around it >= word_min (no
    speech found around it at all: yes)"""
    mid = (start + end) / 2
    if not any(a <= mid < b for a, b in found):
        return False
    m = mean_between(values, start - pad_s, end + pad_s, bin_s)
    return m is None or m >= word_min


def summary(values: np.ndarray, found: list[tuple[float, float]], bin_s: float = BIN_S) -> list[dict]:
    """The regions for the document: [{"start", "end", "similarity": mean of the curve}]"""
    return [{"start": round(a, 1), "end": round(b, 1),
             "similarity": round(mean_between(values, a, b, bin_s) or 0.0, 3)} for a, b in found]
