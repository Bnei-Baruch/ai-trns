"""
Where a clip's sound is in a longer recording it was cut from (16 kHz mono float32 arrays, ai_trns.audio.load_pcm).

1. Coarse: log energies of BANDS frequency bands every 10 ms; the offset where the clip's band energies correlate
   best with the recording's (Pearson over all bands and frames, every offset at once by FFT). Band energies
   survive re-encoding (mp3 -> aac), a loudness change and a small resampling; the waveform's phase does not.
2. Fine: the waveform of the clip's first FINE_S seconds against the recording's around that offset, so the
   start is to the sample when the clip is a plain cut; if the waveforms do not agree (score below
   MIN_FINE_SCORE) the coarse 10 ms offset stays.
The clip is taken as one piece: its end is start + its length; tail_score is how well its last TAIL_S seconds
match the recording there (low: the clip is edited, not one piece).
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

SR = 16000
HOP = 160                   # 10 ms
WIN = 512
BANDS = 24
FMIN, FMAX = 100.0, 6000.0
FINE_S = 20.0               # clip seconds compared by waveform
FINE_SLACK_S = 0.05         # around the coarse offset
TAIL_S = 20.0
# coarse correlation of a match. Measured (2025-03-02, a 95 s cut re-encoded mp3 -> aac at -4 dB): the same
# lesson 0.992; other lessons 0.23-0.29, and up to 0.47 for its first 15 s
MIN_SCORE = 0.7
MIN_FINE_SCORE = 0.5
CHUNK_FRAMES = 20000        # band energies are computed this many frames at a time (memory)


@dataclass
class Match:
    start_s: float
    end_s: float
    score: float            # coarse correlation of the whole clip at start_s
    fine: bool              # start_s refined on the waveform
    tail_score: Optional[float]


def _band_edges(n_fft: int) -> np.ndarray:
    freqs = np.fft.rfftfreq(n_fft, 1 / SR)
    hz = np.geomspace(FMIN, FMAX, BANDS + 1)
    return np.searchsorted(freqs, hz)


def features(pcm: np.ndarray) -> np.ndarray:
    """(frames, BANDS) log band energies, one frame per HOP samples"""
    n = max(0, (len(pcm) - WIN) // HOP + 1)
    out = np.empty((n, BANDS), np.float32)
    window = np.hanning(WIN).astype(np.float32)
    edges = _band_edges(WIN)
    for s in range(0, n, CHUNK_FRAMES):
        e = min(n, s + CHUNK_FRAMES)
        frames = np.lib.stride_tricks.as_strided(
            pcm[s * HOP:], shape=(e - s, WIN), strides=(pcm.strides[0] * HOP, pcm.strides[0]))
        power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
        bands = np.add.reduceat(power, edges[:-1], axis=1)[:, :BANDS]
        out[s:e] = np.log(bands + 1e-8)
    return out


def _fft_xcorr(long: np.ndarray, short: np.ndarray) -> np.ndarray:
    """Sum over columns of the cross-correlation of short against long, at every offset where it fits"""
    n, m = len(long), len(short)
    size = 1 << int(np.ceil(np.log2(n + m)))
    total = np.zeros(size, np.float64)
    for b in range(long.shape[1]):
        total += np.fft.irfft(np.fft.rfft(long[:, b], size) * np.conj(np.fft.rfft(short[:, b], size)), size)
    return total[:n - m + 1]


def correlate(long: np.ndarray, short: np.ndarray) -> np.ndarray:
    """Pearson correlation of short (frames, bands) with every same-length window of long, flattened"""
    long, short = long.astype(np.float64), short.astype(np.float64)
    m = len(short)
    count = short.size
    centered = short - short.mean()
    norm_short = np.sqrt((centered ** 2).sum())
    num = _fft_xcorr(long, centered)
    rows, rows2 = long.sum(axis=1), (long ** 2).sum(axis=1)
    c1, c2 = np.concatenate([[0], np.cumsum(rows)]), np.concatenate([[0], np.cumsum(rows2)])
    s1, s2 = c1[m:] - c1[:-m], c2[m:] - c2[:-m]
    var = np.maximum(s2 - s1 ** 2 / count, 1e-12)
    return num / (np.sqrt(var) * max(norm_short, 1e-12))


def _wave_score(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def refine(clip: np.ndarray, record: np.ndarray, start: int) -> tuple[int, float]:
    """The clip's first FINE_S seconds against the record's waveform within FINE_SLACK_S of sample `start`:
    (best start sample, its correlation)"""
    head = clip[:int(FINE_S * SR)].astype(np.float64)
    slack = int(FINE_SLACK_S * SR)
    lo = max(0, start - slack)
    seg = record[lo:start + slack + len(head)].astype(np.float64)
    if len(seg) < len(head) or not len(head):
        return start, 0.0
    head = head - head.mean()
    size = 1 << int(np.ceil(np.log2(len(seg) + len(head))))
    xc = np.fft.irfft(np.fft.rfft(seg, size) * np.conj(np.fft.rfft(head, size)), size)[:len(seg) - len(head) + 1]
    best = int(np.argmax(xc))
    return lo + best, _wave_score(head, seg[best:best + len(head)])


def locate(clip: np.ndarray, record: np.ndarray, record_features: Optional[np.ndarray] = None) -> Optional[Match]:
    """Where the clip is in the record; None if the clip is longer than the record or empty"""
    if len(clip) < WIN or len(clip) > len(record):
        return None
    cf = features(clip)
    rf = features(record) if record_features is None else record_features
    if len(cf) > len(rf):
        return None
    scores = correlate(rf, cf)
    frame = int(np.argmax(scores))
    score = float(scores[frame])
    start, fine = frame * HOP, False
    if score >= MIN_SCORE:
        sample, wave = refine(clip, record, start)
        if wave >= MIN_FINE_SCORE:
            start, fine = sample, True
    tail = None
    tail_n = int(TAIL_S * SR)
    if len(clip) > 2 * tail_n:
        at = start + len(clip) - tail_n
        tail_f = features(clip[-tail_n:])
        seg_f = features(record[at:at + tail_n])
        if len(seg_f) == len(tail_f) and len(tail_f):
            tail = round(float(correlate(seg_f, tail_f)[0]), 3)
    return Match(round(start / SR, 3), round((start + len(clip)) / SR, 3), round(score, 3), fine, tail)
