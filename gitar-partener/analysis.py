"""Score-following analysis: chroma + DTW.

Input: a user recording (WAV bytes) and a MusicXML score string.
Output: dict with mistake regions in user-time and a tempo-drift summary.

The reference is built directly from the score's note events (no synthesis),
which sidesteps soundfont artifacts and keeps the pipeline lightweight.

This is an MVP. Thresholds (`MISTAKE_DIST_THRESHOLD`, smoothing windows) are
deliberate first guesses and will need tuning against real recordings.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import librosa
import soundfile as sf
from music21 import converter, tempo


SR = 22050             # analysis sample rate
HOP = 512              # ~23ms hops at 22050Hz; matches reference grid
FRAME_S = HOP / SR     # seconds per frame
MISTAKE_DIST_THRESHOLD = 0.55   # cosine distance above this = "mismatch"
MISTAKE_MIN_DURATION_S = 0.25   # collapse blips shorter than this
SMOOTH_FRAMES = 9               # median-filter window over per-frame distances


@dataclass
class MistakeRegion:
    start_s: float
    end_s: float
    severity: float  # mean cosine distance over the region, 0..1


def _score_to_reference_chroma(musicxml_str: str) -> tuple[np.ndarray, float]:
    """Parse MusicXML, return (chroma[12, T], duration_seconds).

    Uses each note's pitch class with onset/duration converted to seconds via
    the score's tempo (default 120 BPM if absent). Active pitch classes at
    each frame contribute equally; the column is L2-normalized.
    """
    score = converter.parse(io.StringIO(musicxml_str), format="musicxml")
    # Tempo: use the first MetronomeMark we can find, else default 120.
    bpm = 120.0
    for mm in score.recurse().getElementsByClass(tempo.MetronomeMark):
        if mm.number:
            bpm = float(mm.number)
            break
    sec_per_quarter = 60.0 / bpm

    notes = []  # (start_s, end_s, pitch_class)
    for n in score.recurse().notes:
        offset_q = float(n.offset)
        # For notes inside parts/measures, music21 offsets are relative;
        # `recurse().notes` returns site-aware notes. Use absolute via:
        try:
            abs_offset_q = float(n.getOffsetInHierarchy(score))
        except Exception:
            abs_offset_q = offset_q
        dur_q = float(n.duration.quarterLength)
        start_s = abs_offset_q * sec_per_quarter
        end_s = start_s + dur_q * sec_per_quarter
        if hasattr(n, "pitches"):
            for p in n.pitches:
                notes.append((start_s, end_s, int(p.pitchClass)))
        elif hasattr(n, "pitch"):
            notes.append((start_s, end_s, int(n.pitch.pitchClass)))

    if not notes:
        return np.zeros((12, 1), dtype=np.float32), 0.0

    total_s = max(end for _, end, _ in notes)
    n_frames = max(1, int(np.ceil(total_s / FRAME_S)))
    chroma = np.zeros((12, n_frames), dtype=np.float32)

    for start_s, end_s, pc in notes:
        f0 = int(np.floor(start_s / FRAME_S))
        f1 = int(np.ceil(end_s / FRAME_S))
        f0 = max(0, min(f0, n_frames))
        f1 = max(0, min(f1, n_frames))
        if f1 > f0:
            chroma[pc, f0:f1] += 1.0

    # L2-normalize columns; zero columns stay zero.
    norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    norms[norms == 0] = 1.0
    chroma /= norms
    return chroma, total_s


def _wav_to_chroma(wav_bytes: bytes) -> tuple[np.ndarray, float]:
    audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    # CQT-based chroma is more robust for music than STFT chroma.
    chroma = librosa.feature.chroma_cqt(y=audio, sr=SR, hop_length=HOP)
    # L2-normalize columns.
    norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    norms[norms == 0] = 1.0
    chroma = (chroma / norms).astype(np.float32)
    duration_s = len(audio) / SR
    return chroma, duration_s


def _cosine_distances_along_path(
    user_chroma: np.ndarray, ref_chroma: np.ndarray, path: np.ndarray
) -> np.ndarray:
    """For each (user_i, ref_j) pair on the warp path, return 1 - cosine_sim."""
    u = user_chroma[:, path[:, 0]]
    r = ref_chroma[:, path[:, 1]]
    dot = np.sum(u * r, axis=0)
    # Columns are L2-normalized so cosine sim = dot product.
    dist = 1.0 - np.clip(dot, -1.0, 1.0)
    return dist


def _intervals_above(
    mask: np.ndarray, distances: np.ndarray, path: np.ndarray
) -> list[MistakeRegion]:
    """Walk a boolean mask over the warp path and collect contiguous regions."""
    regions: list[MistakeRegion] = []
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        start_frame = int(path[i, 0])
        end_frame = int(path[j - 1, 0])
        start_s = start_frame * FRAME_S
        end_s = (end_frame + 1) * FRAME_S
        if end_s - start_s >= MISTAKE_MIN_DURATION_S:
            severity = float(np.mean(distances[i:j]))
            regions.append(MistakeRegion(start_s, end_s, severity))
        i = j
    return regions


def _tempo_drift_pct(path: np.ndarray, user_chroma_len: int, ref_chroma_len: int) -> float:
    """Slope of warp path: ref-frames advanced per user-frame, expressed as
    a percentage where 0 = on time, +X = user is dragging (slower), -X = rushing.
    """
    if user_chroma_len < 2 or ref_chroma_len < 2:
        return 0.0
    # Fit a line ref = a * user + b on the path.
    user_idx = path[:, 0].astype(np.float64)
    ref_idx = path[:, 1].astype(np.float64)
    if user_idx.std() == 0:
        return 0.0
    slope, _ = np.polyfit(user_idx, ref_idx, 1)
    # slope == 1 means perfectly on time. user slower than ref → user uses more
    # frames per ref frame → slope < 1.
    if slope <= 0:
        return 0.0
    drift = (1.0 / slope - 1.0) * 100.0  # positive = dragging
    return float(drift)


def analyze(wav_bytes: bytes, musicxml_str: str) -> dict:
    ref_chroma, ref_duration = _score_to_reference_chroma(musicxml_str)
    user_chroma, user_duration = _wav_to_chroma(wav_bytes)

    if ref_chroma.shape[1] < 2 or user_chroma.shape[1] < 2:
        return {
            "error": "Score or recording too short to analyze.",
            "user_duration_s": user_duration,
            "ref_duration_s": ref_duration,
        }

    # Cosine-distance subseq DTW. subseq=False because we expect the user to
    # play the whole score, not a subsequence.
    D, wp = librosa.sequence.dtw(
        X=user_chroma, Y=ref_chroma, metric="cosine", subseq=False
    )
    # librosa returns the warp path from end to start; reverse to forward.
    path = wp[::-1]

    distances = _cosine_distances_along_path(user_chroma, ref_chroma, path)
    # Median filter to suppress single-frame blips.
    if len(distances) >= SMOOTH_FRAMES:
        smoothed = np.array(
            [
                np.median(distances[max(0, i - SMOOTH_FRAMES // 2): i + SMOOTH_FRAMES // 2 + 1])
                for i in range(len(distances))
            ]
        )
    else:
        smoothed = distances

    mask = smoothed > MISTAKE_DIST_THRESHOLD
    mistakes = _intervals_above(mask, smoothed, path)

    drift_pct = _tempo_drift_pct(path, user_chroma.shape[1], ref_chroma.shape[1])

    return {
        "user_duration_s": float(user_duration),
        "ref_duration_s": float(ref_duration),
        "tempo_drift_pct": drift_pct,
        "mean_distance": float(np.mean(smoothed)),
        "mistakes": [
            {"start_s": m.start_s, "end_s": m.end_s, "severity": m.severity}
            for m in mistakes
        ],
    }
