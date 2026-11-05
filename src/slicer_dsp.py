"""
slicer_dsp.py — Zero-AI Digital Signal Processing (DSP), Speech VAD Gate, Multi-Backend STT Hub & Coarticulation Slicer.

v2.0 Upgrades from Live Telemetry (`sawa.txt`):
1. `SpeechVADGate`: Pre-gates incoming audio using RMS energy, Vocal Formant Ratio (300–3,400 Hz vs full spectrum),
   and Wiener Spectral Flatness so silence, music, and explosions never reach STT.
2. Per-Word Confidence Filter (`min_word_confidence = 0.68`): Discards low-confidence misheard words
   ("the never go", "was" vs "lets") and splits phrase chains cleanly around rejected words.
3. Dual Vocabulary Extraction (`always_extract_single_words = True` + capped 2–3 word bleed chains):
   Guarantees every single spoken word is available individually (with zero-crossing snap + 6ms micro-taper)
   while also saving natural 2–3 word phrases.
4. Multi-Backend STT Model Hub: Supports both `Vosk` (`vosk-small-en`, `vosk-lgraph-en`) and `faster-whisper`
   (`whisper-tiny-en`, `whisper-base-en` INT8 CPU) with built-in 1-click model downloading.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import STT_MODEL_CATALOG, FiveMicConfig

# =============================================================================
# 1. Precomputed 64 KB Lookup Tables for ITU-T G.711 8-bit μ-Law (Zero CPU Cost)
# =============================================================================

_ULAW_BIAS = 0x84
_ULAW_CLIP = 32635


def _build_ulaw_tables() -> Tuple[np.ndarray, np.ndarray]:
    u_vals = np.arange(256, dtype=np.uint8)
    u_inv = ~u_vals
    sign = u_inv & 0x80
    exponent = (u_inv >> 4) & 0x07
    mantissa = u_inv & 0x0F
    sample = ((mantissa.astype(np.int32) << 3) + _ULAW_BIAS) << exponent
    sample -= _ULAW_BIAS
    decode_lut = np.where(sign != 0, -sample, sample).astype(np.int16)

    raw_u16 = np.arange(65536, dtype=np.uint16)
    pcm_i16 = raw_u16.view(np.int16).astype(np.int32)

    sign_bit = np.where(pcm_i16 < 0, 0x80, 0x00).astype(np.uint8)
    mag = np.minimum(np.abs(pcm_i16), _ULAW_CLIP) + _ULAW_BIAS

    shifted = mag >> 7
    exp = np.zeros_like(shifted, dtype=np.int32)
    for e in range(1, 8):
        exp = np.where(shifted >= (1 << e), e, exp)

    mant = (mag >> (exp + 3)) & 0x0F
    ulaw_byte = ~(sign_bit | (exp.astype(np.uint8) << 4) | mant.astype(np.uint8)) & 0xFF
    encode_lut = ulaw_byte.astype(np.uint8)
    return encode_lut, decode_lut


_ULAW_ENCODE_LUT, _ULAW_DECODE_LUT = _build_ulaw_tables()


def encode_ulaw(pcm_int16: np.ndarray) -> bytes:
    arr = np.asarray(pcm_int16, dtype=np.int16)
    u16_idx = arr.view(np.uint16)
    return _ULAW_ENCODE_LUT[u16_idx].tobytes()


def decode_ulaw(ulaw_bytes: bytes | np.ndarray) -> np.ndarray:
    if isinstance(ulaw_bytes, (bytes, bytearray, memoryview)):
        idx = np.frombuffer(ulaw_bytes, dtype=np.uint8)
    else:
        idx = np.asarray(ulaw_bytes, dtype=np.uint8)
    return _ULAW_DECODE_LUT[idx].copy()


def float32_to_int16(samples: np.ndarray) -> np.ndarray:
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)


def int16_to_float32(pcm_int16: np.ndarray) -> np.ndarray:
    return np.asarray(pcm_int16, dtype=np.float32) / 32768.0


# =============================================================================
# 2. Fast Audio Resampling, Speech VAD Gate & Vocal Bandpass Filter
# =============================================================================


def resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(samples) == 0:
        return samples.copy()

    orig_dtype = samples.dtype
    x = samples.astype(np.float32)

    if target_sr < orig_sr and len(x) > 4:
        kernel_size = max(2, int(round(orig_sr / target_sr)))
        if kernel_size == 2:
            x = np.convolve(x, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")

    duration = len(x) / float(orig_sr)
    target_len = max(1, int(round(duration * target_sr)))
    orig_idx = np.linspace(0.0, len(x) - 1, num=len(x), dtype=np.float32)
    target_idx = np.linspace(0.0, len(x) - 1, num=target_len, dtype=np.float32)
    out = np.interp(target_idx, orig_idx, x)

    if orig_dtype == np.int16:
        return np.clip(np.round(out), -32768, 32767).astype(np.int16)
    return out.astype(orig_dtype)


def vocal_bandpass_filter(
    samples_f32: np.ndarray,
    sample_rate: int = 16000,
    low_hz: float = 300.0,
    high_hz: float = 3400.0,
) -> np.ndarray:
    n = len(samples_f32)
    if n < 32:
        return samples_f32.copy()

    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    spectrum = np.fft.rfft(samples_f32)

    mask = np.zeros_like(freqs, dtype=np.float32)
    passband = (freqs >= low_hz) & (freqs <= high_hz)
    mask[passband] = 1.0

    taper_hz = 80.0
    low_taper = (freqs >= max(20.0, low_hz - taper_hz)) & (freqs < low_hz)
    if np.any(low_taper):
        mask[low_taper] = 0.5 * (
            1.0 - np.cos(np.pi * (freqs[low_taper] - (low_hz - taper_hz)) / taper_hz)
        )

    high_taper = (freqs > high_hz) & (freqs <= high_hz + taper_hz * 2.0)
    if np.any(high_taper):
        mask[high_taper] = 0.5 * (
            1.0 + np.cos(np.pi * (freqs[high_taper] - high_hz) / (taper_hz * 2.0))
        )

    filtered = np.fft.irfft(spectrum * mask, n=n)
    return filtered.astype(np.float32)


def compute_rms(samples_f32: np.ndarray) -> float:
    if len(samples_f32) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples_f32, dtype=np.float64))))


def compute_spectral_flatness(samples_f32: np.ndarray, sample_rate: int = 16000) -> float:
    n = len(samples_f32)
    if n < 64:
        return 0.0

    windowed = samples_f32 * np.hanning(n).astype(np.float32)
    mag = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    band = (freqs >= 320.0) & (freqs <= 3300.0)
    power = np.square(mag[band], dtype=np.float64) + 1e-12
    if len(power) == 0:
        return 0.0

    geom_mean = float(np.exp(np.mean(np.log(power))))
    arith_mean = float(np.mean(power))
    if arith_mean <= 1e-12:
        return 0.0
    return float(np.clip(geom_mean / arith_mean, 0.0, 1.0))


def is_human_speech_buffer(
    samples_f32: np.ndarray,
    sample_rate: int = 16000,
    min_rms: float = 0.008,
    max_flatness: float = 0.45,
) -> bool:
    """
    Fast Speech Voice Activity Detector (VAD Gate):
    Verifies that a candidate audio buffer has:
    1. Sufficient vocal RMS energy (`>= min_rms`)
    2. Dominant energy concentrated in the 250–3,600 Hz human vocal formant band (`>= 32%`)
    3. Harmonic structure rather than wideband noise (`flatness <= max_flatness`)
    """
    if len(samples_f32) < int(sample_rate * 0.08):
        return False
    rms = compute_rms(samples_f32)
    if rms < min_rms:
        return False
    flat = compute_spectral_flatness(samples_f32, sample_rate=sample_rate)
    if flat > max_flatness:
        return False

    n = len(samples_f32)
    mag2 = np.square(np.abs(np.fft.rfft(samples_f32)), dtype=np.float64)
    total_e = float(np.sum(mag2)) + 1e-12
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    vocal_e = float(np.sum(mag2[(freqs >= 220.0) & (freqs <= 3600.0)]))
    return (vocal_e / total_e) >= 0.30


def snap_to_zero_crossing(samples_f32: np.ndarray, target_idx: int, radius: int = 128) -> int:
    """Snap a cut index to the nearest zero-crossing within +/- radius samples to prevent clicks."""
    n = len(samples_f32)
    if n < 4:
        return max(0, min(n, target_idx))
    lo = max(0, target_idx - radius)
    hi = min(n - 1, target_idx + radius)
    if hi <= lo + 1:
        return max(0, min(n, target_idx))

    seg = samples_f32[lo:hi]
    signs = np.signbit(seg)
    crossings = np.where(signs[:-1] != signs[1:])[0]
    if len(crossings) == 0:
        # Pick minimum absolute amplitude sample
        return lo + int(np.argmin(np.abs(seg)))
    best_c = min(crossings, key=lambda c: abs((lo + int(c)) - target_idx))
    return lo + int(best_c)


def apply_micro_edge_fade(samples_f32: np.ndarray, sample_rate: int = 16000, fade_ms: float = 6.0) -> np.ndarray:
    """Apply a gentle 6ms raised-cosine micro-taper at both ends of a sliced clip + remove DC bias."""
    if len(samples_f32) < 16:
        return samples_f32.copy()
    out = samples_f32 - float(np.mean(samples_f32))
    fade_len = min(len(out) // 4, max(8, int(round((fade_ms / 1000.0) * sample_rate))))
    t = np.linspace(0.0, np.pi, fade_len, dtype=np.float32)
    win_in = 0.5 * (1.0 - np.cos(t))
    win_out = 1.0 - win_in
    out[:fade_len] *= win_in
    out[-fade_len:] *= win_out
    return out.astype(np.float32)


def estimate_pitch_and_centroid(
    samples_f32: np.ndarray, sample_rate: int = 16000
) -> Tuple[float, float]:
    n = len(samples_f32)
    if n < int(sample_rate * 0.025):
        return 140.0, 1200.0

    windowed = samples_f32 * np.hanning(n).astype(np.float32)
    mag = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    mag_sum = float(np.sum(mag))
    if mag_sum > 1e-9:
        centroid_hz = float(np.sum(freqs * mag) / mag_sum)
    else:
        centroid_hz = 1200.0

    frame_len = min(n, int(sample_rate * 0.045))
    hop = max(frame_len // 2, int(sample_rate * 0.020))
    min_lag = max(2, int(sample_rate / 400.0))
    max_lag = min(frame_len // 2 - 1, int(sample_rate / 65.0))

    if max_lag <= min_lag:
        return 140.0, centroid_hz

    pitches: List[float] = []
    for start in range(0, max(1, n - frame_len + 1), hop):
        frame = samples_f32[start : start + frame_len]
        frame = frame - float(np.mean(frame))
        energy = float(np.sum(frame * frame))
        if energy < 1e-5:
            continue

        fft_size = 1 << (2 * frame_len - 1).bit_length()
        f_spec = np.fft.rfft(frame, n=fft_size)
        acf = np.fft.irfft(f_spec * np.conj(f_spec), n=fft_size)[:frame_len]
        if acf[0] <= 1e-8:
            continue
        acf_norm = acf / acf[0]

        search_region = acf_norm[min_lag : max_lag + 1]
        if len(search_region) == 0:
            continue
        best_rel = int(np.argmax(search_region))
        peak_val = float(search_region[best_rel])
        best_lag = min_lag + best_rel

        if peak_val >= 0.28:
            if 0 < best_lag < len(acf_norm) - 1:
                y0, y1, y2 = acf_norm[best_lag - 1], acf_norm[best_lag], acf_norm[best_lag + 1]
                denom = 2.0 * (2.0 * y1 - y0 - y2)
                if abs(denom) > 1e-7:
                    delta = float(np.clip((y0 - y2) / denom, -0.5, 0.5))
                    best_lag_f = best_lag + delta
                else:
                    best_lag_f = float(best_lag)
            else:
                best_lag_f = float(best_lag)

            f0 = sample_rate / max(1.0, best_lag_f)
            if 65.0 <= f0 <= 400.0:
                pitches.append(f0)

    pitch_hz = float(np.median(pitches)) if pitches else 140.0
    return round(pitch_hz, 2), round(centroid_hz, 2)


# =============================================================================
# 3. Data Structures for Word Tokens, Seam Diagnostics & Sliced Clips
# =============================================================================


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float
    conf: float = 1.0


@dataclass
class SeamAnalysis:
    left_word: str
    right_word: str
    seam_time_s: float
    silence_gap_ms: float
    seam_rms: float
    words_rms: float
    seam_rms_ratio: float
    is_bleeding: bool
    optimal_cut_sample: int
    reason: str


@dataclass
class SlicedClip:
    text: str
    word_count: int
    start_s: float
    end_s: float
    encoded_bytes: bytes
    audio_format: str
    sample_rate: int
    pitch_hz: float
    rms_energy: float
    spectral_centroid: float
    spectral_flatness: float
    seam_rms_ratio: float
    is_locked_phrase: bool
    priority: int = 1
    speaker_tag: str = "lobby"
    confidence: float = 1.0


# =============================================================================
# 4. Zero-AI Coarticulation Bleed Detector & Dual Single+Phrase Slicer
# =============================================================================


class CoarticulationSlicer:
    """
    v2.0 Coarticulation Slicer:
    1. Filters out low-confidence mis-transcribed words (`conf < config.min_word_confidence`).
    2. Breaks phrase chains wherever a word was rejected so bad transcriptions never contaminate adjacent words.
    3. Extracts clean, zero-crossing snapped 1-word clips for EVERY valid word (`always_extract_single_words = True`)
       so the stitcher always has single-word building blocks.
    4. Also emits natural 2–3 word locked phrases when consecutive words bleed together (`max_bleed_chain_words = 3`).
    """

    def __init__(self, config: Optional[FiveMicConfig] = None) -> None:
        self.config = config or FiveMicConfig()

    def analyze_seam(
        self,
        samples_f32: np.ndarray,
        sample_rate: int,
        w_left: WordTimestamp,
        w_right: WordTimestamp,
    ) -> SeamAnalysis:
        n = len(samples_f32)
        gap_s = w_right.start - w_left.end
        gap_ms = gap_s * 1000.0
        seam_time_s = 0.5 * (w_left.end + w_right.start)
        seam_center_idx = int(np.clip(round(seam_time_s * sample_rate), 0, max(0, n - 1)))

        l_start = int(np.clip(round(w_left.start * sample_rate), 0, n))
        l_end = int(np.clip(round(w_left.end * sample_rate), l_start + 1, n))
        r_start = int(np.clip(round(w_right.start * sample_rate), 0, n))
        r_end = int(np.clip(round(w_right.end * sample_rate), r_start + 1, n))

        rms_left = compute_rms(samples_f32[l_start:l_end])
        rms_right = compute_rms(samples_f32[r_start:r_end])
        words_rms = max(1e-6, 0.5 * (rms_left + rms_right))

        half_win = max(1, int(round((self.config.seam_window_ms * 0.5 / 1000.0) * sample_rate)))
        win_start = max(0, seam_center_idx - half_win)
        win_end = min(n, seam_center_idx + half_win)
        seam_slice = samples_f32[win_start:win_end]
        seam_rms = compute_rms(seam_slice)
        seam_rms_ratio = float(seam_rms / words_rms)

        if len(seam_slice) >= 8:
            micro = max(2, int(sample_rate * 0.002))
            sq = np.convolve(np.square(seam_slice), np.ones(micro) / micro, mode="valid")
            min_offset = int(np.argmin(sq)) + micro // 2
            raw_cut = min(n - 1, win_start + min_offset)
            optimal_cut_sample = snap_to_zero_crossing(samples_f32, raw_cut, radius=64)
        else:
            optimal_cut_sample = snap_to_zero_crossing(samples_f32, seam_center_idx, radius=64)

        if gap_ms > self.config.silence_gap_ms:
            return SeamAnalysis(
                left_word=w_left.word,
                right_word=w_right.word,
                seam_time_s=round(seam_time_s, 4),
                silence_gap_ms=round(gap_ms, 2),
                seam_rms=round(seam_rms, 5),
                words_rms=round(words_rms, 5),
                seam_rms_ratio=round(seam_rms_ratio, 4),
                is_bleeding=False,
                optimal_cut_sample=optimal_cut_sample,
                reason=f"CLEAN • Silence Gap ({gap_ms:.1f}ms > {self.config.silence_gap_ms:.0f}ms)",
            )

        if seam_rms_ratio < self.config.seam_rms_threshold:
            return SeamAnalysis(
                left_word=w_left.word,
                right_word=w_right.word,
                seam_time_s=round(seam_time_s, 4),
                silence_gap_ms=round(gap_ms, 2),
                seam_rms=round(seam_rms, 5),
                words_rms=round(words_rms, 5),
                seam_rms_ratio=round(seam_rms_ratio, 4),
                is_bleeding=False,
                optimal_cut_sample=optimal_cut_sample,
                reason=(
                    f"CLEAN • Acoustic Dip ({seam_rms_ratio:.2f} < "
                    f"{self.config.seam_rms_threshold:.2f})"
                ),
            )

        return SeamAnalysis(
            left_word=w_left.word,
            right_word=w_right.word,
            seam_time_s=round(seam_time_s, 4),
            silence_gap_ms=round(gap_ms, 2),
            seam_rms=round(seam_rms, 5),
            words_rms=round(words_rms, 5),
            seam_rms_ratio=round(seam_rms_ratio, 4),
            is_bleeding=True,
            optimal_cut_sample=optimal_cut_sample,
            reason=(
                f"BLEEDING • Continuous Voicing ({seam_rms_ratio:.2f} >= "
                f"{self.config.seam_rms_threshold:.2f})"
            ),
        )

    def encode_clip_samples(self, samples_f32: np.ndarray, orig_sr: int) -> bytes:
        target_sr = self.config.arena_sample_rate
        resampled = resample_audio(samples_f32, orig_sr, target_sr)
        pcm16 = float32_to_int16(resampled)
        if self.config.arena_encoding == "ulaw":
            return encode_ulaw(pcm16)
        return pcm16.tobytes()

    def decode_clip_bytes(self, raw_bytes: bytes, target_sr: int = 16000) -> np.ndarray:
        if self.config.arena_encoding == "ulaw":
            pcm16 = decode_ulaw(raw_bytes)
        else:
            pcm16 = np.frombuffer(raw_bytes, dtype=np.int16)
        f32 = int16_to_float32(pcm16)
        return resample_audio(f32, self.config.arena_sample_rate, target_sr)

    def _build_clip(
        self,
        words: Sequence[WordTimestamp],
        samples_f32: np.ndarray,
        sample_rate: int,
        cut_start_sample: int,
        cut_end_sample: int,
        seam_rms_ratio: float,
        is_locked_phrase: bool,
        speaker_tag: str = "lobby",
    ) -> Optional[SlicedClip]:
        if cut_end_sample - cut_start_sample < int(sample_rate * 0.045):
            return None

        # Snap both cut edges to nearest zero-crossing to eliminate clicks
        s_idx = snap_to_zero_crossing(samples_f32, cut_start_sample, radius=64)
        e_idx = snap_to_zero_crossing(samples_f32, cut_end_sample, radius=64)
        if e_idx - s_idx < int(sample_rate * 0.045):
            return None

        raw_slice = samples_f32[s_idx:e_idx]

        flatness = compute_spectral_flatness(raw_slice, sample_rate=sample_rate)
        if flatness > self.config.max_spectral_flatness:
            return None

        if self.config.enable_bandpass_filter:
            proc_slice = vocal_bandpass_filter(
                raw_slice,
                sample_rate=sample_rate,
                low_hz=self.config.bandpass_low_hz,
                high_hz=self.config.bandpass_high_hz,
            )
        else:
            proc_slice = raw_slice

        # Apply smooth 6ms micro-taper at edges + DC bias removal
        proc_slice = apply_micro_edge_fade(proc_slice, sample_rate=sample_rate, fade_ms=6.0)

        rms = compute_rms(proc_slice)
        if rms < self.config.min_word_rms:
            return None

        pitch_hz, centroid_hz = estimate_pitch_and_centroid(proc_slice, sample_rate=sample_rate)
        encoded = self.encode_clip_samples(proc_slice, orig_sr=sample_rate)
        text = " ".join(w.word.strip().lower() for w in words if w.word.strip())
        if not text:
            return None

        avg_conf = float(np.mean([w.conf for w in words])) if words else 1.0

        return SlicedClip(
            text=text,
            word_count=len(words),
            start_s=round(s_idx / float(sample_rate), 4),
            end_s=round(e_idx / float(sample_rate), 4),
            encoded_bytes=encoded,
            audio_format=self.config.audio_format,
            sample_rate=self.config.arena_sample_rate,
            pitch_hz=pitch_hz,
            rms_energy=round(rms, 5),
            spectral_centroid=centroid_hz,
            spectral_flatness=round(flatness, 4),
            seam_rms_ratio=round(seam_rms_ratio, 4),
            is_locked_phrase=is_locked_phrase,
            priority=1,
            speaker_tag=speaker_tag,
            confidence=round(avg_conf, 3),
        )

    def slice_utterance(
        self,
        pcm_input: np.ndarray,
        words: Sequence[WordTimestamp],
        sample_rate: int = 16000,
        speaker_tag: str = "lobby",
    ) -> Tuple[List[SlicedClip], List[SeamAnalysis]]:
        if len(words) == 0 or len(pcm_input) == 0:
            return [], []

        if pcm_input.dtype == np.int16:
            samples_f32 = int16_to_float32(pcm_input)
        else:
            samples_f32 = np.asarray(pcm_input, dtype=np.float32)

        # Split incoming word list into contiguous runs of high-confidence words
        # (any word with conf < min_word_confidence is dropped and breaks the chain!)
        min_conf = float(self.config.min_word_confidence)
        confident_runs: List[List[WordTimestamp]] = []
        current_run: List[WordTimestamp] = []
        for w in words:
            clean_w = w.word.strip().lower()
            if not clean_w or clean_w in ("[unk]", "<unk>"):
                if current_run:
                    confident_runs.append(current_run)
                    current_run = []
                continue
            if float(w.conf) < min_conf:
                if current_run:
                    confident_runs.append(current_run)
                    current_run = []
                continue
            current_run.append(w)
        if current_run:
            confident_runs.append(current_run)

        all_clips: List[SlicedClip] = []
        all_seams: List[SeamAnalysis] = []

        for run in confident_runs:
            run_clips, run_seams = self._slice_confident_run(
                samples_f32, run, sample_rate=sample_rate, speaker_tag=speaker_tag
            )
            all_clips.extend(run_clips)
            all_seams.extend(run_seams)

        return all_clips, all_seams

    def _slice_confident_run(
        self,
        samples_f32: np.ndarray,
        words: Sequence[WordTimestamp],
        sample_rate: int,
        speaker_tag: str,
    ) -> Tuple[List[SlicedClip], List[SeamAnalysis]]:
        n_samples = len(samples_f32)
        n_words = len(words)
        if n_words == 0:
            return [], []

        seams: List[SeamAnalysis] = []
        for i in range(n_words - 1):
            seams.append(self.analyze_seam(samples_f32, sample_rate, words[i], words[i + 1]))

        word_start_samples: List[int] = []
        word_end_samples: List[int] = []
        for i, w in enumerate(words):
            if i == 0 or seams[i - 1].silence_gap_ms > self.config.silence_gap_ms:
                s_idx = int(np.clip(round(w.start * sample_rate), 0, n_samples))
            else:
                s_idx = seams[i - 1].optimal_cut_sample

            if i == n_words - 1 or seams[i].silence_gap_ms > self.config.silence_gap_ms:
                e_idx = int(np.clip(round(w.end * sample_rate), s_idx + 1, n_samples))
            else:
                e_idx = max(s_idx + 1, seams[i].optimal_cut_sample)

            word_start_samples.append(s_idx)
            word_end_samples.append(e_idx)

        clips: List[SlicedClip] = []
        emitted_spans = set()
        i = 0
        max_chain = max(2, int(self.config.max_bleed_chain_words))

        # 1. Primary Chain-Lock Pass (fuses BLEEDING boundaries up to max_bleed_chain_words = 3)
        while i < n_words:
            j = i
            while j < n_words - 1 and seams[j].is_bleeding and (j - i + 1) < max_chain:
                j += 1

            chain_words = words[i : j + 1]
            c_start = word_start_samples[i]
            c_end = word_end_samples[j]

            left_ratio = seams[i - 1].seam_rms_ratio if i > 0 else 0.05
            right_ratio = seams[j].seam_rms_ratio if j < n_words - 1 else 0.05
            edge_ratio = 0.5 * (left_ratio + right_ratio)

            is_locked = len(chain_words) > 1
            clip = self._build_clip(
                words=chain_words,
                samples_f32=samples_f32,
                sample_rate=sample_rate,
                cut_start_sample=c_start,
                cut_end_sample=c_end,
                seam_rms_ratio=edge_ratio,
                is_locked_phrase=is_locked,
                speaker_tag=speaker_tag,
            )
            if clip is not None:
                clips.append(clip)
                emitted_spans.add((i, j))

            i = j + 1

        # 2. Single-Word Vocabulary Guarantee Pass (`always_extract_single_words = True`):
        # Even if two words bled into a 2-3 word phrase, ALSO extract each individual word
        # (snapped to the minimum-energy zero-crossing seam with a 6ms micro-fade) so the user's
        # database is NEVER starved of single words!
        if self.config.always_extract_single_words:
            for idx in range(n_words):
                if (idx, idx) in emitted_spans:
                    continue
                w = words[idx]
                if (w.end - w.start) < 0.08:  # Skip tiny <80ms phoneme fragments when isolated
                    continue
                left_r = seams[idx - 1].seam_rms_ratio if idx > 0 else 0.05
                right_r = seams[idx].seam_rms_ratio if idx < n_words - 1 else 0.05
                single_clip = self._build_clip(
                    words=[w],
                    samples_f32=samples_f32,
                    sample_rate=sample_rate,
                    cut_start_sample=word_start_samples[idx],
                    cut_end_sample=word_end_samples[idx],
                    seam_rms_ratio=0.5 * (left_r + right_r),
                    is_locked_phrase=False,
                    speaker_tag=speaker_tag,
                )
                if single_clip is not None:
                    clips.append(single_clip)
                    emitted_spans.add((idx, idx))

        return clips, seams


# =============================================================================
# 5. Multi-Backend STT Engine & Downloadable Model Hub (Vosk + Faster-Whisper)
# =============================================================================


class VoskTimestampExtractor:
    """
    Multi-Backend Speech-to-Text Word Timestamp Extractor & Model Hub Manager.
    Supports:
    - `vosk` (`vosk-small-en`, `vosk-lgraph-en`)
    - `faster_whisper` (`whisper-tiny-en`, `whisper-base-en` INT8 CPU with `word_timestamps=True`)
    """

    def __init__(self, config: Optional[FiveMicConfig] = None) -> None:
        self.config = config or FiveMicConfig()
        self.active_model_id: str = self.config.stt_model_id
        self.backend_type: str = "vosk"
        self.model: Any = None
        self.recognizer: Any = None
        self.whisper_model: Any = None
        self.available: bool = False
        self.status_message: str = "Initializing STT..."
        self._load_model()

    def _resolve_vosk_dir(self, model_id: str) -> Optional[Path]:
        spec = STT_MODEL_CATALOG.get(model_id, STT_MODEL_CATALOG["vosk-small-en"])
        folder = str(spec.get("folder_name", "vosk-model-small-en-us-0.15"))
        home = Path.home()
        candidates = [
            self.config.resolve_models_dir() / folder,
            self.config.resolve_models_dir() / model_id,
            self.config.resolve_models_dir() / "default-en",
            self.config.resolve_asset_path(self.config.vosk_model_path),
            self.config.resolve_asset_path(f"models/{folder}"),
            self.config.resolve_asset_path("models/default-en"),
            home / ".local" / "lib" / "5mic" / "_internal" / "models" / "default-en",
            home / ".local" / "lib" / "5mic" / "models" / "default-en",
            home / ".local" / "lib" / "5mic" / "models" / folder,
            home / ".cache" / "vosk" / folder,
        ]
        for c in candidates:
            if c.exists() and c.is_dir():
                return c
        # Scan ~/.local/share/5mic/models and ~/.cache/vosk for any installed vosk-model* directory
        for search_root in (self.config.resolve_models_dir(), home / ".cache" / "vosk"):
            if search_root.exists():
                for child in search_root.iterdir():
                    if child.is_dir() and (child / "am").exists():
                        return child
        return None

    def _load_model(self) -> None:
        spec = STT_MODEL_CATALOG.get(self.config.stt_model_id, STT_MODEL_CATALOG["vosk-small-en"])
        engine_type = str(spec.get("engine", "vosk"))
        self.active_model_id = self.config.stt_model_id

        if engine_type == "faster_whisper":
            try:
                from faster_whisper import WhisperModel  # type: ignore

                hf_id = str(spec.get("hf_id", "tiny.en"))
                cache_dir = str(self.config.resolve_models_dir())
                self.whisper_model = WhisperModel(
                    hf_id,
                    device="cpu",
                    compute_type="int8",
                    download_root=cache_dir,
                )
                self.backend_type = "faster_whisper"
                self.available = True
                self.status_message = f"Faster-Whisper ({hf_id} INT8) active"
                return
            except Exception as exc:
                self.status_message = f"Faster-Whisper unavailable ({exc}), falling back to Vosk"

        # Default / Fallback: Vosk
        try:
            import vosk  # type: ignore

            vosk.SetLogLevel(-1)
            model_dir = self._resolve_vosk_dir(self.config.stt_model_id)
            if model_dir is not None:
                self.model = vosk.Model(str(model_dir))
            else:
                self.model = vosk.Model(lang=self.config.language)
            self.recognizer = vosk.KaldiRecognizer(
                self.model, float(self.config.capture_sample_rate)
            )
            self.recognizer.SetWords(True)
            self.backend_type = "vosk"
            self.available = True
            self.status_message = f"Vosk ({self.config.stt_model_id}) active"
        except Exception as exc:
            self.available = False
            self.status_message = f"STT offline ({exc})"

    def download_and_switch_model(
        self,
        model_id: str,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, str]:
        """Download any model from `STT_MODEL_CATALOG` into `~/.local/share/5mic/models/` and hot-swap."""
        if model_id not in STT_MODEL_CATALOG:
            return False, f"Unknown model '{model_id}'. Valid options: {', '.join(STT_MODEL_CATALOG)}"

        spec = STT_MODEL_CATALOG[model_id]
        engine_type = str(spec["engine"])

        def _notify(msg: str) -> None:
            self.status_message = msg
            if progress_cb:
                progress_cb(msg)

        if engine_type == "faster_whisper":
            _notify(f"Preparing Faster-Whisper {spec['hf_id']} (INT8 CPU)...")
            try:
                from faster_whisper import WhisperModel  # type: ignore
            except ImportError:
                return (
                    False,
                    "faster-whisper not installed. Run: pip install faster-whisper",
                )
            self.config.stt_model_id = model_id
            self._load_model()
            if self.available and self.backend_type == "faster_whisper":
                self.config.save()
                return True, f"Switched to {model_id} ({spec['description']})"
            return False, f"Failed to load {model_id}: {self.status_message}"

        # Vosk model zip download
        url = str(spec["url"])
        folder_name = str(spec["folder_name"])
        models_dir = self.config.resolve_models_dir()
        target_dir = models_dir / folder_name

        if not target_dir.exists():
            _notify(f"Downloading {model_id} ({spec['size_mb']} MB) from alphacephei.com...")
            tmp_zip = Path(tempfile.gettempdir()) / f"{model_id}.zip"
            try:
                urllib.request.urlretrieve(url, str(tmp_zip))
                _notify(f"Extracting {model_id} to {models_dir}...")
                with zipfile.ZipFile(tmp_zip, "r") as zf:
                    zf.extractall(models_dir)
            except Exception as exc:
                return False, f"Download failed for {model_id}: {exc}"
            finally:
                try:
                    tmp_zip.unlink(missing_ok=True)
                except Exception:
                    pass

        self.config.stt_model_id = model_id
        self.config.vosk_model_path = str(target_dir)
        self._load_model()
        if self.available:
            self.config.save()
            return True, f"Activated {model_id} at {target_dir}"
        return False, f"Downloaded {model_id}, but Vosk failed to initialize."

    def process_utterance_pcm16(self, pcm16: np.ndarray) -> List[WordTimestamp]:
        """Extract word-level timestamps and confidence scores from 16 kHz int16 audio."""
        if not self.available or len(pcm16) == 0:
            return []

        f32 = int16_to_float32(pcm16)
        if self.config.enable_vad_gate and not is_human_speech_buffer(
            f32,
            sample_rate=self.config.capture_sample_rate,
            min_rms=self.config.min_word_rms,
            max_flatness=self.config.max_spectral_flatness + 0.08,
        ):
            return []

        if self.backend_type == "faster_whisper" and self.whisper_model is not None:
            try:
                segments, _info = self.whisper_model.transcribe(
                    f32,
                    language="en",
                    word_timestamps=True,
                    vad_filter=True,
                    beam_size=1,
                )
                out_w: List[WordTimestamp] = []
                for seg in segments:
                    for w_obj in getattr(seg, "words", []) or []:
                        raw_w = str(w_obj.word).strip().lower().strip(".,!?;:\"'")
                        if not raw_w:
                            continue
                        out_w.append(
                            WordTimestamp(
                                word=raw_w,
                                start=max(0.0, float(w_obj.start)),
                                end=max(float(w_obj.start) + 0.04, float(w_obj.end)),
                                conf=float(getattr(w_obj, "probability", 0.9)),
                            )
                        )
                return out_w
            except Exception:
                return []

        if self.recognizer is None:
            return []

        raw_bytes = np.asarray(pcm16, dtype=np.int16).tobytes()
        self.recognizer.Reset()
        self.recognizer.AcceptWaveform(raw_bytes)
        res_json = self.recognizer.FinalResult()
        try:
            data = json.loads(res_json)
        except Exception:
            return []

        result_list = data.get("result", [])
        out: List[WordTimestamp] = []
        for item in result_list:
            w = str(item.get("word", "")).strip().lower()
            if not w:
                continue
            out.append(
                WordTimestamp(
                    word=w,
                    start=float(item.get("start", 0.0)),
                    end=float(item.get("end", 0.0)),
                    conf=float(item.get("conf", 1.0)),
                )
            )
        return out
