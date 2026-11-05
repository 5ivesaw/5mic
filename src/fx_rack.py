"""
fx_rack.py — Real-Time DSP Voice Effects & "Corruptify" Filter Rack for 5mic v2.0.

Inspired by proximity-chat mimic creators (Bumblebee radio / soundboard scratch / glitch mimic):
1. `clean`: Pure phase-aligned concatenative synthesis.
2. `radio`: Walkie-talkie / military radio bandpass + subtle PTT squelch click at seams + warm saturation.
3. `scratch`: Vinyl/tape micro-scrubbing DJ scratch bursts on selected chunk transitions.
4. `corrupt`: Unhinged skinwalker/mimic corruption — randomly applies micro-stutter repeats,
   sample-rate bitcrushing, ring-modulation metallic shimmer, and micro-pitch jumps on chunks.
"""

from __future__ import annotations

from typing import Optional
import numpy as np


def apply_radio_fx(
    samples_f32: np.ndarray,
    sample_rate: int = 16000,
    intensity: float = 0.35,
) -> np.ndarray:
    """
    Walkie-Talkie / Radio Squelch effect:
    - Narrowband 400 Hz – 2,900 Hz telecom filter
    - Warm asymmetric soft-clipping saturation
    - Short 4ms static squelch tail at start/end
    """
    if len(samples_f32) < 32:
        return samples_f32.copy()

    n = len(samples_f32)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    spec = np.fft.rfft(samples_f32)
    mask = ((freqs >= 380.0) & (freqs <= 2900.0)).astype(np.float32)
    filtered = np.fft.irfft(spec * mask, n=n).astype(np.float32)

    drive = 1.0 + 2.2 * float(np.clip(intensity, 0.0, 1.0))
    driven = np.tanh(filtered * drive) * 0.85

    # Add tiny 4ms radio squelch burst at tail
    sq_len = min(n // 6, int(sample_rate * 0.005))
    if sq_len > 4:
        rng = np.random.default_rng(seed=len(samples_f32))
        burst = rng.uniform(-0.08, 0.08, sq_len).astype(np.float32) * float(intensity)
        driven[-sq_len:] = np.clip(driven[-sq_len:] + burst, -0.95, 0.95)

    return driven.astype(np.float32)


def apply_scratch_fx(
    samples_f32: np.ndarray,
    sample_rate: int = 16000,
    intensity: float = 0.35,
    chunk_index: int = 0,
) -> np.ndarray:
    """
    DJ Vinyl / Soundboard Rewind Scratch effect:
    On selected chunks, takes the first 35-55ms syllable onset and plays a rapid
    forward-reverse-forward pitch-ramped micro-scratch before the word plays out.
    """
    n = len(samples_f32)
    min_len = int(sample_rate * 0.10)
    if n < min_len:
        return samples_f32.copy()

    # Trigger scratch on ~40% of chunks deterministically or by intensity
    if (chunk_index % 3) != 1 and intensity < 0.75:
        return samples_f32.copy()

    slice_len = min(n // 3, int(sample_rate * 0.045))
    head = samples_f32[:slice_len]

    # Pitch-up speed-scrub (1.5x speed forward + 1.5x speed reverse)
    idx_fast = np.linspace(0, slice_len - 1, max(8, int(slice_len * 0.65))).astype(np.int32)
    scrub_fwd = head[idx_fast]
    scrub_rev = scrub_fwd[::-1] * 0.85

    # Tiny 2ms envelope on scrub edges to avoid hard click
    taper = min(16, len(scrub_fwd) // 4)
    if taper > 2:
        win = np.linspace(0.0, 1.0, taper, dtype=np.float32)
        scrub_fwd[:taper] *= win
        scrub_rev[-taper:] *= win[::-1]

    out = np.concatenate([scrub_fwd, scrub_rev, samples_f32])
    return out.astype(np.float32)


def apply_corrupt_fx(
    samples_f32: np.ndarray,
    sample_rate: int = 16000,
    intensity: float = 0.35,
    chunk_index: int = 0,
) -> np.ndarray:
    """
    "Corruptify" Skinwalker / Malfunctioning AI Mimic effect:
    Combines:
    1. Micro-stutter glitch repeat on initial consonant/vowel (30ms x 2)
    2. Subtle ring-modulation metallic carrier (55 Hz / 90 Hz sub-harmonic tremor)
    3. Sample-and-hold decimation (retro 6-bit / 6 kHz digital crunch)
    """
    n = len(samples_f32)
    if n < 64:
        return samples_f32.copy()

    x = samples_f32.copy()
    amt = float(np.clip(intensity, 0.1, 1.0))

    # 1. Sample-and-hold decimation + quantization (bitcrush)
    hold_step = 2 if amt < 0.6 else 3
    if hold_step > 1:
        decimated = x[::hold_step]
        x = np.repeat(decimated, hold_step)[:n]
    levels = 48.0 if amt < 0.6 else 24.0
    x = np.round(x * levels) / levels

    # 2. Subtle ring-modulation tremor on every other chunk
    if (chunk_index % 2) == 0:
        t = np.arange(n, dtype=np.float32) / float(sample_rate)
        mod_freq = 62.0 if (chunk_index % 4 == 0) else 88.0
        ring = 1.0 - (0.28 * amt) + (0.28 * amt) * np.sin(2.0 * np.pi * mod_freq * t)
        x = (x * ring).astype(np.float32)

    # 3. Glitch micro-stutter on every 3rd chunk
    stutter_len = int(sample_rate * 0.032)
    if (chunk_index % 3) == 2 and n > stutter_len * 3:
        stutter = x[:stutter_len] * 0.9
        x = np.concatenate([stutter, stutter, x])

    return np.clip(x, -0.96, 0.96).astype(np.float32)


def process_chunk_fx(
    samples_f32: np.ndarray,
    fx_mode: str = "clean",
    sample_rate: int = 16000,
    intensity: float = 0.35,
    chunk_index: int = 0,
) -> np.ndarray:
    """Apply the selected FX Rack mode to a decoded audio chunk prior to seam crossfading."""
    mode = (fx_mode or "clean").lower().strip()
    if mode == "clean" or len(samples_f32) == 0:
        return samples_f32
    if mode == "radio":
        return apply_radio_fx(samples_f32, sample_rate=sample_rate, intensity=intensity)
    if mode == "scratch":
        return apply_scratch_fx(
            samples_f32, sample_rate=sample_rate, intensity=intensity, chunk_index=chunk_index
        )
    if mode == "corrupt":
        return apply_corrupt_fx(
            samples_f32, sample_rate=sample_rate, intensity=intensity, chunk_index=chunk_index
        )
    return samples_f32
