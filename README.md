<div align="center">

<img src="assets/banner.png" alt="5mic v2.0 — Real-Time Coarticulation Slicer & Concatenative Voice Engine" width="100%"/>

<br/>

# **5mic** (`v2.0`)
**Real-Time Coarticulation Slicer & Concatenative Voice Engine for Proximity Chat & Gaming**

[![Build Cross-Platform Releases](https://github.com/5ivesaw/5mic/actions/workflows/release.yml/badge.svg)](https://github.com/5ivesaw/5mic/actions/workflows/release.yml)
[![Platform](https://img.shields.io/badge/platform-Linux%20(PipeWire)%20%7C%20Windows%2010%2F11%20(WASAPI)-18181B?style=flat-square)](#)
[![Latency](https://img.shields.io/badge/stitch%20latency-%3C%2028%20ms-FF5500?style=flat-square)](#)
[![Memory](https://img.shields.io/badge/RAM-%3C%20145%20MB-22C55E?style=flat-square)](#)
[![License: MIT](https://img.shields.io/badge/license-MIT-27272A?style=flat-square)](LICENSE)

</div>

---

## Overview

**5mic** is a low-resource concatenative audio slicer and real-time voice stitcher built for proximity voice chat and voice calls (Discord, Roblox, VRChat, Counter-Strike, Lethal Company, Minecraft). Rather than running heavy neural voice conversion models on the GPU, **5mic** records incoming desktop audio, isolates clean words and coarticulated 2–3 word phrases in real time, indexes them in a memory-mapped 12 kHz 8-bit $\mu$-law arena, and re-stitches those exact voice recordings into new sentences in under 30 milliseconds.

### Key Capabilities in v2.0

1. **Single-Command Unified Workflow (`5mic`)**:
   Running `5mic` with no arguments starts the background desktop audio listener, configures the virtual microphone (`MimicMic`), launches the **Interactive Terminal User Interface (TUI)**, and opens a compact **Floating Mini-Window Overlay**—eliminating the need to run separate terminals for daemon, stats, and playback.
2. **Feedback-Proof Dual-Output Self-Monitoring**:
   When you stitch a sentence, **5mic** engages an atomic Half-Duplex Guard (muting desktop capture during playback plus a 260 ms drain window) while outputting simultaneously to **`MimicMic`** (for your voice chat app) and your **default headphones/speakers** (so you hear every stitched sentence immediately without creating OS loopback feedback loops). On startup, `5mic` also automatically detects and unloads any rogue PipeWire `module-loopback` modules.
3. **Dual Vocabulary Slicer + Per-Word Confidence Gate (`>= 0.68`)**:
   - **Pre-STT Speech VAD Gate**: Filters out silence, background music, and wideband noise (explosions/footsteps via Wiener Spectral Flatness and 300–3,400 Hz formant ratio) before invoking STT.
   - **Confidence Filtering**: Discards low-confidence recognizer hypotheses (`conf < 0.68`) and splits phrase chains cleanly around rejected tokens.
   - **Dual Extraction**: Always extracts zero-crossing snapped **1-word clips** (with a 6 ms raised-cosine micro-taper) alongside natural **2–3 word bleed phrases**, ensuring the stitcher never runs out of single-word building blocks.
4. **Phase-Aligned Equal-Power Hann Crossfading (Zero Seam Beeps / Zero Echo Loops)**:
   - Searches a $\pm 6\text{ ms}$ sliding window at every word boundary for maximum waveform phase correlation before applying a constant-power $\cos^2 / \sin^2$ overlap-add crossfade.
   - Enforces strict word-count alignment and per-sentence clip cooldowns (`used_clip_ids`) so multi-word phrases never repeat in runaway loops.
5. **Downloadable Multi-Backend STT Model Hub**:
   Switch or download speech recognition models live from the TUI (`F6` / `/model`), GUI, or CLI (`5mic model <id>`):
   - `vosk-small-en` (40 MB — ultra-fast CPU, ~80 MB RAM)
   - `vosk-lgraph-en` (128 MB — 2.5x higher accuracy on fast or accented speech)
   - `whisper-tiny-en` (75 MB INT8 CTranslate2 — high accuracy on YouTube/Discord audio)
   - `whisper-base-en` (145 MB INT8 CTranslate2 — highest CPU transcription accuracy)
6. **Real-Time Mimic FX & Corruptify Rack (`src/fx_rack.py`)**:
   Toggle post-processing effects live (`F5` / `/fx`):
   - `clean` — Pure phase-aligned concatenation.
   - `radio` — Walkie-talkie telecom bandpass, warm saturation drive, and PTT squelch tail.
   - `scratch` — DJ vinyl forward/reverse micro-scrubbing at word onsets.
   - `corrupt` — Glitch micro-stutter repeats, sample-and-hold bitcrushing, and ring-modulation tremor.

---

## Quick Start (Zero Setup)

### Linux (PipeWire / PulseAudio)
```bash
git clone https://github.com/5ivesaw/5mic.git
cd 5mic
./install.sh
5mic
```

### Windows (WASAPI / VB-Cable)
```powershell
git clone https://github.com/5ivesaw/5mic.git
cd 5mic
.\install.ps1
5mic
```

---

## Single-Command Interactive TUI (`5mic`)

Running `5mic` in your terminal opens the live split-screen control console:

| Key / Command | Action |
| :--- | :--- |
| **`<Type sentence> + Enter`** | Stitches and speaks the sentence immediately to both your headphones and `MimicMic`. |
| **`F2`** or **`/rec`** | Toggle live desktop audio recording **ON / OFF**. |
| **`F3`** or **`/hear`** | Toggle **Self-Monitor** (hearing output in your own speakers/headphones) **ON / OFF**. |
| **`F4`** or **`/mode [name]`** | Cycle Voice Mode (`normal`, `low_pitch`, `high_pitch`, `victim_lock`, `chaos`). |
| **`F5`** or **`/fx [name]`** | Cycle DSP FX Rack (`clean`, `radio`, `scratch`, `corrupt`). |
| **`F6`** or **`/model [id]`** | Cycle, download, and hot-swap STT models from the Model Hub. |
| **`F7`** or **`/pill`** | Show or hide the companion **Floating Mini-Window Overlay**. |
| **`F8`** or **`/clear`** | Wipe all unpinned live clips from `clips.db` without restarting. |
| **`F9`** or **`/demo`** | Auto-stitch and speak 5 scrambled test sentences from your live DB with an **8-second pause** between each. |
| **`/1` .. `/5`** | Speak auto-generated playable sentence #1 through #5 shown in the left pane. |
| **`+` / `-`** or **`/conf 0.72`** | Increase or decrease the minimum word confidence gate (`0.10` – `0.95`). |
| **`/pin <name>`** | Lock the last 60 seconds of recorded clips into a permanent Victim Profile. |
| **`Esc`** or **`/q`** | Exit cleanly and unload virtual microphone modules. |

---

## Direct CLI Subcommands (Optional)

If you prefer scripting individual actions from shell bindings or StreamDeck buttons:

```bash
5mic                       # Launch all-in-one Interactive TUI + Companion Floating Overlay
5mic gui                   # Launch full desktop Studio GUI + Floating Overlay
5mic pill                  # Launch only the compact Floating Mini-Window Overlay
5mic say "hello human"     # Immediately stitch and transmit a sentence (< 30 ms)
5mic demo --gap 8          # Play 5 sentences built from currently recorded live clips (8s gap)
5mic clear                 # Wipe unpinned live clips in clips.db
5mic model vosk-lgraph-en  # Download and activate a higher-accuracy STT model
5mic stats                 # Print SQLite WAL & 200 MB Arena telemetry + 5 playable sentences
```

---

## Architecture & Storage Specifications

| Audio Format | Sample Rate | Bit Depth | Size / Sec | Size / Min | 3-Hour Session (with 5-Slot Dedup) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Standard Desktop Audio | 44.1 kHz | 16-bit Stereo | 176.4 KB/s | 10.58 MB | ~350 MB |
| Raw STT Input | 16 kHz | 16-bit Mono | 32.0 KB/s | 1.92 MB | ~25 MB |
| **`ulaw_12k` (Default)** | **12 kHz** | **8-bit $\mu$-Law** | **12.0 KB/s** | **720 KB** | **~8.5 MB** |
| `ulaw_8k` (Walkie-Talkie) | 8 kHz | 8-bit $\mu$-Law | 8.0 KB/s | 480 KB | ~5.5 MB |

---

## Running Verification Tests

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

---

## License

Released under the [MIT License](LICENSE) by [@5ivesaw](https://github.com/5ivesaw).