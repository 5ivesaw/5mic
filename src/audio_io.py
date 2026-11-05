"""
audio_io.py — Cross-Platform Desktop Loopback Capture, Dual-Output Self-Monitor & Anti-Feedback Router (v2.0).

v2.0 Critical Fixes from Live Telemetry (`sawa.txt`):
1. `cleanup_rogue_loopbacks()`:
   - Automatically detects and unloads ANY PipeWire/PulseAudio `module-loopback` involving `MimicMic` on startup.
   - Eliminates the hardware infinite feedback loop ("machine noise brrrrrrr getting louder and louder") caused by
     external `pactl load-module module-loopback` commands.
2. Zero-Feedback Dual-Output Playback (`play_stitched_result`):
   - While `HalfDuplexGuard` locks capture off (`is_transmitting = True` + `260ms` post-playback drain),
     plays the stitched voice to **BOTH**:
     a) `MimicMic` (so Discord, Roblox, VRChat, and Minecraft hear your stitched voice on your virtual mic), AND
     b) Your default physical speakers/headphones (so YOU always hear what 5mic says without needing any loopback!).
3. Direct Native Monitor Capture on Linux (`parec --device=<hardware_sink>.monitor`):
   - Automatically locates your real hardware speaker sink (e.g. `alsa_output...analog-stereo.monitor`,
     explicitly ignoring `MimicMic`) and streams low-latency 16 kHz PCM directly into the VAD & Slicer.
4. Live Recording Toggle (`toggle_recording()`, `recording_paused`) & Live VU Meter (`current_input_rms`).
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
import wave
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

from .arena_db import ArenaDatabase
from .config import FiveMicConfig
from .slicer_dsp import (
    CoarticulationSlicer,
    SeamAnalysis,
    SlicedClip,
    VoskTimestampExtractor,
    compute_rms,
    float32_to_int16,
    int16_to_float32,
)
from .stitcher_brain import FrankensteinStitcher, StitchResult


@dataclass
class VirtualMicStatus:
    os_name: str
    is_ready: bool
    device_name: str
    monitor_source: str
    backend: str
    message: str
    linux_module_ids: List[int]


class HalfDuplexGuard:
    """
    Atomic Half-Duplex transmission lock (Trap 4 + Self-Monitor Feedback Fix).
    Blocks incoming loopback capture while stitched audio is playing into `MimicMic` and
    the user's headphones, plus a `260ms` post-playback drain cooldown.
    """

    def __init__(self, cooldown_ms: float = 260.0) -> None:
        self.cooldown_s = cooldown_ms / 1000.0
        self._transmitting = threading.Event()
        self._cooldown_until: float = 0.0
        self._lock = threading.Lock()

    def begin_transmit(self) -> None:
        with self._lock:
            self._transmitting.set()

    def end_transmit(self) -> None:
        with self._lock:
            self._cooldown_until = time.monotonic() + self.cooldown_s
            self._transmitting.clear()

    @property
    def is_blocked(self) -> bool:
        if self._transmitting.is_set():
            return True
        with self._lock:
            return time.monotonic() < self._cooldown_until


class CrossPlatformAudioEngine:
    def __init__(
        self,
        config: FiveMicConfig,
        db: ArenaDatabase,
        slicer: CoarticulationSlicer,
        stitcher: FrankensteinStitcher,
        vosk_extractor: Optional[VoskTimestampExtractor] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.slicer = slicer
        self.stitcher = stitcher
        self.vosk = vosk_extractor or VoskTimestampExtractor(config)
        self.guard = HalfDuplexGuard(cooldown_ms=config.half_duplex_cooldown_ms)

        self._running = threading.Event()
        self._recording_paused = threading.Event()  # When set, capture is paused via hotkey
        self._capture_thread: Optional[threading.Thread] = None
        self._linux_module_ids: List[int] = []
        self._hardware_sink_name: Optional[str] = None
        self._last_seams: List[SeamAnalysis] = []
        self._last_waveform: np.ndarray = np.zeros(1600, dtype=np.float32)
        self.current_input_rms: float = 0.0
        self.last_status_message: str = "Ready"
        self._on_clip_callbacks: List[Callable[[SlicedClip], None]] = []

    def add_on_clip_callback(self, cb: Callable[[SlicedClip], None]) -> None:
        self._on_clip_callbacks.append(cb)

    @property
    def is_recording_active(self) -> bool:
        return self._running.is_set() and not self._recording_paused.is_set()

    def toggle_recording(self) -> bool:
        """Toggle live desktop voice recording ON or OFF (returns True if now recording)."""
        if self._recording_paused.is_set():
            self._recording_paused.clear()
            self.last_status_message = "Recording RESUMED"
            return True
        self._recording_paused.set()
        self.current_input_rms = 0.0
        self.last_status_message = "Recording PAUSED"
        return False

    def toggle_monitor_self(self) -> bool:
        """Toggle hearing stitched output in user's own speakers/headphones."""
        self.config.monitor_self = not self.config.monitor_self
        state = "ON (You + Mic hear output)" if self.config.monitor_self else "OFF (Mic only)"
        self.last_status_message = f"Self-Monitor: {state}"
        return self.config.monitor_self

    @property
    def last_seams(self) -> List[SeamAnalysis]:
        return list(self._last_seams)

    @property
    def last_waveform(self) -> np.ndarray:
        return self._last_waveform.copy()

    # =========================================================================
    # 1. Anti-Feedback Loopback Cleaner & Virtual Microphone Setup
    # =========================================================================

    def cleanup_rogue_loopbacks(self) -> int:
        """
        Detect and unload ANY PipeWire/PulseAudio `module-loopback` that routes to or from `MimicMic`.
        Prevents the runaway acoustic feedback loop (`brrrrrrr`) seen when external loopbacks are loaded.
        """
        if platform.system() != "Linux":
            return 0
        pactl_bin = shutil.which("pactl")
        if not pactl_bin:
            return 0

        removed = 0
        try:
            out = subprocess.run(
                [pactl_bin, "list", "short", "modules"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            ).stdout
            for line in out.splitlines():
                if "module-loopback" in line and (
                    self.config.virtual_mic_name.lower() in line.lower() or "mimic" in line.lower()
                ):
                    parts = line.split()
                    if parts and parts[0].isdigit():
                        subprocess.run(
                            [pactl_bin, "unload-module", parts[0]],
                            capture_output=True,
                            timeout=2,
                            check=False,
                        )
                        removed += 1
        except Exception:
            pass
        return removed

    def _detect_linux_hardware_sink(self) -> str:
        """Find the user's real physical audio output sink (excluding MimicMic)."""
        pactl_bin = shutil.which("pactl")
        if not pactl_bin:
            return "@DEFAULT_SINK@"

        try:
            default_sink = subprocess.run(
                [pactl_bin, "get-default-sink"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            ).stdout.strip()
            if default_sink and self.config.virtual_mic_name.lower() not in default_sink.lower():
                self._hardware_sink_name = default_sink
                return default_sink

            sinks_out = subprocess.run(
                [pactl_bin, "list", "short", "sinks"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            ).stdout
            for line in sinks_out.splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    s_name = parts[1]
                    if self.config.virtual_mic_name.lower() not in s_name.lower():
                        self._hardware_sink_name = s_name
                        return s_name
        except Exception:
            pass
        return "@DEFAULT_SINK@"

    def setup_virtual_mic(self) -> VirtualMicStatus:
        sys_name = platform.system()
        if sys_name == "Linux":
            return self._setup_linux_pipewire_mic()
        if sys_name == "Windows":
            return self._check_windows_vbcable()
        return VirtualMicStatus(
            os_name=sys_name,
            is_ready=False,
            device_name=self.config.virtual_mic_name,
            monitor_source="default",
            backend="unsupported",
            message=f"Platform {sys_name} uses default system audio output.",
            linux_module_ids=[],
        )

    def _setup_linux_pipewire_mic(self) -> VirtualMicStatus:
        pactl_bin = shutil.which("pactl")
        if not pactl_bin:
            return VirtualMicStatus(
                os_name="Linux",
                is_ready=False,
                device_name=self.config.virtual_mic_name,
                monitor_source="default",
                backend="PipeWire/PulseAudio",
                message="pactl not found. Install pulseaudio-utils or pipewire-pulse.",
                linux_module_ids=[],
            )

        # First: destroy any rogue module-loopback modules to guarantee zero feedback loops!
        unloaded_loops = self.cleanup_rogue_loopbacks()
        hw_sink = self._detect_linux_hardware_sink()
        monitor_src = f"{hw_sink}.monitor"

        sink_name = self.config.virtual_mic_name
        try:
            sinks_out = subprocess.run(
                [pactl_bin, "list", "short", "sinks"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            ).stdout
            if sink_name not in sinks_out:
                res1 = subprocess.run(
                    [
                        pactl_bin,
                        "load-module",
                        "module-null-sink",
                        f"sink_name={sink_name}",
                        f"sink_properties=device.description=5mic_Virtual_Speaker_{sink_name}",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                if res1.returncode == 0 and res1.stdout.strip().isdigit():
                    self._linux_module_ids.append(int(res1.stdout.strip()))

                res2 = subprocess.run(
                    [
                        pactl_bin,
                        "load-module",
                        "module-remap-source",
                        f"master={sink_name}.monitor",
                        f"source_name={sink_name}_Source",
                        f"source_properties=device.description={sink_name}",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                if res2.returncode == 0 and res2.stdout.strip().isdigit():
                    self._linux_module_ids.append(int(res2.stdout.strip()))

            # Ensure the user's real speakers remain the default sink so their audio isn't hijacked
            if hw_sink and hw_sink != "@DEFAULT_SINK@":
                subprocess.run(
                    [pactl_bin, "set-default-sink", hw_sink],
                    capture_output=True,
                    timeout=2,
                    check=False,
                )

            extra = f" (cleaned {unloaded_loops} feedback loop)" if unloaded_loops else ""
            msg = f"Mic '{sink_name}' ready | Listening to '{monitor_src}'{extra}"
            self.last_status_message = msg
            return VirtualMicStatus(
                os_name="Linux",
                is_ready=True,
                device_name=sink_name,
                monitor_source=monitor_src,
                backend="PipeWire / PulseAudio",
                message=msg,
                linux_module_ids=list(self._linux_module_ids),
            )
        except Exception as exc:
            return VirtualMicStatus(
                os_name="Linux",
                is_ready=False,
                device_name=sink_name,
                monitor_source=monitor_src,
                backend="PipeWire / PulseAudio",
                message=f"PipeWire setup error: {exc}",
                linux_module_ids=[],
            )

    def cleanup_virtual_mic(self) -> None:
        self.cleanup_rogue_loopbacks()
        if platform.system() == "Linux" and self._linux_module_ids:
            pactl_bin = shutil.which("pactl")
            if pactl_bin:
                for mid in reversed(self._linux_module_ids):
                    subprocess.run(
                        [pactl_bin, "unload-module", str(mid)],
                        capture_output=True,
                        timeout=2,
                        check=False,
                    )
            self._linux_module_ids.clear()

    def _check_windows_vbcable(self) -> VirtualMicStatus:
        try:
            import soundcard as sc  # type: ignore

            def_spk = sc.default_speaker()
            mon_name = def_spk.name if def_spk else "Default WASAPI Loopback"
            for spk in sc.all_speakers():
                if "cable input" in spk.name.lower() or "vb-audio" in spk.name.lower():
                    return VirtualMicStatus(
                        os_name="Windows",
                        is_ready=True,
                        device_name=spk.name,
                        monitor_source=mon_name,
                        backend="WASAPI / VB-Cable",
                        message=f"Connected to '{spk.name}' | Monitoring '{mon_name}'",
                        linux_module_ids=[],
                    )
        except Exception:
            pass

        return VirtualMicStatus(
            os_name="Windows",
            is_ready=False,
            device_name="CABLE Input",
            monitor_source="WASAPI Loopback",
            backend="WASAPI / VB-Cable",
            message="VB-Cable not installed (outputs to speakers; run `5mic setup-mic` for 1-click install).",
            linux_module_ids=[],
        )

    @staticmethod
    def install_vbcable_windows() -> Tuple[bool, str]:
        if platform.system() != "Windows":
            return False, "VB-Cable installer is only for Windows (Linux uses PipeWire natively)."

        vb_url = "https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack43.zip"
        tmp_dir = Path(tempfile.gettempdir()) / "5mic_vbcable_setup"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        zip_path = tmp_dir / "VBCABLE_Driver_Pack43.zip"

        try:
            urllib.request.urlretrieve(vb_url, str(zip_path))
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(tmp_dir)

            installer = tmp_dir / "VBCABLE_Setup_x64.exe"
            if not installer.exists():
                installer = tmp_dir / "VBCABLE_Setup.exe"
            if not installer.exists():
                return False, "Extracted archive did not contain VBCABLE_Setup_x64.exe."

            ret = ctypes.windll.shell32.ShellExecuteW(  # type: ignore[attr-defined]
                None,
                "runas",
                str(installer),
                "-i -h",
                str(tmp_dir),
                1,
            )
            if int(ret) > 32:
                return (
                    True,
                    "VB-Cable silent installation launched! Select 'CABLE Output' as your in-game mic.",
                )
            return False, f"UAC elevation cancelled or failed (code {ret})."
        except Exception as exc:
            return False, f"VB-Cable auto-install error: {exc}"

    # =========================================================================
    # 2. Zero-Feedback Dual-Output Playback (Plays to MimicMic + User Speakers!)
    # =========================================================================

    def play_stitched_result(self, result: StitchResult, blocking: bool = True) -> bool:
        """
        Transmit stitched audio simultaneously to:
        1. `MimicMic` (or `CABLE Input` on Windows) so Discord/Roblox/VRChat players hear it, AND
        2. The user's physical headphones/speakers (when `config.monitor_self == True`) so the user
           hears it immediately!
        Because `self.guard.begin_transmit()` locks off desktop recording during playback + 260ms
        afterward, playing through the user's speakers NEVER causes a feedback loop!
        """
        if len(result.samples_f32) == 0:
            return False

        self._last_waveform = result.samples_f32.copy()

        def _worker() -> bool:
            self.guard.begin_transmit()
            try:
                # 1. Linux Dual-Output via native `paplay` (fastest & most reliable with PipeWire)
                if platform.system() == "Linux":
                    paplay = shutil.which("paplay")
                    if paplay:
                        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                            wav_path = tf.name
                        try:
                            with wave.open(wav_path, "wb") as wf:
                                wf.setnchannels(1)
                                wf.setsampwidth(2)
                                wf.setframerate(result.sample_rate)
                                wf.writeframes(result.samples_int16.tobytes())

                            procs = []
                            # Stream A: Virtual Microphone (MimicMic) for Discord/Roblox/Games
                            p_mic = subprocess.Popen(
                                [paplay, f"--device={self.config.virtual_mic_name}", wav_path],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                            )
                            procs.append(p_mic)

                            # Stream B: User's Real Headphones/Speakers (Self-Monitor)
                            if self.config.monitor_self:
                                hw_sink = self._hardware_sink_name or self._detect_linux_hardware_sink()
                                if hw_sink and hw_sink != self.config.virtual_mic_name:
                                    p_spk = subprocess.Popen(
                                        [paplay, f"--device={hw_sink}", wav_path],
                                        stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL,
                                    )
                                    procs.append(p_spk)

                            for p in procs:
                                try:
                                    p.wait(timeout=15)
                                except Exception:
                                    p.kill()
                            return True
                        finally:
                            try:
                                os.remove(wav_path)
                            except OSError:
                                pass

                # 2. Cross-Platform `soundcard` Dual-Output (Windows WASAPI + Linux fallback)
                try:
                    import soundcard as sc  # type: ignore

                    speakers = sc.all_speakers()
                    default_spk = sc.default_speaker()
                    virtual_spk = None
                    target_key = (
                        self.config.virtual_mic_name.lower()
                        if platform.system() == "Linux"
                        else "cable input"
                    )
                    for spk in speakers:
                        if target_key in spk.name.lower():
                            virtual_spk = spk
                            break

                    data = result.samples_f32.reshape(-1, 1)
                    threads = []
                    if virtual_spk is not None:
                        t_v = threading.Thread(
                            target=lambda: virtual_spk.play(data, samplerate=result.sample_rate),
                            daemon=True,
                        )
                        t_v.start()
                        threads.append(t_v)

                    if self.config.monitor_self and default_spk is not None:
                        if virtual_spk is None or default_spk.name != virtual_spk.name:
                            mon_data = (data * float(self.config.monitor_volume)).astype(np.float32)
                            t_m = threading.Thread(
                                target=lambda: default_spk.play(
                                    mon_data, samplerate=result.sample_rate
                                ),
                                daemon=True,
                            )
                            t_m.start()
                            threads.append(t_m)

                    for t_h in threads:
                        t_h.join(timeout=15)
                    return len(threads) > 0
                except Exception:
                    return False
            finally:
                self.guard.end_transmit()

        if blocking:
            return _worker()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return True

    def say(
        self,
        text: str,
        voice_mode: Optional[str] = None,
        fx_mode: Optional[str] = None,
        play_audio: bool = True,
        blocking: bool = True,
    ) -> StitchResult:
        res = self.stitcher.stitch_sentence(
            text=text,
            voice_mode=voice_mode or self.config.voice_mode,
            fx_mode=fx_mode or self.config.fx_mode,
            output_sample_rate=self.config.capture_sample_rate,
        )
        if play_audio and len(res.samples_f32) > 0:
            self.play_stitched_result(res, blocking=blocking)
        return res

    # =========================================================================
    # 3. Utterance Ingestion & Direct Desktop Monitor Loopback Capture
    # =========================================================================

    def ingest_utterance_audio(
        self,
        pcm_samples: np.ndarray,
        sample_rate: int = 16000,
        words_override: Optional[List] = None,
        speaker_tag: str = "lobby",
    ) -> Tuple[List[SlicedClip], List[SeamAnalysis]]:
        if self.guard.is_blocked or self._recording_paused.is_set():
            return [], []

        if pcm_samples.dtype == np.int16:
            pcm16 = pcm_samples
            f32 = int16_to_float32(pcm_samples)
        else:
            f32 = np.asarray(pcm_samples, dtype=np.float32)
            pcm16 = float32_to_int16(f32)

        self._last_waveform = f32.copy()

        words = (
            words_override
            if words_override is not None
            else self.vosk.process_utterance_pcm16(pcm16)
        )
        if not words:
            return [], []

        clips, seams = self.slicer.slice_utterance(
            pcm_input=f32,
            words=words,
            sample_rate=sample_rate,
            speaker_tag=speaker_tag,
        )
        self._last_seams = seams

        saved_clips: List[SlicedClip] = []
        for clip in clips:
            cid = self.db.insert_clip(clip)
            if cid is not None:
                saved_clips.append(clip)
                for cb in self._on_clip_callbacks:
                    try:
                        cb(clip)
                    except Exception:
                        pass

        return saved_clips, seams

    def start_background_loopback(self) -> bool:
        if self._running.is_set():
            return True
        self._running.set()
        self._capture_thread = threading.Thread(
            target=self._loopback_capture_worker, name="5mic-LoopbackCapture", daemon=True
        )
        self._capture_thread.start()
        return True

    def stop_background_loopback(self) -> None:
        self._running.clear()
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=1.5)

    def _loopback_capture_worker(self) -> None:
        """
        Primary background desktop audio monitor:
        - On Linux: Uses `parec --device=<hardware_sink>.monitor` first (guaranteed to tap the exact
          analog/HDMI/headphone output sink without needing any PipeWire `module-loopback`!).
        - Fallback / Windows: Uses `soundcard.all_microphones(include_loopback=True)` WASAPI loopback.
        """
        if platform.system() == "Linux" and shutil.which("parec"):
            if self._linux_parec_capture_loop():
                return

        self._soundcard_capture_loop()

    def _linux_parec_capture_loop(self) -> bool:
        parec_bin = shutil.which("parec")
        if not parec_bin:
            return False

        hw_sink = self._hardware_sink_name or self._detect_linux_hardware_sink()
        monitor_dev = f"{hw_sink}.monitor" if hw_sink != "@DEFAULT_SINK@" else "@DEFAULT_MONITOR@"
        sr = self.config.capture_sample_rate
        chunk_samples = int(sr * 0.10)  # 100ms = 1600 samples = 3200 bytes
        chunk_bytes = chunk_samples * 2

        try:
            proc = subprocess.Popen(
                [
                    parec_bin,
                    f"--device={monitor_dev}",
                    "--format=s16le",
                    f"--rate={sr}",
                    "--channels=1",
                    "--latency-msec=40",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=chunk_bytes * 2,
            )
        except Exception:
            return False

        active_buffer: List[np.ndarray] = []
        silent_chunks = 0
        max_utterance_chunks = 45  # Flush every 4.5s of continuous speech so YouTube videos slice rapidly!

        try:
            while self._running.is_set():
                if proc.stdout is None:
                    break
                raw = proc.stdout.read(chunk_bytes)
                if not raw or len(raw) < chunk_bytes:
                    break

                # If transmitting or paused, discard incoming bytes immediately so buffer stays drained!
                if self.guard.is_blocked or self._recording_paused.is_set():
                    active_buffer.clear()
                    silent_chunks = 0
                    self.current_input_rms = 0.0
                    continue

                pcm16 = np.frombuffer(raw, dtype=np.int16)
                mono = int16_to_float32(pcm16)
                rms = compute_rms(mono)
                self.current_input_rms = rms

                if rms >= self.config.min_word_rms:
                    active_buffer.append(mono)
                    silent_chunks = 0
                    # If continuous rapid speech (like a YouTube video) hits 4.5s, slice at a low-energy dip
                    if len(active_buffer) >= max_utterance_chunks:
                        full = np.concatenate(active_buffer)
                        active_buffer.clear()
                        self.ingest_utterance_audio(full, sample_rate=sr)
                else:
                    if active_buffer:
                        silent_chunks += 1
                        active_buffer.append(mono)
                        if silent_chunks >= 4:  # 400ms pause -> slice utterance!
                            full = np.concatenate(active_buffer)
                            active_buffer.clear()
                            silent_chunks = 0
                            self.ingest_utterance_audio(full, sample_rate=sr)
            return True
        except Exception:
            return False
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=1)
            except Exception:
                pass

    def _soundcard_capture_loop(self) -> None:
        try:
            import soundcard as sc  # type: ignore

            mics = sc.all_microphones(include_loopback=True)
            loopback_mic = None
            for m in mics:
                name_l = m.name.lower()
                if self.config.virtual_mic_name.lower() in name_l or "mimic" in name_l:
                    continue
                if getattr(m, "isloopback", False) or "monitor" in name_l or "loopback" in name_l:
                    loopback_mic = m
                    break
            if loopback_mic is None and mics:
                for m in mics:
                    if self.config.virtual_mic_name.lower() not in m.name.lower():
                        loopback_mic = m
                        break

            if loopback_mic is None:
                return

            sr = self.config.capture_sample_rate
            chunk_frames = int(sr * 0.10)
            active_buffer: List[np.ndarray] = []
            silent_chunks = 0
            max_utterance_chunks = 45

            with loopback_mic.recorder(samplerate=sr, channels=1) as rec:
                while self._running.is_set():
                    data = rec.record(numframes=chunk_frames)
                    if self.guard.is_blocked or self._recording_paused.is_set():
                        active_buffer.clear()
                        silent_chunks = 0
                        self.current_input_rms = 0.0
                        continue

                    mono = (
                        data[:, 0].astype(np.float32)
                        if data.ndim > 1
                        else data.astype(np.float32)
                    )
                    rms = compute_rms(mono)
                    self.current_input_rms = rms

                    if rms >= self.config.min_word_rms:
                        active_buffer.append(mono)
                        silent_chunks = 0
                        if len(active_buffer) >= max_utterance_chunks:
                            full = np.concatenate(active_buffer)
                            active_buffer.clear()
                            self.ingest_utterance_audio(full, sample_rate=sr)
                    else:
                        if active_buffer:
                            silent_chunks += 1
                            active_buffer.append(mono)
                            if silent_chunks >= 4:
                                full = np.concatenate(active_buffer)
                                active_buffer.clear()
                                silent_chunks = 0
                                self.ingest_utterance_audio(full, sample_rate=sr)
        except Exception:
            while self._running.is_set():
                time.sleep(0.25)

    def voice_puppet_utterance(
        self, mic_pcm16: np.ndarray, voice_mode: Optional[str] = None
    ) -> Optional[StitchResult]:
        words = self.vosk.process_utterance_pcm16(mic_pcm16)
        if not words:
            return None
        phrase = " ".join(w.word for w in words)
        return self.say(phrase, voice_mode=voice_mode, play_audio=True, blocking=True)
