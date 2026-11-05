"""
config.py — Cross-platform configuration, Model Hub catalog, and TOML settings manager for 5mic v2.0.
"""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import tomllib
except ImportError:  # pragma: no cover
    try:
        import tomli as tomllib  # type: ignore
    except ImportError:
        tomllib = None  # type: ignore


APP_NAME = "5mic"
APP_VERSION = "2.0.0"

AUDIO_FORMAT_SPECS: Dict[str, Dict[str, int | str]] = {
    "ulaw_12k": {
        "sample_rate": 12000,
        "bytes_per_sample": 1,
        "encoding": "ulaw",
        "label": "12 kHz 8-bit u-Law (12 KB/s)",
    },
    "ulaw_8k": {
        "sample_rate": 8000,
        "bytes_per_sample": 1,
        "encoding": "ulaw",
        "label": "8 kHz 8-bit u-Law (8 KB/s)",
    },
    "pcm_16k": {
        "sample_rate": 16000,
        "bytes_per_sample": 2,
        "encoding": "pcm16",
        "label": "16 kHz 16-bit Linear PCM (32 KB/s)",
    },
}

VOICE_MODES: Dict[str, str] = {
    "normal": "Natural Match (Cleanest Seams)",
    "low_pitch": "Low Pitch (< 125 Hz)",
    "high_pitch": "High Pitch (> 185 Hz)",
    "victim_lock": "Victim Lock (Last Speaker)",
    "chaos": "Chaos (Max Speaker Jump)",
}

FX_MODES: Dict[str, str] = {
    "clean": "Clean (Unmodified Concatenation)",
    "radio": "Radio (Walkie-Talkie Squelch + Warm Drive)",
    "scratch": "Scratch (Vinyl Micro-Scrubbing at Seams)",
    "corrupt": "Corruptify (Glitch Stutter + Ring-Mod + Bitcrush)",
}

# Built-in Downloadable STT Model Catalog (selectable from TUI, GUI, or CLI)
STT_MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    "vosk-small-en": {
        "engine": "vosk",
        "size_mb": 40,
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
        "folder_name": "vosk-model-small-en-us-0.15",
        "description": "Vosk Small EN (40 MB) — Ultra-fast CPU, lowest RAM (~80 MB)",
    },
    "vosk-lgraph-en": {
        "engine": "vosk",
        "size_mb": 128,
        "url": "https://alphacephei.com/vosk/models/vosk-model-en-us-0.22-lgraph.zip",
        "folder_name": "vosk-model-en-us-0.22-lgraph",
        "description": "Vosk LGraph EN (128 MB) — 2.5x higher accuracy on fast/accented speech",
    },
    "whisper-tiny-en": {
        "engine": "faster_whisper",
        "size_mb": 75,
        "hf_id": "tiny.en",
        "description": "Faster-Whisper Tiny.en (75 MB INT8) — High accuracy on YouTube/Discord audio",
    },
    "whisper-base-en": {
        "engine": "faster_whisper",
        "size_mb": 145,
        "hf_id": "base.en",
        "description": "Faster-Whisper Base.en (145 MB INT8) — Best transcription quality on CPU",
    },
}


def get_base_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent.parent


def get_user_data_dir() -> Path:
    env_override = os.environ.get("FIVEMIC_DATA_DIR")
    if env_override:
        path = Path(env_override).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    system = platform.system()
    if system == "Windows":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else (Path.home() / "AppData" / "Roaming")
        path = base / APP_NAME
    elif system == "Darwin":
        path = Path.home() / "Library" / "Application Support" / APP_NAME
    else:
        xdg_data = os.environ.get("XDG_DATA_HOME")
        base = Path(xdg_data) if xdg_data else (Path.home() / ".local" / "share")
        path = base / APP_NAME

    path.mkdir(parents=True, exist_ok=True)
    return path


def get_user_config_dir() -> Path:
    env_override = os.environ.get("FIVEMIC_CONFIG_DIR")
    if env_override:
        path = Path(env_override).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    system = platform.system()
    if system == "Windows":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else (Path.home() / "AppData" / "Roaming")
        path = base / APP_NAME
    elif system == "Darwin":
        path = Path.home() / "Library" / "Preferences" / APP_NAME
    else:
        xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg_cfg) if xdg_cfg else (Path.home() / ".config")
        path = base / APP_NAME

    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass
class FiveMicConfig:
    """Master configuration schema for 5mic v2.0."""

    # Model & STT settings
    language: str = "en-us"
    stt_model_id: str = "vosk-small-en"
    vosk_model_path: str = "models/default-en"
    embedding_model_name: str = "minishlab/potion-base-8M"
    starter_pack_path: str = "assets/starter_pack.bin"
    min_word_confidence: float = 0.68  # Rejects low-confidence misheard gibberish (< 68%)

    # Audio Capture, Dual-Output Self-Monitor & Half-Duplex Guard
    capture_sample_rate: int = 16000
    audio_format: str = "ulaw_12k"
    virtual_mic_name: str = "MimicMic"
    split_voice_sink_name: str = "MimicVoiceCapture"
    create_split_voice_sink: bool = False
    monitor_self: bool = True  # Play stitched output to user's headphones AND MimicMic safely!
    monitor_volume: float = 0.90
    half_duplex_cooldown_ms: float = 260.0  # 260ms drain window prevents speaker monitor from ever re-recording

    # Coarticulation & Word-Bleed Slicer Thresholds (Tuned from real telemetry)
    silence_gap_ms: float = 12.0  # >12ms gap = CLEAN cut
    seam_window_ms: float = 20.0
    seam_rms_threshold: float = 0.48  # <0.48 seam dip = CLEAN cut (prevents over-locking 5-word chains)
    max_bleed_chain_words: int = 3  # Cap bleed chains to 3 words max so phrases stay reusable
    always_extract_single_words: bool = True  # Always save individual 1-word cuts alongside phrases
    also_emit_sub_ngrams: bool = False  # Disabled by default to prevent overlapping sub-phrase echoes

    # VAD, Bandpass & Spectral Flatness Gate
    enable_vad_gate: bool = True
    enable_bandpass_filter: bool = True
    bandpass_low_hz: float = 300.0
    bandpass_high_hz: float = 3400.0
    max_spectral_flatness: float = 0.42
    min_word_rms: float = 0.008

    # Arena Storage & Deduplication
    max_arena_mb: int = 200
    max_slots_per_phrase: int = 5
    use_ram_disk_if_available: bool = False

    # Stitcher Brain, Voice Modes & FX Rack
    voice_mode: str = "normal"
    fx_mode: str = "clean"  # "clean" | "radio" | "scratch" | "corrupt"
    fx_intensity: float = 0.35
    low_pitch_cutoff_hz: float = 125.0
    high_pitch_cutoff_hz: float = 185.0
    semantic_similarity_cutoff: float = 0.65  # Stricter semantic cutoff prevents random phrase substitution
    use_starter_pack_fallback: bool = True
    target_rms: float = 0.16
    max_gain_boost: float = 3.2
    crossfade_ms: float = 18.0  # 18ms phase-aligned equal-power Hann crossfade
    locked_victim_id: Optional[str] = None

    # Bridges & Hotkeys
    udp_host: str = "127.0.0.1"
    udp_port: int = 9999
    minecraft_chat_prefix: str = ".m "
    quick_type_hotkey: str = "<Alt>+<space>"
    ptt_hotkey: str = "<Control>+<Shift>+v"

    # UI & Overlay Preferences
    launch_pill_with_tui: bool = True
    pill_always_on_top: bool = True
    pill_opacity: float = 0.95
    pill_width: int = 540
    pill_height: int = 68
    theme_accent: str = "#FF5500"  # Industrial Signal Orange

    @property
    def max_arena_bytes(self) -> int:
        return int(self.max_arena_mb) * 1024 * 1024

    @property
    def format_spec(self) -> Dict[str, int | str]:
        return AUDIO_FORMAT_SPECS.get(self.audio_format, AUDIO_FORMAT_SPECS["ulaw_12k"])

    @property
    def arena_sample_rate(self) -> int:
        return int(self.format_spec["sample_rate"])

    @property
    def arena_encoding(self) -> str:
        return str(self.format_spec["encoding"])

    def resolve_data_dir(self) -> Path:
        if self.use_ram_disk_if_available and platform.system() == "Linux":
            shm = Path("/dev/shm")
            if shm.exists() and os.access(shm, os.W_OK):
                p = shm / f"{APP_NAME}_{os.getuid()}"
                p.mkdir(parents=True, exist_ok=True)
                return p
        return get_user_data_dir()

    def resolve_models_dir(self) -> Path:
        d = get_user_data_dir() / "models"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def resolve_arena_path(self) -> Path:
        return self.resolve_data_dir() / "audio_arena.pcm"

    def resolve_db_path(self) -> Path:
        return self.resolve_data_dir() / "clips.db"

    def resolve_asset_path(self, relative_or_abs: str) -> Path:
        p = Path(relative_or_abs).expanduser()
        if p.is_absolute() and p.exists():
            return p
        candidate = get_base_dir() / relative_or_abs
        if candidate.exists():
            return candidate
        user_candidate = get_user_data_dir() / relative_or_abs
        return user_candidate if user_candidate.exists() else candidate

    def to_toml_string(self) -> str:
        lines = [
            "# =============================================================================",
            "# 5mic v2.0 — Real-Time Voice Mimic Engine Configuration (config.toml)",
            "# =============================================================================",
            "",
            "[model]",
            f'language = "{self.language}"',
            f'stt_model_id = "{self.stt_model_id}" # Options: "vosk-small-en", "vosk-lgraph-en", "whisper-tiny-en", "whisper-base-en"',
            f'vosk_model_path = "{self.vosk_model_path}"',
            f'embedding_model_name = "{self.embedding_model_name}"',
            f'starter_pack_path = "{self.starter_pack_path}"',
            f"min_word_confidence = {self.min_word_confidence}",
            "",
            "[audio]",
            f"capture_sample_rate = {self.capture_sample_rate}",
            f'audio_format = "{self.audio_format}" # Options: "ulaw_12k", "ulaw_8k", "pcm_16k"',
            f'virtual_mic_name = "{self.virtual_mic_name}"',
            f'split_voice_sink_name = "{self.split_voice_sink_name}"',
            f"create_split_voice_sink = {'true' if self.create_split_voice_sink else 'false'}",
            f"monitor_self = {'true' if self.monitor_self else 'false'}",
            f"monitor_volume = {self.monitor_volume}",
            f"half_duplex_cooldown_ms = {self.half_duplex_cooldown_ms}",
            "",
            "[slicer]",
            f"silence_gap_ms = {self.silence_gap_ms}",
            f"seam_window_ms = {self.seam_window_ms}",
            f"seam_rms_threshold = {self.seam_rms_threshold}",
            f"max_bleed_chain_words = {self.max_bleed_chain_words}",
            f"always_extract_single_words = {'true' if self.always_extract_single_words else 'false'}",
            f"also_emit_sub_ngrams = {'true' if self.also_emit_sub_ngrams else 'false'}",
            f"enable_vad_gate = {'true' if self.enable_vad_gate else 'false'}",
            f"enable_bandpass_filter = {'true' if self.enable_bandpass_filter else 'false'}",
            f"bandpass_low_hz = {self.bandpass_low_hz}",
            f"bandpass_high_hz = {self.bandpass_high_hz}",
            f"max_spectral_flatness = {self.max_spectral_flatness}",
            f"min_word_rms = {self.min_word_rms}",
            "",
            "[storage]",
            f"max_arena_mb = {self.max_arena_mb}",
            f"max_slots_per_phrase = {self.max_slots_per_phrase}",
            f"use_ram_disk_if_available = {'true' if self.use_ram_disk_if_available else 'false'}",
            "",
            "[stitcher]",
            f'voice_mode = "{self.voice_mode}" # Options: "normal", "low_pitch", "high_pitch", "victim_lock", "chaos"',
            f'fx_mode = "{self.fx_mode}" # Options: "clean", "radio", "scratch", "corrupt"',
            f"fx_intensity = {self.fx_intensity}",
            f"low_pitch_cutoff_hz = {self.low_pitch_cutoff_hz}",
            f"high_pitch_cutoff_hz = {self.high_pitch_cutoff_hz}",
            f"semantic_similarity_cutoff = {self.semantic_similarity_cutoff}",
            f"use_starter_pack_fallback = {'true' if self.use_starter_pack_fallback else 'false'}",
            f"target_rms = {self.target_rms}",
            f"max_gain_boost = {self.max_gain_boost}",
            f"crossfade_ms = {self.crossfade_ms}",
            f'locked_victim_id = "{self.locked_victim_id or ""}"',
            "",
            "[bridges]",
            f'udp_host = "{self.udp_host}"',
            f"udp_port = {self.udp_port}",
            f'minecraft_chat_prefix = "{self.minecraft_chat_prefix}"',
            f'quick_type_hotkey = "{self.quick_type_hotkey}"',
            f'ptt_hotkey = "{self.ptt_hotkey}"',
            "",
            "[ui]",
            f"launch_pill_with_tui = {'true' if self.launch_pill_with_tui else 'false'}",
            f"pill_always_on_top = {'true' if self.pill_always_on_top else 'false'}",
            f"pill_opacity = {self.pill_opacity}",
            f"pill_width = {self.pill_width}",
            f"pill_height = {self.pill_height}",
            f'theme_accent = "{self.theme_accent}"',
            "",
        ]
        return "\n".join(lines)

    def save(self, path: Optional[Path] = None) -> Path:
        target = path or (get_user_config_dir() / "config.toml")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_toml_string(), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "FiveMicConfig":
        cfg = cls()
        candidates = []
        if path:
            candidates.append(Path(path))
        candidates.append(Path.cwd() / "config.toml")
        candidates.append(get_user_config_dir() / "config.toml")
        candidates.append(get_base_dir() / "config.default.toml")

        chosen: Optional[Path] = None
        for c in candidates:
            if c.exists() and c.is_file():
                chosen = c
                break

        if chosen is None or tomllib is None:
            return cfg

        try:
            raw = tomllib.loads(chosen.read_text(encoding="utf-8"))
        except Exception:
            return cfg

        flat: Dict[str, Any] = {}
        for k, v in raw.items():
            if isinstance(v, dict):
                flat.update(v)
            else:
                flat[k] = v

        valid_fields = {f.name for f in cfg.__dataclass_fields__.values()}
        for key, value in flat.items():
            if key in valid_fields:
                if key == "locked_victim_id" and value == "":
                    setattr(cfg, key, None)
                else:
                    setattr(cfg, key, value)
        return cfg
