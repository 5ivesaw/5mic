"""
main.py — Unified One-Command Entry Router for 5mic v2.0 (TUI + Companion Overlay + Studio GUI + CLI).

Single-Command Usage:
  5mic                          -> Starts background capture, virtual mic, companion floating overlay,
                                   AND opens the full-screen Interactive Terminal UI (TUI) in one terminal!
  5mic tui                      -> Explicitly launch the Interactive Terminal UI (TUI)
  5mic gui                      -> Launch the desktop Studio Control Center + Floating Overlay
  5mic pill                     -> Launch only the compact Floating Overlay Mini-Window
  5mic say "hello im human"     -> Stitch & speak immediately (to both Headphones & MimicMic)
  5mic demo                     -> Speak 5 scrambled test sentences from live DB with 8s gaps
  5mic clear                    -> Wipe unpinned live clips in clips.db without restarting
  5mic model [model_id]         -> List or download/switch STT models (vosk-small-en, vosk-lgraph-en, whisper-tiny-en, whisper-base-en)
  5mic stats                    -> Print live SQLite & Arena telemetry
  5mic daemon                   -> Run headless daemon (for background scripts/systemd)
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.arena_db import ArenaDatabase
    from src.audio_io import CrossPlatformAudioEngine
    from src.config import (
        AUDIO_FORMAT_SPECS,
        FX_MODES,
        STT_MODEL_CATALOG,
        VOICE_MODES,
        FiveMicConfig,
    )
    from src.slicer_dsp import CoarticulationSlicer, VoskTimestampExtractor
    from src.stitcher_brain import FrankensteinStitcher
else:
    from .arena_db import ArenaDatabase
    from .audio_io import CrossPlatformAudioEngine
    from .config import (
        AUDIO_FORMAT_SPECS,
        FX_MODES,
        STT_MODEL_CATALOG,
        VOICE_MODES,
        FiveMicConfig,
    )
    from .slicer_dsp import CoarticulationSlicer, VoskTimestampExtractor
    from .stitcher_brain import FrankensteinStitcher


class LocalUDPBridgeServer:
    """Zero-latency localhost UDP listener (`127.0.0.1:9999`)."""

    def __init__(self, engine: CrossPlatformAudioEngine) -> None:
        self.engine = engine
        self.host = engine.config.udp_host
        self.port = int(engine.config.udp_port)
        self._sock: Optional[socket.socket] = None
        self._running = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        if self._running.is_set():
            return True
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._sock.bind((self.host, self.port))
            self._sock.settimeout(0.5)
            self._running.set()
            self._thread = threading.Thread(
                target=self._serve_loop, name="5mic-UDPServer", daemon=True
            )
            self._thread.start()
            return True
        except Exception:
            return False

    def _serve_loop(self) -> None:
        while self._running.is_set() and self._sock is not None:
            try:
                data, addr = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except Exception:
                break

            payload = data.decode("utf-8", errors="ignore").strip()
            if not payload:
                continue

            mode_override: Optional[str] = None
            fx_override: Optional[str] = None
            text = payload
            if payload.startswith("{"):
                try:
                    obj = json.loads(payload)
                    text = str(obj.get("text", "")).strip()
                    mode_override = obj.get("mode")
                    fx_override = obj.get("fx")
                except Exception:
                    pass

            if text:
                res = self.engine.say(
                    text,
                    voice_mode=mode_override,
                    fx_mode=fx_override,
                    play_audio=True,
                    blocking=False,
                )
                reply = json.dumps(
                    {
                        "ok": True,
                        "assembled_text": res.assembled_text,
                        "total_ms": res.total_ms,
                        "chunks": len(res.chunks),
                        "fx_mode": res.fx_mode,
                    }
                ).encode("utf-8")
                try:
                    self._sock.sendto(reply, addr)
                except Exception:
                    pass

    def stop(self) -> None:
        self._running.clear()
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None


def send_udp_say(
    host: str,
    port: int,
    text: str,
    mode: Optional[str] = None,
    fx: Optional[str] = None,
) -> Optional[dict]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.25)
    payload = json.dumps({"text": text, "mode": mode, "fx": fx}).encode("utf-8")
    try:
        sock.sendto(payload, (host, port))
        resp, _ = sock.recvfrom(4096)
        return json.loads(resp.decode("utf-8", errors="ignore"))
    except Exception:
        return None
    finally:
        sock.close()


def build_engine(config: Optional[FiveMicConfig] = None) -> CrossPlatformAudioEngine:
    cfg = config or FiveMicConfig.load()
    db = ArenaDatabase(cfg)
    db.load_starter_pack_file()
    slicer = CoarticulationSlicer(cfg)
    stitcher = FrankensteinStitcher(db, cfg)
    vosk_ext = VoskTimestampExtractor(cfg)
    return CrossPlatformAudioEngine(
        config=cfg,
        db=db,
        slicer=slicer,
        stitcher=stitcher,
        vosk_extractor=vosk_ext,
    )


def _spawn_companion_pill_thread(engine: CrossPlatformAudioEngine):
    """
    Launch the companion Floating Mini-Window Overlay (`PinnableRoundPillOverlay`) in a
    background thread alongside the TUI when a desktop display is available.
    """
    has_display = (
        os.name == "nt"
        or bool(os.environ.get("DISPLAY"))
        or bool(os.environ.get("WAYLAND_DISPLAY"))
    )
    if not has_display:
        return None

    pill_ref = {"instance": None}

    def _gui_worker() -> None:
        try:
            from src.ui_app import PinnableRoundPillOverlay

            pill = PinnableRoundPillOverlay(engine)
            pill_ref["instance"] = pill
            pill.run_mainloop()
        except Exception:
            pass

    t = threading.Thread(target=_gui_worker, name="5mic-CompanionPill", daemon=True)
    t.start()

    def _toggle() -> None:
        inst = pill_ref.get("instance")
        if inst is not None:
            try:
                inst.win.after(
                    0,
                    lambda: (
                        inst.show_and_focus()
                        if inst.win.state() == "withdrawn"
                        else inst.hide_or_unfocus()
                    ),
                )
            except Exception:
                pass

    return _toggle


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="5mic",
        description="5mic v2.0 — All-in-One Real-Time Coarticulation Slicer & Concatenative Voice Engine",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to custom config.toml")
    parser.add_argument("--no-pill", action="store_true", help="Disable companion floating window when in TUI")
    sub = parser.add_subparsers(dest="command")

    # TUI command (default in terminal)
    p_tui = sub.add_parser("tui", help="Launch All-in-One Interactive Terminal UI + Companion Overlay")
    p_tui.add_argument("--mode", choices=list(VOICE_MODES.keys()), default=None)
    p_tui.add_argument("--fx", choices=list(FX_MODES.keys()), default=None)

    # GUI command
    p_gui = sub.add_parser("gui", help="Launch Desktop Studio GUI + Floating Overlay")
    p_gui.add_argument("--mode", choices=list(VOICE_MODES.keys()), default=None)

    # Pill-only command
    p_pill = sub.add_parser("pill", help="Launch only the compact Floating Overlay Mini-Window")
    p_pill.add_argument("--mode", choices=list(VOICE_MODES.keys()), default=None)

    # Daemon command
    p_daemon = sub.add_parser("daemon", help="Run headless background capture and UDP server")
    p_daemon.add_argument("--mode", choices=list(VOICE_MODES.keys()), default=None)
    p_daemon.add_argument("--fx", choices=list(FX_MODES.keys()), default=None)
    p_daemon.add_argument("--format", choices=list(AUDIO_FORMAT_SPECS.keys()), default=None)
    p_daemon.add_argument("--port", type=int, default=None)

    # Say command
    p_say = sub.add_parser("say", help="Immediately stitch and speak a sentence (<30ms)")
    p_say.add_argument("text", nargs="+", help="Sentence to stitch and transmit")
    p_say.add_argument("--mode", choices=list(VOICE_MODES.keys()), default=None)
    p_say.add_argument("--fx", choices=list(FX_MODES.keys()), default=None)
    p_say.add_argument("--no-play", action="store_true", help="Benchmark stitch without audio out")

    # Demo command (plays 5 scrambled test sentences from live DB with 8s gaps)
    p_demo = sub.add_parser("demo", help="Play 5 test sentences built from recorded clips with 8s gaps")
    p_demo.add_argument("--gap", type=float, default=8.0, help="Seconds between sentences (default: 8.0)")

    # Clear command (wipes live clips without killing daemon)
    sub.add_parser("clear", help="Reset/clear unpinned live clips in clips.db")

    # Model Hub command
    p_model = sub.add_parser("model", help="List or download/switch STT models")
    p_model.add_argument("model_id", nargs="?", default=None, help="Model ID to download and activate")

    # Stats command
    sub.add_parser("stats", help="Print live SQLite clips.db and 200 MB Arena storage stats")

    # Setup virtual mic command
    sub.add_parser("setup-mic", help="Configure PipeWire MimicMic (Linux) or VB-Cable (Windows)")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = FiveMicConfig.load(Path(args.config) if args.config else None)
    if getattr(args, "no_pill", False):
        cfg.launch_pill_with_tui = False

    # Default command: if run in an interactive terminal -> `tui` (all-in-one single command!);
    # if double-clicked from desktop without a terminal -> `gui`
    cmd = args.command
    if cmd is None:
        cmd = "tui" if sys.stdin.isatty() else "gui"

    if cmd == "stats":
        engine = build_engine(cfg)
        st = engine.db.get_stats()
        suggestions = engine.stitcher.suggest_playable_sentences(count=5)
        print("==================================================================")
        print(" 5mic v2.0 — Voice Arena & SQLite WAL Database Telemetry")
        print("==================================================================")
        print(f" Total Indexed Clips : {st['total_clips']} ({st['live_clips']} live, {st['starter_clips']} starter)")
        print(f" Live Single Words   : {st['single_words_live']} isolated 1-word building blocks")
        print(f" Live Bleed Phrases  : {st['locked_phrases']} multi-word phrases (2-3 words)")
        print(f" Pinned Victim Clips : {st['pinned_clips']} permanent clips")
        print(f" Active STT Model    : {cfg.stt_model_id} (Conf Gate >= {cfg.min_word_confidence:.2f})")
        print(f" Self-Monitor Output : {'ON (Headphones + MimicMic)' if cfg.monitor_self else 'OFF (MimicMic only)'}")
        print(f" Arena SSD Usage     : {st['arena_mb']:.3f} MB / {st['max_arena_mb']} MB cap")
        print(f" Arena File Path     : {st['arena_path']}")
        print(f" SQLite WAL DB Path  : {st['db_path']}")
        print("------------------------------------------------------------------")
        print(" 5 Playable Sentences from Current Database:")
        for idx, s in enumerate(suggestions, start=1):
            print(f'   {idx}. "{s}"')
        print("==================================================================")
        engine.db.close()
        return 0

    if cmd == "clear":
        engine = build_engine(cfg)
        removed = engine.db.clear_live_clips(keep_pinned=True)
        print(f"[5mic] Cleared {removed} unpinned live clips from clips.db (Starter pack intact).")
        engine.db.close()
        return 0

    if cmd == "model":
        engine = build_engine(cfg)
        target = getattr(args, "model_id", None)
        if not target:
            print("==================================================================")
            print(" 5mic STT Model Hub (Run `5mic model <id>` to download & activate)")
            print("==================================================================")
            for mid, spec in STT_MODEL_CATALOG.items():
                mark = "* ACTIVE" if mid == cfg.stt_model_id else "        "
                print(f" {mark}  {mid:<18s} | {spec['description']}")
            print("==================================================================")
            engine.db.close()
            return 0

        ok, msg = engine.vosk.download_and_switch_model(
            target, progress_cb=lambda m: print(f"[5mic Model Hub] {m}")
        )
        print(f"[5mic Model Hub] {msg}")
        engine.db.close()
        return 0 if ok else 1

    if cmd == "setup-mic":
        engine = build_engine(cfg)
        status = engine.setup_virtual_mic()
        print(f"[{status.os_name} // {status.backend}] {status.message}")
        engine.db.close()
        return 0 if status.is_ready else 1

    if cmd == "say":
        sentence = " ".join(args.text).strip()
        mode = args.mode or cfg.voice_mode
        fx = args.fx or cfg.fx_mode
        if not args.no_play:
            udp_res = send_udp_say(cfg.udp_host, cfg.udp_port, sentence, mode=mode, fx=fx)
            if udp_res and udp_res.get("ok"):
                print(
                    f'[UDP Daemon] Stitched "{udp_res["assembled_text"]}" '
                    f'({udp_res["chunks"]} chunks, fx={udp_res.get("fx_mode", fx)}) in {udp_res["total_ms"]:.2f} ms'
                )
                return 0

        engine = build_engine(cfg)
        engine.setup_virtual_mic()
        res = engine.say(
            sentence,
            voice_mode=mode,
            fx_mode=fx,
            play_audio=not args.no_play,
            blocking=True,
        )
        print(f'[5mic Direct] Request   : "{res.request_text}"')
        print(
            f'[5mic Direct] Assembled : "{res.assembled_text}" (Mode: {res.voice_mode}, FX: {res.fx_mode})'
        )
        print(
            f"[5mic Direct] Latency   : {res.total_ms:.2f} ms "
            f"(Search: {res.search_ms:.2f} ms + DSP Crossfade: {res.dsp_stitch_ms:.2f} ms)"
        )
        for idx, ch in enumerate(res.chunks, start=1):
            lock_str = "PHRASE" if ch.is_locked_phrase else "1-WORD"
            print(
                f'   #{idx} "{ch.matched_text}" ({lock_str}, {ch.tier}, '
                f"pitch={ch.pitch_hz:.0f}Hz, gain={ch.applied_gain}x, {ch.duration_ms:.0f}ms)"
            )
        engine.db.close()
        return 0

    if cmd == "demo":
        engine = build_engine(cfg)
        engine.setup_virtual_mic()
        sentences = engine.stitcher.suggest_playable_sentences(count=5)
        gap = float(getattr(args, "gap", 8.0))
        print(f"[5mic Demo] Playing 5 sentences with {gap:.1f}s intervals (Headphones + MimicMic):")
        for idx, sent in enumerate(sentences, start=1):
            print(f'\n--- [{idx}/5] Speaking: "{sent}" ---')
            res = engine.say(sent, play_audio=True, blocking=True)
            print(f'Assembled: "{res.assembled_text}" ({len(res.chunks)} chunks in {res.total_ms:.2f} ms)')
            if idx < len(sentences):
                time.sleep(gap)
        engine.db.close()
        return 0

    if cmd == "daemon":
        if getattr(args, "mode", None):
            cfg.voice_mode = args.mode
        if getattr(args, "fx", None):
            cfg.fx_mode = args.fx
        if getattr(args, "format", None):
            cfg.audio_format = args.format
        if getattr(args, "port", None):
            cfg.udp_port = args.port

        engine = build_engine(cfg)
        mic_status = engine.setup_virtual_mic()
        udp_srv = LocalUDPBridgeServer(engine)
        udp_srv.start()
        engine.start_background_loopback()

        print("==================================================================")
        print(" 5mic v2.0 Headless Daemon Active")
        print(f" * Virtual Mic   : {mic_status.device_name} ({mic_status.message})")
        print(f" * Self-Monitor  : {'ON (Headphones + MimicMic)' if cfg.monitor_self else 'OFF'}")
        print(f" * Voice / FX    : mode={cfg.voice_mode}, fx={cfg.fx_mode}")
        print(f" * STT Engine    : {cfg.stt_model_id} (conf >= {cfg.min_word_confidence:.2f})")
        print(f" * UDP Bridge    : {cfg.udp_host}:{cfg.udp_port}")
        print(" Press Ctrl+C to stop.")
        print("==================================================================")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nShutting down 5mic daemon...")
        finally:
            udp_srv.stop()
            engine.stop_background_loopback()
            engine.cleanup_virtual_mic()
            engine.db.close()
        return 0

    # All-in-One Interactive TUI Mode (`5mic` or `5mic tui`)
    if cmd == "tui":
        if getattr(args, "mode", None):
            cfg.voice_mode = args.mode
        if getattr(args, "fx", None):
            cfg.fx_mode = args.fx

        engine = build_engine(cfg)
        engine.setup_virtual_mic()
        udp_srv = LocalUDPBridgeServer(engine)
        udp_srv.start()
        engine.start_background_loopback()

        toggle_pill_cb = None
        if cfg.launch_pill_with_tui:
            toggle_pill_cb = _spawn_companion_pill_thread(engine)

        from src.tui_app import FiveMicTUI

        try:
            tui = FiveMicTUI(engine, on_toggle_pill=toggle_pill_cb)
            tui.run()
        finally:
            udp_srv.stop()
            engine.stop_background_loopback()
            engine.cleanup_virtual_mic()
            engine.db.close()
        return 0

    # GUI or Pill Overlay mode
    if getattr(args, "mode", None):
        cfg.voice_mode = args.mode

    engine = build_engine(cfg)
    engine.setup_virtual_mic()
    udp_srv = LocalUDPBridgeServer(engine)
    udp_srv.start()
    engine.start_background_loopback()

    from src.ui_app import FiveMicStudioDashboard, PinnableRoundPillOverlay

    try:
        if cmd == "pill":
            pill = PinnableRoundPillOverlay(engine)
            pill.run_mainloop()
        else:
            app = FiveMicStudioDashboard(engine)
            app.run()
    finally:
        udp_srv.stop()
        engine.stop_background_loopback()
        engine.cleanup_virtual_mic()
        engine.db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
