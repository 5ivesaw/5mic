"""
tui_app.py — Universal One-Command Interactive Terminal User Interface (TUI) for 5mic v2.0.

Allows the user to run a single command (`5mic`) in any Linux or Windows terminal and control
everything in one place without opening multiple terminals:
- Live background capture + Coarticulation Slicer + Localhost UDP Server
- Live Recording ON/OFF toggle (`F2` or `/rec`)
- Live Self-Monitor (Hear Output in Headphones + MimicMic) toggle (`F3` or `/hear`)
- Voice Mode cycler (`F4` or `/mode`)
- Corruptify / Scratch / Radio FX Rack cycler (`F5` or `/fx`)
- Interactive STT Model Hub switcher & downloader (`F6` or `/model`)
- Companion Floating Mini-Window launcher (`F7` or `/pill`)
- One-key Live Database Reset (`F8` or `/clear`)
- Automated 5-Sentence Scrambled Stitch Tester with 8s gaps (`F9` or `/demo`)
- Real-time captured word stream, 5 auto-generated playable sentences (`/1`..`/5`), and instant
  Type-to-Stitch input bar at the bottom of the terminal.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import List, Optional

from .audio_io import CrossPlatformAudioEngine
from .config import FX_MODES, STT_MODEL_CATALOG, VOICE_MODES
from .slicer_dsp import WordTimestamp
from .stitcher_brain import StitchResult


class FiveMicTUI:
    """
    Flicker-free Curses Interactive Terminal User Interface (with automatic clean REPL fallback
    when stdout is not a curses-capable TTY).
    """

    def __init__(
        self,
        engine: CrossPlatformAudioEngine,
        on_toggle_pill: Optional[callable] = None,
    ) -> None:
        self.engine = engine
        self.config = engine.config
        self.db = engine.db
        self.on_toggle_pill = on_toggle_pill

        self.input_buffer: str = ""
        self.last_stitch: Optional[StitchResult] = None
        self.event_log: List[str] = [
            "5mic v2.0 active. Type any sentence & press Enter to stitch and speak.",
            "Keys: [F2] Rec ON/OFF | [F3] Hear Self | [F4] Mode | [F5] FX | [F6] Model | [F8] Reset DB | [F9] 5x Demo",
        ]
        self._running = True
        self._lock = threading.Lock()
        self._suggestions: List[str] = []
        self._last_suggest_time: float = 0.0

        self.engine.add_on_clip_callback(self._on_new_clip)
        self._refresh_suggestions()

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.event_log.append(f"[{ts}] {msg}")
            if len(self.event_log) > 50:
                self.event_log = self.event_log[-50:]

    def _on_new_clip(self, clip) -> None:
        tag = "PHRASE" if clip.is_locked_phrase else "1-WORD"
        self._log(
            f'Captured [{tag}] "{clip.text}" ({int(clip.pitch_hz)}Hz, conf={clip.confidence:.2f})'
        )
        self._refresh_suggestions()

    def _refresh_suggestions(self) -> None:
        self._suggestions = self.engine.stitcher.suggest_playable_sentences(count=5)
        self._last_suggest_time = time.monotonic()

    def execute_command_or_say(self, raw_line: str) -> None:
        line = raw_line.strip()
        if not line:
            return

        if line in ("/q", "/quit", "/exit"):
            self._running = False
            return

        if line in ("/rec", "/r"):
            active = self.engine.toggle_recording()
            self._log(f"Recording {'ACTIVE (Listening to desktop audio)' if active else 'PAUSED'}")
            return

        if line in ("/hear", "/monitor", "/m"):
            mon = self.engine.toggle_monitor_self()
            self._log(
                f"Self-Monitor {'ON (Playing to Headphones + MimicMic)' if mon else 'OFF (MimicMic only)'}"
            )
            return

        if line.startswith("/mode"):
            parts = line.split(maxsplit=1)
            modes = list(VOICE_MODES.keys())
            if len(parts) > 1 and parts[1] in VOICE_MODES:
                self.config.voice_mode = parts[1]
            else:
                idx = modes.index(self.config.voice_mode) if self.config.voice_mode in modes else 0
                self.config.voice_mode = modes[(idx + 1) % len(modes)]
            self._log(f"Voice Mode -> {self.config.voice_mode.upper()} ({VOICE_MODES[self.config.voice_mode]})")
            return

        if line.startswith("/fx"):
            parts = line.split(maxsplit=1)
            fxs = list(FX_MODES.keys())
            if len(parts) > 1 and parts[1] in FX_MODES:
                self.config.fx_mode = parts[1]
            else:
                idx = fxs.index(self.config.fx_mode) if self.config.fx_mode in fxs else 0
                self.config.fx_mode = fxs[(idx + 1) % len(fxs)]
            self._log(f"FX Rack -> {self.config.fx_mode.upper()} ({FX_MODES[self.config.fx_mode]})")
            return

        if line.startswith("/conf"):
            parts = line.split(maxsplit=1)
            if len(parts) > 1:
                try:
                    val = float(parts[1])
                    self.config.min_word_confidence = max(0.0, min(0.95, round(val, 2)))
                    self._log(f"Min Word Confidence -> {self.config.min_word_confidence:.2f}")
                except ValueError:
                    self._log("Usage: /conf 0.70")
            else:
                self._log(f"Current Min Word Confidence = {self.config.min_word_confidence:.2f}")
            return

        if line.startswith("/model"):
            parts = line.split(maxsplit=1)
            catalog_keys = list(STT_MODEL_CATALOG.keys())
            if len(parts) == 1:
                cur_idx = (
                    catalog_keys.index(self.config.stt_model_id)
                    if self.config.stt_model_id in catalog_keys
                    else 0
                )
                target_model = catalog_keys[(cur_idx + 1) % len(catalog_keys)]
            else:
                target_model = parts[1].strip()

            if target_model not in STT_MODEL_CATALOG:
                self._log(f"Models: {', '.join(catalog_keys)}")
                return

            self._log(f"Switching/downloading STT model '{target_model}' in background...")

            def _dl_worker() -> None:
                ok, msg = self.engine.vosk.download_and_switch_model(
                    target_model, progress_cb=self._log
                )
                self._log(msg)

            threading.Thread(target=_dl_worker, daemon=True).start()
            return

        if line in ("/clear", "/reset"):
            removed = self.db.clear_live_clips(keep_pinned=True)
            self._refresh_suggestions()
            self._log(f"Cleared {removed} unpinned live clips from clips.db (Starter pack intact).")
            return

        if line.startswith("/pin"):
            parts = line.split(maxsplit=1)
            tag = parts[1].strip() if len(parts) > 1 else "PinnedVictim"
            cnt = self.db.pin_recent_victim(tag, seconds_window=60.0)
            self._log(f"Pinned {cnt} recent clips under profile '{tag}'.")
            return

        if line in ("/pill", "/gui", "/window"):
            if self.on_toggle_pill:
                self.on_toggle_pill()
                self._log("Toggled companion overlay window.")
            else:
                self._log("Companion overlay window callback not bound.")
            return

        if line == "/sim":
            self._inject_simulated_utterance()
            return

        if line in ("/demo", "/test5"):
            self._run_five_sentence_demo()
            return

        if line in ("/1", "/2", "/3", "/4", "/5"):
            idx = int(line[1]) - 1
            if 0 <= idx < len(self._suggestions):
                chosen = self._suggestions[idx]
                self._speak_async(chosen)
            return

        # Otherwise: Stitch and speak the typed sentence!
        self._speak_async(line)

    def _speak_async(self, text: str) -> None:
        self._log(f'Stitching: "{text}" ...')

        def _worker() -> None:
            res = self.engine.say(
                text,
                voice_mode=self.config.voice_mode,
                fx_mode=self.config.fx_mode,
                play_audio=True,
                blocking=True,
            )
            with self._lock:
                self.last_stitch = res
            chunks_str = " + ".join(
                f'["{c.matched_text}" {int(c.pitch_hz)}Hz]' for c in res.chunks[:6]
            )
            self._log(
                f'Spoke ({res.total_ms:.1f}ms, {res.fx_mode}): {chunks_str}'
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _run_five_sentence_demo(self) -> None:
        """Play 5 scrambled sentences built from live clips with an 8-second gap between each."""
        self._refresh_suggestions()
        sentences = list(self._suggestions[:5])
        self._log(f"Starting 5-sentence stitch test (8s interval between sentences)...")

        def _demo_worker() -> None:
            for idx, sent in enumerate(sentences, start=1):
                if not self._running:
                    break
                self._log(f'[Demo {idx}/5] Speaking: "{sent}"')
                res = self.engine.say(sent, play_audio=True, blocking=True)
                with self._lock:
                    self.last_stitch = res
                if idx < len(sentences) and self._running:
                    for _ in range(8):
                        if not self._running:
                            break
                        time.sleep(1.0)
            self._log("Finished 5-sentence stitch test.")

        threading.Thread(target=_demo_worker, daemon=True).start()

    def _inject_simulated_utterance(self) -> None:
        import numpy as np

        sr = 16000
        t = np.linspace(0.0, 2.2, int(sr * 2.2), dtype=np.float32)
        f0 = 135.0
        sig = (
            0.50 * np.sin(2.0 * np.pi * f0 * t)
            + 0.25 * np.sin(2.0 * np.pi * (f0 * 2.0) * t)
            + 0.12 * np.sin(2.0 * np.pi * (f0 * 3.0) * t)
        ).astype(np.float32)
        words = [
            WordTimestamp("when", 0.05, 0.28, 0.95),
            WordTimestamp("i", 0.29, 0.44, 0.94),
            WordTimestamp("first", 0.48, 0.76, 0.96),
            WordTimestamp("logged", 0.78, 1.08, 0.92),
            WordTimestamp("in", 1.10, 1.28, 0.95),
            WordTimestamp("with", 1.32, 1.56, 0.93),
            WordTimestamp("guys", 1.60, 2.05, 0.97),
        ]
        saved, _ = self.engine.ingest_utterance_audio(
            sig * 0.30, sample_rate=sr, words_override=words, speaker_tag="sim_speaker"
        )
        self._refresh_suggestions()
        self._log(f"Injected simulated utterance ({len(saved)} clips added: 1-word + phrases).")

    # =========================================================================
    # Curses Full-Screen Interactive TUI Loop
    # =========================================================================

    def run(self) -> None:
        if not sys.stdin.isatty() or not sys.stdout.isatty() or os.environ.get("TERM") in (None, "dumb"):
            self._run_Fallback_repl()
            return
        try:
            import curses

            curses.wrapper(self._curses_main)
        except Exception:
            self._run_Fallback_repl()

    def _curses_main(self, stdscr) -> None:
        import curses

        curses.curs_set(1)
        stdscr.nodelay(True)
        stdscr.timeout(80)

        if curses.has_colors():
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_GREEN, -1)   # Active / Clean
            curses.init_pair(2, curses.COLOR_YELLOW, -1)  # Accent / Warning
            curses.init_pair(3, curses.COLOR_CYAN, -1)    # Info / Pitch
            curses.init_pair(4, curses.COLOR_RED, -1)     # Paused / Alert
            curses.init_pair(5, curses.COLOR_WHITE, -1)   # Bright text

        while self._running:
            if time.monotonic() - self._last_suggest_time > 6.0:
                self._refresh_suggestions()

            self._draw_curses_screen(stdscr, curses)

            try:
                ch = stdscr.get_wch()
            except curses.error:
                continue
            except Exception:
                continue

            if ch is None:
                continue

            if isinstance(ch, int):
                if ch == curses.KEY_F2:
                    self.execute_command_or_say("/rec")
                elif ch == curses.KEY_F3:
                    self.execute_command_or_say("/hear")
                elif ch == curses.KEY_F4:
                    self.execute_command_or_say("/mode")
                elif ch == curses.KEY_F5:
                    self.execute_command_or_say("/fx")
                elif ch == curses.KEY_F6:
                    self.execute_command_or_say("/model")
                elif ch == curses.KEY_F7:
                    self.execute_command_or_say("/pill")
                elif ch == curses.KEY_F8:
                    self.execute_command_or_say("/clear")
                elif ch == curses.KEY_F9:
                    self.execute_command_or_say("/demo")
                elif ch in (curses.KEY_BACKSPACE, 127, 8):
                    self.input_buffer = self.input_buffer[:-1]
                elif ch in (curses.KEY_ENTER, 10, 13):
                    cmd = self.input_buffer
                    self.input_buffer = ""
                    self.execute_command_or_say(cmd)
            elif isinstance(ch, str):
                if ch in ("\n", "\r"):
                    cmd = self.input_buffer
                    self.input_buffer = ""
                    self.execute_command_or_say(cmd)
                elif ch in ("\x7f", "\x08"):
                    self.input_buffer = self.input_buffer[:-1]
                elif ch == "\x1b":  # Esc clears input buffer (or exits if empty)
                    if self.input_buffer:
                        self.input_buffer = ""
                    else:
                        self._running = False
                elif ch == "+" and not self.input_buffer:
                    self.config.min_word_confidence = min(
                        0.95, round(self.config.min_word_confidence + 0.04, 2)
                    )
                    self._log(f"Min Word Confidence -> {self.config.min_word_confidence:.2f}")
                elif ch == "-" and not self.input_buffer:
                    self.config.min_word_confidence = max(
                        0.10, round(self.config.min_word_confidence - 0.04, 2)
                    )
                    self._log(f"Min Word Confidence -> {self.config.min_word_confidence:.2f}")
                elif ch.isprintable():
                    self.input_buffer += ch

    def _draw_curses_screen(self, stdscr, curses) -> None:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()
        if max_y < 14 or max_x < 50:
            stdscr.addstr(0, 0, "5mic TUI: Enlarge terminal window (min 50x14)")
            stdscr.refresh()
            return

        c_green = curses.color_pair(1) | curses.A_BOLD
        c_yellow = curses.color_pair(2) | curses.A_BOLD
        c_cyan = curses.color_pair(3)
        c_red = curses.color_pair(4) | curses.A_BOLD
        c_bold = curses.A_BOLD

        # 1. Top Bar
        rec_on = self.engine.is_recording_active
        hear_on = self.config.monitor_self
        top_title = (
            f" 5MIC v2.0  |  [F2] REC: {'ACTIVE' if rec_on else 'PAUSED'}  |  "
            f"[F3] HEAR SELF: {'ON' if hear_on else 'OFF'}  |  "
            f"[F4] MODE: {self.config.voice_mode.upper()}  |  "
            f"[F5] FX: {self.config.fx_mode.upper()}  |  "
            f"[F6] STT: {self.config.stt_model_id} "
        )
        stdscr.addstr(0, 0, top_title[: max_x - 1], c_green if rec_on else c_yellow)
        stdscr.hline(1, 0, curses.ACS_HLINE, max_x - 1)

        # 2. Telemetry & VU Meter Row
        stats = self.db.get_stats()
        rms = self.engine.current_input_rms
        vu_bars = min(20, int(rms * 140))
        vu_str = "[" + ("#" * vu_bars).ljust(20, ".") + "]"

        stat_line = (
            f" IN {vu_str}  |  Live Clips: {stats['live_clips']} "
            f"(1-Word: {stats['single_words_live']}, Phrases: {stats['locked_phrases']})  |  "
            f"Conf >= {self.config.min_word_confidence:.2f} (+/-)  |  "
            f"Arena: {stats['arena_mb']:.2f}/{stats['max_arena_mb']} MB"
        )
        stdscr.addstr(2, 0, stat_line[: max_x - 1], c_cyan)
        stdscr.hline(3, 0, curses.ACS_HLINE, max_x - 1)

        # 3. Split Middle Region: Left = 5 Auto-Suggested Playable Sentences; Right = Live Captured Clips
        mid_top = 4
        mid_bottom = max_y - 6
        mid_height = max(3, mid_bottom - mid_top)
        split_x = max(36, max_x // 2)

        stdscr.addstr(mid_top, 1, "PLAYABLE SENTENCES (/1../5 or [F9] 5x Demo)", c_bold)
        for idx, sent in enumerate(self._suggestions[: min(5, mid_height - 1)], start=1):
            row_y = mid_top + idx
            if row_y < mid_bottom:
                txt = f" /{idx}  \"{sent}\""
                stdscr.addstr(row_y, 1, txt[: split_x - 2], c_yellow if idx == 1 else 0)

        # Vertical Divider
        for ry in range(mid_top, mid_bottom):
            try:
                stdscr.addch(ry, split_x, curses.ACS_VLINE)
            except curses.error:
                pass

        stdscr.addstr(
            mid_top,
            split_x + 2,
            "LIVE CAPTURED CLIPS ([F8] Clear DB | [F7] Overlay Window)",
            c_bold,
        )
        live_clips = self.db.get_all_clips(include_starter=False)
        max_clip_rows = max(1, mid_height - 1)
        if not live_clips:
            if mid_top + 1 < mid_bottom:
                stdscr.addstr(
                    mid_top + 1,
                    split_x + 2,
                    "Waiting for desktop speech (or type /sim)..."[: max_x - split_x - 3],
                    c_cyan,
                )
        else:
            for c_idx, clip in enumerate(live_clips[:max_clip_rows], start=1):
                ry = mid_top + c_idx
                if ry >= mid_bottom:
                    break
                kind = f"{clip.word_count}W"
                line_c = (
                    f"#{clip.id:<3d} [{kind}] \"{clip.text:<20s}\" "
                    f"{int(clip.pitch_hz):>3d}Hz c:{clip.confidence:.2f}"
                )
                stdscr.addstr(
                    ry,
                    split_x + 2,
                    line_c[: max_x - split_x - 3],
                    c_green if clip.word_count == 1 else c_cyan,
                )

        # 4. Event & Stitch Log Strip
        stdscr.hline(mid_bottom, 0, curses.ACS_HLINE, max_x - 1)
        with self._lock:
            recent_logs = list(self.event_log[-3:])
        for l_idx, l_str in enumerate(recent_logs):
            ry = mid_bottom + 1 + l_idx
            if ry < max_y - 2:
                stdscr.addstr(ry, 1, l_str[: max_x - 2])

        # 5. Bottom Type-to-Stitch Prompt Bar
        stdscr.hline(max_y - 2, 0, curses.ACS_HLINE, max_x - 1)
        prompt_prefix = " 5mic > "
        avail_w = max(10, max_x - len(prompt_prefix) - 2)
        visible_in = self.input_buffer[-avail_w:]
        stdscr.addstr(max_y - 1, 0, prompt_prefix, c_green)
        stdscr.addstr(max_y - 1, len(prompt_prefix), visible_in)
        stdscr.move(max_y - 1, min(max_x - 2, len(prompt_prefix) + len(visible_in)))
        stdscr.refresh()

    def _run_Fallback_repl(self) -> None:
        print("======================================================================")
        print(" 5mic v2.0 — Interactive Terminal Console (Single-Command Mode)")
        print(" Commands: /rec | /hear | /mode | /fx | /model | /clear | /demo | /q")
        print(" Type any sentence and press Enter to stitch & speak immediately.")
        print("======================================================================")
        while self._running:
            try:
                line = input("5mic > ")
            except (EOFError, KeyboardInterrupt):
                break
            self.execute_command_or_say(line)
