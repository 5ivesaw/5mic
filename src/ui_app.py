"""
ui_app.py — Industrial Pro-Audio Graphical Interface & Floating Mini-Window Overlay for 5mic v2.0.

Redesigned with a clean, low-glare Zinc/Carbon monochrome studio aesthetic (inspired by Teenage
Engineering / Ableton / Linear) — zero garish neon gradients or emoji clutter:
- Background: Matte Carbon `#09090B` & Surface `#121215`
- Hairline Borders: Zinc `#27272A`
- Primary Accent: Signal Orange `#FF5500` & Status Green `#22C55E`
- Includes:
  1. `PinnableRoundPillOverlay`: Compact floating mini-window (`560x76`) with live stats ticker,
     1-click Recording ON/OFF toggle (`REC`), Self-Monitor indicator, Mode/FX cyclers, live chunk
     preview, and instant type-to-stitch input box.
  2. `FiveMicStudioDashboard`: Full desktop studio window with live waveform & coarticulation
     seam inspector, STT Model Hub downloader, Confidence slider, FX rack, and 1-click DB reset.
"""

from __future__ import annotations

import platform
import threading
import time
from typing import Callable, Optional

import numpy as np

from .audio_io import CrossPlatformAudioEngine
from .config import AUDIO_FORMAT_SPECS, FX_MODES, STT_MODEL_CATALOG, VOICE_MODES
from .slicer_dsp import WordTimestamp


def _draw_rounded_rect(canvas, x1: int, y1: int, x2: int, y2: int, radius: int, **kwargs):
    r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
    points = [
        x1 + r, y1, x1 + r, y1,
        x2 - r, y1, x2 - r, y1,
        x2, y1, x2, y1 + r, x2, y1 + r,
        x2, y2 - r, x2, y2 - r,
        x2, y2, x2 - r, y2, x2 - r, y2,
        x1 + r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y2 - r,
        x1, y1 + r, x1, y1 + r,
        x1, y1,
    ]
    return canvas.create_polygon(points, smooth=True, **kwargs)


class PinnableRoundPillOverlay:
    """
    Sleek industrial floating mini-window (`560x76`) that combines:
    - Instant Type-to-Stitch input bar
    - Live Recording ON/OFF toggle (`REC`)
    - Live clip count & latency stats ticker
    - Mode (`NORM`/`LOW`/`HIGH`/`VICT`/`CHAOS`), FX (`CLEAN`/`RADIO`/`SCRATCH`/`CORRUPT`), and `PIN` toggles.
    """

    def __init__(
        self,
        engine: CrossPlatformAudioEngine,
        master=None,
        on_spoken_callback: Optional[Callable[[], None]] = None,
    ) -> None:
        import tkinter as tk

        self.tk = tk
        self.engine = engine
        self.config = engine.config
        self.on_spoken_callback = on_spoken_callback

        self.win = tk.Toplevel(master) if master is not None else tk.Tk()
        self.win.title("5mic Mini Overlay")
        self.width = max(560, int(self.config.pill_width))
        self.height = 76

        sw = self.win.winfo_screenwidth()
        x_pos = max(40, (sw - self.width) // 2)
        y_pos = 48
        self.win.geometry(f"{self.width}x{self.height}+{x_pos}+{y_pos}")
        self.win.configure(bg="#09090B")
        self.win.resizable(False, False)

        self.is_pinned = bool(self.config.pill_always_on_top)
        try:
            self.win.overrideredirect(True)
        except Exception:
            pass
        self._apply_pin_state()

        try:
            self.win.attributes("-alpha", float(self.config.pill_opacity))
        except Exception:
            pass

        self._drag_x = 0
        self._drag_y = 0

        self.canvas = tk.Canvas(
            self.win,
            width=self.width,
            height=self.height,
            bg="#09090B",
            highlightthickness=0,
            bd=0,
        )
        self.canvas.pack(fill="both", expand=True)

        # Matte carbon outer shell with subtle 1.5px zinc/orange border
        self._outer_pill = _draw_rounded_rect(
            self.canvas,
            2,
            2,
            self.width - 2,
            self.height - 2,
            radius=28,
            fill="#121215",
            outline="#3F3F46",
            width=2,
        )
        self._inner_pill = _draw_rounded_rect(
            self.canvas,
            4,
            4,
            self.width - 4,
            self.height - 4,
            radius=26,
            fill="#09090B",
            outline="#18181B",
            width=1,
        )

        # Left REC button pill (click to toggle recording ON/OFF)
        self._rec_bg = _draw_rounded_rect(
            self.canvas,
            14,
            13,
            72,
            39,
            radius=12,
            fill="#18181B",
            outline="#22C55E",
            width=1,
        )
        self._rec_dot = self.canvas.create_oval(22, 22, 30, 30, fill="#22C55E", outline="")
        self._rec_text = self.canvas.create_text(
            50, 26, text="REC", fill="#F4F4F5", font=("DejaVu Sans Mono", 8, "bold")
        )

        # Text Input Box
        self.entry_var = tk.StringVar()
        self.entry = tk.Entry(
            self.win,
            textvariable=self.entry_var,
            bg="#09090B",
            fg="#FAFAFA",
            insertbackground="#FF5500",
            relief="flat",
            bd=0,
            highlightthickness=0,
            font=("DejaVu Sans", 11),
        )
        self.canvas.create_window(
            84, 14, window=self.entry, anchor="nw", width=self.width - 268, height=24
        )

        # Bottom telemetry & preview bar
        self._preview_text_id = self.canvas.create_text(
            20,
            55,
            anchor="w",
            text="Type to stitch & speak  |  Click REC to pause/resume capture",
            fill="#71717A",
            font=("DejaVu Sans Mono", 8),
        )

        # Mode badge (`NORM` / `LOW` / `HIGH` / `VICT` / `CHAOS`)
        self._mode_bg = _draw_rounded_rect(
            self.canvas,
            self.width - 174,
            13,
            self.width - 114,
            39,
            radius=10,
            fill="#18181B",
            outline="#3F3F46",
            width=1,
        )
        self._mode_label = self.canvas.create_text(
            self.width - 144,
            26,
            text=self.config.voice_mode.upper()[:5],
            fill="#FAFAFA",
            font=("DejaVu Sans Mono", 8, "bold"),
        )

        # FX badge (`CLEAN` / `RADIO` / `SCRAT` / `CORRU`)
        self._fx_bg = _draw_rounded_rect(
            self.canvas,
            self.width - 108,
            13,
            self.width - 52,
            39,
            radius=10,
            fill="#18181B",
            outline="#3F3F46",
            width=1,
        )
        self._fx_label = self.canvas.create_text(
            self.width - 80,
            26,
            text=self.config.fx_mode.upper()[:5],
            fill="#FF5500",
            font=("DejaVu Sans Mono", 8, "bold"),
        )

        # Pin button (`PIN`)
        self._pin_bg = _draw_rounded_rect(
            self.canvas,
            self.width - 46,
            13,
            self.width - 14,
            39,
            radius=10,
            fill="#27272A" if self.is_pinned else "#121215",
            outline="#FF5500" if self.is_pinned else "#3F3F46",
            width=1,
        )
        self._pin_label = self.canvas.create_text(
            self.width - 30,
            26,
            text="PIN",
            fill="#FAFAFA" if self.is_pinned else "#71717A",
            font=("DejaVu Sans Mono", 7, "bold"),
        )

        self.canvas.bind("<ButtonPress-1>", self._on_canvas_click)
        self.canvas.bind("<B1-Motion>", self._on_drag_motion)
        self.entry.bind("<Return>", self._on_submit)
        self.entry.bind("<Escape>", lambda _e: self.hide_or_unfocus())
        self.entry_var.trace_add("write", self._on_text_change)

        self._periodic_stats_tick()
        self.entry.focus_force()

    def _apply_pin_state(self) -> None:
        try:
            self.win.attributes("-topmost", bool(self.is_pinned))
        except Exception:
            pass

    def toggle_pin(self) -> None:
        self.is_pinned = not self.is_pinned
        self.config.pill_always_on_top = self.is_pinned
        self._apply_pin_state()
        self.canvas.itemconfigure(
            self._pin_bg,
            fill="#27272A" if self.is_pinned else "#121215",
            outline="#FF5500" if self.is_pinned else "#3F3F46",
        )
        self.canvas.itemconfigure(
            self._pin_label,
            fill="#FAFAFA" if self.is_pinned else "#71717A",
        )

    def toggle_rec(self) -> None:
        active = self.engine.toggle_recording()
        col = "#22C55E" if active else "#EF4444"
        lbl = "REC" if active else "OFF"
        self.canvas.itemconfigure(self._rec_bg, outline=col)
        self.canvas.itemconfigure(self._rec_dot, fill=col)
        self.canvas.itemconfigure(self._rec_text, text=lbl)

    def cycle_mode(self) -> None:
        modes = list(VOICE_MODES.keys())
        idx = modes.index(self.config.voice_mode) if self.config.voice_mode in modes else 0
        self.config.voice_mode = modes[(idx + 1) % len(modes)]
        self.canvas.itemconfigure(self._mode_label, text=self.config.voice_mode.upper()[:5])
        self._on_text_change()

    def cycle_fx(self) -> None:
        fxs = list(FX_MODES.keys())
        idx = fxs.index(self.config.fx_mode) if self.config.fx_mode in fxs else 0
        self.config.fx_mode = fxs[(idx + 1) % len(fxs)]
        self.canvas.itemconfigure(self._fx_label, text=self.config.fx_mode.upper()[:5])
        self._on_text_change()

    def _on_canvas_click(self, event) -> None:
        x, y = event.x, event.y
        if 12 <= x <= 74 and 11 <= y <= 41:
            self.toggle_rec()
            return
        if (self.width - 176) <= x <= (self.width - 112) and 11 <= y <= 41:
            self.cycle_mode()
            return
        if (self.width - 110) <= x <= (self.width - 50) and 11 <= y <= 41:
            self.cycle_fx()
            return
        if (self.width - 48) <= x <= (self.width - 12) and 11 <= y <= 41:
            self.toggle_pin()
            return
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag_motion(self, event) -> None:
        dx = event.x - self._drag_x
        dy = event.y - self._drag_y
        nx = self.win.winfo_x() + dx
        ny = self.win.winfo_y() + dy
        self.win.geometry(f"+{nx}+{ny}")

    def _periodic_stats_tick(self) -> None:
        if not self.win.winfo_exists():
            return
        active = self.engine.is_recording_active
        col = "#22C55E" if active else "#EF4444"
        self.canvas.itemconfigure(self._rec_bg, outline=col)
        self.canvas.itemconfigure(self._rec_dot, fill=col)
        self.canvas.itemconfigure(self._rec_text, text="REC" if active else "OFF")

        if not self.entry_var.get().strip():
            st = self.engine.db.get_stats()
            hear_str = "ON" if self.config.monitor_self else "OFF"
            ticker = (
                f"LIVE: {st['live_clips']} clips (1W: {st['single_words_live']})  |  "
                f"HEAR SELF: {hear_str}  |  CONF >= {self.config.min_word_confidence:.2f}  |  "
                f"ARENA: {st['arena_mb']:.1f}MB"
            )
            self.canvas.itemconfigure(self._preview_text_id, text=ticker, fill="#71717A")
        self.win.after(800, self._periodic_stats_tick)

    def _on_text_change(self, *_args) -> None:
        txt = self.entry_var.get().strip()
        if not txt:
            return
        t0 = time.perf_counter()
        plan = self.engine.stitcher.preview_sentence_plan(txt, self.config.voice_mode)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not plan:
            self.canvas.itemconfigure(
                self._preview_text_id, text="No clips available yet", fill="#F59E0B"
            )
            return

        parts = [f'["{ch.matched_text}" {int(ch.pitch_hz)}Hz]' for ch in plan[:5]]
        summary = " + ".join(parts)
        if len(plan) > 5:
            summary += f" +{len(plan) - 5}"
        summary += f"  ({dt_ms:.1f}ms)"
        self.canvas.itemconfigure(self._preview_text_id, text=summary[:74], fill="#FAFAFA")

    def _on_submit(self, _event=None) -> None:
        txt = self.entry_var.get().strip()
        if not txt:
            return
        self.entry_var.set("")
        self.canvas.itemconfigure(
            self._preview_text_id,
            text=f'Transmitting: "{txt[:48]}"...',
            fill="#FF5500",
        )

        def _speak() -> None:
            res = self.engine.say(
                txt,
                voice_mode=self.config.voice_mode,
                fx_mode=self.config.fx_mode,
                play_audio=True,
                blocking=True,
            )
            msg = (
                f'OK: "{res.assembled_text[:38]}" in {res.total_ms:.1f}ms '
                f"({len(res.chunks)} chunks, {res.fx_mode})"
            )
            try:
                self.win.after(
                    0,
                    lambda: self.canvas.itemconfigure(
                        self._preview_text_id, text=msg, fill="#22C55E"
                    ),
                )
                if self.on_spoken_callback:
                    self.win.after(0, self.on_spoken_callback)
            except Exception:
                pass

        threading.Thread(target=_speak, daemon=True).start()

    def hide_or_unfocus(self) -> None:
        if self.is_pinned:
            self.entry_var.set("")
        else:
            self.win.withdraw()

    def show_and_focus(self) -> None:
        self.win.deiconify()
        self._apply_pin_state()
        self.entry.focus_force()

    def run_mainloop(self) -> None:
        self.win.mainloop()


class FiveMicStudioDashboard:
    """
    Industrial Zinc/Carbon Studio Control Center for 5mic v2.0.
    """

    def __init__(self, engine: CrossPlatformAudioEngine) -> None:
        import tkinter as tk

        self.tk = tk
        self.engine = engine
        self.config = engine.config
        self.db = engine.db

        self.root = tk.Tk()
        self.root.title("5mic v2.0 — Real-Time Voice Concatenation & Slicer Studio")
        self.root.geometry("1080x700")
        self.root.configure(bg="#09090B")

        icon_png = self.config.resolve_asset_path("assets/icon.png")
        if icon_png.exists():
            try:
                self._icon_img = tk.PhotoImage(file=str(icon_png))
                self.root.iconphoto(True, self._icon_img)
            except Exception:
                pass

        self.pill_overlay: Optional[PinnableRoundPillOverlay] = None
        self._build_layout()
        self.db.load_starter_pack_file()
        self._refresh_all()

        self.root.after(200, self.toggle_pill_overlay)

    def _build_layout(self) -> None:
        tk = self.tk

        # 1. Top Industrial Header Bar
        header = tk.Frame(self.root, bg="#121215", height=56, padx=20, pady=10)
        header.pack(fill="x")

        tk.Label(
            header,
            text="5MIC",
            bg="#121215",
            fg="#FAFAFA",
            font=("DejaVu Sans Mono", 16, "bold"),
        ).pack(side="left")

        tk.Label(
            header,
            text="v2.0  //  COARTICULATION SLICER & CONCATENATIVE VOICE ENGINE",
            bg="#121215",
            fg="#71717A",
            font=("DejaVu Sans Mono", 9),
        ).pack(side="left", padx=12)

        tk.Button(
            header,
            text="TOGGLE FLOATING OVERLAY",
            bg="#FF5500",
            fg="#09090B",
            activebackground="#EA580C",
            relief="flat",
            padx=12,
            pady=5,
            font=("DejaVu Sans Mono", 8, "bold"),
            command=self.toggle_pill_overlay,
        ).pack(side="right", padx=4)

        self.btn_rec_toggle = tk.Button(
            header,
            text="REC: ACTIVE",
            bg="#22C55E",
            fg="#09090B",
            relief="flat",
            padx=12,
            pady=5,
            font=("DejaVu Sans Mono", 8, "bold"),
            command=self._on_toggle_rec,
        )
        self.btn_rec_toggle.pack(side="right", padx=4)

        self.btn_hear_toggle = tk.Button(
            header,
            text="HEAR SELF: ON",
            bg="#27272A",
            fg="#FAFAFA",
            relief="flat",
            padx=12,
            pady=5,
            font=("DejaVu Sans Mono", 8, "bold"),
            command=self._on_toggle_hear,
        )
        self.btn_hear_toggle.pack(side="right", padx=4)

        # 2. Telemetry Strip
        metrics = tk.Frame(self.root, bg="#09090B", padx=20, pady=10)
        metrics.pack(fill="x")

        self.lbl_clips = self._create_metric_card(
            metrics, "CAPTURED VOCABULARY", "0 Live Clips", "1-Word + 2-3W Phrases", "#FAFAFA"
        )
        self.lbl_conf = self._create_metric_card(
            metrics, "CONFIDENCE GATE", f">= {int(self.config.min_word_confidence * 100)}%", "Filters STT Gibberish", "#22C55E"
        )
        self.lbl_model = self._create_metric_card(
            metrics, "ACTIVE STT ENGINE", self.config.stt_model_id, "Multi-Backend Hub", "#FF5500"
        )
        self.lbl_arena = self._create_metric_card(
            metrics, "ARENA RING BUFFER", "0.0 / 200 MB", "12kHz 8-Bit u-Law", "#A1A1AA"
        )

        # 3. Main Split Body
        body = tk.Frame(self.root, bg="#09090B", padx=20, pady=4)
        body.pack(fill="both", expand=True)

        left_col = tk.Frame(body, bg="#09090B")
        left_col.pack(side="left", fill="both", expand=True, padx=(0, 12))

        right_col = tk.Frame(body, bg="#121215", width=400, padx=14, pady=14)
        right_col.pack(side="right", fill="y")
        right_col.pack_propagate(False)

        # Left Top: Waveform & Seam Inspector
        wf_card = tk.Frame(left_col, bg="#121215", padx=14, pady=12)
        wf_card.pack(fill="x", pady=(0, 10))

        wf_top = tk.Frame(wf_card, bg="#121215")
        wf_top.pack(fill="x")
        tk.Label(
            wf_top,
            text="WAVEFORM & COARTICULATION SEAM INSPECTOR",
            bg="#121215",
            fg="#A1A1AA",
            font=("DejaVu Sans Mono", 8, "bold"),
        ).pack(side="left")

        tk.Button(
            wf_top,
            text="INJECT TEST UTTERANCE",
            bg="#27272A",
            fg="#FAFAFA",
            relief="flat",
            padx=8,
            pady=2,
            font=("DejaVu Sans Mono", 8),
            command=self._simulate_lobby_utterance,
        ).pack(side="right")

        self.wf_canvas = tk.Canvas(
            wf_card, height=150, bg="#09090B", highlightthickness=1, highlightbackground="#27272A"
        )
        self.wf_canvas.pack(fill="x", pady=8)

        # Left Middle: Mode, FX Rack & STT Model Hub Selector
        ctrl_card = tk.Frame(left_col, bg="#121215", padx=14, pady=12)
        ctrl_card.pack(fill="x", pady=(0, 10))

        tk.Label(
            ctrl_card,
            text="VOICE MODE  //  DSP FX RACK  //  STT MODEL HUB",
            bg="#121215",
            fg="#A1A1AA",
            font=("DejaVu Sans Mono", 8, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        modes_row = tk.Frame(ctrl_card, bg="#121215")
        modes_row.pack(fill="x", pady=(0, 8))
        self.mode_buttons = {}
        for m_key, m_label in [
            ("normal", "NORMAL"),
            ("low_pitch", "LOW (<125Hz)"),
            ("high_pitch", "HIGH (>185Hz)"),
            ("victim_lock", "VICTIM LOCK"),
            ("chaos", "CHAOS"),
        ]:
            b = tk.Button(
                modes_row,
                text=m_label,
                bg="#18181B",
                fg="#FAFAFA",
                relief="flat",
                padx=10,
                pady=5,
                font=("DejaVu Sans Mono", 8, "bold"),
                command=lambda k=m_key: self._set_mode(k),
            )
            b.pack(side="left", padx=(0, 6))
            self.mode_buttons[m_key] = b

        fx_row = tk.Frame(ctrl_card, bg="#121215")
        fx_row.pack(fill="x", pady=(0, 8))
        tk.Label(
            fx_row, text="FX RACK:", bg="#121215", fg="#71717A", font=("DejaVu Sans Mono", 8)
        ).pack(side="left", padx=(0, 8))
        self.fx_buttons = {}
        for fx_key in ("clean", "radio", "scratch", "corrupt"):
            fb = tk.Button(
                fx_row,
                text=fx_key.upper(),
                bg="#18181B",
                fg="#A1A1AA",
                relief="flat",
                padx=10,
                pady=4,
                font=("DejaVu Sans Mono", 8, "bold"),
                command=lambda fk=fx_key: self._set_fx(fk),
            )
            fb.pack(side="left", padx=(0, 6))
            self.fx_buttons[fx_key] = fb

        mdl_row = tk.Frame(ctrl_card, bg="#121215")
        mdl_row.pack(fill="x")
        tk.Label(
            mdl_row, text="STT MODEL:", bg="#121215", fg="#71717A", font=("DejaVu Sans Mono", 8)
        ).pack(side="left", padx=(0, 8))
        self.model_buttons = {}
        for mid in STT_MODEL_CATALOG:
            mb = tk.Button(
                mdl_row,
                text=mid,
                bg="#18181B",
                fg="#A1A1AA",
                relief="flat",
                padx=8,
                pady=4,
                font=("DejaVu Sans Mono", 8),
                command=lambda m=mid: self._switch_model(m),
            )
            mb.pack(side="left", padx=(0, 6))
            self.model_buttons[mid] = mb

        # Left Bottom: Stitch Console
        stitch_card = tk.Frame(left_col, bg="#121215", padx=14, pady=12)
        stitch_card.pack(fill="both", expand=True)

        tk.Label(
            stitch_card,
            text="CONCATENATIVE STITCH CONSOLE (PLAYS TO HEADPHONES + MIMICMIC)",
            bg="#121215",
            fg="#A1A1AA",
            font=("DejaVu Sans Mono", 8, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        input_row = tk.Frame(stitch_card, bg="#121215")
        input_row.pack(fill="x")

        self.studio_entry_var = tk.StringVar(value="hello my name is the real human bro")
        studio_entry = tk.Entry(
            input_row,
            textvariable=self.studio_entry_var,
            bg="#09090B",
            fg="#FAFAFA",
            insertbackground="#FF5500",
            relief="flat",
            font=("DejaVu Sans", 11),
        )
        studio_entry.pack(side="left", fill="x", expand=True, ipady=7, padx=(0, 8))
        studio_entry.bind("<Return>", lambda _e: self._on_studio_say())

        tk.Button(
            input_row,
            text="STITCH & TRANSMIT",
            bg="#FF5500",
            fg="#09090B",
            relief="flat",
            padx=14,
            pady=7,
            font=("DejaVu Sans Mono", 8, "bold"),
            command=self._on_studio_say,
        ).pack(side="right")

        self.lbl_stitch_log = tk.Label(
            stitch_card,
            text="Ready. Self-Monitor is active so you hear stitched sentences directly.",
            bg="#121215",
            fg="#A1A1AA",
            anchor="w",
            justify="left",
            font=("DejaVu Sans Mono", 8),
        )
        self.lbl_stitch_log.pack(fill="x", pady=(8, 0))

        # Right Column: Live SQLite Index & Controls
        r_top = tk.Frame(right_col, bg="#121215")
        r_top.pack(fill="x", pady=(0, 8))
        tk.Label(
            r_top,
            text="CAPTURED CLIPS (CLIPS.DB)",
            bg="#121215",
            fg="#A1A1AA",
            font=("DejaVu Sans Mono", 8, "bold"),
        ).pack(side="left")

        tk.Button(
            r_top,
            text="RESET LIVE DB",
            bg="#27272A",
            fg="#EF4444",
            relief="flat",
            padx=8,
            pady=2,
            font=("DejaVu Sans Mono", 7, "bold"),
            command=self._on_clear_db,
        ).pack(side="right", padx=(4, 0))

        tk.Button(
            r_top,
            text="PIN LAST 30S",
            bg="#27272A",
            fg="#FAFAFA",
            relief="flat",
            padx=8,
            pady=2,
            font=("DejaVu Sans Mono", 7, "bold"),
            command=self._on_pin_recent_victim,
        ).pack(side="right")

        self.clip_listbox = tk.Listbox(
            right_col,
            bg="#09090B",
            fg="#E4E4E7",
            selectbackground="#27272A",
            selectforeground="#FF5500",
            relief="flat",
            highlightthickness=1,
            highlightbackground="#27272A",
            font=("DejaVu Sans Mono", 8),
        )
        self.clip_listbox.pack(fill="both", expand=True)

    def _create_metric_card(self, parent, title: str, value: str, subtitle: str, color: str):
        tk = self.tk
        card = tk.Frame(parent, bg="#121215", padx=14, pady=10)
        card.pack(side="left", fill="x", expand=True, padx=(0, 10))
        tk.Label(
            card, text=title, bg="#121215", fg="#71717A", font=("DejaVu Sans Mono", 7, "bold")
        ).pack(anchor="w")
        val_lbl = tk.Label(
            card, text=value, bg="#121215", fg=color, font=("DejaVu Sans Mono", 14, "bold")
        )
        val_lbl.pack(anchor="w", pady=2)
        tk.Label(
            card, text=subtitle, bg="#121215", fg="#71717A", font=("DejaVu Sans Mono", 8)
        ).pack(anchor="w")
        return val_lbl

    def toggle_pill_overlay(self) -> None:
        if self.pill_overlay is None or not self.pill_overlay.win.winfo_exists():
            self.pill_overlay = PinnableRoundPillOverlay(
                self.engine,
                master=self.root,
                on_spoken_callback=self._refresh_all,
            )
        else:
            if self.pill_overlay.win.state() == "withdrawn":
                self.pill_overlay.show_and_focus()
            else:
                self.pill_overlay.hide_or_unfocus()

    def _on_toggle_rec(self) -> None:
        active = self.engine.toggle_recording()
        self.btn_rec_toggle.configure(
            text="REC: ACTIVE" if active else "REC: PAUSED",
            bg="#22C55E" if active else "#EF4444",
        )

    def _on_toggle_hear(self) -> None:
        mon = self.engine.toggle_monitor_self()
        self.btn_hear_toggle.configure(
            text="HEAR SELF: ON" if mon else "HEAR SELF: OFF",
            bg="#27272A" if mon else "#18181B",
            fg="#FAFAFA" if mon else "#71717A",
        )

    def _set_mode(self, mode: str) -> None:
        self.config.voice_mode = mode
        self._refresh_all()

    def _set_fx(self, fx: str) -> None:
        self.config.fx_mode = fx
        self._refresh_all()

    def _switch_model(self, model_id: str) -> None:
        self.lbl_stitch_log.configure(
            text=f"Downloading / switching to STT model '{model_id}'...", fg="#FF5500"
        )

        def _worker() -> None:
            ok, msg = self.engine.vosk.download_and_switch_model(model_id)
            self.root.after(
                0,
                lambda: (
                    self.lbl_stitch_log.configure(
                        text=msg, fg="#22C55E" if ok else "#EF4444"
                    ),
                    self._refresh_all(),
                ),
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _on_clear_db(self) -> None:
        removed = self.db.clear_live_clips(keep_pinned=True)
        self.lbl_stitch_log.configure(
            text=f"Cleared {removed} unpinned live clips from clips.db.", fg="#FF5500"
        )
        self._refresh_all()

    def _on_pin_recent_victim(self) -> None:
        count = self.db.pin_recent_victim("PinnedVictim", seconds_window=60.0)
        self.lbl_stitch_log.configure(
            text=f"Pinned {count} recent lobby clips into permanent profile.", fg="#22C55E"
        )
        self._refresh_all()

    def _simulate_lobby_utterance(self) -> None:
        sr = 16000
        duration_s = 2.1
        t = np.linspace(0.0, duration_s, int(sr * duration_s), dtype=np.float32)
        f0 = 132.0
        carrier = (
            0.55 * np.sin(2.0 * np.pi * f0 * t)
            + 0.25 * np.sin(2.0 * np.pi * (f0 * 2.0) * t)
            + 0.12 * np.sin(2.0 * np.pi * (f0 * 3.0) * t)
        ).astype(np.float32)

        env = np.zeros_like(t)
        for s0, s1 in [(0.05, 0.55), (0.60, 0.90), (0.96, 1.62), (1.67, 2.02)]:
            idx0, idx1 = int(s0 * sr), int(s1 * sr)
            env[idx0:idx1] = 0.35

        audio = carrier * env
        words = [
            WordTimestamp("hello", 0.05, 0.30, 0.95),
            WordTimestamp("my", 0.30, 0.55, 0.94),
            WordTimestamp("name", 0.60, 0.90, 0.96),
            WordTimestamp("is", 0.96, 1.16, 0.93),
            WordTimestamp("the", 1.16, 1.35, 0.95),
            WordTimestamp("real", 1.35, 1.62, 0.94),
            WordTimestamp("human", 1.67, 2.02, 0.97),
        ]
        saved, seams = self.engine.ingest_utterance_audio(
            audio, sample_rate=sr, words_override=words, speaker_tag="LobbyPlayer_1"
        )
        self.lbl_stitch_log.configure(
            text=f"Injected utterance: {len(saved)} clips extracted (1-word + phrases).",
            fg="#22C55E",
        )
        self._refresh_all()

    def _on_studio_say(self) -> None:
        txt = self.studio_entry_var.get().strip()
        if not txt:
            return
        res = self.engine.say(
            txt,
            voice_mode=self.config.voice_mode,
            fx_mode=self.config.fx_mode,
            play_audio=True,
            blocking=False,
        )
        chunk_desc = " + ".join(
            f'["{c.matched_text}" {int(c.pitch_hz)}Hz]' for c in res.chunks
        )
        self.lbl_stitch_log.configure(
            text=f"Stitched in {res.total_ms:.1f}ms ({res.fx_mode}): {chunk_desc}",
            fg="#22C55E",
        )
        self._refresh_all()

    def _draw_waveform_and_seams(self) -> None:
        c = self.wf_canvas
        c.delete("all")
        w = max(560, c.winfo_width())
        h = max(140, c.winfo_height())

        y_thresh = int(h * 0.72)
        c.create_line(0, y_thresh, w, y_thresh, fill="#3F3F46", dash=(4, 4))

        wf = self.engine.last_waveform
        if len(wf) > 16:
            step = max(1, len(wf) // (w // 2))
            pts = []
            mid_y = h // 2
            for idx in range(0, len(wf), step):
                x = int((idx / float(len(wf))) * (w - 20)) + 10
                amp = float(wf[idx])
                y = int(mid_y - amp * (h * 0.42))
                pts.extend([x, y])
            if len(pts) >= 4:
                c.create_line(*pts, fill="#FAFAFA", width=1.5)

        seams = self.engine.last_seams
        if seams:
            total_t = max(2.1, max(s.seam_time_s for s in seams) + 0.4)
            for idx, s in enumerate(seams, start=1):
                x = int((s.seam_time_s / total_t) * (w - 40)) + 20
                color = "#FF5500" if s.is_bleeding else "#22C55E"
                tag = "BLEED" if s.is_bleeding else "CLEAN"
                c.create_line(x, 16, x, h - 16, fill=color, width=2)
                c.create_text(
                    x,
                    12,
                    text=f"#{idx} {s.left_word}->{s.right_word} ({tag})",
                    fill=color,
                    font=("DejaVu Sans Mono", 7, "bold"),
                )

    def _refresh_all(self) -> None:
        stats = self.db.get_stats()
        self.lbl_arena.configure(text=f"{stats['arena_mb']:.2f} / {stats['max_arena_mb']} MB")
        self.lbl_clips.configure(
            text=f"{stats['live_clips']} Live ({stats['single_words_live']} 1W)"
        )
        self.lbl_model.configure(text=self.config.stt_model_id)

        for k, b in self.mode_buttons.items():
            if k == self.config.voice_mode:
                b.configure(bg="#FAFAFA", fg="#09090B")
            else:
                b.configure(bg="#18181B", fg="#A1A1AA")

        for fk, fb in self.fx_buttons.items():
            if fk == self.config.fx_mode:
                fb.configure(bg="#FF5500", fg="#09090B")
            else:
                fb.configure(bg="#18181B", fg="#A1A1AA")

        for mk, mb in self.model_buttons.items():
            if mk == self.config.stt_model_id:
                mb.configure(bg="#22C55E", fg="#09090B")
            else:
                mb.configure(bg="#18181B", fg="#A1A1AA")

        self.clip_listbox.delete(0, "end")
        for clip in self.db.get_all_clips(include_starter=True)[:120]:
            tag = "PIN" if clip.pinned else ("LIVE" if clip.priority > 0 else "PACK")
            wc = f"{clip.word_count}W"
            row_txt = (
                f"[{tag:<4s}|{wc}] #{clip.id:<3d} {clip.text:<18s} "
                f"{int(clip.pitch_hz):>3d}Hz c:{clip.confidence:.2f}"
            )
            self.clip_listbox.insert("end", row_txt)

        self._draw_waveform_and_seams()

    def run(self) -> None:
        self.root.mainloop()
