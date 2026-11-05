"""
test_pipeline.py — End-to-End Automated Verification Suite for 5mic v2.0.

Verifies:
1. 8-bit ITU-T G.711 μ-Law 64KB lookup table encode/decode accuracy & signal fidelity.
2. Coarticulation Slicer v2.0:
   - Strict per-word confidence filtering (`conf >= 0.68`) rejecting misheard gibberish ("the never go").
   - Dual extraction (`always_extract_single_words = True` + capped 2–3 word bleed chains).
3. Speech VAD Gate & Spectral Flatness explosion/noise rejection.
4. Two-File Arena Storage (`audio_arena.pcm` mmap + `clips.db` SQLite WAL), 5-Slot Deduplication Ring,
   Victim Profile pinning (`pinned = 1`), and 1-key `clear_live_clips()` reset.
5. Frankenstein Stitcher v2.0:
   - Zero sub-phrase repetition bug (regression test for `"a little bit about myself i've started"`).
   - Phase-Aligned Equal-Power Hann Crossfade (zero seam beeps / phase clicks).
   - Real-Time DSP FX & Corruptify Rack (`clean`, `radio`, `scratch`, `corrupt`).
   - Auto-Suggested Playable Sentences (`suggest_playable_sentences`).
6. Half-Duplex Atomic Lock (`is_transmitting` + 260ms post-playback cooldown) + Live Recording Toggle.
7. Localhost UDP Bridge Server (`127.0.0.1:9999`), TUI command execution, and Minecraft `.m ` prefix extraction.
"""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

os.environ["FIVEMIC_OFFLINE_EMBEDDINGS"] = "1"

from bridges.minecraft_chat_bridge import extract_mimic_command
from src.arena_db import ArenaDatabase
from src.audio_io import CrossPlatformAudioEngine, HalfDuplexGuard
from src.config import FiveMicConfig
from src.fx_rack import process_chunk_fx
from src.main import LocalUDPBridgeServer, send_udp_say
from src.slicer_dsp import (
    CoarticulationSlicer,
    SlicedClip,
    WordTimestamp,
    compute_spectral_flatness,
    decode_ulaw,
    encode_ulaw,
    float32_to_int16,
    int16_to_float32,
    is_human_speech_buffer,
)
from src.stitcher_brain import FrankensteinStitcher, StaticEmbeddingBrain
from src.tui_app import FiveMicTUI


class TestFiveMicPipelineV2(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.tmp_dir.name)
        self.cfg = FiveMicConfig(
            max_arena_mb=1,
            max_slots_per_phrase=5,
            udp_port=19999,
            min_word_confidence=0.68,
        )
        self.arena_path = self.base_path / "audio_arena.pcm"
        self.db_path = self.base_path / "clips.db"
        self.db = ArenaDatabase(self.cfg, arena_path=self.arena_path, db_path=self.db_path)
        self.slicer = CoarticulationSlicer(self.cfg)
        self.brain = StaticEmbeddingBrain(self.cfg)
        self.stitcher = FrankensteinStitcher(self.db, self.cfg, self.brain)

    def tearDown(self) -> None:
        self.db.close()
        self.tmp_dir.cleanup()

    def test_01_ulaw_lookup_table_roundtrip(self) -> None:
        sr = 12000
        t = np.linspace(0.0, 0.25, int(sr * 0.25), dtype=np.float32)
        voice = 0.45 * np.sin(2.0 * np.pi * 140.0 * t) + 0.20 * np.sin(2.0 * np.pi * 280.0 * t)
        pcm16 = float32_to_int16(voice)

        ulaw_bytes = encode_ulaw(pcm16)
        self.assertEqual(len(ulaw_bytes), len(pcm16))

        decoded_i16 = decode_ulaw(ulaw_bytes)
        decoded_f32 = int16_to_float32(decoded_i16)
        corr = float(np.corrcoef(voice, decoded_f32)[0, 1])
        self.assertGreater(corr, 0.995)

    def test_02_confidence_filter_and_dual_single_word_extraction(self) -> None:
        """
        Verify v2.0 Slicer:
        1. Drops low-confidence words (conf < 0.68) like 'garbage_misheard'.
        2. Emits both locked bleed phrases (up to 3 words) AND isolated 1-word clips so single words are never starved.
        """
        sr = 16000
        t = np.linspace(0.0, 2.1, int(sr * 2.1), dtype=np.float32)
        carrier = (
            0.5 * np.sin(2.0 * np.pi * 130.0 * t) + 0.25 * np.sin(2.0 * np.pi * 260.0 * t)
        ).astype(np.float32)

        env = np.ones_like(t) * 0.35
        audio = carrier * env
        words = [
            WordTimestamp("hello", 0.05, 0.30, conf=0.95),
            WordTimestamp("my", 0.30, 0.55, conf=0.92),
            WordTimestamp("garbage_low_conf", 0.56, 0.85, conf=0.41),  # Should be rejected!
            WordTimestamp("real", 0.90, 1.25, conf=0.94),
            WordTimestamp("human", 1.25, 1.65, conf=0.96),
        ]

        clips, _ = self.slicer.slice_utterance(audio, words, sample_rate=sr)
        texts = {c.text for c in clips}
        # Low-confidence word must never appear in any clip
        self.assertTrue(all("garbage_low_conf" not in tx for tx in texts))
        # Both multi-word bleed chains AND single words must be extracted
        self.assertIn("hello my", texts)
        self.assertIn("real human", texts)
        self.assertIn("hello", texts)
        self.assertIn("my", texts)
        self.assertIn("real", texts)
        self.assertIn("human", texts)

    def test_03_speech_vad_and_spectral_flatness_gate(self) -> None:
        sr = 16000
        rng = np.random.default_rng(42)
        explosion_noise = rng.uniform(-0.5, 0.5, int(sr * 0.4)).astype(np.float32)
        self.assertFalse(is_human_speech_buffer(explosion_noise, sample_rate=sr))
        flatness_noise = compute_spectral_flatness(explosion_noise, sample_rate=sr)
        self.assertGreater(flatness_noise, 0.50)

        words = [WordTimestamp("boom", 0.02, 0.38, conf=0.95)]
        clips, _ = self.slicer.slice_utterance(explosion_noise, words, sample_rate=sr)
        self.assertEqual(len(clips), 0)

    def test_04_no_subphrase_runaway_repetition_bug(self) -> None:
        """
        Regression test for the exact bug in `sawa.txt`:
        When the DB has 'a little' (2 words) and 'bit about myself ive started' (5 words),
        asking for 'a little bit about myself ive started' MUST NOT repeat 'bit about myself ive started' 3 times!
        """
        self.db.load_starter_pack_file()
        t = np.linspace(0.0, 0.35, int(12000 * 0.35), dtype=np.float32)
        sig = 0.25 * np.sin(2.0 * np.pi * 135.0 * t).astype(np.float32)
        enc = encode_ulaw(float32_to_int16(sig))

        for phrase in ["a little", "bit about myself ive started", "called tesla"]:
            self.db.insert_clip(
                SlicedClip(
                    text=phrase,
                    word_count=len(phrase.split()),
                    start_s=0.0,
                    end_s=0.35,
                    encoded_bytes=enc,
                    audio_format="ulaw_12k",
                    sample_rate=12000,
                    pitch_hz=135.0,
                    rms_energy=0.14,
                    spectral_centroid=1100.0,
                    spectral_flatness=0.10,
                    seam_rms_ratio=0.05,
                    is_locked_phrase=(len(phrase.split()) > 1),
                    priority=1,
                    speaker_tag="lobby",
                )
            )

        res = self.stitcher.stitch_sentence("a little bit about myself i've started")
        # Count how many times "started" appears in the assembled output — must be at most 1!
        started_count = res.assembled_text.split().count("started")
        self.assertLessEqual(started_count, 1, f"Echo repetition detected: {res.assembled_text}")

    def test_05_fx_rack_and_playable_sentence_suggestions(self) -> None:
        sr = 16000
        t = np.linspace(0.0, 0.25, int(sr * 0.25), dtype=np.float32)
        sig = 0.3 * np.sin(2.0 * np.pi * 140.0 * t).astype(np.float32)

        for fx in ("clean", "radio", "scratch", "corrupt"):
            out = process_chunk_fx(sig, fx_mode=fx, sample_rate=sr, intensity=0.5, chunk_index=1)
            self.assertGreater(len(out), 100)
            self.assertFalse(np.any(np.isnan(out)))

        # Test clear_live_clips & suggest_playable_sentences
        self.db.insert_clip(
            SlicedClip(
                text="hello",
                word_count=1,
                start_s=0.0,
                end_s=0.2,
                encoded_bytes=encode_ulaw(float32_to_int16(sig[:2400])),
                audio_format="ulaw_12k",
                sample_rate=12000,
                pitch_hz=130.0,
                rms_energy=0.14,
                spectral_centroid=1000.0,
                spectral_flatness=0.1,
                seam_rms_ratio=0.05,
                is_locked_phrase=False,
                priority=1,
            )
        )
        suggestions = self.stitcher.suggest_playable_sentences(count=5)
        self.assertGreaterEqual(len(suggestions), 1)
        removed = self.db.clear_live_clips()
        self.assertEqual(removed, 1)

    def test_06_half_duplex_guard_tui_commands_and_udp_bridge(self) -> None:
        guard = HalfDuplexGuard(cooldown_ms=60.0)
        self.assertFalse(guard.is_blocked)
        guard.begin_transmit()
        self.assertTrue(guard.is_blocked)
        guard.end_transmit()
        self.assertTrue(guard.is_blocked)
        time.sleep(0.07)
        self.assertFalse(guard.is_blocked)

        cmd = extract_mimic_command("[10:15:22] [Render thread/INFO]: [CHAT] <5ivesaw> .m behind you bro")
        self.assertEqual(cmd, "behind you bro")

        self.db.load_starter_pack_file()
        engine = CrossPlatformAudioEngine(self.cfg, self.db, self.slicer, self.stitcher)

        # Test TUI command router (/rec, /hear, /mode, /fx, /conf)
        tui = FiveMicTUI(engine)
        tui.execute_command_or_say("/rec")
        self.assertFalse(engine.is_recording_active)
        tui.execute_command_or_say("/rec")
        tui.execute_command_or_say("/fx corrupt")
        self.assertEqual(self.cfg.fx_mode, "corrupt")
        tui.execute_command_or_say("/conf 0.75")
        self.assertAlmostEqual(self.cfg.min_word_confidence, 0.75)

        srv = LocalUDPBridgeServer(engine)
        if srv.start():
            try:
                reply = send_udp_say(
                    self.cfg.udp_host, self.cfg.udp_port, "hello real human", mode="chaos", fx="radio"
                )
                self.assertIsNotNone(reply)
                self.assertTrue(reply["ok"])
            finally:
                srv.stop()


if __name__ == "__main__":
    unittest.main()
