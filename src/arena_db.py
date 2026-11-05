"""
arena_db.py — Two-File Arena Storage System (`audio_arena.pcm` + `clips.db` in SQLite WAL Mode).
"""

from __future__ import annotations

import mmap
import sqlite3
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import FiveMicConfig
from .slicer_dsp import SlicedClip, decode_ulaw, int16_to_float32, resample_audio


@dataclass
class ClipRecord:
    id: int
    text: str
    word_count: int
    pcm_offset: int
    pcm_length: int
    pitch_hz: float
    rms_energy: float
    spectral_centroid: float
    created_at: float
    seam_rms_ratio: float = 0.10
    is_locked_phrase: int = 0
    priority: int = 1
    pinned: int = 0
    speaker_tag: str = "lobby"
    audio_format: str = "ulaw_12k"
    sample_rate: int = 12000
    confidence: float = 1.0


class ArenaDatabase:
    """Thread-safe two-file Arena storage manager (`audio_arena.pcm` + `clips.db`)."""

    def __init__(
        self,
        config: Optional[FiveMicConfig] = None,
        arena_path: Optional[Path] = None,
        db_path: Optional[Path] = None,
    ) -> None:
        self.config = config or FiveMicConfig()
        self.arena_path = Path(arena_path) if arena_path else self.config.resolve_arena_path()
        self.db_path = Path(db_path) if db_path else self.config.resolve_db_path()

        self.arena_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._mmap: Optional[mmap.mmap] = None
        self._mmap_size: int = 0

        if not self.arena_path.exists():
            self.arena_path.write_bytes(b"")

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._refresh_mmap()

        self.total_ingested: int = 0
        self.total_dedup_pruned: int = 0
        self.total_ring_evicted: int = 0

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA temp_store=MEMORY;")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS clips (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    word_count INTEGER NOT NULL,
                    pcm_offset INTEGER NOT NULL,
                    pcm_length INTEGER NOT NULL,
                    pitch_hz REAL NOT NULL,
                    rms_energy REAL NOT NULL,
                    spectral_centroid REAL NOT NULL,
                    created_at REAL NOT NULL,
                    seam_rms_ratio REAL DEFAULT 0.10,
                    is_locked_phrase INTEGER DEFAULT 0,
                    priority INTEGER DEFAULT 1,
                    pinned INTEGER DEFAULT 0,
                    speaker_tag TEXT DEFAULT 'lobby',
                    audio_format TEXT DEFAULT 'ulaw_12k',
                    sample_rate INTEGER DEFAULT 12000,
                    confidence REAL DEFAULT 1.0
                );
                """
            )
            # Ensure confidence column exists on older v1 databases
            cols = {r[1] for r in cur.execute("PRAGMA table_info(clips)").fetchall()}
            if "confidence" not in cols:
                cur.execute("ALTER TABLE clips ADD COLUMN confidence REAL DEFAULT 1.0;")

            cur.execute("CREATE INDEX IF NOT EXISTS idx_clips_text ON clips(text);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_clips_priority ON clips(priority, pinned);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_clips_created ON clips(created_at);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_clips_speaker ON clips(speaker_tag);")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS free_blocks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pcm_offset INTEGER NOT NULL,
                    pcm_length INTEGER NOT NULL
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_free_blocks_len ON free_blocks(pcm_length);"
            )
            self._conn.commit()

    def _close_mmap(self) -> None:
        if self._mmap is not None:
            try:
                self._mmap.close()
            except Exception:
                pass
            self._mmap = None
            self._mmap_size = 0

    def _refresh_mmap(self) -> None:
        self._close_mmap()
        if not self.arena_path.exists():
            return
        size = self.arena_path.stat().st_size
        if size <= 0:
            return
        try:
            f = open(self.arena_path, "rb")
            self._mmap = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._mmap_size = size
            f.close()
        except Exception:
            self._mmap = None
            self._mmap_size = 0

    def _allocate_and_write_bytes(self, data: bytes) -> Tuple[int, int]:
        length = len(data)
        if length == 0:
            return 0, 0

        cur = self._conn.cursor()

        row = cur.execute(
            """
            SELECT id, pcm_offset, pcm_length
            FROM free_blocks
            WHERE pcm_length >= ?
            ORDER BY pcm_length ASC
            LIMIT 1
            """,
            (length,),
        ).fetchone()

        if row is not None:
            block_id = int(row["id"])
            offset = int(row["pcm_offset"])
            block_len = int(row["pcm_length"])
            cur.execute("DELETE FROM free_blocks WHERE id = ?", (block_id,))
            remainder = block_len - length
            if remainder >= 64:
                cur.execute(
                    "INSERT INTO free_blocks (pcm_offset, pcm_length) VALUES (?, ?)",
                    (offset + length, remainder),
                )
            with open(self.arena_path, "r+b") as f:
                f.seek(offset)
                f.write(data)
            self._refresh_mmap()
            return offset, length

        current_file_size = self.arena_path.stat().st_size if self.arena_path.exists() else 0
        max_bytes = self.config.max_arena_bytes
        if current_file_size + length > max_bytes:
            self._evict_oldest_unpinned(needed_bytes=max(length * 4, 65536))
            row2 = cur.execute(
                """
                SELECT id, pcm_offset, pcm_length
                FROM free_blocks
                WHERE pcm_length >= ?
                ORDER BY pcm_length ASC
                LIMIT 1
                """,
                (length,),
            ).fetchone()
            if row2 is not None:
                block_id = int(row2["id"])
                offset = int(row2["pcm_offset"])
                block_len = int(row2["pcm_length"])
                cur.execute("DELETE FROM free_blocks WHERE id = ?", (block_id,))
                remainder = block_len - length
                if remainder >= 64:
                    cur.execute(
                        "INSERT INTO free_blocks (pcm_offset, pcm_length) VALUES (?, ?)",
                        (offset + length, remainder),
                    )
                with open(self.arena_path, "r+b") as f:
                    f.seek(offset)
                    f.write(data)
                self._refresh_mmap()
                return offset, length

        with open(self.arena_path, "ab") as f:
            offset = f.tell()
            f.write(data)
        self._refresh_mmap()
        return offset, length

    def _evict_oldest_unpinned(self, needed_bytes: int) -> int:
        cur = self._conn.cursor()
        rows = cur.execute(
            """
            SELECT id, pcm_offset, pcm_length
            FROM clips
            WHERE pinned = 0 AND priority > 0
            ORDER BY created_at ASC
            LIMIT 250
            """
        ).fetchall()

        freed = 0
        for r in rows:
            cid = int(r["id"])
            off = int(r["pcm_offset"])
            ln = int(r["pcm_length"])
            cur.execute("DELETE FROM clips WHERE id = ?", (cid,))
            cur.execute(
                "INSERT INTO free_blocks (pcm_offset, pcm_length) VALUES (?, ?)",
                (off, ln),
            )
            freed += ln
            self.total_ring_evicted += 1
            if freed >= needed_bytes:
                break
        self._conn.commit()
        return freed

    def clear_live_clips(self, keep_pinned: bool = True) -> int:
        """
        One-command / one-key reset of recorded live clips without deleting the starter pack
        or killing the daemon!
        """
        with self._lock:
            cur = self._conn.cursor()
            if keep_pinned:
                rows = cur.execute(
                    "SELECT id, pcm_offset, pcm_length FROM clips WHERE priority > 0 AND pinned = 0"
                ).fetchall()
            else:
                rows = cur.execute(
                    "SELECT id, pcm_offset, pcm_length FROM clips WHERE priority > 0"
                ).fetchall()

            for r in rows:
                cur.execute("DELETE FROM clips WHERE id = ?", (int(r["id"]),))
                cur.execute(
                    "INSERT INTO free_blocks (pcm_offset, pcm_length) VALUES (?, ?)",
                    (int(r["pcm_offset"]), int(r["pcm_length"])),
                )
            self._conn.commit()
            return len(rows)

    def insert_clip(self, clip: SlicedClip, pinned: int = 0) -> Optional[int]:
        norm_text = " ".join(clip.text.strip().lower().split())
        if not norm_text or len(clip.encoded_bytes) == 0:
            return None

        with self._lock:
            self.total_ingested += 1
            cur = self._conn.cursor()

            existing_rows = cur.execute(
                """
                SELECT * FROM clips
                WHERE text = ? AND priority = ? AND pinned = 0
                ORDER BY created_at ASC
                """,
                (norm_text, clip.priority),
            ).fetchall()

            max_slots = max(1, int(self.config.max_slots_per_phrase))
            if len(existing_rows) >= max_slots and pinned == 0:
                existing = [self._row_to_record(r) for r in existing_rows]
                victim_to_replace = self._select_slot_to_replace(existing, clip)
                if victim_to_replace is None:
                    self.total_dedup_pruned += 1
                    return None

                cur.execute("DELETE FROM clips WHERE id = ?", (victim_to_replace.id,))
                cur.execute(
                    "INSERT INTO free_blocks (pcm_offset, pcm_length) VALUES (?, ?)",
                    (victim_to_replace.pcm_offset, victim_to_replace.pcm_length),
                )
                self.total_dedup_pruned += 1

            offset, length = self._allocate_and_write_bytes(clip.encoded_bytes)
            now = time.time()
            cur.execute(
                """
                INSERT INTO clips (
                    text, word_count, pcm_offset, pcm_length,
                    pitch_hz, rms_energy, spectral_centroid, created_at,
                    seam_rms_ratio, is_locked_phrase, priority, pinned,
                    speaker_tag, audio_format, sample_rate, confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    norm_text,
                    int(clip.word_count),
                    int(offset),
                    int(length),
                    float(clip.pitch_hz),
                    float(clip.rms_energy),
                    float(clip.spectral_centroid),
                    float(now),
                    float(clip.seam_rms_ratio),
                    1 if clip.is_locked_phrase else 0,
                    int(clip.priority),
                    int(pinned),
                    str(clip.speaker_tag),
                    str(clip.audio_format),
                    int(clip.sample_rate),
                    float(getattr(clip, "confidence", 1.0)),
                ),
            )
            clip_id = int(cur.lastrowid)
            self._conn.commit()
            return clip_id

    def _select_slot_to_replace(
        self, existing: Sequence[ClipRecord], candidate: SlicedClip
    ) -> Optional[ClipRecord]:
        if not existing:
            return None

        cleanest = min(existing, key=lambda c: c.seam_rms_ratio)
        lowest_pitch = min(existing, key=lambda c: c.pitch_hz)
        highest_pitch = max(existing, key=lambda c: c.pitch_hz)

        protected_ids = {cleanest.id, lowest_pitch.id, highest_pitch.id}
        replaceable = [c for c in existing if c.id not in protected_ids]
        if not replaceable:
            replaceable = list(existing)

        worst_slot = max(replaceable, key=lambda c: c.seam_rms_ratio)

        is_cleaner = candidate.seam_rms_ratio < (worst_slot.seam_rms_ratio + 0.02)
        is_new_low = candidate.pitch_hz < lowest_pitch.pitch_hz - 5.0
        is_new_high = candidate.pitch_hz > highest_pitch.pitch_hz + 5.0

        if is_cleaner or is_new_low or is_new_high:
            return worst_slot
        return None

    def read_clip_bytes(self, pcm_offset: int, pcm_length: int) -> bytes:
        if pcm_length <= 0:
            return b""
        with self._lock:
            if (
                self._mmap is not None
                and pcm_offset >= 0
                and (pcm_offset + pcm_length) <= self._mmap_size
            ):
                return self._mmap[pcm_offset : pcm_offset + pcm_length]

            if not self.arena_path.exists():
                return b""
            with open(self.arena_path, "rb") as f:
                f.seek(pcm_offset)
                return f.read(pcm_length)

    def decode_clip_to_float32(
        self, record: ClipRecord, target_sr: int = 16000
    ) -> np.ndarray:
        raw = self.read_clip_bytes(record.pcm_offset, record.pcm_length)
        if not raw:
            return np.zeros(0, dtype=np.float32)

        if record.audio_format.startswith("ulaw"):
            pcm16 = decode_ulaw(raw)
        else:
            pcm16 = np.frombuffer(raw, dtype=np.int16)

        f32 = int16_to_float32(pcm16)
        return resample_audio(f32, record.sample_rate, target_sr)

    def _row_to_record(self, row: sqlite3.Row) -> ClipRecord:
        keys = row.keys()
        return ClipRecord(
            id=int(row["id"]),
            text=str(row["text"]),
            word_count=int(row["word_count"]),
            pcm_offset=int(row["pcm_offset"]),
            pcm_length=int(row["pcm_length"]),
            pitch_hz=float(row["pitch_hz"]),
            rms_energy=float(row["rms_energy"]),
            spectral_centroid=float(row["spectral_centroid"]),
            created_at=float(row["created_at"]),
            seam_rms_ratio=float(row["seam_rms_ratio"]),
            is_locked_phrase=int(row["is_locked_phrase"]),
            priority=int(row["priority"]),
            pinned=int(row["pinned"]),
            speaker_tag=str(row["speaker_tag"]),
            audio_format=str(row["audio_format"]),
            sample_rate=int(row["sample_rate"]),
            confidence=float(row["confidence"]) if "confidence" in keys else 1.0,
        )

    def get_all_clips(self, include_starter: bool = True) -> List[ClipRecord]:
        with self._lock:
            cur = self._conn.cursor()
            if include_starter:
                rows = cur.execute(
                    "SELECT * FROM clips ORDER BY priority DESC, created_at DESC"
                ).fetchall()
            else:
                rows = cur.execute(
                    "SELECT * FROM clips WHERE priority > 0 ORDER BY created_at DESC"
                ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def get_clips_by_text(
        self, text: str, include_starter: bool = True
    ) -> List[ClipRecord]:
        norm = " ".join(text.strip().lower().split())
        with self._lock:
            cur = self._conn.cursor()
            if include_starter:
                rows = cur.execute(
                    """
                    SELECT * FROM clips
                    WHERE text = ?
                    ORDER BY priority DESC, seam_rms_ratio ASC, created_at DESC
                    """,
                    (norm,),
                ).fetchall()
            else:
                rows = cur.execute(
                    """
                    SELECT * FROM clips
                    WHERE text = ? AND priority > 0
                    ORDER BY seam_rms_ratio ASC, created_at DESC
                    """,
                    (norm,),
                ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def get_most_recent_lobby_clip(self) -> Optional[ClipRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM clips WHERE priority > 0 ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            return self._row_to_record(row) if row else None

    def pin_clip(self, clip_id: int, pinned: bool = True, speaker_tag: Optional[str] = None) -> bool:
        with self._lock:
            cur = self._conn.cursor()
            if speaker_tag is not None:
                cur.execute(
                    "UPDATE clips SET pinned = ?, speaker_tag = ? WHERE id = ?",
                    (1 if pinned else 0, speaker_tag, clip_id),
                )
            else:
                cur.execute(
                    "UPDATE clips SET pinned = ? WHERE id = ?",
                    (1 if pinned else 0, clip_id),
                )
            self._conn.commit()
            return cur.rowcount > 0

    def pin_recent_victim(self, profile_name: str, seconds_window: float = 30.0) -> int:
        cutoff = time.time() - seconds_window
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                UPDATE clips
                SET pinned = 1, speaker_tag = ?
                WHERE priority > 0 AND created_at >= ?
                """,
                (profile_name, cutoff),
            )
            count = cur.rowcount
            self._conn.commit()
            return count

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            cur = self._conn.cursor()
            total_clips = int(cur.execute("SELECT COUNT(*) FROM clips").fetchone()[0])
            live_clips = int(
                cur.execute("SELECT COUNT(*) FROM clips WHERE priority > 0").fetchone()[0]
            )
            starter_clips = int(
                cur.execute("SELECT COUNT(*) FROM clips WHERE priority = 0").fetchone()[0]
            )
            pinned_clips = int(
                cur.execute("SELECT COUNT(*) FROM clips WHERE pinned = 1").fetchone()[0]
            )
            locked_phrases = int(
                cur.execute(
                    "SELECT COUNT(*) FROM clips WHERE is_locked_phrase = 1 AND priority > 0"
                ).fetchone()[0]
            )
            single_words_live = int(
                cur.execute(
                    "SELECT COUNT(*) FROM clips WHERE word_count = 1 AND priority > 0"
                ).fetchone()[0]
            )
            distinct_phrases = int(
                cur.execute("SELECT COUNT(DISTINCT text) FROM clips WHERE priority > 0").fetchone()[
                    0
                ]
            )
            arena_bytes = self.arena_path.stat().st_size if self.arena_path.exists() else 0
            free_bytes_row = cur.execute(
                "SELECT COALESCE(SUM(pcm_length), 0) FROM free_blocks"
            ).fetchone()
            recyclable_bytes = int(free_bytes_row[0]) if free_bytes_row else 0

            return {
                "total_clips": total_clips,
                "live_clips": live_clips,
                "single_words_live": single_words_live,
                "starter_clips": starter_clips,
                "pinned_clips": pinned_clips,
                "locked_phrases": locked_phrases,
                "distinct_phrases": distinct_phrases,
                "arena_bytes": arena_bytes,
                "arena_mb": round(arena_bytes / (1024.0 * 1024.0), 3),
                "max_arena_mb": self.config.max_arena_mb,
                "recyclable_bytes": recyclable_bytes,
                "total_ingested": self.total_ingested,
                "total_dedup_pruned": self.total_dedup_pruned,
                "total_ring_evicted": self.total_ring_evicted,
                "arena_path": str(self.arena_path),
                "db_path": str(self.db_path),
            }

    def load_starter_pack_file(self, pack_path: Optional[Path] = None) -> int:
        target = pack_path or self.config.resolve_asset_path(self.config.starter_pack_path)
        if not target.exists():
            return 0

        with self._lock:
            existing_starter = int(
                self._conn.execute("SELECT COUNT(*) FROM clips WHERE priority = 0").fetchone()[0]
            )
            if existing_starter > 0:
                return 0

            blob = target.read_bytes()
            if len(blob) < 16 or blob[:8] != b"5MICPACK":
                return 0

            _ver, count = struct.unpack("<II", blob[8:16])
            pos = 16
            loaded = 0
            for _ in range(count):
                if pos + 2 > len(blob):
                    break
                (t_len,) = struct.unpack("<H", blob[pos : pos + 2])
                pos += 2
                text = blob[pos : pos + t_len].decode("utf-8", errors="ignore")
                pos += t_len
                wc, sr, pitch, rms, centroid, a_len = struct.unpack(
                    "<BHfffI", blob[pos : pos + 19]
                )
                pos += 19
                audio_bytes = blob[pos : pos + a_len]
                pos += a_len

                clip = SlicedClip(
                    text=text,
                    word_count=int(wc),
                    start_s=0.0,
                    end_s=round(a_len / float(max(1, sr)), 4),
                    encoded_bytes=audio_bytes,
                    audio_format="ulaw_12k",
                    sample_rate=int(sr),
                    pitch_hz=round(float(pitch), 2),
                    rms_energy=round(float(rms), 5),
                    spectral_centroid=round(float(centroid), 2),
                    spectral_flatness=0.12,
                    seam_rms_ratio=0.04,
                    is_locked_phrase=(int(wc) > 1),
                    priority=0,
                    speaker_tag="starter_pack",
                    confidence=1.0,
                )
                if self.insert_clip(clip) is not None:
                    loaded += 1
            return loaded

    def close(self) -> None:
        with self._lock:
            self._close_mmap()
            try:
                self._conn.close()
            except Exception:
                pass
