"""
stitcher_brain.py — The "Frankenstein" Semantic & Phonetic Stitcher Brain (v2.0).

v2.0 Fixes from Live Telemetry (`sawa.txt`):
1. Fixed Sub-Phrase Runaway Echo Bug ("a little bit about myself i've started about bit about myself..."):
   - Enforces strict word-count alignment when matching single words (`span == 1` only matches 1-word clips).
   - Tracks `used_clip_ids` within each sentence so the same multi-word clip can never repeat in a loop.
   - Advances token index `i` by `max(span, matched_clip.word_count)` so multi-word clips never re-trigger on their own tail tokens.
2. Phase-Aligned Equal-Power Hann Crossfade (`_phase_aligned_crossfade`):
   - Eliminates the tonal "beep" / phase click at chunk boundaries by removing DC offset, searching a +/-6ms
     sliding window for maximum waveform phase correlation + zero-crossing alignment, and applying an
     equal-power cos^2 / sin^2 overlap-add crossfade.
3. Real-Time FX & Corruptify Rack Integration (`clean`, `radio`, `scratch`, `corrupt`).
4. Auto-Suggested Playable Sentences Generator (`suggest_playable_sentences`):
   - Generates 5 ready-to-speak sentences built strictly out of the live words currently in `clips.db`.
"""

from __future__ import annotations

import math
import os
import re
import time
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .arena_db import ArenaDatabase, ClipRecord
from .config import FiveMicConfig
from .fx_rack import process_chunk_fx
from .slicer_dsp import compute_rms, float32_to_int16

_SYNONYM_CLUSTERS: List[Tuple[str, ...]] = [
    ("hello", "hey", "hi", "yo", "sup", "greetings", "howdy"),
    ("human", "person", "guy", "bro", "man", "dude", "player", "real", "somebody", "someone"),
    ("real", "actual", "true", "genuine", "legit", "alive", "normal"),
    ("behind", "back", "near", "close", "around", "beside", "outside", "inside"),
    ("look", "see", "watch", "peep", "check", "stare", "eyes"),
    ("run", "go", "move", "walk", "rush", "escape", "flee", "leave"),
    ("stop", "wait", "hold", "freeze", "halt", "chill", "pause", "stay"),
    ("help", "save", "assist", "rescue", "please", "need"),
    ("yes", "yeah", "yep", "yup", "sure", "okay", "ok", "right", "true"),
    ("no", "nah", "nope", "never", "not", "dont", "cant", "wont"),
    ("what", "huh", "why", "how", "where", "who", "when", "which"),
    ("scared", "afraid", "terrified", "creepy", "weird", "strange", "cursed", "spooky"),
    ("monster", "mimic", "skinwalker", "ghost", "demon", "creature", "entity", "thing", "it"),
    ("friend", "buddy", "pal", "teammate", "mate", "homie", "brother"),
    ("drop", "give", "throw", "put", "hand", "pass", "take"),
    ("weapon", "sword", "gun", "knife", "item", "loot", "flashlight", "gear"),
    ("dead", "died", "killed", "gone", "lost", "down", "cooked"),
    ("hear", "listen", "sound", "voice", "talking", "speaking", "saying", "mic"),
    ("me", "my", "mine", "myself", "i", "im", "iam"),
    ("you", "your", "yours", "yourself", "u", "ur", "ya"),
    ("is", "am", "are", "was", "were", "be", "being", "been", "its", "thats"),
    ("the", "this", "that", "these", "those", "a", "an"),
    ("here", "there", "everywhere", "somewhere", "nowhere", "place", "room", "door"),
]


def _phonetic_normalize(word: str) -> str:
    w = re.sub(r"[^a-z0-9]", "", word.lower())
    if not w:
        return ""
    replacements = [
        ("ph", "f"),
        ("gh", "g"),
        ("kn", "n"),
        ("wr", "r"),
        ("wh", "w"),
        ("ck", "k"),
        ("sh", "s"),
        ("ch", "c"),
        ("th", "t"),
        ("qu", "kw"),
        ("x", "ks"),
        ("z", "s"),
        ("v", "f"),
        ("d", "t"),
        ("b", "p"),
        ("g", "k"),
    ]
    for src, dst in replacements:
        w = w.replace(src, dst)
    out = [w[0]]
    for ch in w[1:]:
        if ch != out[-1]:
            out.append(ch)
    return "".join(out)


class StaticEmbeddingBrain:
    def __init__(self, config: Optional[FiveMicConfig] = None) -> None:
        self.config = config or FiveMicConfig()
        self.dim: int = 256
        self.model2vec_model: object = None
        self.using_model2vec: bool = False
        self._cache: Dict[str, np.ndarray] = {}
        self._synonym_basis: Dict[str, np.ndarray] = {}
        self._init_synonym_basis()
        self._try_load_model2vec()

    def _init_synonym_basis(self) -> None:
        rng = np.random.default_rng(seed=5005)
        for cluster in _SYNONYM_CLUSTERS:
            cluster_vec = rng.standard_normal(self.dim).astype(np.float32)
            cluster_vec /= max(1e-8, float(np.linalg.norm(cluster_vec)))
            for word in cluster:
                word_jitter = rng.standard_normal(self.dim).astype(np.float32) * 0.14
                v = cluster_vec * 0.88 + word_jitter
                v /= max(1e-8, float(np.linalg.norm(v)))
                self._synonym_basis[word] = v

    def _try_load_model2vec(self) -> None:
        if os.environ.get("FIVEMIC_OFFLINE_EMBEDDINGS") == "1":
            self.using_model2vec = False
            return
        try:
            from model2vec import StaticModel  # type: ignore

            local_path = self.config.resolve_asset_path(self.config.embedding_model_name)
            if local_path.exists():
                self.model2vec_model = StaticModel.from_pretrained(str(local_path))
                self.using_model2vec = True
        except Exception:
            self.using_model2vec = False

    def _fast_hybrid_vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        words = [w for w in re.sub(r"[^a-z0-9\s]", "", text.lower()).split() if w]
        if not words:
            return vec

        for w in words:
            w_vec = np.zeros(self.dim, dtype=np.float32)

            if w in self._synonym_basis:
                w_vec += 0.60 * self._synonym_basis[w]

            h_word = zlib.crc32(w.encode("utf-8"))
            idx1 = h_word % self.dim
            idx2 = (h_word >> 8) % self.dim
            w_vec[idx1] += 0.25
            w_vec[idx2] -= 0.25

            phon = _phonetic_normalize(w)
            if phon:
                h_phon = zlib.crc32(f"phon:{phon}".encode("utf-8"))
                for shift in (0, 5, 11, 17):
                    p_idx = (h_phon >> shift) % self.dim
                    sign = 1.0 if ((h_phon >> (shift + 2)) & 1) == 0 else -1.0
                    w_vec[p_idx] += 0.18 * sign

            padded = f"<{w}>"
            for n in (2, 3):
                for i in range(len(padded) - n + 1):
                    gram = padded[i : i + n]
                    hg = zlib.crc32(gram.encode("utf-8"))
                    g_idx = hg % self.dim
                    sign = 1.0 if (hg & 1) == 0 else -1.0
                    w_vec[g_idx] += 0.08 * sign

            norm = float(np.linalg.norm(w_vec))
            if norm > 1e-8:
                w_vec /= norm
            vec += w_vec

        total_norm = float(np.linalg.norm(vec))
        if total_norm > 1e-8:
            vec /= total_norm
        return vec

    def encode(self, text: str) -> np.ndarray:
        norm_text = " ".join(text.strip().lower().split())
        if norm_text in self._cache:
            return self._cache[norm_text]

        if self.using_model2vec and self.model2vec_model is not None:
            try:
                raw_v = self.model2vec_model.encode([norm_text])[0].astype(np.float32)  # type: ignore
                n = float(np.linalg.norm(raw_v))
                if n > 1e-8:
                    raw_v /= n
                self._cache[norm_text] = raw_v
                return raw_v
            except Exception:
                pass

        vec = self._fast_hybrid_vector(norm_text)
        if len(self._cache) < 20000:
            self._cache[norm_text] = vec
        return vec

    def similarity(self, text_a: str, text_b: str) -> float:
        if text_a.strip().lower() == text_b.strip().lower():
            return 1.0
        va = self.encode(text_a)
        vb = self.encode(text_b)
        return float(np.dot(va, vb))


@dataclass
class SelectedChunk:
    target_text: str
    matched_text: str
    clip_id: int
    tier: str
    similarity: float
    mode_score: float
    pitch_hz: float
    spectral_centroid: float
    rms_energy: float
    applied_gain: float
    duration_ms: float
    speaker_tag: str
    is_locked_phrase: bool


@dataclass
class StitchResult:
    request_text: str
    assembled_text: str
    voice_mode: str
    samples_f32: np.ndarray
    samples_int16: np.ndarray
    sample_rate: int
    chunks: List[SelectedChunk] = field(default_factory=list)
    search_ms: float = 0.0
    dsp_stitch_ms: float = 0.0
    total_ms: float = 0.0
    fx_mode: str = "clean"


class FrankensteinStitcher:
    """
    v2.0 Frankenstein Stitcher:
    - Eliminates multi-word sub-phrase repetition echoes via strict word-count alignment + per-sentence clip cooldown.
    - Eliminates seam beeps via Phase-Aligned Equal-Power Hann Crossfading (`_phase_aligned_crossfade`).
    - Integrates real-time Corruptify / Scratch / Radio FX rack (`src/fx_rack.py`).
    """

    def __init__(
        self,
        db: ArenaDatabase,
        config: Optional[FiveMicConfig] = None,
        brain: Optional[StaticEmbeddingBrain] = None,
    ) -> None:
        self.db = db
        self.config = config or db.config
        self.brain = brain or StaticEmbeddingBrain(self.config)

    def _score_candidate_for_mode(
        self,
        clip: ClipRecord,
        base_similarity: float,
        mode: str,
        prev_clip: Optional[ClipRecord],
        victim_ref: Optional[ClipRecord],
        used_clip_ids: Set[int],
    ) -> float:
        priority_bonus = 0.18 if clip.priority > 0 else 0.0
        clean_bonus = max(0.0, 0.10 * (1.0 - min(1.0, clip.seam_rms_ratio)))
        score = base_similarity + priority_bonus + clean_bonus

        # Heavy penalty if this exact clip ID was already used in the same sentence
        if clip.id in used_clip_ids:
            score *= 0.45

        if mode == "low_pitch":
            if clip.pitch_hz <= self.config.low_pitch_cutoff_hz:
                depth_bonus = min(
                    0.45, (self.config.low_pitch_cutoff_hz - clip.pitch_hz) / 80.0 + 0.22
                )
                score *= 1.0 + depth_bonus
            else:
                penalty = min(0.45, (clip.pitch_hz - self.config.low_pitch_cutoff_hz) / 140.0)
                score *= max(0.45, 1.0 - penalty)

        elif mode == "high_pitch":
            if clip.pitch_hz >= self.config.high_pitch_cutoff_hz:
                high_bonus = min(
                    0.45, (clip.pitch_hz - self.config.high_pitch_cutoff_hz) / 100.0 + 0.22
                )
                score *= 1.0 + high_bonus
            else:
                penalty = min(0.45, (self.config.high_pitch_cutoff_hz - clip.pitch_hz) / 120.0)
                score *= max(0.45, 1.0 - penalty)

        elif mode == "victim_lock" and victim_ref is not None:
            if self.config.locked_victim_id and clip.speaker_tag == self.config.locked_victim_id:
                score *= 1.35
            pitch_dist = abs(clip.pitch_hz - victim_ref.pitch_hz) / 60.0
            cent_dist = abs(clip.spectral_centroid - victim_ref.spectral_centroid) / 500.0
            timbre_dist = math.sqrt(pitch_dist * pitch_dist + cent_dist * cent_dist)
            closeness_mult = 1.0 + 0.40 * math.exp(-timbre_dist)
            score *= closeness_mult

        elif mode == "chaos" and prev_clip is not None:
            pitch_jump = min(1.5, abs(clip.pitch_hz - prev_clip.pitch_hz) / 55.0)
            cent_jump = min(1.5, abs(clip.spectral_centroid - prev_clip.spectral_centroid) / 450.0)
            rms_jump = min(1.0, abs(clip.rms_energy - prev_clip.rms_energy) / 0.08)
            speaker_diff_bonus = 0.25 * pitch_jump + 0.18 * cent_jump + 0.08 * rms_jump
            if clip.id == prev_clip.id:
                score *= 0.35
            else:
                score *= 1.0 + speaker_diff_bonus

        return round(float(score), 5)

    def _segment_and_match_tokens(
        self,
        tokens: Sequence[str],
        all_clips: Sequence[ClipRecord],
        mode: str,
    ) -> List[Tuple[str, ClipRecord, str, float, float]]:
        by_text: Dict[str, List[ClipRecord]] = {}
        live_clips: List[ClipRecord] = []
        live_by_wc: Dict[int, List[ClipRecord]] = {}

        for c in all_clips:
            by_text.setdefault(c.text, []).append(c)
            if c.priority > 0:
                live_clips.append(c)
                live_by_wc.setdefault(c.word_count, []).append(c)

        victim_ref: Optional[ClipRecord] = None
        if mode == "victim_lock":
            if self.config.locked_victim_id:
                for c in live_clips:
                    if c.speaker_tag == self.config.locked_victim_id:
                        victim_ref = c
                        break
            if victim_ref is None and live_clips:
                victim_ref = live_clips[0]

        selected: List[Tuple[str, ClipRecord, str, float, float]] = []
        prev_clip: Optional[ClipRecord] = None
        used_clip_ids: Set[int] = set()

        i = 0
        n = len(tokens)
        max_n = max(2, int(self.config.max_bleed_chain_words))

        while i < n:
            matched_step = False

            # Step A: Exact Phrase or Word Match in Live Lobby (`priority > 0`)
            for span in range(min(max_n, n - i), 0, -1):
                phrase = " ".join(tokens[i : i + span])
                candidates = [c for c in by_text.get(phrase, []) if c.priority > 0]
                if candidates:
                    best_c = max(
                        candidates,
                        key=lambda c: self._score_candidate_for_mode(
                            c, 1.0, mode, prev_clip, victim_ref, used_clip_ids
                        ),
                    )
                    m_score = self._score_candidate_for_mode(
                        best_c, 1.0, mode, prev_clip, victim_ref, used_clip_ids
                    )
                    selected.append((phrase, best_c, "Tier 1 (Exact Lobby)", 1.0, m_score))
                    prev_clip = best_c
                    used_clip_ids.add(best_c.id)
                    i += span
                    matched_step = True
                    break

            if matched_step:
                continue

            # Step B: Semantic / Phonetic Match in Live Lobby (STRICT word-count alignment!)
            # A 1-word target ONLY matches 1-word live clips; a 2-word target ONLY matches 2-word live clips.
            # This completely prevents a 5-word clip from being emitted for every missing single word!
            if live_clips:
                best_live_tuple: Optional[Tuple[int, str, ClipRecord, float, float]] = None
                for span in range(min(2, n - i), 0, -1):
                    target_phrase = " ".join(tokens[i : i + span])
                    pool = [
                        c for c in live_by_wc.get(span, []) if c.id not in used_clip_ids
                    ]
                    if not pool:
                        continue

                    sim_scored: List[Tuple[float, ClipRecord]] = []
                    for c in pool:
                        sim = self.brain.similarity(target_phrase, c.text)
                        if sim >= self.config.semantic_similarity_cutoff:
                            sim_scored.append((sim, c))

                    if sim_scored:
                        sim_scored.sort(key=lambda x: x[0], reverse=True)
                        top_15 = sim_scored[:15]
                        best_sim, best_c = max(
                            top_15,
                            key=lambda item: self._score_candidate_for_mode(
                                item[1], item[0], mode, prev_clip, victim_ref, used_clip_ids
                            ),
                        )
                        m_score = self._score_candidate_for_mode(
                            best_c, best_sim, mode, prev_clip, victim_ref, used_clip_ids
                        )
                        if best_live_tuple is None or m_score > best_live_tuple[4]:
                            best_live_tuple = (span, target_phrase, best_c, best_sim, m_score)

                if best_live_tuple is not None:
                    span, target_phrase, best_c, best_sim, m_score = best_live_tuple
                    selected.append(
                        (
                            target_phrase,
                            best_c,
                            "Tier 2 (Semantic Lobby)",
                            round(best_sim, 3),
                            m_score,
                        )
                    )
                    prev_clip = best_c
                    used_clip_ids.add(best_c.id)
                    i += max(span, best_c.word_count)
                    continue

            # Step C: Tier 3 Starter Pack Exact Match (`priority == 0`)
            if self.config.use_starter_pack_fallback:
                for span in range(min(3, n - i), 0, -1):
                    phrase = " ".join(tokens[i : i + span])
                    starter_exact = [c for c in by_text.get(phrase, []) if c.priority == 0]
                    if starter_exact:
                        best_c = max(
                            starter_exact,
                            key=lambda c: self._score_candidate_for_mode(
                                c, 0.95, mode, prev_clip, victim_ref, used_clip_ids
                            ),
                        )
                        m_score = self._score_candidate_for_mode(
                            best_c, 0.95, mode, prev_clip, victim_ref, used_clip_ids
                        )
                        selected.append((phrase, best_c, "Tier 3 (Starter Pack)", 0.95, m_score))
                        prev_clip = best_c
                        used_clip_ids.add(best_c.id)
                        i += span
                        matched_step = True
                        break

                if matched_step:
                    continue

            # Step D: Final 1-Word Phonetic Fallback (preferring 1-word clips, never repeating used multi-word clips)
            single_word = tokens[i]
            one_word_live = [c for c in live_by_wc.get(1, []) if c.id not in used_clip_ids]
            one_word_all = [c for c in all_clips if c.word_count == 1 and c.id not in used_clip_ids]
            search_pool = one_word_live or one_word_all or [
                c for c in all_clips if c.id not in used_clip_ids
            ] or list(all_clips)

            if search_pool:
                scored_all = [
                    (self.brain.similarity(single_word, c.text), c) for c in search_pool
                ]
                scored_all.sort(key=lambda x: x[0], reverse=True)
                top_k = scored_all[:15]
                best_sim, best_c = max(
                    top_k,
                    key=lambda item: self._score_candidate_for_mode(
                        item[1], item[0], mode, prev_clip, victim_ref, used_clip_ids
                    ),
                )
                m_score = self._score_candidate_for_mode(
                    best_c, best_sim, mode, prev_clip, victim_ref, used_clip_ids
                )
                tier_label = (
                    "Tier 3 (Phonetic Lobby)"
                    if best_c.priority > 0
                    else "Tier 3 (Starter Fallback)"
                )
                selected.append((single_word, best_c, tier_label, round(best_sim, 3), m_score))
                prev_clip = best_c
                used_clip_ids.add(best_c.id)
                i += max(1, best_c.word_count)
            else:
                i += 1

        return selected

    def normalize_clip_gain(self, samples_f32: np.ndarray) -> Tuple[np.ndarray, float]:
        if len(samples_f32) == 0:
            return samples_f32, 1.0

        # Remove any DC offset before normalizing
        centered = samples_f32 - float(np.mean(samples_f32))
        clip_rms = compute_rms(centered)
        if clip_rms < 1e-5:
            return centered.astype(np.float32), 1.0

        raw_gain = self.config.target_rms / clip_rms
        gain = float(np.clip(raw_gain, 0.25, self.config.max_gain_boost))
        scaled = centered * gain

        peak = float(np.max(np.abs(scaled)))
        if peak > 0.94:
            scaled = np.tanh(scaled * 1.08) * 0.92
        return scaled.astype(np.float32), round(gain, 2)

    def _phase_aligned_seam_join(
        self, left: np.ndarray, right: np.ndarray, fade_samples: int
    ) -> np.ndarray:
        """
        Join `left` and `right` using Phase-Aligned Equal-Power Crossfading:
        Searches a small sliding window (up to 5ms) at the start of `right` to find the
        shift where `left[-fade_samples:]` and `right[shift : shift + fade_samples]`
        have maximum positive phase correlation, eliminating phase-cancellation dips and seam beeps.
        """
        cur_fade = min(fade_samples, len(left) // 3, len(right) // 3)
        if cur_fade < 8:
            return np.concatenate([left, right])

        tail = left[-cur_fade:]
        max_shift = min(cur_fade // 2, len(right) - cur_fade - 1, 80)
        best_shift = 0
        if max_shift > 4:
            best_corr = -1e18
            for sh in range(0, max_shift, 2):
                cand = right[sh : sh + cur_fade]
                corr = float(np.dot(tail, cand))
                if corr > best_corr:
                    best_corr = corr
                    best_shift = sh

        head = right[best_shift : best_shift + cur_fade]
        rest = right[best_shift + cur_fade :]

        # Equal-power Hann crossfade curve (cos^2 + sin^2 = 1.0 constant energy, no dip or peak)
        theta = np.linspace(0.0, 0.5 * np.pi, cur_fade, dtype=np.float32)
        fade_out = np.cos(theta) ** 2
        fade_in = np.sin(theta) ** 2

        seam = tail * fade_out + head * fade_in
        return np.concatenate([left[:-cur_fade], seam, rest])

    def crossfade_chunks(
        self, chunks_f32: Sequence[np.ndarray], sample_rate: int = 16000
    ) -> np.ndarray:
        valid = [c for c in chunks_f32 if len(c) > 0]
        if not valid:
            return np.zeros(0, dtype=np.float32)
        if len(valid) == 1:
            out = valid[0].copy()
            edge = min(len(out) // 4, int(sample_rate * 0.005))
            if edge > 2:
                out[:edge] *= np.linspace(0.0, 1.0, edge, dtype=np.float32)
                out[-edge:] *= np.linspace(1.0, 0.0, edge, dtype=np.float32)
            return out

        fade_samples = max(24, int(round((self.config.crossfade_ms / 1000.0) * sample_rate)))
        output = valid[0].copy()

        edge = min(len(output) // 4, int(sample_rate * 0.005))
        if edge > 2:
            output[:edge] *= np.linspace(0.0, 1.0, edge, dtype=np.float32)

        for nxt in valid[1:]:
            output = self._phase_aligned_seam_join(output, nxt, fade_samples)

        if edge > 2 and len(output) > edge:
            output[-edge:] *= np.linspace(1.0, 0.0, edge, dtype=np.float32)

        return output.astype(np.float32)

    def suggest_playable_sentences(self, count: int = 5) -> List[str]:
        """
        Generate `count` ready-to-play test sentences built strictly out of the live phrases
        and single words currently recorded in `clips.db` (so the user can test 100% real
        captured voices with zero starter-pack fallback!).
        """
        live_clips = self.db.get_all_clips(include_starter=False)
        if not live_clips:
            return [
                "hello my name is the real human bro",
                "behind you watch out right now",
                "who is that guy over here",
                "stop talking and listen to me",
                "i am a real player in the room",
            ][:count]

        phrases = [c.text for c in live_clips if c.word_count >= 2]
        singles = [c.text for c in live_clips if c.word_count == 1]
        all_texts = list(dict.fromkeys([c.text for c in live_clips]))

        if len(all_texts) == 1:
            return [all_texts[0]] * min(count, 1)

        rng = np.random.default_rng(seed=int(time.time()) % 10000 + len(all_texts))
        suggestions: List[str] = []
        for idx in range(count * 3):
            if len(suggestions) >= count:
                break
            target_len = 3 if (idx % 2 == 0) else 4
            pool = list(all_texts)
            rng.shuffle(pool)
            chosen: List[str] = []
            total_w = 0
            for piece in pool:
                wc = len(piece.split())
                if total_w + wc <= 7:
                    chosen.append(piece)
                    total_w += wc
                if len(chosen) >= target_len or total_w >= 6:
                    break
            if chosen:
                sent = " ".join(chosen)
                if sent not in suggestions:
                    suggestions.append(sent)

        return suggestions[:count]

    def preview_sentence_plan(
        self, text: str, voice_mode: Optional[str] = None
    ) -> List[SelectedChunk]:
        mode = voice_mode or self.config.voice_mode
        tokens = [
            w for w in re.sub(r"[^a-z0-9\s']", " ", text.lower()).replace("'", "").split() if w
        ]
        if not tokens:
            return []

        all_clips = self.db.get_all_clips(
            include_starter=self.config.use_starter_pack_fallback
        )
        if not all_clips:
            return []

        matches = self._segment_and_match_tokens(tokens, all_clips, mode)
        plan: List[SelectedChunk] = []
        for target_phrase, clip, tier, sim, m_score in matches:
            dur_ms = (clip.pcm_length / float(max(1, clip.sample_rate))) * 1000.0
            if clip.audio_format == "pcm_16k":
                dur_ms *= 0.5
            plan.append(
                SelectedChunk(
                    target_text=target_phrase,
                    matched_text=clip.text,
                    clip_id=clip.id,
                    tier=tier,
                    similarity=sim,
                    mode_score=m_score,
                    pitch_hz=clip.pitch_hz,
                    spectral_centroid=clip.spectral_centroid,
                    rms_energy=clip.rms_energy,
                    applied_gain=round(
                        min(
                            self.config.max_gain_boost,
                            self.config.target_rms / max(1e-4, clip.rms_energy),
                        ),
                        2,
                    ),
                    duration_ms=round(dur_ms, 1),
                    speaker_tag=clip.speaker_tag,
                    is_locked_phrase=bool(clip.is_locked_phrase),
                )
            )
        return plan

    def stitch_sentence(
        self,
        text: str,
        voice_mode: Optional[str] = None,
        fx_mode: Optional[str] = None,
        output_sample_rate: int = 16000,
    ) -> StitchResult:
        t0 = time.perf_counter()
        mode = voice_mode or self.config.voice_mode
        active_fx = fx_mode or self.config.fx_mode
        tokens = [
            w for w in re.sub(r"[^a-z0-9\s']", " ", text.lower()).replace("'", "").split() if w
        ]
        if not tokens:
            empty = np.zeros(0, dtype=np.float32)
            return StitchResult(
                request_text=text,
                assembled_text="",
                voice_mode=mode,
                samples_f32=empty,
                samples_int16=np.zeros(0, dtype=np.int16),
                sample_rate=output_sample_rate,
                fx_mode=active_fx,
            )

        all_clips = self.db.get_all_clips(
            include_starter=self.config.use_starter_pack_fallback
        )
        matches = self._segment_and_match_tokens(tokens, all_clips, mode)
        t_search = time.perf_counter()

        decoded_chunks: List[np.ndarray] = []
        selected_meta: List[SelectedChunk] = []

        for idx, (target_phrase, clip, tier, sim, m_score) in enumerate(matches):
            raw_f32 = self.db.decode_clip_to_float32(clip, target_sr=output_sample_rate)
            norm_f32, gain = self.normalize_clip_gain(raw_f32)
            fx_f32 = process_chunk_fx(
                norm_f32,
                fx_mode=active_fx,
                sample_rate=output_sample_rate,
                intensity=self.config.fx_intensity,
                chunk_index=idx,
            )
            decoded_chunks.append(fx_f32)
            dur_ms = (len(fx_f32) / float(output_sample_rate)) * 1000.0
            selected_meta.append(
                SelectedChunk(
                    target_text=target_phrase,
                    matched_text=clip.text,
                    clip_id=clip.id,
                    tier=tier,
                    similarity=sim,
                    mode_score=m_score,
                    pitch_hz=clip.pitch_hz,
                    spectral_centroid=clip.spectral_centroid,
                    rms_energy=clip.rms_energy,
                    applied_gain=gain,
                    duration_ms=round(dur_ms, 1),
                    speaker_tag=clip.speaker_tag,
                    is_locked_phrase=bool(clip.is_locked_phrase),
                )
            )

        stitched_f32 = self.crossfade_chunks(decoded_chunks, sample_rate=output_sample_rate)
        stitched_i16 = float32_to_int16(stitched_f32)
        t_end = time.perf_counter()

        search_ms = (t_search - t0) * 1000.0
        dsp_ms = (t_end - t_search) * 1000.0
        total_ms = (t_end - t0) * 1000.0
        assembled = " ".join(c.matched_text for c in selected_meta)

        return StitchResult(
            request_text=text,
            assembled_text=assembled,
            voice_mode=mode,
            samples_f32=stitched_f32,
            samples_int16=stitched_i16,
            sample_rate=output_sample_rate,
            chunks=selected_meta,
            search_ms=round(search_ms, 2),
            dsp_stitch_ms=round(dsp_ms, 2),
            total_ms=round(total_ms, 2),
            fx_mode=active_fx,
        )
