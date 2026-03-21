"""Correlated frequency-hopping jammer environment for RL.

This module provides:
  - PatternBank: defines a discrete set of "transmit subcarrier patterns"
  - CorrelatedFHJammer: maintains a jammer subcarrier set with temporal correlation
  - FhopJammerEnv: a lightweight RL environment with an overlap-based surrogate reward

The reward/observation are based on jammer overlap with the transmitter's chosen
subcarrier pattern (fast surrogate). Full BER evaluation is done in the evaluation
script that uses the same pattern bank.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import math
import numpy as np


def _default_subcarrier_pool(nfft: int) -> np.ndarray:
    """Return usable FFT bins excluding DC and Nyquist (for even nfft)."""
    nyq = nfft // 2 if nfft % 2 == 0 else None
    pool = []
    for k in range(nfft):
        if k == 0:
            continue
        if nyq is not None and k == nyq:
            continue
        pool.append(k)
    return np.array(pool, dtype=int)


class PatternBank:
    """Discrete set of patterns: contiguous windows over a circular subcarrier pool."""

    def __init__(self, nfft: int, n_data: int, n_patterns: int):
        if n_patterns < 2:
            raise ValueError("n_patterns must be >= 2")
        if n_data <= 0:
            raise ValueError("n_data must be > 0")

        self.nfft = int(nfft)
        self.n_data = int(n_data)
        self.n_patterns = int(n_patterns)

        pool = _default_subcarrier_pool(self.nfft)
        if len(pool) < self.n_data:
            raise ValueError("n_data must be <= number of usable subcarriers")

        self.pool = pool
        self.pool_len = int(len(pool))

        # Evenly spaced window start indices on a circular pool.
        step = self.pool_len / float(self.n_patterns)
        starts = [int(round(i * step)) % self.pool_len for i in range(self.n_patterns)]

        # Ensure starts are unique; if duplicates happen due to rounding, jitter forward.
        used = set()
        unique_starts = []
        for s in starts:
            ss = s
            while ss in used:
                ss = (ss + 1) % self.pool_len
            used.add(ss)
            unique_starts.append(ss)

        self.starts = unique_starts
        patterns = []
        for s in self.starts:
            idx = [(s + i) % self.pool_len for i in range(self.n_data)]
            patterns.append(self.pool[np.array(idx, dtype=int)])

        self.patterns = patterns  # list of np.ndarray (len=n_data)

    def sc_idx(self, action: int) -> np.ndarray:
        return self.patterns[int(action)]


@dataclass
class CorrelatedFHJammer:
    """Jammer set generator with controllable temporal overlap between hops."""

    pool: np.ndarray
    partial_frac: float
    overlap_frac: float
    hop_every_frames: int
    rng: np.random.RandomState

    def __post_init__(self) -> None:
        if not (0.0 <= self.partial_frac <= 1.0):
            raise ValueError("partial_frac must be in [0,1]")
        if not (0.0 <= self.overlap_frac <= 1.0):
            raise ValueError("overlap_frac must be in [0,1]")
        if self.hop_every_frames <= 0:
            raise ValueError("hop_every_frames must be > 0")

        self.pool = np.array(self.pool, dtype=int)
        self.pool_len = int(self.pool.size)

        jam_size = int(round(self.pool_len * float(self.partial_frac)))
        self.jam_size = max(1, jam_size)

        self.jam_set = self._sample_initial()

    def _sample_initial(self) -> np.ndarray:
        jam = self.rng.choice(self.pool, size=self.jam_size, replace=False)
        return np.array(jam, dtype=int)

    def maybe_hop(self, frame_idx: int) -> bool:
        """Update jammer set at hop boundaries. Returns True if it hopped."""
        if frame_idx <= 0:
            return False
        if frame_idx % self.hop_every_frames != 0:
            return False

        old = self.jam_set
        old_set = set(old.tolist())

        keep_count = int(round(self.jam_size * float(self.overlap_frac)))
        keep_count = max(0, min(self.jam_size, keep_count))
        new_count = self.jam_size - keep_count

        if keep_count == 0:
            self.jam_set = self._sample_initial()
            return True

        old_list = list(old_set)
        keep = self.rng.choice(old_list, size=keep_count, replace=False)

        complement = [x for x in self.pool.tolist() if x not in old_set]
        if len(complement) < new_count:
            # Fallback: if pool is too small for desired sizes, allow repeats (rare).
            extra = self.rng.choice(complement, size=new_count, replace=True)
        else:
            extra = self.rng.choice(complement, size=new_count, replace=False)

        new = np.concatenate([keep, extra]).astype(int)
        self.jam_set = np.unique(new)  # should still be jam_size most of the time
        if self.jam_set.size != self.jam_size:
            # Enforce exact size if uniqueness reduced it (rare corner case).
            if self.jam_set.size > self.jam_size:
                self.jam_set = self.rng.choice(self.jam_set, size=self.jam_size, replace=False)
            else:
                remaining = [x for x in self.pool.tolist() if x not in set(self.jam_set.tolist())]
                add = self.rng.choice(remaining, size=self.jam_size - self.jam_set.size, replace=False)
                self.jam_set = np.concatenate([self.jam_set, add]).astype(int)

        return True

    def overlap_fraction_with(self, sc_idx_tx: np.ndarray) -> float:
        sc_tx = np.array(sc_idx_tx, dtype=int)
        inter = np.intersect1d(self.jam_set, sc_tx, assume_unique=False)
        return float(inter.size) / float(sc_tx.size)


@dataclass
class OSRJammer:
    """Jammer generator for OSR demos (known vs unknown FH patterns).

    Known patterns are constructed to have a high overlap with one of the
    provided template patterns. Unknown patterns are random subsets that do
    not intentionally align to any template.
    """

    pool: np.ndarray
    known_templates: list[np.ndarray]
    partial_frac: float
    hop_every_frames: int
    mode: str  # known, unknown, or mixed
    known_overlap_frac: float  # target overlap_fraction_with(selected_template)
    known_prob: float  # only used for mixed
    rng: np.random.RandomState
    unknown_low_freq_quantile: float = 0.5  # fraction of pool bins to sample from (lowest template coverage)
    unknown_max_overlap_frac: float = None  # max allowed overlap_fraction_with(any_known_template) for unknown construction
    unknown_max_attempts: int = 50

    def __post_init__(self) -> None:
        if self.mode not in ("known", "unknown", "mixed"):
            raise ValueError("mode must be one of: known, unknown, mixed")
        if not (0.0 <= self.partial_frac <= 1.0):
            raise ValueError("partial_frac must be in [0,1]")
        if not (0.0 <= self.known_overlap_frac <= 1.0):
            raise ValueError("known_overlap_frac must be in [0,1]")
        if self.hop_every_frames <= 0:
            raise ValueError("hop_every_frames must be > 0")
        if self.mode == "mixed" and not (0.0 <= self.known_prob <= 1.0):
            raise ValueError("known_prob must be in [0,1]")

        self.pool = np.array(self.pool, dtype=int)
        self.pool_len = int(self.pool.size)
        self.n_templates = int(len(self.known_templates))
        if self.n_templates < 2:
            raise ValueError("known_templates must contain at least 2 patterns")

        self.known_templates = [np.array(x, dtype=int) for x in self.known_templates]
        self.n_data = int(self.known_templates[0].size)
        self.jam_size = max(1, int(round(self.pool_len * float(self.partial_frac))))

        self.jam_set = np.zeros((0,), dtype=int)
        self.true_is_known = False
        self.true_class = -1

        # Precompute "unknown" eligible pool bins: those covered by the fewest
        # known templates (helps OSR threshold rejection when templates overlap).
        if not (0.0 < self.unknown_low_freq_quantile <= 1.0):
            raise ValueError("unknown_low_freq_quantile must be in (0,1]")
        template_sets = [set(t.tolist()) for t in self.known_templates]
        freqs = np.zeros((self.pool_len,), dtype=int)
        for idx, k in enumerate(self.pool.tolist()):
            cnt = 0
            for ts in template_sets:
                if k in ts:
                    cnt += 1
            freqs[idx] = cnt
        # Take the fraction of bins with lowest coverage.
        eligible_n = int(max(self.jam_size, math.ceil(self.pool_len * float(self.unknown_low_freq_quantile))))
        eligible_n = min(self.pool_len, eligible_n)
        sorted_idx = np.argsort(freqs)  # ascending (low coverage first)
        self._unknown_eligible_pool = self.pool[sorted_idx[:eligible_n]]

        # Used for fast overlap checks during unknown sampling.
        self.nfft = int(np.max(self.pool)) + 1
        self._template_masks = np.zeros((self.n_templates, self.nfft), dtype=bool)
        for i, tmpl in enumerate(self.known_templates):
            self._template_masks[i, tmpl.astype(int)] = True

        if self.unknown_max_overlap_frac is None:
            # Default: set below typical random max-overlap.
            self.unknown_max_overlap_frac = float(self.partial_frac) + 0.05
        if not (0.0 <= float(self.unknown_max_overlap_frac) <= 1.0):
            raise ValueError("unknown_max_overlap_frac must be in [0,1] or None")
        self.unknown_max_attempts = int(self.unknown_max_attempts)
        if self.unknown_max_attempts <= 0:
            raise ValueError("unknown_max_attempts must be > 0")

        # Initialize at frame_idx=0 boundary
        self.maybe_hop(0)

    def _sample_unknown(self) -> np.ndarray:
        # Rejection-sample to ensure unknown jams don't align too strongly
        # with any known template.
        last_jam = None
        for _ in range(self.unknown_max_attempts):
            jam = self.rng.choice(self._unknown_eligible_pool, size=self.jam_size, replace=False).astype(int)
            last_jam = jam

            jam_mask = np.zeros((self.nfft,), dtype=bool)
            jam_mask[jam] = True

            overlap_counts = np.logical_and(self._template_masks, jam_mask).sum(axis=1)
            max_ov = float(overlap_counts.max()) / float(self.n_data)
            if max_ov <= float(self.unknown_max_overlap_frac):
                return jam

        # Fallback: accept last sample.
        assert last_jam is not None
        return last_jam

    def _sample_known_for_class(self, cls: int) -> np.ndarray:
        template = self.known_templates[int(cls)]
        keep_count = int(round(float(self.known_overlap_frac) * float(self.n_data)))
        keep_count = max(0, min(self.jam_size, keep_count))

        # Pick the "aligned" portion directly from the selected template.
        keep = self.rng.choice(template, size=keep_count, replace=False) if keep_count > 0 else np.array([], dtype=int)

        remaining = self.jam_size - keep_count
        if remaining <= 0:
            jam = keep
        else:
            # Sample remaining jam bins from the pool excluding what we already picked.
            keep_set = set(keep.tolist())
            candidates = [x for x in self.pool.tolist() if x not in keep_set]
            candidates = np.array(candidates, dtype=int)
            if candidates.size < remaining:
                extra = self.rng.choice(self.pool, size=remaining, replace=True)
            else:
                extra = self.rng.choice(candidates, size=remaining, replace=False)
            jam = np.concatenate([keep, extra]).astype(int)

        # Unique in case of any accidental duplicates.
        jam = np.unique(jam)
        if jam.size < self.jam_size:
            # If uniqueness reduced size, top up from candidates.
            candidates = [x for x in self.pool.tolist() if x not in set(jam.tolist())]
            add = self.rng.choice(candidates, size=self.jam_size - jam.size, replace=False)
            jam = np.concatenate([jam, add]).astype(int)
        elif jam.size > self.jam_size:
            jam = self.rng.choice(jam, size=self.jam_size, replace=False)

        return jam

    def maybe_hop(self, frame_idx: int) -> bool:
        """Update jam set at hop boundaries. Returns True if it hopped."""
        if frame_idx <= 0:
            # Initialization path
            hopped = True
        else:
            hopped = (frame_idx % self.hop_every_frames == 0)
        if not hopped:
            return False

        if self.mode == "known":
            self.true_is_known = True
            self.true_class = int(self.rng.randint(0, self.n_templates))
            self.jam_set = self._sample_known_for_class(self.true_class)
        elif self.mode == "unknown":
            self.true_is_known = False
            self.true_class = -1
            self.jam_set = self._sample_unknown()
        else:  # mixed
            self.true_is_known = bool(self.rng.rand() < float(self.known_prob))
            if self.true_is_known:
                self.true_class = int(self.rng.randint(0, self.n_templates))
                self.jam_set = self._sample_known_for_class(self.true_class)
            else:
                self.true_class = -1
                self.jam_set = self._sample_unknown()

        return True

    def overlap_vector_with_templates(self) -> np.ndarray:
        overlaps = np.zeros((self.n_templates,), dtype=np.float32)
        for i, tmpl in enumerate(self.known_templates):
            inter = np.intersect1d(self.jam_set, tmpl, assume_unique=False)
            overlaps[i] = float(inter.size) / float(tmpl.size)
        return overlaps


@dataclass
class FhopEnvParams:
    nfft: int = 64
    n_data: int = 48
    n_patterns: int = 16

    partial_frac: float = 0.25
    overlap_frac: float = 0.5
    hop_every_frames: int = 5

    history_len: int = 4
    episode_len: int = 200

    seed: int = 1234


class FhopJammerEnv:
    """A minimal, fast RL environment for learning preemptive pattern hopping."""

    def __init__(self, params: FhopEnvParams):
        self.params = params
        self.rng = np.random.RandomState(params.seed)

        self.pattern_bank = PatternBank(params.nfft, params.n_data, params.n_patterns)
        self.jammer = CorrelatedFHJammer(
            pool=self.pattern_bank.pool,
            partial_frac=params.partial_frac,
            overlap_frac=params.overlap_frac,
            hop_every_frames=params.hop_every_frames,
            rng=self.rng,
        )

        self.n_actions = params.n_patterns
        self.state_dim = params.history_len + params.n_patterns

        self._hist = np.zeros(params.history_len, dtype=np.float32)
        self._prev_action_onehot = np.zeros(params.n_patterns, dtype=np.float32)
        self._frame_idx = 0

    def reset(self) -> np.ndarray:
        self.rng = np.random.RandomState(self.params.seed)
        self.jammer = CorrelatedFHJammer(
            pool=self.pattern_bank.pool,
            partial_frac=self.params.partial_frac,
            overlap_frac=self.params.overlap_frac,
            hop_every_frames=self.params.hop_every_frames,
            rng=self.rng,
        )
        self._hist[:] = 0.0
        self._prev_action_onehot[:] = 0.0
        self._frame_idx = 0
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        return np.concatenate([self._hist, self._prev_action_onehot]).astype(np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        action = int(action)
        sc_tx = self.pattern_bank.sc_idx(action)

        hopped = self.jammer.maybe_hop(self._frame_idx)
        overlap_frac = self.jammer.overlap_fraction_with(sc_tx)

        # Overlap surrogate: more jammed subcarriers => worse reward.
        reward = -overlap_frac

        # Update observation history with the observed overlap for the selected pattern.
        self._hist = np.roll(self._hist, -1)
        self._hist[-1] = float(overlap_frac)

        # Next observation includes the action chosen in this step.
        self._prev_action_onehot[:] = 0.0
        self._prev_action_onehot[action] = 1.0

        self._frame_idx += 1
        done = self._frame_idx >= self.params.episode_len

        info = {
            "overlap_frac": float(overlap_frac),
            "hopped": bool(hopped),
            "jam_set_size": int(self.jammer.jam_set.size),
        }
        return self._get_obs(), float(reward), bool(done), info

