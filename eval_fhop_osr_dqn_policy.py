#!/usr/bin/env python3
"""Evaluate a DQN preemptive hopping policy with open-set recognition (OSR).

OSR here is threshold-based: we measure jammer overlap with each known
template pattern and reject as "unknown" when max-overlap is below a
threshold. When unknown, we switch to an expanded transmit pattern set.

This is a simulator-focused implementation (oracle overlap is used inside
the OSR detector and to pick the unknown fallback action).
"""

from __future__ import annotations

import argparse
import math
import random

def _overlap_fraction(jam_mask: "np.ndarray", sc_idx: "np.ndarray") -> float:
    # Fast overlap fraction using a boolean mask over FFT bins.
    return float(jam_mask[sc_idx].sum()) / float(sc_idx.size)


def _make_unit_jammer_time(nfft: int, cp_len: int, jam_bins: "np.ndarray", rng: "np.random.RandomState") -> "np.ndarray":
    import numpy as np

    grid = np.zeros(nfft, dtype=np.complex64)
    n_jam = int(len(jam_bins))
    if n_jam <= 0:
        return np.zeros(nfft + cp_len, dtype=np.complex64)

    tones = (rng.randn(n_jam) + 1j * rng.randn(n_jam)) / math.sqrt(2.0)
    grid[np.array(jam_bins, dtype=int)] = tones.astype(np.complex64)

    time = np.fft.ifft(grid)
    time_cp = np.concatenate([time[-cp_len:], time]).astype(np.complex64)
    p = float(np.mean(np.abs(time_cp) ** 2))
    if p <= 0:
        return time_cp
    return (time_cp / math.sqrt(p)).astype(np.complex64)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="Evaluate DQN + OSR for FH jammer")
    p.add_argument("--model_path", type=str, default="fhop_dqn_policy_smoke.pt")
    p.add_argument("--device", type=str, default="cpu")

    # OSR parameters
    p.add_argument("--osr_threshold", type=float, default=None)
    p.add_argument(
        "--osr_gap_threshold",
        type=float,
        default=0.0,
        help="Open-set gap margin: accept as known only if (top1-top2) >= this value.",
    )
    p.add_argument("--osr_jammer_mode", type=str, default="mixed", choices=["known", "unknown", "mixed"])
    p.add_argument("--known_prob", type=float, default=0.5)
    p.add_argument("--known_overlap_frac", type=float, default=0.6)
    p.add_argument("--n_expand_patterns", type=int, default=64)
    p.add_argument(
        "--unknown_action_strategy",
        type=str,
        default="random",
        choices=["min_overlap", "random"],
        help="Strategy when OSR rejects as unknown.",
    )
    p.add_argument("--reset_history_on_unknown", action="store_true")

    # Jammer + hop parameters
    p.add_argument("--partial_frac", type=float, default=0.25)
    p.add_argument("--hop_every_frames", type=int, default=5)

    # OFDM / MIMO (matches sim.py defaults)
    p.add_argument("--nfft", type=int, default=64)
    p.add_argument("--cp_len", type=int, default=16)
    p.add_argument("--n_data", type=int, default=48)
    p.add_argument("--n_frames", type=int, default=500)
    p.add_argument("--snr_db", type=float, default=20.0)
    p.add_argument("--sir_db", type=float, default=-5.0)
    p.add_argument("--chan_taps", type=int, default=5)
    p.add_argument("--n_tx", type=int, default=2)
    p.add_argument("--n_rx", type=int, default=2)
    p.add_argument("--array_d_lambda", type=float, default=0.5)
    p.add_argument("--aoa_sig_deg", type=float, default=10.0)
    p.add_argument("--aoa_jam_deg", type=float, default=-30.0)
    p.add_argument("--beamform", type=str, default="none", choices=["none", "mvdr", "blind"])
    p.add_argument("--bf_diag_load", type=float, default=1e-3)

    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args(argv)

    random.seed(args.seed)

    # Import torch first to avoid sandbox OMP init crashes.
    import torch
    import torch.nn as nn

    torch.manual_seed(args.seed)
    import numpy as np

    import fhop_rl_env
    import sim

    np.random.seed(args.seed)

    ckpt = torch.load(args.model_path, map_location="cpu")
    hidden = int(ckpt.get("hidden", 128))
    n_patterns = int(ckpt["n_actions"])
    state_dim = int(ckpt["state_dim"])
    history_len = state_dim - n_patterns
    if history_len <= 0:
        raise ValueError(f"Invalid checkpoint: state_dim={state_dim}, n_patterns={n_patterns}")

    if args.osr_threshold is None:
        # Heuristic default:
        # - Typical random overlap is ~partial_frac.
        # - "Known" jammer construction is capped by jam_size/n_data.
        # We clamp the threshold below the theoretical cap so we don't
        # reject all known patterns.
        pool_len = (args.nfft - 2) if (args.nfft % 2 == 0) else (args.nfft - 1)
        jam_size = max(1, int(round(pool_len * float(args.partial_frac))))
        max_possible = float(jam_size) / float(args.n_data)
        args.osr_threshold = min(max_possible - 1e-3, float(args.partial_frac) + 0.07)

    pattern_bank_known = fhop_rl_env.PatternBank(args.nfft, args.n_data, n_patterns)
    pattern_bank_expand = fhop_rl_env.PatternBank(args.nfft, args.n_data, args.n_expand_patterns)

    known_patterns_matrix = np.stack([pattern_bank_known.sc_idx(i) for i in range(n_patterns)], axis=0)
    expand_patterns_matrix = np.stack([pattern_bank_expand.sc_idx(i) for i in range(args.n_expand_patterns)], axis=0)

    # Precompute mapping expanded action -> nearest known template index (by sc_idx overlap).
    # Using boolean masks avoids slow Python set operations.
    known_masks = np.zeros((n_patterns, args.nfft), dtype=bool)
    known_masks[np.arange(n_patterns)[:, None], known_patterns_matrix] = True
    intersections = known_masks[:, expand_patterns_matrix].sum(axis=2)
    expanded_to_known = np.argmax(intersections, axis=0).astype(int)

    # Load Q-network
    device = torch.device(args.device)

    class QNetwork(nn.Module):
        def __init__(self, state_dim_: int, n_actions_: int, hidden_: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim_, hidden_),
                nn.ReLU(),
                nn.Linear(hidden_, hidden_),
                nn.ReLU(),
                nn.Linear(hidden_, n_actions_),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    qnet = QNetwork(state_dim, n_patterns, hidden).to(device)
    qnet.load_state_dict(ckpt["state_dict"])
    qnet.eval()

    # OSR jammer
    jammer = fhop_rl_env.OSRJammer(
        pool=pattern_bank_known.pool,
        known_templates=pattern_bank_known.patterns,
        partial_frac=args.partial_frac,
        hop_every_frames=args.hop_every_frames,
        mode=args.osr_jammer_mode,
        known_overlap_frac=args.known_overlap_frac,
        known_prob=args.known_prob,
        rng=np.random.RandomState(args.seed),
    )

    rng_jam_tones = np.random.RandomState(args.seed + 999)
    jammer_unit_time = _make_unit_jammer_time(args.nfft, args.cp_len, jammer.jam_set, rng_jam_tones)

    sim_params = sim.SimParams(
        nfft=args.nfft,
        cp_len=args.cp_len,
        n_data=args.n_data,
        n_frames=args.n_frames,
        snr_db=args.snr_db,
        sir_db=args.sir_db,
        mode="partial",
        partial_frac=args.partial_frac,
        chan_taps=args.chan_taps,
        n_tx=args.n_tx,
        n_rx=args.n_rx,
        array_d_lambda=args.array_d_lambda,
        aoa_sig_deg=args.aoa_sig_deg,
        aoa_jam_deg=args.aoa_jam_deg,
        beamform=args.beamform,
        bf_diag_load=args.bf_diag_load,
        seed=args.seed,
    )

    n_bits = args.n_data * 2
    bit_errs = 0
    tot_bits = 0

    hist = np.zeros(history_len, dtype=np.float32)
    prev_action_onehot = np.zeros(n_patterns, dtype=np.float32)

    osr_total = 0
    osr_correct = 0
    osr_known_detected = 0
    osr_unknown_detected = 0

    for frame_idx in range(args.n_frames):
        hopped = jammer.maybe_hop(frame_idx)
        if hopped:
            jammer_unit_time = _make_unit_jammer_time(args.nfft, args.cp_len, jammer.jam_set, rng_jam_tones)

        jam_mask = np.zeros(args.nfft, dtype=bool)
        jam_mask[jammer.jam_set] = True

        # OSR detection uses jammer overlap with known templates.
        overlap_vec = jam_mask[known_patterns_matrix].sum(axis=1).astype(np.float32) / float(args.n_data)
        pred_cls = int(np.argmax(overlap_vec))
        max_overlap = float(overlap_vec[pred_cls])
        # Second-best overlap (gap-based rejection helps when templates overlap heavily).
        if overlap_vec.size >= 2:
            top2 = float(np.partition(overlap_vec, -2)[-2])
        else:
            top2 = 0.0
        gap = max_overlap - top2
        pred_is_known = (max_overlap >= float(args.osr_threshold)) and (gap >= float(args.osr_gap_threshold))

        # Ground truth label (for metrics only).
        true_is_known = bool(jammer.true_is_known)

        osr_total += 1
        if pred_is_known == true_is_known:
            osr_correct += 1
        if pred_is_known:
            osr_known_detected += 1
        else:
            osr_unknown_detected += 1

        # Choose transmitter action.
        obs = np.concatenate([hist, prev_action_onehot]).astype(np.float32)
        use_unknown = not pred_is_known

        if not use_unknown:
            with torch.no_grad():
                s = torch.from_numpy(obs).float().unsqueeze(0).to(device)
                qvals = qnet(s)
                action_known = int(torch.argmax(qvals, dim=1).item())
            sc_idx_tx = pattern_bank_known.sc_idx(action_known)
        else:
            # Expanded set selection.
            if args.unknown_action_strategy == "random":
                action_expand = random.randrange(args.n_expand_patterns)
            else:
                # Oracle min-overlap selection (simulator-focused evaluation).
                overlaps_expand = (
                    jam_mask[expand_patterns_matrix].sum(axis=1).astype(np.float32) / float(args.n_data)
                )
                action_expand = int(np.argmin(overlaps_expand))

            sc_idx_tx = pattern_bank_expand.sc_idx(action_expand)
            # Map expanded action into known-action space for the policy state.
            action_known = int(expanded_to_known[action_expand])
            if args.reset_history_on_unknown:
                hist[:] = 0.0

        # Generate OFDM frame + apply channel/jamming/receiver processing.
        bits = np.random.randint(0, 2, n_bits, dtype=np.int8)
        syms = sim.qpsk_mod(bits)
        tx = sim.ofdm_mod(syms, args.nfft, args.cp_len, sc_idx_tx)

        h = sim.mimo_channel(args.n_rx, args.n_tx, args.chan_taps)
        rx_sig = sim.apply_mimo_channel(tx, h)
        a_sig = sim.steering_vector(args.n_rx, args.array_d_lambda, args.aoa_sig_deg)
        rx_sig = rx_sig * a_sig[:, None]

        sig_pow = float(np.mean(np.abs(rx_sig) ** 2))
        jam_pow = sig_pow / (10 ** (args.sir_db / 10.0))
        jammer_t = jammer_unit_time * math.sqrt(jam_pow)

        a_jam = sim.steering_vector(args.n_rx, args.array_d_lambda, args.aoa_jam_deg)
        rx = rx_sig + a_jam[:, None] * jammer_t[None, :]

        rx = sim.add_awgn(rx, args.snr_db)
        w = sim.beamform_weights(rx, sim_params)
        rx_bf = w.conj().T @ rx

        h_sum = np.sum(h, axis=1)
        h_eff = w.conj().T @ h_sum
        H = np.fft.fft(np.pad(h_eff, (0, args.nfft - h_eff.size)))

        data_rx = sim.ofdm_demod(rx_bf, args.nfft, args.cp_len, sc_idx_tx)
        data_eq = data_rx / H[sc_idx_tx]
        bits_hat = sim.qpsk_demod(data_eq)

        bit_errs += int(np.sum(bits != bits_hat))
        tot_bits += n_bits

        # Update RL observation history (overlap with the actual chosen transmit pattern).
        overlap_used = _overlap_fraction(jam_mask, sc_idx_tx)
        hist = np.roll(hist, -1)
        hist[-1] = float(overlap_used)

        prev_action_onehot[:] = 0.0
        prev_action_onehot[action_known] = 1.0

    ber = bit_errs / tot_bits
    print(
        f"BER={ber:.4e} over {tot_bits} bits | "
        f"OSR_acc={(osr_correct / max(1, osr_total)):.3f} | "
        f"osr_known={osr_known_detected} osr_unknown={osr_unknown_detected} | "
        f"threshold={args.osr_threshold:.3f} gap_thr={args.osr_gap_threshold:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv[1:]))

