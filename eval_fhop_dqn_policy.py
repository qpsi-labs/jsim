#!/usr/bin/env python3
"""Evaluate a trained DQN FH-jammer avoidance policy using full OFDM simulation.

The transmitter chooses one of N subcarrier patterns each OFDM frame using:
  - learned policy (default)
  - or baselines like random/fixed

The observation fed to the policy is an oracle overlap fraction computed
from the jammer subcarrier set intersected with the chosen transmit pattern.
In a real receiver, this would be replaced with an estimate derived from
measurements.
"""

from __future__ import annotations

import argparse
import math
import random


def _make_unit_jammer_time(nfft: int, cp_len: int, jam_bins, rng) -> "np.ndarray":
    """Create unit-average-power time-domain jammer for the given jam frequency bins."""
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
    p = argparse.ArgumentParser(description="Evaluate trained FH-jammer avoidance policy")
    p.add_argument("--model_path", type=str, default="fhop_dqn_policy.pt")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--policy", type=str, default="agent", choices=["agent", "random", "fixed0"])
    p.add_argument("--fixed_action", type=int, default=0)

    # RL / jammer parameters
    p.add_argument("--partial_frac", type=float, default=0.25)
    p.add_argument("--overlap_frac", type=float, default=0.5)
    p.add_argument("--hop_every_frames", type=int, default=5)
    p.add_argument("--n_patterns", type=int, default=16)
    p.add_argument("--history_len", type=int, default=4)

    # OFDM / link parameters (reuse sim.py model)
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

    if args.policy == "agent":
        # Import torch first, then numpy + the rest (helps avoid sandbox OMP SHM crashes).
        import torch
        import torch.nn as nn
        torch.manual_seed(args.seed)
        import numpy as np
        import fhop_rl_env
        import sim
    else:
        import numpy as np
        import fhop_rl_env
        import sim
        # no torch needed

    np.random.seed(args.seed)

    pattern_bank = fhop_rl_env.PatternBank(args.nfft, args.n_data, args.n_patterns)
    state_dim = int(args.history_len + args.n_patterns)

    device = None
    if args.policy == "agent":
        device = torch.device(args.device)

    agent_q = None
    if args.policy == "agent":
        # Define the network inside `main` to avoid heavy torch.nn initialization at module import time.
        class QNetwork(nn.Module):
            def __init__(self, state_dim: int, n_actions: int, hidden: int = 128):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(state_dim, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, n_actions),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.net(x)

        ckpt = torch.load(args.model_path, map_location="cpu")
        hidden = int(ckpt.get("hidden", 128))
        agent_q = QNetwork(state_dim, args.n_patterns, hidden=hidden).to(device)
        agent_q.load_state_dict(ckpt["state_dict"])
        agent_q.eval()

    # Jammer set + tones
    rng_jam_sets = np.random.RandomState(args.seed)
    jammer = fhop_rl_env.CorrelatedFHJammer(
        pool=pattern_bank.pool,
        partial_frac=args.partial_frac,
        overlap_frac=args.overlap_frac,
        hop_every_frames=args.hop_every_frames,
        rng=rng_jam_sets,
    )
    rng_jam_tones = np.random.RandomState(args.seed + 999)
    jammer_unit_time = _make_unit_jammer_time(args.nfft, args.cp_len, jammer.jam_set, rng_jam_tones)

    # Link + receiver parameters
    sim_params = sim.SimParams(
        nfft=args.nfft,
        cp_len=args.cp_len,
        n_data=args.n_data,
        n_frames=args.n_frames,
        snr_db=args.snr_db,
        sir_db=args.sir_db,
        mode="partial",  # not used by this evaluator
        partial_frac=args.partial_frac,  # not used by this evaluator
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

    hist = np.zeros(args.history_len, dtype=np.float32)
    prev_action_onehot = np.zeros(args.n_patterns, dtype=np.float32)

    for frame_idx in range(args.n_frames):
        obs = np.concatenate([hist, prev_action_onehot]).astype(np.float32)

        if args.policy == "agent":
            with torch.no_grad():
                s = torch.from_numpy(obs).float().unsqueeze(0).to(device)
                qvals = agent_q(s)
                action = int(torch.argmax(qvals, dim=1).item())
        elif args.policy == "random":
            action = random.randrange(args.n_patterns)
        else:
            action = int(args.fixed_action)

        sc_idx_tx = pattern_bank.sc_idx(action)

        # Generate OFDM frame
        bits = np.random.randint(0, 2, n_bits, dtype=np.int8)
        syms = sim.qpsk_mod(bits)
        tx = sim.ofdm_mod(syms, args.nfft, args.cp_len, sc_idx_tx)

        # Multipath channel + desired signal steering
        h = sim.mimo_channel(args.n_rx, args.n_tx, args.chan_taps)
        rx_sig = sim.apply_mimo_channel(tx, h)
        a_sig = sim.steering_vector(args.n_rx, args.array_d_lambda, args.aoa_sig_deg)
        rx_sig = rx_sig * a_sig[:, None]

        # Update jammer subset at hop boundaries; refresh jammer waveform when hopped.
        hopped = jammer.maybe_hop(frame_idx)
        if hopped:
            jammer_unit_time = _make_unit_jammer_time(args.nfft, args.cp_len, jammer.jam_set, rng_jam_tones)

        sig_pow = float(np.mean(np.abs(rx_sig) ** 2))
        jam_pow = sig_pow / (10 ** (args.sir_db / 10.0))
        jammer_t = jammer_unit_time * math.sqrt(jam_pow)

        a_jam = sim.steering_vector(args.n_rx, args.array_d_lambda, args.aoa_jam_deg)
        rx = rx_sig + a_jam[:, None] * jammer_t[None, :]

        # AWGN + receiver beamforming
        rx = sim.add_awgn(rx, args.snr_db)
        w = sim.beamform_weights(rx, sim_params)
        rx_bf = w.conj().T @ rx

        # Perfect channel knowledge (1-tap equalizer per used subcarrier)
        h_sum = np.sum(h, axis=1)  # (n_rx, n_taps)
        h_eff = w.conj().T @ h_sum
        H = np.fft.fft(np.pad(h_eff, (0, args.nfft - h_eff.size)))
        data_rx = sim.ofdm_demod(rx_bf, args.nfft, args.cp_len, sc_idx_tx)
        data_eq = data_rx / H[sc_idx_tx]

        bits_hat = sim.qpsk_demod(data_eq)
        bit_errs += int(np.sum(bits != bits_hat))
        tot_bits += n_bits

        # Update RL observation (oracle overlap for selected transmit pattern)
        overlap_frac = jammer.overlap_fraction_with(sc_idx_tx)
        hist = np.roll(hist, -1)
        hist[-1] = float(overlap_frac)

        prev_action_onehot[:] = 0.0
        prev_action_onehot[action] = 1.0

    ber = bit_errs / tot_bits
    print(f"Policy={args.policy} BER={ber:.4e} over {tot_bits} bits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv[1:]))

