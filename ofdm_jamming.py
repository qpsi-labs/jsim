#!/usr/bin/env python3
"""OFDM link simulation with jamming models.

Dependencies: numpy (required), matplotlib (optional for plots).

Example:
  python sim.py --mode barrage --snr_db 20 --sir_db -5
"""

import argparse
import math
import sys
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ofdm_mod_demod import qpsk_mod, qpsk_demod, ofdm_mod, ofdm_demod, add_awgn
from channel_sim import mimo_channel, apply_mimo_channel

@dataclass
class SimParams:
    nfft: int = 64
    cp_len: int = 16
    n_data: int = 48
    n_frames: int = 2000
    snr_db: float = 20.0
    sir_db: float = -5.0
    mode: str = "barrage"  # barrage, tone, partial
    tone_bin: int = 7       # for tone jammer
    partial_frac: float = 0.25  # fraction of occupied band jammed
    chan_taps: int = 5
    n_tx: int = 2
    n_rx: int = 2
    array_d_lambda: float = 0.5
    aoa_sig_deg: float = 10.0
    aoa_jam_deg: float = -30.0
    beamform: str = "none"  # none, mvdr, blind
    bf_diag_load: float = 1e-3
    seed: int = 1234


def make_subcarriers(nfft: int, n_data: int) -> np.ndarray:
    # Use centered data subcarriers excluding DC
    half = n_data // 2
    sc = np.concatenate([np.arange(1, half + 1), np.arange(nfft - half, nfft)])
    return sc.astype(int)




def make_jammer(mode: str, n: int, sir_db: float, ref_power: float, nfft: int, cp_len: int,
                sc_idx: np.ndarray, tone_bin: int, partial_frac: float) -> np.ndarray:
    # Create jammer in time-domain with target power based on SIR.
    # SIR = signal_power / jammer_power
    jam_pow = ref_power / (10 ** (sir_db / 10.0))

    if mode == "barrage":
        # Wideband Gaussian noise
        j = (np.random.randn(n) + 1j * np.random.randn(n)) / math.sqrt(2)
        j = j / math.sqrt(np.mean(np.abs(j) ** 2)) * math.sqrt(jam_pow)
        return j

    if mode == "tone":
        # Single tone in frequency domain placed on a bin, then IFFT
        grid = np.zeros(nfft, dtype=np.complex64)
        bin_idx = tone_bin % nfft
        grid[bin_idx] = 1.0 + 0j
        tone = np.fft.ifft(grid)
        tone = np.concatenate([tone[-cp_len:], tone])
        tone = np.tile(tone, int(math.ceil(n / tone.size)))[:n]
        tone = tone / math.sqrt(np.mean(np.abs(tone) ** 2)) * math.sqrt(jam_pow)
        return tone

    if mode == "partial":
        # Jam a fraction of occupied subcarriers in frequency domain
        n_jam = max(1, int(len(sc_idx) * partial_frac))
        jam_sc = np.random.choice(sc_idx, size=n_jam, replace=False)
        grid = np.zeros(nfft, dtype=np.complex64)
        grid[jam_sc] = (np.random.randn(n_jam) + 1j * np.random.randn(n_jam)) / math.sqrt(2)
        time = np.fft.ifft(grid)
        time = np.concatenate([time[-cp_len:], time])
        time = np.tile(time, int(math.ceil(n / time.size)))[:n]
        time = time / math.sqrt(np.mean(np.abs(time) ** 2)) * math.sqrt(jam_pow)
        return time

    raise ValueError(f"Unknown jammer mode: {mode}")


def simulate(params: SimParams) -> Tuple[float, float]:
    np.random.seed(params.seed)
    sc_idx = make_subcarriers(params.nfft, params.n_data)
    n_bits = params.n_data * 2

    bit_errs = 0
    tot_bits = 0
    for _ in range(params.n_frames):
        bits = np.random.randint(0, 2, n_bits, dtype=np.int8)
        syms = qpsk_mod(bits)
        tx = ofdm_mod(syms, params.nfft, params.cp_len, sc_idx)

        h = mimo_channel(params.n_rx, params.n_tx, params.chan_taps)
        rx_sig = apply_mimo_channel(tx, h)
        a_sig = steering_vector(params.n_rx, params.array_d_lambda, params.aoa_sig_deg)
        rx_sig = rx_sig * a_sig[:, None]

        sig_pow = np.mean(np.abs(rx_sig) ** 2)
        jammer = make_jammer(
            params.mode, rx_sig.shape[1], params.sir_db, sig_pow, params.nfft, params.cp_len,
            sc_idx, params.tone_bin, params.partial_frac
        )
        a_jam = steering_vector(params.n_rx, params.array_d_lambda, params.aoa_jam_deg)
        rx = rx_sig + a_jam[:, None] * jammer[None, :]
        rx = add_awgn(rx, params.snr_db)

        w = beamform_weights(rx, params)
        rx_bf = w.conj().T @ rx

        # Perfect channel knowledge (1-tap equalizer per subcarrier)
        h_sum = np.sum(h, axis=1)  # sum over TX -> (n_rx, n_taps)
        h_eff = w.conj().T @ h_sum
        H = np.fft.fft(np.pad(h_eff, (0, params.nfft - h_eff.size)))
        data_rx = ofdm_demod(rx_bf, params.nfft, params.cp_len, sc_idx)
        data_eq = data_rx / H[sc_idx]

        bits_hat = qpsk_demod(data_eq)
        bit_errs += np.sum(bits != bits_hat)
        tot_bits += n_bits

    ber = bit_errs / tot_bits
    return ber, tot_bits


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="OFDM jamming simulation")
    p.add_argument("--nfft", type=int, default=64)
    p.add_argument("--cp_len", type=int, default=16)
    p.add_argument("--n_data", type=int, default=48)
    p.add_argument("--n_frames", type=int, default=2000)
    p.add_argument("--snr_db", type=float, default=20.0)
    p.add_argument("--sir_db", type=float, default=-5.0)
    p.add_argument("--mode", type=str, default="barrage", choices=["barrage", "tone", "partial"])
    p.add_argument("--tone_bin", type=int, default=7)
    p.add_argument("--partial_frac", type=float, default=0.25)
    p.add_argument("--chan_taps", type=int, default=5)
    p.add_argument("--n_tx", type=int, default=2)
    p.add_argument("--n_rx", type=int, default=2)
    p.add_argument("--array_d_lambda", type=float, default=0.5)
    p.add_argument("--aoa_sig_deg", type=float, default=10.0)
    p.add_argument("--aoa_jam_deg", type=float, default=-30.0)
    p.add_argument("--beamform", type=str, default="none", choices=["none", "mvdr", "blind"])
    p.add_argument("--bf_diag_load", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--plot", action="store_true")
    p.add_argument("--save", type=str, default="",
                   help="Optional path to save plot (e.g., ofdm_ber_vs_sir.png)")
    args = p.parse_args(argv)

    params = SimParams(
        nfft=args.nfft,
        cp_len=args.cp_len,
        n_data=args.n_data,
        n_frames=args.n_frames,
        snr_db=args.snr_db,
        sir_db=args.sir_db,
        mode=args.mode,
        tone_bin=args.tone_bin,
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

    ber, tot_bits = simulate(params)
    print(f"BER: {ber:.4e} over {tot_bits} bits")

    if args.plot:
        try:
            import os
            import matplotlib
            # Fall back to a non-interactive backend when no display is available.
            if not os.environ.get("DISPLAY") and os.name != "nt":
                matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as e:
            print(f"matplotlib unavailable: {e}")
            return 0
        # Sweep SIR for a quick curve
        sirs = np.linspace(-20, 10, 7)
        bers = []
        for sir in sirs:
            params.sir_db = float(sir)
            b, _ = simulate(params)
            bers.append(b)
        plt.semilogy(sirs, bers, marker="o")
        plt.grid(True, which="both")
        plt.xlabel("SIR (dB)")
        plt.ylabel("BER")
        plt.title(f"OFDM BER vs SIR ({params.mode} jammer, SNR={params.snr_db} dB)")
        plt.tight_layout()
        backend = plt.get_backend().lower()
        if args.save:
            plt.savefig(args.save, dpi=150)
            print(f"Saved plot to {args.save}")
        elif backend == "agg":
            default_path = "ofdm_ber_vs_sir.png"
            plt.savefig(default_path, dpi=150)
            print(f"Saved plot to {default_path}")
        # Show only if we have an interactive backend and a display.
        if backend != "agg":
            plt.show(block=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
