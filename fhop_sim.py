#!/usr/bin/env python3
"""OFDM link simulation with a frequency-hopping partial-band jammer.

This script mirrors the link + receiver pipeline in `sim.py` but changes the
jamming model: the jammer's occupied subcarrier set "hops" (is re-selected)
only every N OFDM frames. This allows exploring how hopping granularity
impacts BER.

Example:
  python fhop_sim.py --hop_every_frames 5 --snr_db 20 --sir_db -5
"""

import argparse
import math
import os
import sys
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from sim import (
    add_awgn,
    apply_mimo_channel,
    beamform_weights,
    make_subcarriers,
    mimo_channel,
    ofdm_demod,
    ofdm_mod,
    qpsk_demod,
    qpsk_mod,
    steering_vector,
)


@dataclass
class FhopSimParams:
    # OFDM parameters
    nfft: int = 64
    cp_len: int = 16
    n_data: int = 48
    n_frames: int = 2000

    # Links / interference
    snr_db: float = 20.0  # thermal-noise SNR as implemented in sim.py
    sir_db: float = -5.0  # signal-to-interference ratio at the receiver

    # FH jammer parameters
    partial_frac: float = 0.25  # fraction of occupied subcarriers jammed
    hop_every_frames: int = 5  # re-select jam subcarriers every N frames

    # MIMO + beamforming parameters
    chan_taps: int = 5
    n_tx: int = 2
    n_rx: int = 2
    array_d_lambda: float = 0.5
    aoa_sig_deg: float = 10.0
    aoa_jam_deg: float = -30.0
    beamform: str = "none"  # none, mvdr, blind
    bf_diag_load: float = 1e-3

    seed: int = 1234


def _make_partial_fh_jammer_unit_time(
    *,
    nfft: int,
    cp_len: int,
    sc_idx: np.ndarray,
    partial_frac: float,
) -> np.ndarray:
    """Create a unit-power time-domain jammer symbol (CP-included).

    The occupied subcarrier set should be fixed for a "hop" interval outside
    this function; this function generates both the set and the random complex
    tones for one hop.
    """
    n_jam = max(1, int(len(sc_idx) * partial_frac))
    jam_sc = np.random.choice(sc_idx, size=n_jam, replace=False)

    grid = np.zeros(nfft, dtype=np.complex64)
    tones = (np.random.randn(n_jam) + 1j * np.random.randn(n_jam)) / math.sqrt(2)
    grid[jam_sc] = tones

    time = np.fft.ifft(grid)
    time_cp = np.concatenate([time[-cp_len:], time])

    # Normalize to unit average power so we can scale to match `sir_db` per frame.
    p = np.mean(np.abs(time_cp) ** 2)
    return (time_cp / math.sqrt(p)).astype(np.complex64)


def simulate(params: FhopSimParams) -> Tuple[float, float]:
    np.random.seed(params.seed)

    sc_idx = make_subcarriers(params.nfft, params.n_data)
    n_bits = params.n_data * 2

    bit_errs = 0
    tot_bits = 0

    # OFDM symbol length in time domain (CP + NFFT)
    n_sym = params.nfft + params.cp_len

    jammer_unit_time: np.ndarray | None = None
    for frame_idx in range(params.n_frames):
        bits = np.random.randint(0, 2, n_bits, dtype=np.int8)
        syms = qpsk_mod(bits)
        tx = ofdm_mod(syms, params.nfft, params.cp_len, sc_idx)

        # MIMO channel + signal steering
        h = mimo_channel(params.n_rx, params.n_tx, params.chan_taps)
        rx_sig = apply_mimo_channel(tx, h)
        a_sig = steering_vector(params.n_rx, params.array_d_lambda, params.aoa_sig_deg)
        rx_sig = rx_sig * a_sig[:, None]

        # Update jammer only at hop boundaries
        if frame_idx % max(1, params.hop_every_frames) == 0 or jammer_unit_time is None:
            jammer_unit_time = _make_partial_fh_jammer_unit_time(
                nfft=params.nfft,
                cp_len=params.cp_len,
                sc_idx=sc_idx,
                partial_frac=params.partial_frac,
            )

        sig_pow = np.mean(np.abs(rx_sig) ** 2)
        jam_pow = sig_pow / (10 ** (params.sir_db / 10.0))

        jammer = jammer_unit_time * math.sqrt(jam_pow)
        # Ensure jammer matches the current OFDM symbol length.
        if jammer.size != n_sym:
            jammer = np.resize(jammer, n_sym)

        a_jam = steering_vector(params.n_rx, params.array_d_lambda, params.aoa_jam_deg)
        rx = rx_sig + a_jam[:, None] * jammer[None, :]

        # Thermal noise + receiver beamforming/equalization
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
        bit_errs += int(np.sum(bits != bits_hat))
        tot_bits += n_bits

    ber = bit_errs / tot_bits
    return float(ber), float(tot_bits)


def _maybe_import_matplotlib():
    try:
        import matplotlib

        # Fall back to non-interactive backend when no display is available.
        if not os.environ.get("DISPLAY") and os.name != "nt":
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception as e:  # pragma: no cover
        print(f"matplotlib unavailable: {e}")
        return None


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="OFDM FH jammer simulation")
    p.add_argument("--nfft", type=int, default=64)
    p.add_argument("--cp_len", type=int, default=16)
    p.add_argument("--n_data", type=int, default=48)
    p.add_argument("--n_frames", type=int, default=2000)
    p.add_argument("--snr_db", type=float, default=20.0)
    p.add_argument("--sir_db", type=float, default=-5.0)

    p.add_argument("--partial_frac", type=float, default=0.25)
    p.add_argument("--hop_every_frames", type=int, default=5)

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
    p.add_argument("--save", type=str, default="", help="Optional path to save plot")
    args = p.parse_args(argv)

    params = FhopSimParams(
        nfft=args.nfft,
        cp_len=args.cp_len,
        n_data=args.n_data,
        n_frames=args.n_frames,
        snr_db=args.snr_db,
        sir_db=args.sir_db,
        partial_frac=args.partial_frac,
        hop_every_frames=args.hop_every_frames,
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

    if not args.plot:
        ber, tot_bits = simulate(params)
        print(f"BER: {ber:.4e} over {int(tot_bits)} bits")
        return 0

    plt = _maybe_import_matplotlib()
    if plt is None:  # pragma: no cover
        return 0

    # Sweep SIR for comparison: baseline (hop every frame) vs configured hop period.
    sirs = np.linspace(-20, 10, 7)

    params_baseline = FhopSimParams(**vars(params))
    params_hop = FhopSimParams(**vars(params))
    params_baseline.hop_every_frames = 1
    params_hop.hop_every_frames = max(1, args.hop_every_frames)

    bers_baseline = []
    bers_hop = []
    for sir in sirs:
        params_baseline.sir_db = float(sir)
        params_hop.sir_db = float(sir)

        b1, _ = simulate(params_baseline)
        b2, _ = simulate(params_hop)
        bers_baseline.append(b1)
        bers_hop.append(b2)

    plt.semilogy(sirs, bers_baseline, marker="o", label="hop_every_frames=1")
    plt.semilogy(sirs, bers_hop, marker="s", label=f"hop_every_frames={params_hop.hop_every_frames}")
    plt.grid(True, which="both")
    plt.xlabel("SIR (dB)")
    plt.ylabel("BER")
    plt.title(f"OFDM BER vs SIR (partial FH jammer, hop={params_hop.hop_every_frames})")
    plt.legend()
    plt.tight_layout()

    backend = plt.get_backend().lower()
    if args.save:
        plt.savefig(args.save, dpi=150)
        print(f"Saved plot to {args.save}")
    elif backend == "agg":
        default_path = "ofdm_fh_ber_vs_sir.png"
        plt.savefig(default_path, dpi=150)
        print(f"Saved plot to {default_path}")
    else:  # pragma: no cover
        plt.show(block=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

