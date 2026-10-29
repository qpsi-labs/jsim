#!/usr/bin/env python3
"""GPS C/A-code correlation simulation with jamming and spoofing.

This is a simplified baseband model intended for educational use.
Dependencies: numpy (required), matplotlib (optional for plots).

Example:
  python gps_jamming_spoofing_sim.py --plot
  python gps_jamming_spoofing_sim.py --mode barrage --jsr_db 10 --plot
  python gps_jamming_spoofing_sim.py --spoof_db 6 --spoof_delay_chips 0.5 --plot
"""

import argparse
import math
import os
import sys
from dataclasses import dataclass
from typing import Tuple

import numpy as np


# GPS C/A PRN G2 tap pairs for PRN 1..32 (1-indexed)
_G2_TAPS = {
    1: (2, 6), 2: (3, 7), 3: (4, 8), 4: (5, 9), 5: (1, 9), 6: (2, 10),
    7: (1, 8), 8: (2, 9), 9: (3, 10), 10: (2, 3), 11: (3, 4), 12: (5, 6),
    13: (6, 7), 14: (7, 8), 15: (8, 9), 16: (9, 10), 17: (1, 4), 18: (2, 5),
    19: (3, 6), 20: (4, 7), 21: (5, 8), 22: (6, 9), 23: (1, 3), 24: (4, 6),
    25: (5, 7), 26: (6, 8), 27: (7, 9), 28: (8, 10), 29: (1, 6), 30: (2, 7),
    31: (3, 8), 32: (4, 9),
}


@dataclass
class SimParams:
    prn_id: int = 1
    samples_per_chip: int = 4
    doppler_hz: float = 1000.0
    doppler_rate_hz_s: float = 0.0
    spoof_doppler_hz: float = 1200.0
    spoof_doppler_rate_hz_s: float = 0.0
    snr_db: float = 0.0       # authentic signal SNR vs thermal noise
    jsr_db: float = -200.0    # jammer-to-signal ratio (dB); -200 ~ off
    spoof_db: float = -200.0  # spoofer-to-authentic ratio (dB); -200 ~ off
    spoof_delay_chips: float = 0.5
    mode: str = "none"        # none, barrage, tone
    tone_freq: float = 0.1    # cycles per sample for tone jammer
    doppler_max_hz: float = 5000.0
    doppler_step_hz: float = 250.0
    coh_ms: int = 1
    noncoh_ms: int = 5
    nav_bits: bool = True
    nav_bit_ms: int = 20
    cfar_guard_code: int = 4
    cfar_guard_doppler: int = 1
    cfar_train_code: int = 16
    cfar_train_doppler: int = 4
    cfar_scale: float = 6.0
    seed: int = 1234


def ca_code(prn_id: int) -> np.ndarray:
    if prn_id not in _G2_TAPS:
        raise ValueError("PRN id must be in 1..32")
    tap1, tap2 = _G2_TAPS[prn_id]
    g1 = np.ones(10, dtype=np.int8)
    g2 = np.ones(10, dtype=np.int8)
    code = np.zeros(1023, dtype=np.int8)

    for i in range(1023):
        g1_out = g1[-1]
        g2_out = g2[tap1 - 1] ^ g2[tap2 - 1]
        code[i] = g1_out ^ g2_out

        g1_fb = g1[2] ^ g1[9]
        g2_fb = g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]

        g1[1:] = g1[:-1]
        g1[0] = g1_fb
        g2[1:] = g2[:-1]
        g2[0] = g2_fb

    # Map 0->+1, 1->-1 (BPSK)
    return 1.0 - 2.0 * code.astype(np.float32)


def oversample(chips: np.ndarray, samples_per_chip: int) -> np.ndarray:
    return np.repeat(chips, samples_per_chip).astype(np.complex64)


def gps_fs(samples_per_chip: int) -> float:
    return 1.023e6 * samples_per_chip


def nav_bits_sequence(total_ms: int, nav_bit_ms: int) -> np.ndarray:
    if nav_bit_ms <= 0:
        raise ValueError("nav_bit_ms must be > 0")
    n_bits = int(math.ceil(total_ms / nav_bit_ms))
    bits = np.random.randint(0, 2, n_bits, dtype=np.int8)
    symbols = 1.0 - 2.0 * bits.astype(np.float32)
    return np.repeat(symbols, nav_bit_ms)[:total_ms]


def doppler_phase(f0_hz: float, fdot_hz_s: float, t: np.ndarray) -> np.ndarray:
    # Integrate frequency to phase: phi(t)=2*pi*(f0*t + 0.5*fdot*t^2)
    return 2 * math.pi * (f0_hz * t + 0.5 * fdot_hz_s * t * t)


def make_jammer(mode: str, n: int, jsr_db: float, sig_pow: float, tone_freq: float) -> np.ndarray:
    if mode == "none" or jsr_db <= -100:
        return np.zeros(n, dtype=np.complex64)

    jam_pow = sig_pow * (10 ** (jsr_db / 10.0))

    if mode == "barrage":
        j = (np.random.randn(n) + 1j * np.random.randn(n)) / math.sqrt(2)
        j = j / math.sqrt(np.mean(np.abs(j) ** 2)) * math.sqrt(jam_pow)
        return j.astype(np.complex64)

    if mode == "tone":
        n_idx = np.arange(n)
        j = np.exp(1j * 2 * math.pi * tone_freq * n_idx)
        j = j / math.sqrt(np.mean(np.abs(j) ** 2)) * math.sqrt(jam_pow)
        return j.astype(np.complex64)

    raise ValueError(f"Unknown jammer mode: {mode}")


def generate_rx(params: SimParams) -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(params.seed)
    chips = ca_code(params.prn_id)
    code_1ms = oversample(chips, params.samples_per_chip)
    fs = gps_fs(params.samples_per_chip)

    n_per_ms = code_1ms.size
    block_len = n_per_ms * params.coh_ms
    total_len = block_len * params.noncoh_ms

    code_rep = np.tile(code_1ms, params.coh_ms * params.noncoh_ms)
    t = np.arange(total_len, dtype=np.float32) / fs
    total_ms = params.coh_ms * params.noncoh_ms

    if params.nav_bits:
        nav = nav_bits_sequence(total_ms, params.nav_bit_ms)
        nav_samples = np.repeat(nav, n_per_ms)
        code_rep = code_rep * nav_samples

    # Authentic signal with Doppler
    auth_phase = doppler_phase(params.doppler_hz, params.doppler_rate_hz_s, t)
    auth = code_rep * np.exp(1j * auth_phase)
    sig_pow = np.mean(np.abs(auth) ** 2)

    # Spoofer
    spoof = np.zeros(total_len, dtype=np.complex64)
    if params.spoof_db > -100:
        spoof_pow = sig_pow * (10 ** (params.spoof_db / 10.0))
        delay_samples = int(round(params.spoof_delay_chips * params.samples_per_chip))
        spoof_code = np.roll(code_rep, delay_samples)
        spoof_phase = doppler_phase(
            params.spoof_doppler_hz, params.spoof_doppler_rate_hz_s, t
        )
        spoof = spoof_code * np.exp(1j * spoof_phase)
        spoof = spoof / math.sqrt(np.mean(np.abs(spoof) ** 2)) * math.sqrt(spoof_pow)

    # Jammer
    jammer = make_jammer(params.mode, total_len, params.jsr_db, sig_pow, params.tone_freq)

    # Thermal noise
    snr = 10 ** (params.snr_db / 10.0)
    noise_pow = sig_pow / snr
    noise = (np.random.randn(total_len) + 1j * np.random.randn(total_len)) * math.sqrt(noise_pow / 2)

    rx = auth + spoof + jammer + noise
    return rx.astype(np.complex64), code_1ms


def acquisition_search(rx: np.ndarray, code_1ms: np.ndarray, params: SimParams
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if params.coh_ms <= 0 or params.noncoh_ms <= 0:
        raise ValueError("coh_ms and noncoh_ms must be > 0")
    fs = gps_fs(params.samples_per_chip)
    n_per_ms = code_1ms.size
    block_len = n_per_ms * params.coh_ms
    total_len = block_len * params.noncoh_ms

    if rx.size < total_len:
        raise ValueError("Received vector too short for acquisition settings")

    rx = rx[:total_len]
    blocks = rx.reshape(params.noncoh_ms, block_len)
    local_code = np.tile(code_1ms, params.coh_ms)
    code_fft = np.fft.fft(local_code)

    if params.doppler_step_hz <= 0:
        raise ValueError("doppler_step_hz must be > 0")

    dopplers = np.arange(
        -params.doppler_max_hz,
        params.doppler_max_hz + params.doppler_step_hz / 2,
        params.doppler_step_hz,
        dtype=np.float32,
    )

    t = np.arange(block_len, dtype=np.float32) / fs
    acq = np.zeros((dopplers.size, block_len), dtype=np.float32)

    for i, f in enumerate(dopplers):
        wipe = np.exp(-1j * 2 * math.pi * f * t)
        acc = np.zeros(block_len, dtype=np.float32)
        for b in range(params.noncoh_ms):
            mixed = blocks[b] * wipe
            corr = np.fft.ifft(np.fft.fft(mixed) * np.conj(code_fft))
            acc += np.abs(corr)
        acq[i] = acc

    code_phase_chips = np.arange(block_len, dtype=np.float32) / params.samples_per_chip
    return dopplers, code_phase_chips, acq


def cfar_threshold(acq: np.ndarray, peak_dop_idx: int, peak_code_idx: int,
                   params: SimParams) -> Tuple[float, float]:
    d0 = max(0, peak_dop_idx - params.cfar_train_doppler - params.cfar_guard_doppler)
    d1 = min(acq.shape[0], peak_dop_idx + params.cfar_train_doppler + params.cfar_guard_doppler + 1)
    c0 = max(0, peak_code_idx - params.cfar_train_code - params.cfar_guard_code)
    c1 = min(acq.shape[1], peak_code_idx + params.cfar_train_code + params.cfar_guard_code + 1)

    window = acq[d0:d1, c0:c1]
    if window.size == 0:
        return float(np.median(acq)), params.cfar_scale

    gd0 = max(0, peak_dop_idx - params.cfar_guard_doppler)
    gd1 = min(acq.shape[0], peak_dop_idx + params.cfar_guard_doppler + 1)
    gc0 = max(0, peak_code_idx - params.cfar_guard_code)
    gc1 = min(acq.shape[1], peak_code_idx + params.cfar_guard_code + 1)

    mask = np.ones_like(window, dtype=bool)
    mask[(gd0 - d0):(gd1 - d0), (gc0 - c0):(gc1 - c0)] = False
    training = window[mask]

    if training.size < 10:
        noise = float(np.median(acq))
    else:
        noise = float(np.mean(training))
    return noise, params.cfar_scale


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="GPS C/A jamming + spoofing simulation")
    p.add_argument("--prn_id", type=int, default=1)
    p.add_argument("--samples_per_chip", type=int, default=4)
    p.add_argument("--doppler_hz", type=float, default=1000.0)
    p.add_argument("--doppler_rate_hz_s", type=float, default=0.0)
    p.add_argument("--spoof_doppler_hz", type=float, default=1200.0)
    p.add_argument("--spoof_doppler_rate_hz_s", type=float, default=0.0)
    p.add_argument("--snr_db", type=float, default=0.0)
    p.add_argument("--jsr_db", type=float, default=-200.0)
    p.add_argument("--spoof_db", type=float, default=-200.0)
    p.add_argument("--spoof_delay_chips", type=float, default=0.5)
    p.add_argument("--mode", type=str, default="none", choices=["none", "barrage", "tone"])
    p.add_argument("--tone_freq", type=float, default=0.1)
    p.add_argument("--doppler_max_hz", type=float, default=5000.0)
    p.add_argument("--doppler_step_hz", type=float, default=250.0)
    p.add_argument("--coh_ms", type=int, default=1, help="Coherent integration (ms)")
    p.add_argument("--noncoh_ms", type=int, default=5, help="Non-coherent sums")
    nav_group = p.add_mutually_exclusive_group()
    nav_group.add_argument("--nav_bits", action="store_true", default=True,
                           help="Enable 20 ms navigation bit flips (default)")
    nav_group.add_argument("--no_nav_bits", action="store_false", dest="nav_bits",
                           help="Disable navigation data bit flips")
    p.add_argument("--nav_bit_ms", type=int, default=20)
    p.add_argument("--cfar_guard_code", type=int, default=4)
    p.add_argument("--cfar_guard_doppler", type=int, default=1)
    p.add_argument("--cfar_train_code", type=int, default=16)
    p.add_argument("--cfar_train_doppler", type=int, default=4)
    p.add_argument("--cfar_scale", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--plot", action="store_true")
    p.add_argument("--save", type=str, default="",
                   help="Optional path to save plot (e.g., gps_corr.png)")
    args = p.parse_args(argv)

    params = SimParams(
        prn_id=args.prn_id,
        samples_per_chip=args.samples_per_chip,
        doppler_hz=args.doppler_hz,
        doppler_rate_hz_s=args.doppler_rate_hz_s,
        spoof_doppler_hz=args.spoof_doppler_hz,
        spoof_doppler_rate_hz_s=args.spoof_doppler_rate_hz_s,
        snr_db=args.snr_db,
        jsr_db=args.jsr_db,
        spoof_db=args.spoof_db,
        spoof_delay_chips=args.spoof_delay_chips,
        mode=args.mode,
        tone_freq=args.tone_freq,
        doppler_max_hz=args.doppler_max_hz,
        doppler_step_hz=args.doppler_step_hz,
        coh_ms=args.coh_ms,
        noncoh_ms=args.noncoh_ms,
        nav_bits=args.nav_bits,
        nav_bit_ms=args.nav_bit_ms,
        cfar_guard_code=args.cfar_guard_code,
        cfar_guard_doppler=args.cfar_guard_doppler,
        cfar_train_code=args.cfar_train_code,
        cfar_train_doppler=args.cfar_train_doppler,
        cfar_scale=args.cfar_scale,
        seed=args.seed,
    )

    rx, code_1ms = generate_rx(params)
    dopplers, code_phase, acq = acquisition_search(rx, code_1ms, params)

    # Report peak metrics
    peak_flat = int(np.argmax(acq))
    peak_dop_idx, peak_code_idx = np.unravel_index(peak_flat, acq.shape)
    peak_val = float(acq[peak_dop_idx, peak_code_idx])
    sorted_idx = np.argsort(acq.ravel())
    second_flat = int(sorted_idx[-2]) if acq.size >= 2 else peak_flat
    second_val = float(acq.ravel()[second_flat])
    ratio_db = 20 * math.log10(peak_val / (second_val + 1e-12))
    noise_est, scale = cfar_threshold(acq, peak_dop_idx, peak_code_idx, params)
    threshold = noise_est * scale
    detected = peak_val > threshold

    print("Acquisition peak metrics")
    print(f"  Peak 1: {peak_val:.3e} at {code_phase[peak_code_idx]:.2f} chips, "
          f"{dopplers[peak_dop_idx]:.1f} Hz")
    print(f"  Peak 2: {second_val:.3e}")
    print(f"  Peak ratio: {ratio_db:.2f} dB")
    print(f"  CFAR noise: {noise_est:.3e}, threshold: {threshold:.3e}, detected: {detected}")

    if args.plot:
        try:
            import matplotlib
            if not os.environ.get("DISPLAY") and os.name != "nt":
                matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as e:
            print(f"matplotlib unavailable: {e}")
            return 0

        if dopplers.size > 1:
            extent = [code_phase[0], code_phase[-1], dopplers[0], dopplers[-1]]
            plt.imshow(acq, aspect="auto", origin="lower", extent=extent)
            plt.colorbar(label="Correlation magnitude (non-coherent sum)")
            plt.xlabel("Code phase (chips)")
            plt.ylabel("Doppler (Hz)")
            plt.title(
                f"GPS C/A PRN{params.prn_id} acquisition | mode={params.mode}, "
                f"SNR={params.snr_db} dB, J/S={params.jsr_db} dB, spoof={params.spoof_db} dB"
            )
        else:
            plt.plot(code_phase, acq[0])
            plt.grid(True)
            plt.xlabel("Code phase (chips)")
            plt.ylabel("Correlation magnitude")
            plt.title(
                f"GPS C/A PRN{params.prn_id} correlation | mode={params.mode}, "
                f"SNR={params.snr_db} dB, J/S={params.jsr_db} dB, spoof={params.spoof_db} dB"
            )
        plt.tight_layout()

        backend = plt.get_backend().lower()
        if args.save:
            plt.savefig(args.save, dpi=150)
            print(f"Saved plot to {args.save}")
        elif backend == "agg":
            default_path = "gps_corr.png"
            plt.savefig(default_path, dpi=150)
            print(f"Saved plot to {default_path}")
        if backend != "agg":
            plt.show(block=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
