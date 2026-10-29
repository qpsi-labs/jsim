import math
import numpy as np


def rayleigh_channel(n_taps: int) -> np.ndarray:
    taps = (np.random.randn(n_taps) + 1j * np.random.randn(n_taps)) / math.sqrt(2)
    # Normalize average power to 1
    taps = taps / np.linalg.norm(taps)
    return taps


def apply_channel(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    return np.convolve(x, h, mode="full")[: x.size]


def add_awgn(x: np.ndarray, snr_db: float) -> np.ndarray:
    sig_pow = np.mean(np.abs(x) ** 2)
    snr = 10 ** (snr_db / 10.0)
    noise_pow = sig_pow / snr
    noise = (np.random.randn(*x.shape) + 1j * np.random.randn(*x.shape)) * math.sqrt(noise_pow / 2)
    return x + noise

def mimo_channel(n_rx: int, n_tx: int, n_taps: int) -> np.ndarray:
    h = np.zeros((n_rx, n_tx, n_taps), dtype=np.complex64)
    for r in range(n_rx):
        for t in range(n_tx):
            h[r, t] = rayleigh_channel(n_taps).astype(np.complex64)
    return h


def apply_mimo_channel(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    n_rx, n_tx, _ = h.shape
    y = np.zeros((n_rx, x.size), dtype=np.complex64)
    for r in range(n_rx):
        acc = np.zeros(x.size, dtype=np.complex64)
        for t in range(n_tx):
            acc += apply_channel(x, h[r, t])
        y[r] = acc
    return y