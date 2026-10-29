import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np



def qpsk_mod(bits: np.ndarray) -> np.ndarray:
    bits = bits.reshape(-1, 2)
    # Gray mapping: 00->1+1j, 01->-1+1j, 11->-1-1j, 10->1-1j
    mapping = np.array([1 + 1j, -1 + 1j, 1 - 1j, -1 - 1j]) / math.sqrt(2)
    idx = bits[:, 0] * 2 + bits[:, 1]
    return mapping[idx]


def qpsk_demod(symbols: np.ndarray) -> np.ndarray:
    # Hard decision to nearest quadrant (Gray mapping)
    bits = np.zeros((symbols.size, 2), dtype=np.int8)
    bits[:, 0] = (np.imag(symbols) < 0).astype(np.int8)
    bits[:, 1] = (np.real(symbols) < 0).astype(np.int8)
    return bits.reshape(-1)


def ofdm_mod(data_sc: np.ndarray, nfft: int, cp_len: int, sc_idx: np.ndarray) -> np.ndarray:
    grid = np.zeros(nfft, dtype=np.complex64)
    grid[sc_idx] = data_sc
    time = np.fft.ifft(grid)
    cp = time[-cp_len:]
    return np.concatenate([cp, time])


def ofdm_demod(rx: np.ndarray, nfft: int, cp_len: int, sc_idx: np.ndarray) -> np.ndarray:
    time = rx[cp_len:cp_len + nfft]
    grid = np.fft.fft(time)
    return grid[sc_idx]