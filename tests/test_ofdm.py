import unittest

import numpy as np

from sim import make_subcarriers, ofdm_demod, ofdm_mod, qpsk_mod


class TestOfdm(unittest.TestCase):
    def test_ofdm_no_channel_roundtrip(self) -> None:
        nfft = 64
        cp_len = 16
        n_data = 48
        sc_idx = make_subcarriers(nfft, n_data)

        rng = np.random.default_rng(0)
        bits = rng.integers(0, 2, size=n_data * 2, dtype=np.int8)
        syms = qpsk_mod(bits)

        tx = ofdm_mod(syms, nfft, cp_len, sc_idx)
        rx_sc = ofdm_demod(tx, nfft, cp_len, sc_idx)

        np.testing.assert_allclose(rx_sc, syms, rtol=0, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
