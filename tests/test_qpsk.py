import math
import unittest

import numpy as np

from sim import qpsk_demod, qpsk_mod


class TestQpsk(unittest.TestCase):
    def test_qpsk_mod_gray_mapping(self) -> None:
        bits = np.array([0, 0, 0, 1, 1, 1, 1, 0], dtype=np.int8)
        syms = qpsk_mod(bits)
        expected = np.array(
            [
                1 + 1j,  # 00
                -1 + 1j,  # 01
                -1 - 1j,  # 11
                1 - 1j,  # 10
            ],
            dtype=np.complex64,
        ) / math.sqrt(2)
        np.testing.assert_allclose(syms, expected, rtol=0, atol=1e-7)

    def test_qpsk_demod_gray_mapping(self) -> None:
        syms = np.array(
            [
                1 + 1j,  # 00
                -1 + 1j,  # 01
                -1 - 1j,  # 11
                1 - 1j,  # 10
            ],
            dtype=np.complex64,
        ) / math.sqrt(2)
        bits = qpsk_demod(syms)
        expected = np.array([0, 0, 0, 1, 1, 1, 1, 0], dtype=np.int8)
        np.testing.assert_array_equal(bits, expected)

    def test_qpsk_roundtrip(self) -> None:
        rng = np.random.default_rng(123)
        bits = rng.integers(0, 2, size=200, dtype=np.int8)
        bits_hat = qpsk_demod(qpsk_mod(bits))
        np.testing.assert_array_equal(bits_hat, bits)


if __name__ == "__main__":
    unittest.main()
