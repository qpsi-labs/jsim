def steering_vector(n_rx: int, d_lambda: float, aoa_deg: float) -> np.ndarray:
    n = np.arange(n_rx, dtype=np.float32)
    theta = math.radians(aoa_deg)
    phase = -2 * math.pi * d_lambda * n * math.sin(theta)
    return np.exp(1j * phase).astype(np.complex64)



def beamform_weights(x: np.ndarray, params: SimParams) -> np.ndarray:
    # x shape: (n_rx, n_samples)
    if params.n_rx <= 1 or params.beamform == "none":
        w = np.zeros(params.n_rx, dtype=np.complex64)
        w[0] = 1.0 + 0j
        return w

    a_sig = steering_vector(params.n_rx, params.array_d_lambda, params.aoa_sig_deg)
    # Sample covariance
    r = (x @ x.conj().T) / x.shape[1]
    r = r + params.bf_diag_load * np.eye(params.n_rx, dtype=np.complex64)

    if params.beamform == "mvdr":
        r_inv = np.linalg.pinv(r)
        denom = a_sig.conj().T @ r_inv @ a_sig
        if np.abs(denom) < 1e-12:
            return a_sig / (np.linalg.norm(a_sig) + 1e-12)
        w = (r_inv @ a_sig) / denom
        return w.astype(np.complex64)

    if params.beamform == "blind":
        # Null dominant interference subspace, keep signal steering.
        eigvals, eigvecs = np.linalg.eigh(r)
        u_j = eigvecs[:, -1]  # largest eigenvalue
        proj = np.eye(params.n_rx, dtype=np.complex64) - np.outer(u_j, u_j.conj())
        w = proj @ a_sig
        denom = a_sig.conj().T @ w
        if np.abs(denom) < 1e-12:
            return a_sig / (np.linalg.norm(a_sig) + 1e-12)
        w = w / denom
        return w.astype(np.complex64)

    raise ValueError(f"Unknown beamformer: {params.beamform}")