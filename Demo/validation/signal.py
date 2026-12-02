"""ULA signal processing and beamforming mathematics; no neural network."""
from __future__ import annotations
import math
import torch

def power_to_db(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return 10.0 * torch.log10(torch.clamp(x.real if torch.is_complex(x) else x, min=eps))


def complex_normal(
    shape: tuple[int, ...],
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.complex64,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    scale = math.sqrt(0.5)
    real = torch.randn(*shape, device=device, dtype=real_dtype, generator=generator)
    imag = torch.randn(*shape, device=device, dtype=real_dtype, generator=generator)
    return scale * (real + 1j * imag)


def steering_vector(angles_deg: torch.Tensor | float, M: int, device: torch.device | None = None,
                    dtype: torch.dtype = torch.complex64) -> torch.Tensor:
    """ULA steering vector with half-wavelength spacing.

    Returns shape (..., M). Each steering-vector entry has unit magnitude (no sqrt(M) scaling).
    """
    if not isinstance(angles_deg, torch.Tensor):
        angles_deg = torch.tensor(angles_deg, dtype=torch.float32, device=device)
    if device is None:
        device = angles_deg.device
    angles = angles_deg.to(device=device, dtype=torch.float32) * math.pi / 180.0
    m = torch.arange(M, device=device, dtype=torch.float32)
    phase = math.pi * torch.sin(angles)[..., None] * m
    a = torch.exp(1j * phase).to(dtype)
    return a


def hermitian(A: torch.Tensor) -> torch.Tensor:
    return 0.5 * (A + A.conj().transpose(-1, -2))


def eye_like_batch(B: int, M: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.eye(M, device=device, dtype=dtype).unsqueeze(0).expand(B, M, M)


def sample_covariance(X: torch.Tensor) -> torch.Tensor:
    """X: (..., M, T), returns (..., M, M)."""
    T = X.shape[-1]
    return X @ X.conj().transpose(-1, -2) / max(T, 1)


def complex_one_bit_quantize(X: torch.Tensor) -> torch.Tensor:
    """One-bit complex ADC, one bit for each of the I/Q branches.

    The output alphabet is ``{+/-1 +/- j}/sqrt(2)``.  A deterministic +1 is
    used at the measure-zero input value 0 so the output always has unit
    modulus.
    """
    if not torch.is_complex(X):
        raise TypeError("complex_one_bit_quantize expects a complex tensor")
    one = torch.ones((), device=X.device, dtype=X.real.dtype)
    real = torch.where(X.real >= 0, one, -one)
    imag = torch.where(X.imag >= 0, one, -one)
    return torch.complex(real, imag).to(X.dtype) / math.sqrt(2.0)


def arcsine_covariance_from_one_bit(
    R_q: torch.Tensor,
    eps: float = 1e-6,
    shrinkage_rho: float = 0.0,
) -> torch.Tensor:
    """Recover a valid correlation matrix from one-bit sample covariance.

    For circular complex Gaussian data, the complex arcsine law gives

        C = sin(pi/2 Re(R_q)) + j sin(pi/2 Im(R_q)),

    where ``R_q`` is the covariance of the complex sign samples and ``C`` is
    the normalized covariance of the pre-quantized signal.  Applying the sine
    map entrywise to a finite-snapshot estimate does not preserve positive
    semidefiniteness. This implementation therefore projects the raw inverse-arcsine
    estimate onto the PSD cone and restores a unit diagonal. Optional
    trace-mean shrinkage remains supported, but the configured default is
    zero because MVDR loading is applied separately.
    """
    if R_q.ndim < 2 or R_q.shape[-2] != R_q.shape[-1]:
        raise ValueError(
            "Expected square one-bit covariance (...,M,M), "
            f"got {tuple(R_q.shape)}."
        )
    rho = float(shrinkage_rho)
    if not 0.0 <= rho < 1.0:
        raise ValueError("shrinkage_rho must be in [0, 1).")
    R_q = hermitian(R_q)
    re = R_q.real.clamp(-1.0 + eps, 1.0 - eps)
    im = R_q.imag.clamp(-1.0 + eps, 1.0 - eps)
    C_raw = hermitian(torch.complex(
        torch.sin(0.5 * math.pi * re),
        torch.sin(0.5 * math.pi * im),
    ).to(R_q.dtype))

    # Spectral clipping makes the finite-snapshot inverse-arcsine estimate a
    # valid covariance.  Congruence normalization preserves PSD while restoring
    # the unit diagonal required of a correlation matrix.
    C_psd = psd_projection(C_raw, min_eig=eps)
    diagonal = torch.diagonal(C_psd, dim1=-2, dim2=-1).real.clamp_min(eps)
    inverse_sqrt = diagonal.rsqrt()
    C_correlation = (
        C_psd
        * inverse_sqrt.unsqueeze(-1)
        * inverse_sqrt.unsqueeze(-2)
    )
    C_correlation = hermitian(C_correlation)

    # Optional trace-mean shrinkage. The default rho=0 leaves the recovered
    # PSD correlation unchanged; MVDR regularization is applied separately.
    if rho == 0.0:
        return C_correlation

    sensors = C_correlation.shape[-1]
    trace_mean = torch.diagonal(
        C_correlation,
        dim1=-2,
        dim2=-1,
    ).real.mean(dim=-1).clamp_min(eps)
    identity = torch.eye(
        sensors,
        device=C_correlation.device,
        dtype=C_correlation.dtype,
    )
    C_shrunk = (
        (1.0 - rho) * C_correlation
        + rho * trace_mean[..., None, None] * identity
    )
    return hermitian(C_shrunk)


def one_bit_covariance(
    X: torch.Tensor,
    eps: float = 1e-6,
    arcsine_shrinkage_rho: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return PSD inverse-arcsine correlation and one-bit sample covariance.

    ``R_q = QQ^H/T`` is also the direct network input and the covariance used
    by the separate ``1-Bit MVDR`` baseline.
    """
    Q = complex_one_bit_quantize(X)
    R_q = hermitian(sample_covariance(Q))
    return arcsine_covariance_from_one_bit(
        R_q,
        eps=eps,
        shrinkage_rho=arcsine_shrinkage_rho,
    ), R_q


def _eigh_vectors_no_grad(A: torch.Tensor) -> torch.Tensor:
    """Return Hermitian eigenvectors without tracking gradients.

    PyTorch intentionally raises an error when a complex-valued loss depends on
    eigenvector phases, because complex eigenvectors are only defined up to
    multiplication by exp(j phi). The arcsine-corrected covariance utility
    uses a PSD feasibility projection, so gradients are retained through
    eigenvalues and stopped through the phase-ambiguous eigenvectors.
    """
    with torch.no_grad():
        _, vecs = torch.linalg.eigh(hermitian(A.detach()))
    return vecs


def psd_projection(A: torch.Tensor, min_eig: float = 0.0) -> torch.Tensor:
    """PSD projection with phase-safe complex eigenspace handling.

    Gradients are propagated through eigvalsh(A), while eigenvectors are treated as
    a no-gradient basis. This avoids
    ``RuntimeError: linalg_eigh_backward ... complex case ... e^{i phi}`` during
    training.
    """
    A = hermitian(A)
    vals = torch.linalg.eigvalsh(A).clamp_min(min_eig)
    vecs = _eigh_vectors_no_grad(A)
    return hermitian((vecs * vals.unsqueeze(-2)) @ vecs.conj().transpose(-1, -2))


def mvdr_weight_from_steering(
    R: torch.Tensor,
    desired_steering: torch.Tensor,
    diagonal_loading: float = 0.001,
) -> torch.Tensor:
    """MVDR weight with fixed trace-mean-scaled diagonal loading."""
    B, M, _ = R.shape
    I = eye_like_batch(B, M, R.device, R.dtype)
    loading = float(diagonal_loading)
    if loading < 0.0:
        raise ValueError("diagonal_loading must be non-negative.")
    R = hermitian(R)
    trace_mean = torch.diagonal(
        R,
        dim1=-2,
        dim2=-1,
    ).real.mean(dim=-1).clamp_min(1e-8)
    R_loaded = R + loading * trace_mean[:, None, None] * I
    a = desired_steering.to(device=R.device, dtype=R.dtype)
    if a.ndim == 1:
        a = a.unsqueeze(0)
    if a.shape != (B, M):
        raise ValueError(
            f"Expected desired_steering shape {(B, M)}, got {tuple(a.shape)}."
        )
    a = a.unsqueeze(-1)
    x = torch.linalg.solve(R_loaded, a)
    denom = (a.conj().transpose(-1, -2) @ x).squeeze(-1).squeeze(-1)
    return (x.squeeze(-1) / (denom[:, None] + 1e-12))


def mvdr_weight(R: torch.Tensor, desired_angle_deg: torch.Tensor, diagonal_loading: float = 0.001) -> torch.Tensor:
    """MVDR weight using the nominal ULA steering vector for an angle."""
    _, M, _ = R.shape
    desired_steering = steering_vector(
        desired_angle_deg,
        M,
        device=R.device,
        dtype=R.dtype,
    )
    return mvdr_weight_from_steering(
        R,
        desired_steering,
        diagonal_loading=diagonal_loading,
    )


def beam_response_db(
    w: torch.Tensor,
    angles_deg: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Return a globally normalized beampattern in dB, shape ``(B, Q)``."""
    B, M = w.shape
    A = steering_vector(angles_deg.to(w.device), M, device=w.device, dtype=w.dtype)  # Q,M
    resp = torch.einsum("qm,bm->bq", A.conj(), w)
    p = resp.abs().square()
    p = p / p.max(dim=-1, keepdim=True).values.clamp_min(eps)
    return power_to_db(p, eps=eps)


def sinr_from_weight(
    w: torch.Tensor,
    desired_angle_deg: torch.Tensor,
    desired_power: torch.Tensor,
    R_in_true: torch.Tensor,
    eps: float = 1e-12,
    *,
    desired_steering: torch.Tensor | None = None,
) -> torch.Tensor:
    """Physical output SINR evaluated with the actual desired steering.

    ``desired_angle_deg`` remains as a compatibility fallback for ideal-array
    batches.  Array-mismatch batches must provide ``desired_steering`` so the
    numerator and ``R_in_true`` describe the same physical array.
    """
    M = w.shape[-1]
    if desired_steering is None:
        a = steering_vector(desired_angle_deg, M, device=w.device, dtype=w.dtype)
    else:
        a = desired_steering.to(device=w.device, dtype=w.dtype)
        if a.ndim == 1:
            a = a.unsqueeze(0)
        if a.shape != w.shape:
            raise ValueError(
                f"Expected desired_steering shape {tuple(w.shape)}, got {tuple(a.shape)}."
            )
    signal = desired_power.to(w.device) * torch.einsum("bm,bm->b", w.conj(), a).abs().square()
    denom = torch.einsum("bm,bmn,bn->b", w.conj(), R_in_true, w).real.clamp_min(eps)
    return signal.real / denom

