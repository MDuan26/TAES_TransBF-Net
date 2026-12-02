"""Classical GSC baselines, preserving the original numerical conventions."""
from __future__ import annotations
import math
import torch
from .signal import steering_vector, hermitian

def blocking_matrix(a):
    """Columns are an orthonormal basis of null(a^H), batched [B,M,M-1]."""
    return torch.linalg.qr(a.unsqueeze(-1), mode='complete')[0][..., 1:]


@torch.no_grad()
def arcsine_beamform(R, desired_angle, *, diagonal_loading):
    """Closed-form GSC using the existing recovered correlation, not NLMS.

    R already includes VF7's PSD projection and diagonal normalization.
    No true interference parameters or additional snapshot fields are needed.
    """
    if R.ndim != 3 or R.shape[-1] != R.shape[-2] or R.shape[-1] < 2 or not R.is_complex():
        raise ValueError('Arc-GSC expects complex correlation [batch,M,M], M>=2.')
    if not torch.isfinite(R).all():
        raise ValueError('Nonfinite Arc-GSC correlation.')
    if not math.isfinite(diagonal_loading) or diagonal_loading < 0:
        raise ValueError('Arc-GSC diagonal_loading must be finite and non-negative.')
    if desired_angle.shape != (R.shape[0],) or not torch.isfinite(desired_angle).all():
        raise ValueError('Arc-GSC expects finite desired angles [batch].')
    correlation=hermitian(R.to(torch.complex128))
    a=steering_vector(desired_angle.to(device=R.device,dtype=torch.float64),R.shape[-1],
                      device=R.device,dtype=correlation.dtype)
    B=blocking_matrix(a)
    wq=a/a.abs().square().sum(-1,keepdim=True)
    delta=diagonal_loading*correlation.diagonal(dim1=-2,dim2=-1).real.mean(-1).clamp_min(1e-8)
    reduced=hermitian(B.mH @ correlation @ B)
    identity=torch.eye(reduced.shape[-1],device=R.device,dtype=correlation.dtype)
    rhs=B.mH @ correlation @ wq.unsqueeze(-1)
    g=torch.linalg.solve(reduced+delta[:,None,None]*identity,rhs)
    weight=wq-(B @ g).squeeze(-1)
    if not torch.isfinite(weight).all():
        raise FloatingPointError('Nonfinite Arc-GSC weights; check the recovered correlation and loading.')
    return weight.to(R.dtype)


@torch.no_grad()
def beamform(X, desired_angle, *, step_size, epsilon, passes, diagonal_loading=0.0):
    if X.ndim != 3 or X.shape[1] < 2 or X.shape[2] < 1 or not X.is_complex():
        raise ValueError('GSC expects complex snapshots [batch,M,N], M>=2, N>=1.')
    if not torch.isfinite(X).all():
        raise ValueError('Nonfinite GSC snapshots.')
    if not math.isfinite(diagonal_loading) or diagonal_loading < 0:
        raise ValueError('GSC diagonal_loading must be finite and non-negative.')
    # Double precision protects the blocking constraint during sequential updates.
    data = X.to(torch.complex128)
    a = steering_vector(desired_angle.to(torch.float64), X.shape[1],
                        device=X.device, dtype=data.dtype)
    B = blocking_matrix(a)
    wq = a / a.abs().square().sum(-1, keepdim=True)
    z = B.mH @ data
    d = torch.einsum('bm,bmt->bt', wq.conj(), data)
    # trace(R_x)/M: scale loading independently for HQ and one-bit data.
    # The regularizer produces R_zz + delta*I in the normal equations.
    delta = diagonal_loading * data.abs().square().mean(dim=(-2, -1))[:, None]
    g = torch.zeros_like(z[..., 0])
    for _ in range(passes):
        for t in range(data.shape[-1]):
            u = z[..., t]
            error = d[:, t] - (g.conj() * u).sum(-1)
            # Include leakage in the numerator; a denominator floor alone
            # would not implement the diagonal-loading regularizer.
            g = g + step_size * (u * error.conj()[:, None] - delta * g) / (
                u.abs().square().sum(-1, keepdim=True) + delta + epsilon)
    weight = wq - (B @ g.unsqueeze(-1)).squeeze(-1)
    if not torch.isfinite(weight).all():
        raise FloatingPointError('Nonfinite GSC weights; check NLMS parameters.')
    return weight.to(X.dtype)

