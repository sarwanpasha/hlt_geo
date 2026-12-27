"""fast_eigh.py -- analytic (closed-form) batched symmetric 3x3 eigendecomposition.

Drop-in replacement for torch.linalg.eigh on [..., 3, 3] symmetric matrices, implemented with
plain elementwise / matmul tensor ops (no cusolver), so it runs on arbitrarily large batches.

Eigenvalues: Smith's trigonometric solution of the characteristic cubic (computed in float64).
Eigenvectors: for each eigenvalue lambda, the cross product of the two rows of (A - lambda I)
with the largest norm (the rows of A - lambda I are orthogonal to its null space).
Degenerate cases (two or three equal eigenvalues) are handled explicitly:
  * triple root  -> identity basis
  * double root  -> the simple eigenvector is computed from the well-separated eigenvalue and the
                    repeated pair is completed to an orthonormal basis orthogonal to it.
Returned eigenvalues are ascending, eigenvectors are columns (same convention as torch.linalg.eigh).
The result is cast back to the input dtype.
"""
import math
import torch

_TWO_PI_3 = 2.0 * math.pi / 3.0


def eigvalsh3(A, compute_dtype=torch.float64):
    """Ascending eigenvalues of batched symmetric 3x3 matrices. A [...,3,3]."""
    dt = A.dtype
    A = A.to(compute_dtype)
    a00 = A[..., 0, 0]; a11 = A[..., 1, 1]; a22 = A[..., 2, 2]
    a01 = 0.5 * (A[..., 0, 1] + A[..., 1, 0])
    a02 = 0.5 * (A[..., 0, 2] + A[..., 2, 0])
    a12 = 0.5 * (A[..., 1, 2] + A[..., 2, 1])
    q = (a00 + a11 + a22) / 3.0
    p1 = a01 * a01 + a02 * a02 + a12 * a12
    p2 = (a00 - q) ** 2 + (a11 - q) ** 2 + (a22 - q) ** 2 + 2.0 * p1
    p = torch.sqrt(p2 / 6.0)
    diag_case = p1 <= 0
    ps = torch.where(p > 0, p, torch.ones_like(p))
    b00 = (a00 - q) / ps; b11 = (a11 - q) / ps; b22 = (a22 - q) / ps
    b01 = a01 / ps; b02 = a02 / ps; b12 = a12 / ps
    detB = (b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02))
    r = (detB / 2.0).clamp(-1.0, 1.0)
    phi = torch.acos(r) / 3.0
    e_hi = q + 2.0 * p * torch.cos(phi)
    e_lo = q + 2.0 * p * torch.cos(phi + _TWO_PI_3)
    e_mid = 3.0 * q - e_hi - e_lo
    ev = torch.stack([e_lo, e_mid, e_hi], dim=-1)
    if diag_case.any():
        dg, _ = torch.sort(torch.stack([a00, a11, a22], dim=-1), dim=-1)
        ev = torch.where(diag_case[..., None], dg, ev)
    return ev.to(dt)


def _cross(u, v):
    return torch.stack([
        u[..., 1] * v[..., 2] - u[..., 2] * v[..., 1],
        u[..., 2] * v[..., 0] - u[..., 0] * v[..., 2],
        u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]], dim=-1)


def _nullvec(M, scale):
    """Unit vector in the null space of batched symmetric M [...,3,3] that has a (near) 1-D null space.
    Uses the cross product of the two rows of M with the largest cross-product norm."""
    r0 = M[..., 0, :]; r1 = M[..., 1, :]; r2 = M[..., 2, :]
    c01 = _cross(r0, r1); c02 = _cross(r0, r2); c12 = _cross(r1, r2)
    n01 = (c01 * c01).sum(-1); n02 = (c02 * c02).sum(-1); n12 = (c12 * c12).sum(-1)
    best = c01
    bn = n01
    take02 = n02 > bn
    best = torch.where(take02[..., None], c02, best); bn = torch.where(take02, n02, bn)
    take12 = n12 > bn
    best = torch.where(take12[..., None], c12, best); bn = torch.where(take12, n12, bn)
    nrm = torch.sqrt(bn)
    ok = nrm > 1e-12 * scale * scale
    v = best / torch.where(ok, nrm, torch.ones_like(nrm))[..., None]
    # Fallback (should not trigger for a true 1-D null space): pick the axis least aligned with rows
    if (~ok).any():
        eye = torch.eye(3, dtype=M.dtype, device=M.device)
        # choose e_k minimising ||M e_k||
        colnorm = (M * M).sum(-2)  # [...,3]
        k = colnorm.argmin(-1)
        f = eye[k]
        # orthogonalise f against nothing; project: null vector ~ f - M (M f)/... use (adj) fallback: just normalise f
        f = f / torch.linalg.norm(f, dim=-1, keepdim=True)
        v = torch.where(ok[..., None], v, f)
    return v


def _complete_basis(v):
    """Given unit v [...,3], return two unit vectors orthogonal to v and each other."""
    # choose axis least aligned with v
    k = v.abs().argmin(-1)
    eye = torch.eye(3, dtype=v.dtype, device=v.device)
    a = eye[k]
    u = _cross(v, a)
    u = u / torch.linalg.norm(u, dim=-1, keepdim=True).clamp_min(1e-300)
    w = _cross(v, u)
    w = w / torch.linalg.norm(w, dim=-1, keepdim=True).clamp_min(1e-300)
    return u, w


def eigh3(A, compute_dtype=torch.float64, rel_gap=1e-6):
    """Analytic eigh for batched symmetric 3x3. Returns (eigvals [...,3] ascending, eigvecs [...,3,3] columns)."""
    dt = A.dtype
    A64 = A.to(compute_dtype)
    A64 = 0.5 * (A64 + A64.transpose(-1, -2))
    ev = eigvalsh3(A64, compute_dtype)
    l0 = ev[..., 0]; l1 = ev[..., 1]; l2 = ev[..., 2]
    eye = torch.eye(3, dtype=compute_dtype, device=A.device)
    scale = ev.abs().amax(-1).clamp_min(torch.finfo(compute_dtype).tiny)
    gap = rel_gap * scale
    d01 = l1 - l0
    d12 = l2 - l1
    triple = (l2 - l0) <= gap
    dbl_low = (~triple) & (d01 <= gap)          # l0 == l1 < l2 : simple eigenvalue l2
    dbl_high = (~triple) & (~dbl_low) & (d12 <= gap)  # l0 < l1 == l2 : simple eigenvalue l0
    distinct = ~(triple | dbl_low | dbl_high)

    def M(lam):
        return A64 - lam[..., None, None] * eye

    # distinct case: one null vector per eigenvalue
    v0 = _nullvec(M(l0), scale)
    v1 = _nullvec(M(l1), scale)
    v2 = _nullvec(M(l2), scale)
    # make v1 orthogonal to v0 and v2 (reduces rounding error), renormalise
    v1o = v1 - (v1 * v0).sum(-1, keepdim=True) * v0 - (v1 * v2).sum(-1, keepdim=True) * v2
    n1 = torch.linalg.norm(v1o, dim=-1, keepdim=True)
    v1 = torch.where(n1 > 0.5, v1o / n1.clamp_min(1e-300), v1)
    # recompute v2 as v0 x v1 to guarantee orthonormality (sign free)
    v2c = _cross(v0, v1)
    v2 = v2c / torch.linalg.norm(v2c, dim=-1, keepdim=True).clamp_min(1e-300)

    # double root, low pair repeated: simple vector = v2 (largest eigenvalue)
    vs = _nullvec(M(l2), scale)
    ua, wa = _complete_basis(vs)
    # double root, high pair repeated: simple vector = v0 (smallest eigenvalue)
    vs2 = _nullvec(M(l0), scale)
    ub, wb = _complete_basis(vs2)

    V0 = torch.where(dbl_low[..., None], ua, v0)
    V0 = torch.where(dbl_high[..., None], vs2, V0)
    V0 = torch.where(triple[..., None], eye[0].expand_as(V0), V0)
    V1 = torch.where(dbl_low[..., None], wa, v1)
    V1 = torch.where(dbl_high[..., None], ub, V1)
    V1 = torch.where(triple[..., None], eye[1].expand_as(V1), V1)
    V2 = torch.where(dbl_low[..., None], vs, v2)
    V2 = torch.where(dbl_high[..., None], wb, V2)
    V2 = torch.where(triple[..., None], eye[2].expand_as(V2), V2)
    V = torch.stack([V0, V1, V2], dim=-1)
    return ev.to(dt), V.to(dt)
