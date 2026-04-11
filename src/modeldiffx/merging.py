"""Centered Kernel Alignment (CKA) and SLERP weight interpolation.

Provides two mathematically non-trivial algorithms for comparing and
merging neural network representations/weights:

1. **CKA (Centered Kernel Alignment)**: Measures similarity between
   two sets of representations by computing the alignment of their
   Gram matrices after centering.  Introduced by Kornblith et al.
   (2019) — this is the standard metric for comparing NN layers.

   Given n examples and representations X ∈ R^{n×p} and Y ∈ R^{n×q}:
     CKA(X,Y) = HSIC(X,Y) / sqrt(HSIC(X,X) · HSIC(Y,Y))
   where HSIC uses a linear kernel: K = X X^T, L = Y Y^T.

2. **SLERP (Spherical Linear Interpolation)**: Interpolate between
   two weight vectors on the unit hypersphere.  Used in model merging
   (e.g., merging fine-tuned models).

   slerp(w1, w2, t) = sin((1-t)θ)/sin(θ) · w1 + sin(tθ)/sin(θ) · w2
   where θ = arccos(w1·w2 / ||w1||·||w2||)

3. **TIES merging**: Trim, Elect Sign, and Merge — the TIES-Merging
   algorithm from Yadav et al. (2023).  Trims small-magnitude
   task vectors, resolves sign conflicts by majority vote, then
   averages the magnitudes.

All pure Python, no NumPy/PyTorch required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Optional


# ══════════════════════════════════════════════════════════════════════════════
#  Linear Algebra Primitives (pure Python)
# ══════════════════════════════════════════════════════════════════════════════

def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(ai * bi for ai, bi in zip(a, b))


def _norm(a: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def _scale(a: Sequence[float], s: float) -> list[float]:
    return [x * s for x in a]


def _add(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [ai + bi for ai, bi in zip(a, b)]


def _sub(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [ai - bi for ai, bi in zip(a, b)]


def _matmul_gram(X: list[list[float]]) -> list[list[float]]:
    """Compute Gram matrix K = X @ X^T for a row-major matrix."""
    n = len(X)
    K: list[list[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            val = _dot(X[i], X[j])
            K[i][j] = val
            K[j][i] = val
    return K


def _center_gram(K: list[list[float]]) -> list[list[float]]:
    """Center a Gram matrix: H K H where H = I - 1/n · 11^T."""
    n = len(K)
    if n == 0:
        return K

    # Row means
    row_means = [sum(K[i]) / n for i in range(n)]
    grand_mean = sum(row_means) / n

    centered: list[list[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            centered[i][j] = (
                K[i][j] - row_means[i] - row_means[j] + grand_mean
            )
    return centered


def _frobenius_inner(A: list[list[float]], B: list[list[float]]) -> float:
    """Frobenius inner product: trace(A^T @ B) = Σ A_ij * B_ij."""
    total = 0.0
    for i in range(len(A)):
        for j in range(len(A[0])):
            total += A[i][j] * B[i][j]
    return total


# ══════════════════════════════════════════════════════════════════════════════
#  CKA (Centered Kernel Alignment)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CKAResult:
    """Result of CKA similarity computation."""

    cka: float              # CKA similarity ∈ [0, 1]
    hsic_xy: float          # HSIC(X, Y)
    hsic_xx: float          # HSIC(X, X)
    hsic_yy: float          # HSIC(Y, Y)
    n_samples: int
    x_dim: int
    y_dim: int


def compute_cka(
    X: list[list[float]],
    Y: list[list[float]],
) -> CKAResult:
    """Compute linear CKA between two sets of representations.

    Parameters
    ----------
    X:
        First representation matrix, shape (n_samples, p_features).
    Y:
        Second representation matrix, shape (n_samples, q_features).
        Must have the same number of rows (samples) as X.

    Returns
    -------
    CKAResult
        CKA similarity and HSIC components.

    Notes
    -----
    Linear CKA is invariant to orthogonal transformations and isotropic
    scaling, making it suitable for comparing representations across
    different layers or models regardless of dimensionality.
    """
    n = len(X)
    if n != len(Y):
        raise ValueError("X and Y must have the same number of samples")
    if n < 2:
        return CKAResult(cka=0.0, hsic_xy=0.0, hsic_xx=0.0, hsic_yy=0.0,
                         n_samples=n, x_dim=0, y_dim=0)

    x_dim = len(X[0]) if X else 0
    y_dim = len(Y[0]) if Y else 0

    # Gram matrices
    K = _matmul_gram(X)
    L = _matmul_gram(Y)

    # Center Gram matrices
    Kc = _center_gram(K)
    Lc = _center_gram(L)

    # HSIC = 1/(n-1)^2 · trace(Kc @ Lc)
    # But for CKA we only need the ratios, so the scaling cancels.
    hsic_xy = _frobenius_inner(Kc, Lc)
    hsic_xx = _frobenius_inner(Kc, Kc)
    hsic_yy = _frobenius_inner(Lc, Lc)

    denom = math.sqrt(hsic_xx * hsic_yy)
    cka = hsic_xy / denom if denom > 1e-15 else 0.0

    return CKAResult(
        cka=round(max(0.0, min(1.0, cka)), 6),
        hsic_xy=round(hsic_xy, 6),
        hsic_xx=round(hsic_xx, 6),
        hsic_yy=round(hsic_yy, 6),
        n_samples=n,
        x_dim=x_dim,
        y_dim=y_dim,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  SLERP (Spherical Linear Interpolation)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class SLERPResult:
    """Result of SLERP interpolation."""

    weights: list[float]
    t: float
    theta: float  # angle between original vectors (radians)
    cosine_sim: float


def slerp(
    w1: Sequence[float],
    w2: Sequence[float],
    t: float,
) -> SLERPResult:
    """Spherical linear interpolation between two weight vectors.

    Parameters
    ----------
    w1, w2:
        Weight vectors (same length).
    t:
        Interpolation parameter ∈ [0, 1].  t=0 → w1, t=1 → w2.

    Returns
    -------
    SLERPResult
        Interpolated weights and geometry.

    Notes
    -----
    SLERP interpolates on the unit hypersphere, preserving the norm
    of the interpolated vector (unlike linear interpolation which
    produces vectors with smaller norms near t=0.5).

    When the angle is very small (< 1e-6 rad), falls back to linear
    interpolation to avoid numerical issues.
    """
    if len(w1) != len(w2):
        raise ValueError("w1 and w2 must have the same length")

    n1 = _norm(w1)
    n2 = _norm(w2)

    if n1 < 1e-15 or n2 < 1e-15:
        # Degenerate: lerp
        result = _add(_scale(w1, 1 - t), _scale(w2, t))
        return SLERPResult(weights=result, t=t, theta=0.0, cosine_sim=0.0)

    # Normalise
    u1 = _scale(w1, 1.0 / n1)
    u2 = _scale(w2, 1.0 / n2)

    # Cosine similarity
    cos_sim = _dot(u1, u2)
    cos_sim = max(-1.0, min(1.0, cos_sim))  # clamp for numerical safety

    theta = math.acos(cos_sim)

    if theta < 1e-6:
        # Vectors nearly parallel — use lerp
        result = _add(_scale(w1, 1 - t), _scale(w2, t))
        return SLERPResult(
            weights=result, t=t, theta=theta, cosine_sim=cos_sim,
        )

    sin_theta = math.sin(theta)
    a = math.sin((1 - t) * theta) / sin_theta
    b = math.sin(t * theta) / sin_theta

    # Interpolate on the sphere, then rescale to maintain mean norm
    interp_norm = (1 - t) * n1 + t * n2
    raw = _add(_scale(u1, a), _scale(u2, b))
    result = _scale(raw, interp_norm)

    return SLERPResult(
        weights=result,
        t=t,
        theta=round(theta, 6),
        cosine_sim=round(cos_sim, 6),
    )


# ══════════════════════════════════════════════════════════════════════════════
#  TIES Merging (Trim, Elect Sign, Merge)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TIESResult:
    """Result of TIES merging."""

    merged: list[float]
    n_models: int
    trim_fraction: float
    n_trimmed: int          # total values trimmed across all models
    n_sign_conflicts: int   # positions with conflicting signs


def ties_merge(
    base: Sequence[float],
    task_vectors: list[list[float]],
    trim_fraction: float = 0.2,
    scaling: float = 1.0,
) -> TIESResult:
    """TIES-Merging: Trim, Elect Sign, Disjoint Merge.

    Parameters
    ----------
    base:
        Base model weights (pre-trained, before fine-tuning).
    task_vectors:
        List of task vectors.  Each task vector is
        (fine_tuned_weights - base_weights) for a different fine-tuned
        model.  All must have the same length as *base*.
    trim_fraction:
        Fraction of smallest-magnitude values to zero out per task
        vector (default 20%).
    scaling:
        Scaling factor for the merged task vector (default 1.0).

    Returns
    -------
    TIESResult
        Merged weights = base + scaling * merged_task_vector.
    """
    n_models = len(task_vectors)
    if n_models == 0:
        return TIESResult(
            merged=list(base), n_models=0, trim_fraction=trim_fraction,
            n_trimmed=0, n_sign_conflicts=0,
        )

    d = len(base)
    total_trimmed = 0

    # Step 1: Trim — zero out small-magnitude values
    trimmed: list[list[float]] = []
    for tv in task_vectors:
        magnitudes = [(abs(v), i) for i, v in enumerate(tv)]
        magnitudes.sort()
        k = int(trim_fraction * d)
        trim_indices = {idx for _, idx in magnitudes[:k]}
        total_trimmed += k

        trimmed_tv = [
            0.0 if i in trim_indices else tv[i]
            for i in range(d)
        ]
        trimmed.append(trimmed_tv)

    # Step 2: Elect Sign — for each position, the majority sign wins
    sign_conflicts = 0
    elected_signs: list[int] = []
    for j in range(d):
        pos_count = sum(1 for tv in trimmed if tv[j] > 0)
        neg_count = sum(1 for tv in trimmed if tv[j] < 0)
        if pos_count > 0 and neg_count > 0:
            sign_conflicts += 1
        if pos_count >= neg_count:
            elected_signs.append(1)
        else:
            elected_signs.append(-1)

    # Step 3: Disjoint Merge — average values that agree with elected sign
    merged_task: list[float] = []
    for j in range(d):
        values = [
            tv[j]
            for tv in trimmed
            if (tv[j] > 0 and elected_signs[j] == 1)
            or (tv[j] < 0 and elected_signs[j] == -1)
        ]
        if values:
            merged_task.append(sum(values) / len(values))
        else:
            merged_task.append(0.0)

    # Final: merged weights = base + scaling * merged_task_vector
    merged = [b + scaling * m for b, m in zip(base, merged_task)]

    return TIESResult(
        merged=merged,
        n_models=n_models,
        trim_fraction=trim_fraction,
        n_trimmed=total_trimmed,
        n_sign_conflicts=sign_conflicts,
    )
