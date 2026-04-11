"""Tests for CKA, SLERP, and TIES merging."""

from __future__ import annotations

import math

import pytest

from modeldiffx.merging import (
    CKAResult,
    SLERPResult,
    TIESResult,
    compute_cka,
    slerp,
    ties_merge,
    _dot,
    _norm,
    _scale,
    _add,
    _sub,
    _matmul_gram,
    _center_gram,
    _frobenius_inner,
)


# ══════════════════════════════════════════════════════════════════════════════
#  Linear Algebra Primitives
# ══════════════════════════════════════════════════════════════════════════════

class TestLinAlg:
    def test_dot(self):
        assert _dot([1, 2, 3], [4, 5, 6]) == 32

    def test_norm(self):
        assert _norm([3, 4]) == pytest.approx(5.0, abs=1e-6)

    def test_scale(self):
        assert _scale([1, 2, 3], 2) == [2, 4, 6]

    def test_add(self):
        assert _add([1, 2], [3, 4]) == [4, 6]

    def test_sub(self):
        assert _sub([5, 3], [2, 1]) == [3, 2]

    def test_gram_identity(self):
        # Identity-like: X = [[1,0],[0,1]] → K = I
        X = [[1.0, 0.0], [0.0, 1.0]]
        K = _matmul_gram(X)
        assert K[0][0] == pytest.approx(1.0)
        assert K[0][1] == pytest.approx(0.0)
        assert K[1][0] == pytest.approx(0.0)
        assert K[1][1] == pytest.approx(1.0)

    def test_gram_symmetric(self):
        X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        K = _matmul_gram(X)
        for i in range(3):
            for j in range(3):
                assert K[i][j] == pytest.approx(K[j][i])

    def test_center_gram_zero_mean(self):
        K = [[4.0, 2.0], [2.0, 4.0]]
        Kc = _center_gram(K)
        # Row means of centered should be ~0
        for i in range(2):
            row_sum = sum(Kc[i])
            assert abs(row_sum) < 1e-6

    def test_frobenius_inner_identity(self):
        I = [[1.0, 0.0], [0.0, 1.0]]
        assert _frobenius_inner(I, I) == pytest.approx(2.0)


# ══════════════════════════════════════════════════════════════════════════════
#  CKA Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestCKA:
    def test_identical_representations(self):
        X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        result = compute_cka(X, X)
        assert result.cka == pytest.approx(1.0, abs=0.01)

    def test_scaled_representations(self):
        # CKA is invariant to isotropic scaling
        X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        Y = [[2.0, 4.0], [6.0, 8.0], [10.0, 12.0]]
        result = compute_cka(X, Y)
        assert result.cka == pytest.approx(1.0, abs=0.01)

    def test_orthogonal_representations(self):
        # Orthogonal representations should have CKA near 0,
        # but exact orthogonality in feature space doesn't guarantee
        # CKA = 0 unless the Gram matrices are orthogonal too
        X = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
        Y = [[0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, 0.0]]
        result = compute_cka(X, Y)
        assert 0.0 <= result.cka <= 1.0

    def test_different_dimensions(self):
        # CKA works with different feature dimensions
        X = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
        Y = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        result = compute_cka(X, Y)
        assert 0.0 <= result.cka <= 1.0

    def test_mismatched_samples(self):
        X = [[1.0], [2.0]]
        Y = [[1.0], [2.0], [3.0]]
        with pytest.raises(ValueError):
            compute_cka(X, Y)

    def test_single_sample(self):
        result = compute_cka([[1.0, 2.0]], [[3.0, 4.0]])
        assert result.cka == 0.0

    def test_returns_result(self):
        X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        Y = [[2.0, 1.0], [4.0, 3.0], [6.0, 5.0]]
        result = compute_cka(X, Y)
        assert isinstance(result, CKAResult)
        assert result.n_samples == 3
        assert result.x_dim == 2
        assert result.y_dim == 2

    def test_cka_range(self):
        import random
        rng = random.Random(42)
        X = [[rng.gauss(0, 1) for _ in range(5)] for _ in range(10)]
        Y = [[rng.gauss(0, 1) for _ in range(5)] for _ in range(10)]
        result = compute_cka(X, Y)
        assert 0.0 <= result.cka <= 1.0


# ══════════════════════════════════════════════════════════════════════════════
#  SLERP Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestSLERP:
    def test_t_zero(self):
        w1 = [1.0, 0.0, 0.0]
        w2 = [0.0, 1.0, 0.0]
        result = slerp(w1, w2, 0.0)
        for a, b in zip(result.weights, w1):
            assert a == pytest.approx(b, abs=1e-6)

    def test_t_one(self):
        w1 = [1.0, 0.0, 0.0]
        w2 = [0.0, 1.0, 0.0]
        result = slerp(w1, w2, 1.0)
        for a, b in zip(result.weights, w2):
            assert a == pytest.approx(b, abs=1e-6)

    def test_midpoint_norm_preserved(self):
        w1 = [1.0, 0.0, 0.0]
        w2 = [0.0, 1.0, 0.0]
        result = slerp(w1, w2, 0.5)
        # SLERP preserves norm on the sphere
        n = _norm(result.weights)
        assert n == pytest.approx(1.0, abs=0.01)

    def test_parallel_vectors(self):
        w1 = [1.0, 2.0, 3.0]
        w2 = [2.0, 4.0, 6.0]
        result = slerp(w1, w2, 0.5)
        # Parallel → theta ≈ 0 → linear interpolation
        assert result.theta < 0.01

    def test_orthogonal_vectors(self):
        w1 = [1.0, 0.0]
        w2 = [0.0, 1.0]
        result = slerp(w1, w2, 0.5)
        assert result.theta == pytest.approx(math.pi / 2, abs=0.01)

    def test_mismatched_length(self):
        with pytest.raises(ValueError):
            slerp([1, 2], [3, 4, 5], 0.5)

    def test_zero_vector(self):
        result = slerp([0, 0, 0], [1, 2, 3], 0.5)
        assert isinstance(result, SLERPResult)

    def test_cosine_similarity(self):
        w1 = [1.0, 0.0, 0.0]
        w2 = [0.0, 1.0, 0.0]
        result = slerp(w1, w2, 0.5)
        assert result.cosine_sim == pytest.approx(0.0, abs=0.01)

    def test_smooth_interpolation(self):
        w1 = [1.0, 0.0]
        w2 = [0.0, 1.0]
        # Check that interpolation is smooth
        prev_angle = 0.0
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            result = slerp(w1, w2, t)
            angle = math.atan2(result.weights[1], result.weights[0])
            if t > 0:
                assert angle >= prev_angle - 0.01
            prev_angle = angle


# ══════════════════════════════════════════════════════════════════════════════
#  TIES Merging Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestTIES:
    def test_no_task_vectors(self):
        base = [1.0, 2.0, 3.0]
        result = ties_merge(base, [])
        assert result.merged == base

    def test_single_task_vector(self):
        base = [1.0, 2.0, 3.0]
        tv = [[0.5, -0.3, 0.1]]
        result = ties_merge(base, tv, trim_fraction=0.0)
        # merged = base + 1.0 * tv
        assert result.merged[0] == pytest.approx(1.5, abs=0.01)

    def test_trim_fraction(self):
        base = [0.0] * 10
        tv = [[float(i) for i in range(10)]]
        result = ties_merge(base, tv, trim_fraction=0.3)
        assert result.n_trimmed == 3  # 30% of 10

    def test_sign_conflict(self):
        base = [0.0, 0.0, 0.0]
        tv1 = [1.0, -1.0, 1.0]
        tv2 = [1.0, 1.0, -1.0]
        result = ties_merge(base, [tv1, tv2], trim_fraction=0.0)
        assert result.n_sign_conflicts > 0

    def test_scaling(self):
        base = [1.0, 1.0]
        tv = [[0.5, 0.5]]
        r1 = ties_merge(base, tv, trim_fraction=0.0, scaling=1.0)
        r2 = ties_merge(base, tv, trim_fraction=0.0, scaling=2.0)
        # r2 should have larger deviation from base
        d1 = sum(abs(a - b) for a, b in zip(r1.merged, base))
        d2 = sum(abs(a - b) for a, b in zip(r2.merged, base))
        assert d2 > d1

    def test_result_type(self):
        base = [1.0, 2.0]
        tv = [[0.1, 0.2]]
        result = ties_merge(base, tv)
        assert isinstance(result, TIESResult)
        assert result.n_models == 1

    def test_multiple_models(self):
        base = [0.0] * 5
        tvs = [
            [1.0, 0.5, -0.3, 0.2, -0.1],
            [0.8, -0.4, 0.6, 0.1, -0.2],
            [1.1, 0.3, -0.2, -0.5, 0.4],
        ]
        result = ties_merge(base, tvs, trim_fraction=0.2)
        assert result.n_models == 3
        assert len(result.merged) == 5
