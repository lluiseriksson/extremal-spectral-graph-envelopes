"""Deterministic pytest verification suite for Track AK (Theorems 2.1, 3.1, 4.1, and 5.1)."""

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np

from src.extremal_spectral_graphs import (
    turan_edge_count,
    turan_graph,
    kst_c4_upper_bound,
    has_c4,
    polarity_c4_free_graph,
    petersen_graph,
    paley_graph,
    cycle_graph,
    complete_graph,
    complete_bipartite_graph,
    hypercube_graph,
    adjacency_spectrum,
    kirchhoff_spanning_trees,
    grimmett_tree_ceiling,
    exact_independence_number,
    exact_chromatic_number,
    cvetkovic_inertia_bound,
)


def test_theorem_2_1_turan_and_kst_c4():
    for n in range(1, 16):
        for r in range(1, min(n, 6) + 1):
            A = turan_graph(n, r)
            m = int(round(np.sum(A) / 2.0))
            assert m == turan_edge_count(n, r)
            assert m <= (1.0 - 1.0 / r) * (n * n) / 2.0 + 1e-12

    # C_4-free polarity graphs PG(2, q) for primes q = 2, 3, 5, 7, 11
    for q in [2, 3, 5, 7, 11]:
        A = polarity_c4_free_graph(q)
        n = A.shape[0]
        assert n == q * q + q + 1
        assert not has_c4(A)
        m = int(round(np.sum(A) / 2.0))
        assert m <= kst_c4_upper_bound(n) + 1e-12

    # Exact K_3 equality in KST bound: n=3, m=3, bound = 3.0
    A3 = complete_graph(3)
    assert not has_c4(A3)
    assert abs(3.0 - kst_c4_upper_bound(3)) < 1e-13


def test_theorem_3_1_wilf_hoffman_cvetkovic():
    graphs = [
        ("K5", complete_graph(5)),
        ("C5", cycle_graph(5)),
        ("C7", cycle_graph(7)),
        ("Petersen", petersen_graph()),
        ("Paley13", paley_graph(13)),
        ("Q3", hypercube_graph(3)),
        ("T(10,3)", turan_graph(10, 3)),
        ("K_{3,5}", complete_bipartite_graph(3, 5)),
    ]
    for name, A in graphs:
        n = A.shape[0]
        eigs = adjacency_spectrum(A)
        lam1, lamn = float(eigs[0]), float(eigs[-1])
        degs = np.sum(A, axis=1)
        assert float(np.mean(degs)) <= lam1 + 1e-11
        assert lam1 <= float(np.max(degs)) + 1e-11
        alpha = exact_independence_number(A)
        chi = exact_chromatic_number(A)
        assert chi <= 1 + math.floor(lam1 + 1e-11)
        assert chi >= 1.0 + lam1 / (-lamn) - 1e-11
        assert alpha <= cvetkovic_inertia_bound(eigs)
        if np.allclose(degs, degs[0]):
            d = float(degs[0])
            assert alpha <= (n * (-lamn)) / (d - lamn) + 1e-11

    # Check exact Hoffman ratio equality on Petersen (n=10, d=3, lam_n=-2 -> alpha=4)
    Ap = petersen_graph()
    assert exact_independence_number(Ap) == 4
    # Check exact Wilf equality on K5 and C5
    assert exact_chromatic_number(complete_graph(5)) == 5
    assert exact_chromatic_number(cycle_graph(5)) == 3


def test_theorem_4_1_expander_mixing_cheeger_trace():
    rng = np.random.default_rng(20261129)
    reg_graphs = [
        complete_graph(8),
        petersen_graph(),
        paley_graph(13),
        paley_graph(17),
        hypercube_graph(4),
        cycle_graph(12),
    ]
    for A in reg_graphs:
        n = A.shape[0]
        d = int(round(float(np.sum(A[0]))))
        eigs = adjacency_spectrum(A)
        lam2 = float(eigs[1])
        lam = float(max(abs(eigs[1]), abs(eigs[-1])))
        # Trace second-eigenvalue floor
        assert lam * lam >= d * (n - d) / (n - 1.0) - 1e-11
        # Expander mixing & Cheeger edge-expansion on 25 random subsets
        for _ in range(25):
            kS = int(rng.integers(1, n))
            kT = int(rng.integers(1, n))
            S = rng.choice(n, size=kS, replace=False)
            T = rng.choice(n, size=kT, replace=False)
            eST = float(np.sum(A[np.ix_(S, T)]))
            lhs = abs(eST - (d / n) * kS * kT)
            rhs = lam * math.sqrt(kS * kT * (1.0 - kS / n) * (1.0 - kT / n))
            assert lhs <= rhs + 1e-10
            comp = np.setdiff1d(np.arange(n), S)
            cut = float(np.sum(A[np.ix_(S, comp)]))
            assert cut >= (d - lam2) * (kS * (n - kS) / n) - 1e-10


def test_theorem_5_1_kirchhoff_cayley_bipartite_grimmett():
    # Cayley's formula K_n
    for n in range(2, 10):
        A = complete_graph(n)
        spec_tau, cof_tau = kirchhoff_spanning_trees(A)
        exact = float(n ** (n - 2))
        assert abs(spec_tau - exact) / exact < 1e-11
        assert abs(cof_tau - exact) / exact < 1e-11
        m = n * (n - 1) // 2
        assert abs(spec_tau - grimmett_tree_ceiling(n, m)) / exact < 1e-11

    # Complete bipartite K_{a,b}
    for a in range(1, 6):
        for b in range(1, 6):
            A = complete_bipartite_graph(a, b)
            spec_tau, cof_tau = kirchhoff_spanning_trees(A)
            exact = float((a ** (b - 1)) * (b ** (a - 1)))
            assert abs(spec_tau - exact) / exact < 1e-11
            assert abs(cof_tau - exact) / exact < 1e-11
            assert spec_tau <= grimmett_tree_ceiling(a + b, a * b) + 1e-9

    # Petersen graph has exactly 2000 spanning trees
    spec_p, cof_p = kirchhoff_spanning_trees(petersen_graph())
    assert abs(spec_p - 2000.0) < 1e-9
    assert abs(cof_p - 2000.0) < 1e-9
    assert spec_p < grimmett_tree_ceiling(10, 15)
