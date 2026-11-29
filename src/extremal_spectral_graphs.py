"""Deterministic verification routines for extremal and spectral graph theory theorems.

Implements exact checks for:
  - Theorem 2.1: Turan's extremal graph theorem (exact integer t_r(n)) & Kovari-Sos-Turan C_4-free bound
  - Theorem 3.1: Wilf chromatic ceiling, general & regular Hoffman bounds, and Cvetkovic inertia bound
  - Theorem 4.1: Alon-Chung Expander Mixing Lemma, discrete Cheeger edge-expansion floor, and trace floor
  - Theorem 5.1: Kirchhoff Matrix-Tree theorem, Cayley/K_{a,b} formulas, and Grimmett AM-GM ceiling
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np


def turan_edge_count(n: int, r: int) -> int:
    """Exact Turan number t_r(n) = (1/2)*(n^2 - sum n_i^2) for K_{r+1}-free graphs on n vertices."""
    q, s = divmod(n, r)
    parts = [q + 1] * s + [q] * (r - s)
    return (n * n - sum(p * p for p in parts)) // 2


def turan_graph(n: int, r: int) -> np.ndarray:
    """Construct adjacency matrix of the complete r-partite Turan graph T(n, r)."""
    q, s = divmod(n, r)
    parts = [q + 1] * s + [q] * (r - s)
    part_id = []
    for idx, sz in enumerate(parts):
        part_id.extend([idx] * sz)
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            if part_id[i] != part_id[j]:
                A[i, j] = A[j, i] = 1.0
    return A


def kst_c4_upper_bound(n: int) -> float:
    """Kovari-Sos-Turan C_4-free upper bound (n/4)*(1 + sqrt(4n - 3))."""
    return 0.25 * n * (1.0 + math.sqrt(4.0 * n - 3.0))


def has_c4(A: np.ndarray) -> bool:
    """Exact check whether simple graph A contains a 4-cycle C_4."""
    A2 = A @ A
    np.fill_diagonal(A2, 0.0)
    return bool(np.any(A2 >= 2.0 - 1e-9))


def polarity_c4_free_graph(q: int) -> np.ndarray:
    """Erdos-Renyi-Brown polarity graph over GF(q) (q prime): C_4-free on n = q^2 + q + 1 vertices."""
    # Points of PG(2, q): canonical representatives (1, y, z), (0, 1, z), (0, 0, 1)
    pts: List[Tuple[int, int, int]] = []
    for y in range(q):
        for z in range(q):
            pts.append((1, y, z))
    for z in range(q):
        pts.append((0, 1, z))
    pts.append((0, 0, 1))
    n = len(pts)
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        x1, y1, z1 = pts[i]
        for j in range(i + 1, n):
            x2, y2, z2 = pts[j]
            if (x1 * x2 + y1 * y2 + z1 * z2) % q == 0:
                A[i, j] = A[j, i] = 1.0
    return A


def petersen_graph() -> np.ndarray:
    """Exact 10-vertex, 3-regular Petersen graph (Kneser graph KG(5, 2))."""
    pairs = list(combinations(range(5), 2))
    n = len(pairs)
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            if set(pairs[i]).isdisjoint(pairs[j]):
                A[i, j] = A[j, i] = 1.0
    return A


def paley_graph(p: int) -> np.ndarray:
    """Paley graph P(p) for prime p == 1 (mod 4): (p-1)/2-regular Ramanujan-type graph."""
    qr = {(x * x) % p for x in range(1, p)}
    A = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        for j in range(i + 1, p):
            if (i - j) % p in qr:
                A[i, j] = A[j, i] = 1.0
    return A


def cycle_graph(n: int) -> np.ndarray:
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        j = (i + 1) % n
        A[i, j] = A[j, i] = 1.0
    return A


def complete_graph(n: int) -> np.ndarray:
    A = np.ones((n, n), dtype=np.float64)
    np.fill_diagonal(A, 0.0)
    return A


def complete_bipartite_graph(a: int, b: int) -> np.ndarray:
    n = a + b
    A = np.zeros((n, n), dtype=np.float64)
    A[:a, a:] = 1.0
    A[a:, :a] = 1.0
    return A


def hypercube_graph(d: int) -> np.ndarray:
    n = 1 << d
    A = np.zeros((n, n), dtype=np.float64)
    for u in range(n):
        for bit in range(d):
            v = u ^ (1 << bit)
            A[u, v] = 1.0
    return A


def adjacency_spectrum(A: np.ndarray) -> np.ndarray:
    """Eigenvalues of symmetric adjacency matrix A sorted descending."""
    return np.sort(np.linalg.eigvalsh(A))[::-1]


def laplacian_matrix(A: np.ndarray) -> np.ndarray:
    return np.diag(np.sum(A, axis=1)) - A


def laplacian_spectrum(A: np.ndarray) -> np.ndarray:
    """Laplacian eigenvalues sorted ascending: 0 = mu_1 <= mu_2 <= ... <= mu_n."""
    return np.sort(np.linalg.eigvalsh(laplacian_matrix(A)))


def kirchhoff_spanning_trees(A: np.ndarray) -> Tuple[float, float]:
    """Return (spectral formula (1/n) prod_{i>=2} mu_i, cofactor det(L_0))."""
    n = A.shape[0]
    L = laplacian_matrix(A)
    eigs = np.sort(np.linalg.eigvalsh(L))
    spec_tau = float(np.prod(eigs[1:]) / n) if n >= 2 else 1.0
    cof_tau = float(np.linalg.det(L[:-1, :-1])) if n >= 2 else 1.0
    return spec_tau, cof_tau


def grimmett_tree_ceiling(n: int, m: int) -> float:
    """Universal AM-GM spanning-tree ceiling (1/n)*(2m/(n-1))^(n-1)."""
    return (1.0 / n) * ((2.0 * m / (n - 1.0)) ** (n - 1))


def exact_independence_number(A: np.ndarray) -> int:
    """Exact independence number alpha(G) by branch-and-bound for small graphs (n <= 20)."""
    n = A.shape[0]
    adj_mask = [0] * n
    for i in range(n):
        mask = 0
        for j in range(n):
            if A[i, j] > 0.5:
                mask |= 1 << j
        adj_mask[i] = mask

    best = 0

    def rec(candidates: int, cur_size: int) -> None:
        nonlocal best
        if cur_size + candidates.bit_count() <= best:
            return
        if candidates == 0:
            best = max(best, cur_size)
            return
        lsb = candidates & -candidates
        v = lsb.bit_length() - 1
        rest = candidates ^ lsb
        # Branch 1: include v
        rec(rest & ~adj_mask[v], cur_size + 1)
        # Branch 2: exclude v
        rec(rest, cur_size)

    rec((1 << n) - 1, 0)
    return best


def exact_chromatic_number(A: np.ndarray) -> int:
    """Exact chromatic number chi(G) by backtracking for small graphs (n <= 18)."""
    n = A.shape[0]
    if np.sum(A) == 0:
        return 1
    neighbors = [[j for j in range(n) if A[i, j] > 0.5] for i in range(n)]
    order = sorted(range(n), key=lambda v: -len(neighbors[v]))

    def can_color(k: int) -> bool:
        colors = [-1] * n

        def dfs(pos: int) -> bool:
            if pos == n:
                return True
            v = order[pos]
            used = {colors[u] for u in neighbors[v] if colors[u] != -1}
            for c in range(k):
                if c not in used:
                    colors[v] = c
                    if dfs(pos + 1):
                        return True
                    colors[v] = -1
            return False

        return dfs(0)

    for k in range(2, n + 1):
        if can_color(k):
            return k
    return n


def cvetkovic_inertia_bound(eigs: np.ndarray, tol: float = 1e-9) -> int:
    """Cvetkovic inertia upper bound min(n_0 + n_+, n_0 + n_-)."""
    n_pos = int(np.sum(eigs > tol))
    n_neg = int(np.sum(eigs < -tol))
    n_zero = len(eigs) - n_pos - n_neg
    return min(n_zero + n_pos, n_zero + n_neg)
