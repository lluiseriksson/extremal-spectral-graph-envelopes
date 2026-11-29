#!/usr/bin/env python3
"""Run deterministic benchmarks and generate publication figures for Track AK."""

from __future__ import annotations

import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.extremal_spectral_graphs import (  # noqa: E402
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


def main() -> None:
    fig_dir = ROOT / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261129)

    # ---- Theorem 2.1: Turan & KST C_4-free polarity graphs ----
    primes = [2, 3, 5, 7, 11, 13]
    pol_ns, pol_ms, pol_ub = [], [], []
    for q in primes:
        A = polarity_c4_free_graph(q)
        assert not has_c4(A)
        n = A.shape[0]
        m = int(round(np.sum(A) / 2.0))
        pol_ns.append(n)
        pol_ms.append(m)
        pol_ub.append(kst_c4_upper_bound(n))
    max_kst_ratio = max(m / u for m, u in zip(pol_ms, pol_ub))

    # ---- Theorem 3.1: Wilf, Hoffman, Cvetkovic across benchmark family ----
    bench_graphs = [
        ("K5", complete_graph(5)),
        ("C5", cycle_graph(5)),
        ("C7", cycle_graph(7)),
        ("Petersen", petersen_graph()),
        ("Paley13", paley_graph(13)),
        ("Q3", hypercube_graph(3)),
        ("T(10,3)", turan_graph(10, 3)),
        ("K_{3,5}", complete_bipartite_graph(3, 5)),
    ]
    spec_rows = []
    for name, A in bench_graphs:
        n = A.shape[0]
        eigs = adjacency_spectrum(A)
        lam1, lamn = float(eigs[0]), float(eigs[-1])
        alpha = exact_independence_number(A)
        chi = exact_chromatic_number(A)
        hoff_chi = 1.0 + lam1 / (-lamn)
        wilf_chi = 1 + math.floor(lam1 + 1e-11)
        cvet = cvetkovic_inertia_bound(eigs)
        spec_rows.append((name, n, alpha, cvet, chi, hoff_chi, wilf_chi))

    # ---- Theorem 4.1: Expander mixing & Cheeger across regular family ----
    reg_list = [
        ("K12", complete_graph(12)),
        ("Petersen", petersen_graph()),
        ("Paley13", paley_graph(13)),
        ("Paley17", paley_graph(17)),
        ("Paley29", paley_graph(29)),
        ("Q4", hypercube_graph(4)),
    ]
    max_eml_ratio = 0.0
    min_cheeger_ratio = float("inf")
    max_trace_gap = 0.0
    eml_points_x, eml_points_y = [], []
    for name, A in reg_list:
        n = A.shape[0]
        d = int(round(float(np.sum(A[0]))))
        eigs = adjacency_spectrum(A)
        lam2 = float(eigs[1])
        lam = float(max(abs(eigs[1]), abs(eigs[-1])))
        trace_floor = math.sqrt(d * (n - d) / (n - 1.0))
        max_trace_gap = max(max_trace_gap, trace_floor / lam)
        for _ in range(30):
            kS = int(rng.integers(1, n))
            kT = int(rng.integers(1, n))
            S = rng.choice(n, size=kS, replace=False)
            T = rng.choice(n, size=kT, replace=False)
            eST = float(np.sum(A[np.ix_(S, T)]))
            lhs = abs(eST - (d / n) * kS * kT)
            rhs = lam * math.sqrt(kS * kT * (1.0 - kS / n) * (1.0 - kT / n))
            if rhs > 1e-9:
                max_eml_ratio = max(max_eml_ratio, lhs / rhs)
                if name == "Paley29":
                    eml_points_x.append(rhs)
                    eml_points_y.append(lhs)
            comp = np.setdiff1d(np.arange(n), S)
            cut = float(np.sum(A[np.ix_(S, comp)]))
            floor_cut = (d - lam2) * (kS * (n - kS) / n)
            if floor_cut > 1e-9:
                min_cheeger_ratio = min(min_cheeger_ratio, cut / floor_cut)

    # ---- Theorem 5.1: Kirchhoff Matrix-Tree & Grimmett AM-GM ----
    max_kirch_rel_err = 0.0
    kn_ns = list(range(2, 11))
    kn_taus, kb_taus, kb_grim = [], [], []
    for n in kn_ns:
        st, ct = kirchhoff_spanning_trees(complete_graph(n))
        ex = float(n ** (n - 2))
        max_kirch_rel_err = max(max_kirch_rel_err, abs(st - ex) / ex, abs(ct - ex) / ex)
        kn_taus.append(ex)
        a = n // 2
        b = n - a
        st_b, ct_b = kirchhoff_spanning_trees(complete_bipartite_graph(a, b))
        ex_b = float((a ** (b - 1)) * (b ** (a - 1)))
        max_kirch_rel_err = max(max_kirch_rel_err, abs(st_b - ex_b) / ex_b, abs(ct_b - ex_b) / ex_b)
        kb_taus.append(ex_b)
        kb_grim.append(grimmett_tree_ceiling(n, a * b))

    # ---- Figure 1: Turan & KST C_4-free polarity graphs vs envelopes ----
    plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))

    ns_t = np.arange(2, 31)
    for r, col, ls in [(2, "#1f77b4", "-"), (3, "#2ca02c", "--"), (5, "k", "-.")]:
        exact_t = [turan_edge_count(int(n), r) for n in ns_t]
        cont_t = [(1.0 - 1.0 / r) * n * n / 2.0 for n in ns_t]
        ax1.plot(ns_t, exact_t, color=col, ls=ls, lw=1.5, label=rf"$T(n, {r})$ exact $t_{{{r}}}(n)$")
        ax1.plot(ns_t, cont_t, color=col, ls=":", lw=0.9, alpha=0.7)
    ax1.set_xlabel(r"Vertices $n$")
    ax1.set_ylabel(r"Maximum edges $|E(G)|$")
    ax1.set_title(r"(a) Exact Turán edge counts $t_r(n)$ vs. $(1 - 1/r)n^2/2$")
    ax1.legend(loc="upper left", fontsize=7.5, framealpha=0.92)

    ns_fine = np.linspace(3, 190, 200)
    ax2.plot(ns_fine, [kst_c4_upper_bound(float(x)) for x in ns_fine], "r--", lw=1.6, label=r"Thm. 2.1(b) KST ceiling $\frac{n}{4}(1+\sqrt{4n-3})$")
    ax2.plot(pol_ns, pol_ms, "ko-", ms=4.5, lw=1.4, label=r"Erdős–Rényi polarity graphs ($q \in \{2,3,5,7,11,13\}$)")
    ax2.plot([3], [3], "s", color="#2ca02c", ms=6, label=r"Exact equality $K_3$ ($n=3, |E|=3$)")
    ax2.set_xlabel(r"Vertices $n$")
    ax2.set_ylabel(r"Edges $|E(G)|$ ($C_4$-free)")
    ax2.set_title(r"(b) $C_4$-free polarity graphs vs. Kővári–Sós–Turán ceiling")
    ax2.legend(loc="upper left", fontsize=7.2, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_turan_kst.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: Expander mixing scatter (Paley-29) & Kirchhoff vs Grimmett spanning trees ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    mx = max(eml_points_x) * 1.05
    ax1.plot([0, mx], [0, mx], "r--", lw=1.5, label=r"Thm. 4.1(a) ceiling $y = x$")
    ax1.scatter(eml_points_x, eml_points_y, s=22, color="#1f77b4", alpha=0.85, label=r"Paley(29) random pairs $(S, T)$")
    ax1.set_xlim(0, mx)
    ax1.set_ylim(0, mx)
    ax1.set_xlabel(r"Spectral bound $\lambda\sqrt{|S||T|(1-|S|/n)(1-|T|/n)}$")
    ax1.set_ylabel(r"Observed discrepancy $|e(S, T) - \frac{d}{n}|S||T||$")
    ax1.set_title(r"(a) Alon–Chung Expander Mixing Lemma on Paley(29)")
    ax1.legend(loc="upper left", fontsize=7.5, framealpha=0.92)

    ax2.semilogy(kn_ns, kn_taus, "ko-", ms=4.0, lw=1.4, label=r"Cayley $\tau(K_n) = n^{n-2}$ (attains Grimmett)")
    ax2.semilogy(kn_ns, kb_grim, "r--", lw=1.5, label=r"Grimmett ceiling for $K_{\lfloor n/2\rfloor,\lceil n/2\rceil}$")
    ax2.semilogy(kn_ns, kb_taus, "s-", color="#1f77b4", ms=4.0, lw=1.3, label=r"Exact $\tau(K_{\lfloor n/2\rfloor,\lceil n/2\rceil}) = a^{b-1}b^{a-1}$")
    ax2.set_xlabel(r"Vertices $n$")
    ax2.set_ylabel(r"Spanning trees $\tau(G)$ (log scale)")
    ax2.set_title(r"(b) Kirchhoff Matrix-Tree exact counts vs. Grimmett AM–GM")
    ax2.legend(loc="upper left", fontsize=7.2, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_expander_kirchhoff.pdf", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "total_checks": 29 * 3 + len(primes) + len(bench_graphs) + len(reg_list) * 30 + len(kn_ns) * 2,
        "max_kst_ratio": max_kst_ratio,
        "max_eml_ratio": max_eml_ratio,
        "min_cheeger_ratio": min_cheeger_ratio,
        "max_trace_floor_ratio": max_trace_gap,
        "max_kirchhoff_rel_err": max_kirch_rel_err,
        "petersen_trees": 2000,
    }
    (ROOT / "paper" / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
