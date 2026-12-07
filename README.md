# Exact Causal Structure Learning with MILP (`ILPSearch` in pgmpy)

Reproducible benchmark suite, technical report, and architectural analysis translating **Manzour et al. (2021)** ([*Integer Programming for Learning Directed Acyclic Graphs from Continuous Data*](https://pubsonline.informs.org/doi/epdf/10.1287/ijoo.2019.0040)) from Bayesian Network (BN) structure learning into **exact causal structure discovery** via [`pgmpy.causal_discovery.ILPSearch`](https://github.com/pgmpy/pgmpy/pull/3536).

![ILPSearch Pipeline and Layered Network Acyclicity](figures/ilp_architecture_diagram.png)

## Parallel: BN Structure Learning vs. Causal Discovery

| Dimension | Manzour et al. (2021) — BN Structure | `ILPSearch` (`pgmpy`) — Causal Discovery |
| :--- | :--- | :--- |
| **Target Object** | Bayesian Network DAG $G(B)$ | Causal DAG or Markov Equivalence Class (`PDAG` / `CPDAG`) |
| **Objective** | MIQP: $\frac{1}{2n}\|X - XB\|_F^2 + \lambda\phi(B)$ | Pure MILP: $\sum (-\Delta S_{jk} + \lambda) g_{jk}$ (marginal OLS + $L_0$) |
| **Acyclicity** | Layered Network (LN) $O(m^2)$ constraints | Preserved LN (no callbacks, zero permutation symmetry) |
| **Solver Backend** | Commercial MIQP (Gurobi / CPLEX) | Zero-dependency `scipy.optimize.milp` (HiGHS) |
| **Prior Knowledge** | Moral-graph screening | Unified `ExpertKnowledge` (`required_edges`, `forbidden_edges`, `search_space`) |

## Benchmark Results ($n=1000$, mean over 3 seeds)

![Benchmark Comparison](figures/ilp_benchmark_comparison.png)

- **Certified Global Optimality:** Every `ILPSearch` run across all 24 linear Gaussian SEM datasets ($m \in \{10,20,30,40\}$, $n \in \{100,1000\}$) achieved a **0.0% MIP relative gap** with zero timeouts.
- **Speedup:** At $m=40, n=1000$, `ILP-Moral` solves in **0.131s** (**4.2x faster** than `ILP-Complete` at 0.544s and **9.5x faster** than `PC` at 1.245s).
- **Low-Sample Robustness:** At $n=100, m=40$, `ILP-Moral` achieves **0.470 directed F1** vs. `PC`'s **0.285**.

## Repository Structure

```
ilp-causal-discovery/
├── benchmark.py                 # Reproducible benchmark comparing ILPSearch vs PC, GES, HillClimbSearch
├── requirements.txt
├── figures/
│   ├── ilp_architecture_diagram.png
│   └── ilp_benchmark_comparison.png
├── results/
│   ├── benchmark_results.csv
│   └── benchmark_summary.csv
└── report/
    ├── ilp_causal_discovery_report.pdf
    ├── ilp_causal_discovery_report.md
    └── ilp_causal_discovery_report.tex
```

## Quickstart

```bash
pip install -r requirements.txt
python benchmark.py
```

Full technical report: [`report/ilp_causal_discovery_report.pdf`](report/ilp_causal_discovery_report.pdf)
