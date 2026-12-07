"""Reproducible benchmark comparing pgmpy ILPSearch variants against PC, GES, and HillClimbSearch."""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.covariance import GraphicalLasso

from pgmpy.base import DAG, PDAG
from pgmpy.causal_discovery import ExpertKnowledge, GES, HillClimbSearch, ILPSearch, PC
from pgmpy.metrics import SHD

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def generate_linear_sem(m: int, n: int, avg_degree: float = 2.0, seed: int = 42):
    """Generate random Erdos-Renyi DAG and linear Gaussian SEM samples."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(m)
    prob = min(1.0, avg_degree / max(1, m - 1))

    B = np.zeros((m, m))
    true_edges = []
    nodes = [f"X{i}" for i in range(m)]

    for i_idx in range(m):
        for j_idx in range(i_idx + 1, m):
            if rng.random() < prob:
                u, v = perm[i_idx], perm[j_idx]
                sign = 1.0 if rng.random() < 0.5 else -1.0
                B[u, v] = sign * rng.uniform(0.5, 2.0)
                true_edges.append((nodes[u], nodes[v]))

    X = np.zeros((n, m))
    for idx in perm:
        X[:, idx] = X @ B[:, idx] + rng.normal(0.0, 1.0, size=n)

    df = pd.DataFrame(X, columns=nodes)
    true_dag = DAG()
    true_dag.add_nodes_from(nodes)
    true_dag.add_edges_from(true_edges)
    return df, true_dag


def compute_metrics(true_dag: DAG, pred_graph):
    """Compute directed F1, skeleton F1, and SHD."""
    true_edges = set(true_dag.edges())
    if isinstance(pred_graph, PDAG):
        pred_dir = set(pred_graph.directed_edges)
        pred_undir = {tuple(sorted(e)) for e in pred_graph.undirected_edges}
        pred_skel = {tuple(sorted(e)) for e in pred_dir} | pred_undir
        pred_edges_eval = pred_dir
    else:
        pred_edges_eval = set(pred_graph.edges())
        pred_skel = {tuple(sorted(e)) for e in pred_edges_eval}

    true_skel = {tuple(sorted(e)) for e in true_edges}

    tp = len(true_edges & pred_edges_eval)
    fp = len(pred_edges_eval - true_edges)
    fn = len(true_edges - pred_edges_eval)
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if not true_edges else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    tp_s = len(true_skel & pred_skel)
    fp_s = len(pred_skel - true_skel)
    fn_s = len(true_skel - pred_skel)
    prec_s = tp_s / (tp_s + fp_s) if (tp_s + fp_s) > 0 else 0.0
    rec_s = tp_s / (tp_s + fn_s) if (tp_s + fn_s) > 0 else 0.0
    f1_s = 2 * prec_s * rec_s / (prec_s + rec_s) if (prec_s + rec_s) > 0 else 0.0

    try:
        shd_val = int(SHD().evaluate(true_dag, pred_graph))
    except Exception:
        shd_val = fp + fn

    return {"dir_prec": prec, "dir_rec": rec, "dir_f1": f1, "skel_f1": f1_s, "shd": shd_val}


def get_moral_search_space(df: pd.DataFrame, alpha: float = 0.15):
    """Estimate moral graph via GraphicalLasso and return candidate directed edges."""
    X_std = (df.to_numpy() - df.to_numpy().mean(axis=0)) / (df.to_numpy().std(axis=0) + 1e-8)
    gl = GraphicalLasso(alpha=alpha, max_iter=200).fit(X_std)
    nodes = list(df.columns)
    return [
        (nodes[i], nodes[j])
        for i in range(len(nodes))
        for j in range(len(nodes))
        if i != j and abs(gl.precision_[i, j]) > 1e-4
    ]


def run_benchmark():
    configs = [(m, n, seed) for m in [10, 20, 30, 40] for n in [100, 1000] for seed in [42, 43, 44]]
    records = []

    for m, n, seed in configs:
        df, true_dag = generate_linear_sem(m=m, n=n, avg_degree=2.0, seed=seed)

        runs = [
            ("ILP-Complete (λ=0.1)", lambda d: ILPSearch(l_penalty=0.1, options={"time_limit": 30.0}).fit(d), True),
            ("ILP-Complete (λ=1.0)", lambda d: ILPSearch(l_penalty=1.0, options={"time_limit": 30.0}).fit(d), True),
            ("ILP-Moral (λ=0.1)", lambda d: ILPSearch(l_penalty=0.1, expert_knowledge=ExpertKnowledge(search_space=get_moral_search_space(d)), options={"time_limit": 30.0}).fit(d), True),
            ("ILP-MarginalScreen (λ=0.1)", lambda d: ILPSearch(l_penalty=0.1, expert_knowledge=ExpertKnowledge(search_space="marginally_dependent"), options={"time_limit": 30.0}).fit(d), True),
            ("PC (Pearson)", lambda d: PC(variant="stable", ci_test="pearsonr", show_progress=False).fit(d), False),
        ]
        if m <= 30:
            runs.append(("GES (BIC-G)", lambda d: GES(scoring_method="bic-g").fit(d), False))
            runs.append(("HillClimb (BIC-G)", lambda d: HillClimbSearch(scoring_method="bic-g", show_progress=False).fit(d), False))

        for name, fn, is_ilp in runs:
            t0 = time.perf_counter()
            est = fn(df)
            dt = time.perf_counter() - t0
            met = compute_metrics(true_dag, est.causal_graph_)
            records.append({
                "method": name, "m": m, "n": n, "seed": seed, "time_s": dt,
                "mip_gap": float(getattr(est.milp_result_, "mip_gap", np.nan)) if is_ilp else np.nan,
                **met,
            })

    res_df = pd.DataFrame(records)
    res_df.to_csv(RESULTS_DIR / "benchmark_results.csv", index=False)
    summary = res_df.groupby(["method", "m", "n"], as_index=False).agg(
        time_mean=("time_s", "mean"),
        time_std=("time_s", "std"),
        dir_f1_mean=("dir_f1", "mean"),
        skel_f1_mean=("skel_f1", "mean"),
        shd_mean=("shd", "mean"),
        mip_gap_max=("mip_gap", "max"),
    )
    summary.to_csv(RESULTS_DIR / "benchmark_summary.csv", index=False)
    print(summary[summary["n"] == 1000].to_string(index=False))


if __name__ == "__main__":
    run_benchmark()
