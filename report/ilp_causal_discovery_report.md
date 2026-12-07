# Exact Causal Structure Learning via Mixed-Integer Linear Programming: Formulation, Implementation, and Empirical Evaluation in pgmpy

<div class="author-block">
<strong>Jatin Bhardwaj</strong><br>
<em>pgmpy Mentorship Contributor — Causal Discovery &amp; Exact Optimization</em><br>
Email: <a href="mailto:bhardwajjatin093@gmail.com">bhardwajjatin093@gmail.com</a> &nbsp;|&nbsp;
GitHub: <a href="https://github.com/Jatinbhardwaj-093">Jatinbhardwaj-093</a> &nbsp;|&nbsp;
Code &amp; Benchmarks: <a href="https://github.com/Jatinbhardwaj-093/ilp-causal-discovery">ilp-causal-discovery</a> &nbsp;|&nbsp;
PR: <a href="https://github.com/pgmpy/pgmpy/pull/3536">pgmpy/pgmpy#3536</a>
</div>

<div class="abstract-box">
<strong>Abstract.</strong> Score-based causal structure learning from continuous observational data is NP-hard due to the combinatorial acyclicity constraint over directed graphs. While greedy heuristic methods (such as <code>HillClimbSearch</code> and Greedy Equivalence Search) and continuous non-convex relaxations (such as NOTEARS) scale favorably, they lack global optimality certificates. In this paper, we present the mathematical formulation, software architecture, and empirical evaluation of <code>ILPSearch</code> in <code>pgmpy</code>, an exact Mixed-Integer Linear Programming (MILP) estimator for linear Structural Equation Models (SEMs) built directly on SciPy's HiGHS-backed <code>scipy.optimize.milp</code> solver with zero external or commercial solver dependencies. Extending the Bayesian Network Layered Network (LN) formulation of <a href="https://pubsonline.informs.org/doi/epdf/10.1287/ijoo.2019.0040">Manzour et al. (2021)</a> from a Mixed-Integer Quadratic Program (MIQP) into a pure MILP causal discovery framework, <code>ILPSearch</code> decouples the quadratic residual sum of squares via pre-computed marginal Ordinary Least Squares (OLS) score reductions and native $L_0$ sparsity regularization, while seamlessly incorporating <code>ExpertKnowledge</code> priors and Markov equivalence class (<code>PDAG</code>/<code>CPDAG</code>) output. Across a reproducible 24-graph linear Gaussian SEM benchmark ($m \in \{10, 20, 30, 40\}$ variables, $n \in \{100, 1000\}$ samples, three random seeds), every <code>ILPSearch</code> configuration achieves a certified 0.0% MIP relative gap with zero solver timeouts. On 40-node graphs ($n=1000$), moral-graph-screened <code>ILP-Moral</code> solves to global optimality in 0.131s ($4.2\times$ faster than unconstrained <code>ILP-Complete</code> at 0.544s and $9.5\times$ faster than <code>PC</code> at 1.245s), while outperforming <code>PC</code> in directed F1 score under low-sample regimes ($n=100, m=40$: 0.470 vs. 0.285). Finally, we diagnose the structural accuracy trade-off introduced by marginal single-parent linearization and demonstrate that moral-graph pre-screening reduces Structural Hamming Distance (SHD) by 55%.
</div>

---

## 1. Introduction and Motivation

Recovering a Directed Acyclic Graph (DAG) $G = (V, E)$ that encodes the causal relationships among a set of observed random variables $V = \{X_1, \dots, X_m\}$ is a central problem in statistical machine learning, bioinformatics, econometrics, and decision science. Given an observational dataset $\mathcal{X} \in \mathbb{R}^{n \times m}$ of $n$ i.i.d. samples over $m$ continuous variables, structure learning algorithms seek a DAG that best explains the empirical joint distribution while remaining parsimonious.

Existing causal discovery methods broadly divide into three paradigms, each carrying distinct theoretical and practical limitations. Constraint-based algorithms, exemplified by the PC algorithm, infer conditional independence relations through statistical hypothesis tests and orient edges via $v$-structures and Meek's orientation rules. Although asymptotically consistent under faithfulness, constraint-based methods are sensitive to finite-sample testing errors and frequently leave a substantial fraction of edges undirected when sample sizes are small. Greedy score-based algorithms, such as `HillClimbSearch` and Greedy Equivalence Search (GES), optimize a decomposable score (e.g., Gaussian BIC) over graph space using local edge additions, deletions, and reversals. While computationally efficient, greedy local search can become trapped in local optima, offering no formal guarantee that the returned graph maximizes the global objective. Continuous optimization approaches, pioneered by NOTEARS, reformulate the discrete acyclicity constraint as a smooth algebraic equality $\text{tr}(e^{B \circ B}) - m = 0$. However, the resulting optimization landscape is non-convex, meaning gradient-based solvers converge only to stationary points without dual bounds or optimality certificates.

Exact mathematical programming resolves this limitation by formulating structure learning as a discrete optimization problem solved via branch-and-bound, yielding both a globally optimal DAG and a formal Mixed-Integer Programming (MIP) relative gap certificate. Historically, however, exact integer programming for continuous DAG learning has remained inaccessible in standard Python data science workflows because state-of-the-art formulations—most notably the Mixed-Integer Quadratic Programming (MIQP) Layered Network framework of [Manzour et al. (2021)](https://pubsonline.informs.org/doi/epdf/10.1287/ijoo.2019.0040)—depend on commercial solvers such as Gurobi or CPLEX, which impose licensing barriers and external C/C++ toolchain requirements.

To bridge this gap, we designed and implemented `ILPSearch` in `pgmpy` ([PR #3536](https://github.com/pgmpy/pgmpy/pull/3536), [Issue #3534](https://github.com/pgmpy/pgmpy/issues/3534)). Rather than treating structure learning solely as density estimation for Bayesian Networks, `ILPSearch` translates the mathematical programming framework of Manzour et al. (2021) into an end-to-end causal discovery estimator built strictly on SciPy's built-in HiGHS-backed `scipy.optimize.milp` solver, requiring zero external dependencies.

---

## 2. Parallel: From Bayesian Network Structure Learning to Causal Discovery

Although Bayesian Networks (BNs) and Structural Causal Models (SCMs) both represent conditional independence structures over DAGs, their modeling goals and operational requirements differ in important ways. A BN is primarily concerned with compactly factorizing a joint probability distribution $P(X_1, \dots, X_m) = \prod_{k=1}^m P(X_k \mid \text{pa}(k))$; any DAG within the same Markov equivalence class yields an identical likelihood. In contrast, **causal structure discovery** seeks the underlying data-generating mechanism so that interventional queries and domain constraints can be reasoned about reliably.

| Dimension | Manzour et al. (2021) — BN Structure Learning | `ILPSearch` (`pgmpy`) — Causal Discovery Translation |
| :--- | :--- | :--- |
| **Target Graph Object** | Bayesian Network DAG $G(B)$ for joint density and precision modeling | Causal `DAG` or Markov Equivalence Class (`PDAG` / `CPDAG` via Meek rules) |
| **Optimization Objective** | MIQP: $\frac{1}{2n}\|X - XB\|_F^2 + \lambda\phi(B)$ supporting $L_0$ or $L_1$ penalties | Pure MILP: $\sum_{(j,k)\in\vec{E}} (-\Delta S_{jk} + \lambda) g_{jk}$ via marginal OLS $\Delta S_{jk}$ and native $L_0$ |
| **Acyclicity Mechanism** | Layered Network (LN) continuous potential constraints $\psi_k - \psi_j \ge 1$ | Preserved LN formulation ($O(m^2)$ constraints, zero permutation symmetry, no callbacks) |
| **Solver Backend** | Commercial MIQP solvers (Gurobi / CPLEX) | Zero-dependency `scipy.optimize.milp` (open-source HiGHS backend) |
| **Domain Priors** | Moral-graph superstructure edge screening | Unified `ExpertKnowledge` (`required_edges`, `forbidden_edges`, `temporal_order`, `root_nodes`, `search_space`) |
| **Software Interface** | Standalone research optimization script | `scikit-learn`-compatible `BaseCausalDiscovery` (`fit()`, `causal_graph_`, `adjacency_matrix_`, `milp_result_`) |

Table 1 summarizes how `ILPSearch` translates each component of the BN framework into `pgmpy`. First, because `scipy.optimize.milp` accepts only linear objectives, the joint quadratic objective of Manzour et al. (2021) is linearized via pre-computed marginal OLS score reductions $\Delta S_{jk}$ paired with exact $L_0$ edge-count penalization. Second, `ILPSearch` integrates `pgmpy`'s `ExpertKnowledge` interface directly into the integer variable bounds, enabling domain experts to enforce known causal directions, forbid implausible edges, or restrict the search space using statistical screening before optimization begins. Third, `ILPSearch` supports returning either the optimal `DAG` or its corresponding Completed Partially Directed Acyclic Graph (`PDAG`/`CPDAG`) via `.to_pdag()`, explicitly distinguishing identifiable causal orientations from reversible edges within the Markov equivalence class.

---

## 3. Mathematical Formulation

### 3.1 Linear Structural Equation Models and Empirical Risk

In continuous causal discovery, the observational data-generating process is modeled as a linear Structural Equation Model (SEM) over $m$ variables. Each variable $X_k$ is expressed as a linear combination of its direct causal parents $\text{pa}(k)$ plus an independent additive noise term $\delta_k$:

$$X_k = \sum_{j \in \text{pa}(k)} \beta_{jk} X_j + \delta_k, \quad \forall k \in \{1, \dots, m\}$$

Here, $\beta_{jk} \in \mathbb{R}$ denotes the direct causal effect of $X_j$ on $X_k$, and collecting these coefficients into a weighted adjacency matrix $B \in \mathbb{R}^{m \times m}$ defines the induced directed graph $G(B)$. Given $n$ centered observational samples $\mathcal{X} \in \mathbb{R}^{n \times m}$ (with sample empirical covariance $S = \frac{1}{n}\mathcal{X}^T \mathcal{X}$), the empirical residual sum of squares (RSS) loss over a candidate directed edge set $\vec{E} \subseteq \{(j, k) : j \neq k\}$ is given by:

$$l_n(B) = \frac{1}{2}\text{tr}\left((I - B)(I - B)^T S\right) = \frac{1}{2n}\sum_{k=1}^m \sum_{d=1}^n \left(x_{dk} - \sum_{(j,k) \in \vec{E}} \beta_{jk} x_{dj}\right)^2$$

To prevent overfitting and recover sparse causal structures, structure learning minimizes the penalized empirical risk subject to acyclicity:

$$\min_{B} \quad l_n(B) + \lambda \phi(B) \quad \text{s.t. } G(B) \text{ is a DAG induced from } \vec{E}$$

where $\lambda > 0$ controls the strength of the structural sparsity penalty $\phi(B)$.

### 3.2 MIQP-to-MILP Linearization and Native $L_0$ Regularization

In the original formulation of Manzour et al. (2021), minimizing $l_n(B)$ jointly over continuous structural weights $\beta_{jk}$ and binary edge indicators yields a Mixed-Integer Quadratic Program (MIQP) because the RSS term is quadratic in $\beta$. However, `scipy.optimize.milp` (and its underlying HiGHS solver) supports **linear** objective functions exclusively.

To achieve exact global optimization within a pure MILP without external quadratic solvers, `ILPSearch` decouples the quadratic weight estimation from the discrete combinatorial search. Prior to invoking the MILP solver, `ILPSearch` centers the data matrix $\mathcal{X}$ by subtracting column means and pre-computes, for every candidate directed edge $(j, k) \in \vec{E}$, the marginal RSS improvement $\Delta S_{jk}$ obtained by regressing $X_k$ on $X_j$ via unconstrained Ordinary Least Squares (OLS):

$$\Delta S_{jk} = \frac{1}{n} \left( \text{RSS}_{\emptyset}^{(k)} - \text{RSS}_{\{j\}}^{(k)} \right)$$

where $\text{RSS}_{\emptyset}^{(k)} = \sum_{d=1}^n x_{dk}^2$ is the total centered sum of squares of $X_k$ and $\text{RSS}_{\{j\}}^{(k)} = \sum_{d=1}^n (x_{dk} - \hat{\beta}_{jk}^{\text{OLS}} x_{dj})^2$ is the residual sum of squares after conditioning on single parent $X_j$. Substituting $\Delta S_{jk}$ into the objective yields a purely linear objective over binary edge activation variables $g_{jk} \in \{0, 1\}$:

$$\min_{g} \quad \sum_{(j,k) \in \vec{E}} \left( -\Delta S_{jk} + \lambda \right) g_{jk}$$

Under this formulation, a candidate edge $(j, k)$ contributes a net negative (beneficial) cost to the objective if and only if its marginal empirical error reduction $\Delta S_{jk}$ exceeds the sparsity threshold $\lambda$, while the acyclicity constraints globally resolve which subset of beneficial edges can coexist without forming directed cycles.

A crucial theoretical design choice in `ILPSearch` is the use of native **$L_0$ regularization** ($\lambda \sum g_{jk}$) rather than $L_1$ (Lasso) regularization ($\lambda \sum |\beta_{jk}|$). In continuous optimization, $L_1$ is adopted as a convex surrogate because $L_0$ is non-convex. Inside an integer program, however, binary activation variables $g_{jk}$ are already present, making $L_0$ penalization natively linear and mathematically exact. Conversely, supporting an $L_1$ penalty on continuous weights $\beta_{jk}$ would require optimizing $\beta$ jointly inside the quadratic RSS objective (requiring an MIQP solver) or resorting to iterative LP re-linearization heuristics that destroy global optimality certificates. At the same time, it is important to note the trade-off of pre-computing $\Delta S_{jk}$: scoring each edge marginally via single-parent OLS introduces a marginal approximation rather than evaluating joint multi-parent residual reductions, an effect we quantify empirically in Section 5.

### 3.3 Layered Network (LN) MILP Formulation

To guarantee that the learned graph is strictly acyclic across all candidate edges $\vec{E}$, `ILPSearch` implements the Layered Network (LN) formulation. The solver packs four distinct blocks of decision variables into a unified optimization vector:

1. **Orientation indicators $z_{jk} \in \{0, 1\}$:** Binary variables enforcing a global pairwise ordering; $z_{jk} = 1$ indicates that node $j$ precedes node $k$ in the topological order.
2. **Structural weights $\beta_{jk} \in [-M, M]$:** Continuous edge weight variables bounded by a data-driven Big-$M$ constant.
3. **Edge activation flags $g_{jk} \in \{0, 1\}$:** Binary variables indicating whether directed edge $j \to k$ is present in the final causal graph.
4. **Layer potential variables $\psi_k \in [1, m]$:** Continuous variables representing the topological depth (layer index) of each variable $k \in \{1, \dots, m\}$.

The complete Mixed-Integer Linear Program solved by `ILPSearch` is:

$$\begin{aligned}
\min_{\beta, z, g, \psi} \quad & \sum_{(j,k) \in \vec{E}} \left( -\Delta S_{jk} + \lambda \right) g_{jk} \\[6pt]
\text{s.t.} \quad & -M g_{jk} \le \beta_{jk} \le M g_{jk}, \quad \forall (j,k) \in \vec{E} && \text{(Big-M Weight Coupling)} \\
& g_{jk} \le z_{jk}, \quad \forall (j,k) \in \vec{E} && \text{(Orientation-Activation Link)} \\
& z_{jk} + z_{kj} = 1, \quad \forall (j,k) \in \vec{E}, \; j < k && \text{(Tournament Ordering)} \\
& z_{jk} - (m-1) z_{kj} - \psi_k + \psi_j \le 0, \quad \forall (j,k) \in \vec{E} && \text{(Layer Acyclicity)} \\
& 1 \le \psi_k \le m, \quad \forall k \in V \\
& z_{jk}, g_{jk} \in \{0, 1\}, \quad \beta_{jk} \in \mathbb{R}, \quad \psi_k \in \mathbb{R}
\end{aligned}$$

Each constraint family plays a specific structural role. The **Tournament Ordering** constraint ($z_{jk} + z_{kj} = 1$) ensures that for every pair of variables, exactly one topological direction is permitted. The **Orientation-Activation Link** ($g_{jk} \le z_{jk}$) prohibits activating edge $j \to k$ unless $j$ precedes $k$ in the chosen ordering. The **Big-$M$ Weight Coupling** constraint ($-M g_{jk} \le \beta_{jk} \le M g_{jk}$) forces the structural coefficient $\beta_{jk}$ to zero whenever edge $(j,k)$ is inactive ($g_{jk} = 0$), while permitting $\beta_{jk} \in [-M, M]$ when active ($g_{jk} = 1$). Rather than fixing an arbitrary constant, `ILPSearch` estimates $M$ safely from unconstrained per-node OLS regressions over all candidate parents:

$$M = \max\left(2.0 \cdot \max_{(j,k) \in \vec{E}} |\hat{\beta}_{jk}^{\text{OLS}}|, \; 10.0\right)$$

Finally, the Layer Acyclicity constraint ($z_{jk} - (m-1)z_{kj} \le \psi_k - \psi_j$) eliminates all directed cycles. Whenever $j$ precedes $k$ ($z_{jk} = 1$ and $z_{kj} = 0$), the inequality simplifies to $\psi_k \ge \psi_j + 1$, forcing the topological depth $\psi$ to increase strictly along every oriented edge. Conversely, if $z_{jk} = 0$ and $z_{kj} = 1$, the constraint relaxes to $-(m-1) \le \psi_k - \psi_j$, which is automatically satisfied because $\psi_j, \psi_k \in [1, m]$. Because potential values cannot increase strictly around any closed loop, directed cycles are mathematically impossible.

Figure 1 illustrates how both prior search-space screening and the four linear constraint families successively restrict the feasible MILP polytope down to valid DAGs.

![Search-Space and Feasible-Polytope Restriction](/Users/jatinbhardwaj/.gemini/antigravity-cli/brain/0cc5c526-0439-4bfe-9e69-e01e1c113fb1/ilp_feasible_region_diagram.png)

---

## 4. Formulation Trade-Offs and System Architecture

### 4.1 Comparison of Acyclicity Formulations

Selecting an appropriate acyclicity encoding is critical for solver scalability and compatibility with open-source MILP backends. During the design of `ILPSearch`, four classical integer programming formulations were evaluated, as summarized in Table 2.

| Formulation | Constraint Complexity | Dynamic Callbacks | Structural Bottleneck | SciPy HiGHS Compatibility |
| :--- | :--- | :--- | :--- | :--- |
| **Cutting Plane (CP)** | Exponential (lazy) | Required (DFS cycle cuts) | Requires dynamic branch-and-cut hooks | Unsupported in `scipy.optimize.milp` |
| **Linear Ordering (LO)** | $O(m^3)$ | None | Triangle elimination memory explosion ($m \ge 20$) | Severe memory bottleneck |
| **Topological Ordering (TO)** | $O(m^2)$ | None | High permutation symmetry in binary matrices | Redundant branch-and-bound exploration |
| **Layered Network (LN) [Selected]** | **$O(m^2)$** | **None** | **Zero permutation symmetry** | **Native, sparse, millisecond solve** |

The Cutting Plane (CP) approach—used in discrete Bayesian network solvers such as GOBNILP—omits cycle constraints initially and injects cluster/cycle-elimination cuts dynamically via solver callbacks whenever an integer solution contains a cycle. Because `scipy.optimize.milp` does not expose branch-and-cut callback hooks, CP cannot be implemented natively without modifying C++ bindings. The Linear Ordering (LO) formulation eliminates cycles statically via 3-cycle triangle inequalities ($z_{ij} + z_{jk} + z_{ki} \le 2$), but generates $O(m^3)$ constraints that rapidly exhaust memory and degrade LP relaxation speed for $m \ge 20$. The Topological Ordering (TO) formulation assigns nodes to discrete positions via a binary permutation matrix, which introduces severe permutation symmetry because any valid DAG admits multiple equivalent topological orderings. By contrast, the Layered Network (LN) formulation requires only $O(m^2)$ static linear constraints, eliminates permutation symmetry by using continuous potentials $\psi_k$, and solves directly inside SciPy's HiGHS backend.

### 4.2 Algorithmic Pipeline and `pgmpy` Integration

Figure 2 illustrates the end-to-end five-stage execution pipeline of `ILPSearch.fit(X)` alongside the Layered Network topological depth mechanism.

![ILPSearch Pipeline and Layered Network Acyclicity](/Users/jatinbhardwaj/.gemini/antigravity-cli/brain/0cc5c526-0439-4bfe-9e69-e01e1c113fb1/ilp_architecture_diagram.png)

In the first stage, `ILPSearch` validates that the input `pandas.DataFrame` contains strictly continuous numeric features via `get_dataset_type(X) == "continuous"`, raising a `ValueError` otherwise. In the second stage, it resolves prior causal knowledge if an `ExpertKnowledge` estimator is supplied: `required_edges_`, `forbidden_edges_`, and `search_space_` are extracted to construct the candidate directed edge list $\vec{E}$. When `expert_knowledge=None`, `ILPSearch` evaluates the complete directed graph of $m(m-1)$ candidate edges, guaranteeing an uncompromised global search. In the third stage, the centered data matrix is used to compute per-node OLS regressions for the Big-$M$ bound and pairwise marginal score reductions $\Delta S_{jk}$.

In the fourth stage, the solver constructs the objective vector, variable integrality mask (`1` for binary $z, g$; `0` for continuous $\beta, \psi$), variable bounds, and linear constraints. Crucially, `ExpertKnowledge` constraints are enforced directly in the variable bounds without adding extra rows: required edges fix `lb = 1` on both $z_{jk}$ and $g_{jk}$, whereas forbidden edges fix `ub = 0`. All linear constraints are assembled into a `scipy.sparse.csc_matrix` to minimize memory overhead before invoking `scipy.optimize.milp` with full `options` passthrough (supporting `time_limit`, `mip_rel_gap`, `presolve`, `node_limit`, and `disp`). In the final stage, active edges ($g_{jk} > 0.5$) are extracted into a `pgmpy.base.DAG`; if `return_type` is `"pdag"` or `"cpdag"`, `dag.to_pdag()` applies Meek's orientation rules to return the corresponding Markov equivalence class alongside the binary `adjacency_matrix_` and raw `milp_result_` diagnostics.

---

## 5. Empirical Evaluation

### 5.1 Experimental Setup

To rigorously evaluate runtime scaling, optimality certification, and structural recovery accuracy, we benchmarked `ILPSearch` (on `pgmpy` branch `feat/ILPSearch`) against established `pgmpy` causal discovery baselines across a suite of synthetic linear Gaussian SEMs. Ground-truth DAGs were generated as Erdős–Rényi random graphs with an expected average degree of $d = 2.0$ (edge probability $p = 2.0 / (m - 1)$) under a random topological permutation. Edge weights were drawn uniformly from $\beta_{jk} \sim \text{Uniform}([-2.0, -0.5] \cup [0.5, 2.0])$, and each node received independent standard normal noise $\delta_k \sim \mathcal{N}(0, 1)$. We swept variable counts $m \in \{10, 20, 30, 40\}$ and sample sizes $n \in \{100, 1000\}$ across three random seeds (`42, 43, 44`), yielding 24 distinct datasets.

We evaluated four `ILPSearch` configurations: unconstrained complete-graph search with `l_penalty=0.1` (`ILP-Complete (λ=0.1)`) and `l_penalty=1.0` (`ILP-Complete (λ=1.0)`), marginal independence screening via `ExpertKnowledge(search_space="marginally_dependent")` (`ILP-MarginalScreen`), and moral-graph candidate pruning via `GraphicalLasso(alpha=0.15)` passed to `ExpertKnowledge` (`ILP-Moral`). All `ILPSearch` runs used a 30-second `time_limit`. As baselines, we evaluated constraint-based `PC` (`variant="stable"`, `ci_test="pearsonr"`), score-based `GES` (`scoring_method="bic-g"`, for $m \le 30$), and greedy `HillClimbSearch` (`scoring_method="bic-g"`, for $m \le 30$). All methods were assessed on wall-clock runtime (seconds), directed F1 score, skeleton (undirected) F1 score, Structural Hamming Distance (`pgmpy.metrics.SHD`), and maximum MIP relative gap (`milp_result_.mip_gap`).

### 5.2 High-Sample Scaling and Optimality Certification ($n = 1000$)

Figure 3 presents the four-panel empirical comparison across runtime, skeleton F1, low-sample directed F1, and SHD, while Table 3 reports the exact mean metrics at $n = 1000$ for $m = 10$ and $m = 40$.

![Empirical Benchmark Comparison across Runtime, Skeleton F1, Low-Sample Directed F1, and SHD](/Users/jatinbhardwaj/.gemini/antigravity-cli/brain/0cc5c526-0439-4bfe-9e69-e01e1c113fb1/ilp_benchmark_comparison.png)

| Method | $m=10$ Time (s) | $m=40$ Time (s) | $m=10$ Dir F1 / Skel F1 / SHD | $m=40$ Dir F1 / Skel F1 / SHD | Max MIP Gap |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ILP-Complete (λ=0.1)` | 0.013 | 0.544 | 0.561 / 0.594 / 14.0 | 0.383 / 0.391 / 139.0 | **0.0%** |
| `ILP-Complete (λ=1.0)` | 0.009 | 0.602 | 0.550 / 0.583 / 13.0 | 0.398 / 0.410 / 100.0 | **0.0%** |
| `ILP-MarginalScreen (λ=0.1)` | 0.012 | 0.146 | 0.565 / 0.598 / 13.7 | 0.398 / 0.407 / 129.3 | **0.0%** |
| `ILP-Moral (λ=0.1)` | 0.016 | **0.131** | **0.591 / 0.625 / 12.0** | **0.547 / 0.561 / 62.7** | **0.0%** |
| `PC (Pearson)` | 0.061 | 1.245 | 0.405 / 0.967 / 6.7 | 0.714 / 0.905 / 20.3 | — |
| `GES (BIC-G)` ($m \le 30$) | 0.024 | 0.594 ($m=30$) | 0.596 / 0.986 / 5.0 | 0.664 / 0.902 / 16.7 ($m=30$) | — |
| `HillClimb (BIC-G)` ($m \le 30$) | 0.011 | 0.111 ($m=30$) | 0.572 / 0.986 / 5.7 | 0.424 / 0.802 / 29.7 ($m=30$) | — |

Across all 24 datasets and all four `ILPSearch` variants, HiGHS terminated with a 0.0% MIP relative gap and zero timeouts, proving global optimality under the linearized objective. Even without any candidate pruning, `ILP-Complete` scales to 40-node graphs in 0.544s–0.602s, running over twice as fast as `PC` (1.245s). Introducing moral-graph candidate pruning (`ILP-Moral`) reduces 40-node execution time (including Graphical Lasso covariance estimation) to 0.131s, representing a 4.2x speedup over `ILP-Complete` and a 9.5x speedup over `PC`.

### 5.3 Low-Sample Regime ($n = 100$) and Structural Accuracy Analysis

Table 4 summarizes performance in the challenging low-sample regime ($n = 100$), where finite-sample noise degrades conditional independence testing.

| Method | $m=10$ Time (s) | $m=40$ Time (s) | $m=10$ Dir F1 / Skel F1 / SHD | $m=40$ Dir F1 / Skel F1 / SHD | Max MIP Gap |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ILP-Complete (λ=0.1)` | 0.010 | 0.491 | 0.511 / 0.540 / 17.3 | 0.257 / 0.265 / 246.0 | 0.0% |
| `ILP-Complete (λ=1.0)` | 0.007 | 0.450 | 0.515 / 0.547 / 13.7 | 0.379 / 0.391 / 110.7 | 0.0% |
| `ILP-MarginalScreen (λ=0.1)` | 0.010 | 0.115 | 0.544 / 0.575 / 15.0 | 0.384 / 0.397 / 123.3 | 0.0% |
| `ILP-Moral (λ=0.1)` | 0.030 | 0.146 | 0.551 / 0.589 / 12.0 | 0.470 / 0.486 / 84.3 | 0.0% |
| `PC (Pearson)` | 0.049 | 0.569 | 0.061 / 0.812 / 9.0 | 0.285 / 0.694 / 39.7 | — |
| `GES (BIC-G)` ($m \le 30$) | 0.019 | 0.722 ($m=30$) | 0.511 / 0.926 / 7.0 | 0.590 / 0.774 / 25.3 ($m=30$) | — |
| `HillClimb (BIC-G)` ($m \le 30$) | 0.006 | 0.073 ($m=30$) | 0.530 / 0.875 / 8.3 | 0.322 / 0.623 / 45.7 ($m=30$) | — |

Two key empirical insights emerge from these results. First, at $n=100$, `PC` struggles to orient edges reliably, yielding a directed F1 of only 0.061 at $m=10$ and 0.285 at $m=40$, whereas `ILP-Moral` achieves 0.551 and 0.470 directed F1, respectively, because global MILP orientation aggregates score evidence across the entire graph simultaneously. Second, comparing `ILP-Complete` against `GES` and `PC` reveals the exact effect of the marginal single-parent linearization: because $\Delta S_{jk}$ measures unnormalized marginal RSS reduction rather than conditional (multi-parent) reduction, indirect ancestors along causal chains ($X_a \to X_b \to X_c$) retain large $\Delta S_{ac}$ values, leading `ILP-Complete` to include transitive shortcut edges (SHD = 139.0 at $m=40, n=1000$). Filtering candidate edges via the precision matrix (`ILP-Moral`) removes conditional independencies before MILP optimization, cutting SHD by 55% ($139.0 \to 62.7$) and boosting directed F1 from 0.383 to 0.547.

---

## 6. Limitations and Future Research Directions

While `ILPSearch` establishes a fast, zero-dependency foundation for exact causal structure learning in `pgmpy`, three concrete directions remain open for future research. First, replacing the single-parent marginal score $\Delta S_{jk}$ with a cutting-plane outer approximation or piecewise-linear convexification of the joint multi-parent RSS objective would eliminate transitive false positives while remaining solvable within pure MILP backends. Second, standardizing node variances prior to computing $\Delta S_{jk}$ (so that $\Delta S_{jk} = R_{jk}^2 \in [0, 1]$) would make the sparsity hyperparameter $\lambda$ scale-invariant across causal depths where downstream variance accumulates. Third, extending the MILP interface to accept pre-computed discrete BDeu or BIC local parent-set score tables—and incorporating latent-confounder constraints for Maximal Ancestral Graphs (MAGs)—would unify discrete and continuous exact causal discovery inside `pgmpy`.

---

## References

1. Manzour, H., Küçükyavuz, S., Wu, H.-H., & Shojaie, A. (2021). [Integer Programming for Learning Directed Acyclic Graphs from Continuous Data](https://pubsonline.informs.org/doi/epdf/10.1287/ijoo.2019.0040). *INFORMS Journal on Optimization*, 3(1), 46–73.
2. Bartlett, M., & Cussens, J. (2017). Integer Linear Programming for the Bayesian Network Structure Learning Problem. *Artificial Intelligence*, 244, 258–271.
3. Bhardwaj, J. (2026). `ILPSearch`: Exact Continuous Score-Based Causal Discovery in `pgmpy`. [pgmpy/pgmpy#3536](https://github.com/pgmpy/pgmpy/pull/3536); Benchmark Suite: [Jatinbhardwaj-093/ilp-causal-discovery](https://github.com/Jatinbhardwaj-093/ilp-causal-discovery).
