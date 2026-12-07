# Exact Causal Structure Learning via Mixed-Integer Linear Programming: Formulation, Implementation, and Empirical Evaluation in pgmpy

**Author:** Jatin Bhardwaj  
**Context:** pgmpy Mentorship Contribution (`feat/ILPSearch`, [PR #3536](https://github.com/pgmpy/pgmpy/pull/3536), [Issue #3534](https://github.com/pgmpy/pgmpy/issues/3534))  
**Implementation:** `pgmpy.causal_discovery.ILPSearch`  

---

## Abstract

Score-based causal discovery from continuous observational data is NP-hard due to the combinatorial acyclicity constraint over directed graphs. While heuristic search (`HillClimbSearch`, `GES`) and continuous non-convex relaxations scale well, they lack global optimality certificates. In this work, we formulate and implement **`ILPSearch`** in `pgmpy`, an exact Mixed-Integer Linear Programming (MILP) algorithm for linear Structural Equation Models (SEMs) built directly on SciPy's HiGHS-backed `scipy.optimize.milp` solver—requiring zero commercial solvers or external dependencies. By adapting the Layered Network (LN) formulation of Manzour et al. (2021) from a Mixed-Integer Quadratic Program (MIQP) to a pure MILP via pre-computed marginal OLS score reductions and native $L_0$ regularization, `ILPSearch` guarantees globally optimal DAGs under its linear objective while seamlessly integrating `ExpertKnowledge` bounds. Across a reproducible 24-graph linear Gaussian SEM benchmark ($m \in \{10, 20, 30, 40\}$, $n \in \{100, 1000\}$, 3 seeds), all `ILPSearch` variants achieve a **0.0% MIP relative gap** with zero timeouts. On 40-node graphs ($n=1000$), `ILP-Moral` solves in **0.131s** (4.2x faster than `ILP-Complete` at **0.544s** and 9.5x faster than `PC` at **1.245s**), while also outperforming `PC` in directed F1 at low sample sizes ($n=100, m=40$: **0.470** vs **0.285**). We further analyze the accuracy trade-off introduced by marginal single-parent linearization versus joint multi-parent scoring and show how moral-graph pre-screening reduces SHD by 55%.

---

## 1. Introduction & Motivation

Causal discovery aims to recover a Directed Acyclic Graph (DAG) $G = (V, E)$ from observational data $\mathcal{X} \in \mathbb{R}^{n \times m}$. Existing approaches fall into three paradigms:
1. **Constraint-based** (e.g., `PC`): rely on conditional independence tests; sensitive to finite-sample testing errors and often leave many edges undirected at small $n$.
2. **Greedy / Heuristic score-based** (e.g., `HillClimbSearch`, `GES`): susceptible to local optima.
3. **Continuous optimization** (e.g., NOTEARS): replaces combinatorial acyclicity with smooth matrix-exponential constraints, yielding non-convex problems without global optimality certificates.

Exact mathematical programming solves the discrete structure learning problem to global optimality with a provable dual bound (MIP gap). While [Manzour et al. (2021)](https://pubsonline.informs.org/doi/epdf/10.1287/ijoo.2019.0040) formulated Layered Network (LN) integer programming for **Bayesian Network (BN) DAG structure learning** from continuous data using commercial MIQP solvers, **`ILPSearch`** translates and adapts that BN formulation into **causal structure discovery** inside `pgmpy`: adding zero-dependency MILP linearization via `scipy.optimize.milp`, `ExpertKnowledge` causal priors (required/forbidden edges and screened search spaces), and Markov equivalence class (`PDAG`/`CPDAG`) output.

---

## 2. Parallel: From BN Structure Learning to Causal Discovery

[Manzour et al. (2021)](https://pubsonline.informs.org/doi/epdf/10.1287/ijoo.2019.0040) formulated Layered Network integer programming for **Bayesian Network (BN) DAG structure learning** from continuous data. `ILPSearch` translates and adapts this mathematical framework to **causal structure discovery** in `pgmpy`:

| Dimension | Manzour et al. (2021) — BN Structure | `ILPSearch` (`pgmpy`) — Causal Discovery |
| :--- | :--- | :--- |
| **Target Object** | Bayesian Network DAG $G(B)$ for joint density / precision modeling | Causal DAG or Markov Equivalence Class (`PDAG` / `CPDAG` via Meek rules) |
| **Objective** | MIQP: $\frac{1}{2n}\|X - XB\|_F^2 + \lambda\phi(B)$ ($L_0$ or $L_1$) | Pure MILP: $\sum (-\Delta S_{jk} + \lambda) g_{jk}$ (marginal OLS $\Delta S_{jk}$ + native $L_0$) |
| **Acyclicity** | Layered Network (LN) potential constraints $\psi_k - \psi_j \ge 1$ | Preserved LN ($O(m^2)$ constraints, zero permutation symmetry, no callbacks) |
| **Solver Backend** | Commercial MIQP solvers (Gurobi / CPLEX) | Zero-dependency `scipy.optimize.milp` (open-source HiGHS backend) |
| **Prior Knowledge** | Moral-graph / superstructure edge screening | Unified `ExpertKnowledge`: `required_edges`, `forbidden_edges`, `temporal_order`, `root_nodes`, `search_space` |
| **Software API** | Research optimization prototype | `sklearn`-compatible `BaseCausalDiscovery` (`fit`, `causal_graph_`, `adjacency_matrix_`, `milp_result_`) |

---

## 3. Problem Formulation

### 3.1 Linear Structural Equation Model (SEM)
We assume the observational data matrix $\mathcal{X} \in \mathbb{R}^{n \times m}$ is generated by a linear SEM:

$$X_k = \sum_{j \in \text{pa}(k)} \beta_{jk} X_j + \delta_k, \quad \forall k \in \{1, \dots, m\}$$

where $\text{pa}(k)$ is the parent set of $X_k$, $\beta_{jk} \in \mathbb{R}$ are structural causal weights, and $\delta_k$ are independent noise terms. The empirical residual sum of squares (RSS) loss over candidate directed edges $\vec{E}$ is:

$$l_n(B) = \frac{1}{2n} \sum_{k=1}^m \sum_{d=1}^n \left( x_{dk} - \sum_{(j,k) \in \vec{E}} \beta_{jk} x_{dj} \right)^2$$

The regularized structure learning objective is:

$$\min_{B} \quad l_n(B) + \lambda \phi(B) \quad \text{s.t. } G(B) \text{ is a DAG induced from } \vec{E}$$

### 3.2 MIQP-to-MILP Linearization & Native $L_0$ Regularization
The original Layered Network formulation in Manzour et al. (2021) is an MIQP because $l_n(B)$ is quadratic in $\beta_{jk}$. Since `scipy.optimize.milp` supports **linear** objectives only, we decouple the quadratic loss via pre-computed marginal OLS error reductions. For each candidate edge $(j, k) \in \vec{E}$, we compute on centered data $\mathcal{X}$:

$$\Delta S_{jk} = \frac{1}{n} \left( \text{RSS}_{\emptyset}^{(k)} - \text{RSS}_{\{j\}}^{(k)} \right)$$

The optimization objective becomes strictly linear over binary edge activation variables $g_{jk} \in \{0, 1\}$:

$$\min_{g} \quad \sum_{(j,k) \in \vec{E}} \left( -\Delta S_{jk} + \lambda \right) g_{jk}$$

**Design Rationale ($L_0$ vs. $L_1$, and Marginal Approximation):**
- **Why $L_0$ over $L_1$:** An $L_1$ penalty $\sum |\beta_{jk}|$ requires jointly optimizing continuous weights $\beta$ inside the quadratic RSS objective (MIQP) or using iterative re-linearization heuristics that sacrifice global optimality certificates. In contrast, $L_0$ sparsity $\lambda \sum g_{jk}$ is natively linear and exact in MILP.
- **Approximation Trade-off:** Pre-computing $\Delta S_{jk}$ introduces a marginal (single-parent) score approximation, scoring each edge independently rather than jointly with co-parents.

### 3.3 Layered Network (LN) MILP Formulation
To enforce acyclicity without exponential cycle-elimination callbacks, `ILPSearch` implements the Layered Network (LN) formulation over four variable blocks:
- $z_{jk} \in \{0, 1\}$: pairwise topological orientation indicator ($j$ precedes $k$).
- $\beta_{jk} \in [-M, M]$: continuous structural weight bounded by Big-$M$.
- $g_{jk} \in \{0, 1\}$: binary edge activation indicator ($j \to k$ present in DAG).
- $\psi_k \in [1, m]$: continuous node layer potential (topological depth).

The complete MILP is:

$$\begin{aligned}
\min_{\beta, z, g, \psi} \quad & \sum_{(j,k) \in \vec{E}} \left( -\Delta S_{jk} + \lambda \right) g_{jk} \\[6pt]
\text{s.t.} \quad & -M g_{jk} \le \beta_{jk} \le M g_{jk}, \quad \forall (j,k) \in \vec{E} && \text{(Big-M Weight Coupling)} \\
& g_{jk} \le z_{jk}, \quad \forall (j,k) \in \vec{E} && \text{(Orientation-Activation Link)} \\
& z_{jk} + z_{kj} = 1, \quad \forall (j,k) \in \vec{E}, \; j < k && \text{(Tournament Ordering)} \\
& z_{jk} - (m-1) z_{kj} - \psi_k + \psi_j \le 0, \quad \forall (j,k) \in \vec{E} && \text{(Layer Acyclicity)} \\
& 1 \le \psi_k \le m, \quad \forall k \in V
\end{aligned}$$

When $z_{jk} = 1$ (so $z_{kj} = 0$), the layer constraint enforces $\psi_k \ge \psi_j + 1$, making directed cycles mathematically impossible. The Big-$M$ bound is estimated from unconstrained per-node OLS regressions:

$$M = \max\left(2.0 \cdot \max |\hat{\beta}_{\text{OLS}}|, \; 10.0\right)$$

---

## 4. Formulation Trade-Offs & System Architecture

### 4.1 Acyclicity Formulation Comparison
| Formulation | Constraint Complexity | Solver Callbacks | Symmetry / Bottleneck | Compatibility with SciPy HiGHS |
| :--- | :--- | :--- | :--- | :--- |
| **Cutting Plane (CP)** | Exponential (lazy) | Required (DFS cuts) | Needs dynamic branch-and-cut hooks | Unsupported |
| **Linear Ordering (LO)** | $O(m^3)$ | None | Severe memory overhead for $m \ge 20$ | Poor scaling |
| **Topological Ordering (TO)** | $O(m^2)$ | None | High permutation symmetry | Redundant branching |
| **Layered Network (LN) [Selected]** | **$O(m^2)$** | **None** | **No permutation symmetry** | **Native & fast** |

### 4.2 Algorithmic Pipeline in `ILPSearch`

![ILPSearch Pipeline and Layered Network Acyclicity](/Users/jatinbhardwaj/.gemini/antigravity-cli/brain/0cc5c526-0439-4bfe-9e69-e01e1c113fb1/ilp_architecture_diagram.png)

1. **Validation & Superstructure Resolution:** Validates continuous numeric features (`get_dataset_type(X) == "continuous"`). Resolves `ExpertKnowledge` (`required_edges`, `forbidden_edges`, `search_space`); defaults to the complete graph if `None`.
2. **Big-$M$ & Marginal Score Pre-computation:** Centers data and computes per-node OLS weights for $M$ and pairwise $\Delta S_{jk}$.
3. **Sparse Matrix Assembly:** Constructs `scipy.sparse.csc_matrix` constraints and applies `ExpertKnowledge` directly to variable bounds (`lb=1` for required edges, `ub=0` for forbidden edges).
4. **MILP Execution:** Calls `scipy.optimize.milp` with full solver option passthrough (`time_limit`, `mip_rel_gap`, `presolve`, `node_limit`, `disp`).
5. **Graph Extraction:** Extracts active edges ($g_{jk} > 0.5$) into `pgmpy.base.DAG`, optionally converting to Markov equivalence class (`PDAG`/`CPDAG`) via `dag.to_pdag()`.

---

## 5. Empirical Evaluation

### 5.1 Experimental Setup
We evaluate `ILPSearch` on Erdős–Rényi linear Gaussian SEMs with average degree $d = 2.0$, edge weights $\beta_{jk} \sim \text{Uniform}([-2.0, -0.5] \cup [0.5, 2.0])$, and Gaussian noise $\delta_k \sim \mathcal{N}(0, 1)$. We sweep node counts $m \in \{10, 20, 30, 40\}$, sample sizes $n \in \{100, 1000\}$, and 3 random seeds (`42, 43, 44`; 24 datasets total) on `pgmpy` branch `feat/ILPSearch`.

We compare four `ILPSearch` configurations against three `pgmpy` baselines:
- `ILP-Complete` ($\lambda \in \{0.1, 1.0\}$): unconstrained complete-graph search space.
- `ILP-MarginalScreen` ($\lambda = 0.1$): `ExpertKnowledge(search_space="marginally_dependent")`.
- `ILP-Moral` ($\lambda = 0.1$): moral graph candidate edges via `GraphicalLasso(alpha=0.15)` passed to `ExpertKnowledge`.
- Baselines: `PC` (`variant="stable"`, `ci_test="pearsonr"`), `GES` (`scoring_method="bic-g"`, $m \le 30$), and `HillClimbSearch` (`scoring_method="bic-g"`, $m \le 30$).

![Runtime and Skeleton F1 Comparison (n=1000)](/Users/jatinbhardwaj/.gemini/antigravity-cli/brain/0cc5c526-0439-4bfe-9e69-e01e1c113fb1/ilp_benchmark_comparison.png)

### 5.2 Results ($n = 1000$, mean over 3 seeds)
| Method | $m=10$ Time (s) | $m=40$ Time (s) | $m=10$ Dir F1 / Skel F1 / SHD | $m=40$ Dir F1 / Skel F1 / SHD | Max MIP Gap |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ILP-Complete (λ=0.1)` | 0.013 | 0.544 | 0.561 / 0.594 / 14.0 | 0.383 / 0.391 / 139.0 | **0.0%** |
| `ILP-Complete (λ=1.0)` | 0.009 | 0.602 | 0.550 / 0.583 / 13.0 | 0.398 / 0.410 / 100.0 | **0.0%** |
| `ILP-MarginalScreen (λ=0.1)` | 0.012 | 0.146 | 0.565 / 0.598 / 13.7 | 0.398 / 0.407 / 129.3 | **0.0%** |
| `ILP-Moral (λ=0.1)` | 0.016 | **0.131** | **0.591 / 0.625 / 12.0** | **0.547 / 0.561 / 62.7** | **0.0%** |
| `PC (Pearson)` | 0.061 | 1.245 | 0.405 / 0.967 / 6.7 | 0.714 / 0.905 / 20.3 | — |
| `GES (BIC-G)` ($m \le 30$) | 0.024 | 0.594 ($m=30$) | 0.596 / 0.986 / 5.0 | 0.664 / 0.902 / 16.7 ($m=30$) | — |
| `HillClimb (BIC-G)` ($m \le 30$) | 0.011 | 0.111 ($m=30$) | 0.572 / 0.986 / 5.7 | 0.424 / 0.802 / 29.7 ($m=30$) | — |

### 5.3 Low-Sample Regime ($n = 100$, mean over 3 seeds)
At $n = 100, m = 40$:
- `ILP-Moral (λ=0.1)` solves in **0.146s** with **0.470 directed F1** (vs `PC`'s **0.285 directed F1** in **0.569s**), demonstrating that global orientation via MILP is more robust to finite-sample orientation failures than PC's local v-structure/Meek rules.
- `ILP-Complete (λ=1.0)` achieves **0.0% MIP gap** in **0.450s**.

### 5.4 Key Empirical Findings
1. **Certified Optimality & Speed:** Every `ILPSearch` run across all 24 datasets terminated with **0.0% MIP relative gap** and zero timeouts. At $m=40$, `ILP-Moral` (0.131s) is **4.2x faster** than `ILP-Complete` (0.544s) and **9.5x faster** than `PC` (1.245s).
2. **Impact of Marginal Linearization:** `ILP-Complete` exhibits higher SHD (139.0 at $m=40, n=1000$) than `GES`/`PC` because unnormalized marginal RSS reductions $\Delta S_{jk}$ assign high scores to indirect ancestors along causal chains.
3. **Moral-Graph Pre-Screening:** Filtering candidate edges via Graphical Lasso (`ILP-Moral`) eliminates spurious indirect edges before optimization, cutting SHD by **55%** (139.0 $\to$ 62.7) and raising directed F1 from **0.383 $\to$ 0.547**.

---

## 6. Limitations & Future Directions

1. **Joint vs. Marginal Scoring:** Replacing single-parent $\Delta S_{jk}$ with cutting-plane outer approximations or piecewise-linear convexification of the joint RSS objective would eliminate indirect-ancestor false positives while preserving pure MILP solvability.
2. **Scale-Invariant Normalization:** Standardizing node variances before computing $\Delta S_{jk}$ prevents downstream variance inflation from skewing $\lambda$ across graph depths.
3. **Discrete & Latent Extensions:** Supporting discrete BDeu/BIC parent-set tables (a la GOBNILP) and latent-confounder constraints remain natural extensions.

---

## References
- Manzour, H., Küçükyavuz, S., Wu, H.-H., & Shojaie, A. (2021). [*Integer Programming for Learning Directed Acyclic Graphs from Continuous Data*](https://pubsonline.informs.org/doi/epdf/10.1287/ijoo.2019.0040). INFORMS Journal on Optimization (Foundational BN DAG structure learning paper).
- Bartlett, M., & Cussens, J. (2017). *Integer Linear Programming for the Bayesian Network Structure Learning Problem*. Artificial Intelligence.
- Implementation: [`pgmpy/causal_discovery/ILPSearch.py`](https://github.com/pgmpy/pgmpy/pull/3536) (`feat/ILPSearch`).
