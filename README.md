# Robust Lot-Sizing via Extended Adversarial Benders & Knowledge Compilation

[![Language: C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](https://isocpp.org/)
[![Solver: IBM CPLEX](https://img.shields.io/badge/Solver-IBM%20CPLEX%2022.x-054ADA.svg)](https://www.ibm.com/products/ilog-cplex-optimization-studio)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Research codebase** developed within the **LAAS-CNRS (ROC Team)**, **IRIT-CNRS (ADRIA Team)**, and **ANITI (HEROIC Chair)**, University of Toulouse, France.

This repository provides a C++/CPLEX implementation and reproducible experimental benchmark for solving the **min-max (absolute robustness) single-item Capacitated Lot-Sizing Problem (CLSP)** under **budgeted cumulative demand uncertainty**. It extends the **Extended Adversarial Benders (BAE / Knowledge Compilation)** framework introduced by Portoleau, Guillaume, and Artigues with quota-bounded, temporally extreme, and spatially diversified scenario-extraction heuristics.

---

## Table of Contents

1. [Problem Formulation](#1-problem-formulation)
2. [Implemented Methods](#2-implemented-methods)
3. [Requirements](#3-requirements)
4. [Quick Start](#4-quick-start)
5. [Instance Generation & Format](#5-instance-generation--format)
6. [Experimental Output & Statistical Analysis](#6-experimental-output--statistical-analysis)
7. [Repository Structure](#7-repository-structure)
8. [Citation](#8-citation)
9. [Authors & Acknowledgements](#9-authors--acknowledgements)
10. [License](#10-license)

---

## 1. Problem Formulation

We consider a planning horizon of $T$ discrete periods. At each period $t \in \{1, \dots, T\}$, let $x_t \ge 0$ denote marginal production, $X_t = \sum_{k=1}^t x_k$ cumulative production, $y_t \in \{0, 1\}$ the binary setup decision, and $D_t = \sum_{k=1}^t d_k$ cumulative demand. Stationary unit costs penalize inventory surplus $I_t$ ($c^I$), backorders $B_t$ ($c^B$), and production setups ($c^P$), while satisfied demand $s_t$ generates unit revenue $b^P$.

The uncertain cumulative demand vector $D = (D_1, \dots, D_T)$ belongs to the continuous budgeted $L_1$ uncertainty polytope:

$$\mathcal{U} = \left\{ D \in \mathbb{R}_+^T \;\middle|\; D_t \le D_{t+1} \; (\forall t < T),\quad D_t \in [\hat{D}_t - \Delta_t,\; \hat{D}_t + \Delta_t] \; (\forall t \le T),\quad \|D - \hat{D}\|_1 \le \Gamma \right\}$$

where $\hat{D}_t$ is the nominal cumulative demand, $\Delta_t \ge 0$ is the maximum local deviation (satisfying the non-overlapping interval condition $\hat{D}_t + \Delta_t \le \hat{D}_{t+1} - \Delta_{t+1}$), and $\Gamma \in \mathbb{N}$ is the global uncertainty budget.

We solve the **absolute robustness (min-max)** optimization problem:

$$\min_{X \in \mathcal{X},\; y \in \{0,1\}^T}\; \max_{D \in \mathcal{U}}\; \left[ \sum_{t=1}^T \left( c^I I_t(X, D) + c^B B_t(X, D) + c^P y_t \right) - b^P \min(D_T, X_T) \right]$$

where $\mathcal{X} = \{ X \in \mathbb{R}_+^T \mid 0 \le X_t \le \bar{X}_t,\; X_t \ge X_{t-1} \}$ encodes cumulative capacity and monotonicity constraints.

### Decomposition Approaches

- **Standard Adversarial Benders (`BA` / `BAO`)**: alternates between a primal epigraph master MILP ($\mathcal{P}_U$) over an explicit finite scenario list $U \subseteq \mathcal{U}$ and an adversarial subproblem ($\mathbf{Adv}$) solved in $O(T \Gamma^2)$ via longest-path dynamic programming on a layered budget graph $\mathcal{G} = (V, A)$.
- **Extended Adversarial Benders / Knowledge Compilation (`BAE` / `KC`)**: replaces the explicit scenario list $U$ with a **partial budget graph** $\mathcal{G}' = (V, A') \subseteq \mathcal{G}$ updated by graph union $\text{Merge}(\mathcal{G}', \mathcal{G}'') = (V, A' \cup A'')$. The master MILP ($\mathcal{P}'_{\mathcal{G}'}$) dualizes the adversarial longest-path problem via node potentials $\pi_{t, j}$, encoding a potentially exponential number of scenarios in $O(|A'| + \Gamma)$ constraints.

---

## 2. Implemented Methods

### Standard Adversarial Benders (Explicit Scenario List — Master $\mathcal{P}_U$)

| Method | Code Identifier | Extraction Strategy | Scenarios / Iteration |
| :--- | :--- | :--- | :---: |
| **BA** | `BA_benders_Main` | Classic single worst-case scenario via DP backtracking | $1$ |
| **BAU$_l$** | `BAO_Method::BAU_late` | Greedy single optimal scenario (late budget consumption) | $1$ |
| **BAU$_e$** | `BAO_Method::BAU_early` | Greedy single optimal scenario (early budget consumption) | $1$ |
| **BAUD** | `BAO_Method::BAUD` | Dual greedy extreme optimal scenarios (`late` + `early`) | $\le 2$ |
| **BAN** | `BAO_Method::BAN` | DFS extraction of up to $N$ optimal / $\tau$-relaxed scenarios | $\le N$ |

### Extended Adversarial Benders / Knowledge Compilation (Partial Budget Graph — Master $\mathcal{P}'_{\mathcal{G}'}$)

| Method | Code Identifier | Subgraph Extraction Strategy | Complexity (Subproblem) |
| :--- | :--- | :--- | :--- |
| **BAE$_{\text{All}}$ (`KCA`)** | `KC_Method::KC` ($p_{\text{few}} = 1$) | All Bellman-optimal arcs from terminal nodes $\ge C_{\text{relax}}$ | $O(T\Gamma^2)$ |
| **BAE$_{\text{Few}}$ (`KCF`)** | `KC_Method::KC` ($p_{\text{few}} = 1/T$) | First optimal arc + Bernoulli($1/T$) sampling on alternatives | $O(T\Gamma^2)$ |
| **KCU$_l$** | `KC_Method::KCU_late` | Greedy single optimal path (late budget consumption) | $O(T\Gamma^2)$ |
| **KCU$_e$** | `KC_Method::KCU_early` | Greedy single optimal path (early budget consumption) | $O(T\Gamma^2)$ |
| **KCUD** | `KC_Method::KCUD` | Two temporally extreme optimal paths (`late` + `early`) merged | $O(T\Gamma^2)$ |
| **KCRDK** | `KC_Method::KCRDK` | $P_{\text{opt}}[0]$ + uniform random sample from relaxed pool ($N$ paths) | $O(T\Gamma^2 + L T \Gamma)$ |
| **KCRDKL** | `KC_Method::KCRDKL` | Lexicographical random sampling ($P_{\text{opt}}$ first, then $P_{\text{cand}}$) | $O(T\Gamma^2 + L T \Gamma)$ |
| **KCOG** | `KC_Method::KCOG` | $P_{\text{opt}}[0]$ + MaxMin $L_1$-orthogonal selection over relaxed pool | $O(T\Gamma^2 + L T \Gamma + L N^2 T)$ |
| **KCOGL** | `KC_Method::KCOGL` | Lexicographical MaxMin $L_1$-orthogonal selection ($P_{\text{opt}}$ first) | $O(T\Gamma^2 + L T \Gamma + L N^2 T)$ |

> **Ablation mode (`typed_arcs`)**: `KC_benders_Master` supports both Portoleau's original untyped arc formulation (`typed_arcs = false`, implicit sign factorization) and a strictly typed mode (`typed_arcs = true`, enforcing Type 0 / Type 1 attack directions individually) by toggling `test_typed_kc = true` in `main()`.

---

## 3. Requirements

### C++ Solver
- **OS**: Linux (tested on Ubuntu 24.04 LTS, `x86-64_linux`)
- **Compiler**: `g++` with C++17 support (`-std=c++17`)
- **MILP Solver**: [IBM ILOG CPLEX Optimization Studio](https://www.ibm.com/products/ilog-cplex-optimization-studio) (tested with CPLEX 22.1 / 22.2; free academic licenses available via IBM Academic Initiative)

### Analysis & Instance Generation (Optional)
- **Python 3.9+**: `numpy`, `pandas`, `matplotlib`, `seaborn`
- **R 4.x** (optional timing breakdown plots): `dplyr`, `tidyr`, `ggplot2`

---

## 4. Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/mathsfrcn/STG_1RO_LAASCNRS.git
cd STG_1RO_LAASCNRS/STG/PROJET/lotsizing
```
*(Adjust the path if you have reorganized the repository to the recommended flat structure below.)*

### 2. Configure CPLEX path & compile
Edit `CPLEX_DIR` in the `Makefile` to point to your local CPLEX installation (default: `/opt/ibm/ILOG/CPLEX_Studio222`):
```makefile
CPLEX_DIR=/opt/ibm/ILOG/CPLEX_Studio222
```
Then compile:
```bash
make
```

### 3. Generate benchmark instances
```bash
python3 generate_random_instances.py
```
This creates synthetic instances under `./toy_instances/`.

### 4. Run the benchmark
```bash
./benders_kc
```

### Key Runtime Parameters (in `main()` of `benders_kc.cpp`)

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `nb_path_to_select` ($N$) | `2` | Maximum number of paths extracted per iteration by quota-bounded heuristics |
| `limit_number_paths` ($L$) | `500` | DFS exploration truncation cap per candidate pool |
| `tau` | `90` | Relaxation threshold percentage ($\tau = 0.90$, $C_{\text{relax}} = C - (1 - \tau)\|C\|$) |
| `Gamma` | `{1, 21, ..., 101}` | Global $L_1$ uncertainty budget sweep |
| `eps` | `1e-4` | Numerical tolerance for DP Bellman equality checks |
| `test_typed_kc` | `false` | Enable ablation comparing typed vs. untyped KC master constraints |
| `use_monte_carlo` | `true` | Run 10,000-scenario Monte Carlo empirical robustness check |
| `use_result_export` | `true` | Export CSV benchmarks and validation logs to `./results/` |
| `use_graph_export` | `false` | Export budget graphs to JSON under `./graph_visualization/` |
| `toy_instances` | `true` | Use `./toy_instances/` (`true`) or `./hand_benders_instances/parsed_instances/` (`false`) |

---

## 5. Instance Generation & Format

Synthetic instances generated by `generate_random_instances.py` simulate $M = 30$ product references over $T = 52$ weeks with optional quarterly seasonality ($13$-week peak/off-peak cycles), aggregated into a single-item CLSP as in Portoleau [1].

Each `.txt` instance file follows this plain-text layout:

```text
<T>                                 # Number of planning periods
<nb_items>                          # Number of product references (aggregated in C++)
<d_{1,1}> <d_{1,2}> ... <d_{1,T}>   # Marginal demand for product 1
...
<d_{M,1}> <d_{M,2}> ... <d_{M,T}>   # Marginal demand for product M
<cI> <cB> <cP> <bP>                 # Stationary holding, backorder, setup, selling price
<X_1> <X_2> ... <X_T>               # Cumulative production capacity bounds
<Delta_1> <Delta_2> ... <Delta_T>   # Local uncertainty bounds (independent of Gamma)
```

Local uncertainty bounds $\Delta_t$ are drawn so that $\Delta_t + \Delta_{t+1} \le \hat{d}_{t+1}$, guaranteeing pairwise non-overlapping cumulative demand intervals ($\hat{D}_t + \Delta_t \le \hat{D}_{t+1} - \Delta_{t+1}$) and thus monotonicity $D_t \le D_{t+1}$ for every scenario in the budget graph.

---

## 6. Experimental Output & Statistical Analysis

Each run creates a timestamped directory `./results/result_YYYY-MM-DD_HHMM_n=<N>_l=<L>/` containing:

- `*_validation.txt`: cross-validation of every method's optimal objective against `BA`.
- `*_stats.csv`: global runtime and iteration summary across all methods and $\Gamma$ values.
- `*_time_m_s.csv`: master vs. subproblem execution time breakdown per method.
- `*_A_B.csv`: pairwise comparison files (`BA_BAN`, `BA_KCF`, `BAUl_BAUe`, `BAUl_KCUl`, `BAUD_KCUD`, `KCUl_KCUe`, `KCU_KCUD`, `KCA_KCF`, `KCRDKL_KCOGL`).

### Post-Processing Scripts
```bash
cd results

# Compute mean runtime & iteration pivot table (*_summary.csv)
python3 analyse_benders_stats.py "result_.../result_..._stats.csv"

# Generate comparative speedup dashboards, heatmaps & dispersion plots
python3 analyse_benders_results.py "result_.../result_..._BAUD_KCUD.csv"

# R script for master vs. subproblem time allocation plots (load *_time_m_s.csv as `datas`)
Rscript analyse_time_results.R
```

---

## 7. Repository Structure

```text
.
├── README.md
├── LICENSE
├── Makefile                            # C++/CPLEX build configuration
├── benders_kc.cpp                      # Complete C++/CPLEX implementation (BA, BAO, BAE/KC, Monte Carlo)
├── generate_random_instances.py        # Synthetic CLSP instance generator
├── hand_benders_instances/             # 3-period didactic instance for analytical verification
├── toy_instances/                      # Generated synthetic benchmark instances
├── graph_visualization/                # Budget graph JSON export & Python viewer
└── results/                            # Experimental CSV outputs and Python/R analysis scripts
    ├── analyse_benders_stats.py
    ├── analyse_benders_results.py
    └── analyse_time_results.R
```

---

## 8. Citation

If you use this codebase in academic research, please cite the foundational works and this repository:

```bibtex
@phdthesis{portoleau2022representations,
  title  = {Repr{\'e}sentations discr{\`e}tes pour l'ordonnancement et la planification robustes},
  author = {Portoleau, Tom},
  school = {Universit{\'e} Toulouse Jean Jaur{\`e}s, LAAS-CNRS},
  year   = {2022},
  url    = {https://laas.hal.science/tel-04631599}
}

@inproceedings{portoleau2022roadef,
  title     = {Une variante de la m{\'e}thode de Benders adverse pour le probl{\`e}me de lot-sizing robuste avec budget d'incertitude},
  author    = {Portoleau, Tom and Guillaume, Romain and Artigues, Christian},
  booktitle = {23{\`e}me congr{\`e}s annuel de la Soci{\'e}t{\'e} Fran{\c{c}}aise de Recherche Op{\'e}rationnelle et d'Aide {\`a} la D{\'e}cision (ROADEF 2022)},
  address   = {INSA Lyon, Villeurbanne, France},
  year      = {2022},
  url       = {https://hal.science/hal-03595446}
}

@inproceedings{guillaume2020production,
  title     = {Production planning under demand uncertainty: a budgeted uncertainty approach},
  author    = {Guillaume, Romain and Kasperski, Adam and Zieli{\'n}ski, Pawe{\l}},
  booktitle = {Operations Research Proceedings 2019},
  pages     = {431--437},
  publisher = {Springer},
  year      = {2020}
}
```

---

## 9. Authors & Acknowledgements

- **Mathis Francine-Habas** — LAAS-CNRS (ROC) / IRIT-CNRS (ADRIA) / ANITI (HEROIC), ENAC / University of Toulouse (`mathis.francine-habas@alumni.enac.fr`)
- **Tom Portoleau** — LAAS-CNRS (ROC)
- **Christian Artigues** — LAAS-CNRS (ROC) / ANITI (HEROIC) (`christian.artigues@laas.fr`)
- **Romain Guillaume** — IRIT-CNRS (ADRIA) / ANITI (HEROIC) (`romain.guillaume@irit.fr`)

---

## 10. License

This project is distributed under the terms of the license in [LICENSE](LICENSE). Any academic use must cite the references listed above.
