"""
=====================================================================================
@file        generate_random_instances.py
@version     2.0.0
@date        October 2026

@author      Mathis FRANCINE-HABAS <mathis.francine-habas@alumni.enac.fr>
@affiliation LAAS-CNRS (ROC Team) / IRIT-CNRS (ADRIA Team) / ANITI (HEROIC Team) /
             University of Toulouse - Toulouse, France

@brief       Synthetic instance generator for the robust single-item Capacitated
             Lot-Sizing Problem (CLSP) under budgeted cumulative demand uncertainty.

@details     Generates text-formatted benchmark instances compatible with
             `read_instance_py()` in `benders_kc.cpp`. Each instance models an
             aggregated multi-product demand profile over T planning periods
             (optionally with periodic peak/off-peak seasonality), stationary cost
             parameters (cI, cB, cP, bP), per-period marginal production capacity
             bounds C_t (following the standard CLSP formulation of Bitran & Yanasse
             and Portoleau et al. [2]), and pre-computed local uncertainty deviations
             Delta_t satisfying the non-overlapping interval condition:
                 D_hat_t + Delta_t <= D_hat_{t+1} - Delta_{t+1}   (forall t < T),
             which guarantees cumulative demand monotonicity (D_t <= D_{t+1}) for
             every path in the adversarial budget graph G = (V, A) [1, 2, 3].

@references  [1] T. Portoleau, "Représentations discrètes pour l'ordonnancement et la
                 planification robustes", PhD thesis, LAAS-CNRS, June 2022 (Ch. 5).
             [2] T. Portoleau, R. Guillaume, and C. Artigues, "Une variante de la
                 méthode de Benders adverse pour le problème de lot-sizing robuste
                 avec budget d'incertitude", ROADEF 2022, INSA Lyon, Feb. 2022.
             [3] R. Guillaume, A. Kasperski, and P. Zieliński, "Production planning
                 under demand uncertainty: a budgeted uncertainty approach",
                 Operations Research Proceedings 2019, Springer, pp. 431–437, 2020.
             [4] M. Francine-Habas, "Amélioration des méthodes de Benders pour un
                 problème de planification robuste sous incertitude", Research report,
                 LAAS-CNRS / IRIT-CNRS / ANITI, University of Toulouse, 2026.

Output File Format
------------------
Line 1              : T (number of planning periods)
Line 2              : nb_items (number of product references, aggregated in C++)
Lines 3 .. 2+M      : Marginal demand matrix (M x T, space-separated integers)
Line 3+M            : Stationary costs: cI cB cP bP (space-separated integers)
Line 4+M            : Per-period marginal capacity upper bounds C_1 ... C_T
Line 5+M            : Local uncertainty bounds Delta_1 ... Delta_T (independent of Gamma)
=====================================================================================
"""

import random
import os
from os import listdir
from os.path import isfile, join
import numpy as np


def generate_random_instance(
    file_path: str,
    nb_periods: int,
    nb_items: int,
    margin_settings: int,
    demand_prob: float,
    use_periodicity: bool,
    start_in_period: bool,
    timespan_period: int,
    cap_factor_lb: float,
    cap_factor_ub: float,
    tbo_lb: float,
    tbo_ub: float,
):
    """Generate and serialize a single synthetic robust CLSP instance.

    The instance is constructed in four stages following standard CLSP literature
    (Bitran & Yanasse 1982; Trigeiro et al. 1989; Portoleau et al. [1, 2]):
      1. **Multi-product marginal demand**: For each reference i in {1, ..., nb_items}
         and period p in {1, ..., T}, draws a Bernoulli activation (with probability
         `demand_prob` in peak quarters and `1 - demand_prob` in off-peak quarters when
         `use_periodicity=True`) plus uniform integer noise in {0, 1}. Products are
         aggregated into a single-item demand profile d_t = sum_i d_{i, t}, D_t = cumsum(d_t).
      2. **Stationary cost parameters (TBO-calibrated CLSP)**:
         - Holding cost cI ~ U(1, 10) + margin_settings (truncated to int).
         - Backorder penalty cB and unit selling price bP ~ U[cI/2, 3*cI/2] [2].
         - Fixed setup cost cP calibrated via the Time-Between-Orders (EOQ) formula
           cP = 0.5 * TBO^2 * cI * d_bar with TBO ~ U[tbo_lb, tbo_ub] (e.g., 2.0..3.5 periods),
           ensuring non-trivial binary lot-sizing decisions y_t in {0, 1}.
      3. **Marginal production capacity bounds (CLSP)**: For each period t, draws the
         per-period production capacity C_t uniformly in
         [int(cap_factor_lb * d_bar), int(cap_factor_ub * d_bar)] relative to the
         average per-period demand d_bar (yielding ~50%-70% average utilization, tight in
         peak quarters and allowing lot-grouping & safety stock in off-peak quarters).
         In the master MILP, this enforces 0 <= X_t - X_{t-1} <= C_t * y_t.
      4. **Non-overlapping uncertainty bounds Delta_t**: Draws integer Delta_t uniformly in
         [0, max_delta_t] where max_delta_t = floor(min(d_hat_t, d_hat_{t+1}) / 2) for interior
         periods. Because Delta_t + Delta_{t+1} <= d_hat_{t+1} = D_hat_{t+1} - D_hat_t, the
         cumulative intervals [D_hat_t - Delta_t, D_hat_t + Delta_t] are guaranteed pairwise
         non-overlapping, ensuring D_t <= D_{t+1} for every path in the budget graph [2, 3].

    Parameters
    ----------
    file_path : str
        Destination path of the generated instance text file.
    nb_periods : int
        Planning horizon length T (e.g., 52 weeks).
    nb_items : int
        Number of distinct product references aggregated into the single-item problem.
    margin_settings : int
        Baseline offset added to the holding cost cI (sets the cost order of magnitude).
    demand_prob : float
        Bernoulli demand probability in (0, 1] during active/peak periods.
    use_periodicity : bool
        If True, alternates peak (`demand_prob`) and off-peak (`1 - demand_prob`) regimes
        every `timespan_period` periods.
    start_in_period : bool
        If True (and `use_periodicity=True`), starts the horizon in a peak period;
        otherwise starts in an off-peak period.
    timespan_period : int
        Duration (in periods) of each seasonal half-cycle (e.g., 13 weeks = 1 quarter).
    cap_factor_lb : float
        Lower multiplier of average marginal demand d_bar for per-period capacity C_t.
    cap_factor_ub : float
        Upper multiplier of average marginal demand d_bar for per-period capacity C_t.
    tbo_lb : float
        Lower bound on target Time Between Orders (periods per lot) for calibrating cP.
    tbo_ub : float
        Upper bound on target Time Between Orders (periods per lot) for calibrating cP.
    """
    with open(file_path, 'w') as f:
        # Header: planning horizon T and number of product references
        f.write(f"{nb_periods}\n")
        f.write(f"{nb_items}\n")

        # -------------------------------------------------------------------------
        # 1. Marginal demand matrix d_{i, p} (nb_items x nb_periods)
        # -------------------------------------------------------------------------
        dt_matrix = np.zeros((nb_items, nb_periods), dtype=int)
        
        if use_periodicity:
            for i in range(nb_items):
                # Reset seasonal phase for every item so all references share synchronized seasonality
                if start_in_period:
                    demand_periodicity: float = demand_prob
                else:
                    demand_periodicity: float = 1-demand_prob

                for p in range(nb_periods):
                    # Toggle peak / off-peak regime at each seasonal boundary
                    if p%timespan_period == 0 and p != 0:
                        demand_periodicity: float = 1-demand_periodicity
                    
                    base_demand = 1 if random.random() <= demand_periodicity else 0
                    noise: int = random.randint(0, 1)
                    dt_matrix[i, p] = base_demand + noise
                    
                f.write(" ".join(map(str, dt_matrix[i])) + "\n")
        else:
            for i in range(nb_items):
                for p in range(nb_periods):
                    base_demand: int = 1 if random.random() <= demand_prob else 0
                    noise: int = random.randint(0, 1)
                    dt_matrix[i, p] = base_demand + noise
                
                f.write(" ".join(map(str, dt_matrix[i])) + "\n")

        # Aggregate all product references into single-item marginal (d_hat_t) and cumulative (D_hat_t) demands
        dt = dt_matrix.sum(axis=0)
        Dt = np.cumsum(dt)
        d_bar = float(np.mean(dt))
        
        # -------------------------------------------------------------------------
        # 2. Stationary cost parameters: cI (holding), cB (backorder), cP (setup), bP (selling price)
        #    Setup cost cP is calibrated via the classic CLSP Time-Between-Orders (EOQ) formula:
        #        cP = 0.5 * TBO^2 * cI * d_bar   with TBO ~ U[tbo_lb, tbo_ub]
        #    so that lot-grouping decisions (y_t in {0, 1}) are genuinely active and non-trivial.
        # -------------------------------------------------------------------------
        cI: int = int(random.uniform(1, 10) + margin_settings)
        cB: int = int(random.uniform(cI / 2, (3 * cI) / 2))
        bP: int = int(random.uniform(cI / 2, (3 * cI) / 2))
        tbo: float = random.uniform(tbo_lb, tbo_ub)
        cP: int = max(cI, int(round(0.5 * (tbo ** 2) * cI * max(1.0, d_bar))))
        f.write(f"{cI} {cB} {cP} {bP}\n")

        # -------------------------------------------------------------------------
        # 3. Per-period marginal production capacity upper bounds C_t (CLSP)
        #    Drawn uniformly in [int(cap_factor_lb * d_bar), int(cap_factor_ub * d_bar)]
        #    relative to the mean per-period demand d_bar: allows lot-grouping and safety
        #    stocks while remaining capacity-constrained (especially during peak quarters).
        #    Enforces 0 <= x_t = X_t - X_{t-1} <= C_t * y_t in both BA and KC masters.
        # -------------------------------------------------------------------------
        C = np.zeros(nb_periods, dtype=int)
        cap_lo = max(1, int(round(cap_factor_lb * d_bar)))
        cap_hi = max(cap_lo, int(round(cap_factor_ub * d_bar)))
        
        for t in range(nb_periods):
            if d_bar <= 0:
                C[t] = 0
            else:
                C[t] = random.randint(cap_lo, cap_hi)
        
        f.write(" ".join(map(str, C)) + "\n")

        # -------------------------------------------------------------------------
        # 4. Pre-computed local uncertainty deviations Delta_t (independent of Gamma)
        #    Guarantees non-overlapping cumulative demand intervals:
        #      D_hat_t + Delta_t <= D_hat_{t+1} - Delta_{t+1}  <=>  Delta_t + Delta_{t+1} <= d_hat_{t+1}
        #    so cumulative demand monotonicity (D_t <= D_{t+1}) always holds in the budget graph [2, 3].
        # -------------------------------------------------------------------------
        deltat = np.zeros(nb_periods, dtype=int)
        for t in range(nb_periods):
            if nb_periods == 1:
                max_delta = int(dt[0])
            elif t == 0:
                max_delta = min(int(dt[0]), int(dt[1]) // 2)
            elif t == nb_periods - 1:
                max_delta = int(dt[t]) // 2
            else:
                max_delta = min(int(dt[t]), int(dt[t + 1])) // 2
            deltat[t] = random.randint(0, max(0, max_delta))
        
        f.write(" ".join(map(str, deltat)) + "\n")


def main(outdir: str, 
         nb_instances: int, 
         nb_periods: int, 
         nb_items: int, 
         margin_settings: int, 
         demand_prob: float, 
         use_periodicity: bool, 
         start_in_period: bool, 
         timespan_period: int, 
         cap_factor_lb: float, 
         cap_factor_ub: float,
         tbo_lb: float,
         tbo_ub: float):
    """Validate configuration, clean `outdir`, and generate a batch of synthetic instances.

    Removes any pre-existing files directly inside `outdir` before writing
    `toy_instance_1.txt` through `toy_instance_{nb_instances}.txt`.

    Parameters
    ----------
    outdir : str
        Target directory where generated `.txt` instance files are written.
    nb_instances : int
        Number of independent instances to generate (> 0).
    nb_periods : int
        Planning horizon length T (> 0).
    nb_items : int
        Number of product references per instance (> 0).
    margin_settings : int
        Holding cost baseline offset (> 0).
    demand_prob : float
        Peak-period Bernoulli demand probability in (0, 1].
    use_periodicity : bool
        Enable/disable seasonal demand periodicity.
    start_in_period : bool
        Start in peak (True) or off-peak (False) season.
    timespan_period : int
        Seasonal cycle half-length, strictly between 0 and `nb_periods`.
    cap_factor_lb : float
        Lower capacity multiplier relative to average demand d_bar (> 0).
    cap_factor_ub : float
        Upper capacity multiplier relative to average demand d_bar (>= cap_factor_lb).
    tbo_lb : float
        Lower bound on target Time Between Orders (> 0).
    tbo_ub : float
        Upper bound on target Time Between Orders (>= tbo_lb).
    """
    if (not outdir
            or (type(use_periodicity) is not bool)
            or (type(start_in_period)  is not bool)
            or (nb_instances <= 0) 
            or (nb_periods <= 0) 
            or (nb_items <= 0)
            or (margin_settings <= 0)
            or not (0 < cap_factor_lb <= cap_factor_ub)
            or not (0 < tbo_lb <= tbo_ub)
            or not (0 < demand_prob <= 1)
            or not (0 < timespan_period < nb_periods)):
        print("Error: Invalid configuration")
    else:
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        # Clear previously generated instances in the target directory
        file_list: list[str] = [f for f in listdir(outdir) if isfile(join(outdir, f))]
        for file in file_list:
            os.remove(join(outdir, file))

        for i in range(1, nb_instances+1):
            file_path: str = f"{outdir}/toy_instance_{i}.txt"
            generate_random_instance(
                file_path, nb_periods, nb_items, margin_settings, demand_prob,
                use_periodicity, start_in_period, timespan_period,
                cap_factor_lb, cap_factor_ub, tbo_lb, tbo_ub
            )

        print("Succes: Generation complete")


# =====================================================================================
# ============================ EXPERIMENTAL CONFIGURATION =============================
# =====================================================================================

outdir = "toy_instances"
use_periodicity: bool = True   # Enable quarterly seasonality
start_in_period: bool = True   # Begin horizon in a high-demand quarter
timespan_period: int  = 13     # Half-cycle duration in weeks (13 weeks = 1 quarter), in (0, nb_periods)
nb_instances: int     = 15     # Number of i.i.d. instances to generate
nb_periods: int       = 52     # Planning horizon T = 52 weeks (1 year)
nb_items: int         = 30     # Number of aggregated product references
margin_settings: int  = 10     # Holding cost cI drawn in [margin_settings + 1, margin_settings + 10)
demand_prob: float    = 0.7    # Peak-period Bernoulli demand probability (off-peak = 1 - demand_prob)
cap_factor_lb: float  = 1.4    # Lower capacity bound C_t >= 1.4 * d_bar (~55%-65% average utilization)
cap_factor_ub: float  = 2.0    # Upper capacity bound C_t <= 2.0 * d_bar (allows lot-grouping & safety stock)
tbo_lb: float         = 2.0    # Min Time Between Orders (periods/lot) to calibrate fixed setup cost cP
tbo_ub: float         = 3.5    # Max Time Between Orders (periods/lot) to calibrate fixed setup cost cP

main(
    outdir, nb_instances, nb_periods, nb_items, margin_settings, demand_prob,
    use_periodicity, start_in_period, timespan_period,
    cap_factor_lb, cap_factor_ub, tbo_lb, tbo_ub
)