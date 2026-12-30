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
    read_instance_rd_lb: float,
    read_instance_rd_ub: float,
):
    """Generate and serialize a single synthetic robust CLSP instance.

    The instance is constructed in four stages:
      1. **Multi-product marginal demand**: For each reference i in {1, ..., nb_items}
         and period p in {1, ..., T}, draws a Bernoulli activation (with probability
         `demand_prob` in peak quarters and `1 - demand_prob` in off-peak quarters when
         `use_periodicity=True`) plus uniform integer noise in {0, 1}. Products are
         aggregated into a single-item demand profile d_t = sum_i d_{i, t}, D_t = cumsum(d_t).
      2. **Stationary cost parameters**: Draws the reference holding cost
         cI ~ U(1, 10) + margin_settings (truncated to int), and draws backorder penalty cB,
         fixed setup cost cP, and unit selling price bP independently in [cI/2, 3*cI/2]
         (following the relative cost scaling of Portoleau et al. [2]).
      3. **Marginal production capacity bounds (CLSP)**: For each period t, draws the
         per-period production capacity C_t uniformly in
         [int(ub * d_hat_t), int(ub * d_hat_t) + int(lb * d_hat_t)]
         (e.g., [0.8 * d_hat_t, 1.2 * d_hat_t] for lb=0.4, ub=0.8, matching ROADEF 2022 [2]).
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
    read_instance_rd_lb : float
        Relative width factor A/d_hat_t for the marginal capacity sampling interval.
    read_instance_rd_ub : float
        Relative lower-bound factor B/d_hat_t for the marginal capacity sampling interval.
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
        
        # -------------------------------------------------------------------------
        # 2. Stationary cost parameters: cI (holding), cB (backorder), cP (setup), bP (selling price)
        # -------------------------------------------------------------------------
        cI: int = int(random.uniform(1, 10) + margin_settings)
        cB: int = int(random.uniform(cI/2, (3*cI)/2))
        cP: int = int(random.uniform(cI/2, (3*cI)/2))
        bP: int = int(random.uniform(cI/2, (3*cI)/2))
        f.write(f"{cI} {cB} {cP} {bP}\n")

        # -------------------------------------------------------------------------
        # 3. Per-period marginal production capacity upper bounds C_t (CLSP, ROADEF 2022 [2])
        #    Drawn uniformly in [int(ub * d_hat_t), int(ub * d_hat_t) + int(lb * d_hat_t)]
        #    Enforces 0 <= x_t = X_t - X_{t-1} <= C_t * y_t in both BA and KC masters.
        # -------------------------------------------------------------------------
        C = np.zeros(nb_periods, dtype=int)
        
        for t in range(nb_periods):
            if dt[t] == 0:
                C[t] = 0
            else:
                A = int(read_instance_rd_lb * dt[t])
                B = int(read_instance_rd_ub * dt[t])
                C[t] = random.randint(B, B + A)
        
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
         read_instance_rd_lb: float, 
         read_instance_rd_ub: float):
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
    read_instance_rd_lb : float
        Capacity interval width ratio (must satisfy 0 < lb < ub < 1).
    read_instance_rd_ub : float
        Capacity interval lower-bound ratio (must satisfy 0 < lb < ub < 1).
    """
    if (not outdir
            or (type(use_periodicity) is not bool)
            or (type(start_in_period)  is not bool)
            or (nb_instances <= 0) 
            or (nb_periods <= 0) 
            or (nb_items <= 0)
            or (margin_settings <= 0)
            or not (0 < read_instance_rd_lb < read_instance_rd_ub < 1)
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
            generate_random_instance(file_path, nb_periods, nb_items, margin_settings, demand_prob, use_periodicity, start_in_period, timespan_period, read_instance_rd_lb, read_instance_rd_ub)

        print("Succes: Generation complete")


# =====================================================================================
# ============================ EXPERIMENTAL CONFIGURATION =============================
# =====================================================================================

outdir = "toy_instances"
use_periodicity: bool      = True   # Enable quarterly seasonality
start_in_period: bool      = True   # Begin horizon in a high-demand quarter
timespan_period: int       = 13     # Half-cycle duration in weeks (13 weeks = 1 quarter), in (0, nb_periods)
nb_instances: int          = 15     # Number of i.i.d. instances to generate
nb_periods: int            = 52     # Planning horizon T = 52 weeks (1 year)
nb_items: int              = 30     # Number of aggregated product references
margin_settings: int       = 10     # Holding cost cI drawn in [margin_settings + 1, margin_settings + 10)
demand_prob: float         = 0.7    # Peak-period Bernoulli demand probability (off-peak = 1 - demand_prob)
read_instance_rd_lb: float = 0.4    # Relative width A/d_hat_t (yields [0.8 * d_hat_t, 1.2 * d_hat_t] with ub = 0.8)
read_instance_rd_ub: float = 0.8    # Relative lower bound B/d_hat_t of per-period marginal production capacity

main(outdir, nb_instances, nb_periods, nb_items, margin_settings, demand_prob, use_periodicity, start_in_period, timespan_period, read_instance_rd_lb, read_instance_rd_ub)