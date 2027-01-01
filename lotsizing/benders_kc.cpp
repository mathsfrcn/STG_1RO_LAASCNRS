/**
 * =====================================================================================
 * @file        benders_kc.cpp
 * @version     24.5.1
 * @date        October 2026
 *
 * @author      Mathis FRANCINE-HABAS <mathis.francine-habas@alumni.enac.fr>
 * @affiliation LAAS-CNRS (ROC Team) / IRIT-CNRS (ADRIA Team) / ANITI (HEROIC Team) / University of Toulouse - Toulouse, France
 * @author      Tom PORTOLEAU <tom.portoleau@laas.fr>
 * @affiliation LAAS-CNRS (ROC Team) - Toulouse, France
 * @author      Christian ARTIGUES <christian.artigues@laas.fr>
 * @affiliation LAAS-CNRS (ROC Team) / ANITI (HEROIC Team) / University of Toulouse - Toulouse, France
 * @author      Romain GUILLAUME <romain.guillaume@irit.fr>
 * @affiliation IRIT-CNRS (ADRIA Team) / ANITI (HEROIC Team) / University of Toulouse - Toulouse, France
 *
 * @brief       Robust resolution of the Capacitated Lot-Sizing Problem (CLSP) under
 *              budgeted cumulative demand uncertainty via Adversarial Benders (BA)
 *              and Extended Adversarial Benders / Knowledge Compilation (BAE / KC).
 *
 * @details     This program solves the min-max single-item CLSP over a horizon of T periods 
 * 				under a budgeted L1 uncertainty set on cumulative demand:
 *                  U = { D = (D_t)_{t=1..T} : D_t <= D_{t+1},
 *                        D_t in [D_hat_t - Delta_t, D_hat_t + Delta_t],
 *                        ||D - D_hat||_1 <= Gamma }.
 *
 *              It implements and benchmarks:
 *                1. Standard Adversarial Benders / cutting-set methods (BA, BAN,
 *                   BAU_late, BAU_early, BAUD), whose master problem MILP (P_U)
 *                   enumerates an explicit list of scenarios U subseteq U_all.
 *                2. Extended Adversarial Benders / Knowledge Compilation methods
 *                   (KCA [BAE_All], KCF [BAE_Few], KCRDK, KCRDKL, KCU_late, KCU_early,
 *                   KCUD, KCOG, KCOGL), whose master problem MILP (P'_{G'}) encodes
 *                   an exponentially large family of scenarios compactly via node
 *                   potentials on a merged partial budget graph G' = (V, A').
 *                3. Empirical robustness validation via Monte Carlo simulation.
 *
 * @references  [1] T. Portoleau, "Représentations discrètes pour l'ordonnancement et la
 *                  planification robustes", PhD thesis, LAAS-CNRS, Université Toulouse
 *                  Jean Jaurès, June 2022 (Chapter 5).
 *              [2] T. Portoleau, R. Guillaume, and C. Artigues, "Une variante de la
 *                  méthode de Benders adverse pour le problème de lot-sizing robuste
 *                  avec budget d'incertitude", ROADEF 2022, INSA Lyon, Feb. 2022
 *                  (hal-03595446).
 *              [3] R. Guillaume, A. Kasperski, and P. Zieliński, "Production planning
 *                  under demand uncertainty: a budgeted uncertainty approach",
 *                  Operations Research Proceedings 2019, Springer, pp. 431–437, 2020.
 *              [4] A. Mutapcic and S. Boyd, "Cutting-set methods for robust convex
 *                  optimization with pessimizing oracles", Optimization Methods and
 *                  Software, 24(3):381–406, 2009.
 *              [5] M. Francine-Habas, "Amélioration des méthodes de Benders pour un
 *                  problème de planification robuste sous incertitude", Research report,
 *                  LAAS-CNRS / IRIT-CNRS / ANITI, University of Toulouse, 2026.
 *
 * @doi         [To be added upon publication, e.g., 10.xxxx/xxxxx]
 *
 * @copyright   Copyright (c) 2026 LAAS-CNRS.
 *              This code is distributed under the MIT license (or GNU GPLv3).
 *              Any use in an academic context must cite the references above.
 * =====================================================================================
 */

#include <cstddef>
#include <ilcplex/ilocplex.h>
#include <vector>
#include <string>
#include <bits/stdc++.h> 
#include <ctime>
#include <algorithm>
#include <stdlib.h>
#include <cstdlib>
#include <iomanip>
#include <dirent.h>
#include <cmath>
#include <sys/types.h>
#include <thread>
#include <random>
#include <fstream>
#include <sstream>
#include <iostream>
#include <filesystem>
#include <queue>
#include <numeric>
#include <functional>

using namespace std;
using namespace std::chrono;
namespace fs = std::filesystem;

/**
 * @brief Sentinel value representing negative infinity for unreachable nodes
 *        in the longest-path dynamic programming table on the budget graph DAG.
 */
const double NEG_INF = -1e18;

/**
 * @brief CPLEX solver configuration shared identically by BA and KC masters
 *        for reproducible, unbiased scientific benchmarking.
 */
const int    CPLEX_THREADS = 1;       ///< Single-threaded execution to eliminate multi-thread timing noise
const double CPLEX_MIP_GAP = 1e-5;    ///< Tight relative MIP optimality tolerance

/**
 * @brief Computes the Benders convergence tolerance consistent with CPLEX's relative MIPGap.
 * @param obj_val Current master objective value (LB).
 * @return        Absolute convergence tolerance for UB <= LB + tol.
 */
double compute_benders_tol(double obj_val){
	return max(1e-3, 2.0 * CPLEX_MIP_GAP * max(1.0, abs(obj_val)));
}

/**
 * @brief Computes the translation-invariant relaxation threshold for suboptimal scenario pools:
 *            C_relax = LB + tau * (UB - LB) = UB - (1 - tau) * max(0, UB - LB).
 *
 * This threshold is invariant to large additive constants such as cumulative sales revenue (-bP * D_hat_T), 
 * guaranteeing that for any tau in (0, 1], every retained terminal node strictly violates the current 
 * master lower bound LB.
 *
 * @param lb_cost Current master objective value (LB).
 * @param ub_cost Exact adversarial worst-case cost (UB).
 * @param tau     Relaxation parameter in [0, 1] (tau = 1 retains only optimal terminal nodes).
 * @return        Relaxation threshold C_relax in [LB, UB] (or UB if UB <= LB).
 */
double compute_relaxation_bound(double lb_cost, double ub_cost, double tau){
	double gap = max(0.0, ub_cost - lb_cost);
	return ub_cost - (1.0 - tau) * gap;
}

// =====================================================================================
// ================================= DATA STRUCTURES ===================================
// =====================================================================================

/**
 * @brief Problem instance for the robust single-item Capacitated Lot-Sizing Problem (CLSP)
 *        under budgeted cumulative demand uncertainty (see [1], Sec. 5.1; [3]).
 *
 * @note  In C++, time periods t in {1, ..., T} are 0-indexed as indices [0 .. T-1].
 *        All cost parameters are stationary (independent of the time period t).
 */
struct Instance{
	int T;                  ///< Planning horizon length (number of time periods)
	int cI;                 ///< Unit inventory holding cost applied to surplus $I_t$
	int cB;                 ///< Unit backorder / shortage penalty applied to unmet demand $B_t$
	int cP;                 ///< Fixed setup cost incurred at period t whenever $y_t = 1$
	int bP;                 ///< Unit selling price applied to satisfied demand $s_t$
	int Gamma;              ///< Global L1 uncertainty budget ($||D - D_hat||_1 <= \Gamma$)
	vector<double> deltat;  ///< Maximum cumulative demand deviation $\Delta_t >= 0$ at each period (size T)
	vector<double> Dt;      ///< Nominal cumulative demand $D_hat_t = \sum_{k=1}^t d_hat_k$ (size T)
	vector<double> dt;      ///< Nominal marginal demand d_hat_t per period (size T)
	vector<double> cap;     ///< Per-period marginal production capacity upper bounds C_t (size T, CLSP)
};

/**
 * @brief Production plan returned by a Benders master problem (BA or KC).
 */
struct Solution{
	Instance inst;          ///< Copy of the underlying problem instance
	vector<double> Xt;      ///< Cumulative production plan $X_t = \sum_{k=1}^t x_k$ (size T)
	vector<double> xt;      ///< Marginal production quantities $x_t = X_t - X_{t-1}$ (size T)
	vector<int> Yt;         ///< Binary setup decisions $y_t\in \{0, 1\}$ (1 iff production occurs at t, size T)
	double obj_val;         ///< Optimal master objective value (current lower bound LB)
};

/**
 * @brief Input structure for the adversarial subproblem (Adv) for a fixed production plan.
 * @note  Retained for structural symmetry with Solution_ADV; current subproblems take Solution directly.
 */
struct Instance_ADV{
	int T, cI, cB, cP, bP;  ///< Horizon and stationary cost parameters
	int Gamma;              ///< Global uncertainty budget Gamma
	vector<double> deltat;  ///< Local maximum deviations $\Delta_t$ (size T)
	vector<double> Xt;      ///< Fixed cumulative production plan $X_t$ (size T)
	vector<double> xt;      ///< Fixed marginal production plan $x_t$ (size T)
};

/**
 * @brief Output structure of a standard adversarial subproblem (Adv) returning an explicit scenario.
 */
struct Solution_ADV{
	Instance_ADV inst;      ///< Associated adversarial instance metadata (optional)
	vector<double> Dt;      ///< Worst-case cumulative demand scenario $D = (D_1, ..., D_T) \in U$ (size T)
	vector<double> dt;      ///< Corresponding marginal demand vector (optional, size T)
};

/**
 * @brief Aggregated execution metrics and optimal solution returned by a Benders run.
 */
struct Benders_Result{
	int iter;                   ///< Total number of Benders iterations (1 = initial master + 1st subproblem)
	double time;                ///< Total wall-clock runtime (seconds)
	double time_master;         ///< Cumulative CPU/wall time spent solving master MILPs (seconds)
	double time_subproblem;     ///< Cumulative wall time spent in adversarial subproblems (seconds)
	double obj_value;           ///< Final robust objective value (min-max cost)
	Solution final_solution;    ///< Final robust production plan X* and setup vector Y*
};

/**
 * @brief Directed arc decision ($v_{t-1, i} -> v_{t, j}$) in the layered budget graph $G = (V, A)$.
 *
 * Each transition consumes (j - i) units of uncertainty budget at period t in {1, ..., T},
 * subject to $0 <= j - i <= \Delta_t$, and specifies the adversarial attack direction:
 *   - type == 0 (overstocking attack): downward demand shift D_t = D_hat_t - (j - i)
 *   - type == 1 (backordering attack): upward demand shift   D_t = D_hat_t + (j - i)
 */
struct Arc_Decision{
	int t;      ///< Target time layer t in {1, ..., T}
	int i;      ///< Cumulative budget consumed up to period t - 1 ($0 <= i <= \Gamma$)
	int j;      ///< Cumulative budget consumed up to period t     ($i <= j <= \Gamma$)
	int type;   ///< Attack type: 0 = overstocking (downward shift), 1 = backordering (upward shift)

	/// Equality operator used for path comparison.
	bool operator == (const Arc_Decision& other) const{
		return (t == other.t && i == other.i && j == other.j && type == other.type);
	}
};

/// A full scenario path from source $v_0$ to layer T, ordered chronologically from $t = 1$ to T.
typedef vector<Arc_Decision> Path;

/**
 * @brief Scenario extraction strategies for standard (non-factorized) Adversarial Benders (BAO).
 *
 * These methods inject explicit demand scenario vectors into the primal master MILP (P_U),
 * serving as non-factorized baselines against their Knowledge Compilation counterparts [5].
 */
enum class BAO_Method{
	BAN,        ///< Extracts up to N worst-case / relaxed scenarios via DFS
	BAU_late,   ///< Extracts 1 optimal scenario maximizing late budget consumption (counterpart of KCU_late)
	BAU_early,  ///< Extracts 1 optimal scenario maximizing early budget consumption (counterpart of KCU_early)
	BAUD,       ///< Extracts up to 2 temporally extreme optimal scenarios (late + early, counterpart of KCUD)
};

/**
 * @brief Subgraph extraction strategies for Extended Adversarial Benders / Knowledge Compilation (BAE / KC).
 *
 * All variants return a partial budget graph $G'' = (V, A'')$ merged into the master graph $G'$
 * via $Merge(G', G'') = (V, A' union A'')$ and solved with the potential-based MILP $P'_{G'}$ [1, 5].
 */
enum class KC_Method{
	KC,         ///< Portoleau's BAE_All (p_few >= 1) or BAE_Few (p_few = 1/T) [1, 2]
	KCRDK,      ///< 1 optimal path + (N - 1) random paths from the relaxed pool [C_relax, C]
	KCRDKL,     ///< Lexicographical random sampling: prioritize P_opt, then complete from P_cand
	KCU_late,   ///< Greedy extraction of 1 optimal path consuming budget as late as possible
	KCU_early,  ///< Greedy extraction of 1 optimal path consuming budget as early as possible
	KCUD,       ///< Greedy extraction of 2 temporally extreme optimal paths (late + early)
	KCOG,       ///< 1 optimal path + (N - 1) MaxMin L1-orthogonal paths from relaxed pool
	KCOGL,      ///< Lexicographical MaxMin L1-orthogonal selection: P_opt first, then P_cand
};

/**
 * @brief Statistical summary produced by Monte Carlo robustness validation (see [5], Sec. 6.4).
 */
struct MonteCarlo_Result{
	double mean_cost;               ///< Empirical expected average cost (EAC_hat) over N_MC scenarios
	double std_dev;                 ///< Empirical standard deviation (sigma_hat) of simulated costs
	double ci_lower;                ///< Lower bound of the 95% confidence interval (CLT / Slutsky)
	double ci_upper;                ///< Upper bound of the 95% confidence interval (CLT / Slutsky)
	double worst_case_simulated;    ///< Maximum cost observed across all simulated scenarios (WCS <= TWC)
};

// =====================================================================================
// ==================== DISTANCE METRIC, DFS EXTRACTION & EXPORT =======================
// =====================================================================================

/**
 * @brief Computes the Manhattan (L1) distance between two scenario paths in budget-consumption space.
 *
 * Evaluates the divergence between two paths A and B of length T based on their per-period
 * marginal uncertainty budget expenditure $\delta_t = j_t - i_t >= 0$ (see [5], Sec. 5.4.3):
 *     d_L1(A, B) = sum_{t=1}^T |delta_t^A - delta_t^B|.
 *
 * @note  The metric operates on unsigned marginal budget shifts (j - i), which is directly
 *        aligned with the untyped potential formulation P'_{G'} (Portoleau [1]) where each
 *        active arc simultaneously covers both upward and downward demand shifts.
 *
 * @param pathA First scenario path (size T).
 * @param pathB Second scenario path (size T).
 * @return      Non-negative integer L1 distance between pathA and pathB (0 if sizes differ).
 *
 * @complexity  O(T)
 */
int calculate_L1_distance(const Path& pathA, const Path& pathB){
	if(pathA.size() != pathB.size()) return 0;

	int sum_diff = 0;

	for(size_t k = 0; k < pathA.size(); k++){
		int delta_A = pathA[k].j - pathA[k].i;
		int delta_B = pathB[k].j - pathB[k].i;
		sum_diff += abs(delta_A - delta_B); 	// Local marginal budget difference |delta_t^A - delta_t^B|
	}

	return sum_diff;
}

/**
 * @brief Deterministic recursive Depth-First Search (DFS) backtracking to extract
 *        Bellman-optimal paths ending at a given state $(t, j)$ in the budget graph DAG.
 *
 * Traverses the layered budget graph G backwards from period t down to the unique source
 * $v_0 = (0, 0)$, exploring feasible predecessors $i \in [0, i_{\text{end}}]$ in deterministic
 * ascending order and following only reachable states $(t - 1, i)$ satisfying the Bellman
 * optimality condition within tolerance `eps`:
 *     $|pi_{t, j} - (pi_{t-1, i} + c_{t-1, i, t, j}^{(\text{type})})| < eps$.
 *
 * Zero-deviation deduplication (`j == i`):
 *   When no budget is consumed at period t ($D_t^- = D_t^+ = \hat{D}_t$), Type 0 and Type 1
 *   arcs correspond to the exact same demand realization. Whenever both match (e.g., when
 *   $X_t = \hat{D}_t$), only a single branch (Type 0) is explored to prevent a $2^T$ explosion
 *   of duplicate clones that would saturate the pool limit `target_limit`.
 *
 * Because each transition $(i, \text{type})$ is visited at most once in a single deterministic
 * pass from a given terminal node $(T, j)$, every extracted path is structurally unique by
 * construction without requiring an auxiliary deduplication set.
 *
 * @param t            Current time layer t in {0, ..., T}.
 * @param j            Current cumulative budget state j in {0, ..., Gamma}.
 * @param pi_value     Forward DP potential table pi[t][j].
 * @param costs        4D arc cost tensor costs[t][i][j][type].
 * @param sol          Fixed master production plan (providing Delta_t).
 * @param current_path Working stack of arcs along the current DFS branch.
 * @param all_paths    Output vector appended with extracted chronological paths (from t = 1 to T).
 * @param target_limit Upper bound on `all_paths.size()` at which the DFS stops immediately.
 * @param eps          Numerical tolerance for Bellman equality checks.
 *
 * @complexity         O((target_limit - |all_paths_init|) * T * Gamma)
 */
void extract_paths_dfs(
			int t,
			int j,
			const vector<vector<double> >& pi_value,
			const vector<vector<vector<vector<double> > > >& costs,
			const Solution& sol,
			Path& current_path,
			vector<Path>& all_paths,
			int target_limit,
			double eps){

	if((int)all_paths.size() >= target_limit){
		return;
	}

	// Base case: reached source node v_0 = (0, 0); reverse branch to restore chronological order (1 .. T)
	if(t == 0){
		Path reversed_path = current_path;
		reverse(reversed_path.begin(), reversed_path.end());
		all_paths.push_back(reversed_path);
		return;
	}

	// Explore reachable Bellman-optimal predecessors in deterministic ascending order (i = 0 .. i_end)
	int i_end = (t == 1) ? 0 : j;
	for(int i = 0; i <= i_end; i++){
		if((int)all_paths.size() >= target_limit) break;
		if(pi_value[t-1][i] <= NEG_INF / 2.0) continue;
		if(j <= i + sol.inst.deltat[t-1]){
			bool match0 = (abs(pi_value[t][j] - (pi_value[t-1][i] + costs[t][i][j][0])) < eps);
			bool match1 = (abs(pi_value[t][j] - (pi_value[t-1][i] + costs[t][i][j][1])) < eps);

			if(match0){
				Arc_Decision arc = {t, i, j, 0};
				current_path.push_back(arc);
				extract_paths_dfs(t-1, i, pi_value, costs, sol, current_path, all_paths, target_limit, eps);
				current_path.pop_back();
			}

			// Zero-deviation deduplication: when j == i, Type 0 and Type 1 produce the exact same demand D_t = D_hat_t
			if(match1 && !(j == i && match0) && (int)all_paths.size() < target_limit){
				Arc_Decision arc = {t, i, j, 1};
				current_path.push_back(arc);
				extract_paths_dfs(t-1, i, pi_value, costs, sol, current_path, all_paths, target_limit, eps);
				current_path.pop_back();
			}
		}
	}
}

/**
 * @brief Deterministically extracts up to `limit_number_paths` unique paths distributed
 *        equitably across a set of distinct qualifying terminal nodes `terminals` at layer T.
 *
 * Prevents terminal starvation (where the first terminal node alone saturates the entire DFS
 * limit L) by partitioning the remaining path budget evenly across the remaining terminals:
 *     term_quota = ceil(remaining_budget / remaining_terminals)
 * and automatically redistributing any unused quota from sparse terminals to subsequent ones.
 *
 * Properties:
 *   - Purely deterministic: introduces no randomness into deterministic heuristics (KCOG, KCOGL, BAN).
 *   - Duplicate-free by construction: distinct terminal nodes j at layer T produce disjoint path
 *     sets, and each terminal is traversed once by a single deterministic DFS pass.
 *   - Convergence-safe: when called on `opt_terminals` (non-empty), `out_paths[0]` is guaranteed
 *     to be a strictly Bellman-optimal worst-case path.
 *
 * @param terminals          Distinct qualifying terminal budget indices j in {0, ..., Gamma} at layer T.
 * @param pi_value           Forward DP potential table pi[t][j].
 * @param costs              4D arc cost tensor costs[t][i][j][type].
 * @param sol                Fixed master production plan.
 * @param out_paths          Output vector appended with up to `limit_number_paths` unique paths.
 * @param limit_number_paths Maximum number of new paths L to append to `out_paths`.
 * @param eps                Numerical tolerance for Bellman equality checks.
 *
 * @complexity               O(limit_number_paths * T * Gamma)
 */
void extract_paths_from_terminals(
		const vector<int>& terminals,
		const vector<vector<double> >& pi_value,
		const vector<vector<vector<vector<double> > > >& costs,
		const Solution& sol,
		vector<Path>& out_paths,
		int limit_number_paths,
		double eps){

	if(terminals.empty() || limit_number_paths <= 0) return;

	Path current_path_buffer;
	int total_target = (int)out_paths.size() + limit_number_paths;
	int K = (int)terminals.size();

	for(int idx = 0; idx < K; idx++){
		int remaining_budget = total_target - (int)out_paths.size();
		if(remaining_budget <= 0) break;

		int remaining_terms = K - idx;
		int term_quota = max(1, (remaining_budget + remaining_terms - 1) / remaining_terms);
		int term_cap = min(total_target, (int)out_paths.size() + term_quota);

		extract_paths_dfs(sol.inst.T, terminals[idx], pi_value, costs, sol, current_path_buffer, out_paths, term_cap, eps);
	}
}

/**
 * @brief Exports the complete budget graph G = (V, A) and highlighted partial subgraph G''
 *        to a timestamped JSON file under `graph_visualization/` for visual inspection.
 *
 * Serializes horizon T, budget Gamma, all node potentials pi[t][b], and all feasible
 * transitions (source, target, attack type, arc cost, and membership flag `is_worst`).
 *
 * @param sol      Current master solution (providing T, Gamma, and Delta_t).
 * @param pi_value DP node potential matrix pi[t][b].
 * @param costs    4D arc cost tensor costs[t][i][j][type].
 * @param arcbool  4D binary indicator tensor of arcs selected in the partial budget graph.
 *
 * @complexity     O(T * Gamma^2)
 */
void export_budget_graph_json(
		const Solution& sol, 
		const vector<vector<double> >& pi_value, 
		const vector<vector<vector<vector<double> > > >& costs, 
		const vector<vector<vector<vector<int> > > >& arcbool){

	auto t_now = std::time(nullptr);
	auto tm = *std::localtime(&t_now);

	ostringstream oss;
	oss << "graph_visualization/benders_graph_output_" << put_time(&tm, "%Y-%m-%d_%H%M") << ".json";

	ofstream output(oss.str());

	if(!output.is_open()){
		cerr << "Error: The folder 'graph_visualization' doesn't exist" << endl;
		return;
	}

	output << "{\n";
	output << "  \"T\": " << sol.inst.T << ",\n";
	output << "  \"Gamma\": " << sol.inst.Gamma << ",\n";
	
	// Nodes export
	output << "  \"nodes\": [\n";
	bool first_node = true;
	for(int t = 0; t < sol.inst.T+2; t++){
		for(int b = 0; b < sol.inst.Gamma+1; b++){
			if(!first_node) output << ",\n";
			output << "    {\"id\": \"" << t << "_" << b << "\", \"t\": " << t << ", \"b\": " << b << ", \"pi\": " << pi_value[t][b] << "}";
			first_node = false;
		}
	}

	output << "\n  ],\n";
	
	// Arcs export
	output << "  \"links\": [\n";
	bool first_arc = true;
	for(int t = 1; t < sol.inst.T+2; t++){
		for(int i = 0; i < sol.inst.Gamma+1; i++){
			if(t == sol.inst.T + 1){
				for(int type = 0; type < 2; type++){
					if(!first_arc) output << ",\n";
					int is_worst = arcbool[t][i][0][type];
					output << "    {\"source\": \"" << t-1 << "_" << i << "\", \"target\": \"" << t << "_0\", \"type\": " << type << ", \"cost\": 0, \"is_worst\": " << is_worst << "}";
					first_arc = false;
				}
				continue;
			}
			if(t == 1 && i != 0) continue;
			for(int j = i; j < sol.inst.Gamma+1; j++){
				if(j > i + sol.inst.deltat[t-1]) continue;
				for(int type = 0; type < 2; type++){
					if(!first_arc) output << ",\n";
					double cost = costs[t][i][j][type];
					int is_worst = arcbool[t][i][j][type];
					output << "    {\"source\": \"" << t-1 << "_" << i << "\", \"target\": \"" << t << "_" << j << "\", \"type\": " << type << ", \"cost\": " << cost << ", \"is_worst\": " << is_worst << "}";
					first_arc = false;
				}
			}
		}
	}

	output << "\n  ]\n}\n";
	output.close();
}

// =====================================================================================
// ============================== MISCELLANEOUS UTILITIES ==============================
// =====================================================================================

/**
 * @brief Prints a vector of double-precision values to stdout.
 * @param v Input vector to display.
 */
void display_vector_double(const vector<double>& v){
	for(size_t i = 0; i < v.size(); ++i){
		cout << v[i] << " ";
	}

	cout << endl;
}

/**
 * @brief Prints a vector of integers to stdout.
 * @param v Input vector to display.
 */
void display_vector_int(const vector<int>& v){
	for(size_t i = 0; i < v.size(); ++i){
		cout << v[i] << " ";
	}

	cout << endl;
}

/**
 * @brief Converts a boolean flag to its binary string representation ("1" or "0").
 * @param b Boolean value.
 * @return  "1" if b is true, "0" otherwise.
 */
string BoolToString(bool b){
	return b ? "1" : "0";
}

// =====================================================================================
// ============================ INSTANCE LOADING & PARSING =============================
// =====================================================================================

/**
 * @brief Converts a marginal per-period sequence (e.g., $d_t$ or $x_t$) into its cumulative
 *        prefix-sum sequence ($D_t = \sum_{k=1}^t d_k$ or $X_t = \sum_{k=1}^t x_k)$.
 *
 * @param data Marginal per-period values (size T).
 * @return     Cumulative values (size T).
 * @complexity O(T)
 */
vector<double> standardToCumul(const vector<double>& data){
	vector<double> cumul;
	double tmp = 0.0;

	for(size_t i = 0; i < data.size(); i++){
		tmp += data[i];
		cumul.push_back(tmp);
	}

	return cumul;
}

/**
 * @brief Converts a cumulative sequence (e.g., $D_t$ or $X_t$) back into marginal per-period
 *        increments ($d_1 = D_1$, $d_t = D_t - D_{t-1} for t >= 2$).
 *
 * @param data Cumulative values (size T).
 * @return     Marginal per-period values (size T).
 * @complexity O(T)
 */
vector<double> cumulToStandard(const vector<double>& data){
	vector<double> stand;
	if(data.empty()) return stand;
	stand.push_back(data[0]);

	for(size_t i = 1; i < data.size(); i++){
		stand.push_back(data[i] - data[i-1]);
	}

	return stand;
}

/**
 * @brief Reads a multi-product CSPLib/PSPLib-formatted lot-sizing instance and aggregates
 *        all products into a single-item CLSP with fixed default cost parameters.
 *
 * Sets cI = 3, cB = 6, cP = 3, bP = 10, and Delta_t = floor(D_hat_t / 2).
 * Note: cumulative capacity bounds inst.X are not populated by this reader.
 *
 * @param filename Path to the instance text file.
 * @param budget   Global uncertainty budget Gamma.
 * @return         Populated Instance struct.
 */
Instance read_instance_psplib(string filename, int budget){
	ifstream file(filename.c_str());
	Instance inst;
	int nbProd;
	int tmp;

	if(!file){
		cout << "Error: Problem with file" << endl;
		exit(-1);
	} 

	file >> inst.T;
	file >> nbProd;
	inst.dt.resize(inst.T, 0.0);

	for(int i = 0; i < nbProd; i++){
		for(int j = 0; j < inst.T; j++){
			file >> tmp;
			inst.dt[j] += tmp;
		}
	}

	inst.Dt = standardToCumul(inst.dt);
	inst.cI = 3; 	// Stock cost
	inst.cB = 6;	// Backorder cost
	inst.cP = 3;	// Production cost
	inst.bP = 10; 	// Selling price
	inst.Gamma = budget;
	inst.deltat.resize(inst.T);
	inst.cap.resize(inst.T);

	for(int t = 0; t < inst.T; t++){
		inst.deltat[t] = int(inst.Dt[t] / 2.0);
		inst.cap[t] = inst.dt[t];
	}

	file.close();

	return inst;
}

/**
 * @brief Reads the small hand-worked didactic instance used to trace and verify
 *        Adversarial Benders iterations analytically (see [5], Annex T).
 *
 * Fixes stationary costs (cI = 1, cB = 2, cP = 0, bP = 10), deviations
 * (Delta_1 = 1, Delta_t = 2 for t >= 2), and cumulative capacity bounds X_bar_t = D_hat_t.
 *
 * @param filename Path to the parsed didactic instance file.
 * @param budget   Global uncertainty budget Gamma (typically Gamma = 2).
 * @return         Populated Instance struct.
 */
Instance read_hand_instance(string filename, int budget){
	ifstream file(filename.c_str());
	Instance inst;
	int nbProd;
	int tmp;

	if(!file){
		cout << "Error: Problem with file" << endl;
		exit(-1);
	} 

	file >> inst.T;
	file >> nbProd;
	inst.dt.resize(inst.T, 0.0);

	for(int i = 0; i < nbProd; i++){
		for(int j = 0; j < inst.T; j++){
			file >> tmp;
			inst.dt[j] += tmp;
		}
	}
	
	inst.Dt = standardToCumul(inst.dt);
	inst.cI = 1; 	// Stock cost
	inst.cB = 2; 	// Backorder cost
	inst.cP = 0;	// Production cost
	inst.bP = 10; 	// Selling price
	inst.Gamma = budget;
	inst.deltat.resize(inst.T);
	inst.cap.resize(inst.T);

	for(int t = 0; t < inst.T; t++){
		if(t == 0){
			inst.deltat[t] = 1;
		} else{
			inst.deltat[t] = 2;
		}
		inst.cap[t] = inst.dt[t];
	}

	file.close();

	return inst;
}

/**
 * @brief Reads a synthetic lot-sizing instance generated by `generate_random_instances.py`.
 *
 * File format:
 *   - Line 1: T (number of periods)
 *   - Line 2: nbProd (number of product references, aggregated into a single item as in [1])
 *   - Next nbProd lines: marginal demand matrix (nbProd x T)
 *   - Next line: stationary costs (cI, cB, cP, bP)
 *   - Next line: per-period marginal capacity bounds C_t (length T)
 *   - Optional final line: pre-generated maximum deviations Delta_t (length T), independent of Gamma
 *
 * If the optional Delta_t line is absent (legacy instance files), a deterministic fallback
 * draws integer deviations Delta_t uniformly in [0, max_delta] using a filename-seeded PRNG,
 * enforcing the non-overlapping interval condition (see [2, 3]):
 *     D_hat_t + Delta_t <= D_hat_{t+1} - Delta_{t+1}   (forall t in {1, ..., T-1}),
 * which guarantees monotonicity (D_t <= D_{t+1}) for every path in the budget graph G.
 *
 * @param filename Path to the generated instance text file.
 * @param budget   Global uncertainty budget Gamma.
 * @return         Populated Instance struct.
 */
Instance read_instance_py(string filename, int budget){
	ifstream file(filename.c_str());
	Instance inst;
	int nbProd;
	int tmp;

	if(!file){
		cout << "Error: Problem with file" << endl;
		exit(-1);
	} 

	file >> inst.T;
	file >> nbProd;
	inst.dt.resize(inst.T, 0.0);

	for(int i = 0; i < nbProd; i++){
		for(int j = 0; j < inst.T; j++){
			file >> tmp;
			inst.dt[j] += tmp; 
		}
	}
	
	inst.Dt = standardToCumul(inst.dt);					// Deterministic calculation of Dt
	file >> inst.cI >> inst.cB >> inst.cP >> inst.bP;	// Read parameters
	inst.Gamma = budget;

	inst.cap.resize(inst.T);							// Read per-period marginal capacity bounds C_t
	for(int t = 0; t < inst.T; t++){
		file >> inst.cap[t];
	}

	// Fallback for legacy instance files without deltat line: deterministic draw guaranteeing Dt[t] + deltat[t] <= Dt[t+1] - deltat[t+1]
	inst.deltat.resize(inst.T);
	bool has_deltat = true;
	for(int t = 0; t < inst.T; t++){
		if(!(file >> inst.deltat[t])){
			has_deltat = false;
			break;
		}
	}

	if(!has_deltat){
		mt19937 rng(static_cast<unsigned int>(std::hash<string>{}(filename)));
		for(int t = 0; t < inst.T; t++){
			int max_delta = 0;
			if(inst.T == 1){
				max_delta = static_cast<int>(inst.dt[0]);
			} else if(t == 0){
				max_delta = min(static_cast<int>(inst.dt[0]), static_cast<int>(inst.dt[1]) / 2);
			} else if(t == inst.T - 1){
				max_delta = static_cast<int>(inst.dt[t]) / 2;
			} else{
				max_delta = min(static_cast<int>(inst.dt[t]), static_cast<int>(inst.dt[t + 1])) / 2;
			}
			if(max_delta <= 0){
				inst.deltat[t] = 0;
			} else{
				uniform_int_distribution<int> dist(0, max_delta);
				inst.deltat[t] = dist(rng);
			}
		}
	}

	file.close();
	
	return inst;
}

/**
 * @brief Reads a base demand file and randomizes costs, capacities, and local uncertainty
 *        bounds on the fly (alternative to Python pre-generation).
 *
 * Draws stationary costs uniformly in [10, 19] (following [1], Sec. 5.5.1), cumulative
 * capacities in [ub * D_hat_t, (ub + lb) * D_hat_t], and non-overlapping deviations Delta_t
 * ensuring D_hat_t + Delta_t <= D_hat_{t+1} - Delta_{t+1}.
 *
 * @param filename            Path to the base demand file.
 * @param budget              Global uncertainty budget Gamma.
 * @param read_instance_rd_lb Relative width parameter for cumulative capacity sampling.
 * @param read_instance_rd_ub Relative base fraction for cumulative capacity sampling.
 * @return                    Populated randomized Instance struct.
 */
Instance read_instance_randomized(string filename, int budget, double read_instance_rd_lb, double read_instance_rd_ub){
	ifstream file(filename.c_str());
	Instance inst;
	int nbProd;
	int tmp;

	if(!file){
		cout << "Error: Problem with file" << endl;
		exit(-1);
	} 

	file >> inst.T;
	file >> nbProd;
	inst.dt.resize(inst.T, 0.0);

	for(int i = 0; i < nbProd; i++){				// For each reference
		for(int j = 0; j < inst.T; j++){			// During the period
			file >> tmp;
			inst.dt[j] += tmp + int(rand() % 2);
		}
	}
	
	inst.Dt = standardToCumul(inst.dt);
	inst.cB = rand() % 10 + 10; // Backorder cost
	inst.cI = rand() % 10 + 10; // Stock cost
	inst.cP = rand() % 10 + 10;	// Production cost
	inst.bP = rand() % 10 + 10; // Selling price
	inst.Gamma = budget;

	// Delta_t drawn uniformly guaranteeing non-overlapping intervals (Dt[t] + deltat[t] <= Dt[t+1] - deltat[t+1])
	inst.deltat.resize(inst.T);
	for(int t = 0; t < inst.T; t++){
		int max_delta = 0;
		if(inst.T == 1){
			max_delta = static_cast<int>(inst.dt[0]);
		} else if(t == 0){
			max_delta = min(static_cast<int>(inst.dt[0]), static_cast<int>(inst.dt[1]) / 2);
		} else if(t == inst.T - 1){
			max_delta = static_cast<int>(inst.dt[t]) / 2;
		} else{
			max_delta = min(static_cast<int>(inst.dt[t]), static_cast<int>(inst.dt[t + 1])) / 2;
		}
		if(max_delta <= 0){
			inst.deltat[t] = 0;
		} else{
			inst.deltat[t] = rand() % (max_delta + 1);
		}
	}

	inst.cap.resize(inst.T);
	for(int t = 0; t < inst.T; t++){
		if(inst.dt[t] == 0){
			inst.cap[t] = 0;
		} else{
			int A = int(read_instance_rd_lb * inst.dt[t]);
			int B = int(read_instance_rd_ub * inst.dt[t]);
			inst.cap[t] = B + (rand() % (A + 1));
		}
	}

	file.close();
	
	return inst;
}

/**
 * @brief Returns a value copy of an Instance struct (legacy helper).
 * @param inst Source instance.
 * @return     Copy of inst.
 */
Instance duplicate_instance(Instance inst){
	return inst;
}

// =====================================================================================
// ==================== BUDGET GRAPH, FORWARD DP & GRAPH OPERATIONS ====================
// =====================================================================================

/**
 * @brief Computes the arc cost tensor c[t][i][j][type] of the layered budget graph G = (V, A)
 *        for a given fixed production plan (X, Y) (see [1], Def. 5; [3]).
 *
 * The budget graph G has T + 2 layers:
 *   - Layer 0: unique source node v_0 = (0, 0)
 *   - Layers t in {1, ..., T}: Gamma + 1 budget states v_{t, j} (0 <= j <= Gamma)
 *   - Layer T + 1: unique sink node v_{T+1} = (T+1, 0)
 *
 * A transition arc (v_{t-1, i} -> v_{t, j}) exists iff 0 <= j - i <= Delta_t (with i = 0 at t = 1),
 * representing the consumption of (j - i) budget units at period t. Its cost is split into two
 * attack directions whose maximum equals the arc weight c_{t-1, i, t, j} of [1], Def. 5:
 *   - For 1 <= t <= T - 1:
 *       type 0 (overstocking, D_t = D_hat_t - (j-i)): cI * (X_t - (D_hat_t - (j-i))) + cP * y_t
 *       type 1 (backordering, D_t = D_hat_t + (j-i)): cB * (D_hat_t + (j-i) - X_t)   + cP * y_t
 *   - For t = T (incorporating total cumulative sales revenue -bP * min(D_T, X_T)):
 *       type 0 (overstocking, min = D_T): cI * (X_T - (D_hat_T - (j-i))) - bP * (D_hat_T - (j-i)) + cP * y_T
 *       type 1 (backordering, min = X_T): cB * (D_hat_T + (j-i) - X_T)   - bP * X_T               + cP * y_T
 *   - For t = T + 1 (arcs v_{T, i} -> v_{T+1}):
 *       cost = 0 for all 0 <= i <= Gamma.
 *
 * @param sol Fixed master production plan (X, Y) and associated problem instance.
 * @return    4D tensor of shape [T+2][Gamma+1][Gamma+1][2] containing all arc costs.
 *
 * @complexity Time and space: O(T * Gamma^2)
 */
vector<vector<vector<vector<double> > > > budget_graph_cost(const Solution& sol){
	vector<vector<vector<vector<double> > > > costs;
	costs.resize(sol.inst.T+2);

	for(int t = 1; t < sol.inst.T+2; t++){
		costs[t].resize(sol.inst.Gamma+1);
		for(int i = 0; i < sol.inst.Gamma+1; i++){
			costs[t][i].resize(sol.inst.Gamma+1);
			for(int j = 0; j < sol.inst.Gamma+1; j++){
				costs[t][i][j].resize(2, 0.0);
				if(t <= sol.inst.T && j <= i + sol.inst.deltat[t-1] && j >= i){
					if(t < sol.inst.T){
						costs[t][i][j][0] = sol.inst.cI*(sol.Xt[t-1]-(sol.inst.Dt[t-1]-(j-i))) + sol.inst.cP*sol.Yt[t-1];	// Cost of Inventory (Type 0)
						costs[t][i][j][1] = sol.inst.cB*(sol.inst.Dt[t-1]+(j-i)-sol.Xt[t-1]) + sol.inst.cP*sol.Yt[t-1];		// Cost of Backorders (Type 1)
					} else if(t == sol.inst.T){						
						costs[t][i][j][0] = sol.inst.cI*(sol.Xt[t-1]-(sol.inst.Dt[t-1]-(j-i))) - sol.inst.bP*(sol.inst.Dt[t-1]-(j-i)) + sol.inst.cP*sol.Yt[t-1];
						costs[t][i][j][1] = sol.inst.cB*(sol.inst.Dt[t-1]+(j-i)-sol.Xt[t-1]) - sol.inst.bP*sol.Xt[t-1] + sol.inst.cP*sol.Yt[t-1];
					}
				}
			}

			if(t == sol.inst.T+1){
				costs[t][i][0][0] = 0.0;
				costs[t][i][0][1] = 0.0;
			}
		}
	}

	return costs;
}

/**
 * @brief Executes the forward longest-path dynamic programming pass on the budget graph G = (V, A)
 *        (shared by all BA, BAO, and KC/BAE adversarial subproblems; see [1], Sec. 5.3.2 & Alg. 10; [3]).
 *
 * Computes the Bellman recursion over the layered DAG from source v_0 = (0, 0) to sink v_{T+1}:
 *   - Initialization: pi[0][0] = 0, and pi[t][j] = NEG_INF for all other states.
 *   - Transition (t = 1 .. T, 0 <= j <= Gamma):
 *       pi[t][j] = max_{i <= j, j - i <= Delta_t} ( pi[t-1][i] + max(costs[t][i][j][0], costs[t][i][j][1]) ),
 *     with i restricted to {0} at t = 1 so that every path originates strictly at v_0 = (0, 0).
 *   - Sink potential: pi[T+1][0] = max_{0 <= i <= Gamma} pi[T][i].
 *
 * Under integer instance data and non-overlapping demand intervals, pi[T+1][0] equals the exact
 * worst-case cost max_{D in U} Cost(X, D) over the continuous uncertainty polytope U [3].
 *
 * @param sol      Fixed master production plan (X, Y) and instance parameters.
 * @param costs    Precomputed 4D arc cost tensor from budget_graph_cost().
 * @param pi_value Output 2D table of size [T+2][Gamma+1] storing longest-path potentials pi[t][j].
 * @return         Worst-case adversarial objective value ub_cost = pi[T+1][0] (current upper bound UB).
 *
 * @complexity     O(T * Gamma^2)
 */
double compute_forward_dp(
		const Solution& sol,
		const vector<vector<vector<vector<double> > > >& costs,
		vector<vector<double> >& pi_value){

	pi_value.assign(sol.inst.T + 2, vector<double>(sol.inst.Gamma + 1, NEG_INF));
	pi_value[0][0] = 0.0;	// Unique source node v_0 at period 0, budget 0

	for(int t = 1; t < sol.inst.T + 1; t++){
		for(int j = 0; j < sol.inst.Gamma + 1; j++){
			double best = NEG_INF;
			int i_end = (t == 1) ? 0 : j;	// At t=1, only arcs from source (0, 0) exist
			for(int i = 0; i <= i_end; i++){
				if(pi_value[t-1][i] <= NEG_INF / 2.0) continue;
				if(j <= i + sol.inst.deltat[t-1]){
					double c0 = pi_value[t-1][i] + costs[t][i][j][0];
					double c1 = pi_value[t-1][i] + costs[t][i][j][1];
					if(c0 > best) best = c0;
					if(c1 > best) best = c1;
				}
			}
			pi_value[t][j] = best;
		}
	}

	double ub_cost = NEG_INF;
	for(int i = 0; i < sol.inst.Gamma + 1; i++){
		if(pi_value[sol.inst.T][i] > ub_cost){
			ub_cost = pi_value[sol.inst.T][i];
		}
	}

	pi_value[sol.inst.T + 1][0] = ub_cost;
	return ub_cost;
}

/**
 * @brief Allocates a zero-initialized 4D binary arc-indicator tensor representing an empty
 *        partial budget graph G' = (V, A') with A' = empty set.
 *
 * Tensor layout: `arcbool[t][i][j][type] in {0, 1}` of shape [T+2][Gamma+1][Gamma+1][2], where:
 *   - For 1 <= t <= T: entry [t][i][j][type] == 1 indicates arc (v_{t-1, i} -> v_{t, j}) of
 *     attack direction `type` (0 = overstock, 1 = backorder) belongs to A'.
 *   - For t = T + 1:   entry [T+1][i][0][*] == 1 indicates terminal sink arc (v_{T, i} -> v_{T+1}).
 *
 * @param T     Planning horizon length.
 * @param Gamma Global uncertainty budget.
 * @return      Zero-initialized 4D integer tensor.
 * @complexity  O(T * Gamma^2)
 */
vector<vector<vector<vector<int> > > > alloc_arcbool(int T, int Gamma){
	return vector<vector<vector<vector<int> > > >(
		T + 2,
		vector<vector<vector<int> > >(
			Gamma + 1,
			vector<vector<int> >(
				Gamma + 1,
				vector<int>(2, 0)
			)
		)
	);
}

/**
 * @brief Initializes the nominal partial budget graph G_hat (see [1], Sec. 5.4.5, Alg. 11).
 *
 * Activates exclusively the zero-deviation path v_0 -> v_{1,0} -> v_{2,0} -> ... -> v_{T,0} -> v_{T+1},
 * representing the singleton nominal scenario set U_{G_hat} = {D_hat}.
 *
 * @param inst Problem instance (providing T and Gamma).
 * @return     4D binary arc tensor encoding G_hat.
 * @complexity O(T * Gamma^2) (dominated by allocation)
 */
vector<vector<vector<vector<int> > > > init_graph(const Instance& inst){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(inst.T, inst.Gamma);

	for(int t = 1; t < inst.T+2; t++){
		arcbool[t][0][0][0] = 1;
		arcbool[t][0][0][1] = 1;
	}

	return arcbool;
}

/**
 * @brief Constructs the complete budget graph G = (V, A) containing all feasible arcs
 *        (representing the entire integer scenario set U_G = U intersect Z^T).
 *
 * Useful for solving the monolithic full-graph MILP P'_G directly as a reference benchmark.
 *
 * @param inst Problem instance (providing T, Gamma, and Delta_t).
 * @return     4D binary arc tensor encoding the complete budget graph G.
 * @complexity O(T * Gamma^2)
 */
vector<vector<vector<vector<int> > > > init_graph_full(const Instance& inst){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(inst.T, inst.Gamma);

	for(int t = 1; t < inst.T+2; t++){
		for(int i = 0; i < inst.Gamma+1; i++){
			if(t == inst.T+1){
				arcbool[t][i][0][0] = 1;
				arcbool[t][i][0][1] = 1;
				continue;
			}
			if(t == 1 && i != 0) continue;
			for(int j = i; j < inst.Gamma+1; j++){
				if(j <= i + inst.deltat[t-1]){
					arcbool[t][i][j][0] = 1;
					arcbool[t][i][j][1] = 1;
				}
			}
		}
	}

	return arcbool;
}

/**
 * @brief Computes the union (Merge) of two partial budget graphs G' = (V, A') and G'' = (V, A''):
 *            Merge(G', G'') = (V, A' union A'')   (see [1], Sec. 5.4.4).
 *
 * Merging two partial budget graphs factorizes shared sub-paths and may recombine paths across
 * shared intermediate nodes, yielding $|U_{Merge(G', G'')}| >= |U_{G'}| + |U_{G''}|$ without
 * altering correctness or finite termination of Extended Adversarial Benders [1].
 *
 * Also sets `added_new_arc = true` iff at least one arc on layers t in {1, ..., T} genuinely
 * introduces a new constraint into KC_benders_Master (respecting `typed_arcs`), which serves
 * as a safeguard against numerical cycling near optimality.
 *
 * @param arcbool1      Existing master partial budget graph G'.
 * @param arcbool2      Newly extracted adversarial partial budget graph G''.
 * @param added_new_arc Output flag set to true iff G'' contributes at least one effective new arc.
 * @param typed_arcs    If true, Type 0 and Type 1 arcs are tracked distinctly; if false (Portoleau [1]),
 *                      an arc (t, i, j) is already covered whenever either type was previously active.
 * @return              Merged 4D binary arc tensor representing (V, A' union A'').
 *
 * @complexity          O(T * Gamma^2)
 */
vector<vector<vector<vector<int> > > > merge_budget_graph(
		const vector<vector<vector<vector<int> > > >& arcbool1,
		const vector<vector<vector<vector<int> > > >& arcbool2,
		bool& added_new_arc,
		bool typed_arcs = false){

	vector<vector<vector<vector<int> > > > merge_arcbool = arcbool1;
	added_new_arc = false;

	for(size_t t = 0; t < arcbool1.size(); t++){
		for(size_t i = 0; i < arcbool1[t].size(); i++){
			for(size_t j = 0; j < arcbool1[t][i].size(); j++){
				bool old0 = (arcbool1[t][i][j][0] == 1);
				bool old1 = (arcbool1[t][i][j][1] == 1);
				bool add0 = (arcbool2[t][i][j][0] == 1);
				bool add1 = (arcbool2[t][i][j][1] == 1);

				if(add0) merge_arcbool[t][i][j][0] = 1;
				if(add1) merge_arcbool[t][i][j][1] = 1;

				// Check if this changes the constraints actually added to KC_benders_Master (layers 1..T)
				if(t >= 1 && t + 1 < arcbool1.size()){
					if(typed_arcs){
						if((add0 && !old0) || (add1 && !old1)) added_new_arc = true;
					} else{
						if((add0 || add1) && !(old0 || old1)) added_new_arc = true;
					}
				}
			}
		}
	}

	return merge_arcbool;
}

/**
 * @brief Checks whether a cumulative demand scenario vector is already present in a scenario
 *        list U within L_infinity tolerance `tol` (used for deduplication / anti-cycling in BA & BAO).
 *
 * @param scenarios Existing list of cumulative demand scenarios U.
 * @param cand      Candidate cumulative demand scenario D = (D_1, ..., D_T).
 * @param tol       Element-wise equality tolerance (default 1e-4).
 * @return          true if an identical scenario already exists in `scenarios`, false otherwise.
 * @complexity      O(|U| * T)
 */
bool scenario_exists(const vector<vector<double> >& scenarios, const vector<double>& cand, double tol = 1e-4){
	for(size_t o = 0; o < scenarios.size(); o++){
		if(scenarios[o].size() != cand.size()) continue;
		bool same = true;
		for(size_t t = 0; t < cand.size(); t++){
			if(abs(scenarios[o][t] - cand[t]) > tol){
				same = false;
				break;
			}
		}
		if(same) return true;
	}
	return false;
}

// =====================================================================================
// ==================== SOLUTION EVALUATION & MONTE CARLO VALIDATION ===================
// =====================================================================================

/**
 * @brief Evaluates the exact total cost Cost(X, D) of a production plan (X, Y) under a given
 *        cumulative demand scenario D = (D_1, ..., D_T) (see [1], Sec. 5.1 & 5.3.1):
 *            Cost(X, D) = sum_{t=1}^T [ max(cI * (X_t - D_t), cB * (D_t - X_t)) + cP * y_t ] - bP * min(D_T, X_T).
 *
 * Since selling price bP is stationary and cumulative sales satisfy $\sum_{t=1}^T s_t = \min(D_T, X_T)$,
 * the total revenue term simplifies to -bP * min(D_T, X_T).
 *
 * @param sol Production plan (X, Y) and stationary cost parameters.
 * @param Dt  Cumulative demand realization D = (D_1, ..., D_T) (size T).
 * @return    Exact scalar objective value (penalties + setups - sales revenue).
 * @complexity O(T)
 */
double objective_value(const Solution& sol, const vector<double>& Dt){
	double obj = 0.0;

	for(int t = 0; t < sol.inst.T; t++){
		obj += max(sol.inst.cI*(sol.Xt[t]-Dt[t]), sol.inst.cB*(Dt[t]-sol.Xt[t])) + sol.inst.cP*sol.Yt[t];
	}

	obj -= sol.inst.bP * min(Dt[sol.inst.T-1], sol.Xt[sol.inst.T-1]); 

	return obj;
}

/**
 * @brief Runtime integrity safeguard verifying that a reconstructed worst-case scenario D
 *        from a BA/BAO adversarial subproblem is physically monotone (0 <= D_1 <= ... <= D_T)
 *        and matches the exact forward-DP worst-case objective `ub_cost`.
 */
void verify_reconstructed_scenario(const Solution& sol, const vector<double>& Dt, double ub_cost, const char* caller){
	double eval_cost = objective_value(sol, Dt);
	double tol = max(1e-2, 1e-4 * max(1.0, abs(ub_cost)));
	if(abs(eval_cost - ub_cost) > tol){
		cerr << "[Integrity Warning] " << caller << ": reconstructed scenario cost ("
			 << eval_cost << ") differs from DP ub_cost (" << ub_cost << ")." << endl;
	}
	if(!Dt.empty() && Dt[0] < -1e-6){
		cerr << "[Integrity Warning] " << caller << ": negative initial demand D_1 = " << Dt[0] << endl;
	}
	for(size_t t = 1; t < Dt.size(); t++){
		if(Dt[t] + 1e-6 < Dt[t-1]){
			cerr << "[Integrity Warning] " << caller << ": monotonicity violated at t=" << t
				 << " (D_" << t << "=" << Dt[t-1] << " > D_" << (t+1) << "=" << Dt[t] << ")." << endl;
			break;
		}
	}
}

/**
 * @brief Validates the empirical robustness and economic stability of a fixed production plan X*
 *        via Monte Carlo simulation over `num_scenarios` random realizations D in U (see [5], Sec. 6.4).
 *
 * For each simulated scenario k in {1, ..., N_MC}:
 *   - Period indices are randomly shuffled (using a fixed seed 42 for reproducibility) so that
 *     the global budget Gamma is not systematically depleted during early periods.
 *   - For each period t in shuffled order, a continuous perturbation is drawn uniformly in
 *     [-max_var, +max_var], where max_var = min(Delta_t, Gamma - budget_used).
 *   - Note: this sequential sampling yields valid symmetric i.i.d. realizations inside U.
 *     Under the non-overlapping interval property (D_hat_t + Delta_t <= D_hat_{t+1} - Delta_{t+1}), 
 *     every generated scenario D satisfies D in U (including monotonicity D_t <= D_{t+1}).
 *
 * Computes the empirical mean cost (EAC_hat), standard deviation (sigma_hat), 95% confidence
 * interval via the Central Limit Theorem and Slutsky's theorem (EAC_hat +/- 1.96 * sigma_hat / sqrt(N_MC)),
 * and the worst-case simulated cost (WCS), which must satisfy WCS <= TWC (Benders guarantee).
 *
 * @param sol           Fixed robust production plan X* to evaluate.
 * @param num_scenarios Number of i.i.d. random demand scenarios N_MC (e.g., 10,000).
 * @return              MonteCarlo_Result containing EAC_hat, sigma_hat, 95% CI, and WCS.
 * @complexity          O(N_MC * T)
 */
MonteCarlo_Result run_monte_carlo(const Solution& sol, int num_scenarios){
	vector<double> simulated_costs(num_scenarios);
	double sum_costs = 0.0;
	double worst_cost = NEG_INF;
	mt19937 rng(42);	// Fixed seed for reproducibility

	vector<int> period_order(sol.inst.T);
	iota(period_order.begin(), period_order.end(), 0);

	for(int k = 0; k < num_scenarios; k++){
		vector<double> Dt_random = sol.inst.Dt;
		double budget_consomme = 0.0;

		// Shuffle period order so budget is not systematically exhausted in early periods
		shuffle(period_order.begin(), period_order.end(), rng);

		for(int idx = 0; idx < sol.inst.T; idx++){
			int t = period_order[idx];
			double max_var = min(sol.inst.deltat[t], (double)sol.inst.Gamma - budget_consomme);
			if(max_var > 0.0){
				uniform_real_distribution<double> dist(-max_var, max_var);
				double variation = dist(rng);
				Dt_random[t] = sol.inst.Dt[t] + variation;
				budget_consomme += abs(variation);
			}
		}
		
		double cost = objective_value(sol, Dt_random);			// Evaluation of the production plan
		simulated_costs[k] = cost;
		sum_costs += cost;

		if(cost > worst_cost) worst_cost = cost;
	}

	double mean = sum_costs / num_scenarios;					// Statistics (LGN/TCL)
	double variance = 0.0;

	for(int k = 0; k < num_scenarios; k++){
		variance += pow(simulated_costs[k] - mean, 2);
	}

	variance /= max(1, num_scenarios - 1);
	double std_dev = sqrt(variance);
	double margin_of_error = 1.96 * (std_dev / sqrt((double)num_scenarios));
	
	return {mean, std_dev, mean - margin_of_error, mean + margin_of_error, worst_cost};
}

// ========================================================================================================================================================================================================
// ========================================================================================================================================================================================================
// ================================================================================= Knowledge Compilation Benders Decomposition code =====================================================================
// ========================================================================================================================================================================================================
// ========================================================================================================================================================================================================

/**
 * @brief Solves the compact potential-based Master MILP P'_{G'} for Extended Adversarial Benders /
 *        Knowledge Compilation (BAE / KC) on a partial budget graph G' = (V, A') (see [1], Sec. 5.4.2, Eq. 5.6–5.13).
 *
 * By dualizing the inner adversarial longest-path problem on the DAG G' = (V, A'), the min-max
 * problem min_{X in X_poly} max_{D in U_{G'}} Cost(X, D) is reformulated as a single-level MILP
 * using node potential variables pi_{t, j} (representing the longest-path cost from v_0 to v_{t, j}):
 *
 *   min   pi_{T+1, 0}
 *   s.t.  pi_{t, j} - pi_{t-1, i} >= cI * (X_t - (D_hat_t - (j-i))) + cP * y_t                         [1 <= t <= T-1, a_{t,i,j} in A']  (Eq. 5.6)
 *         pi_{t, j} - pi_{t-1, i} >= cB * (D_hat_t + (j-i) - X_t)   + cP * y_t                         [1 <= t <= T-1, a_{t,i,j} in A']  (Eq. 5.7)
 *         pi_{T, j} - pi_{T-1, i} >= cI * (X_T - (D_hat_T - (j-i))) + cP * y_T - bP * (D_hat_T - (j-i))[t = T,         a_{T,i,j} in A']  (Eq. 5.8)
 *         pi_{T, j} - pi_{T-1, i} >= cB * (D_hat_T + (j-i) - X_T)   + cP * y_T - bP * X_T              [t = T,         a_{T,i,j} in A']  (Eq. 5.9)
 *         pi_{T+1, 0} - pi_{T, i} >= 0                                                                 [active nodes v_{T, i}]           (Eq. 5.10)
 *         pi_{0, 0} = 0,  pi_{t, j} in R                                                                                                 (Eq. 5.11)
 *         0 <= X_t - X_{t-1} <= C_t * y_t  (t >= 2),   0 <= X_1 <= C_1 * y_1,   y_t in {0, 1}   (tight CLSP marginal capacity + setup)   (Eq. 5.12–5.13)
 *
 * Model size: O(|A'| + Gamma) constraints, O(|A'| + Gamma) active continuous variables, and O(T) binary variables,
 * while encoding a potentially exponential number of scenarios U_{G'}.
 *
 * Two arc-modeling modes are supported via `typed_arcs`:
 *   - `typed_arcs == false` (default, faithful to Portoleau [1]): any active arc (t, i, j) enforces
 *     both Eq. (5.6)/(5.8) (D_minus = D_hat_t - (j-i)) and Eq. (5.7)/(5.9) (D_plus = D_hat_t + (j-i)),
 *     performing implicit sign factorization (2^k sign combinations per k-period attack path).
 *   - `typed_arcs == true` (ablation mode): enforces only the specific demand realization D_minus (Type 0)
 *     or D_plus (Type 1) recorded in `arcsol`, with both stock and backorder epigraph bounds evaluated at
 *     that fixed demand so the master cannot artificially incur negative holding/backorder costs.
 *
 * @param inst       Problem instance (T, Gamma, costs, nominal demands, deviations, capacities).
 * @param arcsol     4D binary arc tensor encoding the current partial budget graph G' = (V, A').
 * @param typed_arcs If false, use untyped arcs (Portoleau [1]); if true, enforce Type 0 / Type 1 separately.
 * @return           Optimal master Solution (X, x, Y, and lower bound obj_val = pi_{T+1, 0}).
 *
 * @note             Uses identical CPLEX solver settings as BA_benders_Master (CPLEX_THREADS = 1,
 *                   CPLEX_MIP_GAP = 1e-5) to ensure fair runtime and objective comparisons across all methods.
 */
Solution KC_benders_Master(const Instance& inst, const vector<vector<vector<vector<int> > > >& arcsol, bool typed_arcs = false){
	Solution sol;
	IloEnv env;
	IloModel model(env);
	vector<vector<int> > pibool(inst.T + 2, vector<int>(inst.Gamma + 1, 0));	// Used to retrieve relevant pi after the solve
	IloArray<IloNumVarArray> pi(env, inst.T + 2);
	IloNumVarArray X(env, inst.T);
	IloBoolVarArray Y(env, inst.T);

	for(int t = 0; t < inst.T+2; t++){	// Variables initialization
		pi[t] = IloNumVarArray(env, inst.Gamma+1);
		for(int i = 0; i < inst.Gamma+1; i++){
			char name[80];
			pi[t][i] = IloNumVar(env, -IloInfinity, IloInfinity);
			sprintf(name, "pi_%d_%d", t, i);
			pi[t][i].setName(name);
		}
	}

	for(int t = 0; t < inst.T; t++){
		X[t] = IloNumVar(env, 0, IloInfinity, IloNumVar::Float);
		char name[80];
		sprintf(name, "X_%d", t);
		X[t].setName(name);
	}
	
	for(int t = 0; t < inst.T; t++){
		char name[80];
		sprintf(name, "y_%d", t);
		Y[t].setName(name);
	}

	for(int t = 1; t < inst.T; t++){			// Non-decreasing cumulative production (x_t = X_t - X_{t-1} >= 0)
		model.add(X[t] >= X[t-1]);
	}

	for(int t = 1; t < inst.T; t++){			// Eq. (5.6)–(5.7) in [1]: potential constraints for periods 1 .. T-1
		int i_end = (t == 1) ? 0 : inst.Gamma;
		for(int i = 0; i <= i_end; i++){
			for(int j = i; j < inst.Gamma+1; j++){
				if(j > i + inst.deltat[t-1]) continue;
				bool has0 = (arcsol[t][i][j][0] == 1);
				bool has1 = (arcsol[t][i][j][1] == 1);
				if(!has0 && !has1) continue;

				IloNumVar prev_pi = (t == 1) ? pi[0][0] : pi[t-1][i];
				if(t == 1) pibool[0][0] = 1;

				if(!typed_arcs || (has0 && has1)){
					// Portoleau's thesis formulation: both overstocking (D_t - (j-i)) and backlogging (D_t + (j-i))
					model.add(pi[t][j] - prev_pi >= inst.cI*(X[t-1]-(inst.Dt[t-1]-(j-i))) + inst.cP*Y[t-1]);
					model.add(pi[t][j] - prev_pi >= inst.cB*(inst.Dt[t-1]+(j-i)-X[t-1]) + inst.cP*Y[t-1]);
				} else if(has0){
					// Typed arc 0: demand fixed at D_minus = Dt - (j-i), exact cost = max(stock, backlog) at D_minus
					double D_minus = inst.Dt[t-1] - (j - i);
					model.add(pi[t][j] - prev_pi >= inst.cI*(X[t-1] - D_minus) + inst.cP*Y[t-1]);
					model.add(pi[t][j] - prev_pi >= inst.cB*(D_minus - X[t-1]) + inst.cP*Y[t-1]);
				} else{
					// Typed arc 1: demand fixed at D_plus = Dt + (j-i), exact cost = max(stock, backlog) at D_plus
					double D_plus = inst.Dt[t-1] + (j - i);
					model.add(pi[t][j] - prev_pi >= inst.cI*(X[t-1] - D_plus) + inst.cP*Y[t-1]);
					model.add(pi[t][j] - prev_pi >= inst.cB*(D_plus - X[t-1]) + inst.cP*Y[t-1]);
				}

				pibool[t][j] = 1;
			}
		}
	}

	int t_end = inst.T;
	int i_end_T = (t_end == 1) ? 0 : inst.Gamma;

	for(int i = 0; i <= i_end_T; i++){			// Eq. (5.8)–(5.9) in [1]: potential constraints for terminal period T
		for(int j = i; j < inst.Gamma+1; j++){
			if(j > i + inst.deltat[t_end-1]) continue;
			bool has0 = (arcsol[t_end][i][j][0] == 1);
			bool has1 = (arcsol[t_end][i][j][1] == 1);
			if(!has0 && !has1) continue;

			IloNumVar prev_pi = (t_end == 1) ? pi[0][0] : pi[t_end-1][i];

			if(!typed_arcs || (has0 && has1)){
				model.add(pi[t_end][j] - prev_pi >= inst.cI*(X[t_end-1]-(inst.Dt[t_end-1]-(j-i))) + inst.cP*Y[t_end-1] - inst.bP*(inst.Dt[t_end-1]-(j-i)));
				model.add(pi[t_end][j] - prev_pi >= inst.cB*(inst.Dt[t_end-1]+(j-i)-X[t_end-1]) + inst.cP*Y[t_end-1] - inst.bP*X[t_end-1]);
			} else if(has0){
				double D_minus = inst.Dt[t_end-1] - (j - i);
				model.add(pi[t_end][j] - prev_pi >= inst.cI*(X[t_end-1] - D_minus) + inst.cP*Y[t_end-1] - inst.bP*D_minus);
				model.add(pi[t_end][j] - prev_pi >= inst.cB*(D_minus - X[t_end-1]) + inst.cP*Y[t_end-1] - inst.bP*X[t_end-1]);
			} else{
				double D_plus = inst.Dt[t_end-1] + (j - i);
				model.add(pi[t_end][j] - prev_pi >= inst.cI*(X[t_end-1] - D_plus) + inst.cP*Y[t_end-1] - inst.bP*D_plus);
				model.add(pi[t_end][j] - prev_pi >= inst.cB*(D_plus - X[t_end-1]) + inst.cP*Y[t_end-1] - inst.bP*X[t_end-1]);
			}

			pibool[t_end][j] = 1;
		}
	}

	for(int i = 0; i < inst.Gamma+1; i++){		// Eq. (5.10) in [1]: terminal sink constraints pi_{T+1} >= pi_{T, i}
		if(pibool[t_end][i] == 1){
			model.add(pi[t_end+1][0] - pi[t_end][i] >= 0);
		}
	}
	
	// Per-period marginal capacity & tight setup linking: 0 <= X_t - X_{t-1} <= C_t * y_t (CLSP, ROADEF 2022)
	for(int t = 1; t < inst.T; t++){			// Eq. (5.12) in [1] with tight local M_t = C_t (t >= 2)
		model.add(X[t] - X[t-1] <= inst.cap[t] * Y[t]);
	}

	model.add(X[0] <= inst.cap[0] * Y[0]);		// Eq. (5.13) in [1] with tight local M_1 = C_1 (t = 1)
	model.add(pi[0][0] == 0);					// Eq. (5.11) in [1]: source potential normalization pi_0 = 0
	pibool[0][0] = 1;
	pibool[inst.T+1][0] = 1;

	model.add(IloMinimize(env, pi[inst.T+1][0]));	// Objective function

	IloCplex cplex(model);
	cplex.setParam(IloCplex::Param::MIP::Display, 0);
	cplex.setOut(env.getNullStream());
	cplex.setParam(IloCplex::Param::Threads, CPLEX_THREADS);
	cplex.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, CPLEX_MIP_GAP);

	if(!cplex.solve()){
		env.error() << "Error: Failed to optimize LP" << endl;
		throw(-1);
	}

	sol.obj_val = cplex.getValue(pi[inst.T+1][0]);	// Retrieve the optimal objective value
	sol.Xt.resize(inst.T);
	sol.Yt.resize(inst.T);

	for(int t = 0; t < inst.T; t++){
		sol.Xt[t] = cplex.getValue(X[t]);
		sol.Yt[t] = (int)round(cplex.getValue(Y[t]));
	}

	sol.xt = cumulToStandard(sol.Xt);
	sol.inst = inst;
	env.end();

	return sol;
}

/**
 * @brief Adversarial subproblem for Portoleau's Extended Adversarial Benders: BAE_All (KCA)
 *        and BAE_Few (KCF) (see [1], Sec. 5.4.3 & 5.5.2, Alg. 10; [2], Alg. 2).
 *
 * 1. Forward pass: computes exact longest-path potentials pi[t][j] and worst-case cost
 *    ub_cost = pi[T+1][0] via compute_forward_dp().
 * 2. Terminal relaxation: marks terminal nodes (T, i) whose potential satisfies
 *    pi[T][i] >= sub_OPT - eps, where sub_OPT = LB + tau * (UB - LB) (translation-invariant
 *    relaxation threshold for tau = approx_coeff in [0, 1]), always retaining at least one
 *    strictly optimal terminal node to guarantee Benders convergence.
 * 3. Layer-by-layer backtracking (t = T down to 1): for each marked node (t, j), collects all
 *    Bellman-optimal incoming arcs (both Type 0 and Type 1) and selects:
 *      - `SelectAll` (p_few >= 1.0): every optimal incoming arc (all worst-case paths).
 *      - `SelectFew` (p_few < 1.0, typically p_few = 1/T): systematically the first arc, plus
 *        each remaining optimal incoming arc independently with Bernoulli probability p_few.
 *
 * @param sol              Fixed master production plan (X, Y).
 * @param approx_coeff     Relaxation parameter tau in [0, 1] (tau = 1 restricts to optimal terminal nodes).
 * @param use_graph_export If true, exports the budget graph and extracted subgraph to JSON.
 * @param ub_cost          Output reference receiving the exact worst-case cost pi[T+1][0] (UB).
 * @param eps              Numerical tolerance for Bellman optimality checks.
 * @param p_few            Bernoulli arc-selection probability (1.0 for BAE_All, 1/T for BAE_Few).
 * @param rng              Mersenne Twister PRNG passed by reference for deterministic reproducibility.
 * @return                 4D binary arc tensor encoding the extracted partial budget graph G''.
 *
 * @complexity             O(T * Gamma^2)
 */
vector<vector<vector<vector<int> > > > KC_benders_Subproblem(const Solution& sol, double approx_coeff, bool use_graph_export, double& ub_cost, double eps, double p_few, mt19937& rng){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(sol.inst.T, sol.inst.Gamma);
	vector<vector<double> > pi_value;
	vector<vector<bool> > pi_subopt_bool(sol.inst.T + 2, vector<bool>(sol.inst.Gamma + 1, false));
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);

	// ========================== Forward
	ub_cost = compute_forward_dp(sol, costs, pi_value);

	// ========================== Backtrack (SelectAll / SelectFew)
	double sub_OPT = compute_relaxation_bound(sol.obj_val, ub_cost, approx_coeff);
	uniform_real_distribution<double> unif(0.0, 1.0);
	
	pi_subopt_bool[sol.inst.T+1][0] = true;

	// Mark terminal nodes satisfying the relaxation bound (always keeping at least one optimal node)
	bool has_opt_terminal = false;
	for(int i = 0; i < sol.inst.Gamma+1; i++){
		if(pi_value[sol.inst.T][i] <= NEG_INF / 2.0) continue;
		if(pi_value[sol.inst.T][i] >= sub_OPT - eps){
			bool is_opt = (abs(pi_value[sol.inst.T][i] - ub_cost) < eps);
			if(p_few >= 1.0 || (is_opt && !has_opt_terminal) || unif(rng) < p_few){
				arcbool[sol.inst.T+1][i][0][0] = 1;
				arcbool[sol.inst.T+1][i][0][1] = 1;
				pi_subopt_bool[sol.inst.T][i] = true;
				if(is_opt) has_opt_terminal = true;
			}
		}
	}

	for(int t = sol.inst.T; t > 0; t--){
		for(int j = 0; j < sol.inst.Gamma+1; j++){
			if(!pi_subopt_bool[t][j]) continue;

			// Collect all valid Bellman-optimal incoming arcs (avoiding duplicate Type 0/1 when j == i)
			vector<pair<int, int> > valid_arcs;
			int i_end = (t == 1) ? 0 : j;
			for(int i = 0; i <= i_end; i++){
				if(pi_value[t-1][i] <= NEG_INF / 2.0) continue;
				if(j <= i + sol.inst.deltat[t-1]){
					bool match0 = (abs(pi_value[t][j] - (pi_value[t-1][i] + costs[t][i][j][0])) < eps);
					bool match1 = (abs(pi_value[t][j] - (pi_value[t-1][i] + costs[t][i][j][1])) < eps);
					if(match0) valid_arcs.push_back({i, 0});
					if(match1 && !(j == i && match0)) valid_arcs.push_back({i, 1});
				}
			}

			// SelectAll (p_few >= 1.0): take all incoming optimal arcs
			// SelectFew (p_few < 1.0): systematically take the first arc, and each other with probability p_few
			for(size_t k = 0; k < valid_arcs.size(); k++){
				if(p_few >= 1.0 || k == 0 || unif(rng) < p_few){
					int i = valid_arcs[k].first;
					int type = valid_arcs[k].second;
					arcbool[t][i][j][type] = 1;
					pi_subopt_bool[t-1][i] = true;
				}
			}
		}
	}

	if(use_graph_export){
		export_budget_graph_json(sol, pi_value, costs, arcbool);
	}

	return arcbool;
}

/**
 * @brief Adversarial subproblem for KCRDK (Knowledge Compilation with Random K paths; see [5], Sec. 5.6).
 *
 * Extracts up to N = nb_path_to_select paths into a partial budget graph G'' as follows:
 *   1. Runs forward DP to obtain pi[t][j] and ub_cost.
 *   2. Extracts up to L optimal paths (P_opt) via DFS and retains P_opt[0] unconditionally
 *      to guarantee strict master bound improvement and finite convergence.
 *   3. Pools remaining optimal paths with DFS-extracted strictly suboptimal paths whose terminal
 *      cost lies in [sub_OPT, ub_cost), shuffles the combined pool uniformly, and draws up to
 *      (N - 1) additional paths.
 *   4. Encodes the union of arcs of the selected paths into `arcbool`.
 *
 * @param sol                Fixed master production plan (X, Y).
 * @param approx_coeff       Relaxation coefficient tau in [0, 1] defining sub_OPT.
 * @param nb_path_to_select  Strict path quota N returned to the master per iteration.
 * @param use_graph_export   If true, exports the extracted subgraph to JSON.
 * @param limit_number_paths DFS truncation limit L per candidate pool.
 * @param ub_cost            Output reference receiving the exact worst-case cost (UB).
 * @param eps                Numerical tolerance for Bellman equality checks.
 * @param rng                Seeded PRNG for reproducible shuffling.
 * @return                   4D binary arc tensor encoding G''.
 *
 * @complexity               O(T * Gamma^2 + L * T * Gamma)
 */
vector<vector<vector<vector<int> > > > KC_benders_Subproblem_RDK(const Solution& sol, double approx_coeff, int nb_path_to_select, bool use_graph_export, int limit_number_paths, double& ub_cost, double eps, mt19937& rng){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(sol.inst.T, sol.inst.Gamma);
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);

	// ========================== Forward
	ub_cost = compute_forward_dp(sol, costs, pi_value);

	// ========================== Backtrack
	double sub_OPT = compute_relaxation_bound(sol.obj_val, ub_cost, approx_coeff);

	vector<int> opt_terminals, subopt_terminals;
	for(int i = 0; i < sol.inst.Gamma+1; i++){
		if(pi_value[sol.inst.T][i] <= NEG_INF / 2.0) continue;
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			opt_terminals.push_back(i);
		} else if(pi_value[sol.inst.T][i] >= sub_OPT - eps){
			subopt_terminals.push_back(i);
		}
	}

	vector<Path> optimal_paths;
	vector<Path> subopt_paths;
	vector<Path> candidates_path;
	vector<Path> selected_paths;

	extract_paths_from_terminals(opt_terminals, pi_value, costs, sol, optimal_paths, limit_number_paths, eps);

	if(!optimal_paths.empty()){					// Convergence guarantee: keep first optimal path
		selected_paths.push_back(optimal_paths[0]);
		// Remaining optimal paths go into the relaxed candidate pool
		for(size_t k = 1; k < optimal_paths.size(); k++){
			candidates_path.push_back(optimal_paths[k]);
		}
	}

	// Extract strictly sub-optimal paths with their own dedicated quota L (not starved by optimal_paths)
	extract_paths_from_terminals(subopt_terminals, pi_value, costs, sol, subopt_paths, limit_number_paths, eps);
	for(const auto& p : subopt_paths){
		candidates_path.push_back(p);
	}
	
	if(!candidates_path.empty()){				// Shuffle candidates and fill remaining quota N
		std::shuffle(std::begin(candidates_path), std::end(candidates_path), rng);
		int paths_needed = nb_path_to_select - (int)selected_paths.size();
		for(int i = 0; i < paths_needed && i < (int)candidates_path.size(); i++){
			selected_paths.push_back(candidates_path[i]);
		}
	}

	for(size_t p = 0; p < selected_paths.size(); p++){
		for(size_t a = 0; a < selected_paths[p].size(); a++){
			Arc_Decision arc = selected_paths[p][a];
			arcbool[arc.t][arc.i][arc.j][arc.type] = 1;
		}

		int final_budget = selected_paths[p].back().j;
		arcbool[sol.inst.T+1][final_budget][0][0] = 1;
		arcbool[sol.inst.T+1][final_budget][0][1] = 1;
	}

	if(use_graph_export){
		export_budget_graph_json(sol, pi_value, costs, arcbool);
	}

	return arcbool;
}

/**
 * @brief Adversarial subproblem for KCRDKL (Lexicographical Prioritized Random K; see [5], Sec. 5.6 & Annex P).
 *
 * Serves as the stochastic baseline against KCOGL using the same two-tier lexicographical priority:
 *   - Phase 1 (Optimal priority): extracts up to L optimal paths P_opt via DFS, shuffles them,
 *     and fills up to quota N from P_opt first.
 *   - Phase 2 (Relaxed completion): only if |selected_paths| < N, extracts suboptimal paths
 *     from terminal nodes in [sub_OPT, ub_cost), shuffles them, and completes up to quota N.
 *
 * Comparing KCOGL against KCRDKL isolates the value of spatial MaxMin dispersion over uniform
 * random diversification at identical quota N and cost priority.
 *
 * @param sol                Fixed master production plan (X, Y).
 * @param approx_coeff       Relaxation coefficient tau in [0, 1].
 * @param nb_path_to_select  Strict path quota N per iteration.
 * @param use_graph_export   If true, exports the extracted subgraph to JSON.
 * @param limit_number_paths DFS truncation limit L per pool.
 * @param ub_cost            Output reference receiving the exact worst-case cost (UB).
 * @param eps                Numerical tolerance for Bellman equality checks.
 * @param rng                Seeded PRNG for reproducible shuffling.
 * @return                   4D binary arc tensor encoding G''.
 *
 * @complexity               O(T * Gamma^2 + L * T * Gamma)
 */
vector<vector<vector<vector<int> > > > KC_benders_Subproblem_RDKL(const Solution& sol, double approx_coeff, int nb_path_to_select, bool use_graph_export, int limit_number_paths, double& ub_cost, double eps, mt19937& rng){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(sol.inst.T, sol.inst.Gamma);
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);

	// ========================== Forward
	ub_cost = compute_forward_dp(sol, costs, pi_value);
	
	// ========================== Backtrack
	double sub_OPT = compute_relaxation_bound(sol.obj_val, ub_cost, approx_coeff);

	vector<int> opt_terminals, subopt_terminals;
	for(int i = 0; i < sol.inst.Gamma+1; i++){
		if(pi_value[sol.inst.T][i] <= NEG_INF / 2.0) continue;
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			opt_terminals.push_back(i);
		} else if(pi_value[sol.inst.T][i] >= sub_OPT - eps){
			subopt_terminals.push_back(i);
		}
	}

	vector<Path> candidates_path;
	vector<Path> optimal_paths;
	vector<Path> selected_paths;

	extract_paths_from_terminals(opt_terminals, pi_value, costs, sol, optimal_paths, limit_number_paths, eps);

	if(!optimal_paths.empty()){
		std::shuffle(std::begin(optimal_paths), std::end(optimal_paths), rng); 	// Choose N random optimal paths
		int paths_to_take = std::min((int)optimal_paths.size(), nb_path_to_select);
		for(int i = 0; i < paths_to_take; i++){
			selected_paths.push_back(optimal_paths[i]);
		}
	}

	if((int)selected_paths.size() < nb_path_to_select){							// Complete with random sub-optimal paths
		extract_paths_from_terminals(subopt_terminals, pi_value, costs, sol, candidates_path, limit_number_paths, eps);

		if(!candidates_path.empty()){
			std::shuffle(std::begin(candidates_path), std::end(candidates_path), rng);
			int paths_needed = nb_path_to_select - (int)selected_paths.size();
			for(int i = 0; i < paths_needed && i < (int)candidates_path.size(); i++){
				selected_paths.push_back(candidates_path[i]);
			}
		}
	}

	for(size_t p = 0; p < selected_paths.size(); p++){	// Mark the arcs of the selected paths in arcbool
		for(size_t a = 0; a < selected_paths[p].size(); a++){
			Arc_Decision arc = selected_paths[p][a];
			arcbool[arc.t][arc.i][arc.j][arc.type] = 1;
		}

		int final_budget = selected_paths[p].back().j;
		arcbool[sol.inst.T+1][final_budget][0][0] = 1;
		arcbool[sol.inst.T+1][final_budget][0][1] = 1;
	}

	if(use_graph_export){
		export_budget_graph_json(sol, pi_value, costs, arcbool);
	}

	return arcbool;
}

/**
 * @brief Adversarial subproblem for KCU_late (Knowledge Compilation with a Unique optimal path,
 *        late budget consumption; see [5], Sec. 5.1 & Annex H).
 *
 * Avoids DFS overhead by performing a deterministic greedy backtracking pass from the lowest
 * optimal terminal budget j* at layer T. At each period t = T down to 1, it scans feasible
 * predecessors in ascending order (i = 0 -> current_j), picking the smallest valid i. This
 * maximizes the jump (current_j - i) at late periods, concentrating uncertainty expenditure
 * as late as possible in the planning horizon.
 *
 * @param sol     Fixed master production plan (X, Y).
 * @param eps     Numerical tolerance for Bellman equality checks.
 * @param ub_cost Output reference receiving the exact worst-case cost (UB).
 * @return        4D binary arc tensor containing the single optimal late-consumption path.
 *
 * @complexity    O(T * Gamma^2) for forward DP + O(T * Gamma) for greedy backtracking.
 */
vector<vector<vector<vector<int> > > > KC_benders_Subproblem_Unique_late(const Solution& sol, double eps, double& ub_cost){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(sol.inst.T, sol.inst.Gamma);
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);

	// ========================== Forward
	ub_cost = compute_forward_dp(sol, costs, pi_value);

	// ========================== Backtrack
	int current_j = -1;
	
	for(int i = 0; i < sol.inst.Gamma+1; i++){	// Lowest optimal terminal budget (late consumption)
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			current_j = i;
			break;
		}
	}

	if(current_j != -1){
		arcbool[sol.inst.T+1][current_j][0][0] = 1;	// Connection T -> T+1
		arcbool[sol.inst.T+1][current_j][0][1] = 1;
		for(int t = sol.inst.T; t > 0; t--){		// Explore arcs in increasing order i = 0 -> current_j
			bool found_arc = false;
			int i_end = (t == 1) ? 0 : current_j;
			for(int i = 0; i <= i_end; i++){
				if(pi_value[t-1][i] <= NEG_INF / 2.0) continue;
				if(current_j <= i + sol.inst.deltat[t-1]){
					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][0])) < eps){	// Type 0
						arcbool[t][i][current_j][0] = 1;
						current_j = i;
						found_arc = true;
						break; 
					}

					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][1])) < eps){	// Type 1
						arcbool[t][i][current_j][1] = 1;
						current_j = i;
						found_arc = true;
						break;
					}
				}
			}

			if(!found_arc){
				cerr << "[Integrity Warning] KC_benders_Subproblem_Unique_late: backtracking stalled at t=" << t << ", j=" << current_j << endl;
				break;
			}
		}
		if(current_j != 0){
			cerr << "[Integrity Warning] KC_benders_Subproblem_Unique_late: did not reach source (0, 0); ended at j=" << current_j << endl;
		}
	}

	return arcbool;
}

/**
 * @brief Adversarial subproblem for KCU_early (Knowledge Compilation with a Unique optimal path,
 *        early budget consumption; see [5], Sec. 5.1).
 *
 * Symmetric counterpart of KCU_late: starts from the highest optimal terminal budget j* at
 * layer T and scans predecessors in descending order (i = current_j -> 0), minimizing the
 * budget spent at late periods and pushing uncertainty consumption as early as possible.
 *
 * @param sol     Fixed master production plan (X, Y).
 * @param eps     Numerical tolerance for Bellman equality checks.
 * @param ub_cost Output reference receiving the exact worst-case cost (UB).
 * @return        4D binary arc tensor containing the single optimal early-consumption path.
 *
 * @complexity    O(T * Gamma^2) for forward DP + O(T * Gamma) for greedy backtracking.
 */
vector<vector<vector<vector<int> > > > KC_benders_Subproblem_Unique_early(const Solution& sol, double eps, double& ub_cost){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(sol.inst.T, sol.inst.Gamma);
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);

	// ========================== Forward
	ub_cost = compute_forward_dp(sol, costs, pi_value);

	// ========================== Backtrack
	int current_j = -1;
	
	for(int i = sol.inst.Gamma; i >= 0; i--){	// Highest optimal terminal budget (early consumption)
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			current_j = i;
			break;
		}
	}

	if(current_j != -1){
		arcbool[sol.inst.T+1][current_j][0][0] = 1;	// Connection T -> T+1
		arcbool[sol.inst.T+1][current_j][0][1] = 1;
		for(int t = sol.inst.T; t > 0; t--){		// Explore arcs in decreasing order i = current_j -> 0
			bool found_arc = false;
			int i_start = (t == 1) ? 0 : current_j;
			for(int i = i_start; i >= 0; i--){
				if(pi_value[t-1][i] <= NEG_INF / 2.0) continue;
				if(current_j <= i + sol.inst.deltat[t-1]){
					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][0])) < eps){	// Type 0
						arcbool[t][i][current_j][0] = 1;
						current_j = i;
						found_arc = true;
						break; 
					}

					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][1])) < eps){	// Type 1
						arcbool[t][i][current_j][1] = 1;
						current_j = i;
						found_arc = true;
						break;
					}
				}
			}

			if(!found_arc){
				cerr << "[Integrity Warning] KC_benders_Subproblem_Unique_early: backtracking stalled at t=" << t << ", j=" << current_j << endl;
				break;
			}
		}
		if(current_j != 0){
			cerr << "[Integrity Warning] KC_benders_Subproblem_Unique_early: did not reach source (0, 0); ended at j=" << current_j << endl;
		}
	}

	return arcbool;
}

/**
 * @brief Adversarial subproblem for KCUD (Knowledge Compilation with Two Temporally Distant
 *        Optimal Paths; see [5], Sec. 5.2 & Annex K).
 *
 * Exploits the DP potential matrix to extract two temporally extreme optimal paths in O(T * Gamma)
 * without running DFS, and factorizes their shared sub-paths directly inside `arcbool`:
 *   1. Late-consumption extreme: starts at `start_j_late` (lowest optimal terminal budget) and
 *      scans predecessors upward (i = 0 -> current_j).
 *   2. Early-consumption extreme: starts at `start_j_early` (highest optimal terminal budget) and
 *      scans predecessors downward (i = current_j -> 0).
 *
 * Note: Both passes are always executed even when `start_j_late == start_j_early` (e.g., when
 * all optimal scenarios exhaust the full budget Gamma), since distinct extreme paths can still
 * diverge at intermediate periods t < T.
 *
 * @param sol     Fixed master production plan (X, Y).
 * @param eps     Numerical tolerance for Bellman equality checks.
 * @param ub_cost Output reference receiving the exact worst-case cost (UB).
 * @return        4D binary arc tensor encoding the union of the two extreme optimal paths.
 *
 * @complexity    O(T * Gamma^2) for forward DP + O(T * Gamma) for dual greedy backtracking.
 */
vector<vector<vector<vector<int> > > > KC_benders_Subproblem_Unique_Dual(const Solution& sol, double eps, double& ub_cost){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(sol.inst.T, sol.inst.Gamma);
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);

	// ========================== Forward
	ub_cost = compute_forward_dp(sol, costs, pi_value);

	// ========================== Backtrack
	int start_j_late = -1;
	int start_j_early = -1;

	for(int i = 0; i < sol.inst.Gamma+1; i++){
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			if(start_j_late == -1) start_j_late = i;	// Lowest optimal terminal budget
			start_j_early = i;							// Highest optimal terminal budget
		}
	}
	
	if(start_j_late != -1){								// Connection to the sink (T -> T+1)
		arcbool[sol.inst.T+1][start_j_late][0][0] = 1;
		arcbool[sol.inst.T+1][start_j_late][0][1] = 1;
		arcbool[sol.inst.T+1][start_j_early][0][0] = 1;
		arcbool[sol.inst.T+1][start_j_early][0][1] = 1;

		int current_j = start_j_late;					// Late consumption
		for(int t = sol.inst.T; t > 0; t--){
			bool found = false;
			int i_end = (t == 1) ? 0 : current_j;
			for(int i = 0; i <= i_end; i++){
				if(pi_value[t-1][i] <= NEG_INF / 2.0) continue;
				if(current_j <= i + sol.inst.deltat[t-1]){
					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][0])) < eps){
						arcbool[t][i][current_j][0] = 1; 
						current_j = i; 
						found = true; 
						break; 
					}

					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][1])) < eps){
						arcbool[t][i][current_j][1] = 1; 
						current_j = i; 
						found = true; 
						break;
					}
				}
			}

			if(!found){
				cerr << "[Integrity Warning] KC_benders_Subproblem_Unique_Dual (late): backtracking stalled at t=" << t << ", j=" << current_j << endl;
				break;
			}
		}
		if(current_j != 0){
			cerr << "[Integrity Warning] KC_benders_Subproblem_Unique_Dual (late): did not reach source (0, 0); ended at j=" << current_j << endl;
		}

		current_j = start_j_early;						// Early consumption
		for(int t = sol.inst.T; t > 0; t--){
			bool found = false;
			int i_start = (t == 1) ? 0 : current_j;
			for(int i = i_start; i >= 0; i--){
				if(pi_value[t-1][i] <= NEG_INF / 2.0) continue;
				if(current_j <= i + sol.inst.deltat[t-1]){
					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][0])) < eps){
						arcbool[t][i][current_j][0] = 1; 
						current_j = i; 
						found = true; 
						break; 
					}

					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][1])) < eps){
						arcbool[t][i][current_j][1] = 1; 
						current_j = i; 
						found = true; 
						break;
					}
				}
			}

			if(!found){
				cerr << "[Integrity Warning] KC_benders_Subproblem_Unique_Dual (early): backtracking stalled at t=" << t << ", j=" << current_j << endl;
				break;
			}
		}
		if(current_j != 0){
			cerr << "[Integrity Warning] KC_benders_Subproblem_Unique_Dual (early): did not reach source (0, 0); ended at j=" << current_j << endl;
		}
	}

	return arcbool;
}

/**
 * @brief Adversarial subproblem for KCOG (Knowledge Compilation with Spatial Orthogonality;
 *        see [5], Sec. 5.4 & Annex N).
 *
 * Extracts up to N spatially diverse adversarial paths using greedy MaxMin dispersion:
 *   1. Extracts P_opt via DFS and unconditionally selects P_opt[0] (convergence guarantee).
 *   2. Forms a single combined candidate pool from the remaining optimal paths and DFS-extracted
 *      strictly suboptimal paths in [sub_OPT, ub_cost).
 *   3. Iteratively adds the candidate path maximizing its minimum L1 distance to the already
 *      selected set: argmax_{p in Pool} min_{s in P_sel} d_L1(p, s), until |P_sel| == N.
 *   4. Factorizes all selected paths into the partial budget graph `arcbool`.
 *
 * @param sol                Fixed master production plan (X, Y).
 * @param approx_coeff       Relaxation coefficient tau in [0, 1].
 * @param nb_path_to_select  Strict path quota N per iteration.
 * @param use_graph_export   If true, exports the extracted subgraph to JSON.
 * @param limit_number_paths DFS truncation limit L per pool.
 * @param ub_cost            Output reference receiving the exact worst-case cost (UB).
 * @param eps                Numerical tolerance for Bellman equality checks.
 * @return                   4D binary arc tensor encoding G''.
 *
 * @complexity               O(T * Gamma^2 + L * T * Gamma + L * N^2 * T)
 */
vector<vector<vector<vector<int> > > > KC_benders_Subproblem_OG(const Solution& sol, double approx_coeff, int nb_path_to_select, bool use_graph_export, int limit_number_paths, double& ub_cost, double eps){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(sol.inst.T, sol.inst.Gamma);
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);

	// ========================== Forward
	ub_cost = compute_forward_dp(sol, costs, pi_value);

	// ========================== Backtrack
	double sub_OPT = compute_relaxation_bound(sol.obj_val, ub_cost, approx_coeff);

	vector<int> opt_terminals, subopt_terminals;
	for(int i = 0; i < sol.inst.Gamma+1; i++){
		if(pi_value[sol.inst.T][i] <= NEG_INF / 2.0) continue;
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			opt_terminals.push_back(i);
		} else if(pi_value[sol.inst.T][i] >= sub_OPT - eps){
			subopt_terminals.push_back(i);
		}
	}

	vector<Path> optimal_paths;
	vector<Path> subopt_paths;
	vector<Path> candidates_path;
	vector<Path> selected_paths;

	extract_paths_from_terminals(opt_terminals, pi_value, costs, sol, optimal_paths, limit_number_paths, eps);

	if(!optimal_paths.empty()){					// Convergence guarantee: take first optimal path
		selected_paths.push_back(optimal_paths[0]);
		for(size_t k = 1; k < optimal_paths.size(); k++){
			candidates_path.push_back(optimal_paths[k]);
		}
	}

	// Extract strictly sub-optimal paths with their own dedicated quota L (not starved by optimal_paths)
	extract_paths_from_terminals(subopt_terminals, pi_value, costs, sol, subopt_paths, limit_number_paths, eps);
	for(const auto& p : subopt_paths){
		candidates_path.push_back(p);
	}

	if(!candidates_path.empty()){
		while((int)selected_paths.size() < nb_path_to_select && !candidates_path.empty()){	// MaxMin L1 distance
			double best_max_min_distance = -1.0;
			int best_candidate_index = -1;
			for(size_t c = 0; c < candidates_path.size(); c++){
				double min_distance_selected = 1e18;
				for(size_t s = 0; s < selected_paths.size(); s++){
					double dist = calculate_L1_distance(candidates_path[c], selected_paths[s]);
					if(dist < min_distance_selected) min_distance_selected = dist;
				}

				if(min_distance_selected > best_max_min_distance){
					best_max_min_distance = min_distance_selected;
					best_candidate_index = (int)c;
				}
			}

			if(best_candidate_index == -1) break;
			selected_paths.push_back(candidates_path[best_candidate_index]);
			candidates_path.erase(candidates_path.begin() + best_candidate_index);
		}
	}

	for(size_t p = 0; p < selected_paths.size(); p++){	// Mark only the arcs on the selected paths
		for(size_t a = 0; a < selected_paths[p].size(); a++){
			Arc_Decision arc = selected_paths[p][a];
			arcbool[arc.t][arc.i][arc.j][arc.type] = 1;
		}

		int final_budget = selected_paths[p].back().j;	// Connect end of path to node T+1
		arcbool[sol.inst.T+1][final_budget][0][0] = 1;
		arcbool[sol.inst.T+1][final_budget][0][1] = 1;
	}

	if(use_graph_export){
		export_budget_graph_json(sol, pi_value, costs, arcbool);
	}

	return arcbool;
}

/**
 * @brief Adversarial subproblem for KCOGL (Lexicographical Spatial Orthogonality;
 *        see [5], Sec. 5.5 & Annex O).
 *
 * Refines KCOG with a lexicographical two-phase MaxMin selection strategy so that strictly
 * optimal worst-case paths are never discarded in favor of distant suboptimal ones:
 *   - Phase 1: selects P_opt[0] (convergence guarantee), then applies greedy MaxMin L1
 *     dispersion exclusively over the remaining optimal pool P_opt until |P_sel| == N or P_opt is empty.
 *   - Phase 2: only if |P_sel| < N, extracts suboptimal paths in [sub_OPT, ub_cost) via DFS
 *     and completes P_sel via MaxMin L1 dispersion against the current P_sel.
 *
 * @param sol                Fixed master production plan (X, Y).
 * @param approx_coeff       Relaxation coefficient tau in [0, 1].
 * @param nb_path_to_select  Strict path quota N per iteration.
 * @param use_graph_export   If true, exports the extracted subgraph to JSON.
 * @param limit_number_paths DFS truncation limit L per pool.
 * @param ub_cost            Output reference receiving the exact worst-case cost (UB).
 * @param eps                Numerical tolerance for Bellman equality checks.
 * @return                   4D binary arc tensor encoding G''.
 *
 * @complexity               O(T * Gamma^2 + L * T * Gamma + L * N^2 * T)
 */
vector<vector<vector<vector<int> > > > KC_benders_Subproblem_OGL(const Solution& sol, double approx_coeff, int nb_path_to_select, bool use_graph_export, int limit_number_paths, double& ub_cost, double eps){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(sol.inst.T, sol.inst.Gamma);
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);

	// ========================== Forward
	ub_cost = compute_forward_dp(sol, costs, pi_value);

	// ========================== Backtrack
	double sub_OPT = compute_relaxation_bound(sol.obj_val, ub_cost, approx_coeff);

	vector<int> opt_terminals, subopt_terminals;
	for(int i = 0; i < sol.inst.Gamma+1; i++){
		if(pi_value[sol.inst.T][i] <= NEG_INF / 2.0) continue;
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			opt_terminals.push_back(i);
		} else if(pi_value[sol.inst.T][i] >= sub_OPT - eps){
			subopt_terminals.push_back(i);
		}
	}

	vector<Path> candidates_path;
	vector<Path> optimal_paths;
	vector<Path> selected_paths;

	extract_paths_from_terminals(opt_terminals, pi_value, costs, sol, optimal_paths, limit_number_paths, eps);
 
	if(!optimal_paths.empty()){					// MaxMin on the optimal set
		selected_paths.push_back(optimal_paths[0]);
		optimal_paths.erase(optimal_paths.begin());
		while((int)selected_paths.size() < nb_path_to_select && !optimal_paths.empty()){
			double best_max_min_distance = -1.0;
			int best_candidate_index = -1;
			for(size_t o = 0; o < optimal_paths.size(); o++){
				double min_distance_selected = 1e18;
				for(size_t s = 0; s < selected_paths.size(); s++){
					double dist = calculate_L1_distance(optimal_paths[o], selected_paths[s]);
					if(dist < min_distance_selected) min_distance_selected = dist;
				}

				if(min_distance_selected > best_max_min_distance){
					best_max_min_distance = min_distance_selected;
					best_candidate_index = (int)o;
				}
			}

			if(best_candidate_index == -1) break;
			selected_paths.push_back(optimal_paths[best_candidate_index]);
			optimal_paths.erase(optimal_paths.begin() + best_candidate_index);
		}
	}

	if((int)selected_paths.size() < nb_path_to_select){	// Complete with sub-optimal paths
		extract_paths_from_terminals(subopt_terminals, pi_value, costs, sol, candidates_path, limit_number_paths, eps);

		if(!candidates_path.empty()){					// MaxMin L1 distance on the sub-optimal set
			while((int)selected_paths.size() < nb_path_to_select && !candidates_path.empty()){
				double best_max_min_distance = -1.0;
				int best_candidate_index = -1;
				for(size_t c = 0; c < candidates_path.size(); c++){
					double min_distance_selected = 1e18;
					for(size_t s = 0; s < selected_paths.size(); s++){
						double dist = calculate_L1_distance(candidates_path[c], selected_paths[s]);
						if(dist < min_distance_selected) min_distance_selected = dist;
					}

					if(min_distance_selected > best_max_min_distance){
						best_max_min_distance = min_distance_selected;
						best_candidate_index = (int)c;
					}
				}

				if(best_candidate_index == -1) break;
				selected_paths.push_back(candidates_path[best_candidate_index]);
				candidates_path.erase(candidates_path.begin() + best_candidate_index);
			}
		}
	}

	for(size_t p = 0; p < selected_paths.size(); p++){	// Mark only the arcs on the selected paths
		for(size_t a = 0; a < selected_paths[p].size(); a++){
			Arc_Decision arc = selected_paths[p][a];
			arcbool[arc.t][arc.i][arc.j][arc.type] = 1;
		}

		int final_budget = selected_paths[p].back().j;
		arcbool[sol.inst.T+1][final_budget][0][0] = 1;
		arcbool[sol.inst.T+1][final_budget][0][1] = 1;
	}

	if(use_graph_export){
		export_budget_graph_json(sol, pi_value, costs, arcbool);
	}

	return arcbool;
}

/**
 * @brief Main iterative loop of the Extended Adversarial Benders / Knowledge Compilation
 *        method (BAE / KC; see [1], Sec. 5.4.5, Alg. 11; [2], Alg. 3).
 *
 * Algorithm workflow:
 *   1. Initializes the partial budget graph to the nominal path G' <- G_hat and solves the
 *      initial master MILP P'_{G'} to obtain production plan X and lower bound LB = sol.obj_val.
 *   2. Dispatches the selected adversarial subproblem (`method`) to compute exact upper bound
 *      UB = ub_cost and extract a partial budget graph G'' of worst-case / relaxed scenarios.
 *   3. Checks convergence: stops if UB <= LB + benders_tol (where benders_tol is aligned with
 *      CPLEX_MIP_GAP = 1e-5) or if Merge(G', G'') adds no effective new arc.
 *   4. Updates G' <- Merge(G', G'') and re-solves P'_{G'} until convergence, `max_iter`, or `max_time_s`.
 *
 * @param inst               Problem instance to solve.
 * @param approx_coeff       Relaxation coefficient tau in [0, 1] (used by KC, KCRDK, KCRDKL, KCOG, KCOGL).
 * @param method             Selected KC_Method extraction heuristic.
 * @param use_graph_export   If true, exports adversarial subgraphs to JSON.
 * @param limit_number_paths DFS truncation limit L (used by DFS-based heuristics).
 * @param nb_path_to_select  Path quota N per iteration (used by quota-bounded heuristics).
 * @param eps                Numerical tolerance for DP Bellman equality checks.
 * @param max_iter           Safety upper bound on the number of Benders iterations.
 * @param max_time_s         Wall-clock timeout in seconds.
 * @param p_few              Bernoulli probability for SelectFew (1.0 for BAE_All, 1/T for BAE_Few).
 * @param typed_arcs         Passed to KC_benders_Master & merge_budget_graph (false = Portoleau [1]).
 * @return                   Benders_Result summarizing iterations, timings, optimal value, and plan X*.
 */
Benders_Result KC_benders_Main(Instance inst, double approx_coeff, KC_Method method, bool use_graph_export, int limit_number_paths, int nb_path_to_select, double eps, int max_iter, int max_time_s, double p_few, bool typed_arcs = false){
	auto start = high_resolution_clock::now();
	Solution sol;
	vector<vector<vector<vector<int> > > > arcsol = init_graph(inst);
	vector<vector<vector<vector<int> > > > arcsol_new;
	double total_time_master = 0.0;
	double total_time_subproblem = 0.0;
	double proc_time;
	int i = 1;					// Iteration counter unified across BA, BAO and KC (1 = initial nominal solve + 1st subproblem)
	bool stopCriterion = false;
	double ub_cost = 0.0;
	mt19937 rng(42);			// Fixed seed for reproducibility

	auto start_m = high_resolution_clock::now();	// First resolution of the master problem
	sol = KC_benders_Master(inst, arcsol, typed_arcs);
	auto stop_m = high_resolution_clock::now();
	total_time_master += duration_cast<microseconds>(stop_m - start_m).count() * 1e-6;	

	while(!stopCriterion){
		auto start_s = high_resolution_clock::now();
		switch(method){
			case KC_Method::KC:
				arcsol_new = KC_benders_Subproblem(sol, approx_coeff, use_graph_export, ub_cost, eps, p_few, rng);
				break;

			case KC_Method::KCRDK:
				arcsol_new = KC_benders_Subproblem_RDK(sol, approx_coeff, nb_path_to_select, use_graph_export, limit_number_paths, ub_cost, eps, rng);
				break;

			case KC_Method::KCRDKL:
				arcsol_new = KC_benders_Subproblem_RDKL(sol, approx_coeff, nb_path_to_select, use_graph_export, limit_number_paths, ub_cost, eps, rng);
				break;

			case KC_Method::KCU_late:
				arcsol_new = KC_benders_Subproblem_Unique_late(sol, eps, ub_cost);
				break;
			
			case KC_Method::KCU_early:
				arcsol_new = KC_benders_Subproblem_Unique_early(sol, eps, ub_cost);
				break;

			case KC_Method::KCUD:
				arcsol_new = KC_benders_Subproblem_Unique_Dual(sol, eps, ub_cost);
				break;

			case KC_Method::KCOG:
				arcsol_new = KC_benders_Subproblem_OG(sol, approx_coeff, nb_path_to_select, use_graph_export, limit_number_paths, ub_cost, eps);
				break;

			case KC_Method::KCOGL:
				arcsol_new = KC_benders_Subproblem_OGL(sol, approx_coeff, nb_path_to_select, use_graph_export, limit_number_paths, ub_cost, eps);
				break;
		}

		auto stop_s = high_resolution_clock::now();
		total_time_subproblem += duration_cast<microseconds>(stop_s - start_s).count() * 1e-6;

		double benders_tol = compute_benders_tol(sol.obj_val);
		if(ub_cost <= sol.obj_val + benders_tol){ 			// Optimal robust solution found
			stopCriterion = true;
			break;
		}

		bool added_new_arc = false;
		arcsol = merge_budget_graph(arcsol, arcsol_new, added_new_arc, typed_arcs);
		if(!added_new_arc){									// All adversarial arcs are already in the master graph: avoid cycling
			stopCriterion = true;
			break;
		}

		auto start_m2 = high_resolution_clock::now();
		sol = KC_benders_Master(inst, arcsol, typed_arcs);	// Proposes a new solution according to the merge
		auto stop_m2 = high_resolution_clock::now();
		total_time_master += duration_cast<microseconds>(stop_m2 - start_m2).count() * 1e-6;

		auto current_time = high_resolution_clock::now();
		long long elapsed_s = duration_cast<seconds>(current_time - start).count();

		if(elapsed_s >= max_time_s){
			cout << "TIMEOUT: benders stop." << endl;
			break;
		}

		if(i >= max_iter){
			cout << "MAXITER: benders stop." << endl;
			break;
		}

		i++;
		cout << "Iteration " << i << " - Master Obj (LB): " << sol.obj_val << " | Subproblem Cost (UB): " << ub_cost << endl;
	}

	auto stop = high_resolution_clock::now();
	auto duration = duration_cast<microseconds>(stop - start);
	proc_time = duration.count() * 1e-6;

	return {i, proc_time, total_time_master, total_time_subproblem, sol.obj_val, sol};
}

// ========================================================================================================================================================================================================
// ========================================================================================================================================================================================================
// ================================================================================= Standard Benders Decomposition code ==================================================================================
// ========================================================================================================================================================================================================
// ========================================================================================================================================================================================================

/**
 * @brief Solves the primal epigraph Master MILP P_U for Standard Adversarial Benders (BA / BAO)
 *        over an explicit finite scenario list U subseteq U_all (see [1], Sec. 5.3.1, Eq. 5.1–5.5).
 *
 * Mathematical formulation P_U:
 *   min   z
 *   s.t.  sum_{t=1}^T ( cI * I_{t, l} + cB * B_{t, l} + cP * y_t - bP * s_{t, l} ) <= z   [forall l in U]           (Eq. 5.1)
 *         B_{t, l} - I_{t, l} = D_t^l - X_t                                               [forall t <= T, l in U]    (Eq. 5.2)
 *         sum_{i=1}^t s_{i, l} = D_t^l - B_{t, l}                                         [forall t <= T, l in U]    (Eq. 5.3)
 *         0 <= X_t - X_{t-1} <= C_t * y_t  (t >= 2),   0 <= X_1 <= C_1 * y_1              [tight CLSP capacity + setup]    (Eq. 5.4–5.5)
 *         B_{t, l}, I_{t, l}, s_{t, l} >= 0,   y_t in {0, 1}.
 *
 * Model size: O(T * |U|) continuous variables and constraints, O(T) binary variables.
 * Because each scenario in U adds a dedicated block of O(T) variables and balance constraints,
 * P_U scales linearly with |U| without sub-path factorization (in contrast to KC_benders_Master).
 *
 * @param inst      Problem instance (T, Gamma, costs, nominal demands, capacities).
 * @param scenarios Explicit list U of cumulative demand scenarios D^l = (D_1^l, ..., D_T^l).
 * @return          Optimal master Solution (X, x, Y, and lower bound obj_val = z*).
 *
 * @note            CPLEX settings match KC_benders_Master identically (CPLEX_THREADS = 1,
 *                  CPLEX_MIP_GAP = 1e-5) to guarantee an unbiased runtime comparison.
 */
Solution BA_benders_Master(const Instance& inst, const vector<vector<double> >& scenarios){
	Solution sol;
	sol.inst = inst;
	IloEnv env;
	IloModel model(env);
	IloNumVar z(env, -IloInfinity, IloInfinity);
	z.setName("z");
	IloNumVarArray X(env, inst.T);
	IloArray<IloNumVarArray> s(env, scenarios.size());
	IloArray<IloNumVarArray> B(env, scenarios.size());
	IloArray<IloNumVarArray> I(env, scenarios.size());
	IloBoolVarArray Y(env, inst.T);

	for(int t = 0; t < inst.T; t++){			// Production and setup variables (independent of scenarios)
		char name[80];
		X[t] = IloNumVar(env, 0, IloInfinity, IloNumVar::Float);
		sprintf(name, "X_%d", t);
		X[t].setName(name);

		sprintf(name, "y_%d", t);
		Y[t].setName(name);
	}

	for(size_t o = 0; o < scenarios.size(); o++){	// Variables for each scenario
		s[o] = IloNumVarArray(env, inst.T);
		B[o] = IloNumVarArray(env, inst.T);
		I[o] = IloNumVarArray(env, inst.T);
		for(int t = 0; t < inst.T; t++){
			char name[80];
			s[o][t] = IloNumVar(env);
			sprintf(name, "s_%zu_%d", o, t);
			s[o][t].setName(name);

			B[o][t] = IloNumVar(env);
			sprintf(name, "B_%zu_%d", o, t);
			B[o][t].setName(name);
	
			I[o][t] = IloNumVar(env);
			sprintf(name, "I_%zu_%d", o, t);
			I[o][t].setName(name);
		}
	}

	for(int t = 1; t < inst.T; t++){		// Non-decreasing cumulative production (x_t = X_t - X_{t-1} >= 0)
		model.add(X[t] >= X[t-1]);
	}

	for(int t = 0; t < inst.T; t++){
		for(size_t o = 0; o < scenarios.size(); o++){
			model.add(B[o][t] - I[o][t] == scenarios[o][t] - X[t]); // Eq. (5.2) in [1]: inventory/backorder flow balance
			IloExpr expr(env);
			for(int i = 0; i <= t; i++){
				expr += s[o][i];
			}

			model.add(expr == scenarios[o][t] - B[o][t]);			// Eq. (5.3) in [1]: cumulative sales consistency
			expr.end();
		}
	}

	// Per-period marginal capacity & tight setup linking: 0 <= X_t - X_{t-1} <= C_t * y_t (CLSP, ROADEF 2022)
	for(int t = 1; t < inst.T; t++){
		model.add(X[t] - X[t-1] <= inst.cap[t] * Y[t]);				// Eq. (5.4) in [1] with tight local M_t = C_t (t >= 2)
	}

	model.add(X[0] <= inst.cap[0] * Y[0]);							// Eq. (5.5) in [1] with tight local M_1 = C_1 (t = 1)

	for(size_t o = 0; o < scenarios.size(); o++){					// Eq. (5.1) in [1]: epigraph scenario cost cuts
		IloExpr expr(env);
		for(int t = 0; t < inst.T; t++){
			expr += (inst.cI*I[o][t] + inst.cB*B[o][t] + inst.cP*Y[t] - inst.bP*s[o][t]);
		}

		model.add(z >= expr);
		expr.end();
	}

	model.add(IloMinimize(env, z));	// Objective value

	IloCplex cplex(model);			// Resolution of the model (identical CPLEX settings to KC_benders_Master)
	cplex.setParam(IloCplex::Param::MIP::Display, 0);
	cplex.setOut(env.getNullStream());
	cplex.setParam(IloCplex::Param::Threads, CPLEX_THREADS);
	cplex.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, CPLEX_MIP_GAP);

	if(!cplex.solve()){
		env.error() << "Error: Failed to optimize LP." << endl;
		throw(-1);
	}

	vector<double> Xt(inst.T);
	sol.Yt.resize(inst.T);

	for(int t = 0; t < inst.T; t++){
		Xt[t] = cplex.getValue(X[t]);
		sol.Yt[t] = (int)round(cplex.getValue(Y[t]));
	}

	sol.Xt = Xt;
	sol.xt = cumulToStandard(sol.Xt);
	sol.obj_val = cplex.getObjValue();
	env.end();

	return sol;
}

/**
 * @brief Adversarial subproblem for BAU_late (non-factorized counterpart of KCU_late; see [5], Sec. 5.3).
 *
 * Runs the forward DP pass and performs greedy late-consumption backtracking (starting from the
 * lowest optimal terminal budget at t = T, scanning predecessors i = 0 -> current_j) to reconstruct
 * one explicit worst-case cumulative demand vector D = (D_1, ..., D_T) in U:
 *   - Type 0 arc: D_t = D_hat_t - (current_j - i)
 *   - Type 1 arc: D_t = D_hat_t + (current_j - i)
 *
 * @param sol Fixed master production plan (X, Y).
 * @param eps Numerical tolerance for Bellman optimality checks.
 * @return    Vector containing the single reconstructed worst-case Solution_ADV.
 *
 * @complexity O(T * Gamma^2) for forward DP + O(T * Gamma) for backtracking.
 */
vector<Solution_ADV> BA_benders_Subproblem_Unique_late(const Solution& sol, double eps){
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);
	
	// ========================== Forward
	double ub_cost = compute_forward_dp(sol, costs, pi_value);
	
	// ========================== Backtrack
	vector<Solution_ADV> adv_scenarios;
	int current_j = -1;

	for(int i = 0; i < sol.inst.Gamma+1; i++){		// Lowest optimal terminal budget (late consumption)
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			current_j = i;
			break;
		}
	}

	if(current_j != -1){
		Solution_ADV adv_late;
		adv_late.Dt.resize(sol.inst.T, 0.0);
		
		for(int t = sol.inst.T; t > 0; t--){		// Late consumption (0 to current_j)
			bool found = false;
			int i_end = (t == 1) ? 0 : current_j;
			for(int i = 0; i <= i_end; i++){
				if(pi_value[t-1][i] <= NEG_INF / 2.0) continue;
				if(current_j <= i + sol.inst.deltat[t-1]){
					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][0])) < eps){	// Type 0
						adv_late.Dt[t-1] = sol.inst.Dt[t-1] - (current_j - i);
						current_j = i; 
						found = true; 
						break;
					}

					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][1])) < eps){	// Type 1
						adv_late.Dt[t-1] = sol.inst.Dt[t-1] + (current_j - i);
						current_j = i; 
						found = true; 
						break;
					}
				}
			}

			if(!found){
				cerr << "[Integrity Warning] BA_benders_Subproblem_Unique_late: backtracking stalled at t=" << t << ", j=" << current_j << endl;
				break;
			}
		}
		if(current_j != 0){
			cerr << "[Integrity Warning] BA_benders_Subproblem_Unique_late: did not reach source (0, 0); ended at j=" << current_j << endl;
		}

		verify_reconstructed_scenario(sol, adv_late.Dt, ub_cost, "BA_benders_Subproblem_Unique_late");
		adv_scenarios.push_back(adv_late);
	}

	return adv_scenarios;
}

/**
 * @brief Adversarial subproblem for BAU_early (non-factorized counterpart of KCU_early; see [5], Sec. 5.3).
 *
 * Starts from the highest optimal terminal budget at t = T and scans predecessors downward
 * (i = current_j -> 0), reconstructing a single explicit worst-case scenario D in U that
 * concentrates budget expenditure as early as possible.
 *
 * @param sol Fixed master production plan (X, Y).
 * @param eps Numerical tolerance for Bellman optimality checks.
 * @return    Vector containing the single reconstructed worst-case Solution_ADV.
 *
 * @complexity O(T * Gamma^2) for forward DP + O(T * Gamma) for backtracking.
 */
vector<Solution_ADV> BA_benders_Subproblem_Unique_early(const Solution& sol, double eps){
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);
	
	// ========================== Forward
	double ub_cost = compute_forward_dp(sol, costs, pi_value);
	
	// ========================== Backtrack
	vector<Solution_ADV> adv_scenarios;
	int current_j = -1;

	for(int i = sol.inst.Gamma; i >= 0; i--){		// Highest optimal terminal budget (early consumption)
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			current_j = i;
			break;
		}
	}

	if(current_j != -1){
		Solution_ADV adv_early;
		adv_early.Dt.resize(sol.inst.T, 0.0);
		
		for(int t = sol.inst.T; t > 0; t--){		// Early consumption (current_j to 0)
			bool found = false;
			int i_start = (t == 1) ? 0 : current_j;
			for(int i = i_start; i >= 0; i--){
				if(pi_value[t-1][i] <= NEG_INF / 2.0) continue;
				if(current_j <= i + sol.inst.deltat[t-1]){
					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][0])) < eps){
						adv_early.Dt[t-1] = sol.inst.Dt[t-1] - (current_j - i);
						current_j = i; 
						found = true; 
						break;
					}
					
					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][1])) < eps){
						adv_early.Dt[t-1] = sol.inst.Dt[t-1] + (current_j - i);
						current_j = i; 
						found = true; 
						break;
					}
				}
			}

			if(!found){
				cerr << "[Integrity Warning] BA_benders_Subproblem_Unique_early: backtracking stalled at t=" << t << ", j=" << current_j << endl;
				break;
			}
		}
		if(current_j != 0){
			cerr << "[Integrity Warning] BA_benders_Subproblem_Unique_early: did not reach source (0, 0); ended at j=" << current_j << endl;
		}

		verify_reconstructed_scenario(sol, adv_early.Dt, ub_cost, "BA_benders_Subproblem_Unique_early");
		adv_scenarios.push_back(adv_early);
	}

	return adv_scenarios;
}

/**
 * @brief Adversarial subproblem for BAUD (non-factorized counterpart of KCUD; see [5], Sec. 5.3).
 *
 * Extracts the two temporally extreme worst-case scenarios (late-consumption from `start_j_late`
 * and early-consumption from `start_j_early`) as explicit cumulative demand vectors. If both
 * extremes degenerate to the same demand vector (within tolerance `eps`), only one is returned.
 *
 * Comparing BAUD against KCUD directly isolates the benefit of DAG factorization when
 * injecting N = 2 scenarios per iteration.
 *
 * @param sol Fixed master production plan (X, Y).
 * @param eps Numerical tolerance for Bellman equality and scenario deduplication checks.
 * @return    Vector of 1 or 2 distinct explicit worst-case Solution_ADV scenarios.
 *
 * @complexity O(T * Gamma^2) for forward DP + O(T * Gamma) for dual backtracking.
 */
vector<Solution_ADV> BA_benders_Subproblem_Unique_Dual(const Solution& sol, double eps){
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);
	
	// ========================== Forward
	double ub_cost = compute_forward_dp(sol, costs, pi_value);
	
	// ========================== Backtrack
	vector<Solution_ADV> adv_scenarios;
	int start_j_late = -1;
	int start_j_early = -1;

	for(int i = 0; i < sol.inst.Gamma+1; i++){		// Search lowest and highest optimal terminal nodes
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			if(start_j_late == -1) start_j_late = i;
			start_j_early = i;
		}
	}

	if(start_j_late != -1){
		Solution_ADV adv_late;
		adv_late.Dt.resize(sol.inst.T, 0.0);
		int current_j = start_j_late;
		
		for(int t = sol.inst.T; t > 0; t--){		// Late consumption (0 to current_j)
			bool found = false;
			int i_end = (t == 1) ? 0 : current_j;
			for(int i = 0; i <= i_end; i++){
				if(pi_value[t-1][i] <= NEG_INF / 2.0) continue;
				if(current_j <= i + sol.inst.deltat[t-1]){
					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][0])) < eps){	// Type 0
						adv_late.Dt[t-1] = sol.inst.Dt[t-1] - (current_j - i);
						current_j = i; 
						found = true; 
						break;
					}

					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][1])) < eps){	// Type 1
						adv_late.Dt[t-1] = sol.inst.Dt[t-1] + (current_j - i);
						current_j = i; 
						found = true; 
						break;
					}
				}
			}

			if(!found){
				cerr << "[Integrity Warning] BA_benders_Subproblem_Unique_Dual (late): backtracking stalled at t=" << t << ", j=" << current_j << endl;
				break;
			}
		}
		if(current_j != 0){
			cerr << "[Integrity Warning] BA_benders_Subproblem_Unique_Dual (late): did not reach source (0, 0); ended at j=" << current_j << endl;
		}

		verify_reconstructed_scenario(sol, adv_late.Dt, ub_cost, "BA_benders_Subproblem_Unique_Dual (late)");
		adv_scenarios.push_back(adv_late);

		Solution_ADV adv_early;
		adv_early.Dt.resize(sol.inst.T, 0.0);
		current_j = start_j_early;
		
		for(int t = sol.inst.T; t > 0; t--){		// Early consumption (current_j to 0)
			bool found = false;
			int i_start = (t == 1) ? 0 : current_j;
			for(int i = i_start; i >= 0; i--){
				if(pi_value[t-1][i] <= NEG_INF / 2.0) continue;
				if(current_j <= i + sol.inst.deltat[t-1]){
					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][0])) < eps){
						adv_early.Dt[t-1] = sol.inst.Dt[t-1] - (current_j - i);
						current_j = i; 
						found = true; 
						break;
					}
					
					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][1])) < eps){
						adv_early.Dt[t-1] = sol.inst.Dt[t-1] + (current_j - i);
						current_j = i; 
						found = true; 
						break;
					}
				}
			}

			if(!found){
				cerr << "[Integrity Warning] BA_benders_Subproblem_Unique_Dual (early): backtracking stalled at t=" << t << ", j=" << current_j << endl;
				break;
			}
		}
		if(current_j != 0){
			cerr << "[Integrity Warning] BA_benders_Subproblem_Unique_Dual (early): did not reach source (0, 0); ended at j=" << current_j << endl;
		}

		verify_reconstructed_scenario(sol, adv_early.Dt, ub_cost, "BA_benders_Subproblem_Unique_Dual (early)");

		bool is_identical = true;
		for(int t = 0; t < sol.inst.T; t++){		// Avoid duplicate scenario
			if(abs(adv_late.Dt[t] - adv_early.Dt[t]) > eps){
				is_identical = false;
				break;
			}
		}
		
		if(!is_identical){
			adv_scenarios.push_back(adv_early);
		}
	}

	return adv_scenarios;
}

/**
 * @brief Adversarial subproblem for BAN (non-factorized multi-scenario BA extracting up to N scenarios).
 *
 * Uses deterministic DFS backtracking distributed across qualifying terminal nodes to collect up
 * to N = nb_path_to_select explicit scenarios: strictly optimal paths first (guaranteed worst-case
 * cut at index 0), completed if needed by suboptimal paths with terminal potential
 * >= sub_OPT = LB + tau * (UB - LB). Each path is converted back into an explicit cumulative
 * demand vector D in U for BA_benders_Master.
 *
 * @param sol               Fixed master production plan (X, Y).
 * @param approx_coeff      Relaxation coefficient tau in [0, 1].
 * @param nb_path_to_select Maximum number of explicit scenarios N to return per iteration.
 * @param eps               Numerical tolerance for Bellman equality checks.
 * @return                  Vector of up to N explicit Solution_ADV scenarios (optimal scenario first).
 *
 * @complexity              O(T * Gamma^2 + N * T * Gamma)
 */
vector<Solution_ADV> BA_benders_Subproblem_N(const Solution& sol, double approx_coeff, int nb_path_to_select, double eps){
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);
	
	// ========================== Forward
	double ub_cost = compute_forward_dp(sol, costs, pi_value);
	
	// ========================== Backtrack
	double sub_OPT = compute_relaxation_bound(sol.obj_val, ub_cost, approx_coeff);

	vector<int> opt_terminals, subopt_terminals;
	for(int i = 0; i < sol.inst.Gamma+1; i++){
		if(pi_value[sol.inst.T][i] <= NEG_INF / 2.0) continue;
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			opt_terminals.push_back(i);
		} else if(pi_value[sol.inst.T][i] >= sub_OPT - eps){
			subopt_terminals.push_back(i);
		}
	}

	vector<Path> collected_paths;
	extract_paths_from_terminals(opt_terminals, pi_value, costs, sol, collected_paths, nb_path_to_select, eps);

	if((int)collected_paths.size() < nb_path_to_select){	// Complete with sub-optimal paths
		int remaining = nb_path_to_select - (int)collected_paths.size();
		extract_paths_from_terminals(subopt_terminals, pi_value, costs, sol, collected_paths, remaining, eps);
	}
	
	vector<Solution_ADV> adv_scenarios;

	for(size_t p = 0; p < collected_paths.size(); p++){	// Reconstruct demand scenarios from paths
		Solution_ADV adv;
		adv.Dt.resize(sol.inst.T, 0.0);
		for(size_t a = 0; a < collected_paths[p].size(); a++){
			Arc_Decision arc = collected_paths[p][a];
			int t = arc.t;
			int i = arc.i;
			int j = arc.j;

			if(arc.type == 0){
				adv.Dt[t-1] = sol.inst.Dt[t-1] - (j - i);
			} else{
				adv.Dt[t-1] = sol.inst.Dt[t-1] + (j - i);
			}
		}
		if(p == 0){
			verify_reconstructed_scenario(sol, adv.Dt, ub_cost, "BA_benders_Subproblem_N");
		}
		adv_scenarios.push_back(adv);
	}

	return adv_scenarios;
}

/**
 * @brief Main iterative cutting-set loop for non-factorized Adversarial Benders variants
 *        (BAN, BAU_late, BAU_early, BAUD; see [4, 5]).
 *
 * Mirrors BA_benders_Main while supporting custom single- or multi-scenario extraction strategies
 * (`BAO_Method`). Deduplicates returned scenarios against the existing list U via scenario_exists()
 * and terminates when UB <= LB + benders_tol, no new scenario is added, or resource limits trigger.
 *
 * @param inst              Problem instance to solve.
 * @param approx_coeff      Relaxation coefficient tau in [0, 1] (used by BAN).
 * @param method            Selected BAO_Method strategy.
 * @param nb_path_to_select Scenario quota N per iteration (used by BAN).
 * @param eps               Numerical tolerance for DP Bellman checks.
 * @param max_iter          Maximum allowed Benders iterations.
 * @param max_time_s        Wall-clock timeout in seconds.
 * @return                  Benders_Result summarizing iterations, timings, optimal value, and plan X*.
 */
Benders_Result BAO_benders_Main(Instance inst, double approx_coeff, BAO_Method method, int nb_path_to_select, double eps, int max_iter, int max_time_s){
	auto start = chrono::high_resolution_clock::now();
	Solution sol;
	vector<Solution_ADV> adv_scenarios;
	vector<vector<double> > scenarios;
	double total_time_master = 0.0;
	double total_time_subproblem = 0.0;
	bool stopCriterion = false;
	double proc_time;
	int i = 1;
	
	scenarios.push_back(inst.Dt);

	auto start_m = chrono::high_resolution_clock::now();
	sol = BA_benders_Master(inst, scenarios);
	auto stop_m = chrono::high_resolution_clock::now();
	total_time_master += chrono::duration_cast<chrono::microseconds>(stop_m - start_m).count() * 1e-6;

	while(!stopCriterion){
		auto start_s = chrono::high_resolution_clock::now();    
		switch(method){
			case BAO_Method::BAN:
				adv_scenarios = BA_benders_Subproblem_N(sol, approx_coeff, nb_path_to_select, eps);
				break;
			
			case BAO_Method::BAU_late:
				adv_scenarios = BA_benders_Subproblem_Unique_late(sol, eps);
				break;

			case BAO_Method::BAU_early:
				adv_scenarios = BA_benders_Subproblem_Unique_early(sol, eps);
				break;

			case BAO_Method::BAUD:
				adv_scenarios = BA_benders_Subproblem_Unique_Dual(sol, eps);
				break;
		}
		
		auto stop_s = chrono::high_resolution_clock::now();
		total_time_subproblem += chrono::duration_cast<chrono::microseconds>(stop_s - start_s).count() * 1e-6;

		if(adv_scenarios.empty()){
			cerr << "Error: BAO subproblem returned no scenario." << endl;
			break;
		}

		double upper_bound_cost = objective_value(sol, adv_scenarios[0].Dt);
		double benders_tol = compute_benders_tol(sol.obj_val);
		if(upper_bound_cost <= sol.obj_val + benders_tol){
			stopCriterion = true;
			break;
		}

		bool added_new = false;
		for(const auto& adv : adv_scenarios){
			if(!scenario_exists(scenarios, adv.Dt)){
				scenarios.push_back(adv.Dt);
				added_new = true;
			}
		}

		if(!added_new){										// All returned scenarios are already in the master: avoid cycling
			stopCriterion = true;
			break;
		}

		auto start_m2 = chrono::high_resolution_clock::now();
		sol = BA_benders_Master(inst, scenarios);
		auto stop_m2 = chrono::high_resolution_clock::now();
		total_time_master += chrono::duration_cast<chrono::microseconds>(stop_m2 - start_m2).count() * 1e-6;

		auto current_time = chrono::high_resolution_clock::now();
		long long elapsed_s = chrono::duration_cast<chrono::seconds>(current_time - start).count();

		if(elapsed_s >= max_time_s){
			cout << "TIMEOUT: benders stop." << endl;
			break;
		}

		if(i >= max_iter){
			cout << "MAXITER: benders stop." << endl;
			break;
		}

		i++;
		cout << "Iteration " << i << " - Master Obj (LB): " << sol.obj_val << " | Subproblem Cost (UB): " << upper_bound_cost << endl;
	}

	auto stop = chrono::high_resolution_clock::now();
	auto duration = chrono::duration_cast<chrono::microseconds>(stop - start);
	proc_time = duration.count() * 1e-6;
	
	return {i, proc_time, total_time_master, total_time_subproblem, sol.obj_val, sol};
}

/**
 * @brief Standard Adversarial Benders subproblem (Adv) via dynamic programming on the
 *        budget graph G = (V, A) (see [1], Sec. 5.3.2; [3]).
 *
 * Computes the exact worst-case cost via compute_forward_dp(), then performs a single consistent
 * backtracking pass from an optimal terminal node (T, current_j) down to the source v_0 = (0, 0)
 * to reconstruct one valid worst-case cumulative demand scenario D = (D_1, ..., D_T) in U.
 *
 * @param sol Fixed master production plan (X, Y).
 * @param eps Numerical tolerance for Bellman optimality checks.
 * @return    Solution_ADV holding the reconstructed worst-case cumulative demand scenario D.
 *
 * @complexity O(T * Gamma^2) for forward DP + O(T * Gamma) for backtracking.
 */
Solution_ADV BA_benders_Subproblem_DP(const Solution& sol, double eps){
	Solution_ADV sol_adv;
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);

	// ========================== Forward
	double ub_cost = compute_forward_dp(sol, costs, pi_value);
	
	// ========================== Backtrack (single consistent optimal path)
	vector<double> scenario(sol.inst.T, 0.0);
	int current_j = -1;

	for(int i = 0; i < sol.inst.Gamma+1; i++){
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			current_j = i;
			break;
		}
	}

	if(current_j != -1){
		for(int t = sol.inst.T; t > 0; t--){
			bool found = false;
			int i_end = (t == 1) ? 0 : current_j;
			for(int i = 0; i <= i_end; i++){
				if(pi_value[t-1][i] <= NEG_INF / 2.0) continue;
				if(current_j <= i + sol.inst.deltat[t-1]){
					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][0])) < eps){
						scenario[t-1] = sol.inst.Dt[t-1] - (current_j - i);
						current_j = i;
						found = true;
						break;
					}

					if(abs(pi_value[t][current_j] - (pi_value[t-1][i] + costs[t][i][current_j][1])) < eps){
						scenario[t-1] = sol.inst.Dt[t-1] + (current_j - i);
						current_j = i;
						found = true;
						break;
					}
				}
			}

			if(!found){
				cerr << "[Integrity Warning] BA_benders_Subproblem_DP: backtracking stalled at t=" << t << ", j=" << current_j << endl;
				break;
			}
		}
		if(current_j != 0){
			cerr << "[Integrity Warning] BA_benders_Subproblem_DP: did not reach source (0, 0); ended at j=" << current_j << endl;
		}
		verify_reconstructed_scenario(sol, scenario, ub_cost, "BA_benders_Subproblem_DP");
	}

	sol_adv.Dt = scenario;
	return sol_adv;
}

/**
 * @brief Main iterative loop of the standard Adversarial Benders / cutting-set method (BA)
 *        (see [1], Sec. 5.3.3, Alg. 9; [2], Alg. 1; [4]).
 *
 * Workflow:
 *   1. Initializes the scenario subset with the nominal scenario U <- {D_hat} and solves P_U.
 *   2. Calls BA_benders_Subproblem_DP() to identify a worst-case scenario D' in U_all for X.
 *   3. Evaluates UB = objective_value(X, D') and terminates if UB <= LB + benders_tol
 *      or if D' is already contained in U (anti-cycling safeguard).
 *   4. Appends D' to U, re-solves P_U, and repeats until convergence or timeout / max_iter.
 *
 * @param inst       Problem instance to solve.
 * @param eps        Numerical tolerance for DP Bellman checks.
 * @param max_iter   Maximum allowed Benders iterations.
 * @param max_time_s Wall-clock timeout in seconds.
 * @return           Benders_Result summarizing iterations, timings, optimal value, and plan X*.
 */
Benders_Result BA_benders_Main(Instance inst, double eps, int max_iter, int max_time_s){
	auto start = high_resolution_clock::now();
	Solution sol;
	Solution_ADV sol_adv;
	vector<vector<double> > scenarios;
	double total_time_master = 0.0;
	double total_time_subproblem = 0.0;
	bool stopCriterion = false;
	double proc_time;
	int i = 1;

	scenarios.push_back(inst.Dt);						// Initialization with the nominal scenario

	auto start_m = high_resolution_clock::now();
	sol = BA_benders_Master(inst, scenarios);			// Proposal for an initial plan X (initial lower bound)
	auto stop_m = high_resolution_clock::now();
	total_time_master += duration_cast<microseconds>(stop_m - start_m).count() * 1e-6;

	while(!stopCriterion){
		auto start_s = high_resolution_clock::now();
		sol_adv = BA_benders_Subproblem_DP(sol, eps);	// The subproblem seeks the worst-case scenario D' against plan X
		auto stop_s = high_resolution_clock::now();
		total_time_subproblem += duration_cast<microseconds>(stop_s - start_s).count() * 1e-6;

		double upper_bound_cost = objective_value(sol, sol_adv.Dt);
		double benders_tol = compute_benders_tol(sol.obj_val);
		if(upper_bound_cost <= sol.obj_val + benders_tol){	// Optimal robust solution found
			stopCriterion = true;
			break;
		}

		if(scenario_exists(scenarios, sol_adv.Dt)){			// Scenario already in master: avoid cycling
			stopCriterion = true;
			break;
		}

		scenarios.push_back(sol_adv.Dt);

		auto start_m2 = high_resolution_clock::now();
		sol = BA_benders_Master(inst, scenarios);
		auto stop_m2 = high_resolution_clock::now();
		total_time_master += duration_cast<microseconds>(stop_m2 - start_m2).count() * 1e-6;

		auto current_time = high_resolution_clock::now();
		long long elapsed_s = duration_cast<seconds>(current_time - start).count();

		if(elapsed_s >= max_time_s){
			cout << "TIMEOUT: benders stop." << endl;
			break;
		}

		if(i >= max_iter){
			cout << "MAXITER: benders stop." << endl;
			break;
		}

		i++;
		cout << "Iteration " << i << " - Master Obj (LB): " << sol.obj_val << " | Subproblem Cost (UB): " << upper_bound_cost << endl;
	}

	auto stop = high_resolution_clock::now();
	auto duration = duration_cast<microseconds>(stop - start);
	proc_time = duration.count() * 1e-6;
	
	return {i, proc_time, total_time_master, total_time_subproblem, sol.obj_val, sol};
}

// ========================================================================================================================================================================================================
// ========================================================================================================================================================================================================
// ================================================================================ Export & Reporting Helpers ============================================================================================
// ========================================================================================================================================================================================================
// ========================================================================================================================================================================================================

/**
 * @brief Appends a pairwise comparison block (two rows: Method A and Method B) to a CSV file.
 *
 * Columns written:
 *   Method, Gamma, tau, nb_path_to_select, limit_number_paths, iter, time, time_master, time_subproblem
 *
 * @param out                Open output CSV stream.
 * @param nameA              Label of first method.
 * @param resA               Benders_Result of first method.
 * @param nameB              Label of second method.
 * @param resB               Benders_Result of second method.
 * @param Gamma              Uncertainty budget Gamma.
 * @param tau                Relaxation threshold percentage (0 .. 100).
 * @param nb_path_to_select  Path quota N.
 * @param limit_number_paths DFS truncation cap L.
 */
void write_pair_csv(
		ofstream& out,
		const string& nameA, const Benders_Result& resA,
		const string& nameB, const Benders_Result& resB,
		int Gamma, int tau, int nb_path_to_select, int limit_number_paths){

	out << nameA << "," << Gamma << "," << tau << "," << nb_path_to_select << "," << limit_number_paths << ","
		<< resA.iter << "," << resA.time << "," << resA.time_master << "," << resA.time_subproblem << "\n";
	out << nameB << "," << Gamma << "," << tau << "," << nb_path_to_select << "," << limit_number_paths << ","
		<< resB.iter << "," << resB.time << "," << resB.time_master << "," << resB.time_subproblem << "\n";
}

/**
 * @brief Appends a single summary row to the global statistics CSV file (`*_stats.csv`).
 *
 * Columns written:
 *   Method, Gamma, tau, nb_path_to_select, limit_number_paths, time, iter
 *
 * @param out                Open output CSV stream.
 * @param name               Method label.
 * @param res                Benders_Result of the method.
 * @param Gamma              Uncertainty budget Gamma.
 * @param tau                Relaxation threshold percentage (0 .. 100).
 * @param nb_path_to_select  Path quota N.
 * @param limit_number_paths DFS truncation cap L.
 */
void write_stats_row(
		ofstream& out,
		const string& name, const Benders_Result& res,
		int Gamma, int tau, int nb_path_to_select, int limit_number_paths){

	out << name << "," << Gamma << "," << tau << "," << nb_path_to_select << "," << limit_number_paths << ","
		<< res.time << "," << res.iter << "\n";
}

/**
 * @brief Runs Monte Carlo empirical validation on a method's final robust plan X* and prints
 *        a formatted statistical report (EAC_hat, std_dev, 95% CI, WCS vs TWC) to stdout.
 *
 * @param name          Method label displayed in the header.
 * @param res           Benders_Result containing the optimal robust solution X* and TWC.
 * @param num_scenarios Number of Monte Carlo scenarios N_MC.
 */
void print_monte_carlo(const string& name, const Benders_Result& res, int num_scenarios){
	MonteCarlo_Result mc_robuste = run_monte_carlo(res.final_solution, num_scenarios);
	cout << "\n--- Monte Carlo evaluation of the " << name << " plan on " << num_scenarios << " demands ---" << endl;
	cout << "Expected average cost                : " << mc_robuste.mean_cost << endl;
	cout << "Standard deviation                   : " << mc_robuste.std_dev << endl;
	cout << "CI (95%)                             : [" << mc_robuste.ci_lower << "; " << mc_robuste.ci_upper << "]" << endl;
	cout << "Worst case simulated                 : " << mc_robuste.worst_case_simulated << endl;
	cout << "Theoretical worst-case cost (Benders): " << res.obj_value << endl;
}

/**
 * @brief Prints compact CLSP structural diagnostics for a Benders solution to verify that
 *        instances are non-trivial (active binary setups, non-saturated capacity, real Benders loop).
 */
void print_clsp_diagnostics(const Benders_Result& res){
	const Solution& sol = res.final_solution;
	const Instance& inst = sol.inst;
	int active_setups = 0;
	double total_cap = 0.0;
	for(int t = 0; t < inst.T; t++){
		if(sol.Yt[t] > 0) active_setups++;
		total_cap += inst.cap[t];
	}
	double total_prod = sol.Xt.empty() ? 0.0 : sol.Xt.back();
	double total_dem = inst.Dt.empty() ? 0.0 : inst.Dt.back();
	double setup_pct = (inst.T > 0) ? (100.0 * active_setups / inst.T) : 0.0;
	double cap_util  = (total_cap > 0.0) ? (100.0 * total_prod / total_cap) : 0.0;
	double d_bar     = (inst.T > 0) ? (total_dem / inst.T) : 0.0;
	double theo_tbo  = (inst.cI > 0 && d_bar > 0.0) ? sqrt((2.0 * inst.cP) / (inst.cI * d_bar)) : 0.0;
	double avg_lot   = (active_setups > 0) ? (total_prod / active_setups) : 0.0;

	cout << "  [CLSP Diag] cI=" << inst.cI << " cB=" << inst.cB << " cP=" << inst.cP << " bP=" << inst.bP
		 << " (TBO=" << fixed << setprecision(2) << theo_tbo << ")"
		 << " | Setups: " << active_setups << "/" << inst.T << " (" << setprecision(1) << setup_pct << "%)"
		 << " | Avg lot: " << avg_lot
		 << " | Prod/Dem: " << setprecision(0) << total_prod << "/" << total_dem
		 << " | Cap util: " << setprecision(1) << cap_util << "%"
		 << " | BA iter=" << res.iter << " (M=" << setprecision(3) << res.time_master << "s, S=" << res.time_subproblem << "s)"
		 << defaultfloat << endl;
}

// ========================================================================================================================================================================================================
// ========================================================================================================================================================================================================
// ================================================================================================= Main =================================================================================================
// ========================================================================================================================================================================================================
// ========================================================================================================================================================================================================

/**
 * @brief Lists and lexicographically sorts all directory entries under `path` (POSIX `dirent`).
 *
 * Sorting ensures deterministic instance processing order across runs and filesystems.
 *
 * @param path Null-terminated filesystem directory path.
 * @return     Sorted vector of entry names (including "." and "..", filtered by caller).
 */
vector<string> list_dir(const char *path){
	vector<string> allfile;
	struct dirent *entry;
	DIR *dir = opendir(path);
   
	if(dir == NULL) return allfile;
   
	while((entry = readdir(dir)) != NULL){
		allfile.push_back(entry->d_name);
	}

	closedir(dir);
	sort(allfile.begin(), allfile.end());
   
	return allfile;
}

/**
 * @brief Experimental benchmark driver comparing standard Adversarial Benders (BA, BAO)
 *        and Extended Adversarial Benders / Knowledge Compilation (BAE / KC) heuristics.
 *
 * Workflow:
 *   1. Configures experiment parameters (N = nb_path_to_select, L = limit_number_paths,
 *      eps, tau, Gamma sweep, typed vs untyped KC ablation flag, and export/Monte Carlo toggles).
 *   2. Creates a timestamped output directory under `./results/` and opens pairwise CSVs,
 *      master/subproblem timing breakdown CSV, global stats CSV, and convergence validation log.
 *   3. Iterates over all instance files in `./toy_instances/` (or `./hand_benders_instances/parsed_instances/`)
 *      and uncertainty budgets Gamma in {1, 21, 41, 61, 81, 101}.
 *   4. Executes all 14 methods (plus optional typed KC ablations), cross-validates every
 *      objective value against the BA reference within tolerance `val_tol`, and writes CSV logs.
 *   5. Optionally evaluates the final instance's robust production plans via 10,000-scenario
 *      Monte Carlo simulation to certify empirical stability (WCS <= TWC).
 *
 * @param argc Command-line argument count (unused; parameters are configured directly below).
 * @param argv Command-line argument vector (unused).
 * @return     0 on normal completion, -1 if no instance file is found.
 */
int main(int argc, const char* argv[]){
	// Monte Carlo parameter
	bool use_monte_carlo = true;
	// Compare typed KC (strict Type 0 / Type 1 separation) vs untyped KC (Portoleau's thesis)
	bool test_typed_kc = false;
	// Simulation parameters
	int nb_path_to_select  = 2;			// Number of paths the subproblem gives to the master at each iteration
	int limit_number_paths = 500;		// Limit number of paths to explore in the subproblem DFS
	double eps             = 1e-4;		// Numerical tolerance for DP Bellman equality checks
	bool use_graph_export  = false;		// Export budget graph to JSON
	bool use_result_export = true;		// True if you want to export the results
	int max_iter           = 100;		// Security limit
	int max_time_s         = 3600;
	string validation_status;
	// Creation of the folder architecture
	auto t_now = std::time(nullptr);
	auto tm = *std::localtime(&t_now);
	// Other parameters
	bool toy_instances = true;			// If you want to use toy_instances or hand_benders_instances
	vector<string> file_list;
	int nbInst = 0;
	Instance inst;
	string filename;

	ostringstream oss_exp;
	oss_exp << "/result_" << put_time(&tm, "%Y-%m-%d_%H%M") << "_n=" << nb_path_to_select << "_l=" << limit_number_paths;
	std::string experience_name = oss_exp.str();
	ostringstream oss_folder;
	oss_folder << "./results" << experience_name;
	std::string folder_path = oss_folder.str();

	if(use_result_export){
		if(fs::create_directories(folder_path)){
			std::cout << "Folder '" << folder_path << "' has been successfully created" << std::endl;
		} else{
			std::cout << "Folder '" << folder_path << "' already exists" << std::endl;
		}

		cout << "Recording of results in: " << folder_path << endl;
	}

	// Open output files only if export is enabled
	ofstream output_BA_BAN, output_BA_KCF, output_BAUl_BAUe, output_BAUl_KCUl, output_BAUD_KCUD;
	ofstream output_KCUl_KCUe, output_KCUl_KCUD, output_KCA_KCF, output_KCRDKL_KCOGL;
	ofstream output_BAUl_KCUlTyped, output_BAUD_KCUDTyped, output_KCUl_KCUlTyped, output_KCUD_KCUDTyped;
	ofstream output_validation, output_time_m_s, output_stats;

	if(use_result_export){
		output_BA_BAN.open(folder_path + experience_name + "_BA_BAN.csv");
		output_BA_KCF.open(folder_path + experience_name + "_BA_KCF.csv");
		output_BAUl_BAUe.open(folder_path + experience_name + "_BAUl_BAUe.csv");
		output_BAUl_KCUl.open(folder_path + experience_name + "_BAUl_KCUl.csv");
		output_BAUD_KCUD.open(folder_path + experience_name + "_BAUD_KCUD.csv");
		output_KCUl_KCUe.open(folder_path + experience_name + "_KCUl_KCUe.csv");
		output_KCUl_KCUD.open(folder_path + experience_name + "_KCUl_KCUD.csv");
		output_KCA_KCF.open(folder_path + experience_name + "_KCA_KCF.csv");
		output_KCRDKL_KCOGL.open(folder_path + experience_name + "_KCRDKL_KCOGL.csv");
		if(test_typed_kc){
			output_BAUl_KCUlTyped.open(folder_path + experience_name + "_BAUl_KCUlTyped.csv");
			output_BAUD_KCUDTyped.open(folder_path + experience_name + "_BAUD_KCUDTyped.csv");
			output_KCUl_KCUlTyped.open(folder_path + experience_name + "_KCUl_KCUlTyped.csv");
			output_KCUD_KCUDTyped.open(folder_path + experience_name + "_KCUD_KCUDTyped.csv");
		}
		output_validation.open(folder_path + experience_name + "_validation.txt");
		output_time_m_s.open(folder_path + experience_name + "_time_m_s.csv");
		output_stats.open(folder_path + experience_name + "_stats.csv");

		output_validation << "Fichier | Gamma | Tau | nb_path_to_select | limit_number_paths | Convergence\n";
		output_validation << "------------------------------------------------------------\n";
		output_time_m_s << "Gamma,tau,nb_path_to_select,limit_number_paths,"
						<< "time_master_BA,time_subproblem_BA,"
						<< "time_master_BAN,time_subproblem_BAN,"
						<< "time_master_BAUl,time_subproblem_BAUl,"
						<< "time_master_BAUe,time_subproblem_BAUe,"
						<< "time_master_BAUD,time_subproblem_BAUD,"
						<< "time_master_KCA,time_subproblem_KCA,"
						<< "time_master_KCF,time_subproblem_KCF,"
						<< "time_master_KCRDK,time_subproblem_KCRDK,"
						<< "time_master_KCRDKL,time_subproblem_KCRDKL,"
						<< "time_master_KCUl,time_subproblem_KCUl,"
						<< "time_master_KCUe,time_subproblem_KCUe,"
						<< "time_master_KCUD,time_subproblem_KCUD,"
						<< "time_master_KCOG,time_subproblem_KCOG,"
						<< "time_master_KCOGL,time_subproblem_KCOGL";
		if(test_typed_kc){
			output_time_m_s << ",time_master_KCUlTyped,time_subproblem_KCUlTyped"
							<< ",time_master_KCUDTyped,time_subproblem_KCUDTyped";
		}
		output_time_m_s << "\n";
	}

	if(toy_instances){
		file_list = list_dir("./toy_instances/");
	} else{
		file_list = list_dir("./hand_benders_instances/parsed_instances/");
	}
	
	int total_files = (int)file_list.size();
	for(int i = 0; i < total_files; i++){
		if(file_list[i] != "." && file_list[i] != ".."){
			nbInst++;
		}
	}

	if(nbInst == 0){	// Security
		cerr << "Error: No valid instance file found. Check the path" << endl;
		return -1;
	} else{
		cout << "Success: " << nbInst << " files found in the instances folder" << endl;
	}

	// Keep last results for Monte Carlo summary
	vector<pair<string, Benders_Result> > last_results;

	for(int f = 0; f < total_files; f++){
		if(file_list[f] == "." || file_list[f] == "..") continue;

		if(toy_instances){
			filename = "toy_instances/" + file_list[f];
		} else{
			filename = "hand_benders_instances/parsed_instances/" + file_list[f];
		}

		// For hand_benders_instances (Annex T), run once with Gamma = 2 instead of repeating 6 times
		vector<int> gamma_values = toy_instances ? vector<int>{1, 21, 41, 61, 81, 101} : vector<int>{2};
		for(int Gamma : gamma_values){
			int tau = 90;
			double approx_coeff = double(tau) / 100.0;
			// Portoleau's thesis (Sec. 5.5.2): BAE_All (KCA) & BAE_Few (KCF) extract strictly optimal paths (tau = 1.0).
			// Set bae_approx_coeff = approx_coeff if you wish to test ROADEF tau-relaxation on BAE as well.
			double bae_approx_coeff = 1.0;

			if(toy_instances){
				inst = read_instance_py(filename, Gamma);
			} else{
				inst = read_hand_instance(filename, Gamma);
			}

			double p_few = 1.0 / double(inst.T);	// Probability for SelectFew heuristic = 1 / T

			cout << "\n" << filename << " " << Gamma << " " << tau << " " << endl;

			// Run all methods
			Benders_Result res_BA     = BA_benders_Main(inst, eps, max_iter, max_time_s);
			cout << "\nBA-----done (Obj:" << res_BA.obj_value << ")" << endl;
			print_clsp_diagnostics(res_BA);

			Benders_Result res_BAN    = BAO_benders_Main(inst, approx_coeff, BAO_Method::BAN, nb_path_to_select, eps, max_iter, max_time_s);
			cout << "\nBAN----done (Obj:" << res_BAN.obj_value << ")" << endl;

			Benders_Result res_BAUl   = BAO_benders_Main(inst, approx_coeff, BAO_Method::BAU_late, nb_path_to_select, eps, max_iter, max_time_s);
			cout << "\nBAUl---done (Obj:" << res_BAUl.obj_value << ")" << endl;

			Benders_Result res_BAUe   = BAO_benders_Main(inst, approx_coeff, BAO_Method::BAU_early, nb_path_to_select, eps, max_iter, max_time_s);
			cout << "\nBAUe---done (Obj:" << res_BAUe.obj_value << ")" << endl;

			Benders_Result res_BAUD   = BAO_benders_Main(inst, approx_coeff, BAO_Method::BAUD, nb_path_to_select, eps, max_iter, max_time_s);
			cout << "\nBAUD---done (Obj:" << res_BAUD.obj_value << ")" << endl;

			Benders_Result res_KCA    = KC_benders_Main(inst, bae_approx_coeff, KC_Method::KC, use_graph_export, limit_number_paths, nb_path_to_select, eps, max_iter, max_time_s, 1.0, false);
			cout << "\nKCA----done (Obj:" << res_KCA.obj_value << ")" << endl;

			Benders_Result res_KCF    = KC_benders_Main(inst, bae_approx_coeff, KC_Method::KC, use_graph_export, limit_number_paths, nb_path_to_select, eps, max_iter, max_time_s, p_few, false);
			cout << "\nKCF----done (Obj:" << res_KCF.obj_value << ")" << endl;

			Benders_Result res_KCRDK  = KC_benders_Main(inst, approx_coeff, KC_Method::KCRDK, use_graph_export, limit_number_paths, nb_path_to_select, eps, max_iter, max_time_s, p_few, false);
			cout << "\nKCRDK--done (Obj:" << res_KCRDK.obj_value << ")" << endl;

			Benders_Result res_KCRDKL = KC_benders_Main(inst, approx_coeff, KC_Method::KCRDKL, use_graph_export, limit_number_paths, nb_path_to_select, eps, max_iter, max_time_s, p_few, false);
			cout << "\nKCRDKL-done (Obj:" << res_KCRDKL.obj_value << ")" << endl;

			Benders_Result res_KCUl   = KC_benders_Main(inst, approx_coeff, KC_Method::KCU_late, use_graph_export, limit_number_paths, nb_path_to_select, eps, max_iter, max_time_s, p_few, false);
			cout << "\nKCUl---done (Obj:" << res_KCUl.obj_value << ")" << endl;

			Benders_Result res_KCUe   = KC_benders_Main(inst, approx_coeff, KC_Method::KCU_early, use_graph_export, limit_number_paths, nb_path_to_select, eps, max_iter, max_time_s, p_few, false);
			cout << "\nKCUe---done (Obj:" << res_KCUe.obj_value << ")" << endl;

			Benders_Result res_KCUD   = KC_benders_Main(inst, approx_coeff, KC_Method::KCUD, use_graph_export, limit_number_paths, nb_path_to_select, eps, max_iter, max_time_s, p_few, false);
			cout << "\nKCUD---done (Obj:" << res_KCUD.obj_value << ")" << endl;

			Benders_Result res_KCOG   = KC_benders_Main(inst, approx_coeff, KC_Method::KCOG, use_graph_export, limit_number_paths, nb_path_to_select, eps, max_iter, max_time_s, p_few, false);
			cout << "\nKCOG---done (Obj:" << res_KCOG.obj_value << ")" << endl;

			Benders_Result res_KCOGL  = KC_benders_Main(inst, approx_coeff, KC_Method::KCOGL, use_graph_export, limit_number_paths, nb_path_to_select, eps, max_iter, max_time_s, p_few, false);
			cout << "\nKCOGL--done (Obj:" << res_KCOGL.obj_value << ")" << endl;

			Benders_Result res_KCUlTyped, res_KCUDTyped;
			if(test_typed_kc){
				res_KCUlTyped = KC_benders_Main(inst, approx_coeff, KC_Method::KCU_late, use_graph_export, limit_number_paths, nb_path_to_select, eps, max_iter, max_time_s, p_few, true);
				cout << "\nKCUlTyped-done (Obj:" << res_KCUlTyped.obj_value << ")" << endl;

				res_KCUDTyped = KC_benders_Main(inst, approx_coeff, KC_Method::KCUD, use_graph_export, limit_number_paths, nb_path_to_select, eps, max_iter, max_time_s, p_few, true);
				cout << "\nKCUDTyped-done (Obj:" << res_KCUDTyped.obj_value << ")" << endl;
			}

			// Collect all methods in an ordered list for validation, export & Monte Carlo
			vector<pair<string, Benders_Result> > all_results = {
				{"BA",     res_BA},
				{"BAN",    res_BAN},
				{"BAUl",   res_BAUl},
				{"BAUe",   res_BAUe},
				{"BAUD",   res_BAUD},
				{"KCA",    res_KCA},
				{"KCF",    res_KCF},
				{"KCRDK",  res_KCRDK},
				{"KCRDKL", res_KCRDKL},
				{"KCUl",   res_KCUl},
				{"KCUe",   res_KCUe},
				{"KCUD",   res_KCUD},
				{"KCOG",   res_KCOG},
				{"KCOGL",  res_KCOGL}
			};
			if(test_typed_kc){
				all_results.push_back({"KCUlTyped", res_KCUlTyped});
				all_results.push_back({"KCUDTyped", res_KCUDTyped});
			}
			last_results = all_results;

			// Quality control of all solutions against BA
			bool all_valid = true;
			double max_diff = 0.0;
			double val_tol = max(1e-2, 4.0 * CPLEX_MIP_GAP * max(1.0, abs(res_BA.obj_value)));
			for(size_t m = 1; m < all_results.size(); m++){
				double diff = abs(res_BA.obj_value - all_results[m].second.obj_value);
				if(diff > max_diff){
					max_diff = diff;
				}
				
				if(diff > val_tol){
					all_valid = false;
					cout << "  [Mismatch] " << all_results[m].first << " Obj=" << all_results[m].second.obj_value
						 << " vs BA Obj=" << res_BA.obj_value << " (diff=" << diff << ")" << endl;
				}
			}

			if(!all_valid){
				cout << "\nConvergence: Degraded quality (max_diff=" << max_diff << ")" << endl;
				validation_status = "Convergence: Degraded quality";
			} else{
				cout << "\nConvergence: Valid quality (max_diff=" << max_diff << ")" << endl;
				validation_status = "Convergence: Valid quality";
			}

			if(use_result_export){
				output_validation << filename << " | " << Gamma << " | " << tau << " | " << nb_path_to_select << " | " << limit_number_paths << " | " << validation_status << endl;

				write_pair_csv(output_BA_BAN,       "BA",     res_BA,     "BAN",    res_BAN,    Gamma, tau, nb_path_to_select, limit_number_paths);
				write_pair_csv(output_BA_KCF,       "BA",     res_BA,     "KCF",    res_KCF,    Gamma, tau, nb_path_to_select, limit_number_paths);
				write_pair_csv(output_BAUl_BAUe,    "BAUl",   res_BAUl,   "BAUe",   res_BAUe,   Gamma, tau, nb_path_to_select, limit_number_paths);
				write_pair_csv(output_BAUl_KCUl,    "BAUl",   res_BAUl,   "KCUl",   res_KCUl,   Gamma, tau, nb_path_to_select, limit_number_paths);
				write_pair_csv(output_BAUD_KCUD,    "BAUD",   res_BAUD,   "KCUD",   res_KCUD,   Gamma, tau, nb_path_to_select, limit_number_paths);
				write_pair_csv(output_KCUl_KCUe,    "KCUl",   res_KCUl,   "KCUe",   res_KCUe,   Gamma, tau, nb_path_to_select, limit_number_paths);
				write_pair_csv(output_KCUl_KCUD,    "KCUl",   res_KCUl,   "KCUD",   res_KCUD,   Gamma, tau, nb_path_to_select, limit_number_paths);
				write_pair_csv(output_KCA_KCF,      "KCA",    res_KCA,    "KCF",    res_KCF,    Gamma, tau, nb_path_to_select, limit_number_paths);
				write_pair_csv(output_KCRDKL_KCOGL, "KCRDKL", res_KCRDKL, "KCOGL",  res_KCOGL,  Gamma, tau, nb_path_to_select, limit_number_paths);

				if(test_typed_kc){
					write_pair_csv(output_BAUl_KCUlTyped, "BAUl", res_BAUl, "KCUlTyped", res_KCUlTyped, Gamma, tau, nb_path_to_select, limit_number_paths);
					write_pair_csv(output_BAUD_KCUDTyped, "BAUD", res_BAUD, "KCUDTyped", res_KCUDTyped, Gamma, tau, nb_path_to_select, limit_number_paths);
					write_pair_csv(output_KCUl_KCUlTyped, "KCUl", res_KCUl, "KCUlTyped", res_KCUlTyped, Gamma, tau, nb_path_to_select, limit_number_paths);
					write_pair_csv(output_KCUD_KCUDTyped, "KCUD", res_KCUD, "KCUDTyped", res_KCUDTyped, Gamma, tau, nb_path_to_select, limit_number_paths);
				}

				// Time master / subproblem
				output_time_m_s << Gamma << "," << tau << "," << nb_path_to_select << "," << limit_number_paths;
				for(size_t m = 0; m < all_results.size(); m++){
					output_time_m_s << "," << all_results[m].second.time_master << "," << all_results[m].second.time_subproblem;
				}
				output_time_m_s << "\n";

				// Stats
				for(size_t m = 0; m < all_results.size(); m++){
					write_stats_row(output_stats, all_results[m].first, all_results[m].second, Gamma, tau, nb_path_to_select, limit_number_paths);
				}
			}
		}
	}

	if(use_monte_carlo && !last_results.empty()){
		int num_scenarios = 10000;
		for(size_t m = 0; m < last_results.size(); m++){
			print_monte_carlo(last_results[m].first, last_results[m].second, num_scenarios);
		}
	}

	if(use_result_export){
		output_BA_BAN.close();
		output_BA_KCF.close();
		output_BAUl_BAUe.close();
		output_BAUl_KCUl.close();
		output_BAUD_KCUD.close();
		output_KCUl_KCUe.close();
		output_KCUl_KCUD.close();
		output_KCA_KCF.close();
		output_KCRDKL_KCOGL.close();
		if(test_typed_kc){
			output_BAUl_KCUlTyped.close();
			output_BAUD_KCUDTyped.close();
			output_KCUl_KCUlTyped.close();
			output_KCUD_KCUDTyped.close();
		}
		output_validation.close();
		output_time_m_s.close();
		output_stats.close();
	}
	
	cout << "========== END OF THE PROGRAM ==========" << endl;
	return 0;
}
