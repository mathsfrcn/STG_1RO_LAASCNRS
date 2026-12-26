/**
 * =====================================================================================
 * @file        benders_kc.cpp
 * @version     24.5.0
 * @date        October 2026
 * 
 * @author      Mathis FRANCINE-HABAS <mathis.francine-habas@alumni.enac.fr>
 * @affiliation LAAS-CNRS (ROC Team) / IRIT-CNRS (ADRIA Team) / ANITI (HEROIC Team) / University of Toulouse - Toulouse, France
 * @author      Tom PORTOLLEAU <>
 * @affiliation LAAS-CNRS (Équipe ROC) - Toulouse, France
 * @author      Christian ARTIGUES <christian.artigues@laas.fr>
 * @affiliation LAAS-CNRS (ROC Team) / ANITI (HEROIC Team) - Toulouse, France
 * @author      Romain GUILLAUME <>
 * @affiliation IRIT-CNRS (ADRIA Team) / ANITI (HEROIC Team) - Toulouse, France
 * 
 * @brief       Robust resolution of the lot-sizing problem via Benders Adversarial approach and 
 *              Knowledge Compilation
 * 
 * @details     This source code implements various adversarial scenario extraction heuristics 
 *              (BA, BAEA, BAEF, BAUL, BAUE, BAUD, BAN, KCUL, KCUE, KCUD, KCOG, KCOGL, KCRDK, KCRDKL) 
 *              based on dynamic programming and the factorization of partial budget graphs. 
 *              It accelerates the convergence of the master problem in robust optimization.
 * 
 * @reference   [1] T. Portoleau, "Représentations discrètes pour l'ordonnancement et la 
 *                  planification robustes", PhD, LAAS-CNRS, 2022.
 * 				[2] M. Francine-Habas, "Amélioration de Méthodes de Benders pour un Problème 
 *                  de Planification Robuste sous Incertitude", Research report, 
 *                  LAAS-CNRS, University of Toulouse, 2026.
 *              
 * 
 * @doi         [À renseigner lors de la publication de l'article, ex: 10.xxxx/xxxxx]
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

const double NEG_INF = -1e18;

// =====================================================================================
// ========================= STRUCTURES DE DONNÉES =====================================
// =====================================================================================

/**
 * @brief Represents an instance of the uncertain lot-sizing problem
 */
struct Instance{
	int T, cI, cB, cP, bP;
	int Gamma;
	vector<double> deltat;
	vector<double> Dt;
	vector<double> dt;
	vector<double> X;
};

struct Solution{
	Instance inst;
	vector<double> Xt;
	vector<double> xt;
	vector<int> Yt; 
	double obj_val;
};

struct Instance_ADV{
	int T, cI, cB, cP, bP;
	int Gamma;
	vector<double> deltat;
	vector<double> Xt;	// Cumulative production
	vector<double> xt;	// Marginal production
};

struct Solution_ADV{
	Instance_ADV inst;
	vector<double> Dt;	// Cumulative demand
	vector<double> dt;	// Marginal demand
};

struct Benders_Result{
	int iter;
	double time;
	double time_master;
	double time_subproblem;
	double obj_value;
	Solution final_solution;
};

struct Arc_Decision{
	int t;  	// Time
	int i;  	// Budget at the start
	int j;  	// Budget at the end
	int type;   // 0 or 1 (overstock / stockout)

	// Definition of two identical arcs
	bool operator == (const Arc_Decision& other) const{
		return (t == other.t && i == other.i && j == other.j && type == other.type);
	}
};

typedef vector<Arc_Decision> Path;

enum class BAO_Method{	// To select the method for the Benders decomposition
	BAN,
	BAU_late,
	BAU_early,
	BAUD,
}; 

enum class KC_Method{
	KC,
	KCRDK,
	KCRDKL,
	KCU_late,
	KCU_early,
	KCUD,
	KCOG,
	KCOGL,
}; 

struct MonteCarlo_Result{
	double mean_cost;
	double std_dev;
	double ci_lower;				// Lower bound for the CI
	double ci_upper;
	double worst_case_simulated;	// Benders worst case is not necessarily the worst case in simulation, so we keep track of it
};

// =========================================== Calculate the Manhattan distance for the orthogonality heuristic

int calculate_L1_distance(const Path& pathA, const Path& pathB){
	if(pathA.size() != pathB.size()) return 0;

	int sum_diff = 0;

	for(size_t k = 0; k < pathA.size(); k++){
		int delta_A = pathA[k].j - pathA[k].i;
		int delta_B = pathB[k].j - pathB[k].i;
		sum_diff += abs(delta_A - delta_B); 	// Manhattan local distance
	}

	return sum_diff;
}

// =========================================== Recursive extraction of worst-case scenarios following a Depth-First Search

/**
 * @brief Extraction récursive des scénarios par parcours en profondeur (DFS).
 * 
 * Construit un bassin de candidats en remontant les chemins depuis un état terminal 
 * donné, en respectant rigoureusement le principe d'optimalité de Bellman.
 * 
 * @param t Période temporelle courante lors du backtracking.
 * @param j Budget local consommé à l'instant t.
 * @param pi_value Matrice duale (\pi) issue de la programmation dynamique.
 * @param costs Matrice des coûts locaux de transition c[t][i][j].
 * @param sol Solution nominale (plan de production X) à attaquer.
 * @param current_path Séquence d'arcs en cours d'exploration.
 * @param all_paths (P_all) Ensemble global stockant les chemins complets extraits.
 * @param limit_number_paths (L) Limite d'exploration (troncature du graphe combinatoire).
 * @param eps Tolérance numérique.
 * 
 * @complexity O(L * T * \Gamma)
 */
void extract_paths_dfs(
			int t,                                                  
			int j,
			const vector<vector<double> >& pi_value,
			const vector<vector<vector<vector<double> > > >& costs,
			const Solution& sol,
			Path& current_path,
			vector<Path>& all_paths,
			int limit_number_paths,
			double eps){
	
	if((int)all_paths.size() >= limit_number_paths){
		return;
	}

	// If we went back to the beginning we stop
	if(t == 0){
		Path reversed_path = current_path;	// Because we start at the end, we have to reverse the path of this branch
		reverse(reversed_path.begin(), reversed_path.end());
		all_paths.push_back(reversed_path);
		return;
	}

	// We are trying to figure out where we came from: what was the budget i to arrive at j at step t
	int i_end = (t == 1) ? 0 : j;
	for(int i = 0; i <= i_end; i++){
		if(pi_value[t-1][i] <= NEG_INF / 2.0) continue;
		if(j <= i + sol.inst.deltat[t-1]){
			if(abs(pi_value[t][j] - (pi_value[t-1][i] + costs[t][i][j][0])) < eps){	// Type 0
				Arc_Decision arc = {t, i, j, 0};
				current_path.push_back(arc);
				extract_paths_dfs(t-1, i, pi_value, costs, sol, current_path, all_paths, limit_number_paths, eps);
				current_path.pop_back();
			}
			
			if(abs(pi_value[t][j] - (pi_value[t-1][i] + costs[t][i][j][1])) < eps){	// Type 1
				Arc_Decision arc = {t, i, j, 1};
				current_path.push_back(arc);
				extract_paths_dfs(t-1, i, pi_value, costs, sol, current_path, all_paths, limit_number_paths, eps);
				current_path.pop_back();
			}
		}
	}
}

// =========================================== Function to export the complete graph for visualization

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

// =========================================== Misc.

// Display a double vector, for debugging
void display_vector_double(const vector<double>& v){
	for(size_t i = 0; i < v.size(); ++i){
		cout << v[i] << " ";
	}

	cout << endl;
}

// Display an int vector, for debugging
void display_vector_int(const vector<int>& v){
	for(size_t i = 0; i < v.size(); ++i){
		cout << v[i] << " ";
	}

	cout << endl;
}

string BoolToString(bool b){
	return b ? "1" : "0";
}

// =========================================== Instance related code

vector<double> standardToCumul(const vector<double>& data){
	vector<double> cumul;
	double tmp = 0.0;

	for(size_t i = 0; i < data.size(); i++){
		tmp += data[i];
		cumul.push_back(tmp);
	}

	return cumul;
}

vector<double> cumulToStandard(const vector<double>& data){
	vector<double> stand;
	if(data.empty()) return stand;
	stand.push_back(data[0]);

	for(size_t i = 1; i < data.size(); i++){
		stand.push_back(data[i] - data[i-1]);
	}

	return stand;
}

// Read an instance from psplib problem 58 pspInstance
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

	for(int t = 0; t < inst.T; t++){
		inst.deltat[t] = int(inst.Dt[t] / 2.0);
	}

	file.close();

	return inst;
}

// Use this if you want to fix parameters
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
	inst.X.resize(inst.T);

	for(int t = 0; t < inst.T; t++){
		if(t == 0){
			inst.deltat[t] = 1;
			inst.X[t] = inst.Dt[t];
		} else{
			inst.deltat[t] = 2;
			inst.X[t] = inst.Dt[t];
		}
	}

	file.close();

	return inst;
}

// Use this to read an instance generated by Python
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

	inst.X.resize(inst.T);								// Read X
	for(int t = 0; t < inst.T; t++){
		file >> inst.X[t];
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

	inst.X.resize(inst.T);
	for(int t = 0; t < inst.T; t++){
		if(inst.Dt[t] == 0){
			inst.X[t] = 0;
		} else{
			int A = int(read_instance_rd_lb * inst.Dt[t]);
			int B = int(read_instance_rd_ub * inst.Dt[t]);
			inst.X[t] = B + (rand() % (A + 1));
		}
	}

	file.close();
	
	return inst;
}

Instance duplicate_instance(Instance inst){
	return inst;
}

// Returns the graph with all the arc costs for the adversarial subproblem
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

// Forward dynamic programming pass on the budget graph (shared by all BA and KC subproblems)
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

// Helper to allocate a zero-initialized 4D arcbool tensor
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

// Initialize budget graph with nominal scenario
vector<vector<vector<vector<int> > > > init_graph(const Instance& inst){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(inst.T, inst.Gamma);

	for(int t = 1; t < inst.T+2; t++){
		arcbool[t][0][0][0] = 1;
		arcbool[t][0][0][1] = 1;
	}

	return arcbool;
}

// Initialize budget graph with ALL scenarios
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

// Return the union of budget graphs and indicate whether at least one new effective arc was added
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

// Check whether a demand scenario is already present in the scenario list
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

// =========================================== Solution related code

double objective_value(const Solution& sol, const vector<double>& Dt){
	double obj = 0.0;

	for(int t = 0; t < sol.inst.T; t++){
		obj += max(sol.inst.cI*(sol.Xt[t]-Dt[t]), sol.inst.cB*(Dt[t]-sol.Xt[t])) + sol.inst.cP*sol.Yt[t];
	}

	obj -= sol.inst.bP * min(Dt[sol.inst.T-1], sol.Xt[sol.inst.T-1]); 

	return obj;
}

// The Monte Carlo simulation returns statistical results including mean cost, standard deviation, confidence interval, and worst-case simulated cost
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

	variance /= num_scenarios;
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
 * @brief Master problem for KC Benders Decomposition.
 * @param typed_arcs If false (default, Portoleau's thesis): any active arc (t,i,j) adds both Type 0 and Type 1 constraints (sign factorization).
 *                   If true: Type 0 and Type 1 arcs are enforced separately (strictly matching individual demand directions for comparison with BAU/BAUD).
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

	for(int t = 1; t < inst.T+1; t++){			// Cumulative production limits 
		model.add(X[t-1] <= inst.X[t-1]);
	}

	for(int t = 1; t < inst.T; t++){			// Non-decreasing cumulative production
		model.add(X[t] >= X[t-1]);
	}

	for(int t = 1; t < inst.T; t++){			// Ctr 6 & 7 (periods 1 .. T-1)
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

	for(int i = 0; i <= i_end_T; i++){			// Ctr 8 & 9 (period T)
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

	for(int i = 0; i < inst.Gamma+1; i++){		// Ctr 10  
		if(pibool[t_end][i] == 1){
			model.add(pi[t_end+1][0] - pi[t_end][i] >= 0);
		}
	}
	
	double M = inst.Dt[inst.T-1] + inst.Gamma;
	
	for(int t = 1; t < inst.T; t++){			// Ctr 11
		model.add(X[t] - X[t-1] <= M*Y[t]);
	}

	model.add(X[0] <= M*Y[0]);					// Ctr 12
	model.add(pi[0][0] == 0);					// Ctr 13                      
	pibool[0][0] = 1;
	pibool[inst.T+1][0] = 1;

	model.add(IloMinimize(env, pi[inst.T+1][0]));	// Objective function

	IloCplex cplex(model);
	cplex.setParam(IloCplex::Param::MIP::Display, 0);
	cplex.setOut(env.getNullStream());
	
	//cplex.setParam(IloCplex::Param::Threads, 1);
	//cplex.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, 0.0);
	//cplex.setParam(IloCplex::Param::MIP::Tolerances::AbsMIPGap, 0.0);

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

// KC Few (BAE_Few) && KC All (BAE_All)
vector<vector<vector<vector<int> > > > KC_benders_Subproblem(const Solution& sol, double approx_coeff, bool use_graph_export, double& ub_cost, double eps, double p_few, mt19937& rng){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(sol.inst.T, sol.inst.Gamma);
	vector<vector<double> > pi_value;
	vector<vector<bool> > pi_subopt_bool(sol.inst.T + 2, vector<bool>(sol.inst.Gamma + 1, false));
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);

	// ========================== Forward
	ub_cost = compute_forward_dp(sol, costs, pi_value);

	// ========================== Backtrack (SelectAll / SelectFew)
	double sub_OPT = ub_cost - (1.0 - approx_coeff) * abs(ub_cost);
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

			// Collect all valid Bellman-optimal incoming arcs (both Type 0 and Type 1)
			vector<pair<int, int> > valid_arcs;
			int i_end = (t == 1) ? 0 : j;
			for(int i = 0; i <= i_end; i++){
				if(pi_value[t-1][i] <= NEG_INF / 2.0) continue;
				if(j <= i + sol.inst.deltat[t-1]){
					if(abs(pi_value[t][j] - (pi_value[t-1][i] + costs[t][i][j][0])) < eps){
						valid_arcs.push_back({i, 0});
					}
					if(abs(pi_value[t][j] - (pi_value[t-1][i] + costs[t][i][j][1])) < eps){
						valid_arcs.push_back({i, 1});
					}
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

// KCRDK
vector<vector<vector<vector<int> > > > KC_benders_Subproblem_RDK(const Solution& sol, double approx_coeff, int nb_path_to_select, bool use_graph_export, int limit_number_paths, double& ub_cost, double eps, mt19937& rng){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(sol.inst.T, sol.inst.Gamma);
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);

	// ========================== Forward
	ub_cost = compute_forward_dp(sol, costs, pi_value);

	// ========================== Backtrack
	double sub_OPT = ub_cost - (1.0 - approx_coeff) * abs(ub_cost);

	vector<Path> candidates_path;
	Path current_path_buffer;
	vector<Path> optimal_paths;
	vector<Path> selected_paths;

	for(int i = 0; i < sol.inst.Gamma+1; i++){	// Extract optimal paths
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			extract_paths_dfs(sol.inst.T, i, pi_value, costs, sol, current_path_buffer, optimal_paths, limit_number_paths, eps);
		}
	}

	if(!optimal_paths.empty()){					// Convergence guarantee: keep first optimal path
		selected_paths.push_back(optimal_paths[0]);
		// Remaining optimal paths go into the relaxed candidate pool
		for(size_t k = 1; k < optimal_paths.size(); k++){
			candidates_path.push_back(optimal_paths[k]);
		}
	}

	for(int i = 0; i < sol.inst.Gamma+1; i++){	// Extract strictly sub-optimal paths (no duplicate DFS on optimal nodes)
		if(pi_value[sol.inst.T][i] >= sub_OPT - eps && abs(pi_value[sol.inst.T][i] - ub_cost) >= eps){
			extract_paths_dfs(sol.inst.T, i, pi_value, costs, sol, current_path_buffer, candidates_path, limit_number_paths, eps);
		}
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

// KCRDKL
vector<vector<vector<vector<int> > > > KC_benders_Subproblem_RDKL(const Solution& sol, double approx_coeff, int nb_path_to_select, bool use_graph_export, int limit_number_paths, double& ub_cost, double eps, mt19937& rng){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(sol.inst.T, sol.inst.Gamma);
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);

	// ========================== Forward
	ub_cost = compute_forward_dp(sol, costs, pi_value);
	
	// ========================== Backtrack
	double sub_OPT = ub_cost - (1.0 - approx_coeff) * abs(ub_cost);

	vector<Path> candidates_path;
	Path current_path_buffer;
	vector<Path> optimal_paths;
	vector<Path> selected_paths;

	for(int i = 0; i < sol.inst.Gamma+1; i++){									// Extract optimal paths
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			extract_paths_dfs(sol.inst.T, i, pi_value, costs, sol, current_path_buffer, optimal_paths, limit_number_paths, eps);
		}
	}

	if(!optimal_paths.empty()){
		std::shuffle(std::begin(optimal_paths), std::end(optimal_paths), rng); 	// Choose N random optimal paths
		int paths_to_take = std::min((int)optimal_paths.size(), nb_path_to_select);
		for(int i = 0; i < paths_to_take; i++){
			selected_paths.push_back(optimal_paths[i]);
		}
	}

	if((int)selected_paths.size() < nb_path_to_select){							// Complete with random sub-optimal paths
		for(int i = 0; i < sol.inst.Gamma+1; i++){
			if(pi_value[sol.inst.T][i] >= sub_OPT - eps && abs(pi_value[sol.inst.T][i] - ub_cost) >= eps){
				extract_paths_dfs(sol.inst.T, i, pi_value, costs, sol, current_path_buffer, candidates_path, limit_number_paths, eps);
			}
		}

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

// KCU_late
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
		arcbool[sol.inst.T+1][current_j][0][0] = 1;	// Connexion T -> T+1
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

			if(!found_arc) break;
		}
	}

	return arcbool;
}

// KCU_early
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
		arcbool[sol.inst.T+1][current_j][0][0] = 1;	// Connexion T -> T+1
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

			if(!found_arc) break;
		}
	}

	return arcbool;
}

// KCUD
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
	
	if(start_j_late != -1){								// Connexion to the sink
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

			if(!found) break;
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

			if(!found) break;
		}
	}

	return arcbool;
}

// KCOG
vector<vector<vector<vector<int> > > > KC_benders_Subproblem_OG(const Solution& sol, double approx_coeff, int nb_path_to_select, bool use_graph_export, int limit_number_paths, double& ub_cost, double eps){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(sol.inst.T, sol.inst.Gamma);
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);

	// ========================== Forward
	ub_cost = compute_forward_dp(sol, costs, pi_value);

	// ========================== Backtrack
	double sub_OPT = ub_cost - (1.0 - approx_coeff) * abs(ub_cost);
	
	vector<Path> candidates_path;
	Path current_path_buffer;
	vector<Path> optimal_paths;
	vector<Path> selected_paths;

	for(int i = 0; i < sol.inst.Gamma+1; i++){	// Optimal scenarios
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			extract_paths_dfs(sol.inst.T, i, pi_value, costs, sol, current_path_buffer, optimal_paths, limit_number_paths, eps);
		}
	}

	if(!optimal_paths.empty()){					// Convergence guarantee: take first optimal path
		selected_paths.push_back(optimal_paths[0]);
		for(size_t k = 1; k < optimal_paths.size(); k++){
			candidates_path.push_back(optimal_paths[k]);
		}
	}

	for(int i = 0; i < sol.inst.Gamma+1; i++){	// Strictly sub-optimal paths (no duplicate DFS on optimal nodes)
		if(pi_value[sol.inst.T][i] >= sub_OPT - eps && abs(pi_value[sol.inst.T][i] - ub_cost) >= eps){
			extract_paths_dfs(sol.inst.T, i, pi_value, costs, sol, current_path_buffer, candidates_path, limit_number_paths, eps);
		}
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

// KCOGL
vector<vector<vector<vector<int> > > > KC_benders_Subproblem_OGL(const Solution& sol, double approx_coeff, int nb_path_to_select, bool use_graph_export, int limit_number_paths, double& ub_cost, double eps){
	vector<vector<vector<vector<int> > > > arcbool = alloc_arcbool(sol.inst.T, sol.inst.Gamma);
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);

	// ========================== Forward
	ub_cost = compute_forward_dp(sol, costs, pi_value);

	// ========================== Backtrack
	double sub_OPT = ub_cost - (1.0 - approx_coeff) * abs(ub_cost);
	
	vector<Path> candidates_path;
	Path current_path_buffer;
	vector<Path> optimal_paths;
	vector<Path> selected_paths;

	for(int i = 0; i < sol.inst.Gamma+1; i++){	// Optimal scenarios
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			extract_paths_dfs(sol.inst.T, i, pi_value, costs, sol, current_path_buffer, optimal_paths, limit_number_paths, eps);
		}
	}
 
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
		for(int i = 0; i < sol.inst.Gamma+1; i++){
			if(pi_value[sol.inst.T][i] >= sub_OPT - eps && abs(pi_value[sol.inst.T][i] - ub_cost) >= eps){
				extract_paths_dfs(sol.inst.T, i, pi_value, costs, sol, current_path_buffer, candidates_path, limit_number_paths, eps);
			}
		}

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

		double benders_tol = max(1e-2, 1e-4 * max(1.0, abs(sol.obj_val)));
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

	for(int t = 1; t < inst.T+1; t++){		// Cumulative production capacity limits
		model.add(X[t-1] <= inst.X[t-1]);
	}

	for(int t = 1; t < inst.T; t++){		// Non-decreasing cumulative production
		model.add(X[t] >= X[t-1]);
	}

	for(int t = 0; t < inst.T; t++){
		for(size_t o = 0; o < scenarios.size(); o++){
			model.add(B[o][t] - I[o][t] == scenarios[o][t] - X[t]); // Ctr 2
			IloExpr expr(env);
			for(int i = 0; i <= t; i++){
				expr += s[o][i];
			}

			model.add(expr == scenarios[o][t] - B[o][t]);			// Ctr 3
			expr.end();
		}
	}

	double M = inst.Dt[inst.T-1] + inst.Gamma;

	for(int t = 1; t < inst.T; t++){
		model.add(X[t] - X[t-1] <= M * Y[t]);						// Ctr 4
	}

	model.add(X[0] <= M * Y[0]);									// Ctr 5

	for(size_t o = 0; o < scenarios.size(); o++){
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
	
	//cplex.setParam(IloCplex::Param::Threads, 1);
	//cplex.setParam(IloCplex::Param::MIP::Tolerances::MIPGap, 0.0);
	//cplex.setParam(IloCplex::Param::MIP::Tolerances::AbsMIPGap, 0.0);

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

// BAU_late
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

			if(!found) break;
		}

		adv_scenarios.push_back(adv_late);
	}

	return adv_scenarios;
}

// BAU_early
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

			if(!found) break;
		}

		adv_scenarios.push_back(adv_early);
	}

	return adv_scenarios;
}

// BAUD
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

			if(!found) break;
		}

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

			if(!found) break;
		}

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

// BAN
vector<Solution_ADV> BA_benders_Subproblem_N(const Solution& sol, double approx_coeff, int nb_path_to_select, double eps){
	vector<vector<double> > pi_value;
	vector<vector<vector<vector<double> > > > costs = budget_graph_cost(sol);
	
	// ========================== Forward
	double ub_cost = compute_forward_dp(sol, costs, pi_value);
	
	// ========================== Backtrack
	vector<Path> collected_paths;
	Path current_path_buffer;

	for(int i = 0; i < sol.inst.Gamma+1; i++){		// Extract optimal paths up to nb_path_to_select
		if(abs(pi_value[sol.inst.T][i] - ub_cost) < eps){
			extract_paths_dfs(sol.inst.T, i, pi_value, costs, sol, current_path_buffer, collected_paths, nb_path_to_select, eps);
			if((int)collected_paths.size() >= nb_path_to_select) break;
		}
	}
	
	if((int)collected_paths.size() < nb_path_to_select){	// Complete with sub-optimal paths
		double sub_OPT = ub_cost - (1.0 - approx_coeff) * abs(ub_cost);

		for(int i = 0; i < sol.inst.Gamma+1; i++){
			if(pi_value[sol.inst.T][i] >= sub_OPT - eps && abs(pi_value[sol.inst.T][i] - ub_cost) >= eps){
				extract_paths_dfs(sol.inst.T, i, pi_value, costs, sol, current_path_buffer, collected_paths, nb_path_to_select, eps);
				if((int)collected_paths.size() >= nb_path_to_select) break;
			}
		}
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
		
		adv_scenarios.push_back(adv);
	}

	return adv_scenarios;
}

// Benders main for BAN, BAUl, BAUe & BAUD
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
		double benders_tol = max(1e-2, 1e-4 * max(1.0, abs(sol.obj_val)));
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

// BA (reconstructs ONE single valid worst-case path)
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

			if(!found) break;
		}
	}

	sol_adv.Dt = scenario;
	return sol_adv;
}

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
		double benders_tol = max(1e-2, 1e-4 * max(1.0, abs(sol.obj_val)));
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

void write_stats_row(
		ofstream& out,
		const string& name, const Benders_Result& res,
		int Gamma, int tau, int nb_path_to_select, int limit_number_paths){

	out << name << "," << Gamma << "," << tau << "," << nb_path_to_select << "," << limit_number_paths << ","
		<< res.time << "," << res.iter << "\n";
}

void print_monte_carlo(const string& name, const Benders_Result& res, int num_scenarios){
	MonteCarlo_Result mc_robuste = run_monte_carlo(res.final_solution, num_scenarios);
	cout << "\n--- Monte Carlo evaluation of the " << name << " plan on " << num_scenarios << " demands ---" << endl;
	cout << "Expected average cost                : " << mc_robuste.mean_cost << endl;
	cout << "Standard deviation                   : " << mc_robuste.std_dev << endl;
	cout << "CI (95%)                             : [" << mc_robuste.ci_lower << "; " << mc_robuste.ci_upper << "]" << endl;
	cout << "Worst case simulated                 : " << mc_robuste.worst_case_simulated << endl;
	cout << "Theoretical worst-case cost (Benders): " << res.obj_value << endl;
}

// ========================================================================================================================================================================================================
// ========================================================================================================================================================================================================
// ================================================================================================= Main =================================================================================================
// ========================================================================================================================================================================================================
// ========================================================================================================================================================================================================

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
		output_KCUl_KCUD.open(folder_path + experience_name + "_KCU_KCUD.csv");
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

		for(int Gamma = 1; Gamma < 110; Gamma += 20){
			int tau = 90;
			double approx_coeff = double(tau) / 100.0;

			if(toy_instances){
				inst = read_instance_py(filename, Gamma);
			} else{
				inst = read_hand_instance(filename, 2);
			}

			double p_few = 1.0 / double(inst.T);	// Probability for SelectFew heuristic = 1 / T

			cout << "\n" << filename << " " << Gamma << " " << tau << " " << endl;

			// Run all methods
			Benders_Result res_BA     = BA_benders_Main(inst, eps, max_iter, max_time_s);
			cout << "\nBA-----done (Obj:" << res_BA.obj_value << ")" << endl;

			Benders_Result res_BAN    = BAO_benders_Main(inst, approx_coeff, BAO_Method::BAN, nb_path_to_select, eps, max_iter, max_time_s);
			cout << "\nBAN----done (Obj:" << res_BAN.obj_value << ")" << endl;

			Benders_Result res_BAUl   = BAO_benders_Main(inst, approx_coeff, BAO_Method::BAU_late, nb_path_to_select, eps, max_iter, max_time_s);
			cout << "\nBAUl---done (Obj:" << res_BAUl.obj_value << ")" << endl;

			Benders_Result res_BAUe   = BAO_benders_Main(inst, approx_coeff, BAO_Method::BAU_early, nb_path_to_select, eps, max_iter, max_time_s);
			cout << "\nBAUe---done (Obj:" << res_BAUe.obj_value << ")" << endl;

			Benders_Result res_BAUD   = BAO_benders_Main(inst, approx_coeff, BAO_Method::BAUD, nb_path_to_select, eps, max_iter, max_time_s);
			cout << "\nBAUD---done (Obj:" << res_BAUD.obj_value << ")" << endl;

			Benders_Result res_KCA    = KC_benders_Main(inst, approx_coeff, KC_Method::KC, use_graph_export, limit_number_paths, nb_path_to_select, eps, max_iter, max_time_s, 1.0, false);
			cout << "\nKCA----done (Obj:" << res_KCA.obj_value << ")" << endl;

			Benders_Result res_KCF    = KC_benders_Main(inst, approx_coeff, KC_Method::KC, use_graph_export, limit_number_paths, nb_path_to_select, eps, max_iter, max_time_s, p_few, false);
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
			double val_tol = max(1e-2, 2e-4 * max(1.0, abs(res_BA.obj_value)));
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
