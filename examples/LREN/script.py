import networkx as nx
import minesi as mns
import numpy as np

from argparse import ArgumentParser

parser = ArgumentParser(description="")
parser.add_argument('--nhubs', action='store', type=int)
parser.add_argument('--nneigh', action='store', type=int)
parser.add_argument('--attach', action='store', type=int, default=2)
parser.add_argument('--leak', action='store', type=float, default=0.5)

args = parser.parse_args()

n_neighbors = args.nneigh
exp = mns.CrossectionalExperiment(num_samples=200, num_taxa=1000, ensure_viability=False, verbose=True)
exp.generate_network(topology='BA', topology_params={'m': args.attach}, competition_ratio=.2, toxic_ratio=.05)
G = nx.from_numpy_array(exp.adj[:-1, :-1], create_using=nx.DiGraph)
degrees = dict(G.degree())
degree_values = np.sort(list(degrees.values()))
quant = np.quantile(degree_values, [0.85, 0.95])
nodes_in_quant = [node for node, degree in degrees.items() if quant[0] <= degree < quant[1]]
sample_hub_map = {i : np.random.choice(nodes_in_quant, size=args.nhubs, replace=False) for i in range(exp.num_samples)}
exp.generate_matrices(format='sparse')
exp.make_dynamics(params={'intake':'monod', 'l':args.leak})
initial_abundances = np.zeros((exp.num_taxa, exp.num_samples))
for i in range(exp.num_samples) :
    neighbors = list(sample_hub_map[i])
    for n in range(n_neighbors) :
        neighbors_to_add = []
        for neighbor in neighbors :
            neighbors_to_add += list(G[neighbor])
        neighbors = list(set(neighbors + neighbors_to_add))
    initial_abundances[neighbors, i] = np.random.uniform(10, 1000, size=len(neighbors))
# For taxa that are not present in any sample, randomly select 10 samples to be present with random abundances
taxa_not_preset = np.where(np.all(initial_abundances == 0, axis=1))[0]
for taxon in taxa_not_preset :
    initial_abundances[taxon, np.random.choice(exp.num_samples, size=10, replace=False)] = np.random.uniform(10, 1000)
exp.initialize_samples(initial_abundances=initial_abundances)
perturbations = np.zeros((exp.num_resources, exp.num_samples))
for i in range(exp.num_samples) :
    consumed_resources = np.setdiff1d(np.where(exp.params['C'][sample_hub_map[i], :] > 0)[1], np.where(exp.params['E'][sample_hub_map[i], :] < 0)[1])
    # Select n_resources from the consumed resources to perturb
    resources_to_perturb = np.random.choice(consumed_resources, size=1, replace=False)
    # Perturb the selected resources
    perturbations[resources_to_perturb, i] = np.random.uniform(0.5, 1.5, size=1)
exp.perturbe_resources(map_samples_to_groups={i:[i] for i in range(exp.num_samples)}, perturbations=perturbations)
exp.run_gpu(method='cupy', solver='BDF', compress=True)
exp.generate_count_table()
exp.save(path=f'LREN/LREN_nhubs-{args.nhubs}_nneigh-{n_neighbors}_m-{args.attach}_leak-{args.leak}')
exp.save(path=f'LREN/results/tests/nhubs-{args.nhubs}_nneigh-{n_neighbors}_m-{args.attach}_leak-{args.leak}')
