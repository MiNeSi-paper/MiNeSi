import numpy as np
import minesi as mns
from argparse import ArgumentParser

parser = ArgumentParser(description="Generate HMP-like CrossectionalExperiment with community structure and perturbations.")
parser.add_argument('--env', action='store', type=str)
parser.add_argument('--num_resources', action='store', type=str, default='two')
args = parser.parse_args()

env_comm_map = {'A' : [0, 1], 'B' : [2, 3], 'C' : [1, 3]}
np.random.seed(42)

env = mns.CrossectionalExperiment(num_samples=100, num_taxa=200, seed=42, ensure_viability=False, verbose=True)
env.generate_network(topology='ER', topology_params={'p':0.105}, competition_ratio=.6, toxic_ratio=.05, communities='spectral', n_clusters=4, affinity='precomputed', assign_labels='kmeans')
env.generate_matrices(motifs=True, format='sparse')
env.make_dynamics(params={'intake':'linear'})
env.initialize_samples(species_per_sample=.9)

resources_per_comm = []
for c in range(len(env.comm)) :
    resources_per_comm.append(np.sort(np.unique(np.where(env.params['C'][env.comm[c], :] > 0)[1])))

fixed_supply = 1000
perturbations = np.zeros(shape=(env.num_resources, env.num_samples))
if args.num_resources == 'two' :
    for icol in range(env.num_samples) :
        res_1 = np.random.choice(resources_per_comm[env_comm_map[args.env.upper()][0]], size=1, replace=False)
        res_2 = np.random.choice(resources_per_comm[env_comm_map[args.env.upper()][1]], size=1, replace=False)
        fraction = np.random.rand()
        perturbations[res_1, icol] = fixed_supply * fraction
        perturbations[res_2, icol] = fixed_supply * (1 - fraction)
elif args.num_resources == 'four' :
    for icol in range(env.num_samples) :
        res_1 = np.random.choice(resources_per_comm[env_comm_map[args.env.upper()][0]], size=2, replace=False)
        res_2 = np.random.choice(resources_per_comm[env_comm_map[args.env.upper()][1]], size=2, replace=False)
        ratios = np.random.dirichlet([1, 1, 1, 1])
        perturbations[res_1, icol] = fixed_supply * ratios[:2]
        perturbations[res_2, icol] = fixed_supply * ratios[2:]

env.perturbe_resources(num_groups=env.num_samples, perturbations=perturbations)
env.run_gpu(method='cupy', solver='BDF')
env.generate_count_table()
env.save(path=f'HMP/results/{args.num_resources}_resources/HMP_random_env{args.env}')

