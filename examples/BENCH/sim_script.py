import os
import minesi as mns
import numpy as np

intake='linear'
T = np.arange(0, 820, 20)
exp = mns.LongitudinalExperiment(num_samples=10, T=T, num_taxa=100, seed=42,
                                 ensure_viability=False, verbose=True)
exp.generate_network(topology='ER', topology_params={'p': 0.05}, competition_ratio=0.2, toxic_ratio=0.1)
exp.generate_matrices(format='dense', motifs=True)
exp.make_dynamics(params={'intake':intake})
exp.initialize_samples(species_per_sample=1.)
perturbe_resources_params = {
    'select_method':'random', 'select_method_params':{'p':1.},
    'strength_method':'zero_inflated', 'strength_method_params':{'percent_zero':.5, 'x':10}
}
perturbe_taxa_params = {
    'select_method':'random', 'select_method_params':{'p':.5},
    'strength_method':'fixed', 'strength_method_params':{'x':100}
}
exp.set_perturbations(num_groups=10, map_samples_to_groups={i:[i] for i in range(10)},
                      perturbe_resources=True, perturbe_taxa=True,
                      perturbe_resources_params=perturbe_resources_params, perturbe_taxa_params=perturbe_taxa_params)
exp.run(parallel=True, n_cores=4)
exp.save(f"mns-long_bench-s_10-t_100-T_40-intake_{intake}")