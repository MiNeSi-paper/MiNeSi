import numpy as np
import minesi as mns

np.random.seed(42)

fractions = [.05, .1]
leakage = [.02, .05, .1, .2, .5]
num_resources = [1, 2]

for fraction in fractions :
    for leak in leakage :
        for n_res in num_resources :
            exp = mns.CrossectionalExperiment(num_samples=100, num_taxa=200, seed=42, ensure_viability=False, verbose=True)
            exp.generate_network(topology='BA', topology_params={'m':2}, competition_ratio=.1, toxic_ratio=0.)
            exp.generate_matrices(motifs=True, format='sparse')
            exp.make_dynamics(params={'intake':'monod', 'l':leak})
            exp.initialize_samples(species_per_sample=fraction, force_no_fill=True)
            perts = np.zeros((exp.num_samples, exp.num_resources))
            for i in range(exp.num_samples) :
                taxa = np.where(exp.y_current[:exp.num_taxa+1, i] > 0)[0]
                resources_consumed = np.where(exp.params['C'][taxa,:] > 0)[1]
                selected_resources = np.random.choice(resources_consumed, size=n_res, replace=False)
                perts[i, selected_resources] = np.random.dirichlet(np.ones(len(selected_resources)))
            exp.params['Rss'] = exp.params['Rss'] * perts
            exp.run_gpu(method='cupy', solver='BDF')
            exp.generate_count_table()
            exp.save(path=f'LREN/results/tests/speciesf-{fraction}_intake-monod_leakage-{leak}_nresources-{n_res}', compress=True)
            #mns.plt.traj(exp, show_labels=False, save=True, show=False)
            #mns.plt.hist(exp, what='counts', save=True, show=False)