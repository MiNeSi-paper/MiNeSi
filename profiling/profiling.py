from argparse import ArgumentParser

import minesi as mns

parser = ArgumentParser(description="test minesi")
parser.add_argument('-m', '--method', type=str, choices=['cpu', 'gpu'])
parser.add_argument('-t', '--num_taxa', type=int, default=50)
parser.add_argument('-s', '--num_samples', type=int, default=20)
parser.add_argument('-f', '--format', type=str, default='dense')
args = parser.parse_args()

exp = mns.CrossectionalExperiment(num_samples=args.num_samples, num_taxa=args.num_taxa, seed=42, ensure_viability=False, verbose=True)
exp.generate_network(topology='ER', topology_params={'p': .02}, competition_ratio=0.1, toxic_ratio=0.1)
exp.generate_matrices(model='MicroCRM', format=args.format)
exp.make_dynamics(params={'intake':'linear'})
exp.initialize_samples(preset='R1', colonization_method='stochastic', species_per_sample=.5)
exp.perturbe_resources(num_groups=2, select_method='random', select_method_params={'p':1}, strength_method='zero_inflated', strength_method_params={'x':10, 'percent_zero':.3})
exp.run_gpu(method='cupy', solver='BDF')
#exp.generate_count_table()
exp.save(path=f'profiling/{args.method}-t_{args.num_taxa}-s_{args.num_samples}-f_{args.format}')
