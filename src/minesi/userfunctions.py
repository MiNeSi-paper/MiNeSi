import os
import inspect
import numpy as np
from typing import Iterable

from .core import Experiment, CrossectionalExperiment, LongitudinalExperiment

def run_experiment(experiment_type:str, warmup:bool=False, save:bool=False, path:str=None, **kwargs) -> Experiment :
    """
    Run an experiment with the given parameters.
    
    :param experiment_type: The type of experiment to run (e.g., 'cross', 'long').
    :type experiment_type: str
    :param kwargs: Parameters for the experiment.
    :type kwargs: dict
    
    :return: An instance of Experiment.
    :rtype: Experiment
    """
    # Init the experiment based on the type
    if experiment_type == 'cross' :
        init_args = inspect.signature(CrossectionalExperiment.__init__).parameters.keys()
        if 'kwargs' in init_args :
            experiment = CrossectionalExperiment(ensure_viability=False, **kwargs)
        else :
            kwargs_init = {key : value for key, value in kwargs.items() if key in init_args}
            experiment = CrossectionalExperiment(ensure_viability=False, **kwargs_init)
            for key in kwargs_init :
                kwargs.pop(key, None)
    elif experiment_type == 'long' :
        init_args = inspect.signature(LongitudinalExperiment.__init__).parameters.keys()
        if 'kwargs' in init_args :
            experiment = LongitudinalExperiment(**kwargs)
        else :
            kwargs_init = {key : value for key, value in kwargs.items() if key in init_args}
            experiment = LongitudinalExperiment(**kwargs_init)
            for key in kwargs_init :
                kwargs.pop(key, None)
    else :
        raise ValueError(f"Unknown experiment type: {experiment_type}")

    # If needed generate the network
    if experiment._state == 'Initialized' :
        network_gen_args = inspect.signature(experiment.generate_network).parameters.keys()
        kwargs_network = {key : value for key, value in kwargs.items() if key in network_gen_args}
        if 'topology' in kwargs_network and 'topology_params' not in kwargs_network :
            raise ValueError("You must provide 'topology_params' if 'topology' is specified.")
        experiment.generate_network(**kwargs_network)
        for key in kwargs_network :
            kwargs.pop(key, None)

    # If needed generate the matrices 
    if experiment._state == 'Interaction network generated' :
        matrices_gen_args = inspect.signature(experiment.generate_matrices).parameters.keys()
        kwargs_matrices = {key : value for key, value in kwargs.items() if key in matrices_gen_args}
        experiment.generate_matrices(**kwargs_matrices)
        for key in kwargs_matrices :
            kwargs.pop(key, None)

    # Make the model dynamics
    make_dyn_args = inspect.signature(experiment.make_dynamics).parameters.keys()
    kwargs_make_dyn = {key : value for key, value in kwargs.items() if key in make_dyn_args}
    experiment.make_dynamics(**kwargs_make_dyn)
    for key in kwargs_make_dyn :
        kwargs.pop(key, None)

    # Initialize the samples
    init_samples_args = inspect.signature(experiment.initialize_samples).parameters.keys()
    kwargs_init_samples = {key : value for key, value in kwargs.items() if key in init_samples_args}
    experiment.initialize_samples(**kwargs_init_samples)
    for key in kwargs_init_samples :
        kwargs.pop(key, None)
    
    # Warm up the experiment
    if warmup :
        warmup_args = inspect.signature(experiment.warmup).parameters.keys()
        kwargs_warmup = {key : value for key, value in kwargs.items() if key in warmup_args}
        experiment.warmup(**kwargs_warmup)
    
    if isinstance(experiment, CrossectionalExperiment) :
        # Perturbe the resources
        perturbe_args = inspect.signature(experiment.perturbe_resources).parameters.keys()
        kwargs_perturbe = {key : value for key, value in kwargs.items() if key in perturbe_args}
        experiment.perturbe_resources(**kwargs_perturbe)
        for key in kwargs_perturbe :
            kwargs.pop(key, None)
        
        # Run the experiment
        run_args = inspect.signature(experiment.run).parameters.keys()
        kwargs_run = {key : value for key, value in kwargs.items() if key in run_args}
        experiment.run(**kwargs_run)
        for key in kwargs_run :
            kwargs.pop(key, None)

    elif isinstance(experiment, LongitudinalExperiment) :
        # Set the perturbations
        set_perturbations_args = inspect.signature(experiment.set_perturbations).parameters.keys()
        kwargs_set_perturbations = {key : value for key, value in kwargs.items() if key in set_perturbations_args}
        experiment.set_perturbations(**kwargs_set_perturbations)
        for key in kwargs_set_perturbations :
            kwargs.pop(key, None)
        # Run the experiment
        run_args = inspect.signature(experiment.run).parameters.keys()
        kwargs_run = {key : value for key, value in kwargs.items() if key in run_args}
        experiment.run(**kwargs_run)
        for key in kwargs_run :
            kwargs.pop(key, None)
    
    # Sequence the experiment
    sequence_args = inspect.signature(experiment.generate_count_table).parameters.keys()
    kwargs_sequence = {key : value for key, value in kwargs.items() if key in sequence_args}
    experiment.generate_count_table(**kwargs_sequence)
    for key in kwargs_sequence :
        kwargs.pop(key, None)

    # Save the experiment if needed
    if save :
        if path is None :
            raise ValueError("You must provide a path to save the experiment.")
        experiment.save(path=path)
    
    return experiment


def iterate_experiment(experiment:Experiment, n_iters:int, seeds:Iterable=None,
                       save:bool=False, dirname:str=None) -> list[Experiment] :
    """
    Iterate the experiment for a given number of iterations.
    
    :param experiment: A completed experiment instance that you want to replicate `n_iters` times with the same parameters but with different random seeds.
    :type experiment: Experiment
    :param iters: The number of iterations to perform.
    :type iters: int

    :return: A tuple containing the final state of the experiment and the number of iterations performed.
    :rtype: tuple
    """
    if not isinstance(experiment, Experiment) :
        raise TypeError(f"Expected an instance of Experiment, got {type(experiment)}.")
    if experiment._state != 'Completed' :
        raise ValueError(f"Experiment must be in the 'Completed' state, current state is '{experiment._state}'.")
    try :
        n_iters = int(n_iters)
    except ValueError :
        raise ValueError(f"Number of iterations must be an integer or an object convertible to an integer, got {n_iters}.")
    if n_iters <= 0 :
        raise ValueError(f"Number of iterations must be a positive integer, got {n_iters}.")
    
    if seeds is not None :
        try :
            iter(seeds)
        except TypeError :
            raise ValueError(f"Seeds must be iterable, got {type(seeds)}.")
        if len(list(seeds)) != n_iters :
            raise ValueError(f"Number of seeds ({len(list(seeds))}) must match number of iterations ({n_iters}).")
        seeds = list(seeds)
    else :
        # Generate random seeds using the experiment's numpy random generator
        seeds = experiment._numpy_rng.integers(low=0, high=2**31-1, size=n_iters, dtype=np.int64)

    # Initialize the experiments 
    experiments = []
    init_args = experiment._captured_calls['__init__']['args']
    init_kwargs = experiment._captured_calls['__init__']['kwargs']
    for seed in seeds :
        init_kwargs['seed'] = seed
        if isinstance(experiment, CrossectionalExperiment) :
            experiments.append(CrossectionalExperiment(*init_args, **init_kwargs))
        elif isinstance(experiment, LongitudinalExperiment) :
            experiments.append(LongitudinalExperiment(*init_args, **init_kwargs))

    # Do optional initialization if needed
    if 'generate_network' in experiment._captured_calls.keys() :
        gen_net_args = experiment._captured_calls['generate_network']['args']
        gen_net_kwargs = experiment._captured_calls['generate_network']['kwargs']
        for exp in experiments :
            exp.generate_network(*gen_net_args, **gen_net_kwargs)
    if 'generate_matrices' in experiment._captured_calls.keys() :
        gen_matrices_args = experiment._captured_calls['generate_matrices']['args']
        gen_matrices_kwargs = experiment._captured_calls['generate_matrices']['kwargs']
        for exp in experiments :
            exp.generate_matrices(*gen_matrices_args, **gen_matrices_kwargs)

    # Make the model dynamics
    make_dyn_args = experiment._captured_calls['make_dynamics']['args']
    make_dyn_kwargs = experiment._captured_calls['make_dynamics']['kwargs']
    for exp in experiments :
        exp.make_dynamics(*make_dyn_args, **make_dyn_kwargs)
    
    # Initialize the samples
    init_args = experiment._captured_calls['initialize_samples']['args']
    init_kwargs = experiment._captured_calls['initialize_samples']['kwargs']
    for exp in experiments :
        exp.initialize_samples(*init_args, **init_kwargs)

    # Warm up the experiments if needed
    if 'warmup' in experiment._captured_calls.keys() :
        warmup_args = experiment._captured_calls['warmup']['args']
        warmup_kwargs = experiment._captured_calls['warmup']['kwargs']
        for exp in experiments :
            exp.warmup(*warmup_args, **warmup_kwargs)

    if isinstance(experiment, CrossectionalExperiment) :
        # Perturbations
        if 'perturbe_resources' in experiment._captured_calls.keys() :
            perturbe_args = experiment._captured_calls['perturbe_resources']['args']
            perturbe_kwargs = experiment._captured_calls['perturbe_resources']['kwargs']
            for exp in experiments :
                exp.perturbe_resources(*perturbe_args, **perturbe_kwargs)
        if 'perturbe_taxa' in experiment._captured_calls.keys() :
            perturbe_args = experiment._captured_calls['perturbe_taxa']['args']
            perturbe_kwargs = experiment._captured_calls['perturbe_taxa']['kwargs']
            for exp in experiments :
                exp.perturbe_taxa(*perturbe_args, **perturbe_kwargs)

    elif isinstance(experiment, LongitudinalExperiment) :
        # Set the perturbations
        if 'set_perturbations' in experiment._captured_calls.keys() :
            set_perturb_args = experiment._captured_calls['set_perturbations']['args']
            set_perturb_kwargs = experiment._captured_calls['set_perturbations']['kwargs']
            for exp in experiments :
                exp.set_perturbations(*set_perturb_args, **set_perturb_kwargs)
        
    # Run the experiments
    for exp in experiments :
        exp.run()
        
    # Sequence the experiments
    sequence_args = experiment._captured_calls['generate_count_table']['args']
    sequence_kwargs = experiment._captured_calls['generate_count_table']['kwargs']
    for exp in experiments :
        exp.generate_count_table(*sequence_args, **sequence_kwargs)
    
    # Save the experiments if needed
    if save :
        if dirname is None :
            raise ValueError("You must provide a directory name to save the experiments.")
        else :
            if not os.path.exists(dirname) :
                os.makedirs(dirname)
        for i, exp in enumerate(experiments) :
            exp.save(path=f"{dirname}/iter_{i+1}")
    
    return experiments
    

def experiment_batch(experiment:Experiment, **kwargs) -> list[Experiment] :
    """
    Run a batch of experiments with the given parameters.
    
    :param experiment: The experiment to run.
    :type experiment: Experiment
    :param kwargs: Additional parameters for the experiment.

    :return: A list containing the final state of the experiment and the number of iterations performed.
    :rtype: list
    """
    pass