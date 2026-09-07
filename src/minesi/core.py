import os
import sys
import time
import copy
import shutil
import inspect
import logging
import loky
from typing import Callable, Sequence, Any
from functools import wraps

import random
import numpy as np
import sparse as sp
import networkx as nx

from rich.console import Console
from rich.logging import RichHandler
from rich.prompt import Confirm
from rich.theme import Theme

from ._methods._network_generation import _generate_network, _network_postprocessing, _adj_from_matrices, _find_communities
from ._methods._matrices import _make_micrm_matrices
from ._methods._init_samples import _colonization, _init_taxa
from ._methods._dynamics import _make_micrm, _make_LV, _dydt, _dydt_cp, _dydt_cps
from ._methods._solver import _solve, _solve_gpu
from ._methods._perturbations import _make_groups, _make_resources_perturbations, _make_taxa_perturbations
from ._methods._sequencing import _generate_libsize, _simulate_rescaling, _simulate_hyper
from ._methods._analysis import _jacobian_exact, _jacobian_jax
from ._methods._utils import _compress_params, _compress_params_cupy, _load_params_to_gpu

from ._utils._formatter import _format_exp_to_html, _format_exp_to_str
from ._utils._saving import _save_experiment, _make_hashable
from ._utils._logger import CustomLogger
from ._utils._validation import _validate_array
from ._utils import ObservableArray, _is_interactive

from ._backend import GPU_AVAILABLE
from ._config import DEFAULT_PARAMS, PARAMS_DIMS, MODELS, MODELS_MATRICES
from ._methods._dynamics import _opt_intake, _opt_reg, _opt_supply, _opt_cost

_STATES_ORDERS = {
    'Initialized': 0,
    'Interaction network generated': 1,
    'Matrices generated': 2,
    'Dynamics generated': 3,
    'Samples initialized': 4,
    'Perturbed': 5,
    'Runned': 6,
    'Completed': 7
}

def capture_args(func) :
    """
    Decorator to capture the arguments of a function and store them in the community object.
    """
    @wraps(func)
    def wrapper(self, *args, **kwargs) :
        # Store arguments with method name as key
        if not hasattr(self, '_captured_calls') :
            self._captured_calls = {}
        
        self._captured_calls[func.__name__] = {
            'args': args,
            'kwargs': kwargs
        }
        return func(self, *args, **kwargs)
    return wrapper

class Experiment() :
    """
    Class to represent an experiment with its parameters and data.
    """
    HASH_ATTRS = ['_model', 'params', 'y_current', '_state',
                  'num_taxa', 'num_resources', 'num_samples',
                  'adj_U', 'format', 'N', 'R', 'N_traj', 'R_traj',
                  'map_samples_to_groups', 'num_groups', 'T', 't',
                  'resource_pert', 'taxa_pert', 'perturbe_resources_params', 'perturbe_taxa_params',
                  'preset', 'count_table', 'libsizes', 'taxa_names']
    
    def __init__(self, num_samples:int, num_taxa:int=None, adj:np.ndarray|nx.DiGraph=None,
                 matrices:dict[Any]=None, seed:int=None, verbose:bool=False, ensure_viability:bool=None) -> None :
        """
        Initialize the Experiment.
        Parameters
        ----------
        adj : np.ndarray, optional
            Adjacency matrix representing the connections between species (default is None).
        matrices : dict[Any], optional
            Dictionary containintg the model specific parameters.
        """
        # Check generale parameters type
        if verbose is not None and not isinstance(verbose, bool) :
            raise TypeError("Verbose must be a boolean value.")
        if ensure_viability is not None and not isinstance(ensure_viability, bool) :
            raise TypeError("Ensure_viability must be a boolean value.")
        try :
            num_samples = int(num_samples)
        except ValueError :
            raise ValueError("Number of samples must be an integer.")
        except TypeError :
            raise TypeError("Number of samples must be an integer.")
        
        # Set seed for reproducibility
        if seed is not None :
            try :
                seed = int(seed)
            except ValueError :
                raise ValueError('Seed must be an integer')
            except TypeError :
                raise TypeError('Seed must be an integer')
            if seed < 0 :
                raise ValueError('Seed must be a positive integer')
            self._seed = seed
        else :
            self._seed = int(time.time())
        self._numpy_rng = np.random.default_rng(self._seed)
        self._py_rng = random.Random(self._seed)

        # Set up the custom logger
        custom_theme = Theme({"logging.level.viability": "bold dark_green"})
        if _is_interactive() :
            self.console = Console(force_terminal=True, theme=custom_theme)
        else :
            self.console = Console(width=150, force_terminal=False, theme=custom_theme)
        rich_handler = RichHandler(console=self.console, rich_tracebacks=True)
        logging.basicConfig(level=logging.WARNING, format="%(message)s", datefmt="[%X]", handlers=[rich_handler])
        self.logger = CustomLogger(name=f"Experiment{self._seed}", level=logging.WARNING, handlers=[rich_handler]) 
        #logging.getLogger(f"Experiment{self._seed}")
        self._verbose = verbose
        if self._verbose :
            self.logger.setLevel(logging.INFO)
        else :
            self.logger.setLevel(logging.WARNING)

        # if the experiment has only one sample disable the viability check
        if num_samples == 1 :
            if ensure_viability is None :
                self.logger.viability("Viability check is disabled for experiments with only one sample.")
            ensure_viability = False
        
        # Setup the experiment
        ## Experiment initialized from an adjacency matrix
        if adj is not None :
            # NOTE assume that there is no env node in the adjacency matrix provided
            self.logger.info("Setting up experiment from adjacency matrix")
            if matrices is not None and any((rule is not None for rule in matrices.values())) :
                self.logger.warning("You provided both the adacency matrix and model matrices, this is not supported. Using only the adjacency matrix to setup the experiment.")
            
            if isinstance(adj, nx.DiGraph) :
                adj = nx.to_numpy_array(adj)
            adj = _validate_array(adj, name='adjacency matrix', expected_shape=None)
            if adj.ndim != 2 or adj.shape[0] != adj.shape[1] :
                self.log.exception("Adjacency matrix must be a square matrix.")
                raise ValueError("Adjacency matrix must be a square matrix.")
            if num_taxa is not None and adj.shape[0]-1 != num_taxa :
                raise ValueError(f"Adjacency matrix has {adj.shape[0]-1} taxa, but {num_taxa} was provided. Please provide a consistent number of taxa.")
            if not np.isin(adj, [-1, 0, 1]).all() :
                raise ValueError("Adjacency matrix must contain only -1, 0 or 1 values.")
            self.adj = _network_postprocessing(adj=adj,
                                               competition_ratio=0, toxic_ratio=0,
                                               logger=self.logger, rng=self._numpy_rng).astype(np.int8)
            self.adj_U = ((self.adj != 0) | (self.adj.T != 0)).astype(np.int8)
            self.comm = _find_communities(adj=self.adj, adj_U=self.adj_U, alg='greedy',
                                          rng=self._numpy_rng,
                                          logger=self.logger)
            
            self.edge_list = None
            self.num_taxa = self.adj.shape[0] - 1
            self._model = None
            if ensure_viability is None :
                ensure_viability = True
            self.ensure_viability = ensure_viability
            if self.ensure_viability :
                self.logger.viability("Viability check is enabled. Note that this segnificantly emproves the probability of not having empty rows in the final count table but it does not guarantee it.")
            elif num_samples > 1 :
                self.logger.warning("Viability check is disabled. Note that without the check some taxa may die in all the experiment samples.")
            self._state = 'Interaction network generated'

        ## Experiment initialized from model matrices
        elif matrices is not None :
            # NOTE assume that there is no env node in the matrices provided
            self.logger.info("Setting up experiment from model matrices.")
            if not isinstance(matrices, dict) :
                raise TypeError("Matrices must be provided as a dictionary.")

            self._detect_model(matrices)       # this also sets self.num_resources, self.num_taxa
            self.adj, self.adj_U, self.edge_list = _adj_from_matrices(model=self._model, matrices=matrices, logger=self.logger)
            self.matrices = matrices
            self._state = 'Matrices generated'
            if ensure_viability is not None and ensure_viability :
                self.logger.warning("Viability check not supported for initialization from model matrices.")
            self.ensure_viability = False
            self.resources_names = np.array([f'R{i}' for i in range(self.num_resources)], dtype="U30")

        ## Experiment initialized from shape
        else :
            if num_taxa is None :
                raise ValueError("If you do not provide the adjacency matrix nore the model matrices you need to provide the number of species in the experiment.")
            self.logger.info("No adjacency matrix nore model matrices, you can use the generate_network() and generate_matrices() methods to setup the experiment.")

            self.num_taxa = num_taxa
            self._state = 'Initialized'
            self._model = None
            self.edge_list = None
            if ensure_viability is None :
                ensure_viability = True
            self.ensure_viability = ensure_viability
            if self.ensure_viability :
                self.logger.viability("Viability check is enabled. Note that this segnificantly emproves the probability of not having empty rows in the final count table but it does not guarantee it.")
            elif num_samples > 1 :
                self.logger.warning("Viability check is disabled. Note that without the check some taxa may die in all the experiment samples.")

        # Other attributes independent of the initialization mode
        self._T = np.array([0, 20])
        self._nt = 100
        self.num_samples = num_samples
        self.num_replicates = len(self._T) - 1
        self.save_path = None
        self._taxa_names = ObservableArray(np.array([f'N{i}' for i in range(self.num_taxa)], dtype="U30"), self._names_changed) 
    
    @property
    def seed(self) -> int :
        return self._seed
    @property
    def state(self) -> str :
        return self._state
    @property
    def T(self) :
        return self._T
    @property
    def nt(self) -> int :
        return self._nt
    @nt.setter
    def nt(self, value:int|float) -> None :
        """
        Setter for the number of evaluated time instances.
        """
        # Check state
        if _STATES_ORDERS[self._state] >= _STATES_ORDERS['Samples initialized'] :
            raise RuntimeError("You cannot set the number of evaluated times after the samples are initialized. Please create a new Experiment object.")
        
        if isinstance(value, (int, float)) :
            if value <= 0 :
                raise ValueError("Number of evaluated time instances must be a positive integer.")
            value = int(value)
        else :
            try :
                value = int(value)
            except Exception as e :
                raise TypeError("Number of evaluated time instances must be an integer or a float.") from e
        self._nt = value
        self.t = np.zeros(shape=(self._nt*self.num_replicates,), dtype=np.float64)
    @property
    def model(self) -> str :
        return self._model
    @property
    def verbose(self) -> bool :
        return self._verbose
    @verbose.setter
    def verbose(self, value:bool) -> None :
        if not isinstance(value, bool) :
            raise ValueError("Verbose must be a boolean value.")
        self._verbose = value
        if self._verbose :
            self.logger.setLevel(logging.INFO)
        else :
            self.logger.setLevel(logging.WARNING)
    @property
    def taxa_names(self) -> np.ndarray :
        return self._taxa_names
    @taxa_names.setter
    def taxa_names(self, names) -> None :
        self._taxa_names = ObservableArray(names, self._names_changed)
        self._names_changed()
    @property
    def resources_names(self) -> np.ndarray :
        return self._resources_names
    @resources_names.setter
    def resources_names(self, names) -> None :
        self._resources_names = ObservableArray(names, self._names_changed)
        self._names_changed()

    @capture_args
    def generate_network(self, topology:str='ER', topology_params:dict=None,
                         competition_ratio:float=0.1, toxic_ratio:float=0.1,
                         communities='greedy', community_params:dict={}) -> None :
        """
        Generate an interaction network.
        """
        # Check state
        if _STATES_ORDERS[self._state] >= _STATES_ORDERS['Interaction network generated'] :
            raise RuntimeError("You cannot generate a new network after the interaction network has been generated. Please create a new Experiment object.")
        
        self.adj = _generate_network(n_nodes=self.num_taxa,
                                     topology=topology,
                                     topology_params=topology_params,
                                     logger=self.logger,
                                     rng=self._numpy_rng)
    
        self.adj = _network_postprocessing(adj=self.adj,
                                           competition_ratio=competition_ratio,
                                           toxic_ratio=toxic_ratio,
                                           logger=self.logger,
                                           rng=self._numpy_rng)
        
        self.adj_U = ((self.adj != 0) | (self.adj.T != 0)).astype(np.int8)
        if communities is not None :
            self.comm = _find_communities(adj=self.adj, adj_U=self.adj_U, alg=communities,
                                          rng=self._numpy_rng,
                                          logger=self.logger, community_params=community_params)
        else :
            self.comm = None 
            
        self._state = 'Interaction network generated'

    @capture_args
    def generate_matrices(self, model:str='MicroCRM', motifs:bool=True,
                          format:str='auto', soft_mem_quota:float=None, hard_mem_quota:float=None,
                          energy_resource_method:str="constant", energy_resource_method_params:dict={'value' : 1.},
                          energy_taxa_method:str=None, energy_taxa_method_params:dict={},
                          consumer_method:str="binary", consumer_method_params:dict={},
                          metabolic_method:str="uniform", metabolic_method_params:dict={},
                          motifs_params:dict={'cliques_method':'degeneracy'}) -> None :
        """
        Generate the MicroCRM matrices based on the adjacency matrix.

        Parameters
        ----------
        model : str, optional
            TODO
        motifs : bool, optional
            TODO
        format : str, optional
            TODO
        soft_mem_quota : float, optional
            TODO    
        hard_mem_quota : float, optional    
            For now it only outodetects memory for the slurm scheduler. If you are using another scheduler please provide the hard memory quota in GB.
        
        Returns
        -------
        None
        """
        # Check state
        if _STATES_ORDERS[self._state] < _STATES_ORDERS['Interaction network generated'] :
            raise RuntimeError("You cannot generate matrices before the interaction network is generated. Please generate the network first using generate_network().")
        elif _STATES_ORDERS[self._state] > _STATES_ORDERS['Matrices generated'] :
            raise RuntimeError("You cannot generate matrices after they have been generated. Please create a new Experiment object.")
        
        # Check format parameters
        if format not in ['dense', 'sparse', 'auto'] :
            raise ValueError("Format must be one of 'dense', 'sparse' or 'auto'.")
        if hard_mem_quota is None :
            mem_slurm = os.getenv("SLURM_MEM_PER_NODE")
            if mem_slurm is None :          # not running in SLURM, use machine total memory
                self.hard_mem_quota = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / (1024. ** 3)
            else :                          # running in SLURM, use SLURM memory limit
                self.hard_mem_quota = float(mem_slurm) / 1024
        else :
            try :
                self.hard_mem_quota = float(hard_mem_quota)
            except ValueError :
                raise ValueError("Hard memory quota must be a number representing the number of GB.")
            except TypeError :
                raise TypeError("Hard memory quota must be a number representing the number of GB.")
        if soft_mem_quota is None :
            self.soft_mem_quota = self.hard_mem_quota * 0.1
        else :
            try :
                self.soft_mem_quota = float(soft_mem_quota)
            except ValueError :
                raise ValueError("Soft memory quota must be a number representing the number of GB.")
            except TypeError :
                raise TypeError("Soft memory quota must be a number representing the number of GB.")
            if self.soft_mem_quota > self.hard_mem_quota :
                raise ValueError("Soft memory quota cannot be greater than hard memory quota.")
                    
        match model :
            case 'MicroCRM' :
                self._model = 'MicroCRM'
                out = _make_micrm_matrices(adj=self.adj, format=format,
                                           motifs=motifs, motifs_params=motifs_params,
                                           hard_mem_quota=self.hard_mem_quota,
                                           energy_resource_method=energy_resource_method,
                                           energy_resource_method_params=energy_resource_method_params,
                                           energy_taxa_method=energy_taxa_method,
                                           energy_taxa_method_params=energy_taxa_method_params,
                                           consumer_method=consumer_method,
                                           consumer_method_params=consumer_method_params,
                                           metabolic_method=metabolic_method,
                                           metabolic_method_params=metabolic_method_params,
                                           logger=self.logger, rng=self._numpy_rng)
                matrices, self.format, self.edge_list, self.reactions = out

                self.num_resources = matrices['C'].shape[1]
                self.resources_names = np.array([f'R{i}' for i in range(self.num_resources)], dtype="U30")

            case 'Lotka_Volterra' :
                raise NotImplementedError("For the moment MiNeSi supports only the MicroCRM model.")
                self._model = 'Lotka_Volterra'

                # Get optional parameters
                alpha_range = kwargs.get('alpha_range', (-.5, .5))
                auto_reg = kwargs.get('auto_reg', -.5)
                if alpha_range[0] >= alpha_range[1] :
                    raise ValueError("Alpha range must be a tuple with the first element less than the second element.")
                if alpha_range[0] > 0 :
                    raise ValueError("Alpha range must be a tuple with the first element less than or equal to 0.")
                if alpha_range[1] < 0 :
                    raise ValueError("Alpha range must be a tuple with the second element greater than or equal to 0.")

                matrices, self.format = _make_LV_matrices(adj=self.adj, format=format,
                                                    soft_mem_quota=self.soft_mem_quota, hard_mem_quota=self.hard_mem_quota,
                                                    alpha_range=alpha_range, auto_reg=auto_reg,
                                                    logger=self.logger, rng=self._numpy_rng)
                self.num_resources = 0

            case _ :
                raise NotImplementedError("For the moment MiNeSi supports only the MicroCRM model.")
                raise ValueError(f"Model <{model}> not implemented! Please choose one from: {MODELS}")
            
        self.matrices = matrices
        self._state = 'Matrices generated'

    @capture_args
    def make_dynamics(self, params:dict=None) -> None :
        """
        Make the dynamics of the experiment.
        """
        # Check state
        if _STATES_ORDERS[self._state] < _STATES_ORDERS['Matrices generated'] :
            raise RuntimeError("You cannot generate dynamics before the matrices are generated. Please generate the matrices first using generate_matrices().")
        elif _STATES_ORDERS[self._state] > _STATES_ORDERS['Dynamics generated'] :
            raise RuntimeError("You cannot generate dynamics after they have been generated. Please create a new Experiment object.")
        
        self._params_dims = PARAMS_DIMS[self._model]
        match self._model :
            case 'MicroCRM' :
                ASSUMPTIONS = {'supply' : _opt_supply.keys(),
                               'intake' : _opt_intake.keys(),
                               'regulation' : _opt_reg.keys(),
                               'cost' : _opt_cost.keys()}
                self.params = copy.deepcopy(DEFAULT_PARAMS[self._model])
                # Overwrite the default parameters with the provided ones
                if params is not None :
                    for key, value in params.items() :
                        if key not in DEFAULT_PARAMS[self._model].keys() :
                            self.logger.warning(f"Parameter <{key}> is not a valid parameter for the {self._model} model. It will be ignored.")
                        else :
                            if key in ASSUMPTIONS.keys() :
                                if value not in ASSUMPTIONS[key] :
                                    self.logger.warning(f"Value <{value}> for parameter <{key}> is not a valid value for the {self._model} model. It will be ignored.")
                                else :
                                    self.params[key] = value
                            else :
                                # Check the shape of the parameter if it is an array
                                if hasattr(value, '__len__') and not isinstance(value, str) :
                                    map_dim = {'S' : self.num_taxa, 'M' : self.num_resources}
                                    for dims, names in self._params_dims.items() :
                                        if key in names :
                                            expected_shape = tuple(map_dim[dim] for dim in dims)
                                            break
                                    value = _validate_array(value, name=f'parameter {key}', expected_shape=expected_shape)
                                self.params[key] = value
                # Add matrices to the parameters
                self.params.update(self.matrices)
                del self.matrices
                # Make the dynamics
                self.dydt = _dydt
                self.params = _make_micrm(model_params=self.params, logger=self.logger)

            case 'Lotka_Volterra' :
                self.params = copy.deepcopy(DEFAULT_PARAMS[self._model])
                # Add matrices to the parameters
                self.params.update(self.matrices)
                del self.matrices
                self.dydt = _make_LV(model_params=self.params)
            case _ :
                raise ValueError(f"Method for the <{self._model}> model not implemented! Please choose one of these models: {MODELS}")
            
        self._state = 'Dynamics generated'

    @capture_args
    def initialize_samples(self, colonization_method:str="stochastic", species_per_sample:int|float=.5, force_no_fill:bool=False,
                           preset:str='R1', taxa_intensity_method:str='random', R0:int|float=1000,
                           initial_abundances:np.ndarray|int|float=None, initial_concentrations:np.ndarray|int|float=None) -> None :
        """
        Initialize the samples for the cross-sectional experiment.
        """
        # Check state
        if _STATES_ORDERS[self._state] < _STATES_ORDERS['Dynamics generated'] :
            raise RuntimeError("You cannot initialize samples before the dynamics are generated. Please generate the dynamics first using make_dynamics().")
        elif _STATES_ORDERS[self._state] > _STATES_ORDERS['Samples initialized'] :
            raise RuntimeError("You cannot initialize samples after they have been initialized. Please create a new Experiment object.")
        
        if isinstance(species_per_sample, int) :
            if species_per_sample < 0 or species_per_sample > self.num_taxa :
                raise ValueError("Species per sample must be a positive integer less than or equal to the number of species.")
            self.species_per_sample = species_per_sample
        elif isinstance(species_per_sample, float) :
            if species_per_sample < 0 or species_per_sample > 1 :
                raise ValueError("Species per sample must be a positive integer or a float between 0 and 1.")
            self.species_per_sample = int(self.num_taxa * species_per_sample)
        else :
            raise TypeError("Species per sample must be an integer or a float between 0 and 1.")
        
        # Create state arrays
        self._init_state_arrays()
        
        # Initialize the taxa abundances
        ## If no initial abundances are provided, load them from the preset
        if initial_abundances is None :
            self.preset = preset
            # Colonization
            N_bin = _colonization(species_per_sample=self.species_per_sample, B=self.num_samples,
                                  adj_U=self.adj_U, adj=self.adj, method=colonization_method,
                                  ensure_viability=self.ensure_viability, force_no_fill=force_no_fill,
                                  logger=self.logger,
                                  rng=self._numpy_rng)
            # Initialize the taxa abundances from the preset
            N_0, _taxa_names = _init_taxa(N_bin=N_bin, preset=self.preset,
                                          taxa_intensity_method=taxa_intensity_method,
                                          logger=self.logger,
                                          rng=self._numpy_rng)
            self._taxa_names = ObservableArray(_taxa_names, self._names_changed)
            self.y_current[:self.num_taxa+1, :] = N_0
        else :
            self.preset = None
            # Check initial abundances' type
            if isinstance(initial_abundances, (int, float)) :
                initial_abundances = np.full(shape=(self.num_taxa, self.num_samples), fill_value=int(initial_abundances))
            else :
                initial_abundances = _validate_array(initial_abundances, name='initial abundances', expected_shape=(self.num_taxa, self.num_samples))
            self.y_current[:self.num_taxa, :] = initial_abundances

        # Initialize the resources concentrations
        if self.num_resources > 0 :
            if initial_concentrations is None :
                # check the value of R0
                try :
                    R0 = int(R0)
                except Exception as e :
                    raise ValueError(f"Initial concentrations <R0> must be an integer, got {R0} instead.") from e
                if R0 <= 0 :
                    raise ValueError(f"Initial concentrations <R0> must be greater than 0, got {R0} instead.")
                # Initialize the resources concentrations
                mask = np.ones(shape=(self.num_resources,), dtype=bool)
                if isinstance(self.params['E'], sp.SparseArray) :
                    mask[sp.any(self.params['E'] < 0, axis=0).todense()] = False
                else :
                    mask[np.any(self.params['E'] < 0, axis=0)] = False
                self.y_current[self.num_taxa+1+np.where(mask)[0], :] = R0
                self.y_current[self.num_taxa+1+np.where(~mask)[0], :] = 0
            else :
                if isinstance(initial_concentrations, (int, float)) :
                    initial_concentrations = np.full(shape=(self.num_resources, self.num_samples), fill_value=int(initial_concentrations))
                else :
                    initial_concentrations = _validate_array(initial_concentrations, name='initial concentrations', expected_shape=(self.num_resources, self.num_samples))
                self.y_current[self.num_taxa+1:] = initial_concentrations

        # Generate community seeds
        self.community_seeds = self._numpy_rng.integers(low=0, high=2**31-1, size=self.num_samples)

        self._state = 'Samples initialized'

    @capture_args
    def warmup(self, parallel:bool=False, n_cores:int|str='all',
               function:str='solve_ivp', solver:str='BDF') -> None :
        """
        Warmup the cross-sectional experiment to reach a steady state.
        """
        # Check state
        if _STATES_ORDERS[self._state] < _STATES_ORDERS['Samples initialized'] :
            raise RuntimeError("You cannot warmup the experiment before the samples are initialized. Please initialize the samples first using initialize_samples().")  
        elif _STATES_ORDERS[self._state] > _STATES_ORDERS['Samples initialized'] :
            raise RuntimeError("You cannot warmup the experiment after you perturbed the samples. Please create a new Experiment object.")
        
        if parallel :
            n_cores = self._check_n_cores(n_cores)
                
            with loky.ProcessPoolExecutor(max_workers=n_cores) as executor :
                futures = [executor.submit(_solve, _id=i,
                                           y=self.y_current[:,i], t_span=(self._T[0], self._T[1]), nt=self._nt,
                                           params=self.params, dydt=self.dydt,
                                           function=function, solver=solver,
                                           logger=self.logger.name)
                           for i in range(self.num_samples)]
                for future in loky.as_completed(futures) :
                    i, t, traj = future.result()
                    self.y_current[:, i] = traj[-1, :]
        else :
            for i in range(self.num_samples) :
                params_i = copy.deepcopy(self.params)
                _, t, traj = _solve(_id=i, y=self.y_current[:,i], t_span=(self._T[0], self._T[1]), nt=self._nt,
                                    params=params_i, dydt=self.dydt,
                                    function=function, solver=solver,
                                    logger=self.logger)
                self.y_current[:, i] = traj[-1, :]

        samples_all_zeros = np.where(np.all(self.y_current[:self.num_taxa, :] == 0, axis=0))[0]
        if len(samples_all_zeros) > 0 :
            self.logger.warning(f"After warmup, the following samples have all taxa with zero abundance: {samples_all_zeros}.")
        taxa_all_zeros = np.where(np.all(self.y_current[:self.num_taxa, :] == 0, axis=1))[0]
        if len(taxa_all_zeros) > 0 :
            self.logger.warning(f"After warmup, the following taxa have zero abundance in all samples: {taxa_all_zeros}.")
        self.logger.info("Warmup completed. You can now perurbe the samples and then run the Experiment.")

    @capture_args
    def perturbe_resources(self, num_groups:int=None, perturbations:np.ndarray=None,
                           select_method:str='random', select_method_params:dict={'p':1},
                           strength_method:str='random', strength_method_params:dict={'range':[1,2]},
                           map_samples_to_groups:dict=None) -> None :
        """
        Apply a perturbation of the resources to the experiment.
        """
        # Check state
        if _STATES_ORDERS[self._state] < _STATES_ORDERS['Samples initialized'] :
            raise RuntimeError("You cannot perturb the resources before the samples are initialized. Please initialize the samples first using initialize_samples().")  
        elif _STATES_ORDERS[self._state] > _STATES_ORDERS['Runned'] :
            raise RuntimeError("You cannot perturb the resources after you genrated the count matrix.")
        
        if self.num_resources == 0 :
            raise ValueError("The model used to simulate the commuinty doesn't consider resources.")
        
        # Remove zeros from Rss (since the resources preturbations are multiplicative)
        self.params['Rss'][self.params['Rss'] == 0] = DEFAULT_PARAMS[self._model]['Rss']
        if self.params['Rss'].ndim == 1 :
            self.params['Rss'] = np.tile(self.params['Rss'], (self.num_samples, 1))

        # Divide the samples into the groups
        if map_samples_to_groups is None :
            # Check if the number of groups is valid
            if num_groups is None :
                num_groups = self.num_samples
                self.logger.info(f"Number of groups not provided, setting it to the number of samples: {num_groups}")
            else :
                try :
                    num_groups = int(num_groups)
                except ValueError :
                    raise ValueError("Number of perturbations must be an integer.")
                except TypeError :
                    raise TypeError(f"Number of perturbations must be an integer or integer-like, not {type(num_groups)}.")
                if num_groups > self.num_samples :
                    self.logger.warning(f"Number of groups <{num_groups}> is larger than number of samples <{self.num_samples}>. Setting G=num_samples")
                    num_groups = self.num_samples

            self.map_samples_to_groups = _make_groups(num_groups=num_groups, num_samples=self.num_samples,
                                                      rng=self._numpy_rng, logger=self.logger)
            self.num_groups = num_groups
        else :
            if not isinstance(map_samples_to_groups, dict) :
                raise TypeError("map_samples_to_groups must be a dictionary mapping group indices to sample indices.")
            # Check if all samples are mapped to a group
            for isample in range(self.num_samples) :
                if not any(isample in group for group in map_samples_to_groups.values()) :
                    raise ValueError(f"Sample index {isample} is not mapped to any group in map_samples_to_groups.")
            self.num_groups = len(map_samples_to_groups)
            self.map_samples_to_groups = map_samples_to_groups
        
        # If the perturbations are not provided, create perturbations for each group
        if perturbations is None :
            for ipert in range(self.num_groups) :
                pert = _make_resources_perturbations(num_resources=self.num_resources,
                                                     select_method=select_method, select_method_params=select_method_params,
                                                     strength_method=strength_method, strength_method_params=strength_method_params,
                                                     rng=self._numpy_rng)
                for isample in self.map_samples_to_groups[ipert] :
                    self.params['Rss'][isample, :] = (self.params['Rss'][isample, :] * pert).astype(np.int64)           # if supply is not external this will copy its self
        else :
            perturbations = _validate_array(perturbations, name='perturbations', expected_shape=(self.num_resources, self.num_groups))
            for ipert in range(self.num_groups) :
                for isample in self.map_samples_to_groups[ipert] :
                    self.params['Rss'][isample, :] = (self.params['Rss'][isample, :] * perturbations[:, ipert]).astype(np.int64)
    
        self._state = 'Perturbed'

    @capture_args
    def perturbe_taxa(self, num_groups:int=1, perturbations:np.ndarray=None,
                      select_method:str='random', select_method_params:dict={'p':0.5},
                      strength_method:str='from_preset', strength_method_params:dict={'preset':'R1'},
                      map_samples_to_groups:dict=None) -> None :
        """
        Apply a perturbation of the taxa to the experiment.
        """
        # Check state
        if _STATES_ORDERS[self._state] < _STATES_ORDERS['Samples initialized'] :
            raise RuntimeError("You cannot perturb the resources before the samples are initialized. Please initialize the samples first using initialize_samples().")  
        elif _STATES_ORDERS[self._state] > _STATES_ORDERS['Runned'] :
            raise RuntimeError("You cannot perturb the resources after you genrated the count matrix.")

        # Divide the samples into the groups
        if map_samples_to_groups is None :
            # Check if the number of groups is valid
            if num_groups is None :
                num_groups = self.num_samples
                self.logger.info(f"Number of groups not provided, setting it to the number of samples: {num_groups}")
            else :
                try :
                    num_groups = int(num_groups)
                except ValueError :
                    raise ValueError("Number of perturbations must be an integer.")
                except TypeError :
                    raise TypeError(f"Number of perturbations must be an integer or integer-like, not {type(num_groups)}.")
                if num_groups > self.num_samples :
                    self.logger.warning(f"Number of groups <{num_groups}> is larger than number of samples <{self.num_samples}>. Setting G=num_samples")
                    num_groups = self.num_samples
            self.map_samples_to_groups = _make_groups(num_groups=num_groups, num_samples=self.num_samples,
                                                      rng=self._numpy_rng, logger=self.logger)
            self.num_groups = num_groups
        else :
            if not isinstance(map_samples_to_groups, dict) :
                raise TypeError("map_samples_to_groups must be a dictionary mapping group indices to sample indices.")
            # Check if all samples are mapped to a group
            for isample in range(self.num_samples) :
                if not any(isample in group for group in map_samples_to_groups.values()) :
                    raise ValueError(f"Sample index {isample} is not mapped to any group in map_samples_to_groups.")
            self.map_samples_to_groups = map_samples_to_groups
            self.num_groups = len(map_samples_to_groups)

        # If the perturbations are not provided, create perturbations for each group
        if perturbations is None :
            for ipert in range(self.num_groups) :
                pert = _make_taxa_perturbations(num_taxa=self.num_taxa,
                                                select_method=select_method, select_method_params=select_method_params,
                                                strength_method=strength_method, strength_method_params=strength_method_params,
                                                rng=self._numpy_rng)
                # add a fake perturbation for the env node
                pert = np.append(pert, 0)
                for isample in self.map_samples_to_groups[ipert] :
                    self.y_current[:self.num_taxa+1, isample] += pert.astype(np.int64)
        else :
            perturbations = _validate_array(perturbations, name='perturbations', expected_shape=(self.num_taxa, self.num_groups))
            # add a fake perturbation for the env node
            perturbations = np.vstack((perturbations, np.full(shape=(1, self.num_groups), fill_value=0)))
            for ipert in range(self.num_groups) :
                for isample in self.map_samples_to_groups[ipert] :
                    self.y_current[:self.num_taxa+1, isample] += perturbations[:, ipert].astype(np.int64)

        self._state = 'Perturbed'

    @capture_args
    def generate_count_table(self,
                             sampling_times:tuple|list=None,
                             libsize_method:str='interpolate',
                             libsize_scale_factor:float=1.,
                             rescale_method:str='copy_number',
                             rescale_method_params:dict={'db_name':'rrnDB.tsv'},
                             check_rows:bool=True, pseudocount:int=1) -> None :
        """
        Sequence the Experiment.
        """
        # Check state   
        if _STATES_ORDERS[self._state] < _STATES_ORDERS['Runned'] :
            raise RuntimeError("You cannot generate the count table before the experiment is runned. Please run the experiment first using run().")
        elif _STATES_ORDERS[self._state] >= _STATES_ORDERS['Completed'] :
            self.logger.warning("Count table has already been generated. Generating it again will overwrite the previous count table.")
        
        READS_TO_AMPLICONS_RATIO = 2

        # Check the sampling points
        if sampling_times is None :
            sampling_times = self._T[1:]
        else :
            if not isinstance(sampling_times, (tuple, list)) :
                raise TypeError("Sampling time points T must be a tuple or a list.")
            if any(t < self._T[0] or t > self._T[-1] for t in sampling_times) :
                raise ValueError(f"Sampling time points T must be between {self._T[0]} and {self._T[-1]}.")
        
        # Extract tables and drop env node
        self._extract_tables(T=sampling_times)
        self.N = self.N[:self.num_taxa, :]
        self.N_traj = self.N_traj[:, :self.num_taxa, :]

        # Check the libsize_scale_factor
        if not isinstance(libsize_scale_factor, (int, float)) :
            raise TypeError("libsize_scale_factor must be a number.")
        if libsize_scale_factor <= 0 or libsize_scale_factor > 1 :
            raise ValueError("libsize_scale_factor must be a number between 0 and 1.")
        
        # Iterate over the first dimension of N, which is the different sampling points
        self.count_table = np.empty(shape=(self.N.shape[0], self.num_taxa, self.num_samples), dtype=np.int64)
        self.libsizes = np.empty(shape=(self.N.shape[0], self.num_samples), dtype=np.int64)
        if self.preset is None :
            self.logger.warning("No preset provided, using default R1.csv.")
            self.preset = 'R1'

        for i in range(self.N.shape[0]) :
            if np.sum(self.N[i, :, :]) == 0 :
                self.logger.warning(f"At time point {i}, the abundance matrix is all zeros (all taxa have zero abundance in all samples). Skipping sequencing simulation.")
                self.count_table[i, :, :] = 0
                continue

            # Generate a library size for each sample
            libsizes = _generate_libsize(method=libsize_method, preset=self.preset,
                                         abundance_matrix=self.N[i, :, :],
                                         logger=self.logger,
                                         rng=self._numpy_rng)
            libsizes = np.ceil(libsizes * libsize_scale_factor).astype(np.int64)
            self.libsizes[i, :] = libsizes

            # Generate the amplicon reads
            digits = int(np.floor(np.log10(np.max(libsizes))) + 1) + READS_TO_AMPLICONS_RATIO
            number_of_amplified_fragments = 10 ** digits
            scaled_abundances = _simulate_rescaling(abund_matrix=self.N[i, :, :],
                                                    method=rescale_method,
                                                    method_params=rescale_method_params,
                                                    rescale_to=number_of_amplified_fragments,
                                                    logger=self.logger,
                                                    rng=self._numpy_rng)

            self.count_table[i, :, :] = _simulate_hyper(abund_matrix=scaled_abundances,
                                                        libsizes=libsizes,
                                                        total=number_of_amplified_fragments,
                                                        logger=self.logger,
                                                        rng=self._numpy_rng)
            # Check that the sequencing simulation did not produce any missing taxa
            if check_rows :
                # taxa for which sum abundance > 0 (present in at least one sample) but sum count == 0 (present in no sample)
                missing_taxa = np.where((np.sum(self.count_table[i, :, :], axis=1) == 0) & (np.sum(self.N[i, :, :], axis=1) > 0))[0]
                if len(missing_taxa) > 0 :
                    self.logger.warning(f"After sequencing, {len(missing_taxa)} taxa with non-zero abundance are missing from the count table. Adding a pseudocount of {pseudocount} to these taxa in one sample where they were present.")
                    for taxa in missing_taxa :
                        idx_samples = np.where(self.N[i, taxa, :] > 0)[0]
                        self.count_table[i, taxa, self._numpy_rng.choice(idx_samples, size=1)] = pseudocount
                        #TODO adding the pseudocount alters the library size of the sample so that sum(count_table, axis=0)!=libraysize, decide how to handle this.

        # Squeeze in case of a single time point
        if self.N.shape[0] == 1 :
            self.N = self.N[0, :, :]
            self.count_table = self.count_table[0, :, :]
        
        self._state = 'Completed'

    def jacobian(self, using:str) -> np.ndarray :
        """
        Calculate the Jacobian of the experiment.
        """
        # Check state
        if _STATES_ORDERS[self._state] < _STATES_ORDERS['Runned'] :
            raise RuntimeError("You cannot calculate the Jacobian before the experiment is runned. Please run the experiment first using run().")
        
        if self._model != 'MicroCRM' :
            raise ValueError("Jacobian is implemented only for MicroCRM model.")
        
        jacobian = np.empty(shape=(self.num_samples, self.num_taxa+1+self.num_resources, self.num_taxa+1+self.num_resources), dtype=np.float64)

        if using == 'exact' :
            for i, community in enumerate(self.communities) :
                # Calculate the Jacobian for each community
                jacobian[i, :, :] = _jacobian_exact(None, community.y, community.params, community.S)
        elif using == 'jax' :
            raise NotImplementedError("Jacobian calculation using JAX is not implemented yet. Please use 'exact' method for now.")
            for i, community in enumerate(self.communities) :
                jax_params = community.params.copy()
                map_logic = {
                    'intake': {'linear': 0, 'monod': 1, 'hill': 2},
                    'regulation': {'independent': 0, 'energy': 1, 'mass': 2},
                    'supply': {'off': 0, 'external': 1, 'self-renewing': 2},
                    'cost': {'log': 0, 'linear': 1, 'off': 2}}
                jax_params['intake'] = map_logic['intake'][community.params['intake']]
                jax_params['regulation'] = map_logic['regulation'][community.params['regulation']]  
                jax_params['supply'] = map_logic['supply'][community.params['supply']]
                jax_params['cost'] = map_logic['cost'][community.params['cost']]
                
                # Calculate the Jacobian for each community
                jacobian[i, :, :] = _jacobian_jax(None, community.y, jax_params, community.S)
        else :
            raise ValueError(f"Jacobian calculation method <{using}> not implemented! Please choose one of these methods: ['exact'].")

        return jacobian
    
    def save(self, path:str=None,
             compress:bool=True, overwrite:bool=False) -> None :
        """
        Save the experiment.

        Parameters
        ----------
        path : str, optional
            Path to save the experiment, if the directory does not exist it will be created. If None, './minesi' is used.
        """
        if path is None :
            self.save_path = os.path.join(os.getcwd(), 'minesi')
        else :
            if not isinstance(path, str) :
                raise TypeError("Path must be a string.")
            if os.path.isdir(path) :
                if _is_interactive() :
                    if not overwrite :
                        if not Confirm.ask(f"Directory <{path}> already exists. Do you want to overwrite it?") :
                            return
                    else :
                        self.logger.warning(f"Directory <{path}> already exists. Overwriting it.")
                else :
                    self.logger.warning(f"Directory <{path}> already exists. Overwriting it.")
                shutil.rmtree(path)

            os.makedirs(path, exist_ok=True)
            self.save_path = path
        
        _save_experiment(experiment=self, path=self.save_path, compress=compress)
        self.logger.info(f"Experiment saved to {self.save_path}")
    
    def md5sum(self) -> str :
        """
        Calculate the MD5 hash of the experiment.
        """
        import hashlib

        def _hash_dict(d:dict, hasher) -> str :
            for key in sorted(d.keys()) :
                hasher.update(str(key).encode('utf-8'))
                value = d[key]
                if isinstance(value, np.ndarray) :
                    hasher.update(value.tobytes())
                elif isinstance(value, (int, float, str, bool)) :
                    hasher.update(str(value).encode('utf-8'))
                elif isinstance(value, dict) :
                    _hash_dict(value, hasher)
                else :
                    hasher.update(str(value).encode('utf-8'))

            return hasher.hexdigest()

        data_hash = {attr : getattr(self, attr, None) for attr in Experiment.HASH_ATTRS}
        data_hash = _make_hashable(data_hash)
        hasher = hashlib.md5()
        hash = _hash_dict(data_hash, hasher)
        
        return hash

    # PRIVATE METHODS

    def _extract_tables(self, T=None) -> None :
        """
        Internal method to extract abundance tables from the runned experiment.
        """
        self.N = np.empty(shape=(len(T), self.num_taxa, self.num_samples), dtype=np.float64)
        self.R = np.empty(shape=(len(T), self.num_resources, self.num_samples), dtype=np.float64)
        for i, t in enumerate(T) :
            idx = np.abs(self.t - t).argmin()
            self.N[i] = self.N_traj[idx, :]
            self.R[i] = self.R_traj[idx, :]

    def _detect_model(self, matrices:dict[Any]) -> None :
        """
        Internal method to determine the model from the matrices dictionary
        """
        # Determine the model
        detected_model = None
        for model, matrices_list in MODELS_MATRICES.items() :
            if all((rule in matrices_list for rule in matrices.keys())) :
                detected_model = model
                if any(rule is None for rule in matrices.values()) :
                    raise ValueError(f"Model <{detected_model}> detected but some matrices are not defined.")
                break
        if detected_model is None :
            raise ValueError(f"Provided matrices are not valid for any of the supported models: {MODELS_MATRICES}.")
        
        # Check dimensions of the matrices
        for rule_name, rule_value in matrices.items() :
            for shape, params in PARAMS_DIMS[detected_model].items() :
                if rule_name in params :
                    if not isinstance(rule_value, np.ndarray) :
                        raise TypeError(f"Rule <{rule_name}> must be a numpy array.")
                    if rule_value.ndim != len(shape) :
                        raise ValueError(f"Rule <{rule_name}> has invalid number of dimensions. Expected {len(shape)}, got {rule_value.ndim} instead.")
                
        # Determine the number of species and resources
        match detected_model :
            case 'MicroCRM' :
                num_taxa, num_resources = matrices['C'].shape

                # Check if the energy conservation law is satisfied
                add_waiste = False
                i = 0
                while not add_waiste and i < num_taxa :
                    consumed = np.where(matrices['C'][i, :] > 0)[0]
                    toxic = np.where(matrices['E'][i, :] < 0)[0]
                    consumed = np.setdiff1d(consumed, toxic)
                    # here we check only if there is one resource that is consumed but not secreted at all
                    # to see if we need to add the waste metabolite
                    add_waiste = np.any(np.sum(matrices['D'][i, :, consumed], axis=1) == 0)
                    i += 1
                    
                if add_waiste :
                    # Update matrices dimensions to account for env node and waste metabolite
                    C = np.zeros((num_taxa+1, num_resources+1))
                    C[:-1, :-1] = matrices['C']
                    C[-1, -1] = 1               # env node consumes waiste resource
                    matrices['C'] = C
                    E = np.zeros((num_taxa+1, num_resources+1))
                    E[:-1, :-1] = matrices['E']
                    E[-1, -1] = 1               # env node consumes waiste resource
                    matrices['E'] = E
                    D = np.zeros((num_taxa+1, num_resources+1, num_resources+1))
                    D[:-1, :-1, :-1] = matrices['D']
                    matrices['D'] = D
                    num_resources += 1
                else :
                    # Add only the env node
                    C = np.zeros((num_taxa+1, num_resources))
                    C[:-1, :] = matrices['C']
                    matrices['C'] = C
                    E = np.zeros((num_taxa+1, num_resources))
                    E[:-1, :] = matrices['E']
                    matrices['E'] = E
                    D = np.zeros((num_taxa+1, num_resources, num_resources))
                    D[:-1, :, :] = matrices['D']
                    matrices['D'] = D

                # correct the matrices to satisfy the energy conservation law
                for i in range(num_taxa) :
                    consumed = np.where(matrices['C'][i, :] > 0)[0]
                    toxic = np.where(matrices['E'][i, :] < 0)[0]
                    consumed = np.setdiff1d(consumed, toxic)
                    # ensure that toxic resources are not converted into byproducts
                    if np.any(matrices['D'][i, :, toxic] != 0) :
                        self.logger.warning(f"Looking at taxon {i}, toxic resources are converted into byproducts. This is not supported by the model, setting <D[{i}, :, toxic]=0.>.")
                        matrices['D'][i, :, toxic] = 0.
                    # find resources that are consumed and do not conserve energy
                    idx_no_conservation = np.where(np.round(np.sum(matrices['D'][i, :, consumed], axis=1), 2) != 1.)[0]
                    if len(idx_no_conservation) > 0 :
                        self.logger.warning(f"Energy conservation law not satisfied for taxon {i}")
                        # there are 2 cases: resources is not secreted at all or secreted but not conserving energy
                        ## case 1: resource is not secreted at all: add waiste to env
                        idx_no_secretion = np.where(np.sum(matrices['D'][i, :, consumed], axis=1) == 0)[0]
                        if len(idx_no_secretion) > 0 :
                            # add secretion of the waste metabolite
                            matrices['D'][i, -1, idx_no_secretion] = 1.
                        
                        ## case 2: resource is secreted but not conserving energy: rescale to 1
                        idx_no_conservation = np.setdiff1d(idx_no_conservation, idx_no_secretion)
                        if len(idx_no_conservation) > 0 :
                            # normalize to sum one
                            matrices['D'][i, :, consumed[idx_no_conservation]] /= np.sum(matrices['D'][i, :, consumed[idx_no_conservation]], axis=1)

            case 'Lotka_Volterra' :
                raise NotImplementedError("For the moment MiNeSi supports only the MicroCRM model.")
                num_taxa, num_resources = matrices['mu'].shape[0], 0
            case _ :
                raise NotImplementedError("For the moment MiNeSi supports only the MicroCRM model.")
                raise ValueError(f"Model <{detected_model}> not recognized. Please choose one of {MODELS}.")
            
        self._model, self.num_taxa, self.num_resources = detected_model, num_taxa, num_resources

    def _check_experiment(self) -> None :
        """
        Internal method to check if the experiment is initialized and has the necessary attributes.
        """
        if not hasattr(self, 'map_samples_to_groups') :
            return None
        
        match self._model :
            case 'MicroCRM' :
                N0_bin = self.y_current[:self.num_taxa,:] != 0
                n_samples_colonized = np.sum(N0_bin, axis=1)
                idx_taxa = np.argsort(n_samples_colonized)

                if self.params['supply'] != 'external' :
                    self.logger.warning('Viability check implemented only for external supply. No modifications made.')
                    return

                count = 0 
                # Iterate over each taxa
                for taxon in idx_taxa :
                    if n_samples_colonized[taxon] == 0 :
                        self.logger.warning(f"Taxon {taxon} is not present in any sample. Adding it to a random sample.")
                        fill_value = self._numpy_rng.integers(low=5, high=1000, size=1)[0]
                        idx_sample = self._numpy_rng.choice(self.num_samples, size=1)[0]
                        self.y_current[taxon, idx_sample] = fill_value
                        self.communities[idx_sample].y[taxon] = fill_value
                        count += 1
                        continue

                    samples = np.where(N0_bin[taxon, :])[0]
                    # If the taxa is not present in any sample, add it to a random sample
                    if len(samples) == 0 :
                        idx_sample = self._numpy_rng.choice(self.num_samples, size=1)[0]
                        samples = np.array([idx_sample])
                        self.y_current[taxon, idx_sample] = 10
                        self.communities[idx_sample].y[taxon] = 10
                        count += 1
                    beneficial_resources = np.where(self.params['E'][taxon, :] > 0)[0]
                    competitors = {int(r) : np.setdiff1d(np.where(self.params['C'][:, r] > 0)[0], [taxon]).tolist() for r in beneficial_resources}
                    toxic_resources = np.where(self.params['E'][taxon, :] < 0)[0]
                    toxin_producers = {int(r) : np.where(np.any(self.params['D'][:, r, :], axis=1))[0].tolist() for r in toxic_resources}

                    # Check if the taxa has at least resource supplied in at least one sample
                    if len(beneficial_resources) > 0 :
                        # If the taxon consumes only one resource and has a competitor for it limit the samples to those where the competitor is absent
                        # Remove the samples where the toxin producers are present
                        samples_to_remove = []
                        for t_prducers in toxin_producers.values() :
                            for s in samples :
                                if any(np.isin(t_prducers, np.where(N0_bin[:, s])[0])) :
                                    samples_to_remove.append(s)
                        samples = samples[~np.isin(samples, samples_to_remove)]
                        if len(samples) == 0 :
                            print(f"taxon: {taxon}, samples to remove: {samples_to_remove}, n samples colonised: {n_samples_colonized[taxon]}")
                            raise RuntimeError(f"Cannot ensure viability for taxon {taxon} since all samples have been removed")
                        if np.all(self.params['Rss'][np.ix_(samples, beneficial_resources)] == 0) :
                            idx_resource = self._numpy_rng.choice(beneficial_resources, size=1)[0]
                            if hasattr(self, 'map_samples_to_groups') :
                                for igroup, samples_in_group in self.map_samples_to_groups.items() :
                                    if np.any(np.isin(samples, samples_in_group)) :
                                        break
                                samples = np.intersect1d(samples, self.map_samples_to_groups[igroup])
                                for idx_sample in self.map_samples_to_groups[igroup] :
                                    self.communities[idx_sample].params['Rss'][idx_resource] = DEFAULT_PARAMS[self._model]['Rss']
                                    self.params['Rss'][idx_sample, idx_resource] = DEFAULT_PARAMS[self._model]['Rss']
                            else :
                                idx_sample = self._numpy_rng.choice(samples, size=1)[0]
                                self.communities[idx_sample].params['Rss'][idx_resource] = DEFAULT_PARAMS[self._model]['Rss']
                                self.params['Rss'][idx_sample, idx_resource] = DEFAULT_PARAMS[self._model]['Rss']
                            count += 1

                    # Check that not all the samples colonized by the taxa have toxic resources
                    if len(toxic_resources) > 0 :
                        # Remove samples where a toxin producer is present
                        samples_to_remove = []
                        for t, t_prducers in toxin_producers.items() :
                            for s in samples :
                                if any(np.isin(t_prducers, np.where(N0_bin[:, s])[0])) :
                                    samples_to_remove.append(s)
                        samples = samples[~np.isin(samples, samples_to_remove)]
                        if np.all(np.any(self.params['Rss'][np.ix_(samples, toxic_resources)] > 0, axis=1)) :
                            # check that in one of the groups the essential resources are supplied
                            for igroup, samples_in_group in self.map_samples_to_groups.items() :
                                if np.any(self.params['Rss'][np.ix_(self.map_samples_to_groups[igroup], beneficial_resources)] > 0) and np.any(np.isin(samples, samples_in_group)) :
                                    break
                            # Now set to zero the toxic resources in the selected group
                            for idx_sample in self.map_samples_to_groups[igroup] :
                                self.communities[idx_sample].params['Rss'][toxic_resources] = 0
                                self.params['Rss'][idx_sample, toxic_resources] = 0
                            count += 1
            case 'Lotka_Volterra' :
                count = 0
            case _ :
                raise ValueError(f"Model <{self._model}> not implemented! Please choose one from: {MODELS}")

        self.logger.viability(f"Made {count} alterations to the perturbations to ensure viability.")

    def _check_n_cores(self, n_cores:int|str) -> int :
        """
        Internal method to check the number of cores for parallel execution.
        """
        available_cores = os.cpu_count()

        if isinstance(n_cores, str) :
            if n_cores == 'all' :
                if self.num_samples < available_cores :
                    n_cores = self.num_samples
                else :
                    n_cores = None
            else :
                try :
                    n_cores = int(n_cores)
                except Exception as e :
                    raise ValueError(f"Number of cores must be 'all' or an integer, got {n_cores} instead.") from e
        else :
            try :
                n_cores = int(n_cores)
            except Exception as e :
                raise TypeError(f"Number of cores must be an integer, got {n_cores} instead.") from e
            if n_cores < 1 :
                raise ValueError(f"Number of cores must be greater than 0, got {n_cores} instead.")
            
        if n_cores is not None :
            if n_cores > available_cores :
                n_cores = available_cores
            if n_cores > self.num_samples :
                n_cores = self.num_samples

        return n_cores
    
    def _names_changed(self) -> None :
        if hasattr(self, 'taxa_colors') :
            self.taxa_colors = dict(zip(self.taxa_names.copy(), self.taxa_colors.values()))
      
    def __eq__(self, other) -> bool :
        if not isinstance(other, Experiment) :
            return NotImplemented
        return self.md5sum() == other.md5sum()

    def __hash__(self) :
        return int(self.md5sum(), 16)

    def __str__(self) -> str :
        return _format_exp_to_str(self)
    
    def __repr__(self) -> str :
        return f"{self.__class__.__name__}(num_samples={self.num_samples}, seed={self.seed})"
    
    def _repr_html_(self) -> str :
        return _format_exp_to_html(self)


class CrossectionalExperiment(Experiment) :
    """
    Class to represent a cross-sectional experiment.
    """
    @capture_args
    def __init__(self, num_samples:int, num_taxa:int=None, adj:np.ndarray=None,
                 matrices:dict[Any]=None, seed:int=None, verbose:bool=False, ensure_viability:bool=None) -> None :
        super().__init__(num_samples=num_samples, num_taxa=num_taxa,
                         adj=adj, matrices=matrices, seed=seed, verbose=verbose, ensure_viability=ensure_viability)
        
    @Experiment.T.setter
    def T(self, value:np.ndarray|list) -> None :
        """
        Setter for the time points of the community.
        """
        # Check state
        if _STATES_ORDERS[self._state] >= _STATES_ORDERS['Samples initialized'] :
            raise RuntimeError("You cannot set the time points after the samples are initialized. Please create a new Experiment object.")
        
        if isinstance(value, (int, float)) :
            raise ValueError("T must be an array of time points.")
        value = _validate_array(value, name='time points', expected_shape=None, dtype=np.float64)
        if len(value) > 2 :
            raise ValueError("For crooss-sectional experiments, T must contain two time points inclusing 0.")
        else :
            # If it has len 2 it must contain zero and a positive number
            if np.any(value < 0) :
                raise ValueError("Time points must be positive numbers.")
            value = np.sort(value)
            if value[0] != 0 :
                raise ValueError("The fist time point must be zero.")
        self._T = value

    def run(self, parallel:bool=False, n_cores:int|str='all',
            function:str='solve_ivp', solver:str='BDF') -> None :
        """
        Run the cross-sectional experiment.
        """
        # Check state
        if _STATES_ORDERS[self._state] < _STATES_ORDERS['Samples initialized'] :
            raise RuntimeError("You cannot run the experiment before the samples are initialized. Please initialize the samples first using initialize_samples().")
        elif _STATES_ORDERS[self._state] > _STATES_ORDERS['Runned'] :
            raise RuntimeError("You cannot run the experiment after it has been runned. Please create a new Experiment object.")
        
        # Store function argument for plotting
        self._function = function
        
        if self.ensure_viability :
            self._check_experiment()

        if parallel :
            n_cores = super()._check_n_cores(n_cores)
            
            with loky.ProcessPoolExecutor(max_workers=n_cores) as executor :
                futures = [executor.submit(_solve, _id=i,
                                           y=self.y_current[:,i], t_span=self._T, nt=self._nt,
                                           params=self.params, dydt=self.dydt,
                                           function=function, solver=solver,
                                           logger=self.logger.name)
                           for i in range(self.num_samples)]
                for future in loky.as_completed(futures) :
                    i, t, traj = future.result()
                    self.logger.info(f"Community {i+1} run completed")
                    self.y_traj[:, :, i] = traj
            self.t = t
        
        else :
            for i in range(self.num_samples) :
                params_i = copy.deepcopy(self.params)       # for serial run need to deepcopy the parameters dictionary
                params_i['Rss'] = self.params['Rss'][i, :] if self.params['Rss'].ndim == 2 else self.params['Rss'].reshape((self.num_resources,))
                _, t, traj = _solve(_id=i, y=self.y_current[:,i], t_span=self._T, nt=self._nt,
                                    params=params_i, dydt=self.dydt,
                                    function=function, solver=solver,
                                    logger=self.logger)
                self.logger.info(f"Community {i+1} run completed.")
                self.y_traj[:, :, i] = traj
        
        self.N_traj = self.y_traj[:, :self.num_taxa, :]
        self.R_traj = self.y_traj[:, self.num_taxa+1:, :]
        self.t = t

        # Extract tables and drop env node
        self._extract_tables(T=self._T)
        self.N = self.N[:self.num_taxa, :]
        self.N_traj = self.N_traj[:, :self.num_taxa, :]

        self._state = 'Runned'

    def run_gpu(self, method:str="cupy", solver:str="BDF", compress:bool=True) -> None :
        """
        Run the cross-sectional experiment using GPU.
        """
        # Check state
        if _STATES_ORDERS[self._state] < _STATES_ORDERS['Samples initialized'] :
            raise RuntimeError("You cannot run the experiment before the samples are initialized. Please initialize the samples first using initialize_samples().")
        elif _STATES_ORDERS[self._state] > _STATES_ORDERS['Runned'] :
            raise RuntimeError("You cannot run the experiment after it has been runned. Please create a new Experiment object.")
        
        match method :
            case 'diffrax' :
                raise NotImplementedError("Diffrax implementation is not ready yet, stay tuned for the next release!")
                match solver :
                    case 'Dopri5' :
                        solver_dfx = dfx.Dopri5()
                    case 'Tsit5' :
                        solver_dfx = dfx.Tsit5()
                    case 'Euler' :
                        solver_dfx = dfx.Euler()
                    case 'Kvaerno5' :
                        solver_dfx = dfx.Kvaerno5()
                    case _ :
                        logging.warning(f"Solver <{solver}> not implemented for diffrax. Using <Kvaerno5> solver instead.")
                        solver_dfx = dfx.Kvaerno5()

                t_eval = jnp.linspace(self.T[0], self.T[1], self._nt)
                if compress :
                    # Convert parameters to jax arrays
                    params_jax = {}
                    for key, value in self.params.items() :
                        if isinstance(value, np.ndarray) :
                            params_jax[key] = jnp.asarray(value)
                        elif isinstance(value, sp.SparseArray) :
                            params_jax[key] = jsp.BCOO((value.data.astype(jnp.float64), value.coords.T), shape=value.shape)
                        else :
                            params_jax[key] = value
                    opts = (params_jax['regulation'], params_jax['intake'], params_jax['supply'])

                    for icol in range(self.num_samples) :
                        y0 = self.y_current[:, icol]

                        # Compress parameters
                        not_extinct = y0 > 0
                        not_extinct[self.num_taxa+1:] = True
                        usefull_resources = np.zeros(self.num_resources, dtype=bool)
                        # Check what resources are produces/consumed by the non-extinct taxa
                        for i in np.where(not_extinct[:self.num_taxa])[0] :
                            # Consumed resources
                            usefull_resources[np.where(self.params['C'][i,:] != 0)[0]] = True
                            # Produced resources
                            if isinstance(self.params['D'], sp.SparseArray) :
                                usefull_resources[self.params['D'].coords[0]] = True
                            else :
                                usefull_resources[np.where(self.params['D'][i,:,:] > 0)[0]] = True
                        not_extinct[self.num_taxa+1:] = usefull_resources
                        S_compress = int(np.sum(not_extinct[:self.num_taxa+1]))

                        y0 = jnp.asarray(y0[not_extinct])
                        not_extinct_consumers = not_extinct[:self.num_taxa+1]
                        not_extinct_resources = not_extinct[self.num_taxa+1:]

                        params_to_zip = copy.deepcopy(params_jax)
                        params_to_zip['Rss'] = params_to_zip['Rss'][icol, :] if params_to_zip['Rss'].ndim == 2 else params_to_zip['Rss']
                        par_zip = _compress_params(params=params_to_zip, dimensions=PARAMS_DIMS[self._model].copy(),
                                                   not_extinct_consumers=not_extinct_consumers, not_extinct_resources=not_extinct_resources)

                        if self.format == 'dense' :
                            model = MicroCRM(C=par_zip['C'], D=par_zip['D'], E=par_zip['E'], g=par_zip['g'], m=par_zip['m'], Rss=par_zip['Rss'], r=par_zip['r'], tau=par_zip['tau'], sigma_max=par_zip['sigma_max'], nhill=par_zip['nhill'], l=par_zip['l'],
                                             S=S_compress, opts=opts)
                        else :
                            raise NotImplementedError("Diffrax is implemented only for dense format, as there is no official suppport for jax.experimental.sparse.")
                            model = MicroCRM_sp(C=par_zip['C'], D=par_zip['D'], E=par_zip['E'], g=par_zip['g'], m=par_zip['m'], Rss=par_zip['Rss'], r=par_zip['r'], tau=par_zip['tau'], sigma_max=par_zip['sigma_max'], nhill=par_zip['nhill'], l=par_zip['l'],
                                                S=S_compress, opts=opts)
                        sol = _run_gpu_dfx(model, y0=y0, t=t_eval, solver=solver_dfx)
                        
                        traj = np.array(np.round(sol.ys)).astype(np.int64)
                        traj[traj < 0] = 0
                        traj = np.round(traj).astype(np.int64)

                        # Handle resources that are supplied/present but were compressed during solving
                        if self.params['supply'] == 'external' :
                            idx = ~not_extinct_resources & (Rss > 0)
                            traj[:, self.num_taxa+1 + np.where(idx)[0]] = Rss[idx]
                        elif self.params['supply'] == 'off' :
                            idx = ~not_extinct_resources & (self.y_current[:, icol][self.num_taxa+1:] > 0)
                            traj[:, self.num_taxa+1 + np.where(idx)[0]] = self.y_current[:, icol][self.num_taxa+1:][idx] 

                        self.y_traj[:, not_extinct, icol] = traj
                        self.logger.info(f"Community {icol+1} run completed")

                    self.t = np.array(sol.ts)
                else :
                    pass
                    # something using vmap 
                    # run_batch = eqx.filter_jit(jax.vmap(_run_gpu_dfx, in_axes=0))
                    # solution = run_batch(self.y_current.T, self.t, self.params, self.params_dims, solver_dfx)

            case 'cupy' :
                if not GPU_AVAILABLE :
                    raise ImportError("Cupy is not available. Please install cupy to use this method.")                

                rhs = _dydt_cp if self.format == 'dense' else _dydt_cps
                zip_function = _compress_params if self.format == 'dense' else _compress_params_cupy

                # Load parameters to GPU
                params_gpu = _load_params_to_gpu(self.params)

                for i in range(self.num_samples) :
                    t, traj = _solve_gpu(_id=i, y=self.y_current[:,i], t_span=self._T, nt=self._nt,
                                         params=self.params, params_gpu=params_gpu, compress=compress,
                                         dydt=rhs, solver=solver, zip_function=zip_function,
                                         logger=self.logger)
                    self.logger.info(f"Community {i+1} run completed.")
                    self.y_traj[:, :, i] = traj
                
                self.N_traj = self.y_traj[:, :self.num_taxa, :]
                self.R_traj = self.y_traj[:, self.num_taxa+1:, :]
                self.t = t
            case _ :
                raise NotImplementedError(f"GPU method {method} not implemented! Please choose one from: ['cupy']")

        # Extract tables and drop env node
        self._extract_tables(T=self._T)
        self.N = self.N[:self.num_taxa, :]
        self.N_traj = self.N_traj[:, :self.num_taxa, :]
        
        self._state = 'Runned'
    
    # PRIVATE METHODS

    def _init_state_arrays(self) -> None :
        """
        Internal method to initialize the state arrays.
        """
        self.y_current = np.zeros(shape=(self.num_taxa+1+self.num_resources, self.num_samples), dtype=np.int64)
        self.y_traj = np.zeros(shape=(self._nt, self.num_taxa+1+self.num_resources, self.num_samples), dtype=np.int64)


class LongitudinalExperiment(Experiment) :
    """
    Class to represent a longitudinal experiment.
    """
    @capture_args
    def __init__(self, num_samples:int, T:np.ndarray|list, nt:int|float=None, num_taxa:int=None,
                 adj:np.ndarray=None, matrices:dict[Any]=None, seed:int=None, ensure_viability:bool=None, verbose:bool=False) -> None :
        """
        Initialize the LongitudinalExperiment.
        """
        super().__init__(num_samples=num_samples, num_taxa=num_taxa,
                         adj=adj, matrices=matrices, seed=seed, ensure_viability=ensure_viability, verbose=verbose)

        # Handle time points, in longitudinal experiments T must have more than one time point
        if isinstance(T, (int, float)) :
            raise ValueError("For longitudinal experiments, T must have more than one time point.")
        else :
            T = _validate_array(T, name='time points', expected_shape=None, dtype=np.float64)
        # Check the contents of T
        if len(T) < 2 :
            raise ValueError("For longitudinal experiments, T must have more than one time point, excluding 0.")
        else :
            # If it has len 2 it must contain zero and a positive number
            if np.any(T < 0) :
                raise ValueError("Time points must be positive numbers.")
            T = np.sort(T)
            if T[0] != 0 :
                raise ValueError("The fist time point must be zero.")
        self._T = T
        # Handle number of evaluated times
        if nt is not None :
            if isinstance(nt, (int, float)) :
                if nt <= 0 :
                    raise ValueError("Number of evaluated times must be a positive integer.")
                nt = int(nt)
            else :
                try :
                    nt = int(nt)
                except Exception as e :
                    raise TypeError("Number of evaluated times must be an integer or a float.")
            self._nt = nt
        self.num_replicates = len(self._T) - 1
        self.t = np.zeros(shape=(self._nt*self.num_replicates,), dtype=np.float64)
    
    @capture_args
    def set_perturbations(self, num_groups:int=None, map_samples_to_groups:dict=None,
                          perturbe_resources:bool|Sequence[bool]=True, perturbe_taxa:bool|Sequence[bool]=False,
                          resource_pert:list=None, taxa_pert:list=None,
                          perturbe_resources_params:list[dict]|dict=None, perturbe_taxa_params:list[dict]|dict=None) -> None :
        """
        To simulate longitudinal experiments, after each run (corresponding to a time point) the communities should be perturbed.
        This ensures that the communities are not static and can evolve over time. This method allows to set the perturbations for the different time points.
        """
        # Check state
        if _STATES_ORDERS[self._state] < _STATES_ORDERS['Samples initialized'] :
            raise RuntimeError("You cannot set perturbations before the samples are initialized. Please initialize the samples first using initialize_samples().")
        elif _STATES_ORDERS[self._state] >= _STATES_ORDERS['Runned'] :
            raise RuntimeError("You cannot set perturbations after the experiment has been runned. Please create a new Experiment object.")
        
        # Check compliance with the model
        match self._model :
            case 'MicroCRM' :
                pass
            case 'Lotka_Volterra' :
                perturbe_resources = False
            case _ :
                raise ValueError(f"Model <{self._model}> not implemented! Please choose one from: {MODELS}")
        
        # Create the groups
        if map_samples_to_groups is None :
            if num_groups is None :
                num_groups = self.num_samples
                self.logger.info(f"Number of groups not provided, setting it to the number of samples: {num_groups}")
            else :
                try :
                    num_groups = int(num_groups)
                except ValueError :
                    raise ValueError("Number of perturbations must be an integer.")
                except TypeError :
                    raise TypeError(f"Number of perturbations must be an integer or integer-like, not {type(num_groups)}.")
                if num_groups > self.num_samples :
                    self.logger.warning(f"Number of groups <{num_groups}> is larger than number of samples <{self.num_samples}>. Setting G=num_samples")
                    num_groups = self.num_samples
            self.map_samples_to_groups = _make_groups(num_groups=num_groups, num_samples=self.num_samples,
                                                      rng=self._numpy_rng, logger=self.logger)
            self.num_groups = num_groups
        else :
            if not isinstance(map_samples_to_groups, dict) :
                raise TypeError("map_samples_to_groups must be a dictionary mapping group indices to sample indices.")
            # Check if all samples are mapped to a group
            for isample in range(self.num_samples) :
                if not any(isample in group for group in map_samples_to_groups.values()) :
                    raise ValueError(f"Sample index {isample} is not mapped to any group in map_samples_to_groups.")
            self.num_groups = len(map_samples_to_groups)
            self.map_samples_to_groups = map_samples_to_groups

        # Check the masks
        if isinstance(perturbe_resources, bool) :
            self.perturbe_resources_mask = np.array([perturbe_resources] * (len(self._T) - 1))
        else :
            self.perturbe_resources_mask = _validate_array(perturbe_resources, name='perturbe_resources', expected_shape=(len(self._T) - 1,), dtype=bool)

        if isinstance(perturbe_taxa, bool) :
            self.perturbe_taxa_mask = np.array([perturbe_taxa] * (len(self._T) - 1))
        else :
            self.perturbe_taxa_mask = _validate_array(perturbe_taxa, name='perturbe_taxa', expected_shape=(len(self._T) - 1,), dtype=bool)

        # Check resources perturbations
        if resource_pert is not None :
            if not isinstance(resource_pert, list) :
                raise TypeError("resource_pert must be a list of perturbations.")
            if len(resource_pert) != len(self._T) - 1 :
                raise ValueError(f"resource_pert must be a list of length {len(self._T) - 1}. Provided length is {len(resource_pert)}.")
            for i, temp in enumerate(self._T[:-1]) :
                if resource_pert[i] is not None :
                    if not self.perturbe_resources_mask[i] :
                        raise ValueError(f"You provided a perturbation vector but you set no resource perturbation for the timepoint {temp}.")
                    resource_pert[i] = _validate_array(resource_pert[i], name=f'resource_pert[{i}]', expected_shape=(self.num_resources, self.num_groups), dtype=np.float64)
            self.resource_pert = resource_pert
            self.perturbe_resources_params = [None] * (len(self._T) - 1)
        
        elif perturbe_resources_params is not None :
            if isinstance(perturbe_resources_params, dict) :
                # Remove map_samples_to_groups and num_groups from the parameters dictionary if present, as they are already set by the method and should not be provided by the user
                perturbe_resources_params.pop('map_samples_to_groups', None)
                perturbe_resources_params.pop('num_groups', None)
                self.perturbe_resources_params = [perturbe_resources_params if self.perturbe_resources_mask[i] else None for i in range(len(self._T) - 1)]
            elif isinstance(perturbe_resources_params, list) :
                if len(perturbe_resources_params) != len(self._T) - 1 :
                    raise ValueError(f"If you provide perturbe_resources_params as a list it must have with length {len(self._T) - 1}. Provided length is {len(perturbe_resources_params)}.")
                # Remove map_samples_to_groups and num_groups from the parameters dictionaries if present, as they are already set by the method and should not be provided by the user
                for dict_pert in perturbe_resources_params :
                    dict_pert.pop('map_samples_to_groups', None)
                    dict_pert.pop('num_groups', None)
                self.perturbe_resources_params = [perturbe_resources_params[i] if self.perturbe_resources_mask[i] else None for i in range(len(self._T) - 1)]
            else :
                raise TypeError("perturbe_resources_params must be a dictionary or a list of dictionaries.")
            self.resource_pert = [None] * (len(self._T) - 1)
        
        else :
            # If nothing is provided use the default parameters
            if np.any(self.perturbe_resources_mask) :
                sign = inspect.signature(Experiment.perturbe_resources)
                self.perturbe_resources_params = [{att_name : att.default for att_name, att in sign.parameters.items() if att_name != 'self'} if do else None for do in self.perturbe_resources_mask]
                for d in self.perturbe_resources_params :
                    d.pop('map_samples_to_groups')
                    d.pop('num_groups')
            self.resource_pert = [None] * (len(self._T) - 1)
            
        # Check taxa perturbations
        if taxa_pert is not None :
            if not isinstance(taxa_pert, list) :
                raise TypeError("taxa_pert must be a list of perturbations.")
            if len(taxa_pert) != len(self._T) - 1 :
                raise ValueError(f"taxa_pert must be a list of length {len(self._T) - 1}. Provided length is {len(taxa_pert)}.")
            for i, temp in enumerate(self._T[:-1]) :
                if taxa_pert[i] is not None :
                    if not self.perturbe_taxa_mask[i] :
                        raise ValueError(f"You provided a perturbation vector but you set no taxa perturbation for the timepoint {temp}.")
                    taxa_pert[i] = _validate_array(taxa_pert[i], name=f'taxa_pert[{i}]', expected_shape=(self.num_taxa, self.num_groups), dtype=np.float64)
                    taxa_pert[i] = np.round(taxa_pert[i]).astype(np.int64)
            self.taxa_pert = taxa_pert
            self.perturbe_taxa_params = [None] * (len(self._T) - 1)
        
        elif perturbe_taxa_params is not None :
            if isinstance(perturbe_taxa_params, dict) :
                # Remove map_samples_to_groups and num_groups from the parameters dictionary if present, as they are already set by the method and should not be provided by the user
                perturbe_taxa_params.pop('map_samples_to_groups', None)
                perturbe_taxa_params.pop('num_groups', None)
                self.perturbe_taxa_params = [perturbe_taxa_params if self.perturbe_taxa_mask[i] else None for i in range(len(self._T) - 1)]
            elif isinstance(perturbe_taxa_params, list) :
                if len(perturbe_taxa_params) != len(self._T) - 1 :
                    raise ValueError(f"If you provvide perturbe_taxa_params as a list it must have with length {len(self._T) - 1}. Provided length is {len(perturbe_taxa_params)}.")
                # Remove map_samples_to_groups and num_groups from the parameters dictionaries if present, as they are already set by the method and should not be provided by the user
                for dict_pert in perturbe_taxa_params :
                    dict_pert.pop('map_samples_to_groups', None)
                    dict_pert.pop('num_groups', None)
                self.perturbe_taxa_params = [perturbe_taxa_params[i] if self.perturbe_taxa_mask[i] else None for i in range(len(self._T) - 1)]
            else :
                raise TypeError("perturbe_taxa_params must be a dictionary or a list of dictionaries.")
            self.taxa_pert = [None] * (len(self._T) - 1)
        
        else :
            # If nothing provided use the default parameters
            if np.any(self.perturbe_taxa_mask) :
                sign = inspect.signature(Experiment.perturbe_taxa)
                self.perturbe_taxa_params = [{att_name : att.default for att_name, att in sign.parameters.items() if att_name != 'self'} if do else None for do in self.perturbe_taxa_mask]
                for d in self.perturbe_taxa_params :
                    d.pop('map_samples_to_groups')
                    d.pop('num_groups')
            self.taxa_pert = [None] * (len(self._T) - 1)
    
    def run(self, parallel:bool=False, n_cores:int|str='all',
            function:str='solve_ivp', solver:str='BDF') -> None :
        """
        Run the Logitudinal experiment.
        """
         # Check state
        if _STATES_ORDERS[self._state] < _STATES_ORDERS['Samples initialized'] :
            raise RuntimeError("You cannot run the experiment before the samples are initialized. Please initialize the samples first using initialize_samples().")
        elif _STATES_ORDERS[self._state] > _STATES_ORDERS['Runned'] :
            raise RuntimeError("You cannot run the experiment after it has been runned. Please create a new Experiment object.")
        
        # Store function argument for plotting
        self._function = function

        if parallel :
            if isinstance(n_cores, str) :
                if n_cores == 'all' :
                    n_cores = None
                else :
                    try :
                        n_cores = int(n_cores)
                    except Exception as e :
                        raise ValueError(f"Number of cores must be 'all' or an integer, got {n_cores} instead.") from e
            else :
                try :
                    n_cores = int(n_cores)
                except Exception as e :
                    raise TypeError(f"Number of cores must be 'all' or an integer, got {n_cores} instead.") from e
                if n_cores < 1 :
                    raise ValueError(f"Number of cores must be greater than 0, got {n_cores} instead.")
            
            for j in range(self.num_replicates) :
                self.logger.info(f"Running time point {j + 1} of {self.num_replicates}...")
                ## Resources
                if self.perturbe_resources_mask[j] and self.resource_pert[j] is not None :
                    self.perturbe_resources(map_samples_to_groups=self.map_samples_to_groups, perturbations=self.resource_pert[j])
                elif self.perturbe_resources_mask[j] and self.perturbe_resources_params[j] is not None :
                    self.perturbe_resources(map_samples_to_groups=self.map_samples_to_groups, **self.perturbe_resources_params[j])
                ## Taxa
                if self.perturbe_taxa_mask[j] and self.taxa_pert[j] is not None :
                    self.perturbe_taxa(map_samples_to_groups=self.map_samples_to_groups, perturbations=self.taxa_pert[j])
                elif self.perturbe_taxa_mask[j] and self.perturbe_taxa_params[j] is not None :
                    self.perturbe_taxa(map_samples_to_groups=self.map_samples_to_groups, **self.perturbe_taxa_params[j])

                with loky.ProcessPoolExecutor(max_workers=n_cores) as executor :
                    futures = [executor.submit(_solve, _id=i,
                                               y=self.y_current[:,i], t_span=[0, self.T[j+1]-self.T[j]], nt=self._nt,
                                               params=self.params, dydt=self.dydt,
                                               function=function, solver=solver,
                                               logger=self.logger.name)
                              for i in range(self.num_samples)]
                    
                    for future in loky.as_completed(futures) :
                        i, t, traj = future.result()
                        self.logger.info(f"Community {i+1} run completed")
                        self.y_traj[self._nt*(j):self._nt*(j+1), :, i] = traj
                        self.y_current[:, i] = traj[-1, :]
                        self.t[self._nt*(j):self._nt*(j+1)] = self.t[self._nt*(j)-1] + t
        
        else :
            for j in range(self.num_replicates) :
                self.logger.info(f"Running time point {j + 1} of {self.num_replicates}...")

                # Perturb the communities
                ## Resources
                if self.perturbe_resources_mask[j] and self.resource_pert[j] is not None :
                    self.perturbe_resources(map_samples_to_groups=self.map_samples_to_groups, perturbations=self.resource_pert[j])
                elif self.perturbe_resources_mask[j] and self.perturbe_resources_params[j] is not None :
                    self.perturbe_resources(map_samples_to_groups=self.map_samples_to_groups, **self.perturbe_resources_params[j])
                ## Taxa
                if self.perturbe_taxa_mask[j] and self.taxa_pert[j] is not None :
                    self.perturbe_taxa(map_samples_to_groups=self.map_samples_to_groups, perturbations=self.taxa_pert[j])
                elif self.perturbe_taxa_mask[j] and self.perturbe_taxa_params[j] is not None :
                    self.perturbe_taxa(map_samples_to_groups=self.map_samples_to_groups, **self.perturbe_taxa_params[j])

                for i in range(self.num_samples) :
                    params_i = copy.deepcopy(self.params)       # for serial run need to deepcopy the parameters dictionary
                    params_i['Rss'] = self.params['Rss'][i, :] if self.params['Rss'].ndim == 2 else self.params['Rss'].reshape((self.num_resources,))
                    _, t, traj = _solve(_id=i, y=self.y_current[:,i], t_span=[0, self.T[j+1]-self.T[j]], nt=self._nt,
                                        params=params_i, dydt=self.dydt,
                                        function=function, solver=solver,
                                        logger=self.logger)
                    self.logger.info(f"Community {i+1} run completed.")
                    self.y_traj[self._nt*(j):self._nt*(j+1), :, i] = traj
                    self.y_current[:, i] = traj[-1, :]
                self.t[self._nt*(j):self._nt*(j+1)] = self.t[self._nt*(j)-1] + t

        self.N_traj = self.y_traj[:, :self.num_taxa, :]
        self.R_traj = self.y_traj[:, self.num_taxa+1:, :]

        # Extract tables and drop env node
        self._extract_tables(T=self._T)
        self.N = self.N[:self.num_taxa, :]
        self.N_traj = self.N_traj[:, :self.num_taxa, :]

        self._state = 'Runned'

    def run_gpu(self, method:str='cupy', solver:str='BDF', compress:bool=True) -> None :
        # Check state
        if _STATES_ORDERS[self._state] < _STATES_ORDERS['Samples initialized'] :
            raise RuntimeError("You cannot run the experiment before the samples are initialized. Please initialize the samples first using initialize_samples().")
        elif _STATES_ORDERS[self._state] > _STATES_ORDERS['Runned'] :
            raise RuntimeError("You cannot run the experiment after it has been runned. Please create a new Experiment object.")

        match method :
            case 'diffrax' :
                raise NotImplementedError("Diffrax implementation is not ready yet, stay tuned for the next release!")

            case 'cupy' :
                if not GPU_AVAILABLE :
                    raise ImportError("Cupy is not available. Please install cupy to use this method.")

                rhs = _dydt_cp if self.format == 'dense' else _dydt_cps
                zip_function = _compress_params if self.format == 'dense' else _compress_params_cupy

                for j in range(self.num_replicates) :
                    self.logger.info(f"Running time point {j + 1} of {self.num_replicates}...")

                    # Perturb the communities
                    ## Resources
                    if self.perturbe_resources_mask[j] and self.resource_pert[j] is not None :
                        self.perturbe_resources(map_samples_to_groups=self.map_samples_to_groups, perturbations=self.resource_pert[j])
                    elif self.perturbe_resources_mask[j] and self.perturbe_resources_params[j] is not None :
                        self.perturbe_resources(map_samples_to_groups=self.map_samples_to_groups, **self.perturbe_resources_params[j])
                    ## Taxa
                    if self.perturbe_taxa_mask[j] and self.taxa_pert[j] is not None :
                        self.perturbe_taxa(map_samples_to_groups=self.map_samples_to_groups, perturbations=self.taxa_pert[j])
                    elif self.perturbe_taxa_mask[j] and self.perturbe_taxa_params[j] is not None :
                        self.perturbe_taxa(map_samples_to_groups=self.map_samples_to_groups, **self.perturbe_taxa_params[j])

                    # Load parameters to GPU for the current time point (after perturbations)
                    params_gpu = _load_params_to_gpu(self.params)

                    for i in range(self.num_samples) :
                        t, traj = _solve_gpu(_id=i, y=self.y_current[:,i], t_span=[0, self.T[j+1]-self.T[j]], nt=self._nt,
                                            params=self.params, params_gpu=params_gpu, compress=compress,
                                            dydt=rhs, solver=solver, zip_function=zip_function,
                                            logger=self.logger)
                        self.logger.info(f"Community {i+1} run completed.")
                        self.y_traj[self._nt*(j):self._nt*(j+1), :, i] = traj
                        self.y_current[:, i] = traj[-1, :]
                    self.t[self._nt*(j):self._nt*(j+1)] = self.t[self._nt*(j)-1] + t

            case _ :
                raise NotImplementedError(f"GPU method {method} not implemented! Please choose one from: ['cupy']")

        self.N_traj = self.y_traj[:, :self.num_taxa, :]
        self.R_traj = self.y_traj[:, self.num_taxa+1:, :]

        # Extract tables and drop env node
        self._extract_tables(T=self._T)
        self.N = self.N[:self.num_taxa, :]
        self.N_traj = self.N_traj[:, :self.num_taxa, :]
        
        self._state = 'Runned'

    # PRIVATE METHODS

    def _init_state_arrays(self) -> None :
        """
        Internal method to initialize the state arrays.
        """
        self.y_current = np.zeros(shape=(self.num_taxa+1+self.num_resources, self.num_samples), dtype=np.int64)
        self.y_traj = np.zeros(shape=(self.num_replicates*self._nt, self.num_taxa+1+self.num_resources, self.num_samples), dtype=np.int64)