import os
import json
import logging

import numpy as np
import sparse as sp

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec

from contextlib import contextmanager
from matplotlib.widgets import Button, TextBox
from rich.console import Console
from rich.progress import Progress, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn

from .core import Experiment, CrossectionalExperiment, LongitudinalExperiment
from ._methods import _adj_from_matrices, _dydt
from ._config import PARAMS_DIMS

@contextmanager
def suppress_logging() :
    logging.disable(logging.CRITICAL)

    try :
        yield
    finally :
        logging.disable(logging.NOTSET)

class LoadError(Exception) :
    pass

def load(path:str, verbose:bool=False, check_adj:bool=True) -> 'Experiment' :
    """
    Load an Experiment from a file

    :param path: Path to the directory containing the Experiment results.
    :type path: str

    :return: The Experiment object.
    :rtype: mns.Experiment
    """
    if not os.path.exists(path) :
        raise FileNotFoundError(f"Folder <{path}> not found. Please provide a valid path.")
    
    with Progress(TextColumn("[progress.description]{task.description}"),
                  BarColumn(), TaskProgressColumn(),
                  TimeElapsedColumn()) as progress :
        progress.console.print(f"Loading experiment from {path}...", style="bold blue")
        
        # Load md5 hash
        with open(os.path.join(path, 'hash.md5'), 'r') as hash_file :
            md5_hash = hash_file.read().strip()

        # Load metadata from json
        task_load_json = progress.add_task("[cyan]Loading metadata...", total=2)
        with open(os.path.join(path, 'metadata', 'metadata.json'), 'r') as metadata_file :
            if not metadata_file.readable() :
                raise ValueError(f"File <{path}> is not readable. Please check the file path and permissions.")
            else :
                metadata = json.load(metadata_file)
        progress.update(task_load_json, advance=1, refresh=True)

        ## Load current state
        if os.path.exists(os.path.join(path, 'metadata', 'state.npz')) :
            with np.load(os.path.join(path, 'metadata', 'state.npz'), allow_pickle=False) as state :
                y_current = state['y_current'] if 'y_current' in state.files else None
        else :
            y_current = None

        ## Load perturbations (if present)
        if os.path.exists(os.path.join(path, 'metadata', 'perts.npz')) :
            resource_pert = [None] * (len(metadata['T']) - 1)
            taxa_pert = [None] * (len(metadata['T']) - 1)
            with np.load(os.path.join(path, 'metadata', 'perts.npz'), allow_pickle=False) as data :
                for key in data.files :
                    if key.startswith('res_') :
                        idx = int(key.split('_')[1])
                        resource_pert[idx] = data[key]
                    elif key.startswith('taxa_') :
                        idx = int(key.split('_')[1])
                        taxa_pert[idx] = data[key]
        else :
            resource_pert = None
            taxa_pert = None
        progress.update(task_load_json, advance=1, refresh=True)

        ## Determine experiment type
        if len(metadata['T']) == 2 :
            exp_type = 'CrossectionalExperiment'
        else :
            exp_type = 'LongitudinalExperiment'
            num_replicates = len(metadata['T']) - 1

        # Load results arrays from npz
        if os.path.exists(os.path.join(path, 'results.npz')) :
            task_load_results = progress.add_task("[cyan]Loading results arrays...", total=8)
            with np.load(os.path.join(path, 'results.npz'), allow_pickle=False) as data :
                N = data['N'] if 'N' in data.files else None
                progress.update(task_load_results, advance=1, refresh=True)
                R = data['R'] if 'R' in data.files else None
                progress.update(task_load_results, advance=1, refresh=True)
                count_table = data['count_table'] if 'count_table' in data.files else None
                progress.update(task_load_results, advance=1, refresh=True)
                libsizes = data['libsizes'] if 'libsizes' in data.files else None
                progress.update(task_load_results, advance=1, refresh=True)
                adj_U = data['adj_U'] if 'adj_U' in data.files else None
                progress.update(task_load_results, advance=1, refresh=True)
                adj = data['adj'] if 'adj' in data.files else None
                progress.update(task_load_results, advance=1, refresh=True)
                N_traj = data['N_traj'] if 'N_traj' in data.files else None
                progress.update(task_load_results, advance=1, refresh=True)
                R_traj = data['R_traj'] if 'R_traj' in data.files else None
                progress.update(task_load_results, advance=1, refresh=True)
        else :
            N = None; R = None
            adj = None; adj_U = None
            count_table = None; libsizes = None
            N_traj = None; R_traj = None

        # Load parameters
        task_load_params = progress.add_task("[cyan]Loading parameters...", total=6)
        ## Load from json
        if os.path.exists(os.path.join(path, 'parameters', 'params.json')) :
            with open(os.path.join(path, 'parameters', 'params.json'), 'r') as params_file :
                if not params_file.readable() :
                    raise ValueError(f"File <{os.path.join(path, 'parameters', 'params.json')}> is not readable. Please check the file path and permissions.")
                else :
                    params = json.load(params_file)
        else :
            params = None
        progress.update(task_load_params, advance=1, refresh=True)

        ## Load arrays from npz
        if os.path.exists(os.path.join(path, 'parameters')) :
            if metadata['format'] is not None :
                files = os.listdir(os.path.join(path, 'parameters'))
                for file in files :
                    if file.endswith('.npz') :
                        param_name = file[:-4]
                        if metadata['format'] == 'dense' or param_name not in ['C', 'D', 'E'] :
                            with np.load(os.path.join(path, 'parameters', file), allow_pickle=False) as param_data :
                                if not param_data.files :
                                    raise ValueError(f"File <{os.path.join(path, 'parameters', file)}> is not a valid parameter file. Please check the file path and contents.")
                                else :
                                    params[param_name] = param_data['value']
                        elif metadata['format'] == 'sparse' and param_name in ['C', 'D', 'E'] :
                            params[param_name] = sp.load_npz(os.path.join(path, 'parameters', file))
                    progress.update(task_load_params, advance=1, refresh=True)
        else :
            params = None
            progress.update(task_load_params, advance=5, refresh=True)

        ## Load matrices if file is present
        if os.path.exists(os.path.join(path, 'matrices')) :
            matrices = {}
            files = os.listdir(os.path.join(path, 'matrices'))
            for file in files :
                rule_name = file[:-4]
                if metadata['format'] == 'dense' :
                    with np.load(os.path.join(path, 'matrices', file), allow_pickle=False) as rule_data :
                        if not rule_data.files :
                            raise ValueError(f"File <{os.path.join(path, 'matrices', file)}> is not a valid matrices file. Please check the file path and contents.")
                        else :
                            matrices[rule_name] = rule_data['value']
                elif metadata['format'] == 'sparse' :
                    matrices[rule_name] = sp.load_npz(os.path.join(path, 'matrices', file))
        else :
            matrices = None

        ## Determine dimensions
        num_samples = metadata['num_samples']
        num_taxa = metadata['num_taxa']
        num_resources = None
        
        # Obtain adjacency from matrices
        if check_adj :
            if params is not None :
                task_adj_from_matrices = progress.add_task("[cyan]Checking adjacency from matrices...", total=None)
                adj_from_matrices, adj_U_from_matrices, edge_list = _adj_from_matrices(model=metadata['model'],
                                                                matrices={'C': params['C'],
                                                                          'D': params['D'],
                                                                          'E': params['E']})
                progress.update(task_adj_from_matrices, refresh=True)
                if not (adj_U == adj_U_from_matrices).all() :
                    raise LoadError("The adjacency matrix loaded from file does not match the one obtained from the metabolic matrices.")
            else :
                edge_list = None    
        else :
            edge_list = None

        task_init_exp = progress.add_task("[cyan]Initializing Experiment object...", total=None)
        if exp_type == 'CrossectionalExperiment' :
            with suppress_logging() :
                exp = CrossectionalExperiment(seed=metadata['seed'],
                                              num_taxa=num_taxa,
                                              num_samples=num_samples,
                                              verbose=verbose,
                                              ensure_viability=False)
            exp.logger._cache.clear()
            exp.T = np.array(metadata['T']) if metadata['T'] is not None else None

        elif exp_type == 'LongitudinalExperiment' :
            with suppress_logging() :
                exp = LongitudinalExperiment(seed=metadata['seed'],
                                             T=metadata['T'],
                                             num_taxa=num_taxa,
                                             num_samples=num_samples,
                                             ensure_viability=False,
                                             verbose=verbose)
            exp.logger._cache.clear()
            exp.perturbe_resources_mask = metadata['perturbe_resources_mask'] if 'perturbe_resources_mask' in metadata else None
            exp.perturbe_taxa_mask = metadata['perturbe_taxa_mask'] if 'perturbe_taxa_mask' in metadata else None
            exp.perturbe_resources_params = metadata['perturbe_resources_params'] if 'perturbe_resources_params' in metadata else None
            exp.perturbe_taxa_params = metadata['perturbe_taxa_params'] if 'perturbe_taxa_params' in metadata else None
            exp.resource_pert = resource_pert
            exp.taxa_pert = taxa_pert
            exp.num_replicates = num_replicates
        
        # Overwrite random generator state
        with open(os.path.join(path, "metadata", "rng_state.json")) as f:
            state = json.load(f)
        exp._numpy_rng.bit_generator.state = state

        if metadata['map_samples_to_groups'] is not None :
            map_samples_to_groups = {int(k): v for k, v in metadata['map_samples_to_groups'].items()}
            exp.map_samples_to_groups = map_samples_to_groups
            exp.num_groups = len(metadata['map_samples_to_groups'])
        else :
            exp.num_groups = None
        exp._model = metadata['model'] if metadata['model'] is not None else None
        if params is not None :
            _, num_resources = params['C'].shape
            exp.num_resources = num_resources
            exp.params = params
            exp.dydt = _dydt
        else :
            exp.params = None
        if matrices is not None :
            _, num_resources = matrices['C'].shape
            exp.num_resources = num_resources
            exp.matrices = matrices
        exp.format = metadata['format'] if metadata['format'] is not None else None
        exp.preset = metadata['preset'] if metadata['preset'] is not None else None
        if y_current is not None :
            exp._init_state_arrays()
            exp.y_current = y_current
        else :
            exp.y_current = None
        exp.N = N
        exp.R = R
        exp.N_traj = N_traj
        exp.R_traj = R_traj
        exp.count_table = count_table
        exp.libsizes = libsizes
        exp.taxa_names = np.array(metadata['taxa_names'], dtype='U30') if metadata['taxa_names'] is not None else None
        exp.num_resources = num_resources
        exp.resources_names = np.array(metadata['resources_names'],dtype='U30') if metadata['resources_names'] is not None and num_resources is not None else None
        exp.adj_U = adj_U
        exp.adj = adj
        exp.edge_list = edge_list
        exp.t = np.array(metadata['t']) if metadata['t'] is not None else None
        exp._state = metadata['state']
        exp._params_dims = PARAMS_DIMS[exp._model] if exp._model in PARAMS_DIMS else None
        exp.save_path = path
        progress.update(task_init_exp, refresh=True)
    
    # check md5 hash
    if md5_hash != exp.md5sum() :
        progress.console.print("[bold red]Warning:[/bold red] The md5 hash of the loaded experiment does not match the expected hash. This may indicate that the file is corrupted.", style="bold red")
        # TODO LREN examples donot match the hash need to fix it

    return exp

def _load_no_pgr(path:str, verbose:bool=False, check_adj:bool=True) -> 'Experiment' :
    """
    Load an Experiment from a file

    :param path: Path to the directory containing the Experiment results.
    :type path: str

    :return: The Experiment object.
    :rtype: mns.Experiment
    """
    if not os.path.exists(path) :
        raise FileNotFoundError(f"Folder <{path}> not found. Please provide a valid path.")
    
    console = Console()
    console.print(f"Loading experiment from {path}...", style="bold blue")

    # Load md5 hash
    with open(os.path.join(path, 'hash.md5'), 'r') as hash_file :
        md5_hash = hash_file.read().strip()

    # Load metadata from json
    with open(os.path.join(path, 'metadata', 'metadata.json'), 'r') as metadata_file :
        if not metadata_file.readable() :
            raise ValueError(f"File <{path}> is not readable. Please check the file path and permissions.")
        else :
            metadata = json.load(metadata_file)

    ## Load current state
    if os.path.exists(os.path.join(path, 'metadata', 'state.npz')) :
        with np.load(os.path.join(path, 'metadata', 'state.npz'), allow_pickle=False) as state :
            y_current = state['y_current'] if 'y_current' in state.files else None
    else :
        y_current = None

    ## Load perturbations (if present)
    if os.path.exists(os.path.join(path, 'metadata', 'perts.npz')) :
        resource_pert = [None] * (len(metadata['T']) - 1)
        taxa_pert = [None] * (len(metadata['T']) - 1)
        with np.load(os.path.join(path, 'metadata', 'perts.npz'), allow_pickle=False) as data :
            for key in data.files :
                if key.startswith('res_') :
                    idx = int(key.split('_')[1])
                    resource_pert[idx] = data[key]
                elif key.startswith('taxa_') :
                    idx = int(key.split('_')[1])
                    taxa_pert[idx] = data[key]
    else :
        resource_pert = None
        taxa_pert = None

    ## Determine experiment type
    if len(metadata['T']) == 2 :
        exp_type = 'CrossectionalExperiment'
    else :
        exp_type = 'LongitudinalExperiment'
        num_replicates = len(metadata['T']) - 1

    # Load results arrays from npz
    if os.path.exists(os.path.join(path, 'results.npz')) :
        with np.load(os.path.join(path, 'results.npz'), allow_pickle=False) as data :
            N = data['N'] if 'N' in data.files else None
            R = data['R'] if 'R' in data.files else None
            count_table = data['count_table'] if 'count_table' in data.files else None
            libsizes = data['libsizes'] if 'libsizes' in data.files else None
            adj_U = data['adj_U'] if 'adj_U' in data.files else None
            adj = data['adj'] if 'adj' in data.files else None
            N_traj = data['N_traj'] if 'N_traj' in data.files else None
            R_traj = data['R_traj'] if 'R_traj' in data.files else None
    else :
        N = None; R = None
        adj = None; adj_U = None
        count_table = None; libsizes = None
        N_traj = None; R_traj = None

    # Load parameters
    ## Load from json
    if os.path.exists(os.path.join(path, 'parameters', 'params.json')) :
        with open(os.path.join(path, 'parameters', 'params.json'), 'r') as params_file :
            if not params_file.readable() :
                raise ValueError(f"File <{os.path.join(path, 'parameters', 'params.json')}> is not readable. Please check the file path and permissions.")
            else :
                params = json.load(params_file)
    else :
        params = None

    ## Load arrays from npz
    if os.path.exists(os.path.join(path, 'parameters')) :
        if metadata['format'] is not None :
            files = os.listdir(os.path.join(path, 'parameters'))
            for file in files :
                if file.endswith('.npz') :
                    param_name = file[:-4]
                    if metadata['format'] == 'dense' or param_name not in ['C', 'D', 'E'] :
                        with np.load(os.path.join(path, 'parameters', file), allow_pickle=False) as param_data :
                            if not param_data.files :
                                raise ValueError(f"File <{os.path.join(path, 'parameters', file)}> is not a valid parameter file. Please check the file path and contents.")
                            else :
                                params[param_name] = param_data['value']
                    elif metadata['format'] == 'sparse' and param_name in ['C', 'D', 'E'] :
                        params[param_name] = sp.load_npz(os.path.join(path, 'parameters', file))
    else :
        params = None

    ## Load matrices if file is present
    if os.path.exists(os.path.join(path, 'matrices')) :
        matrices = {}
        files = os.listdir(os.path.join(path, 'matrices'))
        for file in files :
            rule_name = file[:-4]
            if metadata['format'] == 'dense' :
                with np.load(os.path.join(path, 'matrices', file), allow_pickle=False) as rule_data :
                    if not rule_data.files :
                        raise ValueError(f"File <{os.path.join(path, 'matrices', file)}> is not a valid matrices file. Please check the file path and contents.")
                    else :
                        matrices[rule_name] = rule_data['value']
            elif metadata['format'] == 'sparse' :
                matrices[rule_name] = sp.load_npz(os.path.join(path, 'matrices', file))
    else :
        matrices = None

    ## Determine dimensions
    num_samples = metadata['num_samples']
    num_taxa = metadata['num_taxa']
    num_resources = None
    
    # Obtain adjacency from matrices
    if check_adj :
        if params is not None :
            adj_from_matrices, adj_U_from_matrices, edge_list = _adj_from_matrices(model=metadata['model'],
                                                            matrices={'C': params['C'],
                                                                      'D': params['D'],
                                                                      'E': params['E']})
            if not (adj_U == adj_U_from_matrices).all() :
                pass
                #raise LoadError("The adjacency matrix loaded from file does not match the one obtained from the metabolic matrices.")
        else :
            edge_list = None    
    else :
        edge_list = None

    if exp_type == 'CrossectionalExperiment' :
        with suppress_logging() :
            exp = CrossectionalExperiment(seed=metadata['seed'],
                                            num_taxa=num_taxa,
                                            num_samples=num_samples,
                                            verbose=verbose,
                                            ensure_viability=False)
        exp.logger._cache.clear()
        exp.T = np.array(metadata['T']) if metadata['T'] is not None else None

    elif exp_type == 'LongitudinalExperiment' :
        with suppress_logging() :
            exp = LongitudinalExperiment(seed=metadata['seed'],
                                            T=metadata['T'],
                                            num_taxa=num_taxa,
                                            num_samples=num_samples,
                                            ensure_viability=False,
                                            verbose=verbose)
        exp.logger._cache.clear()
        exp.perturbe_resources_mask = metadata['perturbe_resources_mask'] if 'perturbe_resources_mask' in metadata else None
        exp.perturbe_taxa_mask = metadata['perturbe_taxa_mask'] if 'perturbe_taxa_mask' in metadata else None
        exp.perturbe_resources_params = metadata['perturbe_resources_params'] if 'perturbe_resources_params' in metadata else None
        exp.perturbe_taxa_params = metadata['perturbe_taxa_params'] if 'perturbe_taxa_params' in metadata else None
        exp.resource_pert = resource_pert
        exp.taxa_pert = taxa_pert
        exp.num_replicates = num_replicates
        
    # Overwrite random generator state
    with open(os.path.join(path, "metadata", "rng_state.json")) as f:
        state = json.load(f)
    exp._numpy_rng.bit_generator.state = state

    if metadata['map_samples_to_groups'] is not None :
        map_samples_to_groups = {int(k): v for k, v in metadata['map_samples_to_groups'].items()}
        exp.map_samples_to_groups = map_samples_to_groups
        exp.num_groups = len(metadata['map_samples_to_groups'])
    else :
        exp.num_groups = None
    exp._model = metadata['model'] if metadata['model'] is not None else None
    if params is not None :
        _, num_resources = params['C'].shape
        exp.num_resources = num_resources
        exp.params = params
        exp.dydt = _dydt
    else :
        exp.params = None
    if matrices is not None :
        _, num_resources = matrices['C'].shape
        exp.num_resources = num_resources
        exp.matrices = matrices
    exp.format = metadata['format'] if metadata['format'] is not None else None
    exp.preset = metadata['preset'] if metadata['preset'] is not None else None
    if y_current is not None :
        exp._init_state_arrays()
        exp.y_current = y_current
    else :
        exp.y_current = None
    exp.N = N
    exp.R = R
    exp.N_traj = N_traj
    exp.R_traj = R_traj
    exp.count_table = count_table
    exp.libsizes = libsizes
    exp.taxa_names = np.array(metadata['taxa_names'], dtype='U30') if metadata['taxa_names'] is not None else None
    exp.num_resources = num_resources
    exp.resources_names = np.array(metadata['resources_names'],dtype='U30') if metadata['resources_names'] is not None and num_resources is not None else None
    exp.adj_U = adj_U
    exp.adj = adj
    exp.edge_list = edge_list
    exp.t = np.array(metadata['t']) if metadata['t'] is not None else None
    exp._state = metadata['state']
    exp._params_dims = PARAMS_DIMS[exp._model] if exp._model in PARAMS_DIMS else None
    exp.save_path = path
    
    # check md5 hash
    if md5_hash != exp.md5sum() :
        console.print("[bold red]Warning:[/bold red] The md5 hash of the loaded experiment does not match the expected hash. This may indicate that the file is corrupted.", style="bold red")
        # TODO LREN examples donot match the hash need to fix it

    return exp
    
def init_metabolic_rules(E) :
    """
    Helper function to initialize a metabolic matrix using the interactive graphical interface.
    """
    S, M = E.shape
    D_bin = np.zeros((S, M, M), dtype=bool)
    flag = True
    s = 0
    while flag :
        editor = MatrixEditor(n=M, special_columns=np.where(E[s, :] > 0)[0], title=f"Matrix D for taxa S{s}", default_value=0)
        D_bin[s, :, :] = editor.show()
        if not np.all((np.sum(D_bin[s, :, :], axis=0) > 0) == (E[s, :] > 0)) :
            print(f"You set the production of a resource from one that is not consumed by taxon {s}, this is invalid. Please repeat the initalization (all the previous valid slices of D are still recorded).")
        else :
            s += 1
        if s >= S :
            flag = False

    return D_bin


class MatrixEditor :
    def __init__(self, n=None, special_columns=None, title=None,
                 default_value=0) :
        self.n = n
        self.default_value = default_value
        self.current_value = True
        self.special_columns = special_columns if special_columns is not None else []
       
        # Initialize the matrix
        self.matrix = np.full((n, n), default_value, dtype=bool)
       
        # Set up the figure and layout
        self.fig = plt.figure(figsize=(12, 12))
        self.fig.suptitle(title, fontsize=14, fontweight='bold')
       
        # Create grid layout
        gs = gridspec.GridSpec(2, 4, figure=self.fig,
                               height_ratios=[4, 0.5],
                               width_ratios=[3, 1, 1, 1],
                               hspace=0.3)  
       
        # Main matrix display
        self.ax_matrix = self.fig.add_subplot(gs[0, :3])
        self.ax_legend = self.fig.add_subplot(gs[0, 3])
       
        # Control widgets
        self.ax_clear = self.fig.add_subplot(gs[1, 0])
        self.ax_fill = self.fig.add_subplot(gs[1, 1])
        self.ax_export = self.fig.add_subplot(gs[1, 2])
       
        self.setup_widgets()
        self.update_display()
       
        # Connect click event
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
       
    def setup_widgets(self):
        """
        Set up all the control widgets
        """
        # Control buttons
        self.clear_button = Button(self.ax_clear, 'Clear All')
        self.clear_button.on_clicked(self.clear_clicked)
       
        self.fill_button = Button(self.ax_fill, 'Fill All')
        self.fill_button.on_clicked(self.fill_clicked)
       
        self.export_button = Button(self.ax_export, 'Done')
        self.export_button.on_clicked(self.export_clicked)
   
    def update_display(self):
        """
        Update the matrix visualization
        """
        self.ax_matrix.clear()
        self.ax_legend.clear()

        rgb_array = np.zeros((self.n, self.n, 3))
        for i in range(self.n) :
            for j in range(self.n) :
                if j in self.special_columns :
                    if self.matrix[i, j] :
                        rgb_array[i, j] = [1.0, 0.6, 0.0]  # Orange for selected in special columns
                    else :
                        rgb_array[i, j] = [1.0, 0.9, 0.6]  # Light yellow for unselected in special columns
                else :
                    if self.matrix[i, j] :
                        rgb_array[i, j] = [0.2, 0.4, 0.8]  # Blue for selected
                    else :
                        rgb_array[i, j] = [0.9, 0.9, 0.9]  # Light gray for unselected
       
        # Create the heatmap
        im = self.ax_matrix.imshow(rgb_array, aspect='equal', interpolation='nearest')
       
        # Add grid lines
        self.ax_matrix.set_xticks(np.arange(-0.5, self.n, 1), minor=True)
        self.ax_matrix.set_yticks(np.arange(-0.5, self.n, 1), minor=True)
        self.ax_matrix.grid(which='minor', color='white', linestyle='-', linewidth=2)
       
        # Set major ticks
        self.ax_matrix.set_xticks(np.arange(self.n), labels=[f"M{i+1}" for i in range(self.n)])
        self.ax_matrix.set_yticks(np.arange(self.n), labels=[f"M{i+1}" for i in range(self.n)])


        # Move x-axis labels to top
        self.ax_matrix.xaxis.tick_top()
        self.ax_matrix.xaxis.set_label_position('top')

        for i in range(self.n) :
            for j in range(self.n) :
                value = self.matrix[i, j]
                text = "1" if value else "0"
                text_color = 'white' if value else 'black'
                self.ax_matrix.text(j, i, text, ha='center', va='center',
                                   fontweight='bold', color=text_color, fontsize=12)
       
        # Labels and title
        self.ax_matrix.set_xlabel('Takes in')
        self.ax_matrix.set_ylabel('Produces')

        # Create custom legend
        self.create_legend()

        self.fig.canvas.draw()

    def create_legend(self):
            """Create a custom legend showing the color meanings"""
            self.ax_legend.clear()
            self.ax_legend.set_xlim(0, 1)
            self.ax_legend.set_ylim(0, 1)
            self.ax_legend.axis('off')
           
            # Legend title
            self.ax_legend.text(0.5, 0.95, 'Legend', ha='center', va='top',
                                fontsize=12, fontweight='bold')
           
            # Legend items
            legend_items = [
                (0.85, [0.9, 0.9, 0.9], 'Not selected'),
                (0.70, [0.2, 0.4, 0.8], 'Selected (not valid)'),
                (0.55, [1.0, 0.6, 0.0], 'Selected (valid)'),
                (0.40, [1.0, 0.9, 0.6], 'Not selected (valid option)'),
            ]
           
            # Draw legend items
            for y_pos, color, label in legend_items:
                # Draw color square
                rect = patches.Rectangle((0.05, y_pos - 0.04), 0.15, 0.08,
                                         facecolor=color, edgecolor='black', linewidth=1)
                self.ax_legend.add_patch(rect)
                self.ax_legend.text(0.25, y_pos, label, ha='left', va='center', fontsize=10)
           
            self.fig.canvas.draw()
   
    def on_click(self, event):
        """Handle mouse clicks on the matrix"""
        if event.inaxes != self.ax_matrix:
            return
        if event.xdata is None or event.ydata is None:
            return
       
        # Convert click coordinates to matrix indices
        col = int(round(event.xdata))
        row = int(round(event.ydata))
       
        # Check bounds
        if 0 <= row < self.n and 0 <= col < self.n:
            # Toggle logic: if current value is 0, set to current_value, otherwise set to 0
            if self.matrix[row, col] == 0 :
                self.matrix[row, col] = self.current_value
            else:
                self.matrix[row, col] = 0
           
            self.update_display()
   
    def clear_clicked(self, event):
        """Clear all matrix values"""
        self.matrix.fill(0)
        self.update_display()
   
    def fill_clicked(self, event):
        """Fill all matrix values with current value"""
        self.matrix.fill(self.current_value)
        self.update_display()
   
    def export_clicked(self, event):
        """Handle Done button click - store result and close"""
        plt.close(self.fig)
   
    def show(self) :
        """Display the interactive editor"""
        plt.show(block=True)
        return self.matrix.copy()

if __name__ == "__main__" :
    import numpy as np
    C = np.array([[0, 1, 0, 0, 1],
              [1, 0, 1, 1, 0],
              [0, 1, 0, 1, 0]], dtype=int)
    init_metabolic_rules(C=C)