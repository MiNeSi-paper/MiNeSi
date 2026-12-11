# MiNeSi — microbial interaction networks and simulation toolkit

MiNeSi (Microbial Network to Simulation) is a Python toolkit for generating bacterial interaction networks, simulating consumer–resource dynamics, producing sequencing-like count tables, and visualizing/analysing results. The codebase includes simulation engines, helper utilities, plotting routines, example datasets, and CLI helpers used for the experiments in the associated manuscript.

## Contents

* [Highlights](#highlights)
* [Setup](#setup)
* [Package overview](#package-overview)
* [Getting started](#getting-started)
* [Using the package](#using-the-package)
* [Output format](#output-format)
* [License](#license)

## Highlights

The notebooks containing the code to reproduce the case studies presented in the paper.

- [Modelling the rock-paper-scissors interaction](examples/Rock%20Paper%20Scissors%20(Kerr%20et%20al).ipynb)
- [Simulating the cooperator-cheater dynamics](examples/Cooperator%20Cheater%20(Gore%20et.%20al.).ipynb)
- [Advantageous Interactions](examples/Advantageous%20Interactions%20(Stone&Roberts).ipynb)
- [Faecal Microbiota Transplant simulation](examples/Faecal%20Microbial%20Transplant%20-%20FMT.ipynb)
- [In-silico analysis of the advantage of living in a community](examples/Invasion%20resistance.ipynb)
- [Testing the impact of topology of interactions in microbial communities](examples/Topology%20of%20interactions%20effect.ipynb)
- [Sequencing count data simulation](examples/Sequencing%20count%20data%20simulation.ipynb)

## Setup

1. Clone the repository: `git clone https://github.com/MiNeSi-paper/MiNeSi.git`
2. Install pacakge

```bash
cd MiNeSi
pip install .
```

3. Run your first MiNeSi simulation from command line

```bash
mns sim full -t cross -c first-run.yml -o first-minesi-sim
```

## Package overview

```bash
.
├── minesi
│    │   ├── _backend.py
│    ├── cmd
│    │   ├── cli.py
│    │   ├── colonize.py
│    │   ├── dynamics.py
│    │   ├── init.py
│    │   ├── network.py
│    │   ├── pert.py
│    │   ├── plot.py
│    │   ├── matrices.py
│    │   ├── run.py
│    │   └── seq.py
│    ├── _config.py
│    ├── core.py
│    ├── __init__.py
│    ├── _methods
│    │   ├── _analysis.py
│    │   ├── _dynamics.py
│    │   ├── __init__.py
│    │   ├── _init_samples.py
│    │   ├── _network_generation.py
│    │   ├── _perturbations.py
│    │   ├── _root.py
│    │   ├── _matrices.py
│    │   ├── _sequencing.py
│    │   ├── _simulation.py
│    │   ├── _solver.py
│    │   └── _utils.py
│    ├── plotting
│    │   ├── abundance_curves.py
│    │   ├── _basics.py
│    │   ├── compositions.py
│    │   ├── diversity.py
│    │   ├── general.py
│    │   ├── heatmaps.py
│    │   ├── histograms.py
│    │   ├── __init__.py
│    │   ├── network.py
│    │   ├── rates.py
│    │   ├── taxon.py
│    │   └── trajectories.py
│    ├── _resources
│    │   ├── AnimalGut.csv
│    │   ├── HMP-R3.csv
│    │   ├── HMP-R4.csv
│    │   ├── __init__.py
│    │   ├── minesi_style.mplstyle
│    │   ├── R1.csv
│    │   ├── rrnDB.tsv
│    │   ├── Soil.csv
│    │   └── tooth.csv
│    ├── userfunctions.py
│    ├── usertools.py
│    └── _utils
│        ├── _custom.py
│        ├── _formatter.py
│        ├── __init__.py
│        ├── _loader.py
│        ├── _logger.py
│        ├── _saving.py
│        └── _validation.py
├── LICENSE
├── README.md
└── pyproject.toml
```

## Getting started

### Run in Docker container (suggested)

In order to run MiNeSi in provided [container](https://github.com/MiNeSi-paper/MiNeSi/pkgs/container/minesi), you can follow these steps:

1. Make sure you have installed **Docker V26+** - [Download & Install Docker](https://docs.docker.com/get-docker/) on your machine
2. Fetch docker image from GitHub container registry

```bash
docker pull ghcr.io/minesi-paper/minesi:latest
```

3. Run hthe container image

```bash
docker run [flags] ghcr.io/minesi-paper/minesi:latest <your-command>
```

4. If you want you can build the container from scratch using the Dockerfile(s) present in the repository

```bash
docker build -t minesi:latest .
docker build -f Dockerfile.gpu -t minesi:gpu .
```
> NOTE: Dockerfile.gpu requires the installation of CUDA libraries in the container and requires arround ~20GB of disk space.

### Run in a Python environment

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

2. Install MiNeSi from the repository root:

```bash
pip install .
```

3. Run a simulation with the CLI:

```bash
mns sim full -t cross -c first-run.yml -o first-minesi-sim
```

You can also use MiNeSi from Python:

```python
import minesi as mns

exp = mns.load("first-minesi-sim")
print(exp.count_table)
```



## Using the package

- Python API: import `minesi` modules from your scripts or notebooks. Core modules live under `src/minesi/` (for example: `minesi.core`, `minesi.plt`).
- Command-line helpers: look in `src/minesi/cmd/` for CLI entry scripts used in analyses.
- Tutorials and example runs: inspect `examples/` and `Tutorial.ipynb` for runnable examples that reproduce figures.

### Python API

#### `CrossectionalExperiment`

**Methods**:

- `init(num_samples:int, num_taxa:int=None, adj:np.ndarray|nx.DiGraph=None, matrices:dict[Any]=None, seed:int=None)`: create object
- `generate_network(topology:str='ER', topology_params:dict=None, competition_ratio:float=0.1, toxic_ratio:float=0.1)`: generate interaction network
- `generate_matrices(motifs:bool=True, format:str='auto')`: converts interaction network into MiCRM+ model matrices
- `make_dynamics(params:dict=None)`: setup the MiCRM+ model
- `initialize_samples(colonization_method:str="stochastic", species_per_sample:int|float=.5)`: initialises samples
- `warmup(parallel:bool=False, n_cores:int|str='all')`: simulate untill steady state
- `perturbe_resources(num_groups:int=None)`: create resource perturbations
- `run(parallel:bool=False, n_cores:int|str='all')`: run simulation in CPU
- `run_gpu()`: run simulation in CPU
- `generate_count_table(sampling_times:tuple|list=None)`: simulate sequencing and generate count table
- `save(path:str=None)`: save object to folder
- `md5sum()`: compute the MD5 hash of the object

**Attributes**

- `exp.params`: dictionary with MiCRM+ model parameters
- `exp.N`: taxa abundance table
- `exp.R`: resources concentration table
- `exp.count_table`: count table after sequencing simulation
- `exp.adj`: adjacency matrix of the directed interaction network
- `exp.adj_U`: adjacency matrix of the undirected interaction network

#### `LongitudinalExperiment`

**Methods**:

- `init(num_samples:int, T:list, num_taxa:int=None, adj:np.ndarray|nx.DiGraph=None, matrices:dict[Any]=None, seed:int=None)`: create object
- `generate_network(topology:str='ER', topology_params:dict=None, competition_ratio:float=0.1, toxic_ratio:float=0.1)`: generate interaction network
- `generate_matrices(motifs:bool=True, format:str='auto')`: converts interaction network into MiCRM+ model matrices
- `make_dynamics(params:dict=None)`: setup the MiCRM+ model
- `initialize_samples(colonization_method:str="stochastic", species_per_sample:int|float=.5)`: initialises samples
- `warmup(parallel:bool=False, n_cores:int|str='all')`: simulate untill steady state
- `set_perturbations(num_groups:int=None, map_samples_to_groups:dict=None)`: set up perturbations
- `run(parallel:bool=False, n_cores:int|str='all')`: run simulation in CPU
- `run_gpu()`: run simulation in CPU
- `generate_count_table(sampling_times:tuple|list=None)`: simulate sequencing and generate count table
- `save(path:str=None)`: save object to folder
- `md5sum()`: compute the MD5 hash of the object

**Attributes**

- `exp.params`: dictionary with MiCRM+ model parameters
- `exp.N`: taxa abundance table
- `exp.R`: resources concentration table
- `exp.count_table`: count table after sequencing simulation
- `exp.adj`: adjacency matrix of the directed interaction network
- `exp.adj_U`: adjacency matrix of the undirected interaction network

### CLI interface

See this [document](README_typer.md) for a look at the Command Line Interface of MiNeSi powered by [typer](https://typer.tiangolo.com/).

## Output format

MiNesi saves simulation results in a folder with a custom structure containing both human readble text file (generally containing metadata) and non-human readable binary files (containing the simualtion results and large model matrices). For this reason we advise the use of the MiNeSi loader `minesi.load()` to access the simiulation data in Python and then access the data as attributes of the created `Experiment` object

```python
import minesi as mns
import pandas as pd

exp = mns.load('path/to/folder')        # Creates an Experiment object from the folder

count_table = exp.count_table           # You can then access the simulation data as attributes of the loaded object
df = pd.DataFrame(count_table)
df.to_csv('path/to/csv/file')           # You can use popular python packages to then save the simulation data to the format of you choosing
```

## License

This project is released under the GNU GPLv3. See the `LICENSE` file for details.
