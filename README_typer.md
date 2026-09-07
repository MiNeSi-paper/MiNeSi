# `mns`

A command-line interface for running MiNeSi experiments.

**Usage**:

```console
$ mns [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `sim`: Commands for initializing and running...
* `plt`: Commands for generating plots and...

## `mns sim`

Commands for initializing and running simulations.

**Usage**:

```console
$ mns sim [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `init-cross`: Initialize a crossectional experiment with...
* `init-long`: Initialize a longitudinal experiment with...
* `network`: Generate interaction network for a given...
* `matrices`: Generate model matrices for a given experiment.
* `dynamics`: Make dynamics for a given experiment.
* `colonize`: Initialize samples for a given experiment.
* `pert-resources`: Perturb resources in a given experiment.
* `pert-taxa`: Perturb taxa in a given experiment.
* `set-pert`: Set perturbations for both resources and...
* `run`: Run simulations for a given experiment.
* `run-gpu`: Run simulations on GPU for a given...
* `seq`: Simulate sequencing for a given experiment.

### `mns sim init-cross`

Initialize a crossectional experiment with the given parameters.

**Usage**:

```console
$ mns sim init-cross [OPTIONS]
```

**Options**:

* `-s, --num-samples INTEGER`: Number of samples to simulate.  [required]
* `-t, --num-taxa INTEGER`: Number of taxa to simulate.
* `-a, --adj PATH`: Path to adjacency matrix file [.tsv, .csv] (no header) defining the interactions between taxa.
* `-m, --matrices PATH`: Path to model matrices file [.json] defining the MicroCR+ model.
* `-d, --seed INTEGER`: Random seed for reproducibility.  [default: 42]
* `-e, --ensure-viability`: Whether to ensure that the initialized community is viable.
* `-o, --output TEXT`: Path to save the initialized experiment.  [required]
* `--help`: Show this message and exit.

### `mns sim init-long`

Initialize a longitudinal experiment with the given parameters.

**Usage**:

```console
$ mns sim init-long [OPTIONS]
```

**Options**:

* `-s, --num-samples INTEGER`: Number of samples to simulate.  [required]
* `-T, --timepoints INTEGER`: List of time points to simulate.  [required]
* `-t, --num-taxa INTEGER`: Number of taxa to simulate.
* `-a, --adj PATH`: Adjacency matrix defining the interactions between taxa.
* `-m, --matrices PATH`: Path to model matrices file [.json] defining the MicroCR+ model.
* `-d, --seed INTEGER`: Random seed for reproducibility.  [default: 42]
* `-e, --ensure-viability`: Whether to ensure that the initialized community is viable.
* `-o, --output TEXT`: Path to save the initialized experiment.  [required]
* `--help`: Show this message and exit.

### `mns sim network`

Generate interaction network for a given experiment.

**Usage**:

```console
$ mns sim network [OPTIONS] EXP_PATH
```

**Arguments**:

* `EXP_PATH`: Path to the experiment folder.  [required]

**Options**:

* `-t, --topology TEXT`: Type of network topology to generate (e.g., ER, SF, etc.).  [default: ER]
* `-p, --topology-params TEXT`: Comma separated list of key value pairs, separated by colon (e.g. p:1).
* `-c, --competition-ratio FLOAT`: Ratio of competitive interactions in the network.  [default: 0.1]
* `-x, --toxic-ratio FLOAT`: Ratio of toxic interactions in the network.  [default: 0.1]
* `-m, --communities TEXT`: Method for community detection (e.g., greedy, louvain, etc.).  [default: greedy]
* `-o, --output PATH`: Path to save the generated interaction network.  [default: (input experiment path)]
* `--help`: Show this message and exit.

### `mns sim matrices`

Generate model matrices for a given experiment.

**Usage**:

```console
$ mns sim matrices [OPTIONS] EXP_PATH
```

**Arguments**:

* `EXP_PATH`: Path to the experiment folder.  [required]

**Options**:

* `-m, --motifs`: Whether to use motifs detection when generating model matrices.
* `-f, --format TEXT`: Format of the generated matrices (e.g., rule-based, interaction-matrix, etc.).  [default: auto]
* `--motifs-params TEXT`: Comma separated list of key value pairs, separated by colon (e.g. p:1).
* `--energy-resource-method TEXT`: Method to calculate resources energy content.
* `--energy-resource-params TEXT`: Comma separated list of key value pairs, separated by colon (e.g. p:1).
* `--energy-taxa-method TEXT`: Method to calculate taxa energy extraction efficency.
* `--energy-taxa-params TEXT`: Comma separated list of key value pairs, separated by colon (e.g. p:1).
* `--consumer-method TEXT`: Method to determine consumer preferences.
* `--consumer-method-params TEXT`: Comma separated list of key value pairs, separated by colon (e.g. p:1).
* `--metabolic-method TEXT`: Method to determine metabolic byproducts.
* `--metabolic-method-params TEXT`: Comma separated list of key value pairs, separated by colon (e.g. p:1).
* `-o, --output PATH`: Path to save the generated interaction network.  [default: (input experiment path)]
* `--help`: Show this message and exit.

### `mns sim dynamics`

Make dynamics for a given experiment.

**Usage**:

```console
$ mns sim dynamics [OPTIONS] EXP_PATH
```

**Arguments**:

* `EXP_PATH`: Path to the experiment folder.  [required]

**Options**:

* `-p, --params TEXT`: Comma separated list of key value pairs, separated by colon (e.g. p:1), describing the MicroCRM+ model parameters
* `-o, --output PATH`: Path to save the generated interaction network.  [default: (input experiment path)]
* `--help`: Show this message and exit.

### `mns sim colonize`

Initialize samples for a given experiment.

**Usage**:

```console
$ mns sim colonize [OPTIONS] EXP_PATH
```

**Arguments**:

* `EXP_PATH`: Path to the experiment folder.  [required]

**Options**:

* `-c, --colonization-method TEXT`: Method to initialize samples (e.g., stochastic).  [default: stochastic]
* `-s, --species-per-sample INTEGER`: Number of species to include in each sample (only used for stochastic colonization).  [default: 10]
* `-f, --force-no-fill`: Whether to force no fill of absent taxa ().
* `-p, --preset TEXT`: Preset to use to draw initial taxa abundance values (e.g., R1).  [default: R1]
* `--taxa-intensity-method TEXT`: Method to determine taxa intensities (e.g. random).  [default: random]
* `--R0 FLOAT`: [default: 1]
* `--initial-abundances PATH`
* `--initial-concentrations PATH`
* `-o, --output PATH`: Path to save the generated interaction network.  [default: (input experiment path)]
* `--help`: Show this message and exit.

### `mns sim pert-resources`

Perturb resources in a given experiment.

**Usage**:

```console
$ mns sim pert-resources [OPTIONS] EXP_PATH
```

**Arguments**:

* `EXP_PATH`: Path to the experiment folder.  [required]

**Options**:

* `-g, --num-groups INTEGER`: Number of groups to divide resources into for perturbation.
* `-p, --perturbations PATH`: Path to perturbation file [.tsv, .csv] (no header) containing the perturbation coefficients for each resource and group.
* `-s, --select-method TEXT`: Method to select resources for perturbation (e.g., random, top, bottom, etc.).  [default: random]
* `--select-method-params TEXT`: Comma separated list of key value pairs, separated by colon (e.g. p:1), describing parameters for the selection method.
* `-m, --strength-method TEXT`: Method to determine perturbation strength (e.g., constant, proportional, etc.).  [default: constant]
* `--strength-method-params TEXT`: Comma separated list of key value pairs, separated by colon (e.g. p:1), describing parameters for the strength method.
* `--map-samples-to-groups TEXT`: Semicolon separated list of sample ids for each group (e.g., 0,1;2,3). If not provided, samples will be randomly assigned to groups.
* `-o, --output PATH`: Path to save the generated interaction network.  [default: (input experiment path)]
* `--help`: Show this message and exit.

### `mns sim pert-taxa`

Perturb taxa in a given experiment.

**Usage**:

```console
$ mns sim pert-taxa [OPTIONS] EXP_PATH
```

**Arguments**:

* `EXP_PATH`: Path to the experiment folder.  [required]

**Options**:

* `-g, --num-groups INTEGER`: Number of groups to divide taxa into for perturbation.
* `-p, --perturbations PATH`: Path to perturbation file [.tsv, .csv] (no header) containing the perturbation coefficients for each taxa and group.
* `-s, --select-method TEXT`: Method to select taxa for perturbation (e.g., random, top, bottom, etc.).  [default: random]
* `--select-method-params TEXT`: Comma separated list of key value pairs, separated by colon (e.g. p:1), describing parameters for the selection method.
* `-m, --strength-method TEXT`: Method to determine perturbation strength (e.g., constant, proportional, etc.).  [default: constant]
* `--strength-method-params TEXT`: Comma separated list of key value pairs, separated by colon (e.g. p:1), describing parameters for the strength method.
* `--map-samples-to-groups TEXT`: Semicolon separated list of sample ids for each group (e.g., 0,1;2,3). If not provided, samples will be randomly assigned to groups.
* `-o, --output PATH`: Path to save the generated interaction network.  [default: (input experiment path)]
* `--help`: Show this message and exit.

### `mns sim set-pert`

Set perturbations for both resources and taxa in a given experiment.

**Usage**:

```console
$ mns sim set-pert [OPTIONS] EXP_PATH
```

**Arguments**:

* `EXP_PATH`: Path to the experiment folder.  [required]

**Options**:

* `-g, --num-groups INTEGER`: Number of groups to divide taxa into for perturbation.
* `--perturb-resources`: Whether to perturb resources.
* `--perturb-taxa`: Whether to perturb taxa.
* `--resources-pert PATH`: Path to perturbation file [.tsv, .csv] (no header) containing the perturbation coefficients for each resource and group.
* `--pert-resources-params TEXT`: Comma separated list of key value pairs, separated by colon (e.g. p:1), describing parameters for resources perturbation.
* `--taxa-pert PATH`: Path to perturbation file [.tsv, .csv] (no header) containing the perturbation coefficients for each taxa and group.
* `--pert-taxa-params TEXT`: Comma separated list of key value pairs, separated by colon (e.g. p:1), describing parameters for taxa perturbation.
* `--map-samples-to-groups TEXT`: Semicolon separated list of sample ids for each group (e.g., 0,1;2,3). If not provided, samples will be randomly assigned to groups.
* `-o, --output PATH`: Path to save the generated interaction network.  [default: (input experiment path)]
* `--help`: Show this message and exit.

### `mns sim run`

Run simulations for a given experiment.

**Usage**:

```console
$ mns sim run [OPTIONS] EXP_PATH
```

**Arguments**:

* `EXP_PATH`: Path to the experiment folder.  [required]

**Options**:

* `-p, --parallel`: Whether to run simulations in parallel.
* `-n, --n-cores INTEGER`: Number of cores to use for parallel simulations.  [default: 1]
* `-f, --function TEXT`: Function used to solve ODE problem.  [default: solve_ivp]
* `-s, --solver TEXT`: Solver to solve ODE problem.  [default: BDF]
* `-o, --output PATH`: Path to save the generated interaction network.  [default: (input experiment path)]
* `--help`: Show this message and exit.

### `mns sim run-gpu`

Run simulations on GPU for a given experiment.

**Usage**:

```console
$ mns sim run-gpu [OPTIONS] EXP_PATH
```

**Arguments**:

* `EXP_PATH`: Path to the experiment folder.  [required]

**Options**:

* `-m, --method TEXT`: Method to run simulations on GPU (e.g., scipy).  [default: scipy]
* `-s, --solver TEXT`: Solver to solve ODE problem.  [default: BDF]
* `-c, --compress`: Whether to compress the state vector, removing absent features for each sample (this can considerably speed up computation).
* `-o, --output PATH`: Path to save the generated interaction network.  [default: (input experiment path)]
* `--help`: Show this message and exit.

### `mns sim seq`

Simulate sequencing for a given experiment.

**Usage**:

```console
$ mns sim seq [OPTIONS] EXP_PATH
```

**Arguments**:

* `EXP_PATH`: Path to the experiment folder.  [required]

**Options**:

* `-l, --libsize-method TEXT`: Method to calculate library size for sequencing simulation (e.g., interpolate).  [default: interpolate]
* `-s, --libsize-scale-factor FLOAT`: Scale factor to apply to the calculated library sizes (this can be used to change the scale of the library sizes).  [default: 1]
* `-r, --rescale-method TEXT`: Method to rescale abundances before simulating sequencing (e.g., none, total-sum, etc.).  [default: copy_number]
* `--rescale-params TEXT`: Comma separated list of key value pairs, separated by colon (e.g. p:1), describing the parameters for the rescaling method.
* `-c, --check-rows`: Whether to check for rows (taxa) with all zero after sequencing (this can be useful to avoid empty rows).
* `-p, --pseudocount INTEGER`: Pseudocount to add to if a taxon has all zeros after sequencing (the pseudocount is added to a random samples where the taxon was present before sequencing).  [default: 1]
* `-o, --output PATH`: Path to save the generated interaction network.  [default: (input experiment path)]
* `--help`: Show this message and exit.

## `mns plt`

Commands for generating plots and visualizations.

**Usage**:

```console
$ mns plt [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.
