import typer

from pathlib import Path
from typing import Optional

def init_cross(num_samples:int = typer.Option(..., "--num-samples", "-s", help="Number of samples to simulate."),
               num_taxa:Optional[int] = typer.Option(None, "--num-taxa", "-t", help="Number of taxa to simulate."),
               adj:Optional[Path] = typer.Option(None, "--adj", "-a", help="Path to adjacency matrix file [.tsv, .csv] (no header) defining the interactions between taxa."),
               matrices:Optional[Path] = typer.Option(None, "--matrices", "-m", help="Path to matrices matrices file [.json] defining the MicroCR+ model."),
               seed:Optional[int] = typer.Option(42, "--seed", "-d", help="Random seed for reproducibility."),
               ensure_viability:Optional[bool] = typer.Option(False, "--ensure-viability", "-e", help="Whether to ensure that the initialized community is viable."),
               output:str = typer.Option(..., "--output", "-o", help="Path to save the initialized experiment.")
    ) -> None :
    """
    Initialize a crossectional experiment with the given parameters.
    """
    from ..core import CrossectionalExperiment, LongitudinalExperiment
    import json
    import pandas as pd
    import numpy as np

    if num_taxa is None and adj is None and matrices is None :
        raise typer.BadParameter("You must provide at least one of the following options: --num-taxa, --adj, or --matrices.")
    
    # Load parameters from files
    if adj is not None and adj.exists() :
        adj = pd.read_csv(adj, sep=None, index_col=False, header=None).values
    else :
        adj = None
    if matrices is not None and matrices.exists() :
        with open(matrices, "r") as f :
            matrices = json.load(f)
        for key, value in matrices.items() :
            matrices[key] = np.array(value)
    else :
        matrices = None

    exp = CrossectionalExperiment(num_samples=num_samples, num_taxa=num_taxa, adj=adj, matrices=matrices,
                                  seed=seed, verbose=True, ensure_viability=ensure_viability)
    exp.save(output)

def init_long(num_samples:int = typer.Option(..., "--num-samples", "-s", help="Number of samples to simulate."),
              T:list[int] = typer.Option(..., "--timepoints", "-T", help="List of time points to simulate."),
              num_taxa:Optional[int] = typer.Option(None, "--num-taxa", "-t", help="Number of taxa to simulate."),
              adj:Optional[Path] = typer.Option(None, "--adj", "-a", help="Adjacency matrix defining the interactions between taxa."),
              matrices:Optional[Path] = typer.Option(None, "--matrices", "-m", help="Path to matrices matrices file [.json] defining the MicroCR+ model."),
              seed:Optional[int] = typer.Option(42, "--seed", "-d", help="Random seed for reproducibility."),
              ensure_viability:Optional[bool] = typer.Option(False, "--ensure-viability", "-e", help="Whether to ensure that the initialized community is viable."),
              output:str = typer.Option(..., "--output", "-o", help="Path to save the initialized experiment.")
    ) -> None :
    """
    Initialize a longitudinal experiment with the given parameters.
    """
    from ..core import CrossectionalExperiment, LongitudinalExperiment
    import json
    import pandas as pd
    import numpy as np
    
    if num_taxa is None and adj is None and matrices is None :
        raise typer.BadParameter("You must provide at least one of the following options: --num-taxa, --adj, or --matrices.")
    if adj.exists() :
        adj = pd.read_csv(adj, sep=None, index_col=False, header=None).values
    else :
        adj = None
    if matrices.exists() :
        with open(matrices, "r") as f :
            matrices = json.load(f)
        for key, value in matrices.items() :
            matrices[key] = np.array(value)
    else :
        matrices = None
    exp = LongitudinalExperiment(num_samples=num_samples, T=T, num_taxa=num_taxa, adj=adj, matrices=matrices,
                                 seed=seed, verbose=True, ensure_viability=ensure_viability)
    exp.save(output)
