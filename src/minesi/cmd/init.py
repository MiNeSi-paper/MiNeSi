import typer

from pathlib import Path
from typing import Optional

def init_cross(num_samples:int = typer.Option(..., "--num-samples", "-s", help="Number of samples to simulate."),
               num_taxa:Optional[int] = typer.Option(None, "--num-taxa", "-t", help="Number of taxa to simulate."),
               adj:Optional[Path] = typer.Option(None, "--adj", "-a", help="Path to adjacency matrix file [.tsv, .csv] (no header) defining the interactions between taxa."),
               rules:Optional[Path] = typer.Option(None, "--rules", "-r", help="Path to rules matrices file [.json] defining the MicroCR+ model."),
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

    if num_taxa is None and adj is None and rules is None :
        raise typer.BadParameter("You must provide at least one of the following options: --num-taxa, --adj, or --rules.")
    
    # Load parameters from files
    if adj is not None and adj.exists() :
        adj = pd.read_csv(adj, sep=None, index_col=False, header=None).values
    else :
        adj = None
    if rules is not None and rules.exists() :
        with open(rules, "r") as f :
            rules = json.load(f)
        for key, value in rules.items() :
            rules[key] = np.array(value)
    else :
        rules = None

    exp = CrossectionalExperiment(num_samples=num_samples, num_taxa=num_taxa, adj=adj, rules=rules,
                                  seed=seed, verbose=True, ensure_viability=ensure_viability)
    exp.save(output)

def init_long(num_samples:int = typer.Option(..., "--num-samples", "-s", help="Number of samples to simulate."),
              T:list[int] = typer.Option(..., "--timepoints", "-T", help="List of time points to simulate."),
              num_taxa:Optional[int] = typer.Option(None, "--num-taxa", "-t", help="Number of taxa to simulate."),
              adj:Optional[Path] = typer.Option(None, "--adj", "-a", help="Adjacency matrix defining the interactions between taxa."),
              rules:Optional[Path] = typer.Option(None, "--rules", "-r", help="Rules matrices defining the MicroCR+ model."),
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
    
    if num_taxa is None and adj is None and rules is None :
        raise typer.BadParameter("You must provide at least one of the following options: --num-taxa, --adj, or --rules.")
    if adj.exists() :
        adj = pd.read_csv(adj, sep=None, index_col=False, header=None).values
    else :
        adj = None
    if rules.exists() :
        with open(rules, "r") as f :
            rules = json.load(f)
        for key, value in rules.items() :
            rules[key] = np.array(value)
    else :
        rules = None
    exp = LongitudinalExperiment(num_samples=num_samples, T=T, num_taxa=num_taxa, adj=adj, rules=rules,
                                 seed=seed, verbose=True, ensure_viability=ensure_viability)
    exp.save(output)
