import typer

from pathlib import Path
from typing import Optional

def colonize(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
             colonization_method:str = typer.Option('stochastic', "--colonization-method", "-c", help="Method to initialize samples (e.g., stochastic)."),
             species_per_sample:int = typer.Option(10, "--species-per-sample", "-s", help="Number of species to include in each sample (only used for stochastic colonization)."),
             force_no_fill:bool = typer.Option(False, "--force-no-fill", "-f", help="Whether to force no fill of absent taxa ()."),
             preset:Optional[str] = typer.Option("R1", "--preset", "-p", help="Preset to use to draw initial taxa abundance values (e.g., R1)."),
             taxa_intensity_method:str = typer.Option('random', "--taxa-intensity-method", help="Method to determine taxa intensities (e.g. random)."),
             R0:float = typer.Option(1, "--R0", help=""),
             initial_abundances:Optional[Path] = typer.Option(None, "--initial-abundances", help=""),
             initial_concentrations:Optional[Path] = typer.Option(None, "--initial-concentrations", help=""),
             output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Initialize samples for a given experiment.
    """
    from ..core import Experiment
    from ..usertools import _load_no_pgr
    import pandas as pd

    exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)

    # Load parameters from files
    if initial_abundances is not None and initial_abundances.exists() :
        initial_abundances = pd.read_csv(initial_abundances, sep=None, index_col=False, header=None).values
    else :
        initial_abundances = None
    if initial_concentrations is not None and initial_concentrations.exists() :
        initial_concentrations = pd.read_csv(initial_concentrations, sep=None, index_col=False, header=None).values
    else :
        initial_concentrations = None

    exp.initialize_samples(colonization_method=colonization_method, species_per_sample=species_per_sample,
                           force_no_fill=force_no_fill, preset=preset,
                           taxa_intensity_method=taxa_intensity_method, R0=R0, 
                           initial_abundances=initial_abundances, initial_concentrations=initial_concentrations)
    exp.save(str(output) if output else str(exp_path), overwrite=True)