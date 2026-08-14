import typer

from pathlib import Path
from typing import Optional

def seq(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
        sampling_times:Optional[list[float]] = typer.Option(None, "--sampling-times", "-t", help="List of sampling times (e.g. 10 20 30)."),
        libsize_method:str = typer.Option('interpolate', "--libsize-method", "-l", help="Method to calculate library size for sequencing simulation (e.g., interpolate)."),
        libsize_scale_factor:float = typer.Option(1, "--libsize-scale-factor", "-s", help="Scale factor to apply to the calculated library sizes (this can be used to change the scale of the library sizes)."),
        rescale_method:str = typer.Option('copy_number', "--rescale-method", "-r", help="Method to rescale abundances before simulating sequencing (e.g., none, total-sum, etc.)."),
        rescale_params:Optional[str] = typer.Option(None, "--rescale-params", help="Comma separated list of key value pairs, separated by colon (e.g. p:1), describing the parameters for the rescaling method."),
        check_rows:bool = typer.Option(False, "--check-rows", "-c", help="Whether to check for rows (taxa) with all zero after sequencing (this can be useful to avoid empty rows)."),
        pseudocount:int = typer.Option(1, "--pseudocount", "-p", help="Pseudocount to add to if a taxon has all zeros after sequencing (the pseudocount is added to a random samples where the taxon was present before sequencing)."),
        output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Simulate sequencing for a given experiment.
    """
    from ..core import Experiment
    from ..usertools import _load_no_pgr

    exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)

    # Parse parameters
    rescale_params = dict(param.split(':') for param in rescale_params.split(',')) if rescale_params is not None else {'db_name':'rrnDB.tsv'}
    
    exp.generate_count_table(sampling_times=sampling_times,
                             libsize_method=libsize_method, libsize_scale_factor=libsize_scale_factor,
                             rescale_method=rescale_method, rescale_method_params=rescale_params,
                             check_rows=check_rows, pseudocount=pseudocount)
    exp.save(str(output) if output else str(exp_path), overwrite=True)