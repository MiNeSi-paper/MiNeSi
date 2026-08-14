import typer

from pathlib import Path
from typing import Optional

def dynamics(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
             params:Optional[str] = typer.Option(None, "--params", "-p", help="Comma separated list of key value pairs, separated by colon (e.g. p:1), describing the MicroCRM+ model parameters"),
             output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Make dynamics for a given experiment.
    """
    from ..core import Experiment
    from ..usertools import _load_no_pgr

    exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)
    
    # Parse dict parameters
    params = dict(param.split(":") for param in params.split(",")) if params else None
    
    exp.make_dynamics(params=params)
    exp.save(str(output) if output else str(exp_path), overwrite=True)