import typer

from pathlib import Path
from typing import Optional

def warmup(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
           parallel:bool = typer.Option(False, "--parallel", "-p", help="Whether to run simulations in parallel."),
           n_cores:int = typer.Option(1, "--n-cores", "-n", help="Number of cores to use for parallel simulations."),
           function:str = typer.Option('solve_ivp', "--function", "-f", help="Function used to solve ODE problem."),
           solver:str = typer.Option('BDF', "--solver", "-s", help="Solver to solve ODE problem."),
           output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Warmup the experiment by running a short simulation to let the communities stabilize before perturbations.
    """
    from ..core import Experiment
    from ..usertools import load
    
    exp = load(exp_path, verbose=True, check_adj=False)
    exp.warmup(parallel=parallel, n_cores=n_cores,
               function=function, solver=solver)
    exp.save(str(output) if output else str(exp_path), overwrite=True)

def run(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
        parallel:bool = typer.Option(False, "--parallel", "-p", help="Whether to run simulations in parallel."),
        n_cores:int = typer.Option(1, "--n-cores", "-n", help="Number of cores to use for parallel simulations."),
        function:str = typer.Option('solve_ivp', "--function", "-f", help="Function used to solve ODE problem."),
        solver:str = typer.Option('BDF', "--solver", "-s", help="Solver to solve ODE problem."),
        output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Run simulations for a given experiment.
    """
    from ..core import Experiment
    from ..usertools import _load_no_pgr
    
    exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)
    exp.run(parallel=parallel, n_cores=n_cores, 
            function=function, solver=solver)
    exp.save(str(output) if output else str(exp_path), overwrite=True)

def run_gpu(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
            method:str = typer.Option('cupy', "--method", "-m", help="Method to run simulations on GPU (e.g., cupy)."),
            solver:str = typer.Option('BDF', "--solver", "-s", help="Solver to solve ODE problem."),
            compress:bool = typer.Option(False, "--compress", "-c", help="Whether to compress the state vector, removing absent features for each sample (this can considerably speed up computation)."),
            output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Run simulations on GPU for a given experiment.
    """
    from ..core import Experiment
    from ..usertools import _load_no_pgr
    
    exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)
    exp.run_gpu(method=method, solver=solver, compress=compress)
    exp.save(str(output) if output else str(exp_path), overwrite=True)
