import typer

from pathlib import Path
from typing import Optional

def network(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
            topology:str = typer.Option('ER', "--topology", "-t", help="Type of network topology to generate (e.g., ER, SF, etc.)."),
            topology_params:Optional[str] = typer.Option("p:0.1", "--topology-params", "-p", help="Comma separated list of key value pairs, separated by colon (e.g. p:0.1)."),
            competition_ratio:float = typer.Option(0.1, "--competition-ratio", "-c", help="Ratio of competitive interactions in the network."),
            toxic_ratio:float = typer.Option(0.1, "--toxic-ratio", "-x", help="Ratio of toxic interactions in the network."),
            communities:str = typer.Option('greedy', "--communities", "-m", help="Method for community detection (e.g., greedy, louvain, etc.)."),
            output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Generate interaction network for a given experiment.
    """
    from ..core import Experiment
    from ..usertools import _load_no_pgr

    exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)
    # Parse dict parameters
    topology_params = dict(param.split(":") for param in topology_params.split(",")) if topology_params else None
    
    exp.generate_network(topology=topology, topology_params=topology_params,
                         competition_ratio=competition_ratio, toxic_ratio=toxic_ratio, communities=communities)
    exp.save(str(output) if output else str(exp_path), overwrite=True)