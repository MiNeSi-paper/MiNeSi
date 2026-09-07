import typer

from pathlib import Path
from typing import Optional

def matrices(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
             motifs:bool = typer.Option(False, "--motifs", "-m", help="Whether to use motifs detection when generating model matrices."),
             format:str = typer.Option('auto', "--format", "-f", help="Format of the generated matrices (e.g., rule-based, interaction-matrix, etc.)."),
             motifs_params:Optional[str] = typer.Option(None, "--motifs-params", help="Comma separated list of key value pairs, separated by colon (e.g. p:1)."),
             energy_resource_method:str = typer.Option("constant", "--energy-resource-method", help="Method to calculate resources energy content."),
             energy_resource_params:Optional[str] = typer.Option(None, "--energy-resource-params", help="Comma separated list of key value pairs, separated by colon (e.g. p:1)."),
             energy_taxa_method:str = typer.Option(None, "--energy-taxa-method", help="Method to calculate taxa energy extraction efficency."),
             energy_taxa_params:Optional[str] = typer.Option(None, "--energy-taxa-params", help="Comma separated list of key value pairs, separated by colon (e.g. p:1)."),
             consumer_method:str = typer.Option("binary", "--consumer-method", help="Method to determine consumer preferences."),
             consumer_params:Optional[str] = typer.Option(None, "--consumer-method-params", help="Comma separated list of key value pairs, separated by colon (e.g. p:1)."),
             metabolic_method:str = typer.Option("uniform", "--metabolic-method", help="Method to determine metabolic byproducts."),
             metabolic_params:Optional[str] = typer.Option(None, "--metabolic-method-params", help="Comma separated list of key value pairs, separated by colon (e.g. p:1)."),
             output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Generate model matrices for a given experiment.
    """
    from ..core import Experiment
    from ..usertools import _load_no_pgr

    exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)
    
    # Parse dict parameters
    motifs_params = dict(param.split(":") for param in motifs_params.split(",")) if motifs_params else {'cliques_method':'degeneracy'}    
    energy_resource_params = dict(param.split(":") for param in energy_resource_params.split(","))  if energy_resource_params else {'value' : 1.}
    energy_taxa_params = dict(param.split(":") for param in energy_taxa_params.split(","))  if energy_taxa_params else {}
    consumer_params = dict(param.split(":") for param in consumer_params.split(","))  if consumer_params else {}
    metabolic_params = dict(param.split(":") for param in metabolic_params.split(","))  if metabolic_params else {}   
    
    exp.generate_matrices(motifs=motifs, format=format, motifs_params=motifs_params,
                          energy_resource_method=energy_resource_method, energy_resource_params=energy_resource_params,
                          energy_taxa_method=energy_taxa_method, energy_taxa_method_params=energy_taxa_params,
                          consumer_method=consumer_method, consumer_method_params=consumer_params,
                          metabolic_method=metabolic_method, metabolic_method_params=metabolic_params)

    exp.save(str(output) if output else str(exp_path), overwrite=True)