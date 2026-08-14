import typer

from pathlib import Path
from typing import Optional

def pert_resources(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
                   num_groups:int = typer.Option(None, "--num-groups", "-g", help="Number of groups to divide resources into for perturbation."),
                   perturbations:Optional[Path] = typer.Option(None, "--perturbations", "-p", help="Path to perturbation file [.tsv, .csv] (no header) containing the perturbation coefficients for each resource and group."),
                   select_method:Optional[str] = typer.Option('random', "--select-method", "-s", help="Method to select resources for perturbation (e.g., random, top, bottom, etc.)."),
                   select_params:Optional[str] = typer.Option('p:1', "--select-method-params", help="Comma separated list of key value pairs, separated by colon (e.g. p:1), describing parameters for the selection method."),
                   strength_method:Optional[str] = typer.Option('constant', "--strength-method", "-m", help="Method to determine perturbation strength (e.g., constant, proportional, etc.)."),
                   strength_params:Optional[str] = typer.Option('f:10', "--strength-method-params", help="Comma separated list of key value pairs, separated by colon (e.g. p:1), describing parameters for the strength method."),
                   map_samples_to_groups:Optional[str] = typer.Option(None, "--map-samples-to-groups", help="Semicolon separated list of sample ids for each group (e.g., 0,1;2,3). If not provided, samples will be randomly assigned to groups."),
                   output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Perturb resources in a given experiment.
    """
    from ..core import Experiment, LongitudinalExperiment
    from ..usertools import _load_no_pgr
    import pandas as pd

    exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)
    if isinstance(exp, LongitudinalExperiment) :
        raise ValueError("pert_resources is supported only for cross-sectional experiments.")
    
    # Load parameters from files
    if perturbations is not None and perturbations.exists() :
        perturbations = pd.read_csv(perturbations, sep=None, index_col=False, header=None).values
    else :
        perturbations = None
    # Parse dict parameters
    select_params = dict(param.split(":") for param in select_params.split(","))
    strength_params = dict(param.split(":") for param in strength_params.split(","))
    if map_samples_to_groups :
        map_samples_to_groups = {i : group.split(",") for i, group in enumerate(map_samples_to_groups.split(";"))}
    else :
        map_samples_to_groups = None
    
    exp.perturbe_resources(num_groups=num_groups, perturbations=perturbations,
                           select_method=select_method, select_method_params=select_params,
                           strength_method=strength_method, strength_method_params=strength_params,
                           map_samples_to_groups=map_samples_to_groups)
    exp.save(str(output) if output else str(exp_path), overwrite=True)

def pert_taxa(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
              num_groups:int = typer.Option(None, "--num-groups", "-g", help="Number of groups to divide taxa into for perturbation."),
              perturbations:Optional[Path] = typer.Option(None, "--perturbations", "-p", help="Path to perturbation file [.tsv, .csv] (no header) containing the perturbation coefficients for each taxa and group."),
              select_method:Optional[str] = typer.Option('random', "--select-method", "-s", help="Method to select taxa for perturbation (e.g., random, top, bottom, etc.)."),
              select_params:Optional[str] = typer.Option(None, "--select-method-params", help="Comma separated list of key value pairs, separated by colon (e.g. p:1), describing parameters for the selection method."),
              strength_method:Optional[str] = typer.Option('constant', "--strength-method", "-m", help="Method to determine perturbation strength (e.g., constant, proportional, etc.)."),
              strength_params:Optional[str] = typer.Option(None, "--strength-method-params", help="Comma separated list of key value pairs, separated by colon (e.g. p:1), describing parameters for the strength method."),
              map_samples_to_groups:Optional[str] = typer.Option(None, "--map-samples-to-groups", help="Semicolon separated list of sample ids for each group (e.g., 0,1;2,3). If not provided, samples will be randomly assigned to groups."),
              output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
        ) -> None :
        """
        Perturb taxa in a given experiment.
        """
        from ..core import Experiment, CrossectionalExperiment, LongitudinalExperiment
        from ..usertools import _load_no_pgr
        import pandas as pd
        
        exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)
        if isinstance(exp, LongitudinalExperiment) :
            raise ValueError("pert_resources is supported only for cross-sectional experiments.")
        
        # Load parameters from files
        if perturbations is not None and perturbations.exists() :
            perturbations = pd.read_csv(perturbations, sep=None, index_col=False, header=None).values
        else :
            perturbations = None
        # Parse dict parameters
        select_params = dict(param.split(":") for param in select_params.split(",")) if select_params else None
        strength_params = dict(param.split(":") for param in strength_params.split(",")) if strength_params else None
        if map_samples_to_groups :
            map_samples_to_groups = {i : group.split(",") for i, group in enumerate(map_samples_to_groups.split(";"))}
        else :
            map_samples_to_groups = None
        
        exp.perturbe_taxa(num_groups=num_groups, perturbations=perturbations,
                          select_method=select_method, select_method_params=select_params,
                          strength_method=strength_method, strength_method_params=strength_params,
                          map_samples_to_groups=map_samples_to_groups)
        exp.save(str(output) if output else str(exp_path), overwrite=True)

def set_pert(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
             num_groups:int = typer.Option(None, "--num-groups", "-g", help="Number of groups to divide taxa into for perturbation."),
             perturbe_resources:bool = typer.Option(False, "--perturb-resources", help="Whether to perturb resources."),
             perturbe_taxa:bool = typer.Option(False, "--perturb-taxa", help="Whether to perturb taxa."),
             resources_pert:Optional[Path] = typer.Option(None, "--resources-pert", help="Path to perturbation file [.tsv, .csv] (no header) containing the perturbation coefficients for each resource and group."),
             pert_resources_params:Optional[str] = typer.Option(None, "--pert-resources-params", help="Comma separated list of key value pairs, separated by colon (e.g. p:1), describing parameters for resources perturbation."),
             taxa_pert:Optional[Path] = typer.Option(None, "--taxa-pert", help="Path to perturbation file [.tsv, .csv] (no header) containing the perturbation coefficients for each taxa and group."),
             pert_taxa_params:Optional[str] = typer.Option(None, "--pert-taxa-params", help="Comma separated list of key value pairs, separated by colon (e.g. p:1), describing parameters for taxa perturbation."),
             map_samples_to_groups:Optional[str] = typer.Option(None, "--map-samples-to-groups", help="Semicolon separated list of sample ids for each group (e.g., 0,1;2,3). If not provided, samples will be randomly assigned to groups."),
             output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
        ) -> None :
        """
        Set perturbations for both resources and taxa in a given experiment.
        """
        from ..core import Experiment, CrossectionalExperiment, LongitudinalExperiment
        from ..usertools import _load_no_pgr
        import pandas as pd

        exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)
        if isinstance(exp, CrossectionalExperiment) :
            raise ValueError("set_pert is supported only for longitudinal experiments experiments.")
        
        # Load parameters from files
        if resource_pert is not None and resource_pert.exists() :
            resource_pert = pd.read_csv(resource_pert, sep=None, index_col=False, header=None).values
        else :
            resource_pert = None
        if taxa_pert is not None and taxa_pert.exists() :
            taxa_pert = pd.read_csv(taxa_pert, sep=None, index_col=False, header=None).values
        else :
            taxa_pert = None
        # Parse dict parameters
        perturbe_taxa_params = dict(param.split(":") for param in perturbe_taxa_params.split(",")) if perturbe_taxa_params else None
        perturbe_resources_params = dict(param.split(":") for param in perturbe_resources_params.split(",")) if perturbe_resources_params else None
        if map_samples_to_groups :
            map_samples_to_groups = {i : group.split(",") for i, group in enumerate(map_samples_to_groups.split(";"))}
        else :
            map_samples_to_groups = None
        
        exp.set_perturbations(num_groups=num_groups, map_samples_to_groups=map_samples_to_groups,
                              perturbe_resources=perturbe_resources, perturbe_taxa=perturbe_taxa,
                              resource_pert=resources_pert, perturbe_resources_params=pert_resources_params,
                              taxa_pert=taxa_pert, perturbe_taxa_params=pert_taxa_params)
        exp.save(str(output) if output else str(exp_path), overwrite=True)