import typer

from pathlib import Path
from typing import Optional

def traj(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
         show_labels:bool = typer.Option(False, "--show-labels", "-l", help="Whether to show labels in the plot."),
         output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Plot trajectories for a given experiment.
    """
    from ..plotting import traj as plot_traj
    from ..usertools import _load_no_pgr

    if output is not None :
        save = str(output)
    else :
        save = True

    exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)
    plot_traj(exp, show_labels=show_labels, 
              save=save, show=False)

def comp(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
         groups:bool = typer.Option(False, "--groups", "-g", help="Whether to show in the plot the different sample groups."),
         what:str = typer.Option('abundances', "--what", "-w", help="Whether to plot real abundances or counts.", show_default=True),
         show_labels:bool = typer.Option(False, "--show-labels", "-l", help="Whether to show labels in the plot."),
         output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Plot composition for a given experiment.
    """
    from ..plotting import composition
    from ..usertools import _load_no_pgr

    if output is not None :
        save = str(output)
    else :
        save = True
    
    exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)
    composition(exp, groups=groups, what=what,
                show_labels=show_labels, save=save, show=False)

def alpha(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
          metric:str = typer.Option('shannon', "--metric", "-m", help="Alpha diversity metric to use.", show_default=True),
          samples:list[str] = typer.Option(None, "--samples", "-s", help="List of sample indices to plot. If not provided, all samples will be plotted.", show_default="all"),
          output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Plot alpha diversity for a given experiment.
    """
    from ..plotting import alpha_div
    from ..usertools import _load_no_pgr

    if output is not None :
        save = str(output)
    else :
        save = True
    
    exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)
    alpha_div(exp, metric=metric, samples=samples,
              save=save, show=False)

def beta(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
         metric:str = typer.Option('braycurtis', "--metric", "-m", help="Beta diversity metric to use.", show_default=True),
         samples:list[str] = typer.Option(None, "--samples", "-s", help="List of sample indices to plot. If not provided, all samples will be plotted.", show_default="all"),
         output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Plot beta diversity for a given experiment.
    """
    from ..plotting import beta_div
    from ..usertools import _load_no_pgr

    if output is not None :
        save = str(output)
    else :
        save = True
    
    exp = _load_no_pgr(exp_path, check_adj=False)
    beta_div(exp, metric=metric, samples=samples, libsize=False,
             save=save, show=False)
    
def heat(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
         groups:bool = typer.Option(False, "--groups", "-g", help="Whether to show in the plot the different sample groups."),
         what:str = typer.Option('abundances', "--what", "-w", help="Whether to plot real abundances or counts.", show_default=True),
         cmap:str = typer.Option('YlGnBu', "--cmap", "-c", help="Colormap to use for the heatmap.", show_default=True),
         output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Plot beta diversity for a given experiment.
    """
    from ..plotting import heatmap
    from ..usertools import _load_no_pgr

    if output is not None :
        save = str(output)
    else :
        save = True
    
    exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)
    heatmap(exp, groups=groups, what=what, cmap=cmap,
            save=save, show=False)
    
def histogram(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
              samples:list[str] = typer.Option(None, "--samples", "-s", help="List of sample indices to plot. If not provided, all samples will be plotted.", show_default="all"),
              what:str = typer.Option('abundances', "--what", "-w", help="Whether to plot real abundances or counts.", show_default=True),
              output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Plot beta diversity for a given experiment.
    """
    from ..plotting import hist
    from ..usertools import _load_no_pgr

    if output is not None :
        save = str(output)
    else :
        save = True
    
    exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)
    hist(exp, what=what, samples=samples,
         save=save, show=False)
    
def net(exp_path:Path = typer.Argument(..., help="Path to the experiment folder."),
         adj_type:str = typer.Option('directed', "--adj-type", "-a", help="Type of adjacency matrix to use for the interaction network. Can be either 'directed', 'undirected' or 'multigraph'.", show_default=True),
         layout:str = typer.Option('spring', "--layout", "-l", help="Layout to use for the interaction network. Can be any of the networkx layouts.", show_default=True),
         env:bool = typer.Option(False, "--env", "-e", help="Whether to include the environmental node in the interaction network.", show_default=False),
         output:Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save the generated interaction network.", show_default="input experiment path")
    ) -> None :
    """
    Plot beta diversity for a given experiment.
    """
    from ..plotting import interaction_network
    from ..usertools import _load_no_pgr

    if output is not None :
        save = str(output)
    else :
        save = True
    
    exp = _load_no_pgr(exp_path, verbose=True, check_adj=False)
    interaction_network(exp, adj_type=adj_type, layout=layout, env=env,
                        save=save, show=False)