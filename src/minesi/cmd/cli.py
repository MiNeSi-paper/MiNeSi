import typer

from pathlib import Path
from rich.traceback import install

from .init import init_cross, init_long
from .network import network
from .matrices import matrices
from .dynamics import dynamics
from .colonize import colonize
from .pert import pert_resources, pert_taxa, set_pert
from .run import warmup, run, run_gpu
from .seq import seq

from .plot import traj, comp, alpha, beta, heat, histogram, net

app = typer.Typer(
    name="minesi",
    help="A command-line interface for running MiNeSi experiments.",
    add_completion=False,
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)

sim_app = typer.Typer(
    help="Commands for initializing and running simulations.",
    no_args_is_help=True
)

plt_app = typer.Typer(
    help="Commands for generating plots and visualizations.",
    no_args_is_help=True
)

@sim_app.command("full", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)
def full(type_exp:str = typer.Option(..., "--type", "-t", help="Type of experiment to initialize (cross or long). If not provided, no experiment will be initialized."),
         config:Path=typer.Option(..., "--config", "-c", help="Path to the yaml or json file containing all the parameters options to run the full pipeline of MiNeSi."),
         output:Path=typer.Option(..., "--output", "-o", help="Path to save the generated interaction network.")
    ) -> None :
    """
    Run the full pipeline of MiNeSi, from initialization to sequencing, using a configuration file.
    """
    from ..userfunctions import run_experiment
    
    # Load the configuration file
    if config.suffix in ['.yaml', '.yml'] :
        import yaml
        with open(config, "r") as f :
            config = yaml.safe_load(f)
    elif config.suffix == '.json' :
        import json
        with open(config, "r") as f :
            config = json.load(f)
    else :
        raise typer.BadParameter("Config file must be either a yaml or json file.")
    warmup = config.pop("warmup", False)
    exp = run_experiment(experiment_type=type_exp, warmup=warmup, **config)
    exp.save(str(output))

sim_app.command(name="init-cross", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(init_cross)
sim_app.command(name="init-long", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(init_long)
sim_app.command(name="network", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(network)
sim_app.command(name="matrices", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(matrices)
sim_app.command(name="dynamics", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(dynamics)
sim_app.command(name="colonize", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(colonize)
sim_app.command(name="pert-resources", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(pert_resources)
sim_app.command(name="pert-taxa", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(pert_taxa)
sim_app.command(name="set-pert", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(set_pert)
sim_app.command(name="warmup", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(warmup)
sim_app.command(name="run", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(run)
sim_app.command(name="run-gpu", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(run_gpu)
sim_app.command(name="seq", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(seq)

plt_app.command(name="traj", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(traj)
plt_app.command(name="comp", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(comp)
plt_app.command(name="alpha", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(alpha)
plt_app.command(name="beta", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(beta)
plt_app.command(name="heat", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(heat)
plt_app.command(name="hist", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(histogram)
plt_app.command(name="net", context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True)(net)

app.add_typer(sim_app, name="sim")
app.add_typer(plt_app, name="plt")

if __name__ == "__main__":
    install(show_locals=False, max_frames=10)
    app()