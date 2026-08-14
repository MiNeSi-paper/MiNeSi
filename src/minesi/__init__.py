"""
MiNesi: MIcrobial NEtwork and community SImulator.

This package provides a suite of tools for the analysis and modeling of
microbial community data, particularly from ecological and systems biology
perspectives. It is designed to handle various experimental designs,
offering a structured approach to data representation and analysis.

The core of the package revolves around a few key abstractions:

- `Community`: Represents a single microbial community sample, encapsulating
abundance data and associated metadata.  
- `Experiment`: A base class for representing collections of community samples,
forming the basis for more specific experimental setups.  
- `CrossectionalExperiment`: Tailored for studies where data is collected from
multiple subjects or conditions at a single point in time.  
- `LongitudinalExperiment`: Designed for time-series data, where samples are
collected from the same subjects over multiple time points.  
"""
import typing
import rich.jupyter

rich.jupyter.JUPYTER_HTML_FORMAT = """\
<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace;margin-bottom:0px">{code}</pre>
"""

__version__ = "2.0.0"

__all__ = [
    "Experiment",
    "CrossectionalExperiment",
    "LongitudinalExperiment",
    "plt",
    "iterate_experiment", 
    "experiment_batch", 
    "run_experiment",
    "load",
    "init_metabolic_rules"
]

# TODO add type conversion to all assert clauses 

if typing.TYPE_CHECKING :
    from .core import Experiment, CrossectionalExperiment, LongitudinalExperiment
    from .usertools import load, init_metabolic_rules
    from .userfunctions import iterate_experiment, experiment_batch, run_experiment
    from . import plotting as plt

def __getattr__(name) :
    if name == "Experiment" :
        from minesi.core import Experiment
        return Experiment
        
    elif name in ["CrossectionalExperiment", "LongitudinalExperiment"] :
        import minesi.core as core
        return getattr(core, name)
    
    # Lazy load plotting
    if name == "plt":
        from . import plotting as plt
        return plt
    
    # Lazy load userfunctions
    if name in {"iterate_experiment", "experiment_batch", "run_experiment"} :
        import minesi.userfunctions as uf
        return getattr(uf, name)
        
    # Lazy load usertools
    if name in {"load", "_load_no_pgr", "init_metabolic_rules"} :
        import minesi.usertools as ut
        return getattr(ut, name)

    raise AttributeError(f"Module {__name__!r} has no attribute {name!r}")