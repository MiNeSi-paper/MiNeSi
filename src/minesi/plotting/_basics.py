import os
import matplotlib.style
import matplotlib.pyplot as plt
from functools import wraps
from importlib import resources

import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import colorcet as cc

from .. import _resources
from ..core import Experiment

_DEFAULT_STYLE_CONFIG = {
    "style" : 'minesi_style.mplstyle',  # default style
    "rcparams" : {},                     # user overrides
    "cmap" : 'glasbey',                  # default colormap for taxa
}

_STYLE_CONFIG = _DEFAULT_STYLE_CONFIG.copy()

def reset_style() -> None :
    with resources.files(_resources).joinpath(_DEFAULT_STYLE_CONFIG["style"]) as style_path :
        _STYLE_CONFIG["style"] = style_path
    _STYLE_CONFIG["rcparams"] = _DEFAULT_STYLE_CONFIG["rcparams"].copy()
    _STYLE_CONFIG["cmap"] = _DEFAULT_STYLE_CONFIG["cmap"]

def set_style(style:str=None, rcParams:dict=None, cmap:str=None) -> None :
    """
    Set the style for the plots.
    """

    if style is not None :
        # Check is the style is a valid matplotlib style or a path to a style file
        if ".mplstyle" in style :
            # Check that the file exists
            if not os.path.exists(style) :
                try : 
                    with resources.files(_resources) as resource_path:
                        style_path = resource_path / style
                        if style_path.exists() :
                            _STYLE_CONFIG["style"] = str(style_path)
                        else:
                            raise FileNotFoundError(f"Style file <{style}> not found in resources or as absolute path.")
                except (ImportError, AttributeError):
                    raise FileNotFoundError(f"Style file <{style}> not found. Please provide a valid path to a style file.")
            else :
                _STYLE_CONFIG["style"] = style
        else :
            # Check that the style is a valid matplotlib style
            if style not in matplotlib.style.available :
                raise ValueError(f"Style <{style}> not found. Please provide a valid matplotlib style name or a path to a style file.")
            else :
                _STYLE_CONFIG["style"] = style

    if rcParams is not None :
        if not isinstance(rcParams, dict) :
            raise ValueError("rcParams must be a dictionary of matplotlib rcParams.")
        # Check if the kwargs are valid matplotlib rcParams
        for key, value in rcParams.items() :
            if key not in plt.rcParams :
                raise ValueError(f"Invalid rcParam <{key}>. Please provide a valid matplotlib rcParam.")
            else :
                _STYLE_CONFIG["rcparams"][key] = value

    if cmap is not None :
        # Check if the cmap is a valid matplotlib colormap or 'glasbey'
        if cmap != 'glasbey' and cmap not in plt.colormaps() :
            raise ValueError(f"Colormap <{cmap}> not found. Please provide a valid matplotlib colormap name or 'glasbey'.")
        _STYLE_CONFIG["cmap"] = cmap

def style() :
    """
    Decorator that applies custom style and rcParams to plotting functions.
    """
    def decorator(func) :
        @wraps(func)
        def wrapper(*args, **kwargs) :
            _assign_taxa_colors(args[0], _STYLE_CONFIG["cmap"])
            with plt.style.context([_STYLE_CONFIG["style"], _STYLE_CONFIG["rcparams"]]) :
                return func(*args, **kwargs)
        return wrapper
    return decorator

def _assign_taxa_colors(exp:Experiment, colormap:str) -> None : 
    """
    Assign colors to taxa in the experiment if not already assigned
    """
    # Check if taxa_colors attribute exists and is complete
    if not hasattr(exp, 'taxa_colors') or exp.taxa_colors is None :
        exp.taxa_colors = {}
        if colormap in plt.colormaps() :
            cmap = plt.cm.get_cmap(colormap)
            if exp.num_taxa > cmap.N :
                colors = [cmap(i) for i in range(cmap.N)] * (exp.num_taxa // cmap.N + 1)
            else :
                colors = [cmap(i) for i in range(exp.num_taxa)]
        elif colormap == 'glasbey' :
            cmap = cc.glasbey
            if exp.num_taxa > len(cmap) :
                colors = cmap[:] * (exp.num_taxa // len(cmap) + 1)
            else :
                colors = cmap[:exp.num_taxa]
        else :
            raise ValueError(f"Colormap <{colormap}> not found. Please provide a valid matplotlib colormap name or 'glasbey'.")
            
        # Assign colors to taxa
        for taxon, color in zip(exp.taxa_names, colors) :
            exp.taxa_colors[taxon] = color

def _handle_figure(exp:Experiment, fig:plt.Figure, name:str,
                   save:bool|str=False, show:bool=True) -> None :
    """
    Save the figure to the specified directory.
    """
    if isinstance(save, str) :
        os.makedirs(save, exist_ok=True)
        fig.savefig(os.path.join(save, f'{name}.png'), dpi='figure', bbox_inches='tight')
    else :
        if save :
            if exp.save_path is not None :
                os.makedirs(os.path.join(exp.save_path, 'figures'), exist_ok=True)
                fig.savefig(os.path.join(exp.save_path, 'figures', f'{name}.png'), dpi='figure', bbox_inches='tight')
            else :
                fig.savefig(f'{name}.png', dpi='figure', bbox_inches='tight')
    if show :
        plt.show()
        plt.close(fig)