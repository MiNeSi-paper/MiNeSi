import os
import math

import numpy as np
import pandas as pd

import seaborn as sns
import matplotlib.pyplot as plt

from ..core import Experiment, CrossectionalExperiment, LongitudinalExperiment, _STATES_ORDERS
from .._methods._analysis import _fitness
from ._basics import style, _handle_figure

@style()
def legend(exp:Experiment,
           save:bool|str=False, show:bool=True) -> tuple[plt.Figure, plt.Axes] :
    """
    Plot the taxa-color legend of the Experiment.
    """
    base = int(math.sqrt(exp.num_taxa))
    base_width = math.ceil(exp.num_taxa / base)
    base_height = base
    scaled_width = base_width * (72 / plt.rcParams['figure.dpi'])
    scaled_height = base_height * (72 / plt.rcParams['figure.dpi'])
    fig, ax = plt.subplots(figsize=(scaled_width, scaled_height))

    ncols = math.ceil(exp.num_taxa / base)
    labels = list(exp.taxa_colors.keys())
    handles = [plt.Rectangle(xy=(0,0), width=1, height=1, color=exp.taxa_colors[label]) for label in labels]
    ax.legend(handles=handles, labels=labels, loc='center', ncol=ncols, frameon=True, facecolor='whitesmoke')
    ax.axis('off')

    _handle_figure(exp=exp, name="legend", fig=fig, save=save, show=show)
    return fig, ax

@style()
def summary(exp:Experiment,
            save:bool|str=False, show:bool=True) -> tuple[plt.Figure, plt.Axes] :
    """
    Plot a summary of the Experiment.
    """
    #if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Completed'] :
    #    raise ValueError('The provided Experiment has not been runned yet. Please run it before plotting a summary.')
    fitness = _fitness(exp.params)[:exp.num_taxa]
    fig, ax = _make_figure(exp=exp)

    bars = ax.barh(range(len(fitness)), fitness, color=list(exp.taxa_colors.values()), edgecolor='black', linewidth=0.5)
    ax.set_xlabel(r'$R^*$')
    plt.yticks(range(len(fitness)), exp.taxa_names[:exp.num_taxa])
    
    for i, (bar, score) in enumerate(zip(bars, fitness)) :
        if score > 0 :
            score = str(int(score))
            color = 'green' if score==fitness.min() else 'dimgray'
        else :
            score = 'tox'
            color = 'darkred'
        plt.text(bar.get_width()+0.05, bar.get_y() + bar.get_height()/2,
                 score, va='center', fontweight='bold', color=color)
    
    # Add a vertical line for average fitness
    avg_fitness = np.mean(fitness)
    plt.axvline(x=avg_fitness, color='chocolate', linestyle='--', alpha=0.7, linewidth=2)

    ax.grid(axis='x')
    ax.set_axisbelow(True)
    ax.text(1, 1, r"Lower $R^*$ indicates higher fitness", transform=ax.transAxes, ha="right", va="bottom")

    _handle_figure(exp=exp, name="summary", fig=fig, save=save, show=show)
    return fig, ax

def _make_figure(exp:Experiment) -> tuple[plt.Figure, plt.Axes] :
    base_width = 10
    base_height = 10
    scaled_width = base_width * (72 / plt.rcParams['figure.dpi'])
    scaled_height = base_height * (72 / plt.rcParams['figure.dpi'])
    fig, ax = plt.subplots(figsize=(scaled_width, scaled_height))
    return fig, ax