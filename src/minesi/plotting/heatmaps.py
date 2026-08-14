import os

import numpy as np
import pandas as pd

import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from ..core import Experiment, CrossectionalExperiment, LongitudinalExperiment, _STATES_ORDERS
from ._basics import style, _handle_figure

@style()
def heatmap(exp:Experiment, groups:bool=True, what:str='abundances',
            cmap:str='YlGnBu', save:bool|str=False, show:bool=True) -> tuple[plt.Figure, plt.Axes] :
    """
    Plot heatmaps of the abundances or counts of taxa across samples in an Experiment.
    """
    if what == 'abundances' :
        if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Runned'] :
            raise ValueError('The provided Experiment has not been runned yet. Please run it before plotting the heatmap of abundances.')
        data = exp.N
        title = 'Taxa abundances heatmap'
        save_name = "heatmap_abundances"
    elif what == 'counts' :
        if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Completed'] :
            raise ValueError('The provided Experiment has not been completed yet. Please do `generate_count_table()` before plotting the heatmap of counts.')
        data = exp.count_table
        title = 'Taxa counts heatmap'
        save_name = "heatmap_counts"
    else :
        raise ValueError("The 'what' parameter must be either 'abundances' or 'counts'.")
    
    fig, ax = _make_figure(exp)
    
    if isinstance(exp, CrossectionalExperiment) :
        df = pd.DataFrame(data, columns=[f'B{i}' for i in range(exp.num_samples)])
        df.index = exp.taxa_names.copy()
        custom_cmap, norm = _add_gray_to_cmap(cmap, df)
        # Reorder the data if groups are provided
        if groups :
            if not hasattr(exp, 'num_groups') :
                raise ValueError("You set `groups=True`, but the provided Experiment does not have groups (likely beacuse you didn't create perturbations in the experiment)")
            df = df.iloc[:, [col_idx for sublist in exp.map_samples_to_groups.values() for col_idx in sublist]]
            boundaries = np.cumsum([0] + [len(sublist) for sublist in exp.map_samples_to_groups.values()])

        sns.heatmap(df, cmap=custom_cmap, norm=norm, cbar_kws={'label':''}, annot=False, ax=ax)
        ax.set_xlabel('Samples')
        ax.set_ylabel('Taxa')
        ax.tick_params(axis='y', labelsize=8, labelrotation=0)
        ax.set_title(title, fontweight='bold', y=1.03, va='bottom')
        if groups :
            for b in range(1, len(boundaries)-1) :
                ax.axvline(x=boundaries[b], color='k', linewidth=1.5)
            for b in range(1, len(boundaries)) :
                ax.text((boundaries[b-1]+boundaries[b])/2, 1, f'G{b}', ha='center', va='bottom', transform=ax.get_xaxis_transform(), clip_on=False, fontweight='bold')

    elif isinstance(exp, LongitudinalExperiment) :
        for i in range(exp.num_replicates) :
            df = pd.DataFrame(data[i, :, :], columns=[f'B{i}' for i in range(exp.num_samples)])
            df.index = exp.taxa_names.copy()
            custom_cmap, norm = _add_gray_to_cmap(cmap, df)
            # Reorder the data if groups are provided
            if groups :
                if not hasattr(exp, 'num_groups') :
                    raise ValueError("You set `groups=True`, but the provided Experiment does not have groups (likely beacuse you didn't create perturbations in the experiment)")
                df = df.iloc[:, [col_idx for sublist in exp.map_samples_to_groups.values() for col_idx in sublist]]
                boundaries = np.cumsum([0] + [len(sublist) for sublist in exp.map_samples_to_groups.values()])
            sns.heatmap(df, cmap=custom_cmap, norm=norm, cbar_kws={'label':''}, annot=False, ax=ax[i])
            if i == exp.num_replicates - 1 :
                ax[i].set_xlabel('Samples')
            ax[i].set_ylabel('Taxa')
            ax[i].tick_params(axis='y', labelsize=8, labelrotation=0)
            if i > 0 :
                ax[i].set_title(f'Replicate {i+1} at time {exp._T[i+1]:.0f}')
            if groups :
                for b in range(1, len(boundaries)-1) :
                    ax[i].axvline(x=boundaries[b], color='k', linewidth=1.5)
                if i == 0 :
                    for b in range(1, len(boundaries)) :
                        ax[i].text((boundaries[b-1]+boundaries[b])/2, 1, f'G{b}', ha='center', va='bottom', transform=ax[i].get_xaxis_transform(), clip_on=False, fontweight='bold')
                        ax[i].set_title(f'Replicate {i+1} at time {exp._T[i+1]:.0f}', y=1.05, va='bottom')
        fig.suptitle(title, y=1.01, va='bottom')

    _handle_figure(exp=exp, name=save_name, fig=fig, save=save, show=show)
    return fig, ax

def _add_gray_to_cmap(base_cmap:str, *args) -> tuple[mcolors.LinearSegmentedColormap, mcolors.BoundaryNorm] :
    min_val = float('inf')
    max_val = float('-inf')
    for df in args :
        if not isinstance(df, pd.DataFrame):
            raise ValueError("All arguments must be pandas DataFrames.")
        min_val = min(min_val, df[df > 0].min().min())
        max_val = max(max_val, df.max().max())
    boundaries = [0, min_val] + list(np.linspace(min_val, max_val, 254))
    norm = mcolors.BoundaryNorm(boundaries, 256)
    cmap = plt.get_cmap(base_cmap)
    colors = ['lightgray'] + [cmap(i/255) for i in range(255)]
    custom_cmap = mcolors.ListedColormap(colors)

    return custom_cmap, norm

def _make_figure(exp:Experiment) -> tuple[plt.Figure, plt.Axes] :
    """
    Create a figure with a specified number of taxa and samples.
    """
    # Calculate figure dimensions with minimum and maximum constraints based on DPI
    dpi = plt.rcParams['figure.dpi']
    if exp.num_taxa > exp.num_samples :
        base_width = 9
        base_height = 18
    elif exp.num_taxa < exp.num_samples :
        base_width = 18
        base_height = 9
    else :
        base_width = 14
        base_height = 14
    scaled_width = base_width * (72 / plt.rcParams['figure.dpi'])
    scaled_height = base_height * (72 / plt.rcParams['figure.dpi'])

    if isinstance(exp, CrossectionalExperiment) :
        fig, ax = plt.subplots(figsize=(scaled_width, scaled_height))
    elif isinstance(exp, LongitudinalExperiment) :
        fig, ax = plt.subplots(nrows=exp.num_replicates, ncols=1, figsize=(scaled_width, scaled_height))

    return fig, ax