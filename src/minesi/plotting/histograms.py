import os

import numpy as np
import pandas as pd

import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from ..core import Experiment, CrossectionalExperiment, LongitudinalExperiment, _STATES_ORDERS
from ._basics import style, _handle_figure

@style()
def hist(exp:Experiment, what:str='abundances', samples:list[int]=None,
         save:bool|str=False, show:bool=True) -> tuple[plt.Figure, plt.Axes] :
    """
    Plot histograms of the abundances of taxa or resources across samples in an Experiment.
    """
    if what == 'abundances' :
        if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Runned'] :
            raise ValueError('The provided Experiment has not been runned yet. Please run it before plotting histograms of abundances.')
        data = exp.N
        save_file = 'histogram_abundances'
        title = 'Taxa abundances distribution'
        xlabel = 'Abundance'
    elif what == 'counts' :
        if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Completed'] :
            raise ValueError('The provided Experiment has not been runned yet. Please do `generate_count_table()` before plotting the histograms of counts.')
        data = exp.count_table
        save_file = 'histogram_counts'
        title = 'Taxa counts distribution'
        xlabel = 'Counts'
    else :
        raise ValueError("The 'what' parameter must be either 'abundances' or 'counts'.")

    if samples is not None :
        if any(i < 0 or i >= exp.num_samples for i in samples) :
            raise ValueError(f"The 'samples' parameter must be a list of integers between 0 and {exp.num_samples - 1}.")
        elif len(samples) > 5 :
            raise ValueError("The 'samples' parameter must be a list of at most 5 integers (call the function multiple times if you want to plot all the samples).")
        save_file += '_B'
        for s in samples :
            save_file += f"-{s}"
    else :
        samples = [i for i in range(min(exp.num_samples, 5))]
    n_samples = len(samples)
    fig, axs = _make_figure(exp, samples)

    if isinstance(exp, CrossectionalExperiment) :
        for i, ax in enumerate(axs) :
            sns.histplot(data[:,samples[i]], stat='proportion', bins=20, kde=True, legend=False, ax=ax, color='steelblue')
            ax.set_ylabel('')
            if i % 5 == 0 :
                ax.set_ylabel('Frequency')
            if i > len(axs) - 6 :
                ax.set_xlabel(xlabel)
            ax.set_title(f'Sample {samples[i]}')
    
    elif isinstance(exp, LongitudinalExperiment) :
        for k in range(exp.num_replicates) :
            for i in range(axs.size // exp.num_replicates) :
                sns.histplot(data[k, :, samples[i]], stat='proportion', bins=20, kde=True, legend=False, ax=axs[k*n_samples+i], color='steelblue')
                axs[k*n_samples+i].set_ylabel('')
                if i % n_samples == 0 :
                    axs[k*n_samples+i].set_ylabel('Frequency')
                if i > len(axs) - (n_samples+1) :
                    axs[k*n_samples+i].set_xlabel(xlabel)
                if k == 0 :
                    axs[k*n_samples+i].set_title(f'Sample {samples[i]}')
                if i // 4 == 1 :
                    axs[k*n_samples+i].set_ylabel(f'Rep. {k+1} at time {exp._T[k+1]:.0f}', fontsize=14, fontweight='bold')
                    axs[k*n_samples+i].yaxis.set_label_position("right")
                    axs[k*n_samples+i].yaxis.labelpad = 4
    
    #_add_suptitle(title=title)
    fig.suptitle(title, y=1.01, va='bottom')
    _handle_figure(exp=exp, name=save_file, fig=fig, save=save, show=show)
    return fig, axs

def _make_figure(exp:Experiment, samples:list) -> tuple[plt.Figure, np.ndarray] :
    """
    Create a figure with a specified number of samples.
    """
    if isinstance(exp, CrossectionalExperiment) :
        num_rows_displayed = max(len(samples) // 5, 1)
        num_columns_displayed = min(len(samples), 5)
        base_width = num_columns_displayed * 4
        base_height = num_rows_displayed * 4 + 1
        scaled_width = base_width * (72 / plt.rcParams['figure.dpi'])
        scaled_height = base_height * (72 / plt.rcParams['figure.dpi'])
        fig, axs = plt.subplots(nrows=num_rows_displayed, ncols=num_columns_displayed,
                                figsize=(scaled_width, scaled_height), gridspec_kw={'wspace': 0.25})
        
        # Ensure axs is always iterable (convert single axes to array)
        if num_rows_displayed == 1 and num_columns_displayed == 1:
            axs = np.array([axs])
        elif num_rows_displayed == 1 or num_columns_displayed == 1:
            axs = axs.flatten()
        else:
            axs = axs.flatten()  # Flatten 2D array for easy iteration

    elif isinstance(exp, LongitudinalExperiment) :
        num_rows_displayed = exp.num_replicates
        num_columns_displayed = len(samples)
        base_width = num_columns_displayed * 4
        base_height = num_rows_displayed * 4
        scaled_width = base_width * (72 / plt.rcParams['figure.dpi'])
        scaled_height = base_height * (72 / plt.rcParams['figure.dpi'])
        fig, axs = plt.subplots(nrows=num_rows_displayed, ncols=num_columns_displayed,
                                figsize=(scaled_width, scaled_height), gridspec_kw={'wspace': 0.25})
        axs = axs.flatten()
    
    return fig, axs