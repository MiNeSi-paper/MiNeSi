import os
import math

import numpy as np
import pandas as pd

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from ..core import Experiment, CrossectionalExperiment, LongitudinalExperiment, _STATES_ORDERS
from ._basics import style, _handle_figure

@style()
def composition(exp:Experiment, groups:bool=True, what:str='abundances',
                show_labels:bool=True,
                save:bool|str=False, show:bool=True) -> tuple[plt.Figure, plt.Axes] :
    """
    Plot a compositional plot of species per sample in an Experiment.
    """
    fig, ax = _make_figure(exp=exp)
    if what == 'abundances' :
        if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Runned'] :
            raise ValueError('The provided Experiment has not been runned yet. Please run it before plotting the heatmap of abundances.')
        data = exp.N
        title = 'Compositional plot of species per sample (abundances)'
        save_name = "composition_abundances"
    elif what == 'counts' :
        if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Completed'] :
            raise ValueError('The provided Experiment has not been completed yet. Please do `generate_count_table()` before plotting the compositions.')
        data = exp.count_table
        title = 'Compositional plot of species per sample (counts)'
        save_name = "composition_counts"
    else :
        raise ValueError("The 'what' parameter must be either 'abundances' or 'counts'.")

    if isinstance(exp, CrossectionalExperiment) :
        df = pd.DataFrame(data, index=exp.taxa_names, columns=[f"B{i}" for i in range(exp.num_samples)])
        df_rel = df.div(df.sum(axis=0), axis=1)
        # Reorder the data if groups are provided
        if groups :
            if not hasattr(exp, 'num_groups') :
                raise ValueError("You set `groups=True`, but the provided Experiment does not have groups (likely beacuse you didn't create perturbations in the experiment)")
            df_rel = df_rel.iloc[:, [col_idx for sublist in exp.map_samples_to_groups.values() for col_idx in sublist]]
            boundaries = np.cumsum([0] + [len(sublist) for sublist in exp.map_samples_to_groups.values()])
        bottom = np.zeros(len(df_rel.columns))

        for i, species in enumerate(df_rel.index) :
            ax.bar(df_rel.columns, df_rel.loc[species], bottom=bottom, label=species, color=exp.taxa_colors[species])
            bottom += df_rel.loc[species]
        
        if groups :
            # Add horizontal lines below x-axis ticks spanning each group
            y_offset = -0.1
            for i, (group_name, sample_indices) in enumerate(exp.map_samples_to_groups.items()) :
                start_pos = boundaries[i]
                end_pos = boundaries[i+1] - 1
                # Draw horizontal line spanning the group
                ax.plot([start_pos, end_pos], [y_offset, y_offset], 'k-', linewidth=2,  transform=ax.get_xaxis_transform(), clip_on=False)
                # Add group label
                mid_pos = (start_pos + end_pos) / 2
                ax.text(mid_pos, y_offset - 0.02, f'G{i+1}', ha='center', va='top', transform=ax.get_xaxis_transform(), clip_on=False, fontweight='bold')
        
        ax.set_ylim(0, 1)
        ax.set_xlabel("Samples", labelpad=20)
        ax.set_title(title, fontweight='bold')
    
    elif isinstance(exp, LongitudinalExperiment) :
        for i in range(exp.num_replicates) :
            df = pd.DataFrame(data[i, :, :], index=exp.taxa_names, columns=[f"B{j}" for j in range(exp.num_samples)])
            df_rel = df.div(df.sum(axis=0), axis=1)
            if groups :
                if not hasattr(exp, 'num_groups') :
                    raise ValueError("You set `groups=True`, but the provided Experiment does not have groups (likely beacuse you didn't create perturbations in the experiment)")
                df_rel = df_rel.iloc[:, [col_idx for sublist in exp.map_samples_to_groups.values() for col_idx in sublist]]
                boundaries = np.cumsum([0] + [len(sublist) for sublist in exp.map_samples_to_groups.values()])
            bottom = np.zeros(len(df_rel.columns))

            for j, species in enumerate(df_rel.index) :
                ax[i].bar(df_rel.columns, df_rel.loc[species], bottom=bottom, label=species, color=exp.taxa_colors[species])
                bottom += df_rel.loc[species].values

            if groups and i == exp.num_replicates - 1 :
                # Add horizontal lines below x-axis ticks spanning each group
                y_offset = -0.1
                for k, (group_name, sample_indices) in enumerate(exp.map_samples_to_groups.items()) :
                    start_pos = boundaries[k]
                    end_pos = boundaries[k+1] - 1
                    # Draw horizontal line spanning the group
                    ax[i].plot([start_pos, end_pos], [y_offset, y_offset], 'k-', linewidth=2,  transform=ax[i].get_xaxis_transform(), clip_on=False)
                    # Add group label
                    mid_pos = (start_pos + end_pos) / 2
                    ax[i].text(mid_pos, y_offset - 0.02, f'G{k+1}', ha='center', va='top', transform=ax[i].get_xaxis_transform(), clip_on=False, fontweight='bold')
            ax[i].set_ylim(0, 1)
            ax[i].set_title(f'Replicate {i+1} at time {exp._T[i+1]:.0f}')
        
        _add_suptitle(title=title)
        #fig.suptitle(title, fontweight='bold', y=1, va='bottom')
        ax[-1].set_xlabel("Samples", labelpad=10)

    else :
        raise ValueError('The provided Experiment is not a CrossectionalExperiment or LongitudinalExperiment.')

    # add legend
    if show_labels :
        legend_handles = []
        for i, taxa_name in enumerate(exp.taxa_names) :
            handle = mpatches.Rectangle((0, 0), 1, 1, facecolor=exp.taxa_colors[taxa_name])
            legend_handles.append(handle)
        plt.subplots_adjust(right=.85, hspace=.07)
        n_legend_cols = math.ceil(len(exp.taxa_names) / 10)
        fig.legend(legend_handles, exp.taxa_names, title="Taxa", title_fontproperties={'size':14}, ncols=n_legend_cols,
                   loc='center left', bbox_to_anchor=(.85, .5), frameon=True, facecolor='whitesmoke')
        
    _handle_figure(exp=exp, name=save_name, fig=fig, save=save, show=show)
    return fig, ax

def _make_figure(exp:Experiment) -> tuple[plt.Figure, plt.Axes] :
    if isinstance(exp, CrossectionalExperiment) :
        base_width = 14
        base_height = 6
        scaled_width = base_width * (72 / plt.rcParams['figure.dpi'])
        scaled_height = base_height * (72 / plt.rcParams['figure.dpi'])
        fig, ax = plt.subplots(figsize=(scaled_width, scaled_height))
    else :
        base_width = 14
        base_height = 6*exp.num_replicates
        scaled_width = base_width * (72 / plt.rcParams['figure.dpi'])
        scaled_height = base_height * (72 / plt.rcParams['figure.dpi'])
        fig, ax = plt.subplots(nrows=exp.num_replicates, ncols=1, figsize=(scaled_width, scaled_height), sharex=True, gridspec_kw={'hspace': 0.1})
    return fig, ax