import os
import warnings
import itertools

import numpy as np
import pandas as pd
import skbio.stats.ordination as ord
from statannotations.Annotator import Annotator
from skbio.diversity import beta_diversity, alpha_diversity
from skbio.stats.distance import permanova
#from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, fowlkes_mallows_score
#from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
#from scipy.spatial.distance import squareform

import seaborn as sns
import matplotlib.pyplot as plt

from ..core import Experiment, CrossectionalExperiment, LongitudinalExperiment, _STATES_ORDERS
from ._basics import style, _handle_figure

@style()
def beta_div(exp:Experiment, metric:str='braycurtis',
             samples:list=None, libsize:bool=True,
             save:bool|str=False, show:bool=True) -> tuple[plt.Figure, plt.Axes] :
    """
    Plot the beta diversity heatmap of the Experiment.
    """
    # Check if the state allows for plotting
    if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Completed'] :
        raise ValueError('The provided Experiment has not been completed yet. Please do `generate_count_table()` before plotting the heatmap of counts.')
    if not hasattr(exp, 'num_groups') :
                raise ValueError('Beta diversity requires an Experiment with groups (likely beacuse you didn\'t create perturbations in the experiment)')

    # Check if there are groups
    if not hasattr(exp, 'map_samples_to_groups') or exp.map_samples_to_groups is None :
        raise ValueError("The provided Experiment does not have groups. Please create perturbations in the experiment to have groups and be able to plot beta diversity with groups.")

    if samples is None :
        samples = list(range(exp.num_samples))
    labels = [f'B{i}' for i in samples]

    fig, ax = _make_figure(exp)

    if isinstance(exp, CrossectionalExperiment) :
        data = pd.DataFrame(exp.count_table[:, samples].T, index=labels, columns=exp.taxa_names)
        group_idx = []
        for i in samples :
            for g, samples_in_group in exp.map_samples_to_groups.items() :
                if i in samples_in_group :
                    group_idx.append(f"G{g}")
        beta = beta_diversity(metric=metric, counts=data.values, ids=data.index)

        with warnings.catch_warnings() :
            warnings.filterwarnings("ignore", category=RuntimeWarning, module="skbio")
            pcoa_results = ord.pcoa(beta)
        coords = pcoa_results.samples.iloc[:, :2].copy()
        coords['group'] = group_idx

        res = permanova(distance_matrix=beta, grouping=group_idx, permutations=999)
        if res['p-value'] < 0.001 :
            p_text = "p < 0.001"
        else :
            p_text = f"p = {res['p-value']:.3f}"

        if libsize :
            coords['libsize'] = exp.libsizes[0]
            size = 'libsize'
        else :
            size = None

        # Plot PCoA
        sns.scatterplot(data=coords, x=coords.columns[0], y=coords.columns[1], hue='group', size=size, ax=ax)
        sns.move_legend(ax, loc="center left", bbox_to_anchor=(1, .5), frameon=True, facecolor='whitesmoke', labelspacing=.25, handletextpad=.4)
        ax.set_xlabel(f"PCoA1 ({pcoa_results.proportion_explained['PC1']*100:.2f}%)")
        ax.set_ylabel(f"PCoA2 ({pcoa_results.proportion_explained['PC2']*100:.2f}%)")
        ax.set_title(f"PCoA ({metric})")
        ax.set_axisbelow(True)
        ax.grid(True)

        # Add statistical annotations
        ax.text(0.05, 0.95, p_text , transform=ax.transAxes, ha='left', va='top')

    elif isinstance(exp, LongitudinalExperiment) :
        for irep in range(exp.num_replicates) :
            if irep == exp.num_replicates - 1 :
                show_legend = True
            else :
                show_legend = False
            data = pd.DataFrame(exp.count_table[irep, :, samples], index=labels, columns=exp.taxa_names)
            beta = beta_diversity(metric=metric, counts=data.values, ids=data.index)
            with warnings.catch_warnings() :
                warnings.filterwarnings("ignore", category=RuntimeWarning, module="skbio")
                pcoa_results = ord.pcoa(beta)
            coords = pcoa_results.samples.iloc[:, :2].copy()

            group_idx = []
            for i in samples :
                for g, samples_in_group in exp.map_samples_to_groups.items() :
                    if i in samples_in_group :
                        group_idx.append(f"G{g}")
            coords['group'] = group_idx

            res = permanova(distance_matrix=beta, grouping=group_idx, permutations=999)
            if res['p-value'] < 0.001 :
                p_text = "p < 0.001"
            else :
                p_text = f"p = {res['p-value']:.3f}"
            
            if libsize :
                coords['libsize'] = exp.libsizes[0]
                size = 'libsize'
            else :
                size = None

            sns.scatterplot(data=coords, x=coords.columns[0], y=coords.columns[1], hue='group', size=size, legend=show_legend, ax=ax[irep])
            if show_legend :
                sns.move_legend(ax[irep], loc="center left", bbox_to_anchor=(1, .5), frameon=True, facecolor='whitesmoke', labelspacing=.25, handletextpad=.4, title_fontproperties={'weight':'bold'})
            ax[irep].set_xlabel(f"PCoA1 ({pcoa_results.proportion_explained['PC1']*100:.2f}%)")
            ax[irep].set_ylabel(f"PCoA2 ({pcoa_results.proportion_explained['PC2']*100:.2f}%)")
            ax[irep].set_title(f"Replicate {irep}")
            ax[irep].set_axisbelow(True)
            ax[irep].grid(True)

            # Add statistical annotations
            ax[irep].text(0.05, 0.95, p_text, transform=ax.transAxes, ha='left', va='top')
    
    _handle_figure(exp=exp, name=f"beta_diversity_{metric}", fig=fig, save=save, show=show)
    return fig, ax

@style()
def alpha_div(exp:Experiment, metric:str='shannon', samples:list=None,
              save:bool|str=False, show:bool=True) -> tuple[plt.Figure, plt.Axes] :
    """
    Plot the beta diversity heatmap of the Experiment.
    """
    # Check if the state allows for plotting
    if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Completed'] :
        raise ValueError('The provided Experiment has not been completed yet. Please do `generate_count_table()` before plotting the heatmap of counts.')
    if not hasattr(exp, 'num_groups') :
        raise ValueError("You set `groups=True`, but the provided Experiment does not have groups (likely beacuse you didn't create perturbations in the experiment)")
    
    # Check if there are groups
    if not hasattr(exp, 'map_samples_to_groups') or exp.map_samples_to_groups is None :
        raise ValueError("The provided Experiment does not have groups. Please create perturbations in the experiment to have groups and be able to plot alpha diversity with groups.")

    if samples is None :
        samples = list(range(exp.num_samples))
    labels = [f'B{i}' for i in samples]

    fig, ax = _make_figure(exp)

    if isinstance(exp, CrossectionalExperiment) :
        data = pd.DataFrame(exp.count_table[:, samples].T, index=labels, columns=exp.taxa_names)
        alpha = alpha_diversity(metric=metric, counts=data.values, ids=data.index).to_frame(name='alpha_diversity')
        group_idx = []
        for i in range(exp.num_samples) :
            for g, samples_in_group in exp.map_samples_to_groups.items() :
                if i in samples_in_group :
                    group_idx.append(f"G{g}")
        alpha['group'] = group_idx
        groups = alpha["group"].unique()
        pairs = list(itertools.combinations(groups, 2))

        sns.violinplot(data=alpha, x='group', y='alpha_diversity', hue='group', inner=None, width=.4, alpha=.5, zorder=0, ax=ax)
        sns.boxplot(data=alpha, x='group', y='alpha_diversity', hue='group', fill=False, width=.1, fliersize=0,  zorder=1, ax=ax)
        sns.stripplot(data=alpha, x='group', y='alpha_diversity', hue='group', jitter=.1, zorder=2, legend=True, ax=ax)
        sns.move_legend(ax, loc="center left", bbox_to_anchor=(1, .5), frameon=True, facecolor='whitesmoke', labelspacing=.25, handletextpad=.4, title_fontproperties={'weight':'bold'})
        
        # Add statistical annotations
        annotator = Annotator(ax, pairs, data=alpha, x='group', y='alpha_diversity')
        annotator.configure(test='Mann-Whitney', text_format='star', comparisons_correction='fdr_bh', loc='inside')
        annotator.apply_and_annotate()

        ax.set_title(r'$\alpha$ Diversity')
        ax.set_ylabel(f'{metric.capitalize()}')
        ax.set_axisbelow(True)
        ax.grid(True)
        
    elif isinstance(exp, LongitudinalExperiment) :
        for irep in range(exp.num_replicates) :
            if irep == exp.num_replicates - 1 :
                show_legend = True
            else :
                show_legend = False
            data = pd.DataFrame(exp.count_table[irep, :, samples], index=labels, columns=exp.taxa_names)
            alpha = alpha_diversity(metric=metric, counts=data.values, ids=data.index).to_frame(name='alpha_diversity')
            group_idx = []
            for i in range(exp.num_samples) :
                for g, samples_in_group in exp.map_samples_to_groups.items() :
                    if i in samples_in_group :
                        group_idx.append(f"G{g}")
            alpha['group'] = group_idx
            groups = alpha["group"].unique()
            pairs = list(itertools.combinations(groups, 2))

            sns.violinplot(data=alpha, x='group', y='alpha_diversity', hue='group', inner=None, width=.4, alpha=.5, zorder=0, legend=False, ax=ax[irep])
            sns.boxplot(data=alpha, x='group', y='alpha_diversity', hue='group', fill=False, width=.1, zorder=1, legend=False, ax=ax[irep])
            sns.stripplot(data=alpha, x='group', y='alpha_diversity', hue='group', jitter=.1, zorder=2, legend=True, ax=ax[irep])

            # Add statistical annotations
            annotator = Annotator(ax[irep], pairs, data=alpha, x='group', y='alpha_diversity')
            annotator.configure(test='Mann-Whitney', text_format='star', comparisons_correction='fdr_bh', loc='inside')
            annotator.apply_and_annotate()

            if irep == 0 :
                ax[irep].set_ylabel(f'{metric.capitalize()}')
            else :
                ax[irep].set_ylabel('')
            if show_legend :
                sns.move_legend(ax[irep], loc="center left", bbox_to_anchor=(1, .5), frameon=True, facecolor='whitesmoke', labelspacing=.25, handletextpad=.4, title_fontproperties={'weight':'bold'})
            ax[irep].set_title(f"Replicate {irep}")
            ax[irep].set_axisbelow(True)
            ax[irep].grid(True)

    plt.tight_layout()
    _handle_figure(exp=exp, name=f"alpha_diversity_{metric}", fig=fig, save=save, show=show)
    return fig, ax

def _make_figure(exp:Experiment) -> tuple[plt.Figure, plt.Axes] :
    """
    Create a figure with a specified number of taxa and samples.
    """
    if isinstance(exp, LongitudinalExperiment) :
        base_width = 6 * exp.num_replicates + 3
        ncols = exp.num_replicates
    else :
        base_width = 9
        ncols = 1
    base_height = 6
    scaled_width = base_width * (72 / plt.rcParams['figure.dpi'])
    scaled_height = base_height * (72 / plt.rcParams['figure.dpi'])
    fig, ax = plt.subplots(nrows=1, ncols=ncols, figsize=(scaled_width, scaled_height), gridspec_kw={'wspace': 0.48})

    return fig, ax