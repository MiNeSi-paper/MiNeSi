import os
import math

import numpy as np
import pandas as pd
import networkx as nx

import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

from ..core import Experiment, CrossectionalExperiment, LongitudinalExperiment, _STATES_ORDERS
from ._basics import style, _handle_figure

@style()
def taxon_summary(exp:Experiment, taxon:int|str, samples:list=None, show_labels:bool=False,
                  save:bool|str=False, show:bool=True) -> tuple[plt.Figure, plt.Axes] :
    """
    Plot the trajectories of a specific taxon in the Experiment.
    """
    # Check if the state allows for plotting
    if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Runned'] :
        raise ValueError('The provided Experiment has not been runned yet. Please run it before plotting abundance histograms.')
    
    if isinstance(taxon, str) :
        if taxon in exp.taxa_names :
            title = f'{taxon} summary'
            taxon_idx = np.where(exp.taxa_names == taxon)[0][0]
        else :
            raise ValueError(f'Taxon name <{taxon}> not found in the Experiment taxa names.')
    else :
        if taxon < 0 or taxon >= exp.num_taxa :
            raise ValueError(f'Taxon index <{taxon}> out of bounds for the Experiment with {exp.num_taxa} taxa.')
        taxon_idx = taxon
        title = f'{exp.taxa_names[taxon]} summary'

    if samples is None :
        samples = np.where(np.any(exp.N_traj[:, taxon_idx, :] > 0, axis=0))[0]
    labels = [f'B{i}' for i in samples]

    # Make figure
    fig, axs = _make_figure()

    # Plot trajectories
    if isinstance(exp, CrossectionalExperiment) :
        axs[0].plot(exp.t, exp.N_traj[:, taxon_idx, samples], label=labels)
        axs[0].set_ylim(bottom=-1)
        axs[0].set_ylabel('Abundance')
        axs[0].set_xlabel('t')
        axs[0].grid(True)
        if show_labels :
            axs[0].legend(loc='best', title=None, fontsize=8, frameon=True, facecolor='whitesmoke', labelspacing=.3)
        axs[0].set_title('Trajectory')

    elif isinstance(exp, LongitudinalExperiment) :
        axs[0].plot(exp.t, exp.N_traj[:, taxon_idx, samples], label=labels)
        axs[0].set_ylim(bottom=0)
        axs[0].set_ylabel('Abundance')
        axs[0].set_xlabel('t')
        axs[0].grid(True)
        if show_labels :
            axs[0].legend(loc='best', title=None, fontsize=8, frameon=True, facecolor='whitesmoke', labelspacing=.3)
        # Add perturbations lines
        for k, pert_time in enumerate(exp.T[0:-1]) :
            if exp.perturbe_resources_mask[k] or exp.perturbe_taxa_mask[k] :
                axs[0].axvline(x=pert_time, color='k', alpha=0.7)
        axs[0].set_title('Trajectory')

    # Add taxon subnetwork
    axs[1].set_axis_off()
    axs[1].set_title('Neighborhood')
    r = 1.5
    axs[1].set_xlim(-r-0.5, r+0.5)
    axs[1].set_ylim(-r-0.5, r+0.5)
    if hasattr(exp, 'edge_list') and exp.edge_list is not None :
        G = nx.from_edgelist(edgelist=exp.edge_list, create_using=nx.MultiDiGraph)
        neighbors = set(G.predecessors(taxon_idx))
        subnet = G.subgraph([taxon_idx] + list(neighbors))

        pos = {taxon_idx : (0, 0)}
        angles = np.linspace(0, 2*np.pi, len(neighbors), endpoint=False)
        for i, n in enumerate(neighbors):
            pos[n] = (r * np.cos(angles[i]), r * np.sin(angles[i]))

        node_labels = {n : exp.taxa_names[n] for n in subnet.nodes()}
        node_colors = [exp.taxa_colors[exp.taxa_names[n]] for n in subnet.nodes()]

        nx.draw_networkx_nodes(subnet, pos, node_color=node_colors, ax=axs[1])
        nx.draw_networkx_labels(subnet, pos, labels=node_labels, ax=axs[1])

        edge_count = {}
        for u, v, k in subnet.edges(keys=True) :
            drawn_key = frozenset((u, v))
            if drawn_key in edge_count:
                edge_count[drawn_key] += 1
            else:
                edge_count[drawn_key] = 1

        # Dict to track how many times we've drawn a particular edge
        drawn = {}
        for u, v, k in subnet.edges(keys=True) :
            r = subnet.edges[u, v, k]['resource']
            # Count how many times this edge has already been drawn
            drawn_key = frozenset((u, v))
            count = drawn.get(drawn_key, 0)
            total = edge_count[drawn_key]

            # Calculate curvature
            rad = 0.15 * (count - (total - 1) / 2)
            if v > u :
                rad *= -1
            if isinstance(r, complex) :
                edge_label = f"M{int(r.imag)-1}"
                style = mpatches.ArrowStyle('-|>')
                color = 'red'
            elif isinstance(r, int) and r < 0 :
                edge_label = f"-M{abs(r)-1}"
                style = mpatches.ArrowStyle.BracketB(widthB=0.3, lengthB=0, angleB=0)
                color = 'red'
            elif isinstance(r, int) and r > 0 :
                edge_label = f"M{r-1}"
                style = mpatches.ArrowStyle('-|>')
                color = 'green'
            arrow = mpatches.FancyArrowPatch(pos[u], pos[v], connectionstyle=f"arc3,rad={rad}", 
                                             arrowstyle=style, mutation_scale=10, color=color, lw=1)
            axs[1].add_patch(arrow)

            # Draw the edge label
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            dx, dy = y2 - y1, x1 - x2
            offset = rad * 0.45
            lx, ly = mx + offset * dx, my + offset * dy
            axs[1].text(lx, ly, edge_label, fontsize=7, ha='center', va='center', bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='white'))
            drawn[drawn_key] = count + 1
    
    # Add the presence/absence of the neighbours in the colonized samples
    if len(neighbors) > 0 :
        N_bin = exp.N_traj[0][np.ix_(list(neighbors), samples)] > 0
        df = pd.DataFrame(N_bin.T, index=[f'B{i}' for i in samples], columns=[exp.taxa_names[n] for n in neighbors])
        rdgn = sns.diverging_palette(h_neg=130, h_pos=10, s=50, l=55, sep=3, as_cmap=True)
        sns.heatmap(df, cmap=rdgn, cbar=False, ax=axs[2], linewidths=.5, linecolor='lightgrey')
    else :
        axs[2].set_axis_off()

    fig.suptitle(title, y=1.1)
    _handle_figure(exp=exp, name=f"taxon_{taxon}", fig=fig, save=save, show=show)
    return fig, axs

def _make_figure() -> tuple[plt.Figure, plt.Axes] :
    base_width = 15
    base_height = 6
    scaled_width = base_width * (72 / plt.rcParams['figure.dpi'])
    scaled_height = base_height * (72 / plt.rcParams['figure.dpi'])
    fig = plt.figure(figsize=(scaled_width, scaled_height))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.5, 1], width_ratios=[3, 2])
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[:, 1]), fig.add_subplot(gs[1, 0])]

    return fig, axs