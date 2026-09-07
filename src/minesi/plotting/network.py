import os
import math
import inspect
import numpy as np
import networkx as nx
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.animation as animation

from ..core import Experiment, CrossectionalExperiment, LongitudinalExperiment, _STATES_ORDERS
from .._methods._dynamics import sigma
from ._basics import style, _handle_figure

@style()
def interaction_network(exp:Experiment, adj_type:str='directed',
                        layout:str='spring', env:bool=True,
                        save:bool|str=False, show:bool=True) -> plt.Figure:
    """
    Plot the interaction network of an Experiment.
    """
    if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Interaction network generated'] :
        raise ValueError('Interaction network is not present in the given experiment, please generate the interaction network.')

    fig, ax = _make_figure(exp.num_taxa)
    ax.set_axis_off()
    ax.set_aspect('equal')
    if adj_type == 'directed' :
        if exp.adj is None :
            raise ValueError('The provided Experiment does not have a directed adjacency matrix likely beacuse you initialized it from model matrices.')
        G = nx.from_numpy_array(exp.adj, create_using=nx.DiGraph)
        node_labels = exp.taxa_names.copy().tolist()
        node_colors = list(exp.taxa_colors.values())
        
        if env :
            node_labels.append('ENV')
            node_colors.append('dimgray')
        else :
            G.remove_node(exp.num_taxa)    # remove environment node if present
        node_labels = {i: label for i, label in enumerate(node_labels)}

        layout_func = getattr(nx, f"{layout}_layout")
        sig = inspect.signature(layout_func)
        if 'seed' in sig.parameters :
            pos = layout_func(G, seed=exp._numpy_rng._bit_generator.seed_seq.entropy)
        else :
            pos = layout_func(G)

        edge_colors = []
        for (u, v, d) in G.edges(data=True) :
            if d['weight'] < 0:
                edge_colors.append('red')
            else:
                edge_colors.append('green')

        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=200)
        nx.draw_networkx_labels(G, pos, labels=node_labels)
        nx.draw_networkx_edges(G, pos, arrows=True, arrowstyle='-|>', connectionstyle='arc3,rad=0.1', edge_color=edge_colors, width=2)

    elif adj_type == 'undirected' :
        if exp.adj_U is None :
            raise ValueError('The provided Experiment does not have an undirected adjacency matrix')
        G = nx.from_numpy_array(exp.adj_U, create_using=nx.Graph)
        node_labels = exp.taxa_names.copy().tolist()
        node_colors = list(exp.taxa_colors.values())

        if env :
            node_labels.append('ENV')
            node_colors.append('dimgray')
        else :
            G.remove_node(exp.num_taxa)
        node_labels = {i: label for i, label in enumerate(node_labels)}
        
        layout_func = getattr(nx, f"{layout}_layout")
        sig = inspect.signature(layout_func)
        if 'seed' in sig.parameters :
            pos = layout_func(G, seed=exp._numpy_rng._bit_generator.seed_seq.entropy)
        else :
            pos = layout_func(G)

        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=200)
        nx.draw_networkx_labels(G, pos, labels=node_labels)
        nx.draw_networkx_edges(G, pos, width=2)

    elif adj_type == 'multigraph' :
        if exp.edge_list is None :
            raise ValueError('The provided Experiment does not have an edge list (likely beacuse you initialized it from an adjacency matrix).')
        
        G = nx.from_edgelist(edgelist=exp.edge_list, create_using=nx.MultiDiGraph)
        node_labels = exp.taxa_names.copy().tolist()
        node_colors = list(exp.taxa_colors.values())

        if env :
            if ((exp.num_taxa, exp.num_taxa) in G.edges) :
                G.remove_edge(exp.num_taxa, exp.num_taxa)    # remove self-loop on environment if present
            node_labels.append('ENV')
            node_colors.append('dimgray')
        else :
            G.remove_node(exp.num_taxa)
        node_labels = {i: label for i, label in enumerate(node_labels)}
        
        layout_func = getattr(nx, f"{layout}_layout")
        sig = inspect.signature(layout_func)
        if 'seed' in sig.parameters :
            pos = layout_func(G, seed=exp._numpy_rng._bit_generator.seed_seq.entropy)
        else :
            pos = layout_func(G)

        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=200)
        nx.draw_networkx_labels(G, pos, labels=node_labels)

        edge_count = {}
        for u, v, k in G.edges(keys=True) :
            drawn_key = frozenset((u, v))
            if drawn_key in edge_count:
                edge_count[drawn_key] += 1
            else:
                edge_count[drawn_key] = 1

        # Dict to track how many times we've drawn a particular edge
        drawn = {}
        for u, v, k in G.edges(keys=True) :
            r = G.edges[u, v, k]['resource']
            weight = G.edges[u, v, k]['weight']
            # Count how many times this edge has already been drawn
            drawn_key = frozenset((u, v))
            count = drawn.get(drawn_key, 0)
            total = edge_count[drawn_key]

            if isinstance(r, complex) :
                edge_label = exp.resources_names[int(r.imag)]
                style = mpatches.ArrowStyle('-|>')
                color = 'red'
            elif isinstance(r, int) and weight < 0 :
                edge_label = exp.resources_names[abs(r)]
                style = mpatches.ArrowStyle.BracketB(widthB=0.3, lengthB=0, angleB=0)
                color = 'red'
            elif isinstance(r, int) and weight > 0 :
                edge_label = exp.resources_names[r]
                style = mpatches.ArrowStyle('-|>')
                color = 'green'

            # # If self-loop use Arc
            if u == v :
                diam = 0.2 * (1 + count)
                x, y = pos[u]
                loop = mpatches.Arc((x - diam / 2, y), diam, diam, angle=0, theta1=10, theta2=350, lw=1, color=color)
                ax.add_patch(loop)
                plt.text(x - diam / 2, y + diam / 2, edge_label, fontsize=7, ha='center', va='center', bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='white'))
            else :
                rad = 0.15 * (count - (total - 1) / 2)
                if v > u :
                    rad *= -1
                x1, y1 = pos[u]
                x2, y2 = pos[v]
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                dx, dy = y2 - y1, x1 - x2
                offset = rad * 0.45
                lx, ly = mx + offset * dx, my + offset * dy

                arrow = mpatches.FancyArrowPatch(pos[u], pos[v], connectionstyle=f"arc3,rad={rad}", 
                                                arrowstyle=style, mutation_scale=10, color=color, lw=1)
                ax.add_patch(arrow)
                plt.text(lx, ly, edge_label, fontsize=7, ha='center', va='center', bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='white'))
            drawn[drawn_key] = count + 1
    else :
        raise ValueError(f"adj_type must be one of 'directed', 'undirected', 'multigraph', got {adj_type}") 

    _handle_figure(exp=exp, fig=fig, name="interaction_network", save=save, show=show)
    return fig

@style()
def dynamic_network(exp:Experiment, layout:str='spring', sample:int=0,
                    cmap:str='PiYG', nframes:int=10,
                    save:bool|str=False, show:bool=True) -> tuple[plt.Figure, animation.FuncAnimation] :
    """
    Plot the energy fluxes of an Experiment as a directed graph.
    """
    if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Interaction network generated'] :
        raise ValueError('The provided Experiment has not been runned yet. Please run it before plotting energy fluxes.')
    
    if sample < 0 or sample >= exp.num_samples :
        raise ValueError(f"Sample index out of range, got {sample} but should be between 0 and {exp.num_samples - 1}.")
    
    if exp.params['regulation'] != 'independent' :
        raise NotImplementedError('Dynamic network plotting is only implemented for independent resources regulation currently.')

    energy_fluxes = np.zeros(shape=(len(exp.t), exp.num_taxa, exp.num_taxa))
    for t in range(len(exp.t)) :
        v_in_array = sigma(exp.R_traj[t, :, sample], exp.params)[:-1, :] * exp.N_traj[t, :, sample][:, np.newaxis]
        v_out_array = exp.params['l'] * np.sum(np.transpose(exp.params['D'][:-1,:,:], axes=(0, 2, 1)) * (exp.params['E'][:-1,:] * v_in_array)[:, :, np.newaxis], axis=1) / np.absolute(exp.params['E'][:-1,:])
        for i in range(exp.num_taxa) :
            if exp.N_traj[t, i, sample] > 0 :
                # Production of taxon i
                v_out_i = v_out_array[i, :]
                for j in np.nonzero(exp.adj_U[i, :-1])[0] :
                    if exp.N_traj[t, j, sample] > 0 :
                        # Production of taxon j
                        v_out_j = v_out_array[j, :]
                        # NOTE in a saturating intake dynamic it is not given that all of the production of i is captured by j (if the environment provides a lot of resources)
                        # NOTE and if one of the resources produced by eeither i or j is then consumed by both i and j (competition)?
                        # Cross-feeding and toxicity
                        flux_i_to_j = np.sum(sigma(v_out_i, exp.params)[j, :] * exp.params['E'][j, :] * exp.N_traj[t, j, sample])
                        flux_j_to_i = np.sum(sigma(v_out_j, exp.params)[i, :] * exp.params['E'][i, :] * exp.N_traj[t, i, sample])
                        # Competition
                        flux_competition_j = flux_competition_i = 0
                        resources_competition = np.intersect1d(np.where(exp.params['C'][i, :] > 0)[0], np.where(exp.params['C'][j, :] > 0)[0])
                        if len(resources_competition) > 0 :
                            params_no_j = exp.params.copy()
                            params_no_j['C'][j, resources_competition] = 0
                            v_in_i_no_j = sigma(exp.R_traj[t, :, sample], params_no_j)[i, :] * exp.N_traj[t, i, sample]        # compute the v_in of i without j
                            flux_competition_i = (v_in_array[i, :] - v_in_i_no_j) * exp.params['E'][i, :]
                            params_no_i = exp.params.copy()
                            params_no_i['C'][i, resources_competition] = 0
                            v_in_j_no_i = sigma(exp.R_traj[t, :, sample], params_no_i)[j, :] * exp.N_traj[t, j, sample]         # compute the v_in of j without i
                            flux_competition_j = (v_in_array[j, :] - v_in_j_no_i) * exp.params['E'][j, :]
                        # Net fluxes
                        energy_fluxes[t, i, j] = flux_i_to_j + np.sum(flux_competition_j)
                        energy_fluxes[t, j, i] = flux_j_to_i + np.sum(flux_competition_i)

    # Mean energy fluxes
    mean_energy_fluxes = np.mean(energy_fluxes, axis=0)
    G = nx.from_numpy_array(exp.adj_U[:-1, :-1], create_using=nx.DiGraph)
    pos_anim = nx.circular_layout(G)
    layout_func = getattr(nx, f"{layout}_layout")
    sig = inspect.signature(layout_func)
    if 'seed' in sig.parameters :
        pos_static = layout_func(G, seed=exp._numpy_rng._bit_generator.seed_seq.entropy)
    else :
        pos_static = layout_func(G)
    
    # Create static figure with mean energy fluxes
    fig_static, ax_static = _make_figure(exp.num_taxa)
    ax_static.set_title(f'Mean energy fluxes in sample B{sample}', fontweight='bold')
    ax_static.set_axis_off()
    v_min = np.min(mean_energy_fluxes)
    v_max = np.max(mean_energy_fluxes)
    norm = mcolors.TwoSlopeNorm(vmin=v_min, vcenter=0, vmax=v_max)
    cmap = plt.get_cmap(cmap)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    n_ticks = 10
    ticks_neg = np.linspace(v_min, 0, num=math.ceil(n_ticks/2 * abs(v_min / v_max)), endpoint=False).tolist() if v_min < 0 else []
    ticks_pos = np.linspace(0, v_max, num=n_ticks - len(ticks_neg) + 1).tolist()
    ticks = ticks_neg + ticks_pos
    cbar_static = plt.colorbar(sm, ticks=ticks, ax=ax_static, shrink=0.8, pad=0.02)
    cbar_static.set_label('Mean energy flux', rotation=270, labelpad=20, fontsize=12)

    edges_to_draw = []
    colors = []
    widths = []
    for u, v in G.edges():
        if mean_energy_fluxes[u, v] != 0 :
            edges_to_draw.append((u, v))
            weight = mean_energy_fluxes[u, v]
            colors.append(cmap(norm(weight)))
            widths.append(np.abs(weight))
    
    node_labels = exp.taxa_names.copy().tolist()
    node_labels = {i : label for i, label in enumerate(node_labels)}
    node_colors = list(exp.taxa_colors.values())
    widths = np.array(widths) / max(np.abs(widths)) * 5
    widths = np.where(widths < 1, 1, widths)
    
    nx.draw_networkx_nodes(G, pos_static, node_color=node_colors, ax=ax_static)
    nx.draw_networkx_labels(G, pos_static, labels=node_labels, ax=ax_static)
    nx.draw_networkx_edges(G, pos_static, edgelist=edges_to_draw, edge_color=colors, 
                            width=widths, arrows=True, arrowstyle='-|>', 
                            connectionstyle='arc3,rad=0.1', ax=ax_static)

    # Create animated figure
    fig_anim, ax_anim = _make_figure(exp.num_taxa)
    v_min = np.min(energy_fluxes)
    v_max = np.max(energy_fluxes)
    norm = mcolors.TwoSlopeNorm(vmin=v_min, vcenter=0, vmax=v_max)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    n_ticks = 10
    ticks_neg = np.linspace(v_min, 0, num=math.ceil(n_ticks/2 * abs(v_min / v_max)), endpoint=False).tolist() if v_min < 0 else []
    ticks_pos = np.linspace(0, v_max, num=n_ticks - len(ticks_neg) + 1).tolist()
    ticks = ticks_neg + ticks_pos
    cbar = plt.colorbar(sm, ax=ax_anim, shrink=0.8, pad=0.02, ticks=ticks)
    cbar.set_label('Energy flux', rotation=270, labelpad=20, fontsize=12)

    def animate(frame) :
        ax_anim.clear()
        ax_anim.set_title(f'Energy fluxes - at {exp.t[frame]:.2f}', fontweight='bold')
        ax_anim.set_axis_off()

        # Prepare edge visualization
        edges_to_draw = []
        colors = []
        widths = []
        for u, v in G.edges() :
            if energy_fluxes[frame, u, v] != 0 :
                edges_to_draw.append((u, v))
                weight = energy_fluxes[frame, u, v]
                colors.append(cmap(norm(weight)))
                widths.append(np.abs(weight))      
        if len(widths) != 0 :
            widths = np.array(widths) / max(np.abs(widths)) * 5
            widths = np.where(widths < 1, 1, widths)
        node_sizes = (exp.N_traj[frame, :, sample] / np.max(exp.N_traj[:, :, sample]) * 400) + 50
        
        nx.draw_networkx_nodes(G, pos_anim, node_color=node_colors, node_size=node_sizes, ax=ax_anim)
        nx.draw_networkx_labels(G, pos_anim, labels=node_labels, ax=ax_anim)
        nx.draw_networkx_edges(G, pos_anim, edgelist=edges_to_draw, edge_color=colors, width=widths,
                               arrows=True, arrowstyle='-|>', connectionstyle='arc3,rad=0.1', ax=ax_anim)
    
    anim = animation.FuncAnimation(fig=fig_anim, func=animate, frames=np.linspace(0, len(exp.t)-1, nframes, dtype=int).tolist(),
                                   interval=400, repeat=True)
    
    plt.close(fig_anim)
    _handle_figure(exp=exp, fig=fig_static, name="flux_network", save=save, show=show)
    return fig_static, anim

def _make_figure(num_taxa) -> tuple[plt.Figure, plt.Axes] :
    """
    Create a figure for plotting the interaction network.
    """
    base_width = max(10, num_taxa * 0.5)
    base_height = max(10, num_taxa * 0.46)
    scaled_width = base_width * (72 / plt.rcParams['figure.dpi'])
    scaled_height = base_height * (72 / plt.rcParams['figure.dpi'])

    fig, ax = plt.subplots(figsize=(scaled_width, scaled_height))
    ax.set_title('Interaction network', fontweight='bold')
    ax.set_axis_off()

    return fig, ax