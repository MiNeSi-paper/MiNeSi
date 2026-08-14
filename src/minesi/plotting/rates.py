import os
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.gridspec as gds

from ..core import Experiment, CrossectionalExperiment, LongitudinalExperiment, _STATES_ORDERS
from .._methods._dynamics import sigma, u
from ._basics import style, _handle_figure

@style()
def growth_rates(exp:Experiment, taxon:int|str, samples:list=None,
                 save:bool|str=False, show:bool=True) -> tuple[plt.Figure, plt.Axes] :
    """
    Plot the growth rates of a specific taxon across samples in the Experiment.
    """
    # BUG: This is for sure bugged in some way, the gr is not zero when the taxon is at steady state
    # Check if the state allows for plotting
    if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Runned'] :
        raise ValueError('The provided Experiment has not been runned yet. Please run it before plotting abundance histograms.')
    
    if exp._function == 'solve_ivp' :
        exp.logger.warning('Note that `solve_ivp` uses a variable time step, so while the values computed are correct, the trajectories may be somewhat misleading.')

    if not hasattr(exp, 'N_traj') or exp.N_traj is None :
        raise ValueError('The provided Experiment does not contain trajectories. This is because you loaded the Experiment from a file which does not (currently) support saving/loading trajectories.')
    
    # Check taxon validity
    if isinstance(taxon, str) :
        if taxon in exp.taxa_names :
            title = f'{taxon} growth rate'
            taxon = np.where(exp.taxa_names == taxon)[0][0]
        else :
            raise ValueError(f'Taxon name <{taxon}> not found in the Experiment taxa names.')
    else :
        if taxon < 0 or taxon >= exp.num_taxa :
            raise ValueError(f'Taxon index <{taxon}> out of bounds for the Experiment with {exp.num_taxa} taxa.')
        title = f'{exp.taxa_names[taxon]} growth rate'
    
    # Select samples
    if samples is None :
        samples = range(exp.num_samples)
    
    # Create figure
    fig, axs = _make_figure(len(samples))

    # Compute growth rate over resources
    R_max = max([np.max(exp.R_traj), 1000])
    R = np.linspace(0, R_max, 100)
    consumed_resources = np.where(exp.params['C'][taxon, :] > 0)[0]
    growth_rate_over_resources = np.zeros(shape=(len(R), len(consumed_resources)+1), dtype=float)
    for r_i in range(len(R)) :
        R_temp = np.zeros((exp.num_resources,))
        R_temp[consumed_resources] = R[r_i]
        v_in_array = u(R_temp*exp.params['C'], exp.params) * sigma(R_temp, exp.params)
        J_in_array = exp.params['E'][taxon, :] * v_in_array[taxon, :]
        J_growth_array = (1 - exp.params['l']) * J_in_array
        growth_rate_over_resources[r_i, :len(consumed_resources)] = (J_growth_array / exp.params['g'])[consumed_resources]
        growth_rate_over_resources[r_i, -1] = np.sum(J_growth_array) / exp.params['g'] - exp.params['m'][taxon]

    # Plot theoretical growth rate
    lines = axs[0].plot(R, growth_rate_over_resources, label=[f'M{j}' for j in consumed_resources] + ['Total'])
    for i, line in enumerate(lines) :
        if i == len(consumed_resources) :
            line.set_color('black')
            line.set_linestyle('-')
            line.set_linewidth(2)

    # Mainten cost line
    axs[0].axhline(-exp.params['m'][taxon], color='r', linestyle='-', linewidth=1, label='cost')
    axs[0].set_xlabel(f"Resources [M{'-M'.join(str(n) for n in consumed_resources.tolist())}]")
    axs[0].set_ylabel('Growth rate')
    axs[0].set_xlim([0, R_max])
    axs[0].grid(True)
    axs[0].set_title('Theoretical growth rate')

    # Add legend in second axis
    handles, labels = axs[0].get_legend_handles_labels()
    n_legend_cols = len(labels) // 5 if len(labels) > 5 else 1
    axs[1].legend(handles, labels, loc='center', title=None, frameon=True, facecolor='whitesmoke', labelspacing=.3, ncols=n_legend_cols)
    axs[1].axis('off')
    axs[1].set_title(title, fontweight='bold')

    # Plot growth rates over time for each sample
    for i, ax in enumerate(axs[2:]) :
        sample = samples[i]
        t = exp.t
        growth_rate_over_time = np.zeros(shape=(len(t), len(consumed_resources)+1), dtype=float)
        for t_i in range(len(exp.t)) :
            v_in_array = u(exp.R_traj[t_i, :, sample]*exp.params['C'], exp.params) * sigma(exp.R_traj[t_i, :, sample], exp.params)
            J_in_array = exp.params['E'][taxon, :] * v_in_array[taxon, :]
            J_growth_array = (1 - exp.params['l']) * J_in_array
            growth_rate_over_time[t_i, :len(consumed_resources)] = (J_growth_array / exp.params['g'])[consumed_resources]
            growth_rate_over_time[t_i, -1] = np.sum(J_growth_array) / exp.params['g'] - exp.params['m'][taxon]
        
        lines = ax.plot(t, growth_rate_over_time, label=[f'M{j}' for j in consumed_resources] + ['Total'])
        for l, line in enumerate(lines) :
            if l == len(consumed_resources) :
                line.set_color('black')
                line.set_linestyle('-')
                line.set_linewidth(2)
        ax.axhline(-exp.params['m'][taxon], color='r', linestyle='-', linewidth=1, label='cost')
        if i % 5 == 0 :
            ax.set_ylabel('Growth rate')
        if len(axs) <= 7 or i >= (len(axs) - 5) :
            ax.set_xlabel('Time')
        ax.set_xlim([exp.t[0], exp.t[-1]])
        ax.grid(True)
        ax.set_title(f'Sample B{sample}', )

    _handle_figure(exp=exp, name="growth_rates", fig=fig, save=save, show=show)
    return fig, ax
        
def _make_figure(num_samples) -> tuple[plt.Figure, plt.Axes] :
    """
    Create a figure
    """
    num_rows_displayed = max(num_samples // 5, 2)
    num_columns_displayed = max(min(num_samples, 5), 2)
    base_width = num_columns_displayed * 5
    base_height = num_rows_displayed * 5
    scaled_width = base_width * (72 / plt.rcParams['figure.dpi'])
    scaled_height = base_height * (72 / plt.rcParams['figure.dpi'])
    fig = plt.figure(figsize=(scaled_width, scaled_height))
    gs = gds.GridSpec(num_rows_displayed, num_columns_displayed, figure=fig, hspace=.3)

    ax = []
    ax.append(fig.add_subplot(gs[0, :-1]))      # Theoretical growth rate
    ax.append(fig.add_subplot(gs[0, -1]))       # Legend
    if num_samples == 1 :
        ax.append(fig.add_subplot(gs[1, :]))    # Sample B0
    else :
        for i in range(num_columns_displayed, num_rows_displayed * num_columns_displayed) :
            ax.append(fig.add_subplot(gs[i // num_columns_displayed, i % num_columns_displayed]))

    fig.canvas.draw()
    return fig, ax