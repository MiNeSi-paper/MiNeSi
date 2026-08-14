import numpy as np

import matplotlib.pyplot as plt
import matplotlib.gridspec as gds
from matplotlib.patches import FancyBboxPatch

from ..core import Experiment, CrossectionalExperiment, LongitudinalExperiment, _STATES_ORDERS
from ._basics import style, _handle_figure

@style()
def traj(exp:Experiment, show_labels:bool=False,
         save:bool|str=False, show:bool=True) -> tuple[plt.Figure, plt.Axes] :
    """
    Plot the trajectories of the state vector of the Experiment.
    """
    # Check if the state allows for plotting
    if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Runned'] :
        raise ValueError('The provided Experiment has not been runned yet. Please run it before plotting trajectories.')
    
    if hasattr(exp, '_function') and exp._function == 'solve_ivp' :
        exp.logger.warning('Note that `solve_ivp` uses a variable time step, so while the values computed are correct, the trajectories may be somewhat misleading.')
    labels = [exp.taxa_names, exp.resources_names]

    if not hasattr(exp, 'N_traj') or exp.N_traj is None :
        raise ValueError('The provided Experiment does not contain trajectories. This is because you loaded the Experiment from a file which does not (currently) support saving/loading trajectories.')
    
    match exp._model :
        case 'MicroCRM' :
            fig, ax = _make_figure(exp.num_samples, 2)
        case 'Lotka_Volterra' :
            fig, ax = _make_figure(exp.num_samples, 1)
    
    if isinstance(exp, CrossectionalExperiment) :
        for i, axs in enumerate(ax) :
            if i < exp.num_samples :
                # Plot the taxa trajectories
                axs[0].set_prop_cycle('color', list(exp.taxa_colors.values()))
                axs[0].plot(exp.t, exp.N_traj[:, :, i], label=labels[0])
                axs[0].set_ylim(bottom=-1)
                if i % 5 == 0 :
                    axs[0].set_ylabel('Taxa')
                if ('M',) not in exp._params_dims :
                    axs[0].set_xlabel('t')
                axs[0].grid(True)
                if show_labels :
                    axs[0].legend(loc='best', title=None, fontsize=8, frameon=True, facecolor='whitesmoke', labelspacing=.3)
                if ('M',) in exp._params_dims :
                    axs[1].plot(exp.t, exp.R_traj[:, :, i, ], label=labels[1])
                    axs[1].set_ylim(bottom=-1)
                    if i % 5 == 0 :
                        axs[1].set_ylabel('Resources')
                    if exp.num_samples - i <= 5 or exp.num_samples <=5 :
                        axs[1].set_xlabel('t')
                    axs[1].grid(True)
                    if show_labels :
                        axs[1].legend(loc='best', title=None, fontsize=8, frameon=True, facecolor='whitesmoke', labelspacing=.3)
                # Add title
                x, y = axs[0].title.get_position()
                title = plt.text(x, 1, f'Sample B{i}', ha='center', va='bottom', fontsize=14, weight='bold', transform=axs[0].transAxes)
                fig.texts.append(title)
            else :
                for a in axs :
                    a.axis('off')
    
    elif isinstance(exp, LongitudinalExperiment) :
        for i, axs in enumerate(ax) :
            if i < exp.num_samples :
                # Plot the taxa trajectories
                axs[0].set_prop_cycle('color', list(exp.taxa_colors.values()))
                axs[0].plot(exp.t, exp.N_traj[:, :, i], label=labels[0])
                axs[0].set_ylim(bottom=-1)
                if i % 5 == 0 :
                    axs[0].set_ylabel('Taxa')
                if ('M',) not in exp._params_dims :
                    axs[0].set_xlabel('t')
                axs[0].grid(True)
                if show_labels :
                    axs[0].legend(loc='best', title=None, fontsize=8, frameon=True, facecolor='whitesmoke', labelspacing=.3)
                if ('M',) in exp._params_dims :
                    axs[1].plot(exp.t, exp.R_traj[:, :, i], label=labels[1])
                    axs[1].set_ylim(bottom=-1)
                    if i % 5 == 0 :
                        axs[1].set_ylabel('Resources')
                    if exp.num_samples - i <= 5 or exp.num_samples <=5 :
                        axs[1].set_xlabel('t')
                    axs[1].grid(True)
                    if show_labels :
                        axs[1].legend(loc='best', title=None, fontsize=8, frameon=True, facecolor='whitesmoke', labelspacing=.3)
                # Add perturbations lines
                for k, pert_time in enumerate(exp.T[0:-1]) :
                    if exp.perturbe_taxa_mask[k] :
                        axs[0].axvline(x=pert_time, color='dimgray', alpha=0.7)
                    if exp.perturbe_resources_mask[k] :
                        axs[0].axvline(x=pert_time, color='dimgray', alpha=0.7)
                        axs[1].axvline(x=pert_time, color='dimgray', alpha=0.7)
                
                # Add title
                x, y = axs[0].title.get_position()
                title = plt.text(x, 1, f'Sample B{i}', ha='center', va='bottom', fontsize=14, weight='bold', transform=axs[0].transAxes)
                fig.texts.append(title)
            else :
                for a in axs :
                    a.axis('off')
    else :
        raise TypeError('Provvided object is not and Experiment object.')

    _handle_figure(exp=exp, name="trajectories", fig=fig, save=save, show=show)
    return fig, ax

@style()
def traj_resource(exp:Experiment, resource:int, samples:list=None, show_labels:bool=False,
                  save:bool|str=False, show:bool=True) -> tuple[plt.Figure, plt.Axes] :
    """
    Plot the trajectories of a specific taxon in the Experiment.
    """
    # Check if the state allows for plotting
    if _STATES_ORDERS[exp._state] < _STATES_ORDERS['Runned'] :
        raise ValueError('The provided Experiment has not been runned yet. Please run it before plotting abundance histograms.')
    
    if samples is None :
        samples = list(range(exp.num_samples))
    labels = [f'Sample {i}' for i in samples]

    base_width = 6
    base_height = 3.5
    scaled_width = base_width * (72 / plt.rcParams['figure.dpi'])
    scaled_height = base_height * (72 / plt.rcParams['figure.dpi'])
    fig, ax = plt.subplots(1, 1, figsize=(scaled_width, scaled_height))

    if isinstance(exp, CrossectionalExperiment) :
        ax.plot(exp.t, exp.R_traj[:, resource, samples], label=labels)
        ax.set_ylabel('Concentration')
        ax.set_xlabel('t')
        ax.grid(True)
        if show_labels :
            ax.legend(loc='best', title=None, fontsize=8, frameon=True, facecolor='whitesmoke', labelspacing=.3)
        ax.set_title(f'Resource R{resource} trajectory')

    elif isinstance(exp, LongitudinalExperiment) :
        ax.plot(exp.t, exp.R_traj[:, resource, samples], label=labels)
        ax.set_ylabel('Concentration')
        ax.set_xlabel('t')
        ax.grid(True)
        if show_labels :
            ax.legend(loc='best', title=None, fontsize=8, frameon=True, facecolor='whitesmoke', labelspacing=.3)
        # Add perturbations lines
        for k, pert_time in enumerate(exp.T[0:-1]) :
            if exp.perturbe_resources_mask[k] :
                ax.axvline(x=pert_time, color='k', alpha=0.7)
        ax.set_title(f'Resource R{resource} trajectory')
        
    _handle_figure(exp=exp, name=f"traj_resources_R{resource}", fig=fig, save=save, show=show)
    return fig, ax

def _make_figure(num_samples, num_features) -> tuple[plt.Figure, plt.Axes] :
    """
    Create a figure with a specified number of taxa and samples.
    """
    num_rows_displayed = max(int(np.ceil(num_samples / 5)), 1)
    num_columns_displayed = min(num_samples, 5)
    base_width = num_columns_displayed * 5
    base_height = num_rows_displayed * 5
    scaled_width = base_width * (72 / plt.rcParams['figure.dpi'])
    scaled_height = base_height * (72 / plt.rcParams['figure.dpi'])
    fig = plt.figure(figsize=(scaled_width, scaled_height))
    outer = gds.GridSpec(num_rows_displayed, num_columns_displayed, hspace=.19)

    ax = []
    for i in range(num_rows_displayed * num_columns_displayed) :
        inner = gds.GridSpecFromSubplotSpec(num_features, 1, subplot_spec=outer[i], hspace=0.3)
        # Create a subplot for each sample
        ax.append([fig.add_subplot(inner[j]) for j in range(num_features)])

    fig.canvas.draw()
    return fig, ax