import numpy as np
from typing import TYPE_CHECKING, Any
if TYPE_CHECKING :
    from ..core import Experiment

# EXPERIMENT FORMATTERS

def _format_exp_to_html(exp: 'Experiment') -> str :
    """
    Format the Experiment object to an HTML string for display.
    
    :param experiment: The Experiment object to format.
    :type experiment: Experiment

    :return: HTML string representation of the Experiment.
    :rtype: str
    """
    # Define the key attributes to display
    experiment_class = 'Experiment'
    _base_attrs = [
        ('model', 'Model'),
        ('num_taxa', 'Number of taxa'),
        ('num_resources', 'Number of resources'),
        ('num_samples', 'Number of samples'),
        ('num_groups', 'Number of groups'),
        ('count_table', 'Count table'),
        ('adj', 'Adjacency matrix'),
        ('state', 'Current state')
    ]
    if hasattr(exp, '__class__') and exp.__class__.__name__ == 'CrossectionalExperiment' :
        experiment_class = 'Crossectional Experiment'
        key_attrs = []
        for attr in _base_attrs :
            if hasattr(exp, attr[0]) :
                key_attrs.append(attr)
    elif hasattr(exp, '__class__') and exp.__class__.__name__ == 'LongitudinalExperiment' :
        experiment_class = 'Longitudinal Experiment'
        key_attrs = []
        for attr in _base_attrs :
            if hasattr(exp, attr[0]) :
                key_attrs.append(attr)
    else :
        raise ValueError(f"Unknown experiment class: {exp.__class__.__name__}")
    
    # Start building the HTML
    html_string = f"""
    <div style="margin: 10px 0;">
        <strong>{experiment_class} (seed: {exp._seed})</strong>
        <table border="1" class="dataframe" style="border-collapse: collapse; margin-top: 8px;">
            <thead>
                <tr style="background-color: #f0f0f0;">
                    <th style="padding: 8px; text-align: left; border: 1px solid #ddd; color: #333333;">Parameter</th>
                    <th style="padding: 8px; text-align: left; border: 1px solid #ddd; color: #333333;">Value</th>
                </tr>
            </thead>
            <tbody>
    """
    
    # Add rows for each key attribute
    for attr_name, display_name in key_attrs :
        if hasattr(exp, attr_name) :
            value = getattr(exp, attr_name)
        else :
            value = None
        formatted_value = _format_value(value)
        html_string += f"""
            <tr>
                <td style="padding: 8px; border: 1px solid #ddd; font-weight: bold;">{display_name}</td>
                <td style="padding: 8px; border: 1px solid #ddd;">{formatted_value}</td>
            </tr>
        """
    
    # Add a status row if we can determine the experiment state
    possible_steps = {
        'CrossectionalExperiment' : {
            'Initialized' : {None : '`generate_network()`'},
            'Interaction network generated' : {None : '`generate_matrices()`'},
            'Matrices generated' : {'MicroCRM' : '`make_dynamics()`', 'Lotka_Volterra' : '`make_dynamics()`'},
            'Dynamics generated' : {'MicroCRM' : '`initialize_samples()`', 'Lotka_Volterra' : '`initialize_samples()`'},
            'Samples initialized' : {'MicroCRM' : '`perturbe_taxa()`, `perturbe_resources()`, `run()`', 
                                    'Lotka_Volterra' : '`perturbe_taxa()`, `run()`'},
            'Perturbed' : {'MicroCRM' : '`run()`', 'Lotka_Volterra' : '`run()`'},
            'Runned' : {'MicroCRM' : '`generate_count_table()`', 'Lotka_Volterra' : '`generate_count_table()`'},
            'Completed' : {'MicroCRM' : '---', 'Lotka_Volterra' : '---'}},
        'LongitudinalExperiment' : {
            'Initialized' : {None : '`generate_network()`'},
            'Interaction network generated' : {None : '`generate_matrices()`'},
            'Matrices generated' : {'MicroCRM' : '`make_dynamics()`', 'Lotka_Volterra' : '`make_dynamics()`'},
            'Dynamics generated' : {'MicroCRM' : '`initialize_samples()`', 'Lotka_Volterra' : '`initialize_samples()`'},
            'Samples initialized' : {'MicroCRM' : '`set_perturbations()`, `run()`', 'Lotka_Volterra' : '`set_perturbations()`, `run()`'},
            'Runned' : {'MicroCRM' : '`generate_count_table()`', 'Lotka_Volterra' : '`generate_count_table()`'},
            'Completed' : {'MicroCRM' : '---', 'Lotka_Volterra' : '---'}}
    }
    
    html_string += f"""
                <tr>
                    <td style="padding: 8px; border: 1px solid #ddd; font-weight: bold;">Next steps</td>
                    <td style="padding: 8px; border: 1px solid #ddd;">{possible_steps[exp.__class__.__name__][exp._state][exp._model]}</td>
                </tr>
            </tbody>
        </table>
    </div>
    """
    
    return html_string

def _format_exp_to_str(experiment: 'Experiment') -> str:
    """
    Format the Experiment object to a string for display.
    
    :param experiment: The Experiment object to format.
    :type experiment: Experiment

    :return: String representation of the Experiment.
    :rtype: str
    """
    BOLD = '\033[1m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    RESET = '\033[0m'

    # Define the key attributes to display
    if hasattr(experiment, '__class__') and experiment.__class__.__name__ == 'Experiment' :
        experiment_class = 'Experiment'
        key_attrs = [
            ('model', 'Model'),
            ('num_taxa', 'Number of Species'),
            ('num_samples', 'Number of Samples'),
            ('N', 'N'),
            ('R', 'R'),
            ('count_table', 'Count Table'),
            ('adj', 'Adjacency Matrix'),
            ('T', 'Time Points'),
            ('state', 'Current State')
        ]
    elif hasattr(experiment, '__class__') and experiment.__class__.__name__ == 'CrossectionalExperiment' :
        experiment_class = 'Crossectional Experiment'
        key_attrs = [
            ('model', 'Model'),
            ('num_taxa', 'Number of Species'),
            ('num_samples', 'Number of Samples'),
            ('N', 'N'),
            ('R', 'R'),
            ('count_table', 'Count Table'),
            ('adj', 'Adjacency Matrix'),
            ('state', 'Current State')
        ]
    elif hasattr(experiment, '__class__') and experiment.__class__.__name__ == 'LongitudinalExperiment' :
        experiment_class = 'Longitudinal Experiment'
        key_attrs = [
            ('model', 'Model'),
            ('num_taxa', 'Number of Species'),
            ('num_samples', 'Number of Samples'),
            ('N', 'N'),
            ('R', 'R'),
            ('count_table', 'Count Table'),
            ('adj', 'Adjacency Matrix'),
            ('T', 'Time Points'),
            ('state', 'Current State')
        ]

    # Start building the string
    str_lines = [f"{BOLD}{experiment_class}{RESET} (seed: {experiment._seed})"]
    str_lines.append("=" * (len(str_lines[0]) + 2))
    str_lines.append("Key Attributes:")
    str_lines.append("-" * (len(str_lines[0]) + 2))

    # Add lines for each key attribute
    for attr_name, display_name in key_attrs:
        if hasattr(experiment, attr_name):
            value = getattr(experiment, attr_name)
        else:
            value = None
        formatted_value = _format_value(value)
        str_lines.append(f"\t{display_name}: {formatted_value}")

    possible_steps = {
        'CrossectionalExperiment' : {
            'Initialized': '`generate_network()`',
            'Interaction network generated': '`generate_matrices()`',
            'Matrices generated': '`make_dynamics()`',
            'Dynamics generated': '`initialize_samples()`',
            'Samples initialized': '`perturbe()`, `run()`',
            'Perturbed': '`run()`',
            'Runned': '`sequence()`',
            'Completed': '---'
        },
        'LongitudinalExperiment' : {
            'Initialized': '`generate_network()`',
            'Interaction network generated': '`generate_matrices()`',
            'Matrices generated': '`make_dynamics()`',
            'Dynamics generated': '`initialize_samples()`',
            'Samples initialized': '`perturbe()`, `run()`',
            'Runned': '`sequence()`',
            'Completed': '---'
        }
    }
    str_lines.append(f"\tNext steps: {possible_steps[experiment.__class__.__name__][experiment._state]}")
    str_lines.append("-" * (len(str_lines[0]) + 2))

    return "\n".join(str_lines)

def _format_value(value: Any) -> str:
        if value is None :
            return 'Not initialized'
        elif isinstance(value, (int, float)) :
            return str(value)
        elif isinstance(value, str) :
            return value
        elif isinstance(value, np.ndarray) :
            if value.ndim == 1:
                return f"{value.tolist()}"
            elif value.ndim == 2:
                return f"Array(shape={value.shape})"
            else:
                return f"Array(shape={value.shape})"
        elif isinstance(value, (list, tuple)) :
            if all(isinstance(x, (int, float)) for x in value):
                return f"{value}"
            else:
                return f"List(length={len(value)})"
        elif hasattr(value, '__len__') and not isinstance(value, str):
            try:
                length = len(value)
                return f"{type(value).__name__}(length={length})"
            except:
                return str(type(value).__name__)
        else:
            return str(type(value).__name__)