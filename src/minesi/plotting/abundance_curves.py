import numpy as np

import matplotlib.pyplot as plt

from ..core import Experiment, CrossectionalExperiment, LongitudinalExperiment, _STATES_ORDERS
from ._basics import style, _handle_figure

@style()
def fisher_log(exp:Experiment, samples:list=None,
               save:bool|str=False, show:bool=True) -> tuple[plt.Figure, plt.Axes] :
    """
    Plot the Fisher log abundance curves of the Experiment.
    """
    # TODO
    if isinstance(exp, CrossectionalExperiment) :
        for sample in samples :
            S_obs = np.count_nonzero(exp.count_table[:, sample])
            alpha = - S_obs / np.log(1)
    if isinstance(exp, LongitudinalExperiment) :
        pass