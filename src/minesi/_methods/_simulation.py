import time
import logging
from typing import TYPE_CHECKING, Optional, Callable

import numpy as np

# DEPRECATED MODULE

def _run_wrapper(id_community:int, id_run:int,
                 params:dict, model:str, y0:np.ndarray, dydt:Callable,
                 T:np.ndarray, nt:int, seed:int,
                 check_steady_state:bool, steady_state_threshold:float,
                 function:str, solver:str,
                 logger:Optional[logging.Logger]=None,
                 rng:Optional[np.random.Generator]=None) -> 'Community' :
    """
    Wrapper to run the Community simulations in different processes.

    :param community: The community to run.
    :type community: Community
    :param params_dims: The parameters and dimensions for the simulation.
    :type params_dims: dict
    :param id_run: The identifier for the run.
    :type id_run: int
    :param function: The function to use for solving the ODEs.
    :type function: str
    :param solver: The solver to use for the ODEs.
    :type solver: str

    :return: The Community instance after simulation.
    :rtype: Community
    """
    # Initialize the community instance
    from ..core import Community

    num_taxa, num_resources = params['C'].shape
    params['Rss'] = params['Rss'][id_community, :] if params['Rss'].ndim == 2 else params['Rss'].reshape((num_resources,))
    community = Community(S=num_taxa, model=model, y0=y0, matrices=None, seed=seed, 
                          params=params, dydt=dydt, T=T, nt=nt, experiment=True, id=id_community,
                          logger=logger)

    community.run(id_run=id_run, function=function, solver=solver)

    # Check if the community reached a steady state
    if check_steady_state :
        if not _at_steady_state(y_traj=community.y_traj, rtol=steady_state_threshold) :
            logger.info('Community did not reach a steady state in the provided time span, continuining simulation untils steady state is reached')
            k = 0
            while not _at_steady_state(y_traj=community.y_traj, rtol=steady_state_threshold) and k < 10 :
                community.T[1] *= 2  # Double the time span
                t, traj = community._solve(t_span=(community.T[0], community.T[1]), function=function, solver=solver)
                community.t = np.concatenate((community.t, community.t[-1] + t))
                community.y = np.round(traj[-1, :]).astype(np.int64)
                community.y_traj = np.concatenate((community.y_traj, traj[:, :]), axis=0)
                k += 1
    return community._id, community

def _run_long_wrapper(id_community:int, id_run:int,
                      params:dict, model:str, y0:np.ndarray, dydt:Callable,
                      T:np.ndarray, nt:int, seed:int,
                      function:str, solver:str,
                      logger:Optional[logging.Logger]=None,
                      rng:Optional[np.random.Generator]=None) -> 'Community' :
    """
    Wrapper to run the Community simulations.
    """
    # Initialize the community instance
    from ..core import Community

    num_taxa, num_resources = params['C'].shape
    params['Rss'] = params['Rss'][id_community, :] if params['Rss'].ndim == 2 else params['Rss'].reshape((num_resources,))
    community = Community(S=num_taxa, model=model, y0=y0, matrices=None, seed=seed, 
                          params=params, dydt=dydt, T=T, nt=nt, experiment=True, id=id_community,
                          logger=logger)
    
    community.run(id_run=id_run, function=function, solver=solver)

    return community._id, community

def _solve_wrapper(community:'Community', t_span:tuple[float],
                   function:str='solve_ivp', solver:str='BDF') -> tuple[np.ndarray, np.ndarray] :
    """
    Wrapper to solve the Community ODEs.
    """
    return community._id, *community._solve(t_span=t_span, function=function, solver=solver)

def _at_steady_state(y_traj:np.ndarray, rtol=0.001) -> bool :
    """
    Check if the community has reached a steady state, returns True if all the taxa and all the
    resources have reached the stady state (absolute difference between the last point below a certain threshold).

    :param y_traj: The trajectory of state vector.
    :type y_traj: np.ndarray

    :return: True if the community is in steady state, False otherwise.
    :rtype: bool
    """
    return np.all(np.isclose(y_traj[-2], y_traj[-1], rtol=rtol))