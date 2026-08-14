from typing import Callable, Optional
from scipy.integrate import solve_ivp, odeint
from rich.logging import RichHandler

import copy
import logging
import numpy as np
import sparse as sp

from .._utils import CustomLogger
from ._utils import _compress_params, _compress_params_cupy
from .._config import PARAMS_DIMS
from .._backend import cp, cps

def _solve(_id:int, y:np.ndarray, t_span:np.ndarray, nt:int,
           params:dict, dydt:Callable, 
           function:str="solve_ivp", solver:str="BDF",
           logger:Optional[str|logging.Logger]=None,
           rng:Optional[np.random.Generator]=None) -> tuple[int, np.ndarray, np.ndarray] :
    """
    Solve the Community ODEs.
    """
    if isinstance(logger, str) :
        handler = RichHandler(rich_tracebacks=True)
        logger = CustomLogger(name=logger, level=logging.INFO, handlers=[handler])
    elif isinstance(logger, logging.Logger) :
        pass
    else :
        logger = logging.getLogger(__name__)
    S, M = params['C'].shape
    Rss = params['Rss'][_id, :] if params['Rss'].ndim == 2 else params['Rss'].reshape((M,))
    params['Rss'] = Rss.copy()
    not_extinct = y > 0
    not_extinct[S:] = True
    usefull_resources = np.zeros(len(y)-S, dtype=bool)
    # Check what resources are produces/consumed by the non-extinct taxa
    for i in np.where(not_extinct[:S])[0] :
        # Consumed resources
        usefull_resources[np.where(params['C'][i,:] != 0)[0]] = True
        # Produced resources
        if isinstance(params['D'], sp.SparseArray) :
            usefull_resources[params['D'].coords[0]] = True
        else :
            usefull_resources[np.where(params['D'][i,:,:] > 0)[0]] = True
    not_extinct[S:] = usefull_resources
    S_compress = np.sum(not_extinct[:S])

    # Compress the model parameters
    y0_compress = y[not_extinct]
    not_extinct_consumers = not_extinct[:S]
    not_extinct_resources = not_extinct[S:]
    par_zip = _compress_params(params=params, dimensions=PARAMS_DIMS['MicroCRM'],
                               not_extinct_consumers=not_extinct_consumers, not_extinct_resources=not_extinct_resources)
    t = np.linspace(t_span[0], t_span[1], nt)

    match function :
        case 'odeint' :
            sol = odeint(func=dydt, y0=y0_compress, t=t, args=(par_zip, S_compress),
                            tfirst=True, mxstep=10000, atol=1e-4, rtol=1e-6)
            traj = np.zeros((np.shape(sol)[0], len(y)))
            traj[:, not_extinct] = sol
        case 'solve_ivp' :
            available_solvers = ['RK23', 'RK45', 'DOP853', 'Radau', 'BDF', 'LSODA']
            if solver not in available_solvers :
                logger.warning(f"Solver <{solver}> not available for 'solve_ivp'. Using default solver <BDF> instead.")
                solver = 'BDF'
            if solver in ['RK23', 'RK45', 'DOP853'] :
                logger.warning(f"Solving the MicroCRM problem is often a stiff problem. The solver you selected <{solver}> is \n \
                                        not suitable for stiff problems. Consider using 'Radau', 'BDF', or 'LSODA' instead.")
            sol = solve_ivp(fun=dydt, t_span=t_span, y0=y0_compress, method=solver, args=(par_zip, S_compress),
                            atol=1e-4, rtol=1e-6)
            if not sol.success :
                logger.warning(f"INTEGRATOR ISSUE : {sol.message}")
            traj = np.zeros((nt, len(y)))
            idx_t = np.linspace(0, len(sol.t)-1, num=nt, dtype=int)
            traj[:, not_extinct] = sol.y.T[idx_t, :]
            t = sol.t[idx_t]
        case 'cvxpy' :
            pass
        case _ :
            raise ValueError(f"Method <{function}> not implemented! Please choose one from: ['odeint', 'solve_ivp']")
    
    traj[traj < 0] = 0
    traj = np.round(traj).astype(np.int64)
    
    # Handle resources that are supplied/present but were compressed during solving
    if params['supply'] == 'external' :
        idx = ~not_extinct_resources & (Rss > 0)
        traj[:, S + np.where(idx)[0]] = Rss[idx]
    elif params['supply'] == 'off' :
        idx = ~not_extinct_resources & (y[S:] > 0)
        traj[:, S + np.where(idx)[0]] = y[S:][idx]

    return _id, t, traj

def _solve_gpu(_id:int, y:np.ndarray, t_span:np.ndarray, nt:int,
               params:dict, params_gpu:dict, compress:bool,
               dydt:Callable, solver:str, zip_function:Callable,
               logger:Optional[logging.Logger]=None,
               rng:Optional[np.random.Generator]=None) -> tuple[int, np.ndarray, np.ndarray] :
    """
    Solve the Community ODEs on GPU.
    """
    S, M = params['C'].shape
    if compress :
        # Compress parameters
        not_extinct = y > 0
        not_extinct[S:] = True
        usefull_resources = np.zeros(M, dtype=bool)

        for i in np.where(not_extinct[:S-1])[0] :
            # Consumed resources
            usefull_resources[np.where(params['C'][i,:] != 0)[0]] = True
            # Produced resources
            if isinstance(params['D'], sp.SparseArray) :
                usefull_resources[params['D'].coords[0]] = True
            else :
                usefull_resources[np.where(params['D'][i,:,:] > 0)[0]] = True
        not_extinct[S:] = usefull_resources
        S_compress = int(np.sum(not_extinct[:S]))
        
        y0_compress = y[not_extinct]    # compress state vector
        not_extinct_consumers = not_extinct[:S]
        not_extinct_resources = not_extinct[S:]
        params_to_zip = copy.deepcopy(params_gpu)
        params_to_zip['Rss'] = params_gpu['Rss'][_id, :] if params_gpu['Rss'].ndim == 2 else params_gpu['Rss']     # Need to select the sample perturbations
        par_zip = zip_function(params=params_to_zip, dimensions=PARAMS_DIMS['MicroCRM'].copy(),
                               not_extinct_consumers=not_extinct_consumers, not_extinct_resources=not_extinct_resources)
    else :
        par_zip = params_gpu                                        # No need to copy
        params_to_zip['Rss'] = params_gpu['Rss'][_id, :] if params_gpu['Rss'].ndim == 2 else params_gpu['Rss']     # Need to select the sample perturbations
        S_compress = S
        not_extinct = np.full(y.shape, True, dtype=bool)

    available_solvers = ['RK23', 'RK45', 'DOP853', 'Radau', 'BDF', 'LSODA']
    if solver not in available_solvers :
        logger.warning(f"Solver <{solver}> not available for 'solve_ivp'. Using default solver <BDF> instead.")
        solver = 'BDF'
    if solver in ['RK23', 'RK45', 'DOP853'] :
        logger.warning(f"Solving the MicroCRM problem is often a stiff problem. The solver you selected <{solver}> is \n \
                                not suitable for stiff problems. Consider using 'Radau', 'BDF', or 'LSODA' instead.")
    sol = solve_ivp(fun=dydt, t_span=t_span, y0=y0_compress, method=solver, args=(par_zip, S_compress),
                    atol=1e-4, rtol=1e-6)
    if not sol.success :
        logger.warning(f"INTEGRATOR ISSUE : {sol.message}")

    traj = np.zeros((nt, len(y)))
    idx_t = np.linspace(0, len(sol.t)-1, num=nt, dtype=int)
    traj[:, not_extinct] = sol.y.T[idx_t, :]
    traj[traj < 0] = 0
    traj = np.round(traj).astype(np.int64)
    t = sol.t[idx_t]

    # Handle resources that are supplied/present but were compressed during solving
    if params['supply'] == 'external' :
        tmp_Rss = params_gpu['Rss'][_id, :] if params_gpu['Rss'].ndim == 2 else params_gpu['Rss']
        tmp_Rss = tmp_Rss.get() if isinstance(tmp_Rss, cp.ndarray) else tmp_Rss
        idx = ~not_extinct_resources & (tmp_Rss > 0)
        corrected_R = tmp_Rss[idx]
    elif params['supply'] == 'off' :
        idx = ~not_extinct_resources & (y[S:] > 0)
        corrected_R = y[S:][idx]
    else :
        idx = [False]
        corrected_R = np.array([])
    traj[:, S + np.where(idx)[0]] = corrected_R

    return t, traj

"""
@eqx.filter_jit
def _run_gpu_dfx(model, y0, t, solver) :
    term = dfx.ODETerm(model)
    saveat = dfx.SaveAt(ts=t)
    controller = dfx.PIDController(rtol=1e-8, atol=1e-8)
    sol = dfx.diffeqsolve(term, solver,
                          t0=t[0], t1=t[-1], dt0=None, 
                          y0=y0, saveat=saveat, stepsize_controller=controller,
                          max_steps=100_000, throw=False)

    return sol
"""
