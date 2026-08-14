import numpy as np
import cvxpy as cvx

def solve_mcrm_equilibrium(S, M, w, C, m, R0, tau, nu, max_iters=100, tol=1e-5):
    """
    Finds R* and N* for a Cross-feeding MCRM.
    
    Parameters:
    S, M : int, number of species and resources
    w    : array (M), resource weights/energy
    C    : matrix (S, M), consumption preferences
    m    : array (S), maintenance costs
    R0   : array (M), background supply
    tau  : array (M), supply time constants
    nu   : matrix (S, M), production coefficients (assumed matrix form for sum_i N_i nu_i_beta)
    """
    
    # 1. Initialize N* (e.g., small positive numbers)
    N_current = np.ones(S) * 0.1
    
    # Define CVXPY variables for R*
    R_star = cvx.Variable(M)
    
    # Define Parameters for the loop (so we don't rebuild the problem every time)
    R_ss_param = cvx.Parameter(M, nonneg=True)
    
    # 2. Set up the Convex Problem
    # The term: sum( w * (R_ss * ln(R_ss/R) - R_ss + R) )
    # CVXPY's kl_div(x, y) implements: x * log(x/y) - x + y
    objective = cvx.Minimize(cvx.sum(cvx.multiply(w, cvx.kl_div(R_ss_param, R_star))))
    
    # Constraints
    # Consumer growth: sum(w * C * R) <= m
    # Note: In equilibrium, species with N > 0 must satisfy this with equality.
    # Species with N = 0 satisfy it with inequality (< m).
    # This is exactly the complementary slackness condition handled by convex duality.
    growth_constraints = [C @ cvx.multiply(w, R_star) <= m]
    
    # Positivity
    positivity_constraints = [R_star >= 1e-9] # Avoid log(0)
    
    problem = cvx.Problem(objective, growth_constraints + positivity_constraints)

    # 3. Iterative Loop (Self-Consistency)
    for k in range(max_iters):
        
        # A. Calculate Effective Supply R_ss based on current N
        # Equation: R^ss_alpha = R^0_alpha + tau_alpha + sum_i(N_i * nu_i_alpha)
        # Assuming `nu` is shaped such that we sum over consumers i
        production_term = N_current @ nu 
        R_ss_val = R0 + tau + production_term
        
        # Ensure R_ss is strictly positive for KL divergence
        R_ss_val = np.maximum(R_ss_val, 1e-9)
        
        # Pass value to CVXPY parameter
        R_ss_param.value = R_ss_val
        
        # B. Solve the minimization problem
        try:
            problem.solve(solver=cvx.SCS, eps=1e-6) # SCS or ECOS are good choices
        except cvx.SolverError:
            print("Solver failed at iteration", k)
            break
            
        if problem.status != 'optimal':
            print(f"Optimization not optimal: {problem.status}")
            break

        # C. Extract new N* from Dual Variables
        # The dual variable for the constraint (C w R <= m) corresponds to N*
        N_new = growth_constraints[0].dual_value
        
        # D. Check Convergence
        diff = np.linalg.norm(N_new - N_current)
        if diff < tol:
            print(f"Converged in {k} iterations.")
            return R_star.value, N_new
            
        # Update N (with some damping/mixing if necessary to prevent oscillations)
        # Simple update: N_current = N_new
        # Damped update (often more stable):
        alpha = 0.5
        N_current = alpha * N_new + (1 - alpha) * N_current

    print("Max iterations reached without full convergence.")
    return R_star.value, N_new



def _EM_solver(y0:np.ndarray, params:dict,
               tol:float=1e-7, alpha:float=0.5,
               shift_size:int=1, eps:float=1e-20,
               Rss_0:int=10, max_iters:int=1000) -> tuple[np.ndarray, np.ndarray, bool] :
    """
    Solves the EM problem for the given parameters.
    """

    S = params['S']
    M = len(y0) - S
    
    assert params['supply'] == 'external', "EM solver only works for external supply!"
    assert np.allclose(params['E'], params['E'][0, :]), "EM solver only works for uniform E across species!"
    e = params['E'][0, :]
    m = params['m'].reshape((S,1))
    nu = params['C'] * e * (1 - params['l'])
    Rss_0 = Rss_0 if Rss_0.ndim != 0 else Rss_0*np.ones((M,))

    Rf = np.inf
    Rf_old = 0
    k=0
    ncyc=0
    Delta = 1
    Delta_old = 1
    filed = False

    R_star = cvx.Variable(shape=(M,1), name='R_star')
    R_ss = cvx.Parameter(shape=(M,1), name='R_ss')
    obj = cvx.Minimize(cvx.sum(cvx.multiply(e, cvx.kl_div(R_ss, R_star))))
    constraints = [nu @ R_star <= m, R_star >= 1e-9]
    prob = cvx.Problem(obj, constraints)

    while np.linalg.norm(Rf_old - Rf) > tol and k < max_iters :
        Rss_val = Rss_0 + nu.T @ (Rf.reshape((M,1)) * e.reshape((M,1)))     # TODO update with correct formula from _dynamics.py
        Rss_val = np.sqrt(Rss_val ** 2 + eps)   # trick to ensure positivity and avoid log(0) issues
        R_ss.value = Rss_val
        try :
            prob.solve(solver=cvx.ECOS, abstol=1e-8, reltol=1e-8,
                       warm_start=True, verbose=False, max_iters=5000)
            Rf_old = Rf
            Nf = constraints[0].dual_value[0:S].reshape(S)
            Rf = R_star.value.reshape(M)

            # Update Rss_val


        except cvx.SolverError :
            shift = shift_size * np.random.randn(M)
            R0t = np.abs(R0t + shift)

def _EM_solver_old(y0:np.ndarray, params:dict,
               tol:float=1e-7, alpha:float=0.5,
               shift_size:int=1, eps:float=1e-20,
               R0t_0:int=10, max_iters:int=1000) -> tuple[np.ndarray, np.ndarray, bool] : 
    """
    Solves the EM problem for the given parameters.
    """

    S = params['S']
    M = len(y0) - S
    
    filed = False
    assert params['supply'] == 'external', "EM solver only works for external supply!"
    assert np.allclose(params['E'], params['E'][0, :]), "EM solver only works for uniform E across species!"
    e = params['E'][0, :]

    #Make Q matrix and effective weight vector
    w_mat = np.kron(np.ones((M,1)), np.ones((1,M)) * e)
    Q = np.eye(M) - params['l'] * params['D'] * w_mat / (w_mat.T)       # modify because D is a tensor
    Qinv = np.linalg.inv(Q)
    Qinv_aa = np.diag(Qinv)
    w = Qinv_aa * (1 - params['l']) * e / params['tau']     # by product effect on intrinsic equilibrium point of the resources
    Qinv = Qinv - np.diag(Qinv_aa)

    nu = params['C'] * e * (1 - params['l']) / w
    m = params['m'].reshape((S,1))
    R0t = R0t_0 if R0t_0.ndim != 0 else R0t_0*np.ones((M,))

    Rf = np.inf
    Rf_old = 0
    k=0
    ncyc=0
    Delta = 1
    Delta_old = 1

    while np.linalg.norm(Rf_old - Rf) > tol and k < max_iters :
        try :
            wR = cvx.Variable(shape=(M,1)) #weighted resources --> R*
    
            #Need to multiply by w to get properly weighted KL divergence
            R0t = np.sqrt(R0t ** 2 + eps)
            wR0 = (R0t * w).reshape((M,1))

            #Solve
            obj = cvx.Minimize(cvx.sum(cvx.kl_div(wR0, wR)))
            constraints = [nu @ wR <= m, wR >= 0]
            prob = cvx.Problem(obj, constraints)
            prob.solver_stats
            prob.solve(solver=cvx.ECOS, abstol=1e-8, reltol=1e-8,
                       warm_start=True, verbose=False, max_iters=5000)

            #Record the results
            Rf_old = Rf
            Nf = constraints[0].dual_value[0:S].reshape(S)
            Rf = wR.value.reshape(M) / w

            #Update the effective resource concentrations
            R0t_new = params['R0'] + Qinv.dot((params['R0'] - Rf) / params['tau']) * (params['tau'] / Qinv_aa)
            Delta_R0t = R0t_new - R0t
            R0t = R0t + alpha * Delta_R0t
            
            Delta_old = Delta
            Delta = np.linalg.norm(Rf_old - Rf)

        except:
            #If optimization fails, try new R0t
            shift = shift_size * np.random.randn(M)
            R0t = np.abs(R0t + shift)

        k+=1
        #Check for limit cycle
        if np.isfinite(Delta) and Delta > tol and np.abs(Delta - Delta_old) < 0.1 * tol :
            ncyc += 1
        if ncyc > 10 :
            k = max_iters

    if k == max_iters:
        print('Maximum iterations exceeded. Try decreasing alpha to improve convergence.')      # logging
        failed = True

    return Rf, Nf, failed

def _EM_solver(y0:np.ndarray, params:dict,
               tol:float=1e-7, alpha:float=0.5,
               shift_size:int=1, eps:float=1e-20,
               R0t_0:int=10, max_iters:int=1000) -> tuple[np.ndarray, np.ndarray, bool] : 
    """
    Solves the EM problem for the given parameters.
    """

    S = params['S']
    M = len(y0) - S
    
    filed = False
    assert params['supply'] == 'external', "EM solver only works for external supply!"
    assert np.allclose(params['E'], params['E'][0, :]), "EM solver only works for uniform E across species!"
    e = params['E'][0, :]

    #Make Q matrix and effective weight vector
    w_mat = np.kron(np.ones((M,1)), np.ones((1,M)) * e)
    Q = np.eye(M) - params['l'] * params['D'] * w_mat / (w_mat.T)       # modify because D is a tensor
    Qinv = np.linalg.inv(Q)
    Qinv_aa = np.diag(Qinv)
    w = Qinv_aa * (1 - params['l']) * e / params['tau']     # by product effect on intrinsic equilibrium point of the resources
    Qinv = Qinv - np.diag(Qinv_aa)

    nu = params['C'] * e * (1 - params['l']) / w
    m = params['m'].reshape((S,1))
    R0t = R0t_0 if R0t_0.ndim != 0 else R0t_0*np.ones((M,))

    Rf = np.inf
    Rf_old = 0
    k=0
    ncyc=0
    Delta = 1
    Delta_old = 1

    while np.linalg.norm(Rf_old - Rf) > tol and k < max_iters :
        try :
            wR = cvx.Variable(shape=(M,1)) #weighted resources --> R*
    
            #Need to multiply by w to get properly weighted KL divergence
            R0t = np.sqrt(R0t ** 2 + eps)
            wR0 = (R0t * w).reshape((M,1))

            #Solve
            obj = cvx.Minimize(cvx.sum(cvx.kl_div(wR0, wR)))
            constraints = [nu @ wR <= m, wR >= 0]
            prob = cvx.Problem(obj, constraints)
            prob.solver_stats
            prob.solve(solver=cvx.ECOS, abstol=1e-8, reltol=1e-8,
                       warm_start=True, verbose=False, max_iters=5000)

            #Record the results
            Rf_old = Rf
            Nf = constraints[0].dual_value[0:S].reshape(S)
            Rf = wR.value.reshape(M) / w

            #Update the effective resource concentrations
            R0t_new = params['R0'] + Qinv.dot((params['R0'] - Rf) / params['tau']) * (params['tau'] / Qinv_aa)
            Delta_R0t = R0t_new - R0t
            R0t = R0t + alpha * Delta_R0t
            
            Delta_old = Delta
            Delta = np.linalg.norm(Rf_old - Rf)

        except:
            #If optimization fails, try new R0t
            shift = shift_size * np.random.randn(M)
            R0t = np.abs(R0t + shift)

        k+=1
        #Check for limit cycle
        if np.isfinite(Delta) and Delta > tol and np.abs(Delta - Delta_old) < 0.1 * tol :
            ncyc += 1
        if ncyc > 10 :
            k = max_iters

    if k == max_iters:
        print('Maximum iterations exceeded. Try decreasing alpha to improve convergence.')      # logging
        failed = True

    return Rf, Nf, failed