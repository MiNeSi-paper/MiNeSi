import numpy as np

# in the fitness calculation we could use the R* value from Tilman 1982. This is the lowest resource level that allows a population to persist.
# and in terms represents the overall fitness of a species. Of course it depends on the initial abudnace of the species. So we could compute R* at the beginning
# with the initial abundances and then use it to compute the fitness.

# In Chesson 1990 the fitness of a species is defined as k_i = sum_alpha C_{i alpha} * w_alpha * Rss_alpha - m_i

def _fitness(params) :
    """
    Compute the fitness of the species in isolation based on the environment (represented by the model parameters).
    """
    S, M = params['C'].shape
    
    # Define functions
    u = {'independent' : lambda x,params : 1.,
         'limiting' : lambda x,params : np.where(x==0, 0, np.min(np.where(x==0, np.inf, x), axis=1, keepdims=True) / x),
         'energy' : lambda x,params : (((params['w'] * x) ** params['nreg']).T / np.sum((params['w'] * x) ** params['nreg'], axis=1)).T,
         'mass' : lambda x,params : ((x ** params['nreg']).T / np.sum(x ** params['nreg'], axis=1)).T
        }
    def sigma(R, params) :
        opt = {'linear' : lambda R,params : params['C'] * R,
               'monod' : lambda R,params : params['C'] * R / (1 + params['C'] * R / params['sigma_max']),
               'hill' : lambda R,params : (params['C'] * R) ** params['nhill'] / (1 + (params['C'] * R) ** params['nhill'] / params['sigma_max'])}
        v_in = opt[params['intake']](R, params)
        idx = (np.sum(v_in, axis=0) > R) & (R > 0)
        v_in[:, idx] = (v_in[:, idx] / np.sum(v_in[:, idx], axis=0)) * R[idx]
        return v_in
    
    # Compute growth rate over resources
    R_values = np.arange(0, 1000, 1)
    R_star = np.zeros(shape=(S,), dtype=float)
    for taxon in range(S) :
        for r_i in range(len(R_values)) :
            R_temp = np.full(shape=(M,), fill_value=R_values[r_i])
            v_in_array = u[params['regulation']](R_temp*params['C'], params) * sigma(R_temp, params)
            J_in_array = params['E'][taxon, :] * params['w'] * v_in_array[taxon, :]
            J_growth_array = (1 - params['l']) * J_in_array
            gr = (np.sum(J_growth_array) - params['m'][taxon]) / params['g']
            if gr > 0 :
                R_star[taxon] = R_values[r_i]
                break
    
    return R_star

#def _fitness(y, params, S) :
#    """
#    Compute the fitness of the species in isolation based on the environment (represented by the model parameters).
#    """
#    N = y[:S]
#    R = y[S:]
#    
#    if params['supply'] == 'off' :
#        fitness = np.sum(params['E'] * params['C'] * R, axis=1)
#    elif params['supply'] == 'external' :
#        fitness = np.sum(params['E'] * params['C'] * params['Rss'], axis=1)
#    else :
#        fitness = None
#    
#    return fitness

def _jacobian_exact(t, y, params, S) :
    """
    Compute the Jacobian of the system of ODEs defined by dydt.
    
    Parameters:
    - t: Current time (not used in this implementation).
    - y: Current state vector.
    - params: Parameters for the model.
    - S: Number of species.
    
    Returns:
    - J: Jacobian matrix.
    """

    sigma = {'linear' : lambda R,params : params['C'] * R,                                                                                 
             'monod' : lambda R,params : params['C'] * R / (1 + params['C'] * R / params['sigma_max']),                                   
             'hill' : lambda R,params : (params['C'] * R) ** params['nhill'] / (1 + (params['C'] * R) ** params['nhill'] / params['sigma_max'])
            }
    dsigmadR = {'linear' : lambda R,params : params['C'],
                'monod' : lambda R,params : ((params['sigma_max'] + params['C'] * R) * (params['sigma_max'] * params['C']) - (params['sigma_max'] * params['C'] ** 2 * R)) / (params['sigma_max'] + params['C'] * R) ** 2,
                'hill' : lambda R,params : ((params['sigma_max'] + (params['C'] * R) ** params['nhill']) * params['sigma_max'] * params['nhill'] * (params['C'] * params['R']) ** (params['nhill'] - 1) \
                                           - (params['sigma_max'] * params['nhill'] * (params['C'] * R) ** (2 * params['nhill'] - 1))) / (params['sigma_max'] + (params['C'] * params['R'] ** params['hill'])) ** 2
               }
    u = {'independent' : lambda x,params : 1.,
         'energy' : lambda x,params : (((params['w'] * x) ** params['nreg']).T / np.sum((params['w'] * x) ** params['nreg'], axis=1)).T,
         'mass' : lambda x,params : ((x ** params['nreg']).T / np.sum(x ** params['nreg'], axis=1)).T
        }
    h = {'off' : lambda R,params: 0.,
         'external' : lambda R,params : (params['R0'] - R) / params['tau'],
         'self-renewing' : lambda R,params : params['r'] * R * (params['R0'] - R)
        }
    dhdR = {'off' : lambda R,params: 0.,
            'external' : lambda R,params : - 1 / params['tau'],
            'self-renewing' : lambda R,params : params['r'] * params['R0'] - 2 * params['r'] * R
            }

    N = y[:S]
    R = y[S:]
    M = R.shape[0]
    
    v_in = u[params['regulation']](params['C'] * R, params) * sigma[params['intake']](R, params)
    v_out = params['l'] * np.sum(np.transpose(params['D'], axes=(0, 2, 1)) * (params['w'] * v_in)[:, :, np.newaxis], axis=1) / params['w']
    dsigma = dsigmadR[params['intake']](R, params)

    J = np.zeros((len(y), len(y)))
    # Derivative of the first S functions respect to N
    J[:S, :S] = np.diag(params['g'] * np.sum(params['E'] * (1 - params['l']) * params['w'] * v_in, axis=1) - params['m'])

    # Derivative of the first S functions respect to R
    J[:S, S:] = (params['g'] * N)[:, np.newaxis] * params['E'] * (1 - params['l']) * params['w'] * dsigma

    # Derivative of the last M functions respect to N
    J[S:, :S] = -v_in.T + v_out.T

    # Derivative of the last M functions respect to R

    J[S:, S:] = np.diag(dhdR[params['supply']](R, params) - dsigma.T.dot(N)) + (np.sum(np.transpose(params['D'], axes=(0, 2, 1)) * (dsigma.T.dot(N) * params['w'])[np.newaxis, :, np.newaxis], axis=0) * params['l'] / params['w']).T

    return J

def _jacobian_jax(t, y, params, S) :
    """
    Compute the Jacobian of the system of ODEs using JAX automatic differentiation.
    
    Parameters:
    - t: Current time (not used in this implementation).
    - y: Current state vector.
    - params: Parameters for the model.
    - S: Number of species.
    
    Returns:
    - J: Jacobian matrix.
    """

    def sigma(R, params) :
        def linear_intake(R, params) :
            return params['C'] * R
        
        def monod_intake(R, params) :
            return params['C'] * R / (1 + params['C'] * R / params['sigma_max'])
        
        def hill_intake(R, params) :
            return (params['C'] * R) ** params['nhill'] / (1 + (params['C'] * R) ** params['nhill'] / params['sigma_max'])

        intake_type = params['intake']  # Assume this is an integer: 0=linear, 1=monod, 2=hill
        v_in = lax.switch(intake_type, [linear_intake, monod_intake, hill_intake], R, params)

        sum_v_in = jnp.sum(v_in, axis=0, keepdims=True)
        R_expanded = R[jnp.newaxis, :]
        idx = (sum_v_in > R_expanded) & (R_expanded > 0)
        normalized_v_in = jnp.where(sum_v_in > 0, v_in / sum_v_in, v_in)
        v_in = jnp.where(idx, normalized_v_in * R_expanded, v_in)
        
        return v_in
    
    def u_regulation(x, params) :
        def independent_reg(x, params):
            return jnp.ones_like(x)
        
        def energy_reg(x, params) :
            weighted_x = params['w'] * x
            powered = weighted_x ** params['nreg']
            return (powered.T / jnp.sum(powered, axis=1, keepdims=True).T).T
        
        def mass_reg(x, params) :
            powered = x ** params['nreg']
            return (powered.T / jnp.sum(powered, axis=1, keepdims=True).T).T
        
        reg_type = params['regulation']  # Assume integer: 0=independent, 1=energy, 2=mass
        return lax.switch(reg_type, [independent_reg, energy_reg, mass_reg], x, params)
    
    def h_supply(R, params) :
        def off_supply(R, params) :
            return jnp.zeros_like(R)
        
        def external_supply(R, params) :
            return (params['Rss'] - R) / params['tau']
        
        def self_renewing_supply(R, params) :
            return params['r'] * R * (params['Rss'] - R)
        
        supply_type = params['supply']  # Assume integer: 0=off, 1=external, 2=self-renewing, 3=predator
        return lax.switch(supply_type, [off_supply, external_supply, self_renewing_supply], R, params)

    v_in = lambda R,params : u_regulation(params['C'] * R, params) * sigma(R, params)
    J_in = lambda v_in_array,params : params['E'] * params['w'] * v_in_array
    v_out = lambda v_in_array,params : params['l'] * jnp.sum(jnp.transpose(params['D'], axes=(0, 2, 1)) * (params['w'] * v_in_array)[:, :, jnp.newaxis], axis=1) / params['w']
    J_growth = lambda J_in_array,params : (1 - params['l']) * J_in_array

    def dNdt(N, J_in_array, params) :
        dN = params['g'] * N * (jnp.sum(J_growth(J_in_array, params), axis=1) - params['m'])
        dN = jnp.where((N + dN) < 0, -N, dN)
        return dN
    
    def dRdt(N, R, v_in_array, params) :
        return h_supply(R, params) - jnp.dot(v_in_array.T, N) + jnp.dot(v_out(v_in_array, params).T, N)
    
    def dydt(y, params, S) :
        N = y[:S]
        R = y[S:]
        v_in_array = v_in(R, params)
        J_in_array = J_in(v_in_array, params)
        
        return jnp.concatenate([dNdt(N, J_in_array, params),
                                dRdt(N, R, v_in_array, params)])

    # Compute Jacobian using JAX automatic differentiation
    jacobian_func = jacfwd(lambda y_arg: dydt(y_arg, params, S))
    J = jacobian_func(y.astype(jnp.float64))
    
    return J