def rhs(t, y, params, S) :
    import numpy as np
    def sigma(R, params) :
        opt = {'linear' : lambda R,params : params['C'] * R,
                'monod' : lambda R,params : params['C'] * R / (1 + params['C'] * R / params['sigma_max']),
                'hill' : lambda R,params : (params['C'] * R) ** params['nhill'] / (1 + (params['C'] * R) ** params['nhill'] / params['sigma_max'])}
        v_in = opt[params['intake']](R, params)
        idx = (np.sum(v_in, axis=0) > R) & (R > 0)
        v_in[:, idx] = (v_in[:, idx] / np.sum(v_in[:, idx], axis=0)) * R[idx]
        return v_in

    u = {'independent' : lambda x,params : 1.,
            'limiting' : lambda x,params : np.where(x==0, 0, np.min(np.where(x==0, np.inf, x), axis=1, keepdims=True) / x),
            'energy' : lambda x,params : (((params['w'] * x) ** params['nreg']).T / np.sum((params['w'] * x) ** params['nreg'], axis=1)).T,
            'mass' : lambda x,params : ((x ** params['nreg']).T / np.sum(x ** params['nreg'], axis=1)).T
        }
    h = {'off' : lambda R,params: 0.,
            'external' : lambda R,params : (params['Rss'] - R) / params['tau'],
            'self-renewing' : lambda R,params : params['r'] * R * (params['Rss'] - R),
            'predator' : lambda R,params : params['r'] * R * (params['Rss'] - R) - params['u'] * R
            }

    ## Define fluxes
    v_in = lambda R,params : u[params['regulation']](params['C']*R,params) * sigma(R,params)
    J_in = lambda v_in_array,params : params['E'] * params['w'] * v_in_array
    v_out = lambda v_in_array,params : params['l'] * np.sum(np.transpose(params['D'], axes=(0, 2, 1)) * (params['w'] * v_in_array)[:, :, np.newaxis], axis=1) / params['w']
    J_growth = lambda J_in_array,params : (1 - params['l']) * J_in_array

    def dNdt(N, J_in_array, params) :
        dN = params['g'] * N * (np.sum(J_growth(J_in_array, params), axis=1) - params['m'])
        idx = (N + dN) < 0
        dN[idx] = -N[idx]
        return dN
    def dRdt(N, R, v_in_array, params) :
        return h[params['supply']](R, params) - (v_in_array.T).dot(N) + ((v_out(v_in_array, params)).T).dot(N)

    y[y < 0] = 0.0
    v_in_array = v_in(y[S:], params)
    J_in_array = J_in(v_in_array, params)
    return np.hstack([dNdt(y[:S], J_in_array, params),
                      dRdt(y[:S], y[S:], v_in_array, params)])
