import logging
import itertools
from typing import Optional
from collections import defaultdict

import numpy as np
import sparse as sp
import networkx as nx

## MiCRM+ model matrices

def _make_micrm_matrices(adj:np.ndarray, format:str, motifs:bool, motifs_params:dict,
                         hard_mem_quota:float,
                         energy_resource_method:str, energy_resource_method_params:dict,
                         energy_taxa_method:Optional[str], energy_taxa_method_params:dict,
                         consumer_method:str, consumer_method_params:dict,
                         metabolic_method:str, metabolic_method_params:dict,
                         logger:Optional[logging.Logger]=None,
                         rng:Optional[np.random.Generator]=None) -> tuple[dict[np.ndarray, np.ndarray, np.ndarray]] :
    """
    Make the MiCRM+ model matrices based on the adjacency matrix.
    """
    S = adj.shape[0]
    Me, M = _me_association(adj, cliques=motifs, cliques_method=motifs_params['cliques_method'])
    Ms, reactions = _ms_association(M, adj, Me)

    # Determine the format of the matrices
    nnz_C = np.count_nonzero(Ms[:, :, 0])
    nnz_D = np.sum(np.sum(Ms[:, :, 1] == 1, axis=0) * np.sum(Ms[:, :, 0] == 1, axis=0))
    size_C = S * M
    size_D = S * M * M
    dense_mem = (size_D * np.dtype(np.float64).itemsize / (1024. ** 3)) + (size_C * np.dtype(np.float64).itemsize / (1024. ** 3)) * 2
    if dense_mem < hard_mem_quota :
        if format == 'auto' :
            sparsity_C = 1 - (nnz_C / size_C)
            sparsity_D = 1 - (nnz_D / size_D)
            if sparsity_C > .7 and sparsity_D > .7 :
                format = 'sparse'
            else :
                format = 'dense'
        logger.info(f"Using <{format}> format for MiCRM+ matrices")
    else :
        if format == 'dense' :
            logger.warning(f"Memory usage of the dense format ({dense_mem:.2f} GB) exceeds the hard memory quota ({hard_mem_quota:.2f} GB). Switching to sparse format.")
        elif format == 'auto' :
            logger.info(f"Memory usage of the dense format ({dense_mem:.2f} GB) exceeds the hard memory quota ({hard_mem_quota:.2f} GB). Using sparse format.")
        format = 'sparse'

    E = _energy_conversion(Ms=Ms, format=format,
                           method_resource=energy_resource_method,
                           method_params_resources=energy_resource_method_params,
                           method_taxa=energy_taxa_method,
                           method_params_taxa=energy_taxa_method_params,
                           logger=logger, rng=rng)

    C = _consumer_preferences(Ms=Ms, format=format,
                              method=consumer_method,
                              method_params=consumer_method_params,
                              logger=logger, rng=rng)
    D = _metabolic_rules(Ms=Ms, format=format, nnz=nnz_D,
                         method=metabolic_method,
                         method_params=metabolic_method_params,
                         logger=logger, rng=rng)
    
    logger.info(f"Matrices generated with shape: C: {C.shape}, D: {D.shape}, E: {E.shape}")
                
    return {'C': C, 'D': D, 'E': E}, format, _edge_list_from_me(Me=Me, adj=adj), reactions

## Lotka Volterra model matrices

def _make_LV_matrices(adj:np.ndarray, format:str,
                   soft_mem_quota:float, hard_mem_quota:float,
                   alpha_range:tuple[float, float],
                   auto_reg:float,
                   logger:Optional[logging.Logger]=None,
                   rng:Optional[np.random.Generator]=None) -> np.ndarray :
    """
    This function creates the alpha matrix for the Lotka Volterra model based on the adjacency matrix.
    """
    S = adj.shape[0]
    
    # Determine the format of the matrices
    nnz = np.count_nonzero(adj)
    size = S ** 2
    dense_mem = size * np.dtype(np.float64).itemsize / (1024. ** 3)
    if dense_mem > soft_mem_quota and dense_mem < hard_mem_quota :
        if format == 'auto' :
            sparsity = 1 - (nnz / size)
            if sparsity > .7 :
                logger.info('Using sparse format for model matrices')
                format = 'sparse'
            else :
                logger.info('Using dense format for model matrices')
                format = 'dense'
    elif dense_mem > hard_mem_quota :
        if format == 'dense' or format == 'auto' :
            logger.warning(f"Memory usage of the dense format ({dense_mem:.2f} GB) exceeds the hard memory quota ({hard_mem_quota:.2f} GB). Switching to sparse format.")
        format = 'sparse'
    elif dense_mem < soft_mem_quota :
        logger.info(f"Memory usage is below the soft memory quota ({soft_mem_quota:.2f} GB). Using dense format as it improves performance.")
        format = 'dense'

    # Check stability based on the Way 1974 conditions
    a_min, a_max = alpha_range
    conn = np.count_nonzero(adj) / S**2
    strength = 1/12 * (a_max - a_min)**2
    threshold = (S * conn) ** (-1/2)
    if strength > threshold :
        logger.warning(f"The strength of the interactions ({strength:.2f}) is greater than the stability threshold ({threshold:.2f}) this could lead to unstable community (Way 1974 https://doi.org/10.1038/238413a0).")

    # Generate matrices
    #mu = rng.uniform(low=-1, high=1, size=S)
    mu = np.full(shape=(S,), fill_value=1/S, dtype=np.float64)
    alpha = np.zeros((S, S), dtype=np.float64)
    
    # Set positive edges in [0, a_max)
    positive_edges = np.where(adj > 0)
    alpha[positive_edges] = rng.uniform(low=0, high=a_max, size=positive_edges[0].shape)

    # Set negative edges in (a_min, 0]
    ## Competitive interactions
    idx_row, idx_col = np.tril_indices_from(adj, k=-1)
    mask = (adj[idx_row, idx_col] == adj[idx_col, idx_row]) & (adj[idx_row, idx_col] < 0)
    competitive_edges = list(zip(idx_row[mask].tolist(), idx_col[mask].tolist()))
    for i, j in competitive_edges :
        a = rng.uniform(low=a_min, high=0)
        alpha[i, j] = a
        alpha[j, i] = a
    
    ## Toxic interactions
    negative_edges = list(zip(*np.where(adj < 0)))
    for i, j in negative_edges :
        if (i, j) not in competitive_edges :
            alpha[i, j] = rng.uniform(low=a_min, high=0)

    # Set autoregulation terms
    np.fill_diagonal(alpha, auto_reg)

    return {'mu' : mu, 'alpha' : alpha}, format

# Auxiliary functions

def _edge_list_from_me(Me:np.ndarray, adj:np.ndarray) -> list[tuple[int, int, dict]] :
    """
    This function creates an edge list from the metabolite-edge association matrix (Me).
    The edge list is a list of tuples (i, j, {'weight' : w, 'resource' : r}) where i is the source node, j is the target node, w is the weight of the edge (positive or negative) and r is the resource associated to the edge.
    """
    S = Me.shape[0]
    edge_list = []
    for i in range(S) :
        for j in range(S) :
            if adj[i, j] > 0 :
                edge_list.append((i, j, {'weight' : 1, 'resource': int(Me[i, j])}))
            elif adj[i, j] < 0 and adj[j, i] >= 0 :   # toxicity
                edge_list.append((i, j, {'weight' : -1, 'resource' : int(Me[i, j])}))
            elif adj[i, j] < 0 and adj[j, i] < 0 :   # competition
                edge_list.append((i, j, {'weight' : -1, 'resource' : complex(0, int(Me[i, j]))}))
    
    if np.all(adj[:, -1] == 0) and np.all(adj[-1, :] == 0) :
        # no edges to/from environment node add a fake self-loop edge
        edge_list.append((S-1, S-1, {'weight' : None, 'resource' : None}))

    return edge_list


def _me_association(adj:np.ndarray, cliques:bool, cliques_method:str) -> tuple[np.ndarray, int] :
    """
    This function evaluates the metabolite-edge association based on the adjacency matrix of a directed network.
    It assigns metabolites to edges based on the `MiNeSi` rules.

    :param adj:     Adjacency matrix of a directed network compliant with `MiNeSi`.
    :type adj:      np.ndarray
    
    :return:        Metabolite-edge association matrix (Me) of dimensions `((S+1) x (S+1))` where S is the number of species.
    :rtype:         np.ndarray, int
    """
    S = adj.shape[0]
    Me = np.full(shape=(S, S), fill_value=np.nan)
    m = 0

    if cliques :
        # Find the competition cliques
        ## Compute the competition adjacency matrix
        adj_neg = adj[:-1, :-1].copy()
        adj_neg[adj_neg > 0] = 0
        adj_comp = adj_neg.copy()
        adj_comp[adj_comp != adj_comp.T] = 0
        np.fill_diagonal(adj_comp, 0)
        G_comp = nx.from_numpy_array(adj_comp, create_using=nx.Graph)
        
        ## max clique method
        if cliques_method == 'max_clique' :
            while True :
                if nx.density(G_comp) < .25 and G_comp.number_of_edges() < 10_000 :
                    max_clique, _ = nx.max_weight_clique(G_comp, weight=None)
                else :
                    max_clique = list(nx.algorithms.approximation.max_clique(G_comp))
            
                if len(max_clique) >= 3 :
                    connected = np.where(np.all(adj[:, max_clique] > 0, axis=1))[0]
                    Me[np.ix_(max_clique, max_clique)] = m
                    Me[np.ix_(connected, max_clique)] = m
                    G_comp.remove_edges_from(itertools.combinations(max_clique, 2))             # remove edges from the graph
                    m += 1
                else :
                    # no more competitive cliques with size >= 3
                    break

        ## degeneracy ordering
        elif cliques_method == 'degeneracy' :
            core = nx.core_number(G_comp)
            degrees = dict(G_comp.degree())
            ordering = sorted(G_comp.nodes(), key=lambda x: (core[x], degrees[x]), reverse=True)

            while len(ordering) > 0 :
                for node in ordering.copy() :
                    cliques = list(nx.find_cliques(G_comp, nodes=[node]))
                    max_clique = max(cliques, key=len)
                    if len(max_clique) >= 3 :
                        connected = np.where(np.all(adj[:, max_clique] > 0, axis=1))[0]
                        Me[np.ix_(max_clique, max_clique)] = m
                        Me[np.ix_(connected, max_clique)] = m
                        G_comp.remove_edges_from(itertools.combinations(max_clique, 2))         # remove edges from the graph
                        m += 1
                    else :
                        ordering.remove(node)

        ## as you go method
        else :
            while True :
                j = 0
                for k, clique in enumerate(nx.find_cliques(G_comp)) :
                    edges = list(itertools.combinations(clique, 2))
                    if len(clique) >= 3 and all(G_comp.has_edge(u, v) for u, v in edges) :
                        connected = np.where(np.all(adj[:, clique] > 0, axis=1))[0]
                        Me[np.ix_(clique, clique)] = m
                        Me[np.ix_(connected, clique)] = m
                        G_comp.remove_edges_from(edges)                                         # remove edges from the graph
                        m += 1
                    else :
                        j += 1
                if j == k + 1 :
                    # no more competitive cliques with size >= 3
                    break

    j = 0
    while j < S - 1 :  # do not loop for environment node
        E_in_plus = np.intersect1d(np.where(adj[:, j] > 0)[0], np.where(np.isnan(Me[:, j])))    # incoming positive edges
        E_in_minus = np.where(adj[:, j] < 0)[0]                                                 # incoming negative edges

        # Assign cross-feeding metabolites
        if len(E_in_plus) > 0 :
            Me[E_in_plus, j] = m
            m += 1

        if len(E_in_minus) > 0 :
            E_toxic = [i for i in E_in_minus if adj[j, i] >= 0 or i == j]
            E_competition = np.setdiff1d(E_in_minus, E_toxic)
            
            # Assign toxic metabolites
            # NOTE changed this from one resource per edge to the same resource for all toxic edges incoming to j
            if len(E_toxic) > 0 :
                Me[E_toxic, j] = m
                m += 1
            
            # Assign competition metabolites
            for i in E_competition :
                # If not part of a clique, assign a unique metabolite. The condition np.isnan(Me[i, j]) ensures that
                # we do not overwrite metabolites assigned during the clique finding step
                if i > j and np.isnan(Me[i, j]) :
                    Me[i, j] = m
                    Me[j, i] = m
                    m += 1

        j += 1

    # handle the environment node, by adding a waste metabolite. All the incoming edges to the environment node will carry that metabolite
    E_env_in = np.where(adj[:, -1] > 0)[0]
    if len(E_env_in) > 0 :
        for i in E_env_in :
            Me[i, S-1] = m
        m += 1
    M = m

    return Me, M


def _ms_association(M:int, adj:np.ndarray, Me:np.ndarray) -> list[np.ndarray, nx.DiGraph] :
    """
    This function evaluates the metabolite-species association based on the adjacency matrix of a directed network and the metabolite-edge association matrix `Me`.
    It assigns to each species the metabolites it consumes or produces based on the `MiNeSi` rules.

    :param M:      Number of metabolites.
    :type M:       int
    :param adj:    Adjacency matrix of a directed network of dimensions `((S+1) x (S+1))` where S is the number of species, compliant with `MiNeSi`.
    :type adj:     np.ndarray
    :param Me:     Metabolite-edge association matrix of dimensions `((S+1) x (S+1))`.
    :type Me:      np.ndarray

    :return:       Metabolite-species association matrix (Ms) of dimensions `(M x (S+1) x 2)`. The first slice of the first axis (Ms[:, :, 0])
                   represents the consumption of metabolites by each species, while the second slice (Ms[:, :, 1]) represents the production of metabolites by species.
    :rtype:        np.ndarray
    :return:       Directed graph (G) representing the metabolite-species interactions, where nodes are species and edges represent the flow of metabolites between them.
    :rtype:        nx.DiGraph
    """
    # initializing dimensions and matrices
    S = adj.shape[0]
    Ms = np.zeros(shape=(M, S, 2), dtype=np.int64)
    # in the 3rd axis the first value is for consumption (level 0) and the second for production (level 1)
    G = nx.DiGraph()
    G.add_nodes_from(range(M))

    for i in range(S) :
        E_out = np.where(adj[i, :] != 0)[0]
        E_in = np.where(adj[:, i] != 0)[0]
        for j in E_out :
            me_ij = int(Me[i, j])
            if np.isnan(Me[i, j]) :
                raise ValueError("Metabolite-edge association matrix Me has NaN values, please check the adjacency matrix provided!")
            
            # Build reaction graph
            for k in E_in :
                me_ki = int(Me[k, i])
                if G.has_edge(me_ki, me_ij) :
                    if i not in G[me_ki][me_ij]['species'] :
                        G[me_ki][me_ij]['species'].append(i)
                else :
                    G.add_edge(me_ki, me_ij, species=[i])

            # Cross-feeding: i produces me_ij and j consumes it
            if adj[i, j] > 0 :
                Ms[me_ij, i, 0] = 0
                Ms[me_ij, i, 1] = 1
                Ms[me_ij, j, 0] = 1
                Ms[me_ij, j, 1] = 0
            # Toxicity: i produces me_ij and j consumes it
            elif adj[i, j] < 0 and adj[j, i] >= 0 :
                Ms[me_ij, i, 0] = 0
                Ms[me_ij, i, 1] = 1
                Ms[me_ij, j, 0] = -1
                Ms[me_ij, j, 1] = 0
            # Competition: both i and j consume me_ij
            elif adj[i, j] < 0 and adj[j, i] < 0 :
                Ms[me_ij, i, 0] = 1
                Ms[me_ij, i, 1] = 0
                Ms[me_ij, j, 0] = 1
                Ms[me_ij, j, 1] = 0

    reactions = G

    return Ms, reactions


def _energy_conversion(Ms:np.ndarray, format:str,
                       method_resource:str, method_params_resources:str,
                       method_taxa:str, method_params_taxa:str,
                       logger:Optional[logging.Logger]=None,
                       rng:Optional[np.random.Generator]=None) -> np.ndarray :
    """
    This function evaluates the energy conversion matrix (E) based on the metabolite-species association matrix (Ms).
    The matrix con be constructed by assigning different energy content to different resources (using `method_resources` and `method_taxa=None`)
    and/or adding differnet conversion efficiencies to different taxa (using `method_taxa=<>`).
    It returns the energy conversion matrix (E).

    :param Ms:          Metabolite-species association matrix of dimensions `((S+1) x M x 2)` where S is the number of species.
    :type Ms:           np.ndarray
    :param format:      Format of the `MicroCRM` model matrices, either `sparse` or `dense`.
    :type format:       str
    :param method_resources: Method to generate the resources energy content, either ...
    :type method_resources: str
    :param method_params_resources: Parameters for the resources energy content method, e.g., ...
    :type method_params_resources: dict
    :param method_taxa: Method to generate the taxa energy conversion efficiency, either ...
    :type method_taxa: str
    :param method_params_taxa: Parameters for the taxa energy conversion efficiency method, e.g., ...
    :type method_params_taxa: dict
    :return:            Energy conversion matrix (E) of dimensions `((S+1) x M)`.
    :rtype:             np.ndarray
    """
    M, S, _ = Ms.shape
    METHODS_RES = ['constant', 'uniform', 'gaussian', 'gamma']
    METHODS_TAXA = ['uniform', 'gaussian', 'gamma']
    
    if format == "sparse" :
        coords = np.where(Ms[:, :, 0].squeeze().T < 0)
        values = Ms[:, :, 0].squeeze().T[coords]
        E_base = sp.COO(coords=coords, data=values, shape=(S, M), fill_value=1)
        match method_resource :
            case 'constant' :
                assert 'value' in method_params_resources.keys(), "<value> Constant energy content value not provided, \n" \
                                                    "please provide a value for <value> \n" \
                                                    r"i.e., community_matrices(..., energy_resource_method_params= \{'value':<float>, ...\}, ...)"
                E_sp = E_base * method_params_resources['value']
            case _ :
                raise ValueError(f"Method <{method_resource}> not available to compute the sparse energy conversion matrix E! Available methods are {METHODS_RES[0]}.")
        return E_sp
    
    elif format == "dense" :
        E_base = np.ones((S, M), dtype=np.int8)
        E_base[Ms[:, :, 0].squeeze().T < 0] = -1
        match method_resource :
            case 'constant' :
                assert 'value' in method_params_resources.keys(), "<value> Constant energy content value not provided, \n" \
                                                    "please provide a value for <value> \n" \
                                                    r"i.e., community_matrices(..., energy_resource_method_params= \{'value':<float>, ...\}, ...)"
                E = E_base.astype(np.float64)
                E = E * method_params_resources['value']
            case 'uniform' :
                assert 'range' in method_params_resources.keys(), "<range> Range for the uniform distribution not provided, \n" \
                                                    "please provide a value for <range> \n" \
                                                    r"i.e., community_matrices(..., energy_resource_method_params= \{'range':(<float>,<float>), ...\}, ...)"
                E = E_base.astype(np.float64)
                E = E * rng.uniform(method_params_resources['range'][0], method_params_resources['range'][1], size=M)
            case 'gaussian' :
                assert "mu" in method_params_resources.keys(), "<mu> Mean of the Gaussian distribution not provided, \n" \
                                                    "please provide a value for <mu> \n" \
                                                    r"i.e., community_matrices(..., energy_resource_method_params= \{'mu':<float>, ...\}, ...)"
                assert "sigma" in method_params_resources.keys(), "<sigma> Standard deviation of the Gaussian distribution not provided, \n" \
                                                    "please provide a value for <sigma> \n" \
                                                    r"i.e., community_matrices(..., energy_resource_method_params= \{'sigma':<float>, ...\}, ...)"
                E = E_base.astype(np.float64)
                E = E * rng.normal(method_params_resources['mu'], method_params_resources['sigma'], size=M)
            case 'gamma' :
                assert "k" in method_params_resources.keys(), "<k> Shape parameter of the Gamma distribution not provided, \n" \
                                                    "please provide a value for <k> \n" \
                                                    r"i.e., community_matrices(..., energy_resource_method_params= \{'k':<float>, ...\}, ...)"
                assert "theta" in method_params_resources.keys(), "<theta> Scale parameter of the Gamma distribution not provided, \n" \
                                                    "please provide a value for <theta> \n" \
                                                    r"i.e., community_matrices(..., energy_resource_method_params= \{'theta':<float>, ...\}, ...)"
                E = E_base.astype(np.float64)
                E = E * rng.gamma(method_params_resources['k'], method_params_resources['theta'], size=M)
            case _ :
                raise ValueError(f"Method <{method_resource}> not implemented to compute the energy conversion matrix E! Please choose one from {METHODS_RES}.")

        if method_taxa is not None :
            match method_taxa :
                case 'uniform' :
                    assert 'range' in method_params_taxa.keys(), "<range> Range for the uniform distribution not provided, \n" \
                                                        "please provide a value for <range> \n" \
                                                        r"i.e., community_matrices(..., energy_taxa_method_params= \{'range':(<float>,<float>), ...\}, ...)"
                    E = E * rng.uniform(method_params_taxa['range'][0], method_params_taxa['range'][1], size=S)[:, np.newaxis]
                case 'gaussian' :
                    assert "mu" in method_params_taxa.keys(), "<mu> Mean of the Gaussian distribution not provided, \n" \
                                                        "please provide a value for <mu> \n" \
                                                        r"i.e., community_matrices(..., energy_taxa_method_params= \{'mu':<float>, ...\}, ...)"
                    assert "sigma" in method_params_taxa.keys(), "<sigma> Standard deviation of the Gaussian distribution not provided, \n" \
                                                        "please provide a value for <sigma> \n" \
                                                        r"i.e., community_matrices(..., energy_taxa_method_params= \{'sigma':<float>, ...\}, ...)"
                    E = E * rng.normal(method_params_taxa['mu'], method_params_taxa['sigma'], size=S)[:, np.newaxis]
                case 'gamma' :
                    assert "k" in method_params_taxa.keys(), "<k> Shape parameter of the Gamma distribution not provided, \n" \
                                                        "please provide a value for <k> \n" \
                                                        r"i.e., community_matrices(..., energy_taxa_method_params= \{'k':<float>, ...\}, ...)"
                    assert "theta" in method_params_taxa.keys(), "<theta> Scale parameter of the Gamma distribution not provided, \n" \
                                                        "please provide a value for <theta> \n" \
                                                        r"i.e., community_matrices(..., energy_taxa_method_params= \{'theta':<float>, ...\}, ...)"
                    E = E * rng.gamma(method_params_taxa['k'], method_params_taxa['theta'], size=S)[:, np.newaxis]
                case _ :
                    raise ValueError(f"Method <{method_taxa}> not implemented to compute the energy conversion matrix E! Please choose one from {METHODS_TAXA}.")
                
        return E
                

def _consumer_preferences(Ms: np.ndarray, format:str,
                          method:str, method_params:dict={},
                          logger:Optional[logging.Logger]=None,
                          rng:Optional[np.random.Generator]=None) -> np.ndarray :
    """
    This function evaluates the consumer preferences based on the metabolite-species association matrix (Ms).
    It returns the consumer preferences matrix (C) and the energy conversion matrix (E).

    :param Ms:          Metabolite-species association matrix of dimensions `((S+1) x M x 2)` where S is the number of species.
    :type Ms:           np.ndarray
    :param format:      Format of the `MicroCRM` model matrices, either `sparse` or `dense`.
    :type format:       str
    :param method:      Method to compute the consumer preferences, either `binary`, `uniform`, `gaussian` or `gamma`.
    :type method:       str
    :param method_params: Parameters for the consumer preferences method, e.g., `mu`, `sigma` for `gaussian` or `k`, `theta` for `gamma`.
    :type method_params: dict

    :return:            Consumer preferences matrix (C) of dimensions `((S+1) x M)` and energy conversion matrix (E) of dimensions `((S+1) x M)`.
    :rtype:             tuple[np.ndarray, np.ndarray]
    """
    # NOTE: an idea could be to add a row sum cup, this could simulate a limited uptake capacity per species,
    # then each species can consume many resources at low efficiency or few resources at high efficiency. This can also complement
    # the gamma distribution (in this way it even if I consume many resources the species can specialize on few resources
    # with high uptake rates)
    METHODS = ["binary", "uniform", "gaussian", "gamma"]
    M, S, _ = Ms.shape

    if format == "sparse" :
        temp = Ms[:, :, 0].squeeze().T
        coords = np.nonzero(temp)
        values = temp[coords]
        C_bin = sp.COO(coords=coords, data=values, shape=(S, M))
        match method :
            case "binary" :
                C_sp = np.abs(C_bin)
            case _ :
                raise ValueError(f"Method <{method}> not available to compute the sparse consumer preference matrix C! Available methods are {METHODS[0]}.")
        return C_sp

    elif format == "dense" :
        C_bin = np.abs(Ms[:, :, 0].squeeze().T).astype(bool)
        match method :
            case 'binary' :
                C = C_bin.astype(np.float64)
            case 'uniform' :
                row_sum = np.sum(C_bin, axis=1)
                row_sum[row_sum == 0] = 1           # add a neutral number to not divide for zero
                C = (C_bin / row_sum[:, np.newaxis]).astype(np.float64)
            case 'gaussian' :
                assert "mu" in method_params.keys(), "<mu> Mean of the Gaussian distribution not provided, \n" \
                                                    "please provide a value for <mu> \n" \
                                                    r"i.e., community_matrices(..., consumer_method_params= \{'mu':<float>, ...\}, ...)"
                assert "sigma" in method_params.keys(), "<sigma> Standard deviation of the Gaussian distribution not provided, \n" \
                                                    "please provide a value for <sigma> \n" \
                                                    r"i.e., community_matrices(..., consumer_method_params= \{'sigma':<float>, ...\}, ...)"
                C = np.zeros_like(C_bin, dtype=np.float64)
                for i in range(C_bin.shape[0]):
                    non_zero_col_indices = np.nonzero(C_bin[i, :])[0]
                    non_zero_values = rng.normal(method_params['mu'], method_params['sigma'], len(non_zero_col_indices))
                    C[i, non_zero_col_indices] = non_zero_values
            case 'gamma' :
                assert "k" in method_params.keys(), "<k> Shape parameter of the Gamma distribution not provided, \n" \
                                                    "please provide a value for <k> \n" \
                                                    r"i.e., community_matrices(..., consumer_method_params= \{'k':<float>, ...\}, ...)"
                assert "theta" in method_params.keys(), "<theta> Scale parameter of the Gamma distribution not provided, \n" \
                                                    "please provide a value for <theta> \n" \
                                                    r"i.e., community_matrices(..., consumer_method_params= \{'theta':<float>, ...\}, ...)"
                C = np.zeros_like(C_bin, dtype=np.float64)
                for i in range(C_bin.shape[0]) :
                    non_zero_col_indices = np.nonzero(C_bin[i, :])[0]
                    non_zero_values = rng.gamma(method_params['k'], method_params['theta'], len(non_zero_col_indices))
                    C[i, non_zero_col_indices] = non_zero_values
            case _ :
                raise ValueError(f"Method <{method}> not implemented to compute the consumer preference matrix C! Please choose one from {METHODS}.")

        return C
    
# NOTE: ensure that toxic metabolites are converted into byproducts: this is already implemented in the dense case
# the check should not be necessary because in Ms we set -1 if the resource is toxic, and when we find the consumed
# metabolites we look for Ms[:, i, 0] == 1 (so toxic metabolites are not considered)
def _metabolic_rules(Ms:np.ndarray, format:str, nnz:int,
                     method:str, method_params:dict={},
                     logger:Optional[logging.Logger]=None,
                     rng:Optional[np.random.Generator]=None) -> np.ndarray :
    """
    This function evaluates the metabolic matrices based on the metabolite-species association matrix (Ms) and the metabolite-edge association matrix (Me).
    It returns the metabolic conversion matrix (D).
    
    :param Ms:          Metabolite-species association matrix of dimensions `((S+1) x M x 2)` where S is the number of species.
    :type Ms:           np.ndarray
    :param Me:          Metabolite-edge association matrix of dimensions `((S+1) x (S+1))` where S is the number of species.
    :type Me:           np.ndarray
    :param format:      Format of the `MicroCRM` model matrices, either `sparse`, `dense` or `auto`.
    :type format:       str
    :param method:      Method to compute the metabolic conversion matrix, either `uniform` or `dirichlet`.
    :type method:       str
    :param method_params: Parameters for the metabolic conversion method, e.g., `alpha` for `dirichlet`.
    :type method_params: dict
    
    :return:            Metabolic conversion matrix (D) of dimensions `((S+1) x M x M)`.
    :rtype:             np.ndarray
    """
    METHODS = ["uniform", "dirichlet"]
    # initializing dimensions and matrices
    M, S, _ = Ms.shape
    if format == "sparse" :
        coords = np.zeros(shape=(3, nnz), dtype=np.int64)
        values = np.ones(shape=(nnz,), dtype=np.float64)
        nnz_idx = 0
        for i in range(S) :
            # Look at what species i consumes
            consumes = np.where(Ms[:, i, 0] == 1)[0]
            consumes_toxic = np.where(Ms[:, i, 0] == -1)[0]
            # Look at what species i produces
            produces = np.where(Ms[:, i, 1] == 1)[0]
            nnz_i = len(produces) * len(consumes)
            coords[:, nnz_idx:(nnz_idx+nnz_i)] = np.array([np.full(shape=(nnz_i,), fill_value=i), np.tile(produces, len(consumes)), consumes.repeat(len(produces))], dtype=np.int64)
            match method :
                case 'uniform' :
                    if len(produces) != 0 :
                        values[nnz_idx:(nnz_idx+nnz_i)] = 1 / len(produces)
                case 'dirichlet' :
                    values[nnz_idx:(nnz_idx+nnz_i)] = rng.dirichlet(np.ones(len(produces)) * method_params['alpha'], size=len(consumes)).flatten()
                case _ :
                    raise ValueError(f"Method <{method}> not implemented to compute the sparse metabolic matrix D! Please choose one from {METHODS}.")
            nnz_idx += nnz_i
        D_sp = sp.COO(coords=coords, data=values, shape=(S,M,M))

        return D_sp
    
    elif format == "dense" :
        D_bin = np.zeros(shape=(S,M,M), dtype=bool)
        for i in range(S) :
            # Look at what species i consumes
            consumes = np.where(Ms[:, i, 0] == 1)[0]
            consumes_toxic = np.where(Ms[:, i, 0] == -1)[0]
            # Look at what species i produces
            produces = np.where(Ms[:, i, 1] == 1)[0]
            D_bin[i, produces[:, None], consumes] = 1
            # Double check that consumed toxic metabolites are not converted into byproducts
            if len(consumes_toxic) > 0 :
                D_bin[i, :, consumes_toxic] = 0

        # Postprocessing the D_bin matrix to obtain the final D matrix
        match method :
            case 'uniform' :
                D = np.zeros_like(D_bin, dtype=np.float64)
                col_sum = np.sum(D_bin, axis=1, dtype=np.float64)
                col_sum[col_sum == 0] = 1.
                D = np.divide(D_bin, col_sum[:, None, :], dtype=np.float64)
            case 'dirichlet' :
                assert "alpha" in method_params.keys(), "<alpha> Concentration parameter of the Dirichlet distribution not provided, \n" \
                                                        "please provide a value for <alpha> \n" \
                                                        r"i.e., community_matrices(..., metabolic_method_params= \{'alpha':1D array of M <float> , ...\}, ...)"
                if isinstance(method_params['alpha'], np.ndarray) and len(method_params['alpha']) == M :
                    logger.warning(f'Array for of alpha parameter is not yet implemented, setting to array of ones!')
                    alpha = 1
                elif isinstance(method_params['alpha'], int) or isinstance(method_params['alpha'], float) :
                    alpha = method_params['alpha']
                else :
                    raise ValueError(f"Value provided for <alpha> parameter is not an array of length M, nor a number.")

                D = np.zeros_like(D_bin, dtype=np.float64)
                for i in range(S) :
                    for j in range(M) :
                        non_zero_row_indices = np.nonzero(D_bin[i, :, j])[0].astype(np.int64)
                        alpha_vec = np.ones(len(non_zero_row_indices)) * alpha
                        non_zero_values = rng.dirichlet(alpha_vec).astype(np.float64)
                        D[i, non_zero_row_indices, j] = non_zero_values
            case _ :
                raise ValueError(f"Method <{method}> not implemented to compute the metabolic matrix D! Please choose one from {METHODS}.")
        return D