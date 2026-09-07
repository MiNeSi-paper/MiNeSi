import logging
from typing import Optional, TYPE_CHECKING
from inspect import signature

import numpy as np
import networkx as nx

from .._config import MODELS

def _add_di_edge(graph:nx.DiGraph, node1:int, node2:int,
                 rng:Optional[np.random.Generator]) -> nx.DiGraph :
    prob = rng.random()
    if prob < 0.33 :
        graph.add_edge(node1, node2)
    elif prob < 0.66 :
        graph.add_edge(node2, node1)
    else :
        graph.add_edge(node1, node2)
        graph.add_edge(node2, node1)

    return graph

def _verify_edge(i:int, S:int) -> int :
    if i >= 0 and i < S :
        return i
    elif i >= S :
        return i - S
    elif i < 0 :
        return S + i

def _add_scale_free_directed_edges(graph:nx.DiGraph, new_node:int,
                                   m:int, rng:Optional[np.random.Generator]) -> nx.DiGraph :
    degrees = dict(graph.degree())
    total_degree = sum(degrees.values())

    # Calculate probability for attaching to existing nodes
    if total_degree == 0 :
        attach_probs = [1, 0]
    else :
        attach_probs = [degree / total_degree for degree in degrees.values()]

    # Select m existing nodes to attach new edges
    nodes = np.array(list(degrees.keys()))
    selected_nodes = rng.choice(nodes, size=m, replace=False, p=attach_probs)

    # Add directed edges from new_node to selected_nodes
    for node in selected_nodes :
        _add_di_edge(graph, new_node, node, rng)

    return graph

def convert_to_directed(graph:nx.Graph, rng:Optional[np.random.Generator]) -> nx.DiGraph :
    directed_graph = nx.DiGraph()
    directed_graph.add_nodes_from(graph.nodes())
    for u, v in graph.edges() :
        _add_di_edge(directed_graph, u, v, rng)

    return directed_graph

def _generate_network(n_nodes:int,
                      topology:str,
                      topology_params:dict={},
                      logger:logging.Logger=logging.getLogger(__name__),
                      rng:Optional[np.random.Generator]=np.random.default_rng()) -> np.ndarray :
    """
    This function generates the adjacency matrix of a directed graph based on a topology. Since it is directed, the rows
    of the adjacency matrix represents the senders, while columns the receivers. Therefore, adj[i,j] represents that the
    node i is connected to j with direction from i to j.

    :param nodes:           Size of the network.
    :type nodes:            integer
    :param topology:        Topology of the network. Admissible values are 'ER', 'BA', 'WS'.
    :type topology:         str
    :param topology_params: Dictionary of parameters needed for some topologies. Random requires the probability of
                            interconnecting each pair of nodes. Scalefree with BA requires the number of initial nodes.
                            Scalefree with BO requires specific parameters alpha, beta, gamma, delta_in, delta_out.
    :type topology_params:  dict
    :return:                Returns a numpy array of dimensions `(num_taxa x num_taxa)` that represents the adjacency matrix of the
                            network.
    :rtype:                 np.ndarray of dimension `(num_taxa x num_taxa)`.
    """
    match topology :
            case 'ER' :
                if topology_params is None :
                    topology_params = {'p' : 0.1}
                assert 'p' in topology_params.keys(), "<p> Probability of edge creation not provided, \n" \
                                        "please provide a value for <p> \n" \
                                        r"i.e., generate_network(.., topology_params= \{'p':<float> [0,1], ...\}, ...)"

                # Extract needed parameters
                p = float(topology_params['p'])
                if p < 0 or p > 1:
                    raise ValueError("Probability of edge creation (p) must be between 0 and 1 for ER model.")
                G = nx.erdos_renyi_graph(n_nodes, p, directed=True, seed=rng)
                # No self-loops
                # nodes_loop = np.array(G.nodes())[rng.random(size=n_nodes) < p]
                # G.add_edges_from([(i, i) for i in nodes_loop])

            case 'BA' :
                if topology_params is None :
                    topology_params = {'m' : 2}
                assert 'm' in topology_params.keys(), "<m> Number of edges to attach from a new node to existing nodes not provided, \n" \
                                        "please provide a value for <m> \n" \
                                        r"i.e., generate_network(.., topology_params= \{'m':<int>, ...\}, ...)"

                # Extract needed parameters
                m = int(topology_params['m'])

                # Create initial network
                undirected_graph = nx.star_graph(m-1)
                G = nx.DiGraph(undirected_graph)

                # Add nodes to network
                for i in range(m, n_nodes) :
                    G.add_node(i)
                    G = _add_scale_free_directed_edges(graph=G, new_node=i, m=m, rng=rng)
                # NOTE: in the BA topology there can be no self-loops by definitions (as when I introdice a new node
                # the probability of connecting to itself is 0 since it has degree 0)

            case 'WS' :
                if topology_params is None :
                    topology_params = {'k' : 2, 'r' : 0.1, 'shortcut_method' : 'rewiring'}
                assert 'k' in topology_params.keys(), "<k> Number of nearest neighbors to connect to in the ring lattice not provided, \n" \
                                               "please provide a value for <k> \n" \
                                               r"i.e., generate_network(.., topology_params= \{'k':<int>, ...\}, ...)"
                if 'r' not in topology_params.keys() :
                    topology_params['r'] = 0.1
                if 'shortcut_method' not in topology_params.keys() : 
                    topology_params['shortcut_method'] = 'rewiring'
        
                # Extract needed parameters
                k = int(topology_params['k'])
                r = float(topology_params['r'])
                shortcut_method = StopIteration(topology_params['shortcut_method'])

                # Create ring lattice
                ring_lattice = nx.Graph()
                ring_lattice.add_nodes_from(range(n_nodes))
                for node in range(n_nodes) :
                    div, mod = divmod(k, 2)
                    for j in range(1, div + 1) :
                        ring_lattice.add_edge(node, _verify_edge(node + j, n_nodes))
                    ring_lattice.add_edge(node, _verify_edge(node + div + mod, n_nodes))
        
                # Create directed network
                G = nx.DiGraph()
                G.add_nodes_from(range(n_nodes))
                for edge in ring_lattice.edges() :
                    prob = rng.random()
                    if prob < .33 :
                        G.add_edge(edge[0], edge[1])
                    elif prob < .66 :
                        G.add_edge(edge[1], edge[0])
                    else :
                        G.add_edge(edge[0], edge[1])
                        G.add_edge(edge[1], edge[0])

                # Add shortcuts
                if shortcut_method == 'rewiring' :
                    edges = np.array(G.edges())
                    mask = rng.random(len(edges)) < r
                    selected_edges = edges[mask]
                    G.remove_edges_from(selected_edges)
                    for i, j in selected_edges :
                        j = rng.integers(1, n_nodes)
                        while j == i :
                            j = rng.integers(1, n_nodes)
                        G.add_edge(i, j)
                else :
                    for i in range(n_nodes) :
                        prob = rng.random()
                        if prob < r :
                            j = rng.integers(1, n_nodes)
                            while j == i :
                                j = rng.integers(1, n_nodes)
                            G = _add_di_edge(G, i, j, rng)
                G.remove_edges_from(nx.selfloop_edges(G))

            case 'SBM' :
                if topology_params is None :
                    topology_params = {'n' : 2, 'p_intra' : 0.8, 'p_inter' : 0.05}
                assert 'n' in topology_params.keys(), "<n> Number of communities not provided, \n" \
                                        "please provide a value for <n> \n" \
                                        r"i.e., generate_network(.., topology_params= \{'n':<int>, ...\}, ...)"
                assert 'p_intra' in topology_params.keys(), "<p_intra> Probability of edge creation within communities not provided, \n" \
                                        "please provide a value for <p_intra> \n" \
                                        r"i.e., generate_network(.., topology_params= \{'p_intra':<float> [0,1], ...\}, ...)"
                assert 'p_inter' in topology_params.keys(), "<p_inter> Probability of edge creation between communities not provided, \n" \
                                        "please provide a value for <p_inter> \n" \
                                        r"i.e., generate_network(.., topology_params= \{'p_inter':<float> [0,1], ...\}, ...)"
                # Extract needed parameters
                n = int(topology_params['n'])
                p_intra = float(topology_params['p_intra'])
                p_inter = float(topology_params['p_inter'])

                div, mod = divmod(n_nodes, n)
                map_communities = np.empty((n_nodes,), dtype=int)
                idx_r = 0
                idx_l = div
                for i in range(n) :
                    map_communities[idx_r : idx_l] = i
                    if mod > 0 :
                        map_communities[idx_l : idx_l + mod // n] = i
                        idx_r = idx_l + mod // n
                        idx_l = idx_r + div + (1 if i < mod % n else 0)
                    else :
                        idx_r = idx_l
                        idx_l = idx_r + div
                
                G = nx.DiGraph()
                G.add_nodes_from(range(n_nodes))
                for i in range(n_nodes) :
                    for j in range(n_nodes) :
                        if i != j :
                            if map_communities[i] == map_communities[j] :
                                prob = rng.random()
                                if prob < p_intra :
                                    G = _add_di_edge(G, i, j, rng)
                            else :
                                prob = rng.random()
                                if prob < p_inter :
                                    G = _add_di_edge(G, i, j, rng)

            case _ :
                raise ValueError(f"Unknown topology: {topology}. Supported topologies are 'ER', 'BA', 'WS' and 'SBM'.")
        
    return nx.to_numpy_array(G)

# NOTE the new implementation of adding competitive edges results in the same number of negative edges
# but in different positions compared to the previous implementation (which is okay)
def _network_postprocessing(adj: np.ndarray,
                            competition_ratio: float, toxic_ratio: float,
                            logger:logging.Logger=logging.getLogger(__name__),
                            rng:Optional[np.random.Generator]=np.random.default_rng()) -> np.ndarray :
    """
    This function processes the adjacency matrix of a directed graph. An environment node is added to the graph,
    edges are added to satisfy the energy law conservation and to guarantee survivability of the nodes.
    Competitive and toxic interactions are added to the network. The function returns the processed adjacency matrix.

    :param adj:                     This is an adjacency matrix representing a directed graph.
    :type adj:                      np.ndarray, numpy array of dimension `(num_taxa x num_taxa)`.
    :param competition_ratio:       Ratio of competitions among all possible interactions between nodes in
                                    the graph. Ranges between [0,1].
    :type competition_ratio:        float
    :param toxic_ratio:             Ratio of toxic interactions among all possible interactions between nodes in
                                    the graph. Ranges between [0,1].
    :type toxic_ratio:              float
    :return:                        Adjacency matrix of the processed network of dimension `((num_taxa+1) x (num_taxa+1))`. The processing 
                                    consists in adding a new node representing the environment, adding edges to
                                    satisfy the energy law conservation, adding edges to guarantee survivability of the
                                    interaction network, and adding competitive and toxic interactions.
    :rtype:                         np.ndarray
    """
    n_edges = np.count_nonzero(adj)
    n_comptitive_edges = int(np.ceil(n_edges * competition_ratio))
    if n_comptitive_edges % 2 != 0 :
        n_comptitive_edges -= 1
    n_toxic_edges = int(np.ceil(n_edges * toxic_ratio))
    total_counter = 0
    S = adj.shape[0]
    if n_comptitive_edges + n_toxic_edges > 0 :
        logger.info(f"Adding {n_comptitive_edges} competitive edges and {n_toxic_edges} toxic edges to the network.")

    idx_row, idx_col = np.tril_indices_from(adj, k=-1)
    mask = (adj[idx_row, idx_col] == adj[idx_col, idx_row]) & (adj[idx_row, idx_col] != 0)
    bi_edges = np.array(list(zip(idx_row[mask], idx_col[mask])))
    edges = np.array(list(zip(*np.where(adj != 0))))
    # Remove bidirectional edges from the edges list
    if bi_edges.shape[0] > 0 :
        edges_set = set(map(tuple, edges))
        bi_edges_set = set(map(tuple, bi_edges))
        edges_set = edges_set - bi_edges_set
        bi_edges_set = set(map(tuple, bi_edges[:, ::-1]))
        edges_set = edges_set - bi_edges_set
        edges = np.array(list(edges_set))

    rng.shuffle(bi_edges)
    rng.shuffle(edges)

    # Add competitive interactions
    ## First use bidirectional edges
    idx_comp = None
    if len(bi_edges) > 0 :
        # Select a subset of bidirectional edges to convert to competitive interactions
        idx_comp = np.where(rng.random(len(bi_edges)) < competition_ratio)[0]
        # if the number of bidirectional edges is enough to satisfy the competitive edges needed we sample the required number
        if n_comptitive_edges // 2 < len(idx_comp) :    
            idx_comp = rng.choice(idx_comp, size=n_comptitive_edges//2, replace=False)
        n_comptitive_edges -= len(idx_comp) * 2
        adj[bi_edges[idx_comp, 0], bi_edges[idx_comp, 1]] = -1
        adj[bi_edges[idx_comp, 1], bi_edges[idx_comp, 0]] = -1

    ## Use unidirectional edges (this will add a new edge not present in the original network)
    if n_comptitive_edges > 0 :
        if edges.shape[0] >= n_comptitive_edges :
            # number of edges available is enough
            adj[edges[:n_comptitive_edges, 0], edges[:n_comptitive_edges, 1]] = -1
            adj[edges[:n_comptitive_edges, 1], edges[:n_comptitive_edges, 0]] = -1
            counter = n_comptitive_edges
        elif edges.shape[0] > 0 :
            # number of edges available is not enough
            adj[edges[:, 0], edges[:, 1]] = -1
            adj[edges[:, 1], edges[:, 0]] = -1
            counter = edges.shape[0]
            logger.warning(f"Could not add {n_comptitive_edges-counter} competitive edges.")
        else :
            logger.warning(f"Could not add {n_comptitive_edges} competitive edges.")

    # Remove used bidirectional edges from the bi_edges
    if idx_comp is not None :
        bi_edges_set = set(map(tuple, bi_edges))
        bi_edges_set = bi_edges_set - set(map(tuple, bi_edges[idx_comp]))
        bi_edges = np.array(list(bi_edges_set))

    # Add remaining bidirectional edges to the edges list
    ## Shuffle the bi_edges to select which of the 2 edges to add
    if bi_edges.shape[0] > 0 :
        mask = rng.random(bi_edges.shape[0]) < 0.5
        bi_edges_shuffle = bi_edges.copy()
        bi_edges_shuffle[mask, :] = bi_edges_shuffle[mask, ::-1]
        # Add to edges
        if edges.shape[0] > 0 :
            edges = np.vstack((edges, bi_edges_shuffle))
        else :
            edges = bi_edges_shuffle
    
    # Add toxic interactions
    # Handle bidirectional edges: in a bidirectional edge we cannot set both edges to toxic interaction
    # as this will make the interaction a competition
    if len(edges) > 0 :
        if edges[n_comptitive_edges:, :].shape[0] > n_toxic_edges :
            # number of edges available is enough
            adj[edges[n_comptitive_edges:n_comptitive_edges+n_toxic_edges, 0], edges[n_comptitive_edges:n_comptitive_edges+n_toxic_edges, 1]] = -1
        else :
            # number of edges available is not enough
            adj[edges[n_comptitive_edges:, 0], edges[n_comptitive_edges:, 1]] = -1
            counter = edges.shape[0] - n_comptitive_edges
            logger.warning(f"Could not add all toxic edges. Added {counter} out of the {n_toxic_edges} requested.")
    else :
        logger.warning(f"Could not add any toxic edges. No edges available after adding competitive edges.")

    # Add the environment node
    adj = np.c_[adj, np.zeros((S, 1))]
    adj = np.r_[adj, np.zeros((1, S+1))]

    # Survivability of the network
    counter = 0
    for node in range(S) :
        E_in = np.nonzero(adj[:, node])[0]
        E_in_minus = np.where(adj[:, node] < 0)[0]
        E_out_minus = np.where(adj[node, :] < 0)[0]
        E_in_toxic = np.setdiff1d(E_in_minus, E_out_minus)

        # Add edge from the env to isolated nodes
        if len(E_in) == 0 :
            counter += 1
            adj[-1, node] = 1

        # Add edge from the env to nodes with only toxic in-edges
        elif len(E_in_toxic) == len(E_in) :
            counter += 1
            adj[-1, node] = 1
    total_counter += counter

    # Add edges from node to env if the node has no out-edges (ensures conservation of energy)
    counter = 0
    for i in range(S) :
        if np.all(adj[i, :] <= 0) :     # no out-edges if row contains only zeros
            adj[i, -1] = 1              # add edge to the environment node, carrying the waste metabolite
            counter += 1
    total_counter += counter

    n_edges = np.count_nonzero(adj)
    logger.info(f"During network postprocessing added {total_counter} new edges to satisfy the constraints.")
    logger.info(f"Final number of edges in the network after postprocessing: {n_edges}.")

    return adj

def _find_communities(adj:np.ndarray, adj_U:np.ndarray, alg:str,
                      logger:Optional[logging.Logger]=None,
                      rng:Optional[np.random.Generator]=None, community_params:dict={}) -> list[tuple[int]] :
    """
    This function finds communities in a directed graph represented by the adjacency matrix.
    """
    G = nx.from_numpy_array(adj[:-1, :-1], create_using=nx.DiGraph)

    match alg :
        case 'spectral' :
            from sklearn.cluster import SpectralClustering

            sc = SpectralClustering(random_state=rng.bit_generator.seed_seq.entropy, **community_params)
            labels = sc.fit_predict(adj_U[:-1, :-1])
            comm = [tuple(np.where(labels == i)[0]) for i in np.unique(labels)]
            comm = [tuple(int(x) for x in c) for c in comm]
        case 'greedy' :
            comm = nx.community.greedy_modularity_communities(G, weight=None, **community_params)
            comm = [tuple(c) for c in comm]
        case 'louvain' :
            comm = nx.community.louvain_communities(G, weight=None, seed=rng, **community_params)
            comm = [tuple(c) for c in comm]
        case _ :
            if hasattr(nx.community, alg) :
                community_func = getattr(nx.community, alg)
                sig = signature(community_func)
                params = sig.parameters
                if 'seed' in params :
                    try :
                        comm = community_func(G, seed=rng, **community_params)
                    except :
                        comm = community_func(G, seed=rng.bit_generator.seed_seq.entropy, **community_params)
                    comm = [tuple(c) for c in comm]
                else :
                    comm = community_func(G)
                    comm = [tuple(c) for c in comm]
            else :
                raise ValueError(f"Community detection algorithm <{alg}> not recognized! Please choose one from: ['greedy', 'louvain', 'spectral', ...other algorithms available in networkx.community module]")
    
    logger.info(f"Found {len(comm)} communities in the network using <{alg}> algorithm.")
    
    return [tuple(c) for c in comm]

def _adj_from_matrices(model:str, matrices:dict,
                    logger:Optional[logging.Logger]=None) -> tuple[np.ndarray, np.ndarray] :
    """
    Reverse algorithm to compute the interaction matrix from the MicroCRM model matrices C and D.
    
    Parameters
    ----------
    model: str
        The model type, e.g., 'MicroCRM'.
    matrices : dict
        Dictionary containing the model matrices.
    
    Returns
    -------
    adj : np.ndarray
        Interaction matrix `(num_taxa+1 x num_taxa+1)`.
    adj_U : np.ndarray
        Undirected interaction matrix `(num_taxa+1 x num_taxa+1)`
    edge_list : list
        List of edges with weights and resources mediating the interaction.
    """
    match model :
        case 'MicroCRM' :
            # NOTE: the matrices have the env node already added
            S, M = matrices['C'].shape
            Ms = np.zeros(shape=(M, S, 2), dtype=np.int8)
            for i in range(S) :
                resources_consumed = np.where(matrices['C'][i, :] > 0)[0]
                resources_toxic = np.where(matrices['E'][i, :] < 0)[0]
                resources_produced = np.unique(np.where(matrices['D'][i][:, resources_consumed] > 0)[0])
                Ms[resources_consumed, i, 0] = 1
                Ms[resources_produced, i, 1] = 1
                Ms[resources_toxic, i, 0] = -1

            adj_U = np.zeros(shape=(S, S), dtype=bool)
            Me = np.empty(shape=(S, S), dtype=object)
            for i in range(S) :
                for j in range(S) :
                    Me[i, j] = []

            edge_list = []
            for i in range(S) :
                resources_consumed_i = np.where(Ms[:, i, 0] != 0)[0]
                resources_toxic_i = np.where(Ms[:, i, 0] < 0)[0]
                resources_competition = [int(r) for r in resources_consumed_i if np.sum(Ms[r, :, 0] != 0) > 1]                              # if there is at least one competitor (two that consume the same resource)
                resource_cooperation = [int(r) for r in resources_consumed_i if np.sum(Ms[r, :, 1] != 0) > 0 and Ms[r, i, 0] > 0]           # if there is at least one producer (and the resource is beneficial)
                resources_no_producer = [int(r) for r in resources_consumed_i if Ms[r, :, 1].sum() == 0 and r not in resources_competition] # resources consumed but not produced by anyone (no interaction)
                resources_produced_i = np.where(Ms[:, i, 1] > 0)[0]
                resources_produced_no_consumer = [int(r) for r in resources_produced_i if np.sum(Ms[r, :, 0] != 0) == 0]                    # resources produced but not consumed by anyone (no interaction)
                
                for r in resource_cooperation :
                    producers = np.where(Ms[r, :, 1] > 0)[0].tolist()
                    for j in producers :
                        #if j != i :        this avoids self-loops
                        adj_U[i, j] = adj_U[j, i] = True
                        Me[j, i].append(int(r))
                        edge_list.append((j, i, {'weight' : 1, 'resource' : int(r)}))
                
                for r in resources_toxic_i :
                    producers = np.where(Ms[r, :, 1] > 0)[0].tolist()
                    for j in producers :
                        # if j != i :       this avoids self-loops
                        adj_U[i, j] = adj_U[j, i] = True
                        Me[j, i].append(int(-r))
                        edge_list.append((j, i, {'weight' : -1, 'resource' : int(r)}))
                
                for r in resources_competition :
                    competitors = np.where(Ms[r, :, 0] != 0)[0].tolist()
                    for j in competitors :
                        if j > i :
                            if Ms[r,i,0] > 0 and Ms[r,j,0] > 0 :  # if the resource is beneficial for both
                                adj_U[i, j] = adj_U[j, i] = True
                                Me[j, i].append(complex(0, int(r)))
                                Me[i, j].append(complex(0, int(r)))
                                edge_list.append((i, j, {'weight' : -1, 'resource' : complex(0, int(r))}))
                                edge_list.append((j, i, {'weight' : -1, 'resource' : complex(0, int(r))}))
                            elif Ms[r,i,0] > 0 and Ms[r,j,0] < 0 :  # if for i is beneficial and for j is toxic, i helps j (removes toxic resource) while j damages i
                                adj_U[i, j] = adj_U[j, i] = True
                                Me[j, i].append(complex(0, int(r)))
                                Me[i, j].append(int(r))
                                edge_list.append((i, j, {'weight' : -1, 'resource' : complex(0, int(r))}))
                                edge_list.append((j, i, {'weight' : 1, 'resource' : int(r)}))
                            elif Ms[r,i,0] < 0 and Ms[r,j,0] > 0 :  # if for i is toxic and for j is beneficial, j helps i (removes toxic resource) while i damages j
                                adj_U[i, j] = adj_U[j, i] = True
                                Me[j, i].append(int(r))
                                Me[i, j].append(complex(0, int(r)))
                                edge_list.append((i, j, {'weight' : 1, 'resource' : int(r)}))
                                edge_list.append((j, i, {'weight' : -1, 'resource' : complex(0, int(r))}))
                            else :  # if the resource is toxic for both, they benefit from each other
                                adj_U[i, j] = adj_U[j, i] = True
                                Me[j, i].append(int(r))
                                Me[i, j].append(int(r))
                                edge_list.append((i, j, {'weight' : 1, 'resource' : int(r)}))
                                edge_list.append((j, i, {'weight' : 1, 'resource' : int(r)}))

                if len(resources_no_producer) > 0 :
                    # add edge from env to i (just for visualization purposes)
                    for r in resources_no_producer :
                        adj_U[-1, i] = adj_U[i, -1] = True
                        edge_list.append((adj_U.shape[0]-1, i, {'weight' : 1, 'resource' : int(r)}))
                if len(resources_produced_no_consumer) > 0 :
                    # add edge from i to env (just for visualization purposes)
                    for r in resources_produced_no_consumer :
                        adj_U[i, -1] = adj_U[-1, i] = True
                        edge_list.append((i, adj_U.shape[0]-1, {'weight' : 1, 'resource' : int(r)}))
                if len(resources_no_producer) == 0 and len(resources_produced_no_consumer) == 0 and len(resources_competition) == 0 and len(resource_cooperation) == 0 and len(resources_toxic_i) == 0 :
                    # isolated node, add the node without edges (synthetic self-loop)
                    edge_list.append((i, i, {'weight' : None, 'resource' : None}))
                            
            adj_U = np.where(adj_U, 1, 0)
            # See if the edge list is simple (no multiple edges between nodes),in that case
            # we can obtain a directed adjacency matrix
            seen_edges = set()
            adj = None
            has_multiple_resources = False
            for u, v, data in edge_list :
                if (u, v) in seen_edges :
                    has_multiple_resources = True
                    break
                else :
                    seen_edges.add((u, v))
            if not has_multiple_resources :
                adj = np.zeros(shape=(S, S), dtype=np.int8)
                for u, v, data in edge_list :
                    if data['weight'] is not None :
                        if isinstance(data['resource'], complex) :
                            adj[u, v] = -1
                        else :
                            adj[u, v] = data['weight']

        case 'Lotka Volterra' :
            S = len(matrices['mu'])

            adj = np.zeros(shape=(S, S), dtype=np.int8)
            adj[matrices['alpha'] > 0] = 1
            adj[matrices['alpha'] < 0] = -1
            adj_U = ((adj != 0) | (adj.T != 0)).astype(np.int8)
            edge_list = None

            # Add fictitious environment node to the matrices
            matrices['mu'] = np.append(matrices['mu'], 0)
            matrices['alpha'] = np.vstack((matrices['alpha'], np.zeros(S)))
            matrices['alpha'] = np.hstack((matrices['alpha'], np.zeros((S+1, 1))))
        case _ :
            raise ValueError(f"Model <{model}> not implemented! Please choose one from: {MODELS}")

    return adj, adj_U, edge_list