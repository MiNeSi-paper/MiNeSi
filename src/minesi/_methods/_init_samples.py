import logging
from typing import Optional

import numpy as np
import pandas as pd
import networkx as nx

from .._utils._loader import _load_preset

class RandomPath :
    start = None
    S = None
    adj = None

    @classmethod
    def initialize(cls, adj:np.ndarray, options:list=None, rng:Optional[np.random.Generator]=None) -> None :
        # if options is given then all the instances of the class will start from the same node
        if options is not None :
            cls.start = rng.choice(options)
        cls.S = adj.shape[0]
        cls.adj = adj

    def __init__(self, steps:int,
                 logger:logging.Logger=None, rng:Optional[np.random.Generator]=None) -> None :
        self.logger = logger
        self.rng = rng if rng is not None else np.random.default_rng()
        self.steps = steps
        self.current = self.rng.choice(RandomPath.S)
        self.path = [self.current]
    
    def step(self) -> None :
        neighbors = RandomPath.adj[self.current, :].nonzero()[0]
        if all([i in self.path for i in neighbors]) :
            # dead end, start from a node connected to the path
            available_nodes = []
            for i in self.path :
                neighbors = RandomPath.adj[i, :].nonzero()[0]
                available_nodes.extend([j for j in neighbors if j not in self.path])
            try :
                next_node = self.rng.choice(available_nodes)
            except ValueError :
                self.logger.warning(f'No available node connected to the path, picking a random node')
                next_node = self.rng.choice([i for i in range(RandomPath.S) if i not in self.path])    
            self.path.append(next_node)
            self.current = next_node
        else :
            # pick a random neighbor
            available_nodes = [i for i in neighbors if i not in self.path]
            try :
                next_node = self.rng.choice(available_nodes)
            except ValueError :
                # Could happen if the interaction graph is not fully connected
                self.logger.warning(f'No available node connected to the path, picking a random node')
                next_node = self.rng.choice([i for i in range(RandomPath.S) if i not in self.path])
            self.path.append(next_node)
            self.current = next_node
    
    def get_path(self) -> list[int] :
        while len(self.path) < self.steps :
            self.step()

        return self.path
    
def _colonization(species_per_sample:int, B:int,
                  adj_U:np.ndarray, adj:np.ndarray, method:str,
                  ensure_viability:bool, force_no_fill:bool,
                  logger:Optional[logging.Logger]=None,
                  rng:Optional[np.random.Generator]=None) -> np.ndarray :
    """
    Function to randomly colonize the B samples that we want to simulate. Each sample will have
    `S_per_sample` different species and the total number of unique species is S (number of rows of the final count table).
    The species in one sample are obtained through a random path along the adajcency matrix.
    After the species have been selected the function randomly selects S intensity values from the preset 
    that will be the initial abundances of the S species.

    :params S_per_sample:   Number of species that will colonize each sample
    :type S_per_sample:     int
    :params B:              Number of biological samples to initialize
    :type B:                int
    :params adj:            Adjacency matrix representing the interaction network.
    :type adj:              np.ndarray
    :params method:         Method to use for the colonization, either `stochastic` or `uniform`.
    :type method:           str

    :return:               A boolean array indicating the presence of species in each sample, with shape `((S+1), B)`.
    :rtype:                np.ndarray
    """
    # remove env node
    adj_copy = adj_U[:-1, :-1].copy()
    S = adj_copy.shape[0]
    METHODS = ['stochastic']
    match method :
        case 'stochastic' :
            # Stochastic colonization
            N0_bin = np.zeros(shape=(S+1,B), dtype=np.int8)
            paths = []
            RandomPath.initialize(adj=adj_copy, rng=rng)
            for _ in range(B) :
                agent = RandomPath(steps=species_per_sample, logger=logger, rng=rng)
                paths.append(agent.get_path())
            selected_nodes = list(set(elem for sublist in paths for elem in sublist))

            # Check if the number of selected nodes is equal to S (if the number of samples is low it can happen that
            # the number of selected nodes is less than S)
            if not force_no_fill :
                paths, selected_nodes = _check_colonization(selected_nodes=selected_nodes,
                                                            paths=paths, adj=adj, adj_U=adj_U,
                                                            ensure_viability=ensure_viability,
                                                            logger=logger, rng=rng)
            else :
                logger.warning(f"Forcing no filling of the colonization. This could lead, expecially for low sample size, to some taxa not being present in any sample. Use with caution.")

            for icol, path in enumerate(paths) :
                for node in path :
                    irow = selected_nodes.index(node)
                    N0_bin[irow, icol] += 1
        case _ :
            raise ValueError(f"Method <{method}> not implented for colonization. Please choose one from: {METHODS}")

    logger.info(f"Colonization completed. On average {N0_bin.sum(axis=0).mean():.2f} species per sample and {N0_bin.sum(axis=1).mean():.2f} samples per species.")

    return N0_bin

def _check_colonization(selected_nodes:list[int],
                        paths:list[list[int]],
                        adj:np.ndarray, adj_U:np.ndarray,
                        ensure_viability:bool,
                        logger:Optional[logging.Logger]=None,
                        rng:Optional[np.random.Generator]=None) -> tuple[list[list[int]], list[int]] :
    """
    Function to check if the colonization is valid. The function checks if the number of taxa in the paths
    is equal to S and if the paths are connected to the regional adjacency matrix.
    """
    G_u = nx.from_numpy_array(adj_U[:-1, :-1].copy(), edge_attr=None, create_using=nx.Graph)
    dist = nx.floyd_warshall_numpy(G_u)
    S = adj_U.shape[0] - 1

    # Check if the number of taxa in the paths is equal to S
    nodes_to_add = S - len(selected_nodes)
    if nodes_to_add != 0 :
        unvisited_set = set(range(S)) - set(selected_nodes)
        nodes_added_to_paths = np.zeros(shape=(len(paths),))
        for univisited_node in unvisited_set :
            dist_to_paths = np.array([np.inf] * len(paths))
            for i, path in enumerate(paths) :
                dist_to_paths[i] = dist[univisited_node, path].min()
            # Find the path with the minimum distance to the unvisited node
            idx_path = np.where(dist_to_paths == dist_to_paths.min())[0]
            if len(idx_path) == 1 :
                # If there is only one path with the minimum distance, add the unvisited node to that path
                paths[idx_path[0]].append(univisited_node)
                selected_nodes.append(univisited_node)
                nodes_added_to_paths[idx_path[0]] += 1
            else :
                # If there are multiple paths with the minimum distance, choose the one with the least nodes added
                idx_path = np.argmin(nodes_added_to_paths[idx_path])
                paths[idx_path].append(univisited_node)
                selected_nodes.append(univisited_node)
                nodes_added_to_paths[idx_path] += 1

    if nodes_to_add > 0 :
        logger.warning(f"Added {nodes_to_add} taxa to each sample to fill the final count table.")

    # BUG some taxa get removed from all paths
    if ensure_viability :
        G = nx.from_numpy_array(adj[:-1, :-1].copy(), create_using=nx.DiGraph)
        # Ensure that nodes with a toxic incoming edge are present in one path where the source node is not present
        ## Find all the nodes with a toxic incoming edge
        toxic_edges = [(i, j) for i, j in G.edges() if G[i][j]['weight'] < 0 and (not G.has_edge(j, i) or G[j][i]['weight'] > 0)]
        nodes_toxic_in = set([j for i, j in toxic_edges])
        d = {t : [s for s, _ in toxic_edges if _==t] for t in nodes_toxic_in}
        affected_paths = dict()
        for target, toxic_producers in d.items() :
            flag = True
            for path in paths :
                if target in path :
                    if all([producer not in path for producer in toxic_producers]) :    # there is a path/sample where the target is present and the toxic producers are not
                        flag = False
                        break
            if flag :   # in all the paths/samples where the target is present also at leat one toxin producer is present
                logger.viability(f"For taxon {target} a toxin producer is present in each of the colonized samples. Removing from one colonized sample all the toxin producers.")
                available_paths = [i for i, path in enumerate(paths) if target in path]
                selected_path = rng.choice(available_paths)
                affected_paths.update({target : selected_path})
                # Remove the toxin producers from the selected path
                for i, producer in enumerate(toxic_producers) :
                    if producer in paths[selected_path] :
                        paths[selected_path].remove(producer)
                        # Check if the removed producer is still present in another path, if not add it to a random path
                        if all([producer not in path for j, path in enumerate(paths) if j != selected_path]) :
                            available_paths = []
                            for j in range(len(paths)) :
                                if j != i :
                                    if j in affected_paths.values() :
                                        sensible_taxa = [k for k, v in affected_paths.items() if v == j]
                                        if producer not in [d[k] for k in sensible_taxa] :
                                            available_paths.append(j)
                                    else :
                                        available_paths.append(j)
                            if len(available_paths) == 0 :
                                available_paths = [j for j in range(len(paths)) if j != selected_path]
                            new_path = rng.choice(available_paths)
                            paths[new_path].append(producer)

        # Ensure that nodes that consume only one resource in competition with other nodes are present in one path where the competitors are not present
        ## Find all the nodes that consume only one resource in competition with other nodes
        nodes_1_competition = []
        competitors = dict()
        for n in G.nodes() :
            if G.in_degree(n) == 1 :
                m = list(G.predecessors(n))[0]
                if (m, n) in G.edges() and (n, m) in G.edges() :
                    if G[m][n]['weight'] < 0 and G[n][m]['weight'] < 0 :
                        nodes_1_competition.append(n)
                        competitors.update({n : [m]})
        affected_paths = dict()
        for target, comp in competitors.items() :
            flag = True
            for path in paths :
                if target in path :
                    if all([producer not in path for producer in comp]) :    # there is a path/sample where the target is present and the competitors are not
                        flag = False
                        break
            if flag :   # in all the paths/samples where the target is present also at leat one competitor is present
                logger.viability(f"For taxon {target} (which consumes only one resource) a competitor is present in each of the colonized samples. Removing from one colonized sample all the competitors.")
                available_paths = [i for i, path in enumerate(paths) if target in path]
                selected_path = rng.choice(available_paths)
                affected_paths.update({target : selected_path})
                # Remove the toxin producers from the selected path
                for i, c in enumerate(comp) :
                    if c in paths[selected_path] :
                        paths[selected_path].remove(c)
                        # Check if the removed producer is still present in another path, if not add it to a random path
                        if all([c not in path for j, path in enumerate(paths) if j != selected_path]) :
                            available_paths = []
                            for j in range(len(paths)) :
                                if j != i :
                                    if j in affected_paths.values() :
                                        sensible_taxa = [k for k, v in affected_paths.items() if v == j]
                                        if c not in [d[k] for k in sensible_taxa] :
                                            available_paths.append(j)
                                    else :
                                        available_paths.append(j)
                            if len(available_paths) == 0 :
                                available_paths = [j for j in range(len(paths)) if j != selected_path]
                            new_path = rng.choice(available_paths)
                            paths[new_path].append(c)

    return paths, selected_nodes

def _init_taxa(N_bin:np.ndarray, preset:str,
               taxa_intensity_method:str,
               logger:Optional[logging.Logger]=None,
               rng:Optional[np.random.Generator]=None) -> tuple[np.ndarray, np.ndarray] :
    """
    Function to extract the initial species from a preset file. The preset file is a csv file
    """
    METHODS = ['random', 'fixed', 'fixed_noise']
    S, B = N_bin.shape
    df = _load_preset(preset)
    intensity = df['intensity']
    variability = df['variability']
    # Remove possible taxa that had variability equal to NaN. i.e., those taxa that
    # had the same intensity value across all samples (very unlikely) or that had no intensity value (likely)
    intensity = intensity[~np.isnan(variability)]
    if len(intensity) < S :
        logger.warning(f"Preset <{preset}> has only {len(intensity)} taxa, but {S} taxa are required. Recicling values to fill the gap.")
        fill = intensity.sample(n=S - len(intensity), replace=True)
        fill.index = [f"S_{i}" for i in range(len(intensity), S)]
        intensity = pd.concat([intensity, fill])

    N0 = np.full_like(N_bin, fill_value=0, dtype=np.int64)
    taxa_names = rng.choice(intensity.index, size=S-1, replace=False)
    intensity = intensity[taxa_names]
    match taxa_intensity_method :
        case 'random' :
            for icol in range(B) :
                idx_taxa = N_bin[:, icol] != 0           # The taxa that are present in the i-th sample
                N0[idx_taxa, icol] = np.ceil(rng.choice(intensity, size=np.sum(idx_taxa), replace=False))
        case 'fixed' :
            for irow in range(S-1) :
                idx_sample = N_bin[irow, :] != 0
                N0[irow, idx_sample] = np.ceil(intensity.iloc[irow])
        case 'fixed_noise' :
            for irow in range(S-1) :
                idx_sample = N_bin[irow, :] != 0         # The samples where the i-th taxa is present
                N0[irow, idx_sample] = np.ceil(intensity.iloc[irow] + rng.normal(loc=0, scale=intensity.iloc[irow] * 0.15, size=np.sum(idx_sample)))
        case _ :
            raise ValueError(f"Method <{taxa_intensity_method}> not implemented! Please choose one from: {METHODS}")

    return N0, taxa_names