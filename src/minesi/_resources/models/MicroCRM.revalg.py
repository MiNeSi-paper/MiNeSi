def rev_alg(rules) :
    import numpy as np
    S, M = rules['C'].shape
    Ms = np.zeros(shape=(M, S, 2), dtype=np.int8)
    for i in range(S) :
        resources_consumed = np.where(rules['C'][i, :] > 0)[0]
        resources_toxic = np.where(rules['E'][i, :] < 0)[0]
        resources_produced = np.where(rules['D'][i, :, resources_consumed] > 0)[1]
        Ms[resources_consumed, i, 0] = 1
        Ms[resources_produced, i, 1] = 1
        Ms[resources_toxic, i, 0] = -1

    adj_U = np.zeros(shape=(S+1, S+1), dtype=bool)
    Me = np.empty(shape=(S+1, S+1), dtype=object)
    for i in range(S) :
        for j in range(S) :
            Me[i, j] = []

    edge_list = []
    for i in range(S) :
        resources_consumed_i = np.where(Ms[:, i, 0] != 0)[0]
        resources_toxic_i = np.where(Ms[:, i, 0] < 0)[0]
        resources_competition = [int(r) for r in resources_consumed_i if np.sum(Ms[r, :, 0] != 0) > 1]                      # if there is at least one competitor (two that consume the same resource)
        resource_cooperation = [int(r) for r in resources_consumed_i if np.sum(Ms[r, :, 1] != 0) > 0 and Ms[r,i,0]>0]       # if there is at least one producer (and the resource is beneficial)
        for r in resource_cooperation :
            producers = np.where(Ms[r, :, 1] > 0)[0].tolist()
            for j in producers :
                if j != i :
                    adj_U[i, j] = adj_U[j, i] = True
                    Me[j, i].append(int(r + 1))
                    edge_list.append((j, i, {'weight' : 1, 'resource' : int(r + 1)}))
        for r in resources_toxic_i :
            producers = np.where(Ms[r, :, 1] > 0)[0].tolist()
            for j in producers :
                if j != i :
                    adj_U[i, j] = adj_U[j, i] = True
                    Me[j, i].append(int(-(r + 1)))
                    edge_list.append((j, i, {'weight' : -1, 'resource' : int(-(r + 1))}))
        for r in resources_competition :
            competitors = np.where(Ms[r, :, 0] != 0)[0].tolist()
            for j in competitors :
                if j > i :
                    if Ms[r,i,0] > 0 and Ms[r,j,0] > 0 :  # if the resource is beneficial for both
                        adj_U[i, j] = adj_U[j, i] = True
                        Me[j, i].append(complex(0, int(r + 1)))
                        Me[i, j].append(complex(0, int(r + 1)))
                        edge_list.append((i, j, {'weight' : -1, 'resource' : complex(0, int(r + 1))}))
                        edge_list.append((j, i, {'weight' : -1, 'resource' : complex(0, int(r + 1))}))
                    elif Ms[r,i,0] > 0 and Ms[r,j,0] < 0 :  # if for i is beneficial and for j is toxic, i helps j (removes toxic resource) while j damages i
                        adj_U[i, j] = adj_U[j, i] = True
                        Me[j, i].append(complex(0, int(r + 1)))
                        Me[i, j].append(int(r + 1))
                        edge_list.append((i, j, {'weight' : -1, 'resource' : complex(0, int(r + 1))}))
                        edge_list.append((j, i, {'weight' : 1, 'resource' : int(r + 1)}))
                    elif Ms[r,i,0] < 0 and Ms[r,j,0] > 0 :  # if for i is toxic and for j is beneficial, j helps i (removes toxic resource) while i damages j
                        adj_U[i, j] = adj_U[j, i] = True
                        Me[j, i].append(int(r + 1))
                        Me[i, j].append(complex(0, int(r + 1)))
                        edge_list.append((i, j, {'weight' : 1, 'resource' : int(r + 1)}))
                        edge_list.append((j, i, {'weight' : -1, 'resource' : complex(0, int(r + 1))}))
                    else :  # if the resource is toxic for both, they benefit from each other
                        adj_U[i, j] = adj_U[j, i] = True
                        Me[j, i].append(int(r + 1))
                        Me[i, j].append(int(r + 1))
                        edge_list.append((i, j, {'weight' : 1, 'resource' : int(r + 1)}))
                        edge_list.append((j, i, {'weight' : 1, 'resource' : int(r + 1)}))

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
        adj = np.zeros(shape=(S+1, S+1), dtype=np.int8)
        for u, v, data in edge_list :
            if isinstance(data['resource'], complex) :
                adj[u, v] = -1
            else :
                adj[u, v] = data['weight']

    # Add fictitious environment node to the rules
    rules['C'] = np.vstack((rules['C'], np.zeros(M)))
    rules['D'] = np.concatenate((rules['D'], np.zeros((1, M, M))), axis=0)
    rules['E'] = np.vstack((rules['E'], np.zeros(M)))
