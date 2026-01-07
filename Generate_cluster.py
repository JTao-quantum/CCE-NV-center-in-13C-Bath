"""
Spin Bath Cluster Generator

Author: Li Tao 2025/11/23
"""

import numpy as np
from scipy.spatial.distance import pdist, squareform


def _get_adjacency_matrix(bath, num_spin, cutoff_dipolar):
    """
    Args:
        bath (object): Object containing x, y, z coordinate arrays.
        num_spin (int): Number of spins to consider.
        cutoff_dipolar (float): Cutoff distance for connectivity judgment.
    
    Returns:
        np.ndarray: Boolean N x N adjacency matrix.
                    True if distance between spin i and j is within cutoff radius.
    """
    # Extract coordinates
    coords = np.column_stack([bath.x[:num_spin], bath.y[:num_spin], bath.z[:num_spin]])
    
    # 1. pdist computes condensed 1D distance array (memory efficient)
    condensed_distances = pdist(coords)
    
    # 2. Direct comparison on condensed array to get condensed boolean array
    condensed_adjacency = condensed_distances <= cutoff_dipolar
    
    # 3. Use squareform to convert condensed boolean array to full square adjacency matrix
    #    Diagonal is automatically filled with False, which is exactly what we need.
    adjacency_matrix = squareform(condensed_adjacency)
    
    return adjacency_matrix


def bath_cluster(bath, cluster_order, cutoff_dipolar=8.0):
    """
    A cluster is valid if the distance between any two spins in the cluster is 
    less than or equal to cutoff_dipolar. This function finds all valid clusters
    of sizes from 1 to cluster_order.
    
    Args:
        bath (object): Environment object containing spin coordinates and count.
        cluster_order (int): Maximum order (size) of clusters to generate.
        cutoff_dipolar (float, optional): Cutoff distance for dipole interactions 
                                           within clusters (in Angstroms).
                                           Defaults to 8.0.
    
    Returns:
        list: A list of length (cluster_order + 1), where:
              - cluster[0] is empty (for 0-order, not used)
              - cluster[k] contains all k-th order clusters as numpy arrays of spin indices
    """
    n_spins = bath.N
    if cluster_order < 1:
        return [[]]
    
    # Initialize result structure with sets for efficient deduplication
    clusters_by_order = [set() for _ in range(cluster_order + 1)]
    
    # --- Add all order-1 clusters ---
    if cluster_order >= 1:
        for i in range(n_spins):
            clusters_by_order[1].add((i,))  # Use tuple for set compatibility

    # Return early if only order-1 clusters are needed
    if cluster_order < 2:
        # Convert sets to lists of numpy arrays
        return [list(clusters_by_order[0])] + [
            [np.array(cluster, dtype=int) for cluster in clusters_by_order[i]] 
            for i in range(1, cluster_order + 1)
        ]

    # --- Step 1: Precompute adjacency matrix ---
    adjacency_matrix = _get_adjacency_matrix(bath, n_spins, cutoff_dipolar)

    # --- Step 2: Backtracking search with pruning ---
    def generate_clusters_recursive(start_index, current_cluster):
        current_order = len(current_cluster)
        
        # Add current cluster to results (order >= 2)
        if current_order >= 2:
            # Use frozenset for efficient deduplication (order doesn't matter for clusters)
            clusters_by_order[current_order].add(tuple(current_cluster))
        
        # Stop if reached maximum order
        if current_order == cluster_order:
            return

        # Iterate through possible next members with pruning
        for i in range(start_index, n_spins):
            # Fast pruning: check connectivity to all current members
            if all(adjacency_matrix[i, member] for member in current_cluster):
                generate_clusters_recursive(i + 1, current_cluster + [i])

    # --- Step 3: Start search ---
    for i in range(n_spins):
        generate_clusters_recursive(i + 1, [i])
    
    # --- Step 4: Convert sets to final format ---
    result = [[]]  # order 0 (empty)
    for order in range(1, cluster_order + 1):
        # Convert tuples to numpy arrays
        result.append([np.array(cluster, dtype=int) for cluster in clusters_by_order[order]])

    print("─" * 50)
    print("        SPIN CLUSTERS GENERATION COMPLETE")
    print("─" * 50)
    print(f"Max CCE Order: {cluster_order}")
    print(f"Cutoff distance: {cutoff_dipolar} Å")
    print("Clusters composition:")
    for i in range(1, cluster_order+1):
        print(f"  CCE-{i}: {len(result[i])} clusters")
    print("─" * 50)
    
    return result

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from bath_13C import generate_c13_within_cutoff
    import time
    bath = generate_c13_within_cutoff(cutoff_distance_A=40.0, seed=2)
    t1 = time.time()
    cluster = bath_cluster(bath, 6, cutoff_dipolar=8.0)
    t2 = time.time()
    print('time cost = ',t2-t1)

    # add 3D axis
    fig = plt.figure(figsize=(10,10))
    ax = fig.add_subplot(projection='3d')

    # First plot the positions of the bath
    ax.scatter3D(0, 0, 0, c='r', marker='D')
    bath_A= np.array(bath.A)
    bath_Azx = np.sqrt(bath_A[:,2,0]**2+bath_A[:,2,1]**2)
    colors = bath_Azx
    scatter = ax.scatter3D(bath.x, bath.y, bath.z, c=colors, cmap='tab20b')
    cbar = fig.colorbar(scatter, ax=ax, shrink=0.6, aspect=20)
    cbar.set_label('|A$_{zx}$|', fontsize=12)

    for c in cluster[2]:
        ax.plot3D(bath.x[c], bath.y[c], bath.z[c], color="gray")

    for c in cluster[3]:
        ax.plot3D(bath.x[c], bath.y[c], bath.z[c], color="#FF7768", ls='-', lw=0.5)

    ax.set(xlabel='x (A)', ylabel='y (A)', zlabel='z (A)')
    plt.tight_layout()
    plt.show()