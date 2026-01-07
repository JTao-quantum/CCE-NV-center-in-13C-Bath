"""
Solving time evolution through exact diagonalization

Author: Li Tao 2025/11/23
"""

import numpy as np
import multiprocessing
from itertools import combinations
from functools import partial
from tqdm import tqdm
from Generate_cluster import bath_cluster
from Generate_Hamiltonian import HamiltonianGenerator
import os
import gc
import time

def init_worker():
    """Worker process initialization"""
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1' 
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

def get_optimal_chunksize(n_clusters, n_jobs, cce_order, time_steps):
    if cce_order == 1:
        return max(2, n_clusters // (n_jobs * 2))
    elif cce_order == 2:
        return max(2, n_clusters // (n_jobs * 3))
    elif cce_order == 3:
        return max(1, n_clusters // (n_jobs * 6))
    else:
        return max(1, n_clusters // (n_jobs * 8))
    
def set_polar_bath(bath, index_nuclear):
    result = np.array([[0.,0.,0.],
                    [0.,0.5,0.5],
                    [0.,0.5,0.5]],
                    dtype = np.complex128)
    theta = 1.0
    I2 = np.array([[0.5,0.],[0.,0.5]], dtype=np.complex128)
    sx = np.array([[0.,1.],[1.,0.]], dtype=np.complex128)
    sy = np.array([[0.,-1j],[1j,0.]], dtype=np.complex128)
    sz = np.array([[1.,0.],[0.,-1.]], dtype=np.complex128)

    rho_13C_list = []
    for i in index_nuclear:
        d = np.linalg.norm(bath.positions[:,i])
        pol = 0.5*np.exp(-(d/10)**2)
        rhoB = I2 + pol*(np.cos(theta)*sx+np.sin(theta)*sz)
        rho_13C_list.append(rhoB)

    for rho in rho_13C_list:
        result = np.kron(result, rho)

    return result

def set_Gaussian_polar_bath(bath, index_nuclear):
    rhoS = np.array([[0.,0.,0.],
                    [0.,0.5,0.5],
                    [0.,0.5,0.5]],
                    dtype = np.complex128)

    rho_13C_list = []
    for i in index_nuclear:
        d = np.linalg.norm(bath.positions[:,i])
        pol = 0.5*np.exp(-(d/20)**2)
        rho_13C_list.append(np.array([[0.5+pol,0.],
                                      [0.,0.5-pol]],dtype=np.complex128))
    result = rhoS.copy()
    for rho in rho_13C_list:
        result = np.kron(result, rho)

    return result

def set_thermal_bath(bath, index_nuclear):
    rhoS = np.array([[0.,0.,0.],
                    [0.,0.5,0.5],
                    [0.,0.5,0.5]],
                    dtype = np.complex128)

    rho_13C_list = []
    for i in index_nuclear:
        rho_13C_list.append(np.array([[0.5,0.],
                                      [0.,0.5]],dtype=np.complex128))
    result = rhoS.copy()
    for rho in rho_13C_list:
        result = np.kron(result, rho)

    return result

def get_reduced_density_matrix(rho_total, dim_S, dim_B):

    rho_reshaped = rho_total.reshape(dim_S, dim_B, dim_S, dim_B)
    rho_S = np.einsum('ikjk->ij', rho_reshaped)
    
    return rho_S

def compute_final_coherence(coherence_all, cluster_mapping_all, epsilon=1e-6):
    """
    Compute final coherence L(t) using CCE with Regularization.
    
    L_total(t) = Product_{all C} ( L_tilde_C(t) )
    
    L_tilde = (L_exact * conj(L_sub)) / (|L_sub|^2 + epsilon^2)
    
    Parameters:
    coherence_all (list): Output from CCE_FID. List of arrays with shape (num_clusters, 1, num_time_steps).
    cluster_mapping_all (list): Output from CCE_FID. List of arrays with shape (num_clusters, order).
    
    Returns:
    np.array: The final total coherence function over time.
    dict: A dictionary containing the irreducible contribution of each cluster (useful for analysis).
    """
    
    # Determine time steps
    num_time_steps = 0
    for res in coherence_all:
        if len(res) > 0 and res.shape[-1] > 0:
            num_time_steps = res.shape[-1]
            break
            
    if num_time_steps == 0:
        return np.array([]), {}

    L_total = np.ones(num_time_steps, dtype=np.complex128)
    irreducible_store = {}
    
    for order_idx, (clusters_in_order, coherence_in_order) in enumerate(zip(cluster_mapping_all, coherence_all)):
        current_order = order_idx + 1
        
        for i in range(len(clusters_in_order)):
            cluster_indices = clusters_in_order[i]
            cluster_key = tuple(sorted(map(int, cluster_indices)))
            
            # L_exact shape: (T,)
            L_exact = coherence_in_order[i].flatten()
            
            # Calculate product of irreducible contributions from proper sub-clusters
            sub_cluster_product = np.ones(num_time_steps, dtype=np.complex128)
            
            if current_order > 1:
                for r in range(1, current_order):
                    for sub_cluster in combinations(cluster_key, r):
                        if sub_cluster in irreducible_store:
                            sub_cluster_product *= irreducible_store[sub_cluster]
            
            # Apply Regularization Method to handle singularities (division by zero)
            # Instead of L_tilde = L_exact / sub_cluster_product
            numerator = L_exact * np.conj(sub_cluster_product)
            denominator = np.abs(sub_cluster_product)**2 + epsilon**2
            
            L_tilde = numerator / denominator

            irreducible_store[cluster_key] = L_tilde
            L_total *= L_tilde
            
    return L_total, irreducible_store
 

def time_evolution_cpmg(time_space, rho0, dim_S, dim_B, H_total, pulse_num):
    """
    Compute time evolution under CPMG pulse sequence for S=1 system.
    
    Parameters:
    -----------
    time_space : np.array
        Array of total evolution times T
    rho0 : np.array
        Initial density matrix
    dim_S : int
        Dimension of system Hilbert space
    dim_B : int
        Dimension of bath Hilbert space  
    H_total : np.array
        Total Hamiltonian of the system
    pulse_num : int
        Number of π pulses in CPMG sequence
        n=0: FID (free evolution)
        n=1: Hahn echo (T/2 - π - T/2)
        n=2: CPMG-2 (T/4 - π - T/2 - π - T/4)
        etc.
    
    Returns:
    --------
    np.array
        Coherence function over time, normalized by initial coherence
        Shape: (1, len(time_space))
    """
    coherence = []

    eigvals, P = np.linalg.eigh(H_total)
    P_inv = P.conj().T

    pi_pulse_S = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0j], 
        [0.0, -1.0j, 0.0]], dtype=np.complex128)
    pi_pulse_full = np.kron(pi_pulse_S, np.eye(dim_B))

    rho_S_initial = get_reduced_density_matrix(rho0, dim_S, dim_B)
    initial_val = rho_S_initial[1, 2]

    if pulse_num == 0:
        for total_time in time_space:
            exp_D = np.exp(-1j * eigvals * total_time)
            U_total = P @ (exp_D[:, np.newaxis] * P_inv)
            
            rho_t = U_total @ rho0 @ U_total.conj().T
            trace_val = np.trace(rho_t)
            if abs(trace_val - 1.0) > 1e-10:
                rho_t /= trace_val
                
            rho_S = get_reduced_density_matrix(rho_t, dim_S, dim_B)
            coherence.append(rho_S[1, 2])
    else:
        for total_time in time_space:
            tau = total_time / (2 * pulse_num)
            
            exp_tau = np.exp(-1j * eigvals * tau)
            U_tau = P @ (exp_tau[:, np.newaxis] * P_inv)
            
            U_unit = U_tau @ pi_pulse_full @ U_tau
            
            U_total = np.linalg.matrix_power(U_unit, pulse_num)
            
            rho_t = U_total @ rho0 @ U_total.conj().T
            trace_val = np.trace(rho_t)
            if abs(trace_val - 1.0) > 1e-10:
                rho_t /= trace_val
                
            rho_S = get_reduced_density_matrix(rho_t, dim_S, dim_B)
            coherence.append(rho_S[1, 2])

    return np.array([coherence]) / initial_val

def _calculate_single_cluster_cpmg(index, bath, B_z, detuning, time_space, pulse_num):
    """
    Worker function for parallel computation of single cluster evolution.
    
    Parameters:
    -----------
    index : array-like
        Indices of bath spins in the cluster
    bath : object
        Object containing bath spin information
    B_z : float
        External magnetic field strength along Z-axis
    detuning : float
        Microwave frequency detuning from energy gap
    time_space : np.array
        Array of evolution times
    pulse_num : int
        Number of π pulses in CPMG sequence
    
    Returns:
    --------
    np.array
        Coherence function for the given cluster
    """
    start_time = time.time()
    
    hamiltonian_builder = HamiltonianGenerator(
        spin_bath=bath,
        B_field=B_z,
        Detuning=detuning,
        index_nuclear=index
    )
    
    dim_S, dim_B, H_total = hamiltonian_builder.get_total_hamiltonian(
        target='total', secular_approx=True
    )
    
    rho_initial = set_polar_bath(bath, index)
    current_coherence = time_evolution_cpmg(
        time_space, rho_initial, dim_S, dim_B, H_total, pulse_num
    )
    
    compute_time = time.time() - start_time
    
    # Only print long tasks (>30 seconds)
    if compute_time > 30.0:
        print(f"Long task: cluster {index}, time: {compute_time:.1f}s")
    
    # Clean up large objects
    del hamiltonian_builder, H_total, rho_initial
    gc.collect()
    
    return current_coherence

def CCE_CPMG(time_space, bath, B_z, detuning, cluster_order, pulse_num=0, 
             cutoff_dipolar=8.0, n_jobs=None, show_progress=True):
    """
    Calculate Cluster Correlation Expansion for CPMG pulse sequences.
    
    Parameters:
    -----------
    time_space : np.array
        Array of total evolution times
    bath : object
        Object containing bath spin information
    B_z : float
        External magnetic field strength along Z-axis
    detuning : float
        Microwave frequency detuning from energy gap  
    cluster_order : int
        Maximum order of bath clusters to include
    pulse_num : int, optional
        Number of π pulses in CPMG sequence (default: 0 for FID)
    cutoff_dipolar : float, optional
        Cutoff distance for dipolar interactions (default: 8.0)
    n_jobs : int, optional
        Number of parallel processes (default: all CPUs - 1)
    show_progress : bool, optional
        Whether to show progress bars (default: True)
    
    Returns:
    --------
    tuple
        coherence_all : list of np.array
            List where each element contains coherence functions for clusters of given order
            Shape: [order][num_clusters, num_time_steps]
        cluster_mapping_all : list of np.array  
            List where each element contains cluster indices for given order
            Shape: [order][num_clusters, order]
    """
    print(f"Generating clusters up to order {cluster_order} for CPMG-{pulse_num}...")

    cluster_list = bath_cluster(bath, cluster_order, cutoff_dipolar)
    coherence_all = []
    cluster_mapping_all = []

    if n_jobs == None:
        n_jobs = multiprocessing.cpu_count()

    print(f"Starting parallel calculation with {n_jobs} processes")
    print(f"Time steps: {len(time_space)}")

    with multiprocessing.Pool(processes=n_jobs, initializer=init_worker) as pool:
        for cce_order in range(1, cluster_order + 1):
            current_cluster_list = cluster_list[cce_order]
            n_clusters = len(current_cluster_list)
            
            if n_clusters == 0:
                coherence_all.append(np.array([]))
                cluster_mapping_all.append(np.array([]))
                continue

            cluster_mapping_all.append(current_cluster_list)

            worker_func = partial(
                _calculate_single_cluster_cpmg,
                bath=bath, B_z=B_z, detuning=detuning,
                time_space=time_space, pulse_num=pulse_num
            )
            
            # Use memory-aware chunksize optimization
            chunksize = get_optimal_chunksize(
                n_clusters, n_jobs, cce_order, len(time_space)
            )
            
            results_iterator = pool.imap(worker_func, current_cluster_list, chunksize=chunksize)
            
            if show_progress:
                coherence_oneorder = list(tqdm(
                    results_iterator,
                    total=n_clusters,
                    desc=f"CCE-{cce_order}",
                    unit="cluster"
                ))
            else:
                start_time = time.time()
                coherence_oneorder = list(results_iterator)
                end_time = time.time()
                total_time = end_time - start_time
                speed = n_clusters / total_time if total_time > 0 else float('inf')
                print(f"CCE-{cce_order}: Completed {n_clusters} clusters in {total_time:.1f}s ({speed:.1f} clusters/s) chunksize {chunksize}")
            
            coherence_all.append(np.array(coherence_oneorder))
            
            # Clean up between orders
            gc.collect()
        
    return coherence_all, cluster_mapping_all