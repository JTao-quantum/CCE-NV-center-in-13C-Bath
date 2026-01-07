import numpy as np
import matplotlib.pyplot as plt

def plot_cce_contribution(time_space, cluster_mapping_all, irreducible_store):
    plt.figure(figsize=(6,4))
    colors = ['lightblue', 'r', 'g', 'm', 'c', 'y', 'orange', 'purple', 'brown', 'pink']

    # Initialize L_total with irreducible contributions from all orders
    L_total = np.ones(len(time_space), dtype=np.complex128)
    
    # Plot each truncation order
    for order_idx, clusters_in_order in enumerate(cluster_mapping_all):
        current_order = order_idx + 1
        
        # Calculate the product of irreducible terms for the current order
        P_current_order = np.ones(len(time_space), dtype=np.complex128)
        
        for cluster_indices in clusters_in_order:
            cluster_key = tuple(sorted(map(int, cluster_indices)))
            if cluster_key in irreducible_store:
                P_current_order *= irreducible_store[cluster_key]
        
        # Update total coherence: L^(m) = product of all L_tilde up to order m
        contribution = np.abs(-np.log(np.abs(L_total * P_current_order)) + np.log(np.abs(L_total)))

        L_total = L_total * P_current_order

        # if current_order == 1:
        #     continue
        # Plot current truncation order
        color_idx = (current_order - 1) % len(colors)
        plt.plot(time_space*1e-3, contribution, 
                 color=colors[color_idx], linestyle='-', linewidth=2,
                 label=f'CCE-{current_order}')
    
    plt.plot(time_space*1e-3, np.abs(np.log(np.abs(L_total))), 'k--',  label='Exact')

    plt.yscale('log')
    plt.xscale('log')
    plt.xlabel("Time (s)")
    plt.ylabel(r"Contribution to $-ln|\mathcal{L}(t)|$")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

def plot_cce_convergence(time_space, cluster_mapping_all, irreducible_store):
    """
    Plot the coherence function L(t) for different CCE truncation orders.
    
    Parameters:
    -----------
    time_space : np.array
        Array of time points
    cluster_mapping_all : list of np.array
        List containing cluster indices for each order
    irreducible_store : dict
        Dictionary containing irreducible cluster contributions
    """
    fig, [ax0,ax1] = plt.subplots(1,2, figsize=(12, 4))
    
    # Colors for different orders
    colors = ['b', 'r', 'g', 'm', 'c', 'y', 'orange', 'purple', 'brown', 'pink']
    linestyle = ['-', '-', '--', ':', '-.', '--', ':','-.']
    
    # Initialize L_total with irreducible contributions from all orders
    L_total = np.ones(len(time_space), dtype=np.complex128)
    
    # Plot each truncation order
    for order_idx, clusters_in_order in enumerate(cluster_mapping_all):
        current_order = order_idx + 1
        
        # Calculate the product of irreducible terms for the current order
        P_current_order = np.ones(len(time_space), dtype=np.complex128)
        
        for cluster_indices in clusters_in_order:
            cluster_key = tuple(sorted(map(int, cluster_indices)))
            if cluster_key in irreducible_store:
                P_current_order *= irreducible_store[cluster_key]
        
        # Update total coherence: L^(m) = product of all L_tilde up to order m
        L_total = L_total * P_current_order
    
        # Plot current truncation order
        color_idx = (current_order - 1) % len(colors)
        ax0.plot(time_space * 1e3, np.abs(L_total), 
                 color=colors[color_idx], linestyle=linestyle[color_idx], linewidth=2,
                 label=f'CCE-{current_order}')
        ax1.plot(time_space * 1e3, np.abs(L_total), 
                 color=colors[color_idx], linestyle=linestyle[color_idx], linewidth=2,
                 label=f'CCE-{current_order}')

    ax1.set_yscale('log')
    ax0.set_ylim(-0.05,1.05)
    ax0.set_xlabel(r"Time ($\mu$s)")
    ax0.set_ylabel(r"Coherence $|\mathcal{L}(t)|$")
    ax0.legend()
    ax0.grid(True, alpha=0.3)
    ax1.set_xlabel(r"Time ($\mu$s)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()

def plot_final_signal(L_final, time_space):
    """
    Plot the total coherence L(t).
    """
    plt.figure(figsize=(6, 4))
    
    plt.plot(time_space * 1e3, np.real(L_final), 'k-', linewidth=1.5, label='Real Part')
    plt.plot(time_space * 1e3, np.imag(L_final), 'r--', linewidth=1.0, alpha=0.5, label='Imag Part')
    
    plt.title("Total Coherence Function L(t)")
    plt.xlabel(r"Time ($\mu$s)")
    plt.ylabel("Coherence")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()