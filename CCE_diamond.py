import numpy as np
import matplotlib.pyplot as plt
from bath_13C import generate_c13_within_cutoff
from Compute_Coherence import *
from save_load_data import *
from plot_cce import *

if __name__ == '__main__':
    # 定义参数
    params = {
        'B_z': 500.,#Gauss
        'detuning': 1e3,  #kHz   
        'cluster_order': 1,
        'cutoff_dipolar': 8.0, #A
        'cutoff_distance_A': 40.0, #A
        'seed': 201,
        'n': 0
    }
    
    time_space = np.linspace(0.,2., 401)*1e-3
    # time_space = np.logspace(-5,0,500)
    
    # 检查是否已有数据
    existing_file = find_data_file(params)
    if existing_file:
        print(f"找到现有数据文件: {existing_file}")
        user_input = input("是否重新计算？(y/n): ")
        if user_input.lower() != 'y':
            # 加载现有数据
            time_space, cluster_mapping_all, irreducible_store, loaded_params = load_simulation_data(existing_file)
            L_total = np.ones(len(time_space), dtype=np.complex128)
            for order_idx, clusters_in_order in enumerate(cluster_mapping_all):
                P_current_order = np.ones(len(time_space), dtype=np.complex128)
                for cluster_indices in clusters_in_order:
                    cluster_key = tuple(sorted(map(int, cluster_indices)))
                    if cluster_key in irreducible_store:
                        P_current_order *= irreducible_store[cluster_key]
                L_total *= P_current_order
        else:
            # 重新计算
            bath = generate_c13_within_cutoff(cutoff_distance_A=params['cutoff_distance_A'], seed=params['seed']) 
            coherence_all, cluster_mapping_all = CCE_CPMG(
                time_space, 
                bath, 
                params['B_z'], 
                params['detuning'], 
                params['cluster_order'],
                pulse_num=params['n'], 
                cutoff_dipolar=params['cutoff_dipolar'], 
                n_jobs=None, 
                show_progress=True
            )
            L_total, irreducible_store = compute_final_coherence(
                coherence_all, 
                cluster_mapping_all, 
                epsilon=0.
            )
            # 保存新计算的数据
            save_simulation_data(time_space, cluster_mapping_all, irreducible_store, params)
    else:
        # 计算新数据
        bath = generate_c13_within_cutoff(cutoff_distance_A=params['cutoff_distance_A'], seed=params['seed']) 
        coherence_all, cluster_mapping_all = CCE_CPMG(
            time_space, 
            bath, 
            params['B_z'], 
            params['detuning'], 
            params['cluster_order'],
            pulse_num=params['n'], 
            cutoff_dipolar=params['cutoff_dipolar'], 
            n_jobs=None, 
            show_progress=True
        )
        L_total, irreducible_store = compute_final_coherence(
            coherence_all, 
            cluster_mapping_all, 
            epsilon=0.
        )
        # 保存数据
        save_simulation_data(time_space, cluster_mapping_all, irreducible_store, params)
    
    # 绘图
    plot_final_signal(L_total, time_space)
    # plot_cce_convergence(time_space, cluster_mapping_all, irreducible_store)
    # plot_cce_contribution(time_space, cluster_mapping_all, irreducible_store)
    plt.show()