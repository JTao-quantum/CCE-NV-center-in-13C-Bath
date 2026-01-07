import numpy as np
import pickle
import os

def ensure_simulation_data_dir():
    """确保Simulation Data文件夹存在"""
    data_dir = "Simulation Data"
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"创建文件夹: {data_dir}")
    return data_dir

def save_simulation_data(time_space, cluster_mapping_all, irreducible_store, params, filename=None):
    """
    保存模拟数据到Simulation Data文件夹
    
    Parameters:
    -----------
    time_space : np.array
        时间数组
    cluster_mapping_all : list of np.array
        每个元素是array，形状为[num_clusters, order]，包含簇索引
    irreducible_store : dict
        字典，键为簇的tuple，值为该簇的不可约贡献(复数数组)
    params : dict
        参数字典
    filename : str, optional
        文件名
    """
    # 确保数据文件夹存在
    data_dir = ensure_simulation_data_dir()
    
    if filename is None:
        # 根据参数自动生成文件名
        filename = (f"CCE_data_Bz{params['B_z']}_det{params['detuning']}_"
                   f"order{params['cluster_order']}_dipcut{params['cutoff_dipolar']}_"
                   f"distcut{params['cutoff_distance_A']}_seed{params['seed']}_"
                   f"pulses{params['n']}.pkl")
    
    # 添加文件夹路径
    filepath = os.path.join(data_dir, filename)
    
    data = {
        'time_space': time_space,
        'cluster_mapping_all': cluster_mapping_all,
        'irreducible_store': irreducible_store,
        'params': params
    }
    
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    
    print(f"数据已保存到: {filepath}")
    return filepath

def load_simulation_data(filename):
    """
    从Simulation Data文件夹读取模拟数据
    
    Parameters:
    -----------
    filename : str
        数据文件名（可以包含路径，也可以只是文件名）
    
    Returns:
    --------
    time_space, cluster_mapping_all, irreducible_store, params
    """
    # 确保数据文件夹存在
    data_dir = ensure_simulation_data_dir()
    
    # 如果文件名不包含路径，则添加数据文件夹路径
    if not os.path.dirname(filename):
        filepath = os.path.join(data_dir, filename)
    else:
        filepath = filename
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"数据文件不存在: {filepath}")
    
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    
    print(f"数据已从 {filepath} 加载")
    print(f"参数: B_z={data['params']['B_z']}, detuning={data['params']['detuning']}, "
          f"cluster_order={data['params']['cluster_order']}, "
          f"pulses={data['params']['n']}")
    
    return data['time_space'], data['cluster_mapping_all'], data['irreducible_store'], data['params']

def find_data_file(params):
    """
    根据参数在Simulation Data文件夹中查找匹配的数据文件
    
    Parameters:
    -----------
    params : dict
        参数字典
    
    Returns:
    --------
    filename : str or None
        找到的文件名（包含相对路径），如果没有找到则返回None
    """
    # 确保数据文件夹存在
    data_dir = ensure_simulation_data_dir()
    
    # 预期的文件名（不包含路径）
    expected_filename = (f"CCE_data_Bz{params['B_z']}_det{params['detuning']}_"
                        f"order{params['cluster_order']}_dipcut{params['cutoff_dipolar']}_"
                        f"distcut{params['cutoff_distance_A']}_seed{params['seed']}_"
                        f"pulses{params['n']}.pkl")
    
    expected_filepath = os.path.join(data_dir, expected_filename)
    
    if os.path.exists(expected_filepath):
        return expected_filepath
    else:
        # 在数据文件夹中查找包含所有参数的文件
        for file in os.listdir(data_dir):
            if (file.startswith('CCE_data_') and file.endswith('.pkl') and
                f"Bz{params['B_z']}" in file and
                f"det{params['detuning']}" in file and
                f"order{params['cluster_order']}" in file and
                f"dipcut{params['cutoff_dipolar']}" in file and
                f"distcut{params['cutoff_distance_A']}" in file and
                f"seed{params['seed']}" in file and
                f"pulses{params['n']}" in file):
                return os.path.join(data_dir, file)
        return None

def check_data_exists(params):
    """
    检查Simulation Data文件夹中是否存在相同参数的数据
    
    Parameters:
    -----------
    params : dict
        参数字典
    
    Returns:
    --------
    bool
        是否存在相同参数的数据
    """
    return find_data_file(params) is not None

def list_simulation_data():
    """
    列出Simulation Data文件夹中的所有数据文件
    
    Returns:
    --------
    list
        数据文件路径列表
    """
    data_dir = ensure_simulation_data_dir()
    data_files = []
    
    for file in os.listdir(data_dir):
        if file.endswith('.pkl') and file.startswith('CCE_data_'):
            data_files.append(os.path.join(data_dir, file))
    
    print(f"在 {data_dir} 中找到 {len(data_files)} 个数据文件:")
    for file in data_files:
        print(f"  - {os.path.basename(file)}")
    
    return data_files

def delete_simulation_data(filename):
    """
    删除Simulation Data文件夹中的指定数据文件
    
    Parameters:
    -----------
    filename : str
        要删除的文件名（可以包含路径，也可以只是文件名）
    """
    # 确保数据文件夹存在
    data_dir = ensure_simulation_data_dir()
    
    # 如果文件名不包含路径，则添加数据文件夹路径
    if not os.path.dirname(filename):
        filepath = os.path.join(data_dir, filename)
    else:
        filepath = filename
    
    if os.path.exists(filepath):
        os.remove(filepath)
        print(f"已删除文件: {filepath}")
    else:
        print(f"文件不存在: {filepath}")