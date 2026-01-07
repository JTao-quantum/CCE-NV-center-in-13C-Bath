"""
Diamond Lattice 13C Nuclear Spin Bath Generator with NV center
Optimized version with cutoff distance filtering

Author: Li Tao 2025/11/23
"""

import numpy as np
import math

class SpinBath:
    """
    A class to represent a spin bath with labeled atoms.
    """
    def __init__(self, A, spin_number, gamma, positions, atom_types):
        """
        Initialize spin bath with positions and atom types.
        
        Args:
            gamma (np.ndarray): Array of (1, N) containing atom's gyromagnetic ratio
            positions (np.ndarray): Array of shape (3, N) containing atom coordinates
            atom_types (list): List of length N containing atom type labels
        """
        self.A = A
        self.spin_number = spin_number
        self.gamma = gamma
        self.positions = positions
        self.atom_types = atom_types
        self.N = positions.shape[1]  # Number of atoms
        
        # Extract coordinates for convenient access
        self.x = positions[0, :]
        self.y = positions[1, :] 
        self.z = positions[2, :]
        
    def get_atom_info(self, index):
        """Get information for a specific atom by index."""
        A_tensor = self.A[index]
        
        output = f"Atom {index} Info:\n"
        output += "─" * 40 + "\n"
        output += f"Type:     {self.atom_types[index]}\n"
        output += f"Spin:     {self.spin_number[index]}\n"
        
        pos = self.positions[:, index]
        output += f"Position: [{pos[0]:6.3f}, {pos[1]:6.3f}, {pos[2]:6.3f}] A\n"
        output += f"Gyro:     {self.gamma[index]:.4e} rad/(ms·G)\n"
        
        output += "A Tensor (kHz):\n"
        for i in range(3):
            output += "  ["
            output += "  ".join([f"{A_tensor[i,j]:10.5e}" for j in range(3)])
            output += "]\n"
        
        output += "─" * 40
        return output
    
    def get_positions_by_type(self, atom_type):
        """Get all positions of a specific atom type."""
        mask = [atom == atom_type for atom in self.atom_types]
        return self.positions[:, mask]
    
    def add_atom(self, type_add, gamma_add, spin_number_add, position_add):
        """
        Add a single atom to the spin bath.
        
        Args:
            atom_type (str): Type of the atom (e.g., '13C', '14N')
            gamma (float): Gyromagnetic ratio in rad/(ms·Gauss)
            spin_number (float): Spin quantum number
            position (array-like): Position array of shape (3,) or (3,1)
        """
        try:
            position_add = position_add.reshape((3,))
        except:
            raise ValueError("Please input correct position array: np.array([x, y, z])")

        Mu0 = 13.3214
        r_norm_add = np.linalg.norm(position_add)
        Azz_add = Mu0*gamma_add*(-17608.59)/(4*np.pi*r_norm_add**3)*(np.eye(3) - 3*np.outer(position_add,position_add)/r_norm_add**2)
        
        self.atom_types.append(type_add)
        self.gamma.append(gamma_add)
        self.spin_number.append(spin_number_add)
        self.positions = np.hstack([self.positions, position_add.reshape(3,1)])
        self.A.append(Azz_add/(2*np.pi))

        self.N = self.positions.shape[1]
    
    def __repr__(self):
        return f"SpinBath(N={self.N}, types={set(self.atom_types)})"

# --- Physical Constants ---
# Carbon-carbon bond length in diamond (Angstroms)
BOND_LENGTH_A = 1.55
# Lattice constant for diamond: a = 4 * bond_length / sqrt(3)
LATTICE_CONSTANT_A = 4 * BOND_LENGTH_A / np.sqrt(3.0)
# Natural abundance of 13C isotopes
C13_ABUNDANCE = 1.13 / 100.0

def generate_c13_within_cutoff(cutoff_distance_A=40.0, seed=2):
    """
    Generate all 13C atoms within a specified cutoff distance in diamond lattice with NV center.
    
    Returns array with vacancy position (electron spin center) at index 0, followed by
    all 13C atoms within cutoff distance, sorted by distance from vacancy.
    
    Args:
        cutoff_distance_A (float, optional): Cutoff distance in Angstroms. 
                                           Defaults to 40.0 Å.
        seed (int, optional): Random seed for reproducible results. 
                            Defaults to 2.
    
    Returns:
        numpy.ndarray: Array of shape (3, N+1) containing:
                      - index 0: Vacancy position (electron spin center)
                      - indices 1...N: 13C atom positions within cutoff
                      All positions in Angstroms, sorted by distance from vacancy.
    """
    
    # --- 1. Determine simulation box size based on cutoff distance ---
    cutoff_unitless = cutoff_distance_A / LATTICE_CONSTANT_A
    half_box_size = int(math.ceil(cutoff_unitless * 1.5))
    
    # --- 2. Diamond lattice structure ---
    base_vectors = np.array([
        [1 / np.sqrt(6.0), 0, 1 / np.sqrt(3.0)],
        [-1 / np.sqrt(6.0) / 2.0, 1 / 2.0 / np.sqrt(2.0), 1 / np.sqrt(3.0)],
        [-1 / np.sqrt(6.0) / 2.0, -1 / 2.0 / np.sqrt(2.0), 1 / np.sqrt(3.0)]
    ]).T

    sublattice_origins = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0 / 4.0 * np.sqrt(3.0)]
    ]).T

    # --- 3. NV center positions ---
    electron_pos = np.array([0.0, 0.0, 0.0])

    # Vacancy at sublattice 0, (0,0,0) - this is the electron spin center
    vacancy_position_unitless = sublattice_origins[:, 0]  # [0.0, 0.0, 0.0]
    vacancy_position = vacancy_position_unitless * LATTICE_CONSTANT_A

    # Nitrogen atom replaces carbon at sublattice 1, (0,0,0)
    nitrogen_position_unitless = sublattice_origins[:, 1]  # [0.0, 0.0, -sqrt(3)/4]
    nitrogen_position = nitrogen_position_unitless * LATTICE_CONSTANT_A

    # --- 4. Generate 13C bath ---
    np.random.seed(seed)
    
    box_dims = (2, 2 * half_box_size + 1, 2 * half_box_size + 1, 2 * half_box_size + 1)
    random_values = np.random.rand(*box_dims)
    c13_lattice_mask = random_values < C13_ABUNDANCE
    
    # Exclude nitrogen and vacancy positions
    center_index_n = (0, half_box_size, half_box_size, half_box_size)  # Nitrogen
    center_index_v = (1, half_box_size, half_box_size, half_box_size)  # Vacancy
    c13_lattice_mask[center_index_n] = False
    c13_lattice_mask[center_index_v] = False
    
    # --- 5. Calculate coordinates ---
    sublattice_idx, i_idx, j_idx, k_idx = np.where(c13_lattice_mask)
    
    lattice_indices = np.vstack([
        i_idx - half_box_size,
        j_idx - half_box_size,
        k_idx - half_box_size
    ])
    
    positions_unitless = (base_vectors @ lattice_indices) + sublattice_origins[:, sublattice_idx]
    positions_A = positions_unitless * LATTICE_CONSTANT_A

    # --- 6. Filter by distance from electron spin (0,0,0) ---
    distances_A = np.linalg.norm(positions_A - electron_pos[:, np.newaxis], axis=0)
    within_cutoff_mask = distances_A <= cutoff_distance_A

    final_positions = positions_A[:, within_cutoff_mask]
    final_distances = distances_A[within_cutoff_mask]

    # --- 7. Sort by distance from electron spin and combine with nitrogen position ---
    sorted_indices = np.argsort(final_distances)
    sorted_13C_positions = final_positions[:, sorted_indices]

    # Combine all positions: nitrogen first, then 13C atoms
    
    # Create atom type labels
    atom_types = []
    atom_types.extend(['13C'] * sorted_13C_positions.shape[1])  # Then all 13C atoms

    # Create atom gyromagnetic ratio rad/(ms·Gauss)
    atom_gamma = []
    atom_gamma.extend([6.7262] * sorted_13C_positions.shape[1])  # Then all 13C atoms

    # Create atom spin number
    atom_spin = []
    atom_spin.extend([0.5] * sorted_13C_positions.shape[1])  # Then all 13C atoms

    # Create hyperfine tensor
    Mu0 = 13.3214
    atom_A = []

    for i in range(sorted_13C_positions.shape[1]):
        r_eC_norm = np.linalg.norm(sorted_13C_positions[:,i])
        Azz_13C = Mu0*6.7262*(-17608.59)/(4*np.pi*r_eC_norm**3)*(np.eye(3) - 3*np.outer(sorted_13C_positions[:,i],sorted_13C_positions[:,i])/r_eC_norm**2)
        atom_A.extend([Azz_13C/(2*np.pi)])

    # Create and return SpinBath object
    bath = SpinBath(atom_A,atom_spin, atom_gamma, sorted_13C_positions, atom_types)

    print("─" * 50)
    print("          SPIN BATH GENERATION COMPLETE")
    print("─" * 50)
    print(f"Total atoms:     {bath.N}")
    print(f"Cutoff distance: {cutoff_distance_A} Å")
    print(f"Random seed:     {seed}")
    print("Atom composition:")
    for atom_type in sorted(set(bath.atom_types)):
        count = bath.atom_types.count(atom_type)
        print(f"  {atom_type}: {count} atoms")
    print("─" * 50)
    return bath

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    bath = generate_c13_within_cutoff(cutoff_distance_A=40.0, seed=201)
    Azx, Azz, d = [],[],[]
    for i in range(0, bath.N):
        Azx.append(np.sqrt(bath.A[i][2,0]**2+bath.A[i][2,1]**2))
        Azz.append(bath.A[i][2,2])
        d.append(np.linalg.norm(bath.positions[:2,i]))
    plt.figure()
    plt.scatter(Azz,Azx)
    plt.show()