"""
Diamond NV Center and Nuclear Spin Bath Hamiltonian Generator

The Hamiltonian includes:
- Electron Zeeman interaction (NV center)
- Nuclear Zeeman interactions (all nuclei in the bath)
- Hyperfine interactions (NV center with each nucleus & nucleus with nucleus)

-----------------------------------Quick Start----------------------------------
                       
hamiltonian_builder = HamiltonianGenerator(spin_bath = my_spin_bath,
                                           B_field = B_z (Gauss),
                                           w_mw = MW freq (kHz),
                                           index_nuclear=indices_to_include)

dim_S, dim_B, H_total = hamiltonian_builder.get_total_hamiltonian(target='total',secular_approx=True)

---------------------------------------------------------------------------------

Author: Li Tao
Date: 2025/11/23
"""

import numpy as np

class HamiltonianGenerator:
    """
    Generates the full Hamiltonian matrix for a central spin interacting with a spin bath.
    """
    # --- Physical Constants for Hamiltonian ---
    GAMMA_ELECTRON = -17608.59         #  rad/(ms·Gauss)
    SPIN_ELECTRON = 1.0                # NV center is a spin-1 system
    POSITION_ELECTRON = np.array([0.,0.,0.])
    Mu0 = 13.3214                      # Vacuum magnetic permeability

    def __init__(self, spin_bath, B_field, Detuning, index_nuclear):
        """
        Initializes the Hamiltonian generator.

        Args:
            spin_bath (SpinBath): The nuclear spin bath object.
            B_field (float): The external magnetic field strength along the Z-axis in Gauss.
            detuning (float): Frequency of the microwave different from energy gap in kHz. w = w0 + detuning
            index_nuclear (list or int): Indices of the nuclei from the spin_bath to include in the model.
        """
        self.bath = spin_bath
        self.B_field = B_field
        self.detuning = Detuning*(2*np.pi)
        self.index_nuclear = index_nuclear
        self._spin_operator_cache = {}
        
        # The first spin in our system is the central electron spin
        self.all_spins = [self.SPIN_ELECTRON] + [self.bath.spin_number[i] for i in index_nuclear]
        self.dim_list = [int(2 * s + 1) for s in self.all_spins]
        self.total_dim = np.prod(self.dim_list)
        self.op_list = [np.identity(d) for d in self.dim_list]

    def _get_spin_operators(self, spin):
        """
        Generates spin operators (Sx, Sy, Sz) for a given spin quantum number.
        Returns matrices in the standard |m_s> basis, assuming hbar=1.
        """
        if spin not in self._spin_operator_cache:
            dim = int(2 * spin + 1)
            m_values = np.arange(spin, -spin - 1, -1)
            
            # Create Sz operator
            sz = np.diag(m_values)
            
            # Create S+ and S- operators (raising and lowering)
            off_diag_vals = np.sqrt([spin * (spin + 1) - m * (m - 1) for m in m_values[:-1]])
            s_plus = np.diag(off_diag_vals, k=1)
            s_minus = np.diag(off_diag_vals, k=-1)
            
            # Create Sx and Sy from S+ and S-
            sx = 0.5 * (s_plus + s_minus)
            sy = -0.5j * (s_plus - s_minus)
            
            self._spin_operator_cache[spin] = [sx, sy, sz]
            
        return self._spin_operator_cache[spin]

    def tensor_product(self, oplist):
        """Compute tensor product of operators in list"""
        result = oplist[0]
        for op in oplist[1:]:
            result = np.kron(result, op)
        return result
    
    def Helectron(self):
        """
        Calculates the effective electron Hamiltonian in the rotation frame of MW.
        Suppose the B-field is align with the nv-axis
        """
        op_list1 = self.op_list.copy()
        D_zfs = 2870*1e3*(2*np.pi) # Zero-field splitting in rad/ms (2.87 GHz)
        Delta = -2*self.GAMMA_ELECTRON*self.B_field
        #He_single = D_zfs*Sz^2 - γe*Bz*Sz - w_mw*Sz
        He_single = np.array([[Delta - self.detuning, 0., 0.],
                               [0.,0.,0.],
                               [0.,0.,- self.detuning]],
                               dtype=np.complex128)
        # op_list1[0] = He_single -1*3.08442e3*(2*np.pi)*np.array([[1.,0.,0.],[0.,0.,0.],[0.,0.,-1.]], dtype=np.complex128)
        op_list1[0] = He_single

        return self.tensor_product(op_list1)
    
    def Hbath_zeeman(self):
        """
        Calculates the zeeman interaction of nuclei.
        Suppose the B-field is align with the nv-axis
        """
        Hn = np.zeros((self.total_dim, self.total_dim), dtype=np.complex128)
        
        for i, _index in enumerate(self.index_nuclear):
            op_list1 = self.op_list.copy()
            gamma_n = self.bath.gamma[_index]
            _, _, Inz = self._get_spin_operators(self.bath.spin_number[_index])
            Hn_single = -gamma_n*self.B_field*Inz
            op_list1[i+1] = Hn_single
            Hn += self.tensor_product(op_list1)

        return Hn

    def Hdip(self):
        """
        Calculates the dipole-dipole interaction between pairs of nuclei.
        """
        H_dip = np.zeros((self.total_dim, self.total_dim), dtype=np.complex128)

        all_spin_ops = [self._get_spin_operators(self.bath.spin_number[idx]) for idx in self.index_nuclear]
        
        for i in range(len(self.index_nuclear)):
            i_global_idx = self.index_nuclear[i]
            Ii_vec = all_spin_ops[i]  # [Iix, Iiy, Iiz]
            ri = self.bath.positions[:, i_global_idx]
            gi = self.bath.gamma[i_global_idx]

            for j in range(i + 1, len(self.index_nuclear)):
                j_global_idx = self.index_nuclear[j]
                Ij_vec = all_spin_ops[j]  # [Ijx, Ijy, Ijz]
                rj = self.bath.positions[:, j_global_idx]
                gj = self.bath.gamma[j_global_idx]

                rij_vec = rj - ri
                rij_norm = np.linalg.norm(rij_vec)
                if rij_norm < 1e-12:
                    continue
                
                Dij_prefactor = self.Mu0 * gi * gj / (4 * np.pi * rij_norm**3)
                r_outer_r = np.outer(rij_vec, rij_vec)
                dipolar_tensor = Dij_prefactor * (np.eye(3) - 3 * r_outer_r / (rij_norm**2))

                # Step 1: Pre-calculate the three "effective spin operators" for nucleus j
                # J_eff_alpha = sum_beta (D_alphabeta * I_j_beta)
                J_eff_vec = [np.zeros_like(Ij_vec[0], dtype=np.complex128) for _ in range(3)]
                for alpha in range(3):
                    for beta in range(3):
                        J_eff_vec[alpha] += dipolar_tensor[alpha, beta] * Ij_vec[beta]

                # Step 2: Sum over the 3 terms: I_i_alpha kron J_eff_alpha
                for alpha in range(3):
                    if np.linalg.norm(J_eff_vec[alpha]) < 1e-12: #skip if effective op is zero
                        continue
                        
                    op_list1 = self.op_list.copy() 
                    op_list1[i+1] = Ii_vec[alpha]
                    op_list1[j+1] = J_eff_vec[alpha]
                    
                    H_dip += self.tensor_product(op_list1)
                        
        return H_dip
    
    def Hint_secular(self):
        """
        Calculates the secular part of the hyperfine interaction between the NV electron
        and the nuclear spins, valid for a strong B-field along Z.
        H_sec = Σ_i [ Sz * (A_zx * Iix + A_zy * Iiy + A_zz * Iiz) ]
        """
        H_total = np.zeros((self.total_dim, self.total_dim), dtype=np.complex128)

        # Electron Sz operator
        _, _, Sz_e = self._get_spin_operators(self.SPIN_ELECTRON)
        
        bath_spin_ops = [self._get_spin_operators(self.bath.spin_number[idx]) for idx in self.index_nuclear]

        for i in range(len(self.index_nuclear)):
            i_global_idx = self.index_nuclear[i]
            Ii_vec = bath_spin_ops[i]
            ri = self.bath.positions[:, i_global_idx]
            gi = self.bath.gamma[i_global_idx]

            rvi_vec = ri - self.POSITION_ELECTRON
            rvi_norm = np.linalg.norm(rvi_vec)
            if rvi_norm < 1e-12:
                continue

            # Hyperfine tensor A (in rad/s)
            prefactor = self.Mu0 * self.GAMMA_ELECTRON * gi / (4 * np.pi * rvi_norm**3)
            A_tensor = prefactor * (np.eye(3) - 3 * np.outer(rvi_vec, rvi_vec) / rvi_norm**2)

            op_list1 = self.op_list.copy()

            op_list1[0] = Sz_e
            
            # Secular hyperfine term: Azx*Ix + Azy*Iy + Azz*Iz
            Hint_n_single = (A_tensor[2, 0] * Ii_vec[0] +
                             A_tensor[2, 1] * Ii_vec[1] +
                             A_tensor[2, 2] * Ii_vec[2])

            op_list1[i+1] = Hint_n_single

            H_total += self.tensor_product(op_list1)

        return H_total

    def Hint_exact(self):
        """
        Calculates total hyperfine interaction between the electron and the bath spins.
        """
        H_total = np.zeros((self.total_dim, self.total_dim), dtype=np.complex128)

        Se_vec = self._get_spin_operators(self.SPIN_ELECTRON)
        bath_spin_ops = [self._get_spin_operators(self.bath.spin_number[idx]) for idx in self.index_nuclear]

        for i in range(len(self.index_nuclear)):
            i_global_idx = self.index_nuclear[i]
            Ii_vec = bath_spin_ops[i] # [Ix, Iy, Iz] for nucleus i
            ri = self.bath.positions[:, i_global_idx]
            gi = self.bath.gamma[i_global_idx]

            rvi_vec = ri - self.POSITION_ELECTRON
            rvi_norm = np.linalg.norm(rvi_vec)
            if rvi_norm < 1e-12:
                continue

            prefactor = self.Mu0 * self.GAMMA_ELECTRON * gi / (4 * np.pi * rvi_norm**3)
            A_tensor = prefactor * (np.eye(3) - 3 * np.outer(rvi_vec, rvi_vec) / rvi_norm**2)

            # Step 1: Pre-calculate the three "effective nuclear spin operators"
            # I_eff_alpha = sum_beta (A_alphabeta * I_beta)
            I_eff_vec = [np.zeros_like(Ii_vec[0], dtype=np.complex128) for _ in range(3)]
            for alpha in range(3): # Corresponds to S_alpha
                for beta in range(3): # Corresponds to I_beta
                    I_eff_vec[alpha] += A_tensor[alpha, beta] * Ii_vec[beta]

            # Step 2: Sum over the 3 terms: S_alpha kron I_eff_alpha
            for alpha in range(3):
                # if the effective operator is a zero matrix, skip the expensive tensor product
                if np.linalg.norm(I_eff_vec[alpha]) < 1e-12:
                    continue
                
                op_list1 = self.op_list.copy() 
                op_list1[0] = Se_vec[alpha]
                op_list1[i+1] = I_eff_vec[alpha]
                
                H_total += self.tensor_product(op_list1)

        return H_total

    def get_total_hamiltonian(self, target, secular_approx=True):
        """
        Constructs and returns the total Hamiltonian for the system.

        Args:
            target
            secular_approx (bool): If True, uses the secular approximation for the
                                   hyperfine interaction. Otherwise, a full (more complex)
                                   hyperfine term would be needed.
        
        Returns:
            np.ndarray: The total Hamiltonian matrix.
        """
        #Calculating Electron Hamiltonian
        if target == 'central spin':

            H_e = self.Helectron()
            return H_e
        
        if target == 'bath cluster':
        
            #Calculating Nuclear Zeeman Hamiltonian
            H_n_zeeman = self.Hbath_zeeman()
            
            #Calculating Nuclear Dipole-Dipole Hamiltonian
            H_n_dip = self.Hdip()
            
            #Calculating Electron-Nuclear Hyperfine Hamiltonian
            if secular_approx:
                H_int = self.Hint_secular()
            else:
                H_int = self.Hint_exact()

            H_cluster = H_n_zeeman + H_n_dip + H_int
            return H_cluster
        
        if target == 'total':
            H_e = self.Helectron()
            H_n_zeeman = self.Hbath_zeeman()
            H_n_dip = self.Hdip()
            if secular_approx:
                H_int = self.Hint_secular()
            else:
                H_int = self.Hint_exact()

            H_total = H_e + H_n_zeeman + H_n_dip + H_int
            return H_total
        
    def get_total_hamiltonian(self, target='total', secular_approx=True):
        """
        Constructs and returns the total Hamiltonian for the system.

        Args:
            target: 'central_spin', 'Bath_zeeman', 'Bath_dipolar', 'Spin-Bath_Int', 'total'
            secular_approx (bool): If True, uses the secular approximation for the
                                   hyperfine interaction. Otherwise, a full (more complex)
                                   hyperfine term would be needed.
        
        Returns:
            np.ndarray: The Hamiltonian matrix.
        """
        if target == 'total':
            H_e = self.Helectron()
            H_n_zeeman = self.Hbath_zeeman()
            H_n_dip = self.Hdip()
            H_int = self.Hint_secular() if secular_approx else self.Hint_exact()
            return self.dim_list[0], np.prod(self.dim_list[1:]), H_e + H_n_zeeman + H_n_dip + H_int
        
        elif target == 'central_spin':
            return self.Helectron()
        
        elif target == 'Bath_zeeman':
            return self.Hbath_zeeman()
        
        elif target == 'Bath_dipolar':
            return self.Hdip()
        
        elif target == 'Spin-Bath_Int':
            H_int = self.Hint_secular() if secular_approx else self.Hint_exact()
            return H_int
        
        else:
            raise ValueError("target must be 'central_spin', 'Bath_zeeman', 'Bath_dipolar', 'Spin-Bath_Int', 'total'")

if __name__ == '__main__':
    import time
    from bath_13C import generate_c13_within_cutoff
    from Generate_cluster import bath_cluster

    bath = generate_c13_within_cutoff(cutoff_distance_A=40.0, seed=2)
    cluster = bath_cluster(bath, 4, cutoff_dipolar=8.0)
    test_cluster = cluster[3][0]
    print('Test bath cluster index is:', test_cluster, ' its shape is ',np.shape(test_cluster), 'The element is of type:', type(test_cluster[0]))
    
    t1 = time.time()
    hamiltonian_builder = HamiltonianGenerator(spin_bath = bath,
                                            B_field = 500,
                                            Detuning = 0.,
                                            index_nuclear=test_cluster)
    dim_S, dim_B, H_total = hamiltonian_builder.get_total_hamiltonian(target='total',secular_approx=True)
    t2 = time.time()
    print('Hamiltonian time cost is:', t2-t1)

    print('Dimension of electron Hilbert space:', dim_S)
    print('Dimension of bath Hilbert space:', dim_B)
    for index in test_cluster:
        print('\n'+bath.get_atom_info(index))
    print('Shape of total Hamiltonian matrix:\n', np.shape(H_total))
    
