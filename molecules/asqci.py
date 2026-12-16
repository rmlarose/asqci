"""ADAPT-VQE, noisy sampling, and QSCI / ASQCI subspace energies.

The ADAPT-VQE code and first_hit_table follow asqci-noise.ipynb in the repository root.
"""
import hashlib
import itertools
import json
import os

import numpy as np
from openfermion import FermionOperator, MolecularData, get_sparse_operator, jordan_wigner, normal_ordered
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RULES = ("det", "prod", "sym")
DENSE_MAX = 1500


def load_molecule(name):
    """Molecular Hamiltonian (STO-3G, experimental geometry) from data/<name>.hdf5."""
    spec = json.load(open(os.path.join(DATA, "molecules.json")))[name]
    path = os.path.join(DATA, spec["file"])
    if hashlib.sha256(open(path, "rb").read()).hexdigest() != spec["sha256"]:
        raise RuntimeError(f"{path}: sha256 does not match data/molecules.json")
    molecule = MolecularData(filename=path[:-len(".hdf5")])
    molecule.load()
    return molecule.get_molecular_hamiltonian(), molecule.n_electrons, molecule.n_qubits, float(molecule.fci_energy)


def sector_basis(n_qubits, n_electrons):
    alpha, beta = range(0, n_qubits, 2), range(1, n_qubits, 2)
    states = []
    for occ_alpha in itertools.combinations(alpha, n_electrons // 2):
        for occ_beta in itertools.combinations(beta, n_electrons - n_electrons // 2):
            states.append(sum(1 << (n_qubits - 1 - q) for q in occ_alpha + occ_beta))
    return np.array(sorted(states))


def restrict(operator, n_qubits, basis_states):
    return csr_matrix(get_sparse_operator(operator, n_qubits)[basis_states][:, basis_states])


def uccsd_pool(n_qubits, n_electrons, generalized=False):
    occupied, virtual = (range(n_qubits), range(n_qubits)) if generalized else (range(n_electrons), range(n_electrons, n_qubits))
    generators = {}
    for a in virtual:
        for i in occupied:
            if (a - i) % 2 == 0 and a > i:
                key = (a // 2, i // 2)
                generators.setdefault(key, FermionOperator())
                generators[key] += FermionOperator(((a, 1), (i, 0))) - FermionOperator(((i, 1), (a, 0)))
    for a, b in itertools.combinations(virtual, 2):
        for i, j in itertools.combinations(occupied, 2):
            if (a + b - i - j) % 2 == 0 and (a % 2 + b % 2) == (i % 2 + j % 2) and (a, b) > (i, j):
                key = (a // 2, b // 2, i // 2, j // 2, a % 2 == b % 2)
                generators.setdefault(key, FermionOperator())
                generators[key] += FermionOperator(((a, 1), (b, 1), (j, 0), (i, 0))) - FermionOperator(((i, 1), (j, 1), (b, 0), (a, 0)))
    return [normal_ordered(g) for g in generators.values() if normal_ordered(g) != FermionOperator()]


class AdaptVQE:
    def __init__(self, hamiltonian_matrix, pool_matrices, reference_index):
        self.hamiltonian = hamiltonian_matrix
        self.pool = pool_matrices
        self.reference = np.zeros(hamiltonian_matrix.shape[0]); self.reference[reference_index] = 1.0
        self.chosen, self.angles, self.states, self.energies = [], np.zeros(0), [], []
        self.gradient_norms, self.angle_history = [], []

    def evolve(self, angles):
        state = self.reference
        for operator, angle in zip(self.chosen, angles):
            state = _apply_exp(self.pool[operator], angle, state)
        return state

    def energy_and_gradient(self, angles):
        forward, state = [self.reference], self.reference
        for operator, angle in zip(self.chosen, angles):
            state = _apply_exp(self.pool[operator], angle, state); forward.append(state)
        bra = self.hamiltonian @ state
        energy, gradient = float(np.real(state.conj() @ bra)), np.zeros(len(angles))
        for k in range(len(angles) - 1, -1, -1):
            gradient[k] = 2 * np.real(bra.conj() @ (self.pool[self.chosen[k]] @ forward[k + 1]))
            bra = _apply_exp(self.pool[self.chosen[k]], -angles[k], bra)
        return energy, gradient

    def run(self, max_iterations, gradient_tolerance=1e-4, verbose=False):
        for iteration in range(max_iterations):
            state = self.evolve(self.angles)
            bra = self.hamiltonian @ state
            pool_gradients = np.array([2 * np.real(bra.conj() @ (op @ state)) for op in self.pool])
            norm = float(np.linalg.norm(pool_gradients))
            if norm < gradient_tolerance:
                break
            self.chosen.append(int(np.argmax(np.abs(pool_gradients))))
            result = minimize(self.energy_and_gradient, np.append(self.angles, 0.0), jac=True, method="BFGS", options={"gtol": 1e-7})
            self.angles = result.x
            self.states.append(self.evolve(self.angles)); self.energies.append(result.fun)
            self.gradient_norms.append(norm); self.angle_history.append(self.angles.copy())
            if verbose:
                print(f"iteration {iteration + 1}  energy {result.fun:.10f}  gradient norm {norm:.3e}", flush=True)
        return np.array(self.states), np.array(self.energies)


def _apply_exp(anti_hermitian, angle, vector):
    result, term = vector.copy(), vector.copy()
    for order in range(1, 60):
        term = (angle / order) * (anti_hermitian @ term)
        result = result + term
        if np.linalg.norm(term) < 1e-14:
            break
    return result


def first_hit_table(probs, layer_fidelity, max_shots, trials, rng):
    """first_hit[trial, circuit, config]: index of the first surviving shot that returns config (max_shots if none).

    A shot from circuit j (j = 0, 1, ...) survives with probability layer_fidelity ** (j + 1); shots that do not
    survive are discarded.
    """
    iterations, configs = probs.shape
    table = np.full((trials, iterations, configs), max_shots, dtype=np.int32)
    for j in range(iterations):
        survive = layer_fidelity ** (j + 1)
        outcome_probs = np.append(survive * probs[j], 1 - survive)
        for t in range(trials):
            outcomes = rng.choice(configs + 1, size=max_shots, p=outcome_probs)
            hits = outcomes < configs
            np.minimum.at(table[t, j], outcomes[hits], np.flatnonzero(hits))
    return table


def spin_string_ids(basis_states, n_qubits):
    """Integer ids of the alpha and beta occupation strings of each determinant, in one shared id space."""
    alpha_bits = [n_qubits - 1 - q for q in range(0, n_qubits, 2)]
    beta_bits = [n_qubits - 1 - q for q in range(1, n_qubits, 2)]
    alpha = np.array([sum(((s >> b) & 1) << p for p, b in enumerate(alpha_bits)) for s in basis_states])
    beta = np.array([sum(((s >> b) & 1) << p for p, b in enumerate(beta_bits)) for s in basis_states])
    strings = np.unique(np.r_[alpha, beta])
    return np.searchsorted(strings, alpha), np.searchsorted(strings, beta), len(strings)


def subspace_mask(determinants, rule, alpha_id, beta_id, n_strings):
    """Determinants spanning the subspace built from the sampled determinants.

    det:  the sampled determinants
    prod: all products of sampled alpha strings with sampled beta strings
    sym:  all products of strings from the union of sampled alpha and beta strings
    """
    if rule == "det":
        return determinants
    a = np.zeros(n_strings, bool); b = np.zeros(n_strings, bool)
    a[alpha_id[determinants]] = True; b[beta_id[determinants]] = True
    if rule == "sym":
        a = b = a | b
    return a[alpha_id] & b[beta_id]


def ground_energy(hamiltonian, mask):
    index = np.flatnonzero(mask)
    block = hamiltonian[index][:, index]
    if len(index) <= DENSE_MAX:
        return eigh(block.toarray(), eigvals_only=True, subset_by_index=[0, 0])[0]
    return eigsh(block, k=1, which="SA", tol=1e-12, return_eigenvectors=False)[0]


def trial_energies(hamiltonian, probs, hf_index, alpha_id, beta_id, n_strings, layer_fidelity, shots_per_circuit, rng):
    """One noisy sampling trial. Returns ASQCI and QSCI ground energies, each of shape (len(RULES), depths).

    At depth p, ASQCI uses the first shots_per_circuit shots of each circuit 1..p, and QSCI uses the first
    shots_per_circuit * p shots of circuit p. The Hartree-Fock determinant is always included.
    """
    depths = probs.shape[0]
    table = first_hit_table(probs, layer_fidelity, shots_per_circuit * depths, 1, rng)[0]
    table[:, hf_index] = 0
    asqci, qsci = np.zeros((len(RULES), depths)), np.zeros((len(RULES), depths))
    cache = {}

    def energy(determinants, rule):
        mask = subspace_mask(determinants, rule, alpha_id, beta_id, n_strings)
        key = np.packbits(mask).tobytes()
        if key not in cache:
            cache[key] = ground_energy(hamiltonian, mask)
        return cache[key]

    for p in range(1, depths + 1):
        pooled = (table[:p] < shots_per_circuit).any(axis=0)
        deepest = table[p - 1] < shots_per_circuit * p
        for r, rule in enumerate(RULES):
            asqci[r, p - 1] = energy(pooled, rule)
            qsci[r, p - 1] = energy(deepest, rule)
    return asqci, qsci
