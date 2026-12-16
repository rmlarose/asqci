"""Run ADAPT-VQE for one molecule and save the sampling distributions of every iteration.

usage: python adapt.py <molecule> [--max-iterations 250] [--replay]

Writes results/adapt/<molecule>.npz (operator sequence, angles after every iteration, energies) and
output/adapt/<molecule>.npz (sampling distributions and Hamiltonian, used by sample.py).
With --replay, the states are rebuilt from results/adapt/<molecule>.npz instead of running the optimization.
"""
import argparse
import os
import time

import numpy as np
from openfermion import jordan_wigner

import asqci

parser = argparse.ArgumentParser()
parser.add_argument("molecule")
parser.add_argument("--max-iterations", type=int, default=250)
parser.add_argument("--gradient-tolerance", type=float, default=1e-6)
parser.add_argument("--replay", action="store_true")
args = parser.parse_args()

start = time.time()
hamiltonian, n_electrons, n_qubits, fci = asqci.load_molecule(args.molecule)
basis_states = asqci.sector_basis(n_qubits, n_electrons)
hamiltonian_matrix = asqci.restrict(jordan_wigner(hamiltonian), n_qubits, basis_states)
pool = [asqci.restrict(jordan_wigner(g), n_qubits, basis_states) for g in asqci.uccsd_pool(n_qubits, n_electrons, generalized=True)]
hamiltonian_matrix = hamiltonian_matrix.real.tocsr() if np.abs(hamiltonian_matrix.imag).max() == 0 else hamiltonian_matrix
pool = [op.real.tocsr() if np.abs(op.imag).max() == 0 else op for op in pool]
hf_index = int(np.argmax(basis_states))
print(f"{args.molecule}: {n_qubits} qubits, {n_electrons} electrons, sector dimension {len(basis_states)}, pool size {len(pool)}", flush=True)

solver = asqci.AdaptVQE(hamiltonian_matrix, pool, hf_index)
if args.replay:
    record = np.load(f"results/adapt/{args.molecule}.npz")
    solver.chosen = [int(c) for c in record["chosen"]]
    history = record["angle_history"]
    states = np.array([solver.evolve(history[k, :k + 1]) for k in range(len(history))])
    energies = record["energies"]
else:
    states, energies = solver.run(args.max_iterations, gradient_tolerance=args.gradient_tolerance, verbose=True)
    history = np.full((len(energies), len(energies)), np.nan)
    for k, angles in enumerate(solver.angle_history):
        history[k, :k + 1] = angles
    os.makedirs("results/adapt", exist_ok=True)
    np.savez_compressed(f"results/adapt/{args.molecule}.npz", chosen=np.array(solver.chosen), angle_history=history,
                        energies=energies, gradient_norms=np.array(solver.gradient_norms), fci=fci)

os.makedirs("output/adapt", exist_ok=True)
coo = hamiltonian_matrix.tocoo()
np.savez_compressed(
    f"output/adapt/{args.molecule}.npz",
    probs=np.abs(states) ** 2, energies=energies, fci=fci, hf_index=hf_index, n_qubits=n_qubits, basis_states=basis_states,
    hamiltonian_row=coo.row, hamiltonian_col=coo.col, hamiltonian_data=coo.data, hamiltonian_shape=np.array(coo.shape))
print(f"{args.molecule}: {len(energies)} iterations, final error {energies[-1] - fci:.3e} Ha, {time.time() - start:.0f} s", flush=True)
