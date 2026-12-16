"""Noisy sampling trials for one molecule and one layer fidelity F.

usage: python sample.py <molecule> <F> [--trials 2048] [--shots 100] [--workers N] [--seed 0]
input:  output/adapt/<molecule>.npz
output: output/trials/<molecule>_F<F>.npz with asqci_error and qsci_error of shape (trials, rules, depths), in Ha
"""
import argparse
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.sparse import coo_matrix

import asqci

parser = argparse.ArgumentParser()
parser.add_argument("molecule")
parser.add_argument("F", type=float)
parser.add_argument("--trials", type=int, default=2048)
parser.add_argument("--shots", type=int, default=100)
parser.add_argument("--workers", type=int, default=os.cpu_count())
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

data = np.load(f"output/adapt/{args.molecule}.npz")
hamiltonian = coo_matrix((data["hamiltonian_data"], (data["hamiltonian_row"], data["hamiltonian_col"])),
                         shape=tuple(data["hamiltonian_shape"])).tocsr()
probs, hf_index, fci = data["probs"], int(data["hf_index"]), float(data["fci"])
alpha_id, beta_id, n_strings = asqci.spin_string_ids(data["basis_states"], int(data["n_qubits"]))


def run_trial(seed):
    rng = np.random.default_rng(seed)
    return asqci.trial_energies(hamiltonian, probs, hf_index, alpha_id, beta_id, n_strings, args.F, args.shots, rng)


if __name__ == "__main__":
    start = time.time()
    root = np.random.SeedSequence(args.seed, spawn_key=(zlib.crc32(args.molecule.encode()), round(1e4 * args.F)))
    seeds = root.spawn(args.trials)
    with ProcessPoolExecutor(args.workers) as executor:
        results = list(executor.map(run_trial, seeds, chunksize=max(1, args.trials // (8 * args.workers))))
    asqci_error = np.array([r[0] for r in results]) - fci
    qsci_error = np.array([r[1] for r in results]) - fci
    os.makedirs("output/trials", exist_ok=True)
    np.savez_compressed(f"output/trials/{args.molecule}_F{args.F}.npz", asqci_error=asqci_error, qsci_error=qsci_error,
                        rules=np.array(asqci.RULES), F=args.F, shots=args.shots, seed=args.seed)
    print(f"{args.molecule} F={args.F}: {args.trials} trials, {probs.shape[0]} depths, {time.time() - start:.0f} s", flush=True)
