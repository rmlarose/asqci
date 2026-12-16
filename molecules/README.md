# ASQCI and QSCI on small molecules

Code and results for the figures `figures/molecules.pdf` (crossover depth) and `figures/molecules_supplement.pdf`
(error ratio as a function of depth).

## Files

| File | Purpose |
|---|---|
| `asqci.py` | ADAPT-VQE, noisy sampling, subspace construction and diagonalization |
| `adapt.py` | Runs ADAPT-VQE for one molecule |
| `sample.py` | Runs the sampling trials for one molecule and one layer fidelity $F$ |
| `analyze.py` | Computes the crossover depths and error ratios |
| `plot.py` | Makes the two figures |
| `run_all.sh` | Runs everything above in order |
| `data/` | Molecular Hamiltonians (OpenFermion `MolecularData`) and `molecules.json` (geometries, sources, checksums) |
| `results/crossover.json`, `results/ratio.json` | Data plotted in the two figures |

## Requirements

Python 3.10 or later.

```
pip install -r requirements.txt
```

## Running

```
./run_all.sh            # run ADAPT-VQE, then sampling, analysis and plotting
python plot.py          # only redraw the figures from results/
```

`sample.py` runs trials in parallel on all CPU cores (`--workers` sets the number). Intermediate files are written
to `output/`.

## Method

**Molecules.** LiH, H$_6$, H$_2$O, BeH$_2$, NH$_3$ and CH$_4$ in the STO-3G basis, Jordan–Wigner mapping, all
orbitals active (12–18 qubits). Geometries are experimental equilibrium geometries from the NIST CCCBDB, except
H$_6$, which is a linear chain with 1.0 Å spacing. Sources are listed in `data/molecules.json`.

**ADAPT-VQE.** Generalized spin-complemented UCCSD pool, Hartree–Fock reference, BFGS optimization of all angles
after each operator is added. Iterations stop when the norm of the pool gradient is below $10^{-6}$ or after 250
iterations. The state after iteration $j$ is the depth-$j$ circuit.

**Noise and sampling.** Each shot from the depth-$j$ circuit survives with probability $F^{j}$; shots that do not
survive are discarded. Surviving shots are drawn from the computational-basis distribution of the noiseless state.
The Hartree–Fock determinant is always included in the sampled set.

**Methods compared at depth $p$**, with 100 shots per circuit:
- ASQCI: 100 shots from each of the circuits $1, \dots, p$, pooled into one set.
- QSCI: $100p$ shots from circuit $p$.

**Subspaces.** From a set of sampled determinants:
- `det`: the sampled determinants, $\{(\alpha, \beta)\}$.
- `prod`: all products of sampled $\alpha$ strings with sampled $\beta$ strings, $\alpha \times \beta$.
- `sym`: all products of strings from the union of sampled $\alpha$ and $\beta$ strings, $(\alpha \cup \beta)^2$.

The energy is the lowest eigenvalue of the Hamiltonian projected onto the subspace. Errors are relative to FCI.

**Quantities.** 2048 trials per molecule and $F$, for $F \in \{0.9, 0.925, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999\}$.
With $d(p)$ the mean over trials of (ASQCI error − QSCI error):
- $p^* = 1 + \max\{p : d(p) \ge 0\}$, the depth from which ASQCI has the lower mean error at every depth. If
  $d(p_{\max}) \ge 0$, only the lower bound $p^* > p_{\max}$ is known (open markers with arrows in the figure).
  Error bars are 95% percentile bootstrap intervals over trials.
- $R(p)$ = mean ASQCI error / mean QSCI error.

## Reproducibility

Each trial has its own random stream, derived from `--seed` (default 0), the molecule name and $F$, so results do
not depend on the number of workers.

`adapt.py` also writes `results/adapt/<molecule>.npz` with the operator sequence and the angles after every
iteration. The ADAPT-VQE operator choice depends on comparisons between nearly equal pool gradients, so different
platforms or library versions can select different operators. `python adapt.py <molecule> --replay` rebuilds the
states of a recorded run without re-optimizing.

The files in `results/` were produced by the runs used for the paper, which drew the same trials in batches with a
different seed layout. Rerunning `run_all.sh` gives statistically equivalent results, not identical ones.
