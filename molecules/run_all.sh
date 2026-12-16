#!/bin/bash
# Reproduces results/ and figures/ from the molecule data.
# Pass --replay to rebuild the ADAPT-VQE states from results/adapt/ instead of re-optimizing.
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
MOLECULES="LiH H6 H2O BeH2 NH3 CH4"
FIDELITIES="0.9 0.925 0.95 0.96 0.97 0.98 0.99 0.995 0.999"

for molecule in $MOLECULES; do
    python adapt.py "$molecule" "$@"
done
for molecule in $MOLECULES; do
    for F in $FIDELITIES; do
        python sample.py "$molecule" "$F"
    done
done
python analyze.py
python plot.py
