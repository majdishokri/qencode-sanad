# Experimental SANAD Quantum V1.3-Q optimizer

Opt-in; defaults, Hamiltonian generation, tapering, UCCSD circuits, reference
energies, threshold and leaderboard rules remain unchanged. Initially restricted
to UCCSD on default.qubit using exact simulator backpropagation. Not a QPU claim.

H₂/HF one-rotation path: fit the sinusoidal expectation with three counted
objective samples and independently evaluate its minimum (four calls). This is
a specialization of exact sinusoidal line minimization (cf. Rotosolve), not a
claim of a new general-purpose solver. It represents the fixed point limit of a
constant minimizer map. The Euclidean angle chart is local/unwrapped; global
nonexpansiveness on a quantum state manifold is not assumed.

Multi-parameter path: let g=∇f, B be an SPD inverse metric clipped to eigenvalues
[1e-5,1e5], and T=x−hBg. Evaluate the Ishikawa predictor
y=x−hBg(x)/2, z=x−hBg(y). Accept only on Armijo decrease; otherwise use a
standard metric gradient backtracking step. Inverse BFGS updates use positive
curvature or reset. The reference is never used to choose a step. For fixed B
and mI ≤ B^(1/2)∇²f B^(1/2) ≤ LI on a convex chart, T has contraction factor
max(|1−hm|,|1−hL|)<1 for 0<h<2/L, and the Ishikawa operator has bound
q[(1+q)/2]. Actual VQE Hessians can be singular/indefinite; this conditional
theorem is not a global convergence guarantee. The anchor's viscosity selection
in the one-dimensional limit is immaterial when the minimizer is unique.

Inspired by Ishikawa and viscosity fixed-point iterations discussed in
Sami Atif Shukri, *Fixed Point Theory of Nonexpansive Mappings in Hyperbolic
Spaces* (KFUPM, 2016), Eqs. 5.1.5 and 5.4.4. The hybrid multivariate method is
a safeguarded numerical adaptation, not an application of those theorems without
their hypotheses.

## Reproduction
Use the ordinary pinned environment and a clean committed checkout:
```bash
python tools/check_vqe_reproducibility.py
python scripts/generate_entry_v4.py --molecule H2 --mapping jordan_wigner --ansatz-type uccsd --optimizer sanad --multistart 1 --max-iter 500 --seed 42 --out-dir /tmp/sanad-results
python scripts/verify_entry.py /tmp/sanad-results/<entry>.json
```
Repeat H2/HF for parity and bravyi_kitaev. LiH: JW, max-iter 500; H4: JW,
max-iter 1000. No retries to select a better outcome. Use the identical command
with --optimizer cobyla for a baseline. The restart cap counts total explicit
objective and simulator backprop gradient invocations; both counts are recorded
separately. A backprop gradient is not one hardware circuit or a fixed shot
budget. No certification or independent cross-machine verification is claimed.
No database entries are included in this optimizer integration PR; maintainers
can generate and verify entries after acceptance under their submission policy.
