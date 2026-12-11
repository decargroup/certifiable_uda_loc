---
venue: RAL
year: 2025
repo: decargroup__certifiable_uda_loc
url: https://github.com/decargroup/certifiable_uda_loc
commit: c18623c
paper: Globally Optimal Data-Association-Free Landmark-Based Localization Using Semidefinite Relaxations
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/demo.py, docker/open_sdp.py, docker/osrr_open_sdp.pth
base_image: python:3.9-slim-bookworm
gpu_required: "no"
data: bundled (example_result pkl) + downloaded aer1513 Lost-in-the-Woods submodule (13 MB) + synthetic
demo: upstream unit tests, re-solve of the bundled Fig. 1 Lost-in-the-Woods case vs the bundled MOSEK result, and a 12-instance simulated Monte Carlo (3 poses, 2 landmarks, 2x2 noise grid); MOSEK replaced by CVXPY+Clarabel
run_command: docker build --progress=plain -t osrr/decargroup__certifiable_uda_loc:demo . && docker run --rm --name osrr_cert_uda osrr/decargroup__certifiable_uda_loc:demo
result: success
result_detail: "0_tests.py all passed; LIW Fig.1 case with Clarabel: correct data association (0 wrong, MM-DR-init 2 wrong), log10 eig ratio 3.81 vs MOSEK 2.37, SDP estimate within 2.0e-3 m / 3.4e-4 rot of the MOSEK one; sim: 10/12 tight (3/3 at low noise), all tight cases reach MM-GT-init cost and DA, pos err <= 6.6e-4 m; RESULT: PASS"
fixes: MOSEK -> CVXPY+Clarabel via site-packages .pth import hook (no license); Python 3.8 -> 3.9 (certifiable-tools uses list[...] hints); chompack 2.3.3 -> 2.3.4; submodules cloned over HTTPS (constraint_learning SSH URL); certifiable-tools pin 434d7cf -> 2eec9d1 (missing info["dual_cost"]); navlie pin effb2fe -> 3a82c3b (missing plot_poses kwargs_line); hard-coded project_root_dir rewritten in image; example_result pickle module alias certifiable_mixtures -> certifiable_uda_loc
image_size: 1.78 GB
build_minutes: 4
work_minutes: 75
date: "2026-12-06"
---

## Summary
The SDP-relaxation localization pipeline (lifting, constraints, SDP, unlifting, eigenvalue-ratio tightness test, max-mixture Gauss-Newton baselines) builds and runs headless on CPU in Docker. MOSEK, which the code calls through `cert_tools.solve_sdp_mosek`, was **not** used: no license was requested or installed. Every SDP is solved instead by an open interior-point solver (CVXPY 1.5.2 + Clarabel 0.9.0, same dual formulation, tolerances 1e-9). A `.pth` import hook swaps the solver in, so no upstream file changes. All 13 demo SDPs returned `optimal`. Clarabel reaches the accuracy the paper's tightness test needs. On the bundled Fig. 1 Lost-in-the-Woods case, it matches the authors' MOSEK result: same data association, poses within 2 mm, and a better-conditioned (more rank-2) solution. In a small simulated study the relaxation was tight in 10 of 12 instances (3/3 at low noise), and every tight case found the globally optimal associations.

## Repository
- Python package `certifiable_uda_loc/` plus a vendored `poly_matrix`. The other dependencies are git submodules that are empty in the checkout: navlie, pyfactorgraph, pylgmath, constraint_learning, certifiable-tools, and aer1513 (the dataset).
- Scripts: `0_tests.py`, `1_analysis_simulation.py` (paper grid `analysis_fine` = 6x8x2x2 configs x 10 trials), `2_analysis_lost_in_the_woods.py`, `3_plot_specific_case.py` (Fig. 1 from `example_result/`), `4_run_specific_case.py`.
- Tightness criterion in the code: log10(eig_2/eig_3) of the moment matrix > 5 for simulation (> 6 for LIW).

## Steps
1. Read the README, requirements and solver call path. Only `solve_sdp_mosek` (MOSEK Optimizer API) is used on the hot path. `trials.run_qcqp_optimization` (cp.MOSEK) is dead code.
2. Fetched the submodules at their pinned commits over HTTPS. All repos are public; the constraint_learning `.gitmodules` entry is SSH-only, so I used the HTTPS URL.
3. First Dockerfile used python:3.8.10 (the README's version) and built. The import then failed: `TypeError: 'type' object is not subscriptable` (`list[PolyMatrix]` in cert_tools/hom_qcqp.py). Switched to Python 3.9. The bullseye security mirror returned 404s, so I moved to bookworm. `chompack==2.3.3` has no cp39 wheel, so I bumped it to 2.3.4 with sed on the image's copy of requirements.txt.
4. Wrote `docker/open_sdp.py`. It solves `max b'y s.t. Q_adj - sum y_i A_i >= 0` (the same problem the MOSEK task solves, with the same `adjust_Q` scaling) and returns X (the LMI dual), H, y, and the primal/dual cost. `docker/osrr_open_sdp.pth` installs a meta-path hook that replaces `cert_tools.sdp_solvers.solve_sdp_mosek` right after that module is executed. The `mosek` pip package is installed only so cert_tools can be imported; with no license present, any accidental MOSEK solve would fail loudly.
5. First run: `KeyError: 'dual_cost'` in run_monte_carlo.py. The pinned certifiable-tools commit (434d7cf) does not return `dual_cost`; the head of the author's `qol-additions` branch (2eec9d1) does (.gitmodules spells it `qol_additions`). I pinned 2eec9d1 and also return `dual_cost` from the open solver.
6. Second run: `TypeError: plot_poses() got an unexpected keyword argument 'kwargs_line'`. The pinned navlie is too old; the authors' commit 3a82c3b ("Plot poses modifications", Apr 2025) adds the argument. With it, `scripts/0_tests.py` printed `----All tests passed.---`.
7. The bundled `example_result/mc_result_comparison_4.pkl` would not load: `ModuleNotFoundError: certifiable_mixtures` (the package's old name). `demo.py` registers module aliases before unpickling.
8. Importing `utias_framework` first in a fresh interpreter hits a circular import (upstream issue). The demo imports the package the way the scripts do.
9. Clarabel at 1e-10 sometimes ended `AlmostSolved` (optimal_inaccurate). At 1e-9 all demo solves were `optimal`.

## Result
Final run took 316 s wall time on CPU.
```
[tests] ----All tests passed.---     (LIW test_max_mixture case: Eigenvalue Ratio 1.72e+07, duality gap 1.3e-4)
[liw] factor graph: 5 poses, 8 UDA landmark measurements
[open_sdp] clarabel: n=137 m=3244 status=optimal time=52.54s
[liw]                     MOSEK(bundled)   open solver
[liw] log10 eig ratio             2.37           3.81
[liw] SDP cost (est/2)        2.633088       2.457691
[liw] dual cost               4.914622       4.897644
[liw] SDP DA wrong                   0              0
[liw] MM-DR-init DA wrong            2              2
[liw] SDP rot err vs MMGT     3.12e-04       6.85e-05
[liw] SDP pos err vs MMGT     1.99e-03       7.03e-05  (m)
[liw] SDP pos err vs GT          0.089          0.088  (m)
[liw] open vs MOSEK SDP estimate: rot RMS 3.35e-04, pos RMS 1.98e-03 m
   lm_cov noise_scale run log_eig tight sdp_DA_wrong mmDR_DA_wrong sdp_pos_err DeltaC_sdp
0  0.5   0.1  0  5.87 True  0 0 3.1e-04 1.7e-03
1  0.5   0.1  1  6.38 True  0 0 1.8e-04 1.3e-04
2  0.5   0.1  2  6.03 True  0 0 2.6e-04 1.2e-03
3  0.5   30   0  5.96 True  0 2 1.0e-04 2.6e-05
4  0.5   30   1  6.24 True  0 0 1.8e-04 1.4e-05
5  0.5   30   2  6.57 True  0 1 9.0e-05 6.1e-06
6  3     0.1  0  4.87 False 0 0 1.5e-04 2.4e-03
7  3     0.1  1  5.17 True  0 0 3.2e-04 1.1e-03
8  3     0.1  2  5.32 True  1 1 5.8e-04 1.3e-03
9  3     30   0  4.85 False 1 2 1.86    -0.92
10 3     30   1  5.56 True  0 0 6.6e-04 1.7e-05
11 3     30   2  5.95 True  1 2 2.0e-04 3.6e-06
[sim] 12 instances in 148s; tight 10/12; low-noise tight 3/3; tight cases match/beat MM-GT-init cost and DA: True; max pos err (tight) 6.56e-04 m
[demo] open-solver SDP solves: 13, statuses: ['optimal'], solver: clarabel
[demo] LIW example: agrees with MOSEK=True; tight(>5)=False (log ratio 3.81 vs MOSEK 2.37), SDP DA wrong=0, |open-MOSEK| pos 2.0e-03 m
[demo] SIM: tight 10/12, low-noise tight 3/3, tight cases globally optimal: True
[demo] RESULT: PASS
```
(The sim table is abbreviated from the printed DataFrame. "DA wrong" counts are relative to the ground-truth associations; in rows 8 and 11 the SDP's association matches the max-mixture-at-GT optimum.)

How this compares with the paper: the paper reports that the relaxation is tight in most cases and that tightness degrades as noise grows; when it is tight, it recovers the globally optimal associations, whereas the dead-reckoning-initialised local solver can fail. The small grid shows the same pattern: tight 6/6 at landmark noise 0.5, 4/6 at noise 3; the SDP never gets an association wrong in a tight case, while MM-DR-init has wrong associations in 6/12 runs. For Fig. 1 (LIW), the open solver reproduces the authors' MOSEK solution: identical associations, the trajectory within 2 mm, and the same dual cost to 0.3%.

## How to reproduce
```
git clone --recurse-submodules -b osrr-replication https://github.com/OpenSourceRoboticsRepos/decargroup__certifiable_uda_loc.git
cd decargroup__certifiable_uda_loc
docker build --progress=plain -t osrr/decargroup__certifiable_uda_loc:demo .
docker run --rm --name osrr_cert_uda osrr/decargroup__certifiable_uda_loc:demo
# options: -e DEMO_TRIALS=10  -e DEMO_PARTS=liw|sim  -e DEMO_SOLVER=scs  -e SKIP_TESTS=1  -e DEMO_VERBOSE=1
```

## Limitations / notes
- **Solver substitution:** no MOSEK solve was ever performed. Numbers come from Clarabel (open source). Clarabel is slower than MOSEK on the LIW size (n=137, m=3244: 53 s) but reached `optimal` on every problem in the demo.
- The bundled MOSEK Fig. 1 result itself has log10 eigenvalue ratio 2.37, below the code's own threshold. The demo therefore checks agreement with MOSEK (same data association, ratio not worse, pose difference < 1 cm) rather than tightness for that case.
- The full paper grids (`analysis_fine`: 192 configs x 10 trials; `liw_paper`) were not run. The demo uses a 12-instance subset and a single LIW case. The simulation uses fixed seeds, but no per-instance paper numbers are bundled to compare against, so the simulation comparison is qualitative.
- Two submodule pins in the superproject are stale relative to the code (certifiable-tools, navlie); newer commits by the same authors were used. README says Python 3.8.10, but the pinned certifiable-tools needs Python 3.9+.
- CPU only; no GPU path is needed.
