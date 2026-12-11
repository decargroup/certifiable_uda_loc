"""Headless replication demo for certifiable_uda_loc (open SDP solver, no MOSEK).

Parts:
  sim  - small version of the paper's simulation study (scripts/1_analysis_simulation.py
         machinery, Analysis.run_analysis) on a reduced grid: SDP relaxation tightness
         (log10 eigenvalue ratio > 5, paper's criterion), data-association errors and
         pose errors w.r.t. max-mixture-initialised-at-ground-truth, and cost gap.
  liw  - re-solve the bundled example_result (Lost-in-the-Woods, aer1513 dataset2,
         5 poses / 3 landmarks, the paper's Fig. 1 case, solved by the authors with
         MOSEK) with the open solver, and compare against the bundled MOSEK result.
Prints `[demo] RESULT: PASS|PARTIAL|FAIL`.
"""
import itertools
import os
import sys
import time

import dill as pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import open_sdp  # noqa: E402

import certifiable_uda_loc.path_configuration as path_config  # noqa: E402
from certifiable_uda_loc.analysis_machinery import Analysis, default_arg_dict  # noqa: E402
from certifiable_uda_loc.parsing import ParserArguments  # noqa: E402
from certifiable_uda_loc.run_monte_carlo import main_monte_carlo  # noqa: E402

open_sdp.install()  # after the package imports (utias_framework first -> circular import)

OUT = os.environ.get("DEMO_OUT", "/tmp/demo_out")
N_TRIALS = int(os.environ.get("DEMO_TRIALS", "3"))
TIGHT = 5.0  # paper's simulation threshold on log10(eig_{nx}/eig_{nx+1})


def run_sim():
    print("\n===== [sim] simulated localization, reduced grid =====", flush=True)
    grid = list(itertools.product([0.5, 3], [0.1, 30], [3], [2]))
    plist = [
        {
            "solver": "mosek",  # routed to open solver by open_sdp
            "rel_landmark_meas_cov": lm,
            "rel_noise_scale": sc,
            "noiseless": False,
            "n_trials_per_run": N_TRIALS,
            "n_poses": npo,
            "n_landmarks": nl,
            "rel_rot_kappa_langevin_inverse_base_val": 0.1**2,
            "rel_pos_base_val": 0.866**2,
        }
        for lm, sc, npo, nl in grid
    ]
    args = default_arg_dict()
    args["n_jobs"] = 1
    an = Analysis("analysis_demo", plist, [{"noiseless": False}], OUT, args)
    t0 = time.time()
    df = an.run_analysis(delete_existing_dataframe=True, postprocess_only=False,
                         continue_trials=False, log_eigval_tightness_thresh=TIGHT)
    dt = time.time() - t0
    cols = ["rel_landmark_meas_cov", "rel_noise_scale", "n_pose", "n_landmarks",
            "run_number", "log_eigval_ratio", "is_tight", "sdp_da_wrong_count",
            "mm_dr_init_da_wrong_count", "sdp_error_wrt_mm_gt_init_rot",
            "sdp_error_wrt_mm_gt_init_pos", "DeltaC_sdp", "DeltaC_max_mix_dr_init"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(df[cols].to_string(float_format=lambda x: f"{x:.3g}"))
    g = df.groupby(["rel_landmark_meas_cov", "rel_noise_scale"]).agg(
        tight_frac=("is_tight", "mean"),
        med_log_eig=("log_eigval_ratio", "median"),
        sdp_da_wrong=("sdp_da_wrong_count", "mean"),
        mm_dr_da_wrong=("mm_dr_init_da_wrong_count", "mean"),
        sdp_err_pos=("sdp_error_wrt_mm_gt_init_pos", "median"),
    )
    print("\n[sim] per-config summary:\n" + g.to_string(float_format=lambda x: f"{x:.3g}"))
    tight = df[df.is_tight]
    n, nt = len(df), int(df.is_tight.sum())
    ok_tight_global = bool(
        (tight.sdp_da_wrong_count == tight.mm_gt_init_da_wrong_count).all()
        and (tight.DeltaC_sdp <= 1e-3 * np.maximum(1, tight.cost_mm_gt.abs())).all()
    ) if nt else False
    lo = df[(df.rel_noise_scale == 0.1) & (df.rel_landmark_meas_cov == 0.5)]
    print(f"[sim] {n} instances in {dt:.0f}s; tight {nt}/{n}; low-noise tight "
          f"{int(lo.is_tight.sum())}/{len(lo)}; tight cases match/beat MM-GT-init cost "
          f"and DA: {ok_tight_global}; max pos err (tight) "
          f"{tight.sdp_error_wrt_mm_gt_init_pos.max() if nt else float('nan'):.2e} m")
    return dict(n=n, nt=nt, lo_tight=int(lo.is_tight.sum()), lo_n=len(lo),
                ok=ok_tight_global, df=df)


def errors(states, ref):
    rot = np.sqrt(np.mean([np.linalg.norm(a.attitude - b.attitude, "fro") ** 2
                           for a, b in zip(states, ref)]))
    pos = np.sqrt(np.mean([np.linalg.norm(a.position - b.position) ** 2
                           for a, b in zip(states, ref)]))
    return rot, pos


def run_liw():
    print("\n===== [liw] bundled example_result (Lost in the Woods, Fig. 1) =====",
          flush=True)
    src = os.path.join(path_config.project_root_dir, "example_result",
                       "mc_result_comparison_4.pkl")
    # the bundled pickle was written when the package was called `certifiable_mixtures`
    import importlib
    import types
    sys.modules.setdefault("certifiable_mixtures", types.ModuleType("certifiable_mixtures"))
    for m in ["gauss_newton_baseline", "lifted_factor_graph", "run_monte_carlo",
              "trials", "variables"]:
        sys.modules["certifiable_mixtures." + m] = importlib.import_module(
            "certifiable_uda_loc." + m)
    with open(src, "rb") as f:
        ref = pickle.load(f)
    ref.set_solutions_dict()
    ref.set_data_associations_dict()
    s_ref = ref.mc_result_sdp.postprocess()
    ref_sdp = [s.copy() for s in ref.solutions_dict["SDP"]]
    fg = ref.mc_result_sdp.fg
    print(f"[liw] factor graph: {len(fg.pose_variables)} poses, "
          f"{len(fg.unknown_data_association_measurements)} UDA landmark measurements")

    d = os.path.join(OUT, "liw")
    os.makedirs(d, exist_ok=True)
    fg_path = os.path.join(d, "fg_example.pkl")
    with open(fg_path, "wb") as f:
        pickle.dump(fg, f)
    a = default_arg_dict()
    a.update({"n_jobs": 1, "results_dir": OUT, "run_id": "liw", "n_poses": 5,
              "n_landmarks": 3, "experiment_type": "lost_in_the_woods"})
    args = ParserArguments(**a)
    t0 = time.time()
    main_monte_carlo(args, [fg_path])
    dt = time.time() - t0
    with open(os.path.join(d, "mc_result_comparison_0.pkl"), "rb") as f:
        new = pickle.load(f)
    new.set_solutions_dict()
    new.set_data_associations_dict()
    s_new = new.mc_result_sdp.postprocess()
    da_new = new.compute_data_association_errors()
    da_ref = ref.compute_data_association_errors()
    r_new, p_new = new.compute_errors()
    r_ref, p_ref = ref.compute_errors()
    drot, dpos = errors(new.solutions_dict["SDP"], ref_sdp)
    print(f"[liw] solve+local baselines took {dt:.1f}s")
    print(f"[liw]                     MOSEK(bundled)   open solver")
    print(f"[liw] log10 eig ratio     {s_ref.log_eigval_ratio:12.2f}   {s_new.log_eigval_ratio:12.2f}")
    print(f"[liw] SDP cost (est/2)    {s_ref.est_cost/2:12.6f}   {s_new.est_cost/2:12.6f}")
    print(f"[liw] dual cost           {s_ref.dual_cost:12.6f}   {s_new.dual_cost:12.6f}")
    print(f"[liw] SDP DA wrong        {da_ref['SDP']:12d}   {da_new['SDP']:12d}")
    print(f"[liw] MM-DR-init DA wrong {da_ref['Max-Mix DR Init']:12d}   {da_new['Max-Mix DR Init']:12d}")
    print(f"[liw] SDP rot err vs MMGT {r_ref['SDP']:12.2e}   {r_new['SDP']:12.2e}")
    print(f"[liw] SDP pos err vs MMGT {p_ref['SDP']:12.2e}   {p_new['SDP']:12.2e}  (m)")
    print(f"[liw] SDP pos err vs GT   {errors(ref_sdp, ref.solutions_dict['GT'])[1]:12.3f}   "
          f"{errors(new.solutions_dict['SDP'], new.solutions_dict['GT'])[1]:12.3f}  (m)")
    print(f"[liw] open vs MOSEK SDP estimate: rot RMS {drot:.2e}, pos RMS {dpos:.2e} m")
    print("\n[liw] upstream summary (open solver):\n" + new.summarize())
    # The bundled MOSEK solution itself has log10 ratio ~2.4 (< paper threshold), so the
    # check is agreement with MOSEK: same data association, ratio not worse, and the
    # SDP estimate within 1 cm of MOSEK's.
    ok = (da_new["SDP"] == da_ref["SDP"]
          and s_new.log_eigval_ratio >= s_ref.log_eigval_ratio - 0.5 and dpos < 1e-2)
    return dict(ok=ok, log_new=s_new.log_eigval_ratio, log_ref=s_ref.log_eigval_ratio,
                dpos=dpos, da=da_new["SDP"])


def main():
    parts = os.environ.get("DEMO_PARTS", "liw,sim").split(",")
    res = {}
    if "liw" in parts:
        res["liw"] = run_liw()
    if "sim" in parts:
        res["sim"] = run_sim()
    print("\n===== [demo] summary =====")
    st = open_sdp.STATS
    print(f"[demo] open-solver SDP solves: {len(st)}, statuses: "
          f"{sorted(set(s['status'] for s in st))}, solver: {open_sdp.SOLVER}")
    ok = True
    if "liw" in res:
        r = res["liw"]
        print(f"[demo] LIW example: agrees with MOSEK={r['ok']}; tight(>5)={r['log_new'] > TIGHT} (log ratio "
              f"{r['log_new']:.2f} vs MOSEK {r['log_ref']:.2f}), SDP DA wrong={r['da']}, "
              f"|open-MOSEK| pos {r['dpos']:.1e} m")
        ok &= r["ok"]
    if "sim" in res:
        r = res["sim"]
        print(f"[demo] SIM: tight {r['nt']}/{r['n']}, low-noise tight "
              f"{r['lo_tight']}/{r['lo_n']}, tight cases globally optimal: {r['ok']}")
        ok &= r["ok"] and r["lo_tight"] == r["lo_n"]
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
