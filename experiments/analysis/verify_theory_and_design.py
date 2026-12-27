"""
verify_theory_and_design.py -- synthetic verification of the upgraded flat-top gated estimators.
Runs locally (CPU). Writes results/verify_upgraded.json and prints compact tables.

Usage: python verify_theory_and_design.py [--quick]
"""
import sys, os, json, time
import numpy as np
import os, sys
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from hltgeo import upgraded_estimators as U
from mpmath import mp, mpf, exp as mexp, log as mlog
mp.dps = 50

QUICK = "--quick" in sys.argv
OUT = {}
HERE = os.path.dirname(os.path.abspath(__file__))

def all_methods():
    M = dict(U.baselines())
    M.update(U.make_variants())
    return M

def med_err(errs):
    return float(np.median(errs))

def run_methods(gen, trials, methods, seed=0):
    rng = np.random.default_rng(seed)
    errs = {k: [] for k in methods}
    for t in range(trials):
        X, w, truth = gen(rng)
        for k, f in methods.items():
            try:
                e = float(np.linalg.norm(np.asarray(f(X, w)) - truth))
            except Exception:
                e = np.nan
            errs[k].append(e)
    return {k: med_err(v) for k, v in errs.items()}, {k: float(np.mean(v)) for k, v in errs.items()}

def fmt(d, keys=None):
    keys = keys or list(d)
    return "  ".join(f"{k}={d[k]:.4f}" for k in keys)

# ============================================================================ Test 1
def log_gate_weights(X, w_in_log_out, kind):
    """log post-gate weights of original GWGM/CGM with outlier confidence given in log10."""
    if kind == "gwgm":
        m0 = U._wg_repo(X, np.ones(len(X)))
        dist = np.linalg.norm(X - m0, axis=1)
        s = np.median(dist) + 1e-6
    else:
        r = U._coreradius(X, 0.5)
        cands = [U._refine(X, U._wg_repo(X, np.ones(len(X))), r, 3), U._refine(X, U._densest(X, r), r, 3)]
        sc = [np.sum(np.linalg.norm(X - a, axis=1) <= r) for a in cands]
        m0 = cands[int(np.argmax(sc))]
        dist = np.linalg.norm(X - m0, axis=1)
        s = r
    return dist, s

def captured_logdomain(X, lc, kind):
    dist, s = log_gate_weights(X, lc, kind)
    lw = [-4 * mpf(float(d)) / mpf(float(s)) for d in dist]
    lo = lw[-1] + lc * mlog(10)
    rest = sum(mexp(l) for l in lw[:-1])
    need = float((mlog(rest) - lw[-1]) / mlog(10))
    return bool(mexp(lo) >= rest), float(dist[-1] / s), need

def test1():
    print("\n=== Test 1: Reviewer-2 counterexample (4 inliers near 0 + 1 outlier, huge confidence) ===")
    V = U.make_variants()
    rows = []
    for D in [1, 10, 100]:
        for lc in [6, 30, 300]:
            X = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0], [0, 0, .01], [D, 0, 0]], float)
            w = np.array([1., 1, 1, 1, 10.0 ** lc])
            cap_g, rs_g, need_g = captured_logdomain(X, lc, "gwgm")
            cap_c, rs_c, need_c = captured_logdomain(X, lc, "cgm")
            row = {"D": D, "log10_conf": lc,
                   "orig_GWGM_float_err": float(np.linalg.norm(U.gwgm_original(X, w))),
                   "orig_CGM_float_err": float(np.linalg.norm(U.cgm_original(X, w))),
                   "orig_GWGM_captured_exact_arith": cap_g, "orig_CGM_captured_exact_arith": cap_c,
                   "GWGM_log10_conf_needed_to_capture": round(need_g, 1),
                   "CGM_log10_conf_needed_to_capture": round(need_c, 1)}
            row["orig_GWGM_exact_arith_err"] = float(D) if cap_g else row["orig_GWGM_float_err"]
            row["orig_CGM_exact_arith_err"] = float(D) if cap_c else row["orig_CGM_float_err"]
            for k, f in V.items():
                row[k] = float(np.linalg.norm(f(X, w)))
            rows.append(row)
            print(f"D={D:4d} conf=1e{lc:<3d} | float GWGM err={row['orig_GWGM_float_err']:.4g} CGM err={row['orig_CGM_float_err']:.4g}"
                  f" | exact-arith captured: GWGM={cap_g} (needs >1e{need_g:.0f}) CGM={cap_c} (needs >1e{need_c:.0f})"
                  f" | TC-GWGM={row['TC-GWGM']:.4g} FT-Mean={row['FT-Mean']:.4g} Aniso-FT-WGM={row['Aniso-FT-WGM']:.4g}")
    # Where the original estimators break in ordinary float64: outlier at moderate distance, huge confidence
    print("-- float64 breakdown of originals at moderate distance --")
    mod = []
    for D in [0.05, 0.1, 0.2, 0.5, 1.0]:
        for lc in [6, 30, 300]:
            X = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0], [0, 0, .01], [D, 0, 0]], float)
            w = np.array([1., 1, 1, 1, 10.0 ** lc])
            r = {"D": D, "log10_conf": lc,
                 "orig_GWGM": float(np.linalg.norm(U.gwgm_original(X, w))),
                 "orig_CGM": float(np.linalg.norm(U.cgm_original(X, w)))}
            for k, f in V.items():
                r[k] = float(np.linalg.norm(f(X, w)))
            mod.append(r)
            print(f"D={D:4.2f} conf=1e{lc:<3d} | GWGM={r['orig_GWGM']:.4g} CGM={r['orig_CGM']:.4g} | TC-GWGM={r['TC-GWGM']:.4g} FT-Mean={r['FT-Mean']:.4g} Core-FT-WGM={r['Core-FT-WGM']:.4g}")
    # finite-sample breakdown sweep: n points, fraction eps replaced by far high-confidence outliers
    print("-- breakdown sweep, n=41, outliers at distance 5 with confidence 1e12 --")
    sweep = []
    rng = np.random.default_rng(1)
    meth = {"Confidence mean": U.conf_mean, "Coord. median": U.coord_median, "Original GWGM": U.gwgm_original,
            "Original CGM": U.cgm_original, **{k: V[k] for k in ["TC-GWGM", "FT-Mean", "Core-FT-WGM"]}}
    for eps in [0.1, 0.2, 0.3, 0.4, 0.45, 0.49, 0.5, 0.55]:
        n = 41
        acc = {k: [] for k in meth}
        for t in range(20 if QUICK else 60):
            X = rng.normal(0, 0.02, (n, 3))
            w = rng.uniform(0.6, 1.0, n)
            no = int(round(eps * n))
            idx = rng.choice(n, no, replace=False)
            X[idx] = rng.normal(0, 0.02, (no, 3)) + 5.0
            w[idx] = 1e12
            for k, f in meth.items():
                acc[k].append(np.linalg.norm(f(X, w)))
        r = {"eps": eps, **{k: float(np.median(v)) for k, v in acc.items()}}
        sweep.append(r)
        print(f"eps={eps:.2f} " + fmt(r, list(meth)))
    OUT["test1"] = {"requested_grid": rows, "moderate_distance_float64": mod, "breakdown_sweep": sweep}

# ============================================================================ Test 2
def gen_clean(kind, n=24, sigma=0.02):
    def g(rng):
        if kind == "iso":
            X = rng.normal(0, sigma, (n, 3))
        elif kind == "ray":  # anisotropic along z (depth-direction) noise, axis aligned
            X = rng.normal(0, sigma, (n, 3)) * np.array([0.5, 0.5, 3.0])
        elif kind == "heavy":  # Student-t with 3 dof (mild heavy tails)
            X = rng.standard_t(3, (n, 3)) * sigma
        elif kind == "mild_out":  # 10% mild outliers at 4 sigma, ordinary confidence
            X = rng.normal(0, sigma, (n, 3))
            k = max(1, int(0.1 * n))
            idx = rng.choice(n, k, replace=False)
            v = rng.normal(size=(k, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
            X[idx] = v * 4 * sigma * 1.7 + rng.normal(0, sigma, (k, 3))
        # confidence informative: inversely related to error (well-calibrated-ish), lognormal scatter
        err = np.linalg.norm(X, axis=1)
        w = np.exp(-err / (2 * sigma)) * rng.lognormal(0, 0.5, n) + 0.05
        return X, w, np.zeros(3)
    return g

def gen_uncalibrated(n=24, sigma=0.02):
    def g(rng):
        X = rng.normal(0, sigma, (n, 3))
        w = rng.lognormal(0, 1.0, n)  # confidence independent of error
        return X, w, np.zeros(3)
    return g

def test2():
    print("\n=== Test 2: clean & mild natural noise efficiency (median L2 error, n=24) ===")
    M = all_methods()
    trials = 150 if QUICK else 600
    res = {}
    gens = {"iso_gauss_informative_conf": gen_clean("iso"), "ray_aniso_informative_conf": gen_clean("ray"),
            "student_t3": gen_clean("heavy"), "10pct_mild_outliers": gen_clean("mild_out"),
            "iso_gauss_uninformative_conf": gen_uncalibrated()}
    for name, g in gens.items():
        md, mn = run_methods(g, trials, M, seed=3)
        res[name] = md
        print(f"\n[{name}]")
        for k in sorted(md, key=md.get):
            print(f"  {k:18s} {md[k]:.5f}")
    OUT["test2"] = res

# ============================================================================ Test 3
def rot_matrix(axis, ang):
    axis = np.asarray(axis, float); axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K

def test3():
    print("\n=== Test 3: oblique / anisotropic ray errors and SO(3) equivariance ===")
    M = all_methods()
    trials = 150 if QUICK else 500
    res = {"rotation_of_outlier_direction": {}, "rotated_anisotropic_inliers": {}, "equivariance_defect": {}}
    # (a) geom_vs_coord protocol: outliers displaced by D along axis / diagonal / random, 40% contamination
    print("-- (a) outlier direction rotated (geom_vs_coord protocol: N=12, sigma=0.02, D=0.5, eps=0.4, equal conf) --")
    for mode in ["axis", "diag", "rand"]:
        def g(rng, mode=mode):
            N, sigma, D, eps = 12, 0.02, 0.5, 0.4
            X = rng.normal(0, sigma, (N, 3)); w = np.ones(N)
            no = int(round(eps * N)); idx = rng.choice(N, no, replace=False)
            if mode == "axis":
                dv = np.array([1.0, 0, 0])
            elif mode == "diag":
                dv = np.ones(3) / np.sqrt(3)
            for j in idx:
                if mode == "rand":
                    v = rng.normal(size=3); dv = v / np.linalg.norm(v)
                X[j] = dv * D + rng.normal(0, sigma, 3)
            return X, w, np.zeros(3)
        md, _ = run_methods(g, trials, M, seed=11)
        res["rotation_of_outlier_direction"][mode] = md
        print(f"  {mode:5s} " + "  ".join(f"{k}={md[k]:.4f}" for k in ["Coord. median", "Unweighted GM", "Original GWGM", "Original CGM", "TC-GWGM", "FT-Mean", "Aniso-FT-WGM", "Core-FT-WGM"]))
    # (b) anisotropic inlier noise (ray-like, elongation 6:1) rotated from axis-aligned to oblique.
    #     Clean version: no outliers. Contaminated version: 30% outliers displaced by 1.2 along the
    #     ray (beyond the elongated inlier tail) with confidence x3.
    for contam in [False, True]:
        print(f"-- (b) anisotropic inliers (6:1 along ray) rotated by angle theta, contaminated={contam} --")
        for theta_deg in [0, 15, 30, 45, 54.7]:
            def g(rng, th=np.deg2rad(theta_deg), contam=contam):
                N, sigma, eps = 30, 0.02, 0.3
                R = rot_matrix([0, 1, 0], th) @ rot_matrix([0, 0, 1], 0.6)
                L = R @ np.diag([1.0, 1.0, 6.0])
                X = rng.normal(0, sigma, (N, 3)) @ L.T
                err = np.linalg.norm(X, axis=1)
                w = np.exp(-err / (4 * sigma)) * rng.lognormal(0, 0.3, N) + 0.05
                if contam:
                    no = int(round(eps * N)); idx = rng.choice(N, no, replace=False)
                    ray = R @ np.array([0, 0, 1.0])
                    X[idx] = ray * 1.2 + rng.normal(0, sigma, (no, 3))
                    w[idx] = 3.0 * w.max()
                return X, w, np.zeros(3)
            md, _ = run_methods(g, trials, M, seed=12)
            res["rotated_anisotropic_inliers"][f"contam{int(contam)}_theta{theta_deg}"] = md
            print(f"  theta={theta_deg:5.1f} " + "  ".join(f"{k}={md[k]:.4f}" for k in ["Coord. median", "Confidence mean", "Original GWGM", "Original CGM", "TC-GWGM", "CA-FT-Mean", "CA-FT-Adapt", "Aniso-FT-WGM", "Aniso-FT-Mean", "Core-FT-WGM"]))
    # (c) equivariance defect: || f(XR) - f(X)R ||
    print("-- (c) equivariance defect under random rotations (mean ||f(XR) - f(X)R||) --")
    rng = np.random.default_rng(5)
    defs = {k: [] for k in M}
    for t in range(50 if QUICK else 200):
        X, w, _ = gen_clean("ray")(rng)
        no = 6; idx = rng.choice(len(X), no, replace=False); X[idx] += np.array([0.1, 0.05, 0.2]); w[idx] *= 3
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(Q) < 0: Q[:, 0] *= -1
        for k, f in M.items():
            a = np.asarray(f(X, w)) @ Q
            b = np.asarray(f(X @ Q, w))
            defs[k].append(np.linalg.norm(a - b))
    for k in M:
        res["equivariance_defect"][k] = float(np.mean(defs[k]))
    for k in sorted(M, key=lambda k: res["equivariance_defect"][k]):
        print(f"  {k:18s} {res['equivariance_defect'][k]:.3e}")
    OUT["test3"] = res

# ============================================================================ Test 4
def test4():
    print("\n=== Test 4: coherent high-confidence outlier clusters (median L2 error) ===")
    M = all_methods()
    trials = 100 if QUICK else 400
    res = {}
    # (a) cluster_outlier.py protocol: n=16, sigma=0.02, outliers equally confident, gap 0.06..0.16
    print("-- (a) cluster_outlier.py protocol (n=16, sigma=0.02, equal confidence) --")
    for p in [0.2, 0.3, 0.4, 0.45]:
        for gap in [0.06, 0.10, 0.16]:
            def g(rng, p=p, gap=gap):
                n, sigma = 16, 0.02
                X = rng.normal(0, sigma, (n, 3)); w = rng.uniform(0.6, 1.0, n)
                no = int(round(p * n))
                v = rng.normal(size=3); v /= np.linalg.norm(v)
                idx = rng.choice(n, no, replace=False)
                X[idx] = gap * v + rng.normal(0, sigma, (no, 3))
                return X, w, np.zeros(3)
            md, _ = run_methods(g, trials, M, seed=21)
            res[f"equal_conf_p{p}_gap{gap}"] = md
            best_base = min(md[k] for k in U.baselines())
            print(f"  p={p} gap={gap}: " + "  ".join(f"{k}={md[k]:.4f}" for k in ["Confidence mean", "Weighted GM (L1)", "Coord. median", "Huber", "RANSAC", "Original GWGM", "Original CGM", "TC-GWGM", "FT-Mean", "Core-FT-WGM", "Aniso-FT-WGM"]))
    # (b) adversarial inflated confidence (x3..x5), coherent cluster, n=32
    print("-- (b) inflated-confidence coherent cluster (n=32, sigma=0.02, outlier conf x3-5) --")
    for p in [0.2, 0.3, 0.4, 0.45]:
        for gap in [0.06, 0.16, 0.5]:
            def g(rng, p=p, gap=gap):
                n, sigma = 32, 0.02
                X = rng.normal(0, sigma, (n, 3)); w = rng.uniform(0.6, 1.0, n)
                no = int(round(p * n))
                v = rng.normal(size=3); v /= np.linalg.norm(v)
                idx = rng.choice(n, no, replace=False)
                X[idx] = gap * v + rng.normal(0, sigma * 0.5, (no, 3))
                w[idx] = rng.uniform(3.0, 5.0, no)
                return X, w, np.zeros(3)
            md, _ = run_methods(g, trials, M, seed=22)
            res[f"inflated_p{p}_gap{gap}"] = md
            print(f"  p={p} gap={gap}: " + "  ".join(f"{k}={md[k]:.4f}" for k in ["Confidence mean", "Weighted GM (L1)", "Coord. median", "Huber", "RANSAC", "Original GWGM", "Original CGM", "TC-GWGM", "FT-Mean", "Core-FT-WGM", "Aniso-FT-WGM"]))
    OUT["test4"] = res

# ============================================================================ Test 5
def gm_population_g(a, inliers):
    """g(a) = E[<u, (a u - x)>/||a u - x||], u = e1."""
    d = inliers.copy()
    d[:, 0] -= a
    n = np.linalg.norm(d, axis=1)
    return float(np.mean(-d[:, 0] / np.maximum(n, 1e-300)))

def test5():
    print("\n=== Test 5: Lemma 1 asymptotics ===")
    rng = np.random.default_rng(0)
    res = {}
    for law in ["gauss", "uniform_ball"]:
        if law == "gauss":
            Xin = rng.normal(0, 1, (400000, 3))
        else:
            v = rng.normal(size=(400000, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
            Xin = v * rng.uniform(0, 1, (400000, 1)) ** (1 / 3) * 2.0
        r = np.linalg.norm(Xin, axis=1)
        Einf = float(np.mean(1.0 / r))
        # numerical derivative of g at 0
        h = 1e-3
        gprime = (gm_population_g(h, Xin) - gm_population_g(-h, Xin)) / (2 * h)
        # direct formula E[(1-cos^2)/r]
        cos2 = (Xin[:, 0] / r) ** 2
        direct = float(np.mean((1 - cos2) / r))
        res[law] = {"E_inv_norm": Einf, "kappa_paper_1/3": Einf / 3, "kappa_correct_2/3": 2 * Einf / 3,
                    "gprime0_numeric": gprime, "E_(1-cos2)/r": direct}
        print(f"[{law}] E||x||^-1={Einf:.4f}  paper kappa=1/3 E={Einf/3:.4f}  corrected kappa=2/3 E={2*Einf/3:.4f}  numeric g'(0)={gprime:.4f}  E(1-cos^2)/r={direct:.4f}")
        # anchor displacement for far cluster: solve (1-eps) g(a) = eps
        rows = []
        s_in = float(np.median(r))
        for eps in [0.1, 0.2, 0.3, 0.4, 0.45, 0.48, 0.49, 0.495, 0.499]:
            target = eps / (1 - eps)
            lo, hi = 0.0, 1.0
            while gm_population_g(hi, Xin) < target and hi < 1e7:
                hi *= 2
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if gm_population_g(mid, Xin) < target:
                    lo = mid
                else:
                    hi = mid
            a = 0.5 * (lo + hi)
            # scale: median residual about displaced anchor, far cluster residual = inf
            rr = np.linalg.norm(Xin - np.array([a, 0, 0]), axis=1)
            q = 0.5 / (1 - eps)
            s = float(np.quantile(rr, q)) if q < 1 else float("inf")
            rows.append({"eps": eps, "a": a, "eps/(1-eps)": target, "paper_bound_(1/kappa_1/3)*ratio": target / (Einf / 3),
                         "s": s, "s/s_in": s / s_in, "inv_sqrt_half_minus_eps": 1 / np.sqrt(0.5 - eps)})
        res[law]["curve"] = rows
        res[law]["s_in"] = s_in
        print("   eps     a(eps)   eps/(1-eps)   s/s_in   1/sqrt(1/2-eps)")
        for x in rows:
            print(f"   {x['eps']:.3f}  {x['a']:8.3f}  {x['eps/(1-eps)']:8.3f}  {x['s/s_in']:8.3f}  {x['inv_sqrt_half_minus_eps']:8.3f}")
        # log-log slope of a vs (1/2-eps) near 1/2
        ee = np.array([0.5 - x["eps"] for x in rows[-4:]])
        aa = np.array([x["a"] for x in rows[-4:]])
        slope = np.polyfit(np.log(ee), np.log(aa), 1)[0]
        ss = np.array([x["s/s_in"] for x in rows[-4:]])
        slope_s = np.polyfit(np.log(ee), np.log(ss), 1)[0]
        res[law]["slope_a_vs_half_minus_eps"] = float(slope)
        res[law]["slope_s_vs_half_minus_eps"] = float(slope_s)
        print(f"   log-log slope a vs (1/2-eps): {slope:.3f}; slope s vs (1/2-eps): {slope_s:.3f}  (-0.5 means Theta(1/sqrt(1/2-eps)))")
    OUT["test5"] = res

# ============================================================================ Test 6
def test6():
    print("\n=== Test 6: runtime per call (CPU, ms), N candidates ===")
    import torch
    torch.set_num_threads(1)
    M = all_methods()
    rng = np.random.default_rng(0)
    res = {}
    reps = 100 if QUICK else 400
    for N in [8, 16, 32, 64]:
        Xs = [rng.normal(0, 0.05, (N, 3)) for _ in range(reps)]
        ws = [np.abs(rng.normal(size=N)) + 0.5 for _ in range(reps)]
        row = {}
        for k, f in M.items():
            f(Xs[0], ws[0])
            t0 = time.perf_counter()
            for X, w in zip(Xs, ws):
                f(X, w)
            row[k] = (time.perf_counter() - t0) / reps * 1e3
        res[f"N{N}"] = row
        print(f"N={N}: " + "  ".join(f"{k}={v:.3f}" for k, v in row.items()))
    # batched torch throughput: B clusters at once
    print("-- batched torch (CPU, 1 thread): ms per cluster when B clusters are processed together --")
    bt = {}
    for N in [16, 32]:
        for B in [1, 256, 4096]:
            X = torch.tensor(rng.normal(0, 0.05, (B, N, 3)))
            w = torch.tensor(np.abs(rng.normal(size=(B, N))) + 0.5)
            U.batched_aggregate(X, w, "flat_wgm")
            t0 = time.perf_counter()
            U.batched_aggregate(X, w, "flat_wgm")
            dt = (time.perf_counter() - t0) / B * 1e3
            bt[f"N{N}_B{B}"] = dt
            print(f"  N={N} B={B}: {dt:.5f} ms/cluster")
    # consistency of batched vs numpy
    X = torch.tensor(rng.normal(0, 0.05, (64, 24, 3)))
    w = torch.tensor(np.abs(rng.normal(size=(64, 24))) + 0.5)
    f = U.FlatTopGated(fusion="wgm")
    ref = np.array([f(X[i].numpy(), w[i].numpy()) for i in range(64)])
    got = U.batched_aggregate(X, w, "flat_wgm").numpy()
    diff = float(np.abs(ref - got).max())
    print(f"  batched vs numpy max abs diff: {diff:.2e}")
    OUT["test6"] = {"per_call_ms": res, "batched_ms_per_cluster": bt, "batched_vs_numpy_maxdiff": diff,
                    "cpu_threads": 1}

if __name__ == "__main__":
    t0 = time.time()
    test1(); test2(); test3(); test4(); test5(); test6()
    os.makedirs(os.path.join(_ROOT, "results", "upgraded_design"), exist_ok=True)
    p = os.path.join(_ROOT, "results", "upgraded_design", "verify_upgraded.json")
    json.dump(OUT, open(p, "w"), indent=2, default=float)
    print(f"\nSAVED {p}  ({time.time()-t0:.1f}s)")
