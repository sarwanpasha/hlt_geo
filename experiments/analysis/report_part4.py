import os
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import json, csv
import numpy as np

DIR = os.path.join(_ROOT, "results", "job13")
with open(f"{DIR}/summary_job13b_full.json") as f:
    S = json.load(f)

print("=== GT STATIC vs GT DYNAMIC (ALL 4 BACKBONES, 3 TUM walking scenes) ===")
for bb in ["mast3r", "dust3r", "vggt_wp", "vggt_dep"]:
    sc = S["pointmap"][bb]
    dyn_scs = [s for s in sorted(sc.keys()) if "gt_dynamic" in sc[s]]
    print(f"\n[{bb.upper()}]")
    for st in ["gt_static", "gt_dynamic"]:
        print(f"  {st}:")
        for m in ["coord_median", "conf_mean", "huber", "ransac", "aniso_mcd_tukey_wgm", "fast_skip_aniso_mean", "fast_skip_aniso_wgm", "geom_aniso_mean"]:
            mn = np.mean([sc[s][st][m]["mean"] for s in dyn_scs])*100
            p90 = np.mean([sc[s][st][m]["p90"] for s in dyn_scs])*100
            p95 = np.mean([sc[s][st][m]["p95"] for s in dyn_scs])*100
            g10 = np.mean([sc[s][st][m]["gor_10cm"] for s in dyn_scs])*100
            print(f"    {m:22s}: mean={mn:6.2f}  p90={p90:6.2f}  p95={p95:6.2f}  gor10={g10:5.2f}%")

print("\n=== JOB12 vs JOB13B COORD_MEDIAN SPEED CHECK ===")
with open(os.path.join(_ROOT, "results", "job12", "results_job12_runtime.csv")) as f:
    for r in csv.DictReader(f):
        if r["device"] == "gpu" and int(r["M"]) == 196608 and r["method"] in ("coord_median", "aniso_mcd_tukey_wgm", "aniso_mcd_tukey_mean"):
            print(f"  J12 N={int(r['N']):2d} {r['variant']:12s} {r['method']:22s}: mean={float(r['ms_total']):7.3f}ms, med={float(r['median_s'])*1e3:7.3f}ms, mem={float(r['peak_mem_MB']):6.1f}MB")

print("\n=== JOB13B SPEED TABLE (ALL ROWS) ===")
with open(f"{DIR}/results_job13_speed.csv") as f:
    for r in csv.DictReader(f):
        print(f"  J13 N={int(r['N']):2d} p_act={float(r['p_act']):.2f} {r['method']:22s}: med={float(r['median_ms']):6.2f}ms p90={float(r['p90_ms']):6.2f}ms ({float(r['fps']):6.1f}fps) vs_cmed={r['vs_cmed']:>6s}x vs_j12={r['speedup_vs_j12wgm']:>5s}x mem={r['mem_mb']}MB")

print("\n=== JOB13A VAL SPEED ADVERSARIAL CHECK ===")
with open(f"{DIR}/summary_job13a_val_speed.json") as f:
    S13a = json.load(f)
for k in S13a.keys():
    if "adv" in k.lower() or "break" in k.lower():
        print(k, ":", json.dumps(S13a[k])[:600])
