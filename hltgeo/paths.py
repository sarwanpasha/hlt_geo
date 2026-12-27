"""Path configuration for hltgeo experiments.

All locations can be overridden with environment variables; defaults are
relative to the repository root, so a fresh clone works without editing code.

  HLTGEO_ROOT    project root that holds data/, checkpoints/, ext/, results/
                 (default: the repository root)
  DATA_ROOT      datasets                      (default: $HLTGEO_ROOT/data)
  CKPT_ROOT      backbone checkpoints          (default: $HLTGEO_ROOT/checkpoints)
  RESULTS_ROOT   experiment outputs            (default: $HLTGEO_ROOT/results)
  EXT_ROOT       third-party backbone code     (default: $HLTGEO_ROOT/ext)
                 expected layout: ext/mast3r (with dust3r/ and dust3r/croco/) and ext/vggt
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.abspath(os.environ.get("HLTGEO_ROOT", REPO_ROOT))
DATA_ROOT = os.path.abspath(os.environ.get("DATA_ROOT", os.path.join(BASE, "data")))
CKPT_ROOT = os.path.abspath(os.environ.get("CKPT_ROOT", os.path.join(BASE, "checkpoints")))
RESULTS_ROOT = os.path.abspath(os.environ.get("RESULTS_ROOT", os.path.join(BASE, "results")))
EXT_ROOT = os.path.abspath(os.environ.get("EXT_ROOT", os.path.join(BASE, "ext")))

MAST3R_CKPT = os.path.join(CKPT_ROOT, "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth")


def add_external_paths():
    """Put the MASt3R / DUSt3R / CroCo and VGGT source trees on sys.path."""
    for p in ("mast3r", os.path.join("mast3r", "dust3r"), os.path.join("mast3r", "dust3r", "croco"), "vggt"):
        full = os.path.join(EXT_ROOT, p)
        if full not in sys.path:
            sys.path.insert(0, full)


def results_dir(name):
    """Return (and create) an output directory under RESULTS_ROOT."""
    d = os.path.join(RESULTS_ROOT, name)
    os.makedirs(d, exist_ok=True)
    return d
