#!/usr/bin/env python
"""
Rutford Ice Stream: the whole processing chain, start to finish, with
config_Rutford.py (ice thickness fixed at the radar value; 2-parameter model).

Steps
-----
  1. get_events             catalogue + waveforms
  2. make_rfs               receiver functions (+ figures)
  3. make_acs               autocorrelations and stacks (+ figures)
  4. make_models            joint RF + AC modelling, once per Vp relation
                            (MODEL.vp_relation and SUPPLEMENTARY_RELATIONS)
  5. make_ac_thickness      vertical-AC ice thickness about the radar TWTT
  6. make_polarity          radial polarity about the radar S TWTT

Every step skips work that already exists (use --step-args to pass e.g.
--overwrite to one step). Results go to networks/<network>/ (per-network
tables in 00_TABLES/, QC figures in 00_FIGURES/). The pipeline makes no
publication figures or tables. tutorial/rutford_tutorial.ipynb walks through
every step for two example stations.

Examples
--------
    python run_rutford.py                              # everything
    python run_rutford.py --dry-run                    # show the commands only
    python run_rutford.py --from make_models           # from modelling onwards
    python run_rutford.py --only make_models --step-args make_models="--refit --bootstrap"
    python run_rutford.py --network RISCRP --to make_acs
"""
import sys
from pathlib import Path

from src.pipeline import Step, run

STEPS = [
    Step("get_events"),
    Step("make_rfs"),
    Step("make_acs"),
    Step("make_models", per_relation=True),
    Step("make_ac_thickness"),
    Step("make_polarity"),
]
# Optional manual polarity review (scripts/review_polarity.py, run with --review):
# not included in every copy of this code, so only added when the script exists.
if (Path(__file__).resolve().parent / "scripts" / "review_polarity.py").exists():
    STEPS.append(Step("review_polarity", interactive=True))

if __name__ == "__main__":
    sys.exit(run(__doc__, "config_Rutford.py", STEPS))
