#!/bin/bash
# Build the conda env RUTFORD_FAST: a clone of RUTFORD with PyRaysum 1.0.0 rebuilt with smaller
# compile-time arrays. The default env for all model_subglacial_layers runs from 2026-12-01.
#
# Why: stock PyRaysum returns a 3 x maxsamp x maxtr = 3 x 100000 x 500 (600 MB) array from every
# call, which costs ~150 ms per forward model regardless of the model and saturates memory
# bandwidth with many workers. With maxtr=64, maxsamp=50000 the synthetics are identical
# (checked 2026-12-01) and much faster.
#   maxtr   = 64     traces per call: forward() uses 2; synthetic event suites use n_events
#                    (<= 50 in the configs). Too many traces -> PyRaysum raises IndexError.
#   maxsamp = 50000  samples per trace: forward() uses 22000, synthetics (pre_p+post_p)/synth_dt
#                    = 42000. Stock PyRaysum does not check this, so the build adds a check in
#                    Control(): npts > maxsamp raises ValueError instead of failing silently.
# Version tagged 1.0.0+fast64. The original RUTFORD env is left untouched (fallback).
#   bash scripts/build_fast_pyraysum.sh
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"     # conda must be on the PATH
conda env list | grep -q "^RUTFORD_FAST " || conda create -y -q -n RUTFORD_FAST --clone RUTFORD
conda activate RUTFORD_FAST
W=$(mktemp -d); cd "$W"
URL=$(curl -s https://pypi.org/pypi/pyraysum/1.0.0/json | python -c "import json,sys; print([u['url'] for u in json.load(sys.stdin)['urls'] if u['packagetype']=='sdist'][0])")
curl -sL -o src.tar.gz "$URL"; tar xzf src.tar.gz; cd pyraysum-1.0.0
sed -i 's/maxtr=500/maxtr=64/; s/maxsamp=100000/maxsamp=50000/' pyraysum/src/params.h
sed -i 's/def __init__(self, baz, slow, dn=0, de=0, maxtr=500):/def __init__(self, baz, slow, dn=0, de=0, maxtr=64):/' pyraysum/prs.py
sed -i 's/^        maxtr=500,$/        maxtr=64,/; s/^        maxsamp=100000,$/        maxsamp=50000,/' pyraysum/prs.py
# npts check in Control.__init__ (before "self.npts = npts")
python - <<'EOF'
p = "pyraysum/prs.py"
s = open(p).read()
old = "        self.npts = npts\n        self.dt = dt\n"
assert s.count(old) == 1, "Control.__init__ layout changed"
new = ("        if npts > maxsamp:\n"
       "            raise ValueError(f'npts={npts} exceeds the compile-time maxsamp={maxsamp} of this '\n"
       "                             'PyRaysum build (1.0.0+fast64); rebuild with a larger maxsamp')\n") + old
open(p, "w").write(s.replace(old, new))
EOF
sed -i "s/^__version__ = .*/__version__ = '1.0.0+fast64'/" pyraysum/__init__.py
grep -q "maxtr=64,maxseg" pyraysum/src/params.h && grep -q "maxsamp=50000" pyraysum/src/params.h
pip install --no-deps --no-build-isolation -q .
cd /; rm -rf "$W"
python - <<'EOF'
import pyraysum
from pyraysum import Geometry, Control
assert Geometry([0.], [0.06]).maxtr == 64 and Control()._maxsamp == 50000
try:
    Control(npts=50001); raise SystemExit("npts check missing")
except ValueError:
    pass
print("PyRaysum", pyraysum.__version__, "OK")
EOF
