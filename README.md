# till-detect: subglacial layers beneath Rutford Ice Stream from teleseismic receiver functions and autocorrelations

This repository contains the code for

> Dunn, A., & Brisbourne, A. (in review). *Passive seismic signatures of subglacial tills at Rutford Ice Stream, West Antarctica*. Journal of Geophysical Research: Earth Surface. **[DOI to be added when published]**

It images the bed beneath Antarctic ice with passive seismology. For each
seismic station on the ice it computes, from teleseismic earthquakes:

- **P-wave receiver functions (RFs)**, which record P-to-S conversions at the
  ice base and beneath it;
- **P-wave coda autocorrelations (ACs)** of the vertical and radial
  components, which record reflections from the ice base and any subglacial
  layer.

It then fits the RF and the vertical AC jointly with synthetic seismograms
(PyRaysum) to find the shear-wave velocity ($V_S$) and thickness of a single
subglacial layer (e.g. till or sediment) above basement, with the ice
thickness fixed from radar. The polarity of the radial-AC reflection from the
ice base shows whether dilatant till is present at the interface.

**Tutorial to replicate Rutford results:
[`tutorial/rutford_tutorial.ipynb`](tutorial/rutford_tutorial.ipynb).** It
runs every step for two example stations, from downloading the data to the
final model, with figures along the way.

---

## Contents

1. [Repository layout](#1-repository-layout)
2. [Installation](#2-installation)
3. [Tutorial](#3-tutorial)
4. [Running the workflow](#4-running-the-workflow)
5. [Outputs](#5-outputs)
6. [Data](#6-data)
7. [Citing this code](#7-citing-this-code)
8. [Authorship and use of AI](#8-authorship-and-use-of-ai)
9. [Licence](#9-licence)

---

## 1. Repository layout

```
run_rutford.py               run the whole workflow (one script per step, in order)
config_Rutford.py            every setting: data, processing, modelling, polarity
networks/
  stations_RUTFORD.csv       the stations (network, code, position, deployment period, data centre)
  radar_ice_thickness_RUTFORD.csv   radar ice thickness at each station (fixed in the modelling)
scripts/                     one script per processing step
src/                         library code used by the scripts and the tutorial
tutorial/
  rutford_tutorial.ipynb     the whole workflow for two example stations
```

The waveforms and results are not in the repository: the workflow downloads
the data and writes everything else (section 5).

---

## 2. Installation

### Operating system: tested on Linux only

The code was written, run and tested only on **Linux**: Rocky Linux 9
(x86_64; compatible with Red Hat Enterprise Linux 9), with bash, conda
(Miniforge), Python 3.11 and the conda-forge GNU Fortran compiler (GCC 11)
for PyRaysum. The results in the paper and the tutorial were made there.

It has **not been tested on Windows, macOS or other Linux distributions**.
The Python code itself does not depend on the operating system, so it may
well work elsewhere, but expect problems in particular with:

- **building PyRaysum**, which needs a Fortran compiler. On Windows the
  simplest route is probably the Windows Subsystem for Linux (WSL), also
  untested;
- the **shell commands** in this README and `scripts/build_fast_pyraysum.sh`,
  which are written for bash on Linux;
- **parallel runs** (`make_models`), which use Python
  multiprocessing and behave differently on Windows and macOS.

### Setting up the environment

The code runs in a conda environment with Python 3.11. The critical
constraint is **PyRaysum**, which is compiled Fortran and builds and runs
correctly only against **`numpy<1.26`**, so `numpy<1.26` and `scipy<1.12` are
pinned.

If you don't have conda, install [Miniforge](https://github.com/conda-forge/miniforge).
Then:

```bash
# 1. environment
conda create -n RUTFORD -c conda-forge python=3.11 "numpy<1.26" "scipy<1.12" "setuptools<60" \
    fortran-compiler obspy pandas matplotlib ipykernel jupyter
conda activate RUTFORD

# 2. stop numpy and scipy from being upgraded (conda, and pip via a constraints file)
echo "numpy <1.26" >> $CONDA_PREFIX/conda-meta/pinned
echo "scipy <1.12" >> $CONDA_PREFIX/conda-meta/pinned
printf "numpy<1.26\nscipy<1.12\n" > ~/rutford_constraints.txt

# 3. PyRaysum (built against the installed numpy) and rf
pip install -c ~/rutford_constraints.txt --no-build-isolation pyraysum
pip install -c ~/rutford_constraints.txt rf

# 4. the code
git clone https://github.com/AislingDunn/till-detect.git
cd till-detect

# 5. check
python -c "import numpy, scipy, obspy, rf, pyraysum; print('numpy', numpy.__version__, '| scipy', scipy.__version__, '| OK')"

# 6. Jupyter kernel for the tutorial
python -m ipykernel install --user --name RUTFORD --display-name "Python (RUTFORD)"
```

numpy must report 1.25.x and scipy 1.11.x. The results in the paper were made
with Python 3.11.18, numpy 1.25.2, scipy 1.11.4, pandas 2.3.3, obspy 1.5.1,
rf 1.1.2, pyraysum 1.0.0 and matplotlib 3.11.2.

**If PyRaysum fails to import** (usually because something upgraded numpy),
reinstall numpy and rebuild PyRaysum:

```bash
pip uninstall -y numpy
conda install -c conda-forge "numpy<1.26" --force-reinstall
pip install --no-build-isolation --no-cache-dir --no-deps --force-reinstall pyraysum
```

### Optional: a faster PyRaysum build

Stock PyRaysum returns a 600 MB array from every call, so each forward model
costs about 150–200 ms whatever the model. `scripts/build_fast_pyraysum.sh`
makes a copy of the environment, `RUTFORD_FAST`, with PyRaysum rebuilt with
smaller arrays (`maxtr=64` traces, `maxsamp=50000` samples). The synthetics
are bit-for-bit identical and the modelling is about 4–6 times faster. More
than 64 traces or 50000 samples in a call raises an error rather than being
silently truncated.

```bash
bash scripts/build_fast_pyraysum.sh      # needs the RUTFORD environment above
```

---

## 3. Tutorial

[`tutorial/rutford_tutorial.ipynb`](tutorial/rutford_tutorial.ipynb) runs the
whole workflow for two stations of the 2018–19 BEAMISH deployment: **R0035**
(upstream, positive radial polarity) and **R5020** (downstream, negative
radial polarity), the example stations of the paper. It calls the same library functions as the scripts,
with the paper's settings. The data and per-station results go in the main
`networks/` folder, as for the scripts (so the command-line steps can carry on
from them), and the tutorial's figures in `tutorial/FIGURES/`.

Open it with the `RUTFORD` kernel and run it top to bottom. The download
(about 300 events per station) needs an internet connection and takes a few
minutes to half an hour, depending on the data centre; the rest takes a few
minutes. Re-running skips everything already saved.

---

## 4. Running the workflow

### 4.1 Configuration

Every setting lives in `config_Rutford.py`, never inside a function, so each
run is reproducible. The comments next to each setting explain it. Its
sections follow the processing: paths, station selection, data retrieval,
preprocessing, receiver functions, autocorrelations, ice velocities and
radar thickness, modelling, polarity and AC ice thickness.

`run_rutford.py` uses `config_Rutford.py` (or `--config <file>`). The step
scripts need the configuration named, with `--config config_Rutford.py` or the
environment variable `RUTFORD_CONFIG` (`export RUTFORD_CONFIG=config_Rutford.py`
in bash). To try other settings, copy the file, change the copy and pass it
with `--config`.

### 4.2 Station list and radar ice thickness

The stations to process are read from `STATION_CSV` (`networks/stations_RUTFORD.csv`),
one row per station deployment:

```
Network Name,Network Code,Station,Latitude,Longitude,Start,End,Client,Ice Thickness
BEAMISH2,9B,R0035,-78.12609,-84.02271,2018-11-21T17:39:17.000000Z,2019-02-15T20:14:38.100000Z,IRISDMC,2154
```

| Column | Required | Meaning |
|---|---|---|
| `Network Name` | yes | Folder name for the network under `networks/` (any label, e.g. a deployment name; several deployments can share one FDSN network code) |
| `Network Code` | yes | FDSN network code used to download the data |
| `Station` | yes | FDSN station code; also the station's folder name |
| `Latitude`, `Longitude` | yes | Decimal degrees (used for the event distances and back azimuths) |
| `Start`, `End` | yes | Deployment period (any date/time format pandas reads, e.g. ISO 8601, UTC); events are searched for between them. A blank `End` means "until now" |
| `Client` | no | FDSN data centre (e.g. `IRISDMC`, `GEOFON`; aliases in `RETRIEVAL.data_client_aliases`). Blank: `RETRIEVAL.default_data_client` |
| `Ice Thickness` | no | Approximate ice thickness (m): stations below `MIN_ICE_THICKNESS` are skipped (with no value, the station is skipped unless `MIN_ICE_THICKNESS = None`), and it is the fallback when a station has no radar thickness |

Other columns are ignored. `Network Name` + `Station` must be unique, since
they name the station's folder.

The ice thickness fixed in the modelling comes from `ICE_GRIDS`: for Rutford,
the radar thickness in `networks/radar_ice_thickness_RUTFORD.csv` (columns
`Network Name`, `Station`, `radar_ice_thickness` in m), matched to the station
list by `Network Name` and `Station`. Stations not in it use `Ice Thickness`.
For another area, replace this file (or point `ICE_GRIDS` at a GeoTIFF or
netCDF grid; formats in `src/ice_grids.py`).

### 4.3 Run everything

```bash
conda activate RUTFORD
python run_rutford.py --dry-run          # show the commands that would run
python run_rutford.py                    # every step for every station
```

Every step **skips work that already exists**, so re-running is cheap and an
interrupted run continues where it stopped.

| Option | What it does |
|---|---|
| `--from STEP` / `--to STEP` | Run a range of steps, e.g. `--from make_models` |
| `--only STEP [STEP ...]` | Run just these steps |
| `--skip STEP [STEP ...]` | Leave steps out |
| `--network NAME [...]`, `--station NAME [...]` | Limit to some networks / stations |
| `--step-args STEP="ARGS"` | Pass options to one step, e.g. `--step-args make_models="--refit --bootstrap"` |
| `--relations mudrock brocher` | Vp(Vs) relations to model (default: `MODEL.vp_relation` + `SUPPLEMENTARY_RELATIONS`) |
| `--keep-going` | Carry on after a failed step |
| `--dry-run` | Print the commands only |

```bash
python run_rutford.py --station R0035 R5020                 # the tutorial's stations
python run_rutford.py --network RISCRP --to make_acs
python run_rutford.py --only make_models --step-args make_models="--refit --bootstrap"
```

### 4.4 The steps

Each step is a script in `scripts/`. The wrapper runs them in this order, each
as its own process. Every script also runs on its own and takes `--config`
(required), `--network`, `--station` and `--help`.

| # | Step | What it does | Main outputs |
|---|---|---|---|
| 1 | `get_events` | ISC event catalogue and EarthScope waveforms, 30–90° (P) and 120–180° (PKIKP). M ≥ 5.0, adding M ≥ 4.6 if fewer than 5 events. Retries on server limits. | `networks/<net>/<sta>/EVENTS/`, `events.csv` |
| 2 | `make_rfs` | Multitaper RFs (Gaussian 4 Hz), moveout-corrected to 6.4 s/°. Every RF is kept with quality metrics; the selection is applied when stacking. | `<sta>/RECEIVER_FUNCTIONS/` |
| 3 | `make_acs` | Autocorrelations: spectral whitening, 1–5 Hz, phase-weighted stacks. Vertical uses 30–90° and 120–180°; radial uses 30–90°. | `<sta>/AUTOCORRELATIONS/` |
| 4 | `make_models` | Grid search of the joint RF + vertical-AC misfit over layer $V_S$ and thickness, once per Vp(Vs) relation (mudrock, Brocher). The PyRaysum synthetic library is cached per station. Uncertainty: the 5% misfit contour, and an event bootstrap. | `<sta>/MODELLING/results_<relation>.npz`, `00_TABLES/model_summary_<relation>.csv` |
| 5 | `make_ac_thickness` | Ice thickness from the vertical-AC trough near the radar two-way time, with bootstrap uncertainty | `00_TABLES/vertical_ac_thickness.csv` |
| 6 | `make_polarity` | Radial-AC polarity at the ice S two-way time: positive / negative / undeterminable (bootstrap) | `00_TABLES/radial_polarity.csv` |

After changing settings, `make_models` can reuse the synthetic library:

```bash
python scripts/make_models.py --config config_Rutford.py --refit              # new misfit/uncertainty settings, same synthetics (fast)
python scripts/make_models.py --config config_Rutford.py --refit --bootstrap  # event-bootstrap uncertainty as the reported range
python scripts/make_models.py --config config_Rutford.py --overwrite          # recompute the synthetics too
python scripts/make_models.py --config config_Rutford.py --vp-relation brocher --station R0035
```

### 4.5 Excluding stations after manual QC

`config_Rutford.py` excludes no stations. To exclude stations whose data fail
your own quality control without removing them from the station list, add
`RF_EXCLUDE` (not modelled; ACs, AC ice thickness and polarity kept) and/or
`AC_EXCLUDE` (no AC ice thickness, no polarity, not modelled) to the config, as
`{("<Network Name>", "<Station>"): "reason"}`. Then run `make_ac_thickness`,
`make_polarity` and `make_models` (once per Vp(Vs) relation) with
`--station <name>`, so the station is removed from their tables.

---

## 5. Outputs

| Location | Contents |
|---|---|
| `networks/<network>/<station>/` | `EVENTS/` (waveforms), `RECEIVER_FUNCTIONS/`, `AUTOCORRELATIONS/`, `MODELLING/`, catalogue and retrieval records |
| `networks/<network>/00_FIGURES/` | Per-station QC figures: RFs, ACs, modelling, polarity |
| `networks/<network>/00_TABLES/` | Per-network result tables: model summaries, AC ice thickness, radial polarity |
| `logs/` | One log file per script run |

All of these are made by the code and are not in the repository.

---

## 6. Data

- **Seismic data**: the waveforms are downloaded from the EarthScope
  Consortium data services (formerly IRIS DMC); the deployments and their
  network codes are listed in `networks/stations_RUTFORD.csv`:
  - BEAMISH (network 9B; `BEAMISH2` in the station list): Brisbourne, A. M.,
    & Smith, A. M. (2016). *BEAMISH*. International Federation of Digital
    Seismograph Networks. https://doi.org/10.7914/SN/9B_2016
  - BEAMISH 2019–20 (network 6L; `BEAMISH`): Kendall, J. M., & Brisbourne, A.
    (2019). *BEAMISH 2019-20, Rutford Ice Stream, West Antarctica*.
    International Federation of Digital Seismograph Networks.
    https://doi.org/10.7914/SN/6L_2019
  - GRIST (network YG): Pritchard, H. D., Brisbourne, A. M., King, E. C.,
    Gudmundsson, G. H., & Smith, A. M. (n.d.). *Scientific Report: Gauging
    Rutford Ice Stream Transients (GRIST)* (Loan report). NERC Geophysical
    Equipment Facility; and Smith, E. C., Smith, A. M., White, R. S.,
    Brisbourne, A. M., & Pritchard, H. D. (2015). Mapping the ice-bed
    interface characteristics of Rutford Ice Stream, West Antarctica, using
    microseismicity. *Journal of Geophysical Research: Earth Surface*, 120(9),
    1881–1894.
  - RISCRP (network 5B, EarthScope PH5): Anandakrishnan, S. (2018). *Rutford
    Ice Stream Cooperative Research Program with British Antarctic Survey*.
    International Federation of Digital Seismograph Networks.
    https://doi.org/10.7914/SN/5B_2018
- **Earthquake catalogue**: International Seismological Centre (ISC) bulletin,
  through its FDSN event service.
- **Radar ice thickness** (`networks/radar_ice_thickness_RUTFORD.csv`): the
  ice thickness at each station, derived from King, E., Pritchard, H., &
  Smith, A. (2015). *Rutford Ice Stream bed elevation digital elevation model
  from radar data* [Data set]. UK Polar Data Centre, British Antarctic Survey,
  Natural Environment Research Council.
  https://doi.org/10.5285/54757cbe-0b13-4385-8b31-4dfaa1dab55e. Contains
  public sector information licensed under the
  [Open Government Licence v2.0](http://www.nationalarchives.gov.uk/doc/open-government-licence/version/2/).

---

## 7. Citing this code

If you use this code, please cite the paper above.

### Code and methods this package builds on

The autocorrelation method follows Phạm and Tkalčić, and `src/autocorrelation.py`
follows their Python code,
[PCodaAutocorrelation](https://github.com/tsonpham/PCodaAutocorrelation): spectral
whitening by a moving average of the amplitude spectrum, autocorrelation as the
inverse FFT of the whitened power spectrum, cosine tapers, a 1–5 Hz band-pass and a
phase-weighted stack. The default routine (`ac_routine = "current"`) is a rewrite
of their whitening; `ac_routine = "published"` reproduces their
`spectral_whitening` exactly, for comparison. If you use the autocorrelations,
please also cite:

- Phạm, T.-S., & Tkalčić, H. (2017). On the feasibility and use of teleseismic
  P wave coda autocorrelation for mapping shallow seismic discontinuities.
  *Journal of Geophysical Research: Solid Earth*, 122(5), 3776–3791.
  https://doi.org/10.1002/2017JB013975
- Phạm, T.-S., & Tkalčić, H. (2018). Antarctic ice properties revealed from
  teleseismic P wave coda autocorrelation. *Journal of Geophysical Research:
  Solid Earth*, 123(9), 7896–7912. https://doi.org/10.1029/2018JB016115

The data are downloaded and processed with ObsPy, the receiver functions are
calculated with rf and the synthetics are computed with PyRaysum:

- Beyreuther, M., Barsch, R., Krischer, L., Megies, T., Behr, Y., &
  Wassermann, J. (2010). ObsPy: A Python toolbox for seismology.
  *Seismological Research Letters*, 81(3), 530–533.
- Eulenfeld, T. (2020). rf: Receiver function calculation in seismology.
  *Journal of Open Source Software*, 5(48), 1808.
- Bloch, W., & Audet, P. (2023). PyRaysum: Software for modeling
  ray-theoretical plane body-wave propagation in dipping anisotropic media.
  *Seismica*, 2(1).

---

## 8. Authorship and use of AI

The original analysis scripts were written by Aisling Dunn. They were
refactored into this package with the help of Claude Code under
the author's direction. The author directed, reviewed and tested the changes
and is responsible for the code and the results.

---

## 9. Licence

This code is released under the MIT License: see [`LICENSE`](LICENSE). You may use, change and
redistribute it, including in other software, as long as you keep the copyright notice and the
licence text. If you use it in published work, please also cite the paper (see
[Citing this code](#7-citing-this-code)).
