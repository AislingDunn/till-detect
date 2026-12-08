"""
Run the processing scripts in order with one configuration (used by the
run_*.py wrappers, e.g. run_rutford.py).

Each step is run as its own process (python <script> --config <file> ...),
exactly as if typed in the terminal, so every script still writes its own
log in LOG_DIR. The run stops at the first failing step unless --keep-going.
Scripts are found by name in scripts/ (or the main directory), also when
renamed with a number prefix (e.g. 00_get_events.py). Every step runs with the
main directory as its working directory, so relative paths in the config
mean the same thing however the wrapper was started.
"""
import argparse
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

MAIN_DIR = Path(__file__).resolve().parent.parent
SCRIPT_DIRS = (MAIN_DIR / "scripts", MAIN_DIR)      # where the step scripts are looked for


@dataclass
class Step:
    name: str                      # script name without .py (and without a number prefix)
    stations: bool = True          # accepts --network / --station
    interactive: bool = False      # terminal review: only with --review
    per_relation: bool = False     # run once per Vp relation (--vp-relation)
    args: tuple = ()               # fixed extra arguments
    note: str = ""


def find_script(name):
    """
    <name>.py or <prefix>_<name>.py, looked for in scripts/ first and in the
    main directory only if scripts/ has none. If a folder has several (e.g.
    make_acs.py and 00_make_acs.py) the most recently modified is used, with
    a warning. Copies left in the main directory next to scripts/ are reported.
    """
    found = {d: [c for c in [d / f"{name}.py"] + sorted(d.glob(f"*_{name}.py")) if c.exists()]
             for d in SCRIPT_DIRS}
    cands = next((c for c in found.values() if c), [])
    if not cands:
        raise FileNotFoundError(f"no script {name}.py (or <prefix>_{name}.py) in "
                                f"{' or '.join(str(d) for d in SCRIPT_DIRS)}")
    chosen = max(cands, key=lambda c: c.stat().st_mtime)
    if len(cands) > 1:
        print(f"WARNING: several scripts for {name}: {', '.join(c.name for c in cands)} - using the newest, "
              f"{chosen.name}. Delete the others to avoid running old code.", flush=True)
    stale = [c for d, cs in found.items() if cs is not cands for c in cs]
    if stale:
        print(f"WARNING: old copies not used: {', '.join(str(c.relative_to(MAIN_DIR)) for c in stale)} "
              f"(using {chosen.relative_to(MAIN_DIR)}). Delete them to avoid confusion.", flush=True)
    return chosen


def parse_args(description, default_config, steps):
    names = [s.name for s in steps]
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=default_config, help=f"configuration file (default {default_config})")
    p.add_argument("--network", nargs="+", default=None)
    p.add_argument("--station", nargs="+", default=None)
    p.add_argument("--from", dest="start", choices=names, help="first step to run")
    p.add_argument("--to", dest="stop", choices=names, help="last step to run")
    p.add_argument("--only", nargs="+", choices=names, help="run only these steps")
    p.add_argument("--skip", nargs="+", choices=names, default=[], help="steps to leave out")
    if any(s.interactive for s in steps):
        p.add_argument("--review", action="store_true",
                       help="include the interactive review steps (needs a terminal, not a batch job)")
    p.add_argument("--relations", nargs="+", default=None,
                   help="Vp relations to model (default: MODEL.vp_relation + SUPPLEMENTARY_RELATIONS)")
    p.add_argument("--step-args", action="append", default=[], metavar='STEP="ARGS"',
                   help='extra arguments for one step, e.g. --step-args make_models="--bootstrap"')
    p.add_argument("--keep-going", action="store_true", help="continue after a failed step")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    return p.parse_args()


def _relations(config_path, override):
    if override:
        return override
    sys.path.insert(0, str(MAIN_DIR))
    from src.utils import load_config
    import os
    os.environ["RUTFORD_CONFIG"] = str(config_path)
    cfg = load_config()
    rels = [cfg.MODEL.vp_relation] + [r for r in getattr(cfg, "SUPPLEMENTARY_RELATIONS", ())
                                      if r != cfg.MODEL.vp_relation]
    return rels


def run(description, default_config, steps):
    args = parse_args(description, default_config, steps)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (MAIN_DIR / config_path).resolve()
    if not config_path.exists():
        raise SystemExit(f"configuration {config_path} not found")

    names = [s.name for s in steps]
    i0 = names.index(args.start) if args.start else 0
    i1 = names.index(args.stop) if args.stop else len(names) - 1
    selected = [s for k, s in enumerate(steps) if i0 <= k <= i1
                and (not args.only or s.name in args.only) and s.name not in args.skip
                and (getattr(args, "review", False) or not s.interactive or (args.only and s.name in args.only))]
    extra = {}
    for item in args.step_args:
        step, _, rest = item.partition("=")
        if step not in names:
            raise SystemExit(f"--step-args: unknown step {step!r}")
        extra.setdefault(step, []).extend(shlex.split(rest))
    relations = _relations(config_path, args.relations) if any(s.per_relation for s in selected) else []

    commands = []
    for s in selected:
        base = [sys.executable, str(find_script(s.name)), "--config", str(config_path), *s.args]
        if s.stations:
            if args.network:
                base += ["--network", *args.network]
            if args.station:
                base += ["--station", *args.station]
        base += extra.get(s.name, [])
        if s.per_relation:
            commands += [(f"{s.name} ({r})", base + ["--vp-relation", r]) for r in relations]
        else:
            commands.append((s.name, base))

    print(f"Configuration: {config_path}")
    skipped = [s.name for s in steps if s.interactive and s not in selected]
    if skipped:
        print(f"Interactive steps not run (add --review): {', '.join(skipped)}")
    print("Steps:\n" + "\n".join(f"  {k + 1:2d}. {label}" for k, (label, _) in enumerate(commands)))
    if args.dry_run:
        for label, cmd in commands:
            print(f"\n[{label}]\n  " + " ".join(shlex.quote(c) for c in cmd))
        return 0

    results, t_all = [], time.time()
    for k, (label, cmd) in enumerate(commands, 1):
        print(f"\n{'=' * 78}\n[{k}/{len(commands)}] {label}\n  {' '.join(shlex.quote(c) for c in cmd)}\n{'=' * 78}",
              flush=True)
        t0 = time.time()
        code = subprocess.call(cmd, cwd=MAIN_DIR)
        results.append((label, code, time.time() - t0))
        if code != 0:
            print(f"\n*** {label} failed (exit code {code})", flush=True)
            if not args.keep_going:
                break
    print(f"\n{'=' * 78}\nSummary ({(time.time() - t_all) / 60:.1f} min)")
    for label, code, dt in results:
        print(f"  {'ok    ' if code == 0 else 'FAILED'} {label:<34s} {dt / 60:6.1f} min")
    not_run = [label for label, _ in commands[len(results):]]
    if not_run:
        print("  not run: " + ", ".join(not_run))
    return 0 if all(c == 0 for _, c, _ in results) and not not_run else 1
