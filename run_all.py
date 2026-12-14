"""Run the analyses in this archive and keep what each one printed.

Usage, from the archive root

    python run_all.py                  run every step
    python run_all.py --list           show the steps without running them
    python run_all.py --quick          leave out the steps marked slow
    python run_all.py NAME [NAME ...]  run only the named steps

Run the first three steps before downstream analyses when selecting steps
individually. Logs are written to results/logs/.
"""

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "results" / "logs"

# Each group is (title, steps). A step is
# (name, arguments passed to python, what the step needs, slow or not).
GROUPS = [
    ("Recipient diversity and conditional filtering estimates, read by many later steps", [
        ("run_recipient_L1_L2", ["-m", "scripts.run_recipient_L1_L2"], "", False),
        ("run_D_estimation", ["-m", "scripts.run_D_estimation"], "", False),
        ("per_animal_A_filter", ["-m", "scripts.per_animal_A_filter"], "", False),
    ]),
    ("Donor growth rates, infection rates and the growth-only model", [
        ("run_lambda_pipeline", ["-m", "scripts.run_lambda_pipeline"], "", False),
        ("plot_donor_estimates_by_animal", ["-m", "scripts.plot_donor_estimates_by_animal"], "", False),
        ("table1_G02", ["notebooks/table1_G02.py"], "", False),
        ("verify_G01", ["notebooks/verify_G01.py"], "", False),
        ("plot_no_free_virions_quantiles", ["-m", "scripts.plot_no_free_virions_quantiles"], "", False),
        ("verification_pgf", ["notebooks/verification_pgf.py"], "jitcdde", False),
        ("fig_survival_vs_lambda_closedform", ["notebooks/fig_survival_vs_lambda_closedform.py"], "", False),
        ("latent_cells", ["-m", "scripts.latent_cells"], "", False),
    ]),
    ("Recovery of the infection rate from two titer measurements", [
        ("titer_window_diagnostics", ["-m", "scripts.titer_window_diagnostics"], "", False),
        ("sim_check_A_recovery", ["-m", "scripts.sim_check_A_recovery"], "", False),
        ("sim_lineage_resolved_A", ["-m", "scripts.sim_lineage_resolved_A"], "", False),
        ("window_tradeoff", ["-m", "scripts.window_tradeoff"], "", False),
        ("sim_refilter_corrected_A", ["-m", "scripts.sim_refilter_corrected_A"], "", False),
    ]),
    ("Recipient observations and measurement checks", [
        ("per_animal_timelines", ["-m", "scripts.per_animal_timelines"], "", False),
        ("plaque_positive_days", ["-m", "scripts.plaque_positive_days"], "deposit", False),
        ("lane_confound", ["-m", "scripts.lane_confound"], "deposit", False),
        ("filter_covariates", ["-m", "scripts.filter_covariates"], "", False),
        ("infectious_vs_genome_diversity", ["-m", "scripts.infectious_vs_genome_diversity"], "deposit", False),
    ]),
    ("Growth-only predictive comparison and the effective-diversity approximation", [
        ("growth_only_predictive", ["-m", "scripts.growth_only_predictive"], "", False),
        ("sim_check_hill_estimator", ["-m", "scripts.sim_check_hill_estimator"], "", False),
        ("eq18_hill_limit", ["-m", "scripts.eq18_hill_limit"], "", False),
    ]),
    ("Sensitivity of the conditional filtering estimates", [
        ("multi_founder_predictive", ["-m", "scripts.multi_founder_predictive"], "", False),
        ("identifiability_ridge", ["-m", "scripts.identifiability_ridge"], "", True),
        ("clearance_predictive", ["-m", "scripts.clearance_predictive"], "", False),
        ("global_sensitivity", ["-m", "scripts.global_sensitivity"], "", True),
    ]),
    ("Kinetic changes at matched growth reductions", [
        ("fig_vaccination_sensitivity", ["notebooks/fig_vaccination_sensitivity.py"], "", False),
        ("plot_eq17", ["eq17_python_code/plot_eq17.py"], "", False),
        ("plot_eq17_reframed", ["eq17_python_code/plot_eq17_reframed.py"], "", False),
        ("compare_filter_and_time", ["eq17_python_code/compare_filter_and_time.py"], "", False),
    ]),
    ("Checks added before submission, see checks/README.md", [
        ("e1_donor_maximum", ["checks/e1_donor_maximum.py"], "", False),
        ("global_sensitivity_fine_grid", ["checks/global_sensitivity_fine_grid.py"], "", False),
        ("scenario_analysis", ["checks/scenario_analysis.py"], "", True),
    ]),
]
STEPS = [step for _, steps in GROUPS for step in steps]


def missing(need):
    """Return a short reason when a step cannot run here, else an empty string."""
    if need == "deposit":
        from src.utils.holmes_deposit import deposit_available
        return "" if deposit_available() else "the Holmes et al. deposit is not in data/"
    if need:
        return "" if importlib.util.find_spec(need) else f"the {need} package is not installed"
    return ""


def forms_of(place):
    """Spellings of a folder as programs print it, longest first."""
    native = str(place)
    bare = native[len(place.anchor):]          # the same folder without the drive
    forms = {native, place.as_posix()}
    if bare:
        forms |= {os.sep + bare, "/" + bare.replace(os.sep, "/")}
    return sorted(forms, key=len, reverse=True)


def portable(text):
    """Remove the places on this machine from printed text."""
    for form in forms_of(ROOT):
        text = text.replace(form + os.sep, "").replace(form + "/", "").replace(form, ".")
    for place, label in ((Path(tempfile.gettempdir()), "TEMP"), (Path.home(), "HOME")):
        for form in forms_of(place):
            text = text.replace(form, label)
    return text


def run(name, arguments):
    """Run one step, save its output, and return (ok, seconds, note)."""
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    start = time.perf_counter()
    done = subprocess.run([sys.executable, *arguments], cwd=ROOT, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    seconds = time.perf_counter() - start
    text = done.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
    header = "$ python " + " ".join(arguments) + "\n\n"
    (LOGS / f"{name}.log").write_text(header + portable(text), encoding="utf-8", newline="\n")
    ok = done.returncode == 0
    note = ""
    if not ok:
        note = f"see results/logs/{name}.log"
        if "FileNotFoundError" in text or "No such file" in text:
            note = "a file it reads is missing, run the earlier steps first, " + note
    return ok, seconds, note


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("names", nargs="*", help="steps to run, default all")
    parser.add_argument("--list", action="store_true", help="show the steps and stop")
    parser.add_argument("--quick", action="store_true", help="leave out the slow steps")
    args = parser.parse_args()

    known = [step[0] for step in STEPS]
    unknown = [name for name in args.names if name not in known]
    if unknown:
        parser.error("unknown step " + ", ".join(unknown) + ". Use --list to see the steps.")
    chosen = [step for step in STEPS if not args.names or step[0] in args.names]

    if args.list:
        for title, steps in GROUPS:
            shown = [step for step in steps if step in chosen]
            if shown:
                print(f"\n{title}")
            for name, arguments, need, slow in shown:
                notes = ", ".join(filter(None, [need and f"needs {need}", slow and "slow"]))
                print(f"  {name:<34} python {' '.join(arguments):<52} {notes}")
        return 0

    LOGS.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, arguments, need, slow in chosen:
        if args.quick and slow and not args.names:
            rows.append((name, "left out", 0.0, "slow step, --quick was given"))
            continue
        reason = missing(need)
        if reason:
            rows.append((name, "skipped", 0.0, reason))
            print(f"{name:<34} skipped, {reason}", flush=True)
            continue
        print(f"{name:<34} ", end="", flush=True)
        ok, seconds, note = run(name, arguments)
        rows.append((name, "ok" if ok else "FAILED", seconds, note))
        print(f"{'ok' if ok else 'FAILED':<8}{seconds:8.1f} s  {note}".rstrip(), flush=True)

    lines = [f"{name:<34} {state:<9}{seconds:8.1f} s  {note}".rstrip()
             for name, state, seconds, note in rows]
    total = sum(row[2] for row in rows)
    failed = [row[0] for row in rows if row[1] == "FAILED"]
    lines.append(f"{'total':<34} {'':<9}{total:8.1f} s")
    summary = "\n".join(lines) + "\n"
    if not args.names:
        (LOGS / "run_summary.txt").write_text(summary, encoding="utf-8", newline="\n")
    print("\n" + summary, end="")
    if failed:
        print("FAILED: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
