"""Run a clean benchmark from the committed cohort and raw chips, without deleting any run."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]


def check_inputs(metadata, raw):
    with (metadata / "event_attributes.csv").open(encoding="utf-8") as f:
        events = [r for r in csv.DictReader(f) if r["incid_type"] == "Wildfire"]
    pairs = {(r["event_id"], r["image_id"]) for r in events}
    if (len(events) != 576 or len({e for e, _ in pairs}) != 576
            or len({i for _, i in pairs}) != 576):
        raise ValueError("Expected 576 distinct wildfire events and images")
    expected = {(e, i, str(fold)) for e, i in pairs for fold in range(1, 6)}
    test_sets = []
    for variant, fold in [("", "fold"), ("_inner", "outer_fold")]:
        path = metadata / "splits" / f"split_k5_event{variant}_seed42.csv"
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        keys = {(r["event_id"], r["image_id"], r[fold]) for r in rows}
        tests = {(r["event_id"], r[fold]) for r in rows if r["role"] == "test"}
        roles = {"train", "val", "test"} if variant else {"train", "test"}
        if (len(rows) != len(expected) or keys != expected
                or len(tests) != 576 or len({e for e, _ in tests}) != 576
                or any({r["role"] for r in rows if r[fold] == str(i)} != roles
                       for i in range(1, 6))):
            raise ValueError(f"Invalid event assignments: {path.name}")
        test_sets.append(tests)
    if test_sets[0] != test_sets[1]:
        raise ValueError("Inner split changes the held-out events")
    files = [raw / r["split"] / (r["image_id"] + suffix)
             for r in events for suffix in ("_merged.tif", ".mask.tif")]
    missing = [p for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} inputs missing, first: {missing[0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Unused output name under results/layout-v2/")
    parser.add_argument("--check-only", action="store_true", help="Validate files without fitting models")
    args = parser.parse_args()
    os.environ["PRITHVI_WF_RUN"] = args.run
    sys.path.insert(0, str(REPO))
    from src.data.paths import HLS_BURN_SCARS_DIR, METADATA_ROOT, RUN_ROOT

    if Path(RUN_ROOT).exists():
        raise FileExistsError(f"Choose a fresh run name. Existing directory: {RUN_ROOT}")
    check_inputs(Path(METADATA_ROOT), Path(HLS_BURN_SCARS_DIR))
    if args.check_only:
        print("Verified cohort, fold assignments and input file presence.")
        return

    def run(*argv):
        print("Running", *argv, flush=True)
        subprocess.run([sys.executable, *argv], cwd=REPO, check=True)

    Path(RUN_ROOT).mkdir(parents=True, exist_ok=False)
    run("-m", "pytest", "tests", "-q")
    for stage in ("verify", "smoke", "extract", "sanity"):
        run("scripts/m4a_prithvi_feasibility.py", stage)
    run("scripts/m2_spectral_baseline.py", "--protocol", "event")
    for stage in ("m4b_linear_probe", "m5a_pointwise_mlp", "m5b_spatial_decoder",
                  "m5_spectral_cnn_control", "m5_compare"):
        run(f"scripts/{stage}.py")
    run("-m", "pytest", "tests", "-q")
    run("scripts/m6_make_figures.py")
    print("Completed. Review before quoting:", RUN_ROOT)


if __name__ == "__main__":
    main()
