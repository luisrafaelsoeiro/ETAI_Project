"""Build named Kaggle submission files from configs/kaggle/*.yaml, through main.py.

    python make_submissions.py                          # every candidate in configs/kaggle/
    python make_submissions.py configs/kaggle/rf_thr0438_base.yaml
    python make_submissions.py --versions-only         # no fitting: version names for new log rows

Each candidate file overrides config.yaml with a model, its parameters and a frozen threshold:

    name: rf_thr0438_base           # <model>[_<params>]_thr<threshold>_<features>
    model: {type: random_forest, params: {}}
    threshold: 0.43833              # chosen on development OOF rows, never on the public score
    features: base                  # label only: the feature set in config.yaml

Two runs of main.run_task per candidate (tuning off, so the parameters are exactly these):
  1. validation: recent-OOF threshold policy, so each outer fold's threshold is chosen without
     that fold -> honest temporal-CV F1 (the number to compare candidates on);
  2. submission: the frozen threshold, the locked test scored once, refit on all labelled rows,
     predictions for test.csv.
The test.csv predictions are copied to submissions/<name>_<YYYYMMDD>.csv and one row is added to
submissions/submissions_log.csv. The same file is also copied to
submissions/kaggle_upload/<team>_VersionNN.csv, the name the competition rules require (NN continues
from the highest version in the log, or starts at --first-version); the log maps the two names.
Fill in public_score and final there by hand after submitting. Only one submission is final.
"""
import argparse
import re
import shutil
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from main import load_config, run_task

LOG_COLUMNS = ["file", "kaggle_file", "version", "date", "model", "params", "threshold", "features",
               "cv_f1_nested", "cv_f1_nested_std",
               "cv_f1_at_threshold", "always_returns_f1_cv", "locked_test_f1", "always_returns_f1_locked",
               "share_predicted_returners", "public_score", "final", "run"]


def candidate_config(base: dict, spec: dict, stage: str, out: Path) -> dict:
    config = deepcopy(base)
    task = config["classification"]
    task["model"] = deepcopy(spec["model"])
    task["tuning"]["enabled"] = False
    task["explainability"]["enabled"] = False
    config.setdefault("explain", {})["enabled"] = False      # main's SHAP/LIME step: not needed for a submission
    config["output"] = {"results_dir": str(out / "results"), "scoreboard": str(out / "results" / "runs.csv"),
                        "predictions_dir": str(out / "predictions"), "models_dir": str(out / "models")}
    if stage == "validation":
        task["threshold_policy"]["mode"] = "recent_oof"
        config["test_set"].update(evaluate=False, refit_on_all_rows=False)
    else:
        task["threshold_policy"]["mode"] = "fixed"
        task["threshold"] = float(spec["threshold"])
        config["test_set"].update(evaluate=True, refit_on_all_rows=True)
    return config


def locked_test_scores(report: str) -> tuple:
    """F1 of the model and of 'always returns' from the historical-holdout confusion matrix in the report."""
    holdout = report[report.index("Historical temporal holdout"):]     # the OOF report above has the same table
    m = re.search(r"true 0 \(no repurchase\)\s+(\d+)\s+(\d+)\s+true 1 \(repurchase\)\s+(\d+)\s+(\d+)", holdout)
    tn, fp, fn, tp = map(int, m.groups())
    return 2 * tp / (2 * tp + fp + fn), 2 * (tp + fn) / (2 * (tp + fn) + tn + fp)


def build(path: Path, base: dict, submissions: Path, work: Path) -> dict:
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    name, kind = spec["name"], spec["model"]["type"]
    day = datetime.now().strftime("%Y%m%d")
    out = work / name
    runs = {}
    for stage in ("validation", "submission"):
        runs[stage] = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_task(candidate_config(base, spec, stage, out), "classification", runs[stage])
    board = pd.read_csv(out / "results" / "runs.csv", dtype={"run": str}).set_index("run")
    nested, fixed = board.loc[runs["validation"]], board.loc[runs["submission"]]
    report = next((out / "results").glob(f"classification_*_{runs['submission']}.txt")).read_text(encoding="utf-8")
    locked, locked_floor = locked_test_scores(report)
    target = base["classification"]["target"]
    source = out / "predictions" / f"submission_{kind}_{runs['submission']}.csv"
    file = submissions / f"{name}_{day}.csv"
    shutil.copy2(source, file)
    predictions = pd.read_csv(file)
    return {"file": file.name, "date": day, "model": kind, "params": str(spec["model"].get("params") or {}),
            "threshold": float(spec["threshold"]), "features": spec.get("features", "base"),
            "cv_f1_nested": round(nested["mean"], 4), "cv_f1_nested_std": round(nested["std"], 4),
            "cv_f1_at_threshold": round(fixed["mean"], 4), "always_returns_f1_cv": round(fixed["floor"], 4),
            "locked_test_f1": round(locked, 4), "always_returns_f1_locked": round(locked_floor, 4),
            "share_predicted_returners": round(predictions[target].mean(), 4),
            "kaggle_file": None, "version": None, "public_score": None, "final": None, "run": runs["submission"]}


def assign_versions(log: pd.DataFrame, team: str, first: int, submissions: Path) -> pd.DataFrame:
    """Give every log row without a version the next <team>_VersionNN.csv name, in log order, and copy it."""
    log = log.copy()
    log["kaggle_file"] = log["kaggle_file"].astype(object)
    upload = submissions / "kaggle_upload"
    upload.mkdir(parents=True, exist_ok=True)
    used = pd.to_numeric(log["version"], errors="coerce")
    following = int(used.max()) + 1 if used.notna().any() else first
    for i in log.index[used.isna()]:
        log.loc[i, "version"] = following
        log.loc[i, "kaggle_file"] = f"{team}_Version{following:02d}.csv"
        shutil.copy2(submissions / log.loc[i, "file"], upload / log.loc[i, "kaggle_file"])
        following += 1
    log["version"] = log["version"].astype("Int64")
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidates", nargs="*", type=Path)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--submissions-dir", type=Path, default=Path("submissions"))
    parser.add_argument("--work-dir", type=Path, default=Path("results") / "kaggle")
    parser.add_argument("--team", default="ATI_Group_07", help="Kaggle team name used in <team>_VersionNN.csv")
    parser.add_argument("--first-version", type=int, default=1, help="version number when the log has none")
    parser.add_argument("--versions-only", action="store_true",
                        help="fit nothing: only give versioned upload names to log rows that have none")
    args = parser.parse_args()
    args.submissions_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.submissions_dir / "submissions_log.csv"

    def read_log():
        log = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(columns=LOG_COLUMNS)
        return log.reindex(columns=LOG_COLUMNS)

    if args.versions_only:
        assign_versions(read_log(), args.team, args.first_version, args.submissions_dir).to_csv(log_path, index=False)
        return
    base = load_config(args.config)
    candidates = args.candidates or sorted(Path("configs/kaggle").glob("*.yaml"))
    for path in candidates:
        row = build(path, base, args.submissions_dir, args.work_dir)
        log = read_log()
        # a rebuilt file keeps its old version only if its predictions are unchanged
        old = log[log["file"] == row["file"]]
        log = pd.concat([log[log["file"] != row["file"]], pd.DataFrame([row])], ignore_index=True)
        if len(old) and pd.notna(old["version"].iloc[0]):
            previous = args.submissions_dir / "kaggle_upload" / old["kaggle_file"].iloc[0]
            if previous.exists() and previous.read_bytes() == (args.submissions_dir / row["file"]).read_bytes():
                kept = ["version", "kaggle_file", "public_score", "final"]
                log.loc[log.index[-1], kept] = old[kept].iloc[0].to_numpy()
        log = assign_versions(log, args.team, args.first_version, args.submissions_dir)
        log[LOG_COLUMNS].to_csv(log_path, index=False)
        row = log.iloc[-1]
        print(f"\n{row['file']} -> {row['kaggle_file']}: nested CV F1 {row['cv_f1_nested']} "
              f"(always returns {row['always_returns_f1_cv']}), {row['share_predicted_returners']:.1%} predicted returners")


if __name__ == "__main__":
    main()
