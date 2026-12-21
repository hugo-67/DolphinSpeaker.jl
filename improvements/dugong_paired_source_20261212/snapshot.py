"""Save portable checkpoints and compact evidence separately from mutable run files."""
from shutil import copyfile
import json

from parent_audit import ART, HERE, digest, read


DEST = HERE / "evidence"


def copy_checked(relative, expected):
    source = ART / relative
    if digest(source) != expected:
        raise ValueError(f"Unexpected source digest for {relative}")
    target = DEST / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, target)
    assert digest(target) == expected


def main():
    audit = read(ART / "audit.json")
    files = audit["files_sha256"]
    for group, arms in audit["weights_sha256"].items():
        for arm, expected in arms.items():
            copy_checked(f"fit/{group}/{arm}.pt", expected)
        for name in ("recipe.json", "finished.json"):
            relative = f"fit/{group}/{name}"
            copy_checked(relative, files[relative])
    freeze = read(ART / "evaluation/calibration/FREEZE.json")
    for group, expected in freeze.items():
        copy_checked(f"evaluation/calibration/{group}.json", expected)
    for relative in ("evaluation/calibration/FREEZE.json", "banks/inputs.json",
                     "verification/fit_lineage.json", "verification/receipt.json",
                     "parent_review/encounter_replay.json", "parent_review/context_bound.json",
                     "parent_review/independent_recount.json", "parent_review/export_verification.json",
                     "worker_handoff/audit.json"):
        copy_checked(relative, files[relative])
    copyfile(ART / "audit.json", DEST / "audit.json")

    # Preserve pooled metrics for every arm, profile and matching criterion.
    results = ART / "evaluation/results.json"
    assert digest(results) == files["evaluation/results.json"]
    data = read(results)
    data.pop("sources")
    for method in data["methods"].values():
        for profile in method["profiles"].values():
            if profile is None:  # A recall target was infeasible on calibration.
                continue
            for row in profile.values():
                row.pop("by_date", None)
                row.pop("by_file", None)
                row.pop("strata", None)
    data["source_sha256"] = files["evaluation/results.json"]
    (DEST / "pooled_results.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
