"""Step 2 of the plan: copy what version 3 was taught and tested with from the old folders and the drive into local/old/. No sound.

    uv run trials/copy_old_data.py

Run it again at any time: a file that is already there and the same is left alone, and one that differs is never overwritten.

Not copied: the old folder artifacts/elsewhere/. Four of its recordings are from Perlis-Kedah, and nobody knows whether dugongs live there. Version 3 did not
use that folder, and what else is in it is also in other_places.
"""
from hashlib import sha256
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parents[1]
OUT, OLD = HERE / "local" / "old", HERE.parent
TOOL, REVIEW, RATED = (OLD / "dugong_reviews" / n for n in ("20261212_signal_machine/artifacts/heard", "20261227_progress_review", "20261213_contour_identity/results"))
DRIVE = next((p for p in (Path(f"/media/spin/{m}") for m in ("anas2", "anas")) if (p / "data_res").is_dir()), Path("/media/spin/anas2"))
SITE, RUN = DRIVE / "data/marecet/Acoustics-Abel/Hydromoth - PAM/DRC - dugong", DRIVE / "data_res/dolphin/marecet/drc/dugong_calls_20261228_v3"
WORK = REVIEW / "artifacts"
# target: source, what it is
PARTS = {
    "april": (TOOL / "april_b", "April, heard by the ear in weights/. table.pkl: every line with its measurements and the mark it lies in. Teaches dugong calls"),
    "june": (TOOL / "april_b_on_june", "June, heard by the same ear. Only for the exam, never for teaching"),
    "other_places": (WORK / "more", "138 recordings without dugongs from 18 places and trips, PLACE__RECORDING.npz as the tool keeps them. Teach what is not a dugong"),
    "added": (WORK / "added", "calls added to recordings, and scrambled sound, for the checks in the gate"),
    "selftest": (WORK / "selftest", "June's calls added to June's own recordings. The report compares with it, so weights/compared.json of a new model needs it"),
    "beside": (WORK / "beside", "what sounds beside each line of april and june, in the same order as their table.pkl"),
    "scores/april_held_out.npy": (WORK / "held_april_b.npy", "score of each April line by a version 1 model that never saw its date"),
    "scores/april_predictions.npz": (RATED / "rank/april_b/predictions.npz", "chirp or trill for each April line"),
    "marks/april.json": (OLD / "dugong_contour_verifier_20261203/artifacts/annotations.json", "the owner's marks of April, cleaned"),
    "marks/april_recordings.json": (OLD / "dugong_contour_verifier_20261203/artifacts/inventory.json", "April's recordings and their groups of dates A to D"),
    "ratings/april_answers.json": (OLD / "dugong_reviews/20261226_owner_audit/inputs/owner-20261218.json", "the owner's ratings of April sounds by number"),
    "ratings/april_key.json": (RATED / "audit_route/private/key.json", "which sound each number is"),
    "ratings/april_frame.tsv.gz": (RATED / "audit_route/private/frame.tsv.gz", "how likely each sound was to be drawn"),
    "ratings/june_answers.txt": (REVIEW / "vetting/june_reel.Table.1.selections_ABEL.txt", "the owner's 59 answers for June. They cannot be made again"),
    "ratings/june_asked.txt": (REVIEW / "vetting/june_reel.Table.1.selections.txt", "the table he was given"),
    "ratings/june_key.json": (REVIEW / "vetting/key_open_only_after_listening.json", "which sound each row is"),
    **{f"marks/{p.parent.name}_{p.name}": (p, "the owner's Raven table of this deployment") for p in sorted(SITE.glob("D1_*/*.selections.txt"))},
    **{f"tool/{d}": (RUN / d / "heard", "what the tool itself heard there, as `marine-sound run` keeps it") for d in ("D1_080426", "D1_120426", "D1_180626")},
}


def same(a, b):
    return a.stat().st_size == b.stat().st_size and sha256(a.read_bytes()).digest() == sha256(b.read_bytes()).digest()


def main():
    bad, lines = 0, ["# What is in this folder", "", "Copies made by `trials/copy_old_data.py`. Private, so git ignores them. The originals are in the old folders.", "", "| Here | What it is | From | Files | MB |", "|---|---|---|---:|---:|"]
    for name, (source, what) in PARTS.items():
        files = [(source, OUT / name)] if source.is_file() else [(p, OUT / name / p.relative_to(source)) for p in sorted(source.rglob("*")) if p.is_file() and ".tmp" not in p.name]
        if any("perlis" in str(a).lower() for a, _ in files):
            sys.exit(f"{name}: recordings from Perlis-Kedah must not get into the training data")
        if not files:
            bad += 1
            print(f"MISSING  {name}: {source}")
            continue
        for a, b in files:
            if not b.exists():
                b.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(a, b)
            if not same(a, b):
                bad += 1
                print(f"DIFFERS, left alone  {b}")
        size = sum(b.stat().st_size for _, b in files) / 2 ** 20
        lines.append(f"| `{name}` | {what} | `{source}` | {len(files)} | {size:.2f} |")
        print(f"{name}: {len(files)} files, {size:.2f} MB")
    (OUT / "WHAT.md").write_text("\n".join(lines) + "\n")
    return bad


if __name__ == "__main__":
    sys.exit(main() and "not everything could be copied, see above")
