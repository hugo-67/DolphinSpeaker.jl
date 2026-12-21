"""Raven tables for a person to vet one recording: the strongest detections first, the rest as an optional second table.

    python review_table.py D1_120426/20260414_050000.flac 59

Rows are in time order. Scores are kept in a separate file so they do not sway the reviewer.
"""
import csv
import sys

import numpy as np

import data
import name as N
import score as S
import table as T

HEAD = ["Selection", "View", "Channel", "Begin Time (s)", "End Time (s)", "Low Freq (Hz)", "High Freq (Hz)", "Begin File",
        "Suggested Type", "Verdict", "Notes"]


def main(rec, first, folder="heard/june_b2", rate=28):
    t = N.settled(T.load(folder))
    s = np.load(T.ART / folder / "named_by_sound_and_company.npy")
    cut = np.sort(s)[::-1][int(rate * S.HOURS) - 1]
    ids = [i for i in np.argsort(-s) if t["rec"][i] == rec and s[i] >= cut]
    _, trill = N.score(N.learn(T.load(folder)), t)
    kind = {i: trill[i] for i in ids}
    out = data.HERE / "results" / "review"
    out.mkdir(parents=True, exist_ok=True)
    stem = rec.split("/")[-1].split(".")[0]
    key = []
    for part, some in (("strongest", ids[:first]), ("optional", ids[first:])):
        with (out / f"{stem}.{part}.Table.1.selections.txt").open("w", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(HEAD)
            for n, i in enumerate(sorted(some, key=lambda i: t["ev"][i]["start"]), 1):
                e = t["ev"][i]
                w.writerow([n, "Spectrogram 1", 1, f"{max(0, e['start'] - 0.01):.4f}", f"{e['end'] + 0.01:.4f}", f"{e['low'] - 150:.0f}",
                            f"{e['high'] + 150:.0f}", rec.split("/")[-1], "trill" if kind[i] else "chirp", "", ""])
                key.append([part, n, f"{s[i]:.3f}"])
        print(part, len(some))
    with (out / f"{stem}.scores.tsv").open("w", newline="") as f:
        csv.writer(f, delimiter="\t", lineterminator="\n").writerows([["table", "Selection", "score"], *key])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
