"""Independent readback using the original CSV sampling frame and the two text answer lists."""

from collections import Counter
import csv
import gzip
import hashlib
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = HERE / "results/audit_route"


def read(p):
    return json.loads(p.read_text())


def check():
    comparison = A / "comparison"
    metrics = read(comparison / "combined.json")
    with (comparison / "panels.tsv").open() as f:
        table = list(csv.DictReader(f, delimiter="\t"))
    html = (comparison / "index.html").read_text()
    js = html.split('id="payload">', 1)[1].split("</script>", 1)[0]
    graph = json.loads(js)
    assert graph["metrics"] == metrics
    ratings = []
    for filename in ("reading.txt", "muse/reading.txt"):
        selected = {}
        for line in (A / filename).read_text().splitlines():
            idx, *words = line.split()
            for j, v in enumerate("".join(words), int(idx)):
                assert j not in selected and v in "CPOHNU"
                selected[j] = v
        assert sorted(selected) == list(range(1009))
        ratings.append(selected)
    raw = read(A / "private/key.json")
    with gzip.open(A / "private/frame.tsv.gz", "rt") as f:
        population = list(csv.DictReader(f, delimiter="\t"))
    samples = {r["number"] for r in raw if r["source"] == "sample"}
    assert len(raw) == 1040 and len(table) == len(graph["rows"]) == 1009
    for n, row in enumerate(table):
        el = graph["rows"][n]
        assert n == el["id"] == int(row["Panel"])
        assert int(row["Cell"]) == el["cell"] == n % 25 + 1
        assert row["Sheet"] == el["sheet"] == f"{n // 25 * 25:04}.jpg"
        assert (n in samples) == (el["role"] == "sample")
        assert (A / "sheets" / row["Sheet"]).is_file()
        for k, q in enumerate(["Codex", "Muse"]):
            assert ratings[k][n] == el[q.lower()]
            assert row[q] == graph["codes"][ratings[k][n]]
    count = 0
    for name, values in metrics["paired"].items():
        sample = {r["uid"]: r["number"] for r in raw if r["source"] == "sample" and r["name"] == name}
        assert len(sample) == 200
        for arm, dropped in (("switch", "lost"), ("context", "new")):
            items = [q for q in population if q["name"] == name and q["side"] != dropped]
            assert len(items) == values[arm + "_n"]
            expected = Counter()
            # Recount from the finite population sizes, without using recorded pi or the weighting code.
            for s, n in Counter(q["stratum"] for q in items).items():
                ids = [sample[q["uid"]] for q in items if q["stratum"] == s and q["uid"] in sample]
                assert ids
                for i in ids:
                    a, b = [r[i] for r in ratings]
                    c, d = (a == "C"), (b == "C")
                    for method, y in {
                        "codex": c,
                        "muse": d,
                        "mean": (c + d) * 0.5,
                        "both": c and d,
                        "either": c or d,
                        "exact": a == b,
                        "one_clear": c != d,
                        "both_clear_or_possible": a in "CP" and b in "CP",
                    }.items():
                        expected[method] += y * n / len(ids)
            for k, result in values["tests"].items():
                assert isclose(result[arm], expected[k] / len(items), abs_tol=1.0e-12)
                count += 1
    with (comparison / "disagreements.tsv").open() as f:
        flagged = list(csv.DictReader(f, delimiter="\t"))
    assert {int(r["Panel"]) for r in flagged} == {n for n in samples if ratings[0][n] != ratings[1][n]}
    return dict(
        panels=len(table),
        real=len(samples),
        real_disagreements=len(flagged),
        memberships=len(raw),
        proportions_recounted=count,
        hashes={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(comparison.iterdir())
            if p.is_file()
        },
    )


if __name__ == "__main__":
    print(check())
