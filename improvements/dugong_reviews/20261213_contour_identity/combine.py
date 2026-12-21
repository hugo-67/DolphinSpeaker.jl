"""Combine the two locked readers of the exploratory switch audit, with no majority tie-break."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
AUD = OUT / "audit_route"
DEST = AUD / "comparison"
WAVES = HERE / "artifacts/audit_route/waves"
PLAYBACK_RATE = 48_000
CODES = dict(C="Clear", P="Possible", O="Other tonal", H="Speech / handling", N="No call", U="Unresolved")
QUAL = {"sample": "Sample", "marked": "Marked control", "scrambled": "Scrambled control"}
SIDES = {"new": "Switch only", "lost": "Context only", "shared": "Both lists"}
NAMES = {
    "june_b2_short": "Main · 1,233",
    "april_b_short": "Repeat · 1,233",
    "june_b2_broad": "Main · 28/h",
    "april_b_broad": "Repeat · 28/h",
}
FROZEN = {
    "codex": "ec5b2e161cde8210a81351de401696340439cce74d21617bd5b9dd82057673f7",
    "muse": "8412aac73e1b3d2def58a34ad64e77ee6ff68b0c70bcab1c73a9329d1a308baf",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def save(p, record):
    p.write_text(json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n")


def parse(path, name):
    assert digest(path) == FROZEN[name], f"Reader file changed: {name}"
    result = []
    lines = path.read_text().splitlines()
    assert len(lines) == 41
    for i, line in enumerate(lines):
        start, *groups = line.split()
        assert int(start) == len(result) == 25 * i
        assert list(map(len, groups)) == ([5, 4] if i == 40 else [5] * 5)
        result += list("".join(groups))
    assert len(result) == 1009 and set(result) <= set(CODES)
    return np.array(result)


def frozen_inputs():
    a = parse(AUD / "reading.txt", "codex")
    b = parse(AUD / "muse/reading.txt", "muse")
    j = read(AUD / "judgments.json")
    assert [j["answers"][str(i)] for i in range(len(a))] == a.tolist()
    assert j["raw"] == FROZEN["codex"] and j["sheets"] == digest(AUD / "sheets.json")
    draw, sheets = read(AUD / "draw.json"), read(AUD / "sheets.json")
    assert sheets["draw"] == digest(AUD / "draw.json")
    assert draw["freeze"] == digest(AUD / "freeze.json")
    assert draw["unique_panels"] == len(a)
    assert len(sheets["images"]) == 41
    for path, h in sheets["images"].items():
        assert digest(AUD / path) == h
        copy = HERE / "artifacts/blind_muse" / path
        if copy.exists():
            assert digest(copy) == h
    private = AUD / "private"
    for k, p in (("panels", "panels.json"), ("frame", "frame.tsv.gz"), ("key", "key.json")):
        assert draw[k] == digest(private / p)
    frozen = read(AUD / "freeze.json")
    for p, h in frozen["sources"].items():
        assert digest(HERE / p) == h
    assert frozen["members"] == digest(AUD / "members.npz")
    labels = dict(
        reader="Muse Ember 1.1 Free",
        agent="dugong_route_co0",
        model_as_reported="openrouter/meta/muse-ember-1.1:free",
        method=digest(AUD / "muse/METHOD.md"),
        raw=FROZEN["muse"],
        sheets=j["sheets"],
        codes=j["codes"],
        answers={str(i): v for i, v in enumerate(b)},
    )
    dst = AUD / "muse/judgments.json"
    if dst.exists():
        assert read(dst) == labels
    else:
        save(dst, labels)
    with gzip.open(private / "frame.tsv.gz", "rt") as f:
        frame = list(csv.DictReader(f, delimiter="\t"))
    return a, b, read(private / "key.json"), read(private / "panels.json"), frame, frozen


def agreement(a, b):
    def measure(x, y):
        n = len(x)
        seen = int((x == y).sum())
        f, g = Counter(x), Counter(y)
        expected = sum(v * g[k] for k, v in f.items()) / (n * n)
        return dict(
            n=seen,
            rate=seen / n,
            expected=expected,
            kappa=(seen / n - expected) / (1 - expected) if expected < 1 else None,
        )

    assert len(a) == len(b) > 0
    return dict(
        panels=len(a),
        codex=dict(Counter(a)),
        muse=dict(Counter(b)),
        exact=measure(a, b),
        clear_binary=measure(a == "C", b == "C"),
        both_clear=int(((a == "C") & (b == "C")).sum()),
        either_clear=int(((a == "C") | (b == "C")).sum()),
        one_clear=int(((a == "C") ^ (b == "C")).sum()),
        clear_possible=int((((a == "C") & (b == "P")) | ((b == "C") & (a == "P"))).sum()),
        matrix={x: {y: int(((a == x) & (b == y)).sum()) for y in CODES} for x in CODES},
    )


def ci(v):
    assert np.isfinite(v).all()
    return np.quantile(v, [0.05, 0.95]).tolist()


def estimates(a, b, items, spec, seed, inventory):
    """Estimate visible morphology at the original thresholds. Resample whole recordings together."""
    block = np.array([r["number"] for r in items])
    side = np.array([r["side"] for r in items])
    w = np.array([1 / r["pi"] for r in items])
    files = sorted(inventory)
    run = np.random.default_rng(seed).multinomial(len(files), np.full(len(files), 1 / len(files)), size=5000)
    mult = run[:, np.searchsorted(files, [r["recording"] for r in items])]
    yes, no = a[block] == "C", b[block] == "C"
    values = dict(
        codex=yes,
        muse=no,
        both=yes & no,
        either=yes | no,
        mean=0.5 * yes + 0.5 * no,
        both_clear_or_possible=np.isin(a[block], ["C", "P"]) & np.isin(b[block], ["C", "P"]),
        exact=a[block] == b[block],
        one_clear=yes ^ no,
    )
    pop = {}
    for key, exclude, delta in (("switch", "lost", "added"), ("context", "new", "removed")):
        ww = w * (side != exclude)
        size = spec["shared"] + spec[delta]
        assert np.isclose(ww.sum(), size)
        boots = mult * ww
        pop[key] = (ww / size, boots / boots.sum(1, keepdims=True))
    out = {}
    for name, y in values.items():
        sw, sc = pop["switch"]
        cw, cc = pop["context"]
        point = float((sw - cw) @ y)
        interval = ci((sc - cc) @ y)
        out[name] = dict(
            switch=float(sw @ y),
            context=float(cw @ y),
            change=point,
            change_90=interval,
            switch_90=ci(sc @ y),
            context_90=ci(cc @ y),
            passes_margin=interval[0] > -0.05,
        )
    by = {}
    for s in SIDES:
        ix = side == s
        use = w[ix] / w[ix].sum()
        by[s] = dict(
            observed=int(ix.sum()),
            population=int(round(w[ix].sum())),
            rates={k: float(use @ q[ix]) for k, q in values.items()},
            codex={k: float(use @ (a[block[ix]] == k)) for k in CODES},
            muse={k: float(use @ (b[block[ix]] == k)) for k in CODES},
        )
    return dict(
        switch_n=spec["added"] + spec["shared"],
        context_n=spec["removed"] + spec["shared"],
        tests=out,
        composition=by,
        agreement=agreement(a[block], b[block]),
    )


def human_bout():
    """A later human review of a single April recording, excluded from model and draw."""
    file = HERE.parent / "20261212_signal_machine/results/review/20260414_050000.Table.1.selections(abel).txt"
    if not file.exists():
        return {}, None
    selected = {}
    with file.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            k = (round(float(r["Begin Time (s)"]), 4), round(float(r["End Time (s)"]), 4))
            assert k not in selected
            selected[k] = r["Notes"].strip()
    assert len(selected) == 119 and sum(v == "?" for v in selected.values()) == 5
    return selected, digest(file)


def catalog(a, b, rows, panels):
    keys = defaultdict(list)
    for r in rows:
        keys[r["number"]].append(r)
    human, h = human_bout()
    result = []
    for i, p in enumerate(panels):
        assert i == p["number"] and len({r["source"] for r in keys[i]}) == 1
        assert len({r["token"] for r in keys[i]}) == 1
        category = keys[i][0]["source"]
        assert (p["tag"] == "scrambled") == (category == "scrambled")
        aa, bb = a[i], b[i]
        source = p["recording"]
        active = any(r.get("side") in ("lost", "new") for r in keys[i])
        votes = int(aa == "C") + int(bb == "C")
        status = (
            "Both clear"
            if votes == 2
            else "Split on clear"
            if votes == 1
            else "Same label"
            if aa == bb
            else "Other disagreement"
        )
        uses = [
            {
                "arm": v["name"],
                "side": v.get("side", "control"),
                "pi": v.get("pi"),
                "near": v.get("proximity"),
                "uid": v.get("uid"),
            }
            for v in keys[i]
        ]
        note = None
        if (
            category != "scrambled"
            and source.endswith("20260414_050000.flac")
            and all(v["name"].startswith("june_b2") for v in keys[i])
        ):
            t = (round(max(p["start"] - 0.01, 0), 4), round(p["end"] + 0.01, 4))
            note = human.get(t)
        result.append(
            dict(
                id=i,
                codex=aa,
                muse=bb,
                votes=votes,
                agreement=aa == bb,
                status=status,
                role=category,
                changed=active,
                uses=uses,
                source=source,
                begin=p["start"],
                end=p["end"],
                hz=round(p["freq"]),
                human=note,
                sheet=f"{i // 25 * 25:04}.jpg",
                cell=i % 25 + 1,
            )
        )
    assert len(result) == len(a) and len(keys) == len(a)
    confirmed = [r for r in result if r["human"] and r["human"] != "?"]
    return result, dict(
        file_sha256=h,
        exact_time_joins=sum(r["human"] is not None for r in result),
        confirmed=len(confirmed),
        codes={k: dict(Counter(r[k] for r in confirmed)) for k in ("codex", "muse")},
    )


def compare():
    a, b, keys, panels, frame, lock = frozen_inputs()
    assert len(keys) == 1040 and set(lock["comparisons"]) == set(NAMES)
    entries, human = catalog(a, b, keys, panels)
    inv = read(OUT / "manifest.json")["recordings"]
    files = [k for k, v in inv.items() if v.get("group") in {"A", "B", "C", "D"}]
    assert len(files) == 150
    grouped = {}
    source = read(AUD / "estimates.json")
    with np.load(AUD / "members.npz") as members:
        for j, name in enumerate(sorted(NAMES)):
            spec = lock["comparisons"][name]
            active = [r for r in keys if r["name"] == name]
            selected = [r for r in active if r["source"] == "sample"]
            assert len(active) == len({v["number"] for v in active}) == 260 and len(selected) == 200
            population = [r for r in frame if r["name"] == name]
            assert {r["uid"] for r in population if int(r["selected"])} == {r["uid"] for r in selected}
            for label, omit in [("candidate", "lost"), ("incumbent", "new")]:
                assert set(members[name + "_" + label]) == {r["uid"] for r in population if r["side"] != omit}
            value = estimates(a, b, selected, spec, 940741 + 2000 + j, files)
            for arm, base in (("switch", "candidate"), ("context", "incumbent")):
                original = source["results"][name][base]["frac"]["clear"]
                assert np.isclose(value["tests"]["codex"][arm], original)
            np.testing.assert_allclose(
                value["tests"]["codex"]["change_90"],
                source["results"][name]["paired"]["clear"]["recording_90"],
                atol=1.0e-12,
            )
            value["controls"] = {}
            for tag, count in (("marked", 25), ("scrambled", 35)):
                ids = [v["number"] for v in active if v["source"] == tag]
                assert len(ids) == count
                value["controls"][tag] = agreement(a[ids], b[ids])
            grouped[name] = value
    slices = {"all": np.arange(len(a)), "last_11": np.arange(750, len(a))}
    slices.update({k: np.array([r["id"] for r in entries if r["role"] == k]) for k in QUAL})
    summary = dict(
        distinct={k: agreement(a[v], b[v]) for k, v in slices.items()},
        paired=grouped,
        inputs={
            "codex": digest(AUD / "judgments.json"),
            "muse": digest(AUD / "muse/judgments.json"),
            "sheets": digest(AUD / "sheets.json"),
            "draw": digest(AUD / "draw.json"),
        },
        memberships=len(keys),
        human_overlap=human,
    )
    return entries, summary


def write_playback(path, samples):
    peak = np.max(np.abs(samples))
    rms = np.sqrt(np.mean(samples ** 2))
    gain = min(1.0, 0.5 / peak, 0.04 / rms) if peak else 1.0
    pcm = np.rint(samples * (gain * 32767)).astype("<i2")
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
        try:
            with wave.open(temp, "wb") as clip:
                clip.setparams((1, 2, PLAYBACK_RATE, 0, "NONE", "not compressed"))
                clip.writeframes(pcm.tobytes())
            temp.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def export_audio(panel_ids, wave_dir, output_dir, panel_hash):
    """Write centered and full cached waves and return the available panel IDs."""
    centered_dir = output_dir / "centered"
    centered_dir.mkdir(exist_ok=True, parents=True)
    available = []
    for panel_id in panel_ids:
        stem = f"{panel_id:04d}"
        source = wave_dir / f"{stem}.npz"
        if not source.is_file():
            continue
        with np.load(source, allow_pickle=False) as cache:
            if cache["draw"].item() != panel_hash:
                raise ValueError(f"Wrong panel manifest in {source}")
            samples = cache["wave"].astype(np.float64)
            half = float(cache["half"].item())
        if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
            raise ValueError(f"Invalid mono waveform in {source}")
        # The cache adds one second on each side of the close-up window.
        centered = samples[PLAYBACK_RATE:-PLAYBACK_RATE]
        if not centered.size or not np.isclose(centered.size, 2 * half * PLAYBACK_RATE, rtol=0, atol=1.01):
            raise ValueError(f"Invalid centered window in {source}")
        write_playback(centered_dir / f"{stem}.wav", centered)
        write_playback(output_dir / f"{stem}.wav", samples)
        available.append(panel_id)
    return available


def export(entries, summary, *, audio=True, wave_dir=WAVES):
    DEST.mkdir(exist_ok=True, parents=True)
    if audio:
        panel_hash = read(AUD / "draw.json")["panels"]
        available = export_audio((r["id"] for r in entries), wave_dir, DEST / "audio", panel_hash)
        print(f"Playback clips: {len(available)}/{len(entries)}")
    save(DEST / "combined.json", summary)

    def write(name, items):
        with (DEST / name).open("w", newline="") as output:
            out = csv.writer(output, delimiter="\t", lineterminator="\n")
            out.writerow(
                [
                    "Panel",
                    "Sheet",
                    "Cell",
                    "Codex",
                    "Muse",
                    "Decision",
                    "Role",
                    "List membership",
                    "Inclusion probabilities",
                    "Recording",
                    "Start (s)",
                    "End (s)",
                    "Median Hz",
                    "Later human note",
                ]
            )
            for v in items:
                roles = " | ".join(
                    NAMES[u["arm"]] + " · " + SIDES.get(u["side"], "control") for u in v["uses"]
                )
                pi = " | ".join(str(u["pi"]) if u["pi"] is not None else "-" for u in v["uses"])
                out.writerow(
                    [
                        v["id"],
                        v["sheet"],
                        v["cell"],
                        CODES[v["codex"]],
                        CODES[v["muse"]],
                        v["status"],
                        QUAL[v["role"]],
                        roles,
                        pi,
                        v["source"],
                        v["begin"],
                        v["end"],
                        v["hz"],
                        v["human"] or "-",
                    ]
                )

    write("panels.tsv", entries)
    queue = [v for v in entries if v["role"] == "sample" and not v["agreement"]]
    queue.sort(key=lambda v: (v["votes"] != 1, not v["changed"], v["id"]))
    write("disagreements.tsv", queue)
    payload = dict(rows=entries, metrics=summary, codes=CODES, names=NAMES, sides=SIDES, roles=QUAL)
    if audio:
        payload["audioPanels"] = available
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "</", "<\\/"
    )
    template = HERE / "review_template.html"
    text = template.read_text()
    assert text.count("__AUDIT__") == 1
    before, playback = text.split("<!-- BEGIN PLAYBACK -->")
    playback, after = playback.split("<!-- END PLAYBACK -->")
    text = before + (playback if audio else "") + after
    (DEST / "index.html").write_text(text.replace("__AUDIT__", body))
    for k, v in summary["distinct"].items():
        print(
            k,
            v["panels"],
            v["exact"]["n"],
            v["clear_binary"]["n"],
            v["both_clear"],
            v["one_clear"],
            v["clear_possible"],
        )
    for k, v in summary["paired"].items():
        print(
            k,
            "  ".join(
                f"{m} {t['switch']:.3f}/{t['context']:.3f} ({t['change']:+.3f})"
                for m, t in v["tests"].items()
                if m in ("codex", "muse", "both", "mean", "either")
            ),
        )


def generate_review(*, audio=True, wave_dir=WAVES):
    """Rebuild the comparison from frozen sheets and reader files."""
    export(*compare(), audio=audio, wave_dir=wave_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-audio", action="store_true", help="Build an image-only review.")
    parser.add_argument("--wave-dir", type=Path, default=WAVES, help="Directory of cached panel NPZs.")
    args = parser.parse_args()
    generate_review(audio=not args.no_audio, wave_dir=args.wave_dir)
