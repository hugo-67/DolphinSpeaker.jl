"""One page about a deployment that nobody has listened to.

    uv run marine-sound report RECORDINGS RESULTS            # writes RESULTS/report.html

The page compares what the tool lists here with places of which it is known whether dugongs live there (kept in the naming model), tests how well
dugongs would have been heard here (selftest.py), says when people, fish or dolphins are heard, and shows the most dugong-like sounds.
"""
import base64
from collections import Counter
from datetime import datetime, timedelta
from functools import lru_cache
from html import escape
import io
import json
from pathlib import Path
import re

import numpy as np

from . import WEIGHTS, find, name as N, selftest

COMPARED = WEIGHTS / "compared.json"
SHORT, LONG = 0.5, 1.5                                               # hours. The answer counts stretches of about an hour: shorter recordings are taken together, longer ones cut
STRONG, SURE = 3, 3                                                  # strict entries that make a stretch speak for dugongs, and so many such stretches that make the answer yes
SHARE = 0.05                                                         # they must also be this share of all. That none of 83 did at places without dugongs still allows 3.5% by chance
WHISTLING, COMPANY = 10, 0.5                                         # dolphin-like sounds from which a stretch belongs to dolphins, or so many for each strict entry. See `whistled`
FEWEST, ENOUGH = 5, 20                                               # hours. Stretches of 10 hours of the dugong site hold no sign in up to one case in five, of 17 hours or more in none
SHOWN, EACH, APART = 12, 3, 60                                       # pictures, at most so many within an hour of a recording, and at least so many seconds apart
BLUE, ORANGE, GRAY, INK, SOFT, GRID = "#257de0", "#f47230", "#b9b9b9", "#191919", "#666666", "#e7e7e7"
STYLE = """body{font:16px/1.55 system-ui,sans-serif;color:#191919;background:#fff;max-width:940px;margin:2em auto;padding:0 1em}h1{font-size:1.6em;margin-bottom:.1em}
h2{font-size:1.2em;margin-top:2em}.sub{color:#666;margin-top:0}.answer{border:1px solid #cfd6de;border-left:6px solid #257de0;border-radius:4px;padding:.4em 1.2em;margin:1.4em 0}
.answer b:first-child{font-size:1.25em}table{border-collapse:collapse;margin:1em 0;font-size:.95em}th,td{text-align:right;padding:.35em .8em;border-bottom:1px solid #e7e7e7;vertical-align:top}
th:first-child,td:first-child,td.l,th.l{text-align:left}th{color:#666;font-weight:600}td.here,th.here{background:#eef5fd}td:not(:first-child){white-space:nowrap}img{max-width:100%;height:auto}code{background:#f3f3f3;padding:0 .3em}"""


def when(name):
    """Start of a recording by the date and time in its name, or None."""
    for pattern, form in ((r"(20\d{6})[_-]?(\d{6})", "%Y%m%d%H%M%S"), (r"(?<!\d)(\d{6})(\d{6})(?!\d)", "%y%m%d%H%M%S")):
        for m in re.finditer(pattern, name):
            try:
                return datetime.strptime("".join(m.groups()), form)
            except ValueError:
                pass
    return None


def gather(files, base, heard, names):
    """One row for each recording: hours, dugong calls of the strict and of the default list, dolphins, sounds that could be either, when these two are heard, minutes with people or fish, remarks."""
    out = []
    for p in files:
        h = heard(p)
        (strict, _), (default, lonely) = (find.whole(names, h, float(cut)) for cut in names["cuts"][:2])
        crowd, remarks = find.remarks(h, default, lonely)
        dugong = lambda found: [dict(c, crowd=int((c["start"] + c["end"]) / 2 // 60) in crowd) for c in found if c["type"] in find.DUGONG]
        out.append(dict(path=p, file=str(p.relative_to(base)), when=when(p.stem), hours=float(h["seconds"]) / 3600, strict=dugong(strict), default=dugong(default), crowd=crowd, remarks=remarks,
                        whistles=[c["start"] for c in default if c["type"] not in find.DUGONG], types=Counter(c["type"] for c in default), **{k: int(those([c["type"] for c in default]).sum()) for k, those in (("dolphins", find.other), ("either", find.either))}))
    return out


def stretches(rows):
    """What the answer counts: about an hour of sound each. Most recordings as they are, long ones in parts, short ones in a row together."""
    out, growing = [], False
    for r in rows:
        parts = round(r["hours"]) if r["hours"] > LONG else 1
        part = lambda second: min(parts - 1, int(second / 3600 / r["hours"] * parts))
        one = [dict(hours=r["hours"], strict=r["strict"], whistles=len(r["whistles"]), crowd=len(r["crowd"]))] if parts == 1 else [
            dict(hours=r["hours"] / parts, strict=[c for c in r["strict"] if part(c["start"]) == k], whistles=sum(part(s) == k for s in r["whistles"]), crowd=sum(part(60 * m + 30) == k for m in r["crowd"])) for k in range(parts)]
        if growing and r["hours"] < SHORT and out[-1]["hours"] + r["hours"] < 1.01:
            out[-1] = {k: out[-1][k] + one[0][k] for k in one[0]}
        else:
            out += one
        growing = r["hours"] < SHORT
    return out


def whistled(strict, whistles):
    """Does a stretch with so many strict entries and dolphin-like sounds belong to dolphins? Where dugongs call, hardly anything sounds like a dolphin: at the dugong site at most a third as
    many sounds as there are strict entries, in 44 of 45 recordings with three or more of them. In all 20 such recordings of dolphins it is at least two thirds."""
    return whistles >= COMPANY * strict and (whistles >= WHISTLING or strict >= STRONG)


def counted(rows):
    """What the answer rests on: stretches that do not belong to dolphins, and in them the minutes without people or fish. Also the strict entries there, one number per stretch."""
    use = [s for s in stretches(rows) if not whistled(sum(not c["crowd"] for c in s["strict"]), s["whistles"])]
    return use, sum(max(0.0, s["hours"] - s["crowd"] / 60) for s in use), [sum(not c["crowd"] for c in s["strict"]) for s in use]


def answer(rows, highest):
    """yes, perhaps, no, short (no sign, but too few hours) or open. highest: strict entries per hour at the worst place without dugongs."""
    use, hours, n = counted(rows)
    strong = sum(k >= STRONG for k in n)
    if strong >= max(SURE, SHARE * len(use)):
        return "yes"
    if hours < 0.4 * sum(r["hours"] for r in rows):
        return "open"
    if strong or sum(n) > 2 * highest * max(hours, 10):               # in a few hours a handful of sounds proves nothing
        return "perhaps"
    return "no" if hours >= ENOUGH else "short" if hours >= FEWEST else "open"


def shares(z, names):
    """What a self-test says about a naming model: the share of the added calls that the strict and the default list hold, by type and loudness, in percent.
    `unheard`: the share that the ear did not hear at all. Also the number of sounds listed in noise alone."""
    listed, noise = {}, 0
    for name, cut in zip(("strict", "default"), names["cuts"]):
        got, n = selftest.judge(z, names, float(cut))
        noise = max(noise, n)
        share = lambda what: {k: [round(100 * float((got[(z["fainter"] == db) & ((z["kind"] == k) | (k == "all"))] == what).mean()), 1) for db in selftest.FAINTER] for k in ("chirp", "trill", "all")}
        listed[name], unheard = share("dugong"), share("missed")
    return dict(listed, unheard=unheard), noise


def known(names):
    """What this naming model lists at places of which it is known whether dugongs live there (gate.compared). Version 3 has it in a file of its own."""
    if "compared" in names:
        return json.loads(str(names["compared"]))
    site = json.loads(COMPARED.read_text())
    return dict(site, **{"dugong sites": {k: site[k] for k in ("June 2026", "April 2026")}, "taken for dugongs": {"Irrawaddy dolphin": 49}})


def picture(fig, what, kind="png", **more):
    import matplotlib.pyplot as plt
    b = io.BytesIO()
    fig.savefig(b, dpi=130, format=kind, **more)
    plt.close(fig)
    return f'<img alt="{what}" src="data:image/{kind};base64,{base64.b64encode(b.getvalue()).decode()}">'


def diary(rows):
    """Listed calls by day and hour, without the minutes of people and fish. Outlined: hours that speak for dugongs. Also whether there are any."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ramp = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    cell, strict, whistles = Counter(), Counter(), Counter()
    for r in rows:
        hour = lambda second: (lambda t: (t.date(), t.hour))(r["when"] + timedelta(seconds=second))
        for second in {0, *range(0, max(1, int(3600 * r["hours"]) - 300), 300)}:          # recorded, unless less than five minutes reach into an hour
            cell[hour(second)] += 0
        for count, many in ((cell, r["default"]), (strict, r["strict"])):
            count.update(hour(c["start"]) for c in many if not c["crowd"])
        whistles.update(map(hour, r["whistles"]))
    strong = {k for k, n in strict.items() if n >= STRONG and not whistled(n, whistles[k])}
    days = [day for day, _ in cell]
    days = [min(days).fromordinal(k) for k in range(min(days).toordinal(), max(days).toordinal() + 1)]
    wide = len(days) <= 40
    fig, ax = plt.subplots(figsize=(8.8, 0.7 + (0.3 if wide else 0.09) * max(len(days), 2)))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.98, bottom=0.4 / fig.get_figheight())
    for (day, hour), v in cell.items():
        y = days.index(day)
        ax.add_patch(plt.Rectangle((hour + 0.03, y - 0.45), 0.94, 0.9, color="#f1f1f1" if not v else ramp(min(1.0, np.log10(1 + v) / 2.6))))
        if (day, hour) in strong:
            ax.add_patch(plt.Rectangle((hour + 0.05, y - 0.43), 0.9, 0.86, fill=False, ec=ORANGE, lw=1.8))
        if v and wide:
            ax.text(hour + 0.5, y, str(v), ha="center", va="center", fontsize=8, color="white" if v > 25 else INK)
    ax.set(xlim=(0, 24), ylim=(len(days) - 0.4, -0.6))
    ax.set_xticks(np.arange(0, 24, 3) + 0.5, [f"{h:02d}h" for h in range(0, 24, 3)])
    some = range(0, len(days), 1 if wide else 7)
    ax.set_yticks(list(some), [f"{days[i].day} {days[i]:%b}" for i in some])
    ax.tick_params(length=0, colors=SOFT)
    ax.spines[:].set_visible(False)
    return picture(fig, "Listed sounds by day and hour"), bool(strong)


def fainter(here, site, name):
    """Share of the added calls that are listed, by loudness, here and at the dugong site with this name."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.1), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.84, bottom=0.17, wspace=0.07)
    x = np.arange(len(selftest.FAINTER))
    for ax, kind in zip(axs, ("chirp", "trill")):
        for v, color, label in ((site[kind], GRAY, f"dugong site, {name}"), (here[kind], BLUE, "here")):
            ax.plot(x, v, color=color, lw=2, marker="o", ms=6, mec="white", mew=1, label=label)
        ax.set_title(f"{kind}s", loc="left", fontsize=11, fontweight="bold")
        ax.set_xticks(x, ["as loud\nas there", *(f"{-db} dB\nfainter" for db in selftest.FAINTER[1:])], fontsize=9)
        ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=9)
        ax.set_ylim(-2, 103)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=SOFT)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, loc="upper right", ncol=2, borderaxespad=0.1)
    return picture(fig, "Share of added calls that are listed, by loudness")


def best(rows):
    """The most dugong-like sounds of the default list, not all from one place, and none from the minutes of people and fish."""
    out = []
    for r, c in sorted(((r, c) for r in rows for c in r["default"] if not c["crowd"]), key=lambda q: -q[1]["score"]):
        near = [abs(c["start"] - q["start"]) for o, q in out if o is r]
        if len(out) < SHOWN and sum(t < 3600 for t in near) < EACH and all(t >= APART for t in near):
            out.append((r, c))
    return out


def sounds(chosen, channel):
    """Three seconds around each sound, with a frame around what the tool lists."""
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram
    down, top = -(-len(chosen) // 4), 10.0 if all(c["high"] < 9500 for _, c in chosen) else 14.0
    fig, axs = plt.subplots(down, 4, figsize=(12.4, 2.9 * down), squeeze=False)
    fig.subplots_adjust(left=0.035, right=0.99, top=1 - 0.3 / (2.9 * down), bottom=0.42 / (2.9 * down), hspace=0.3, wspace=0.13)
    for ax in axs.flat[len(chosen):]:
        ax.axis("off")
    for n, (ax, (r, c)) in enumerate(zip(axs.flat, chosen), 1):
        t0 = max(0.0, min((c["start"] + c["end"]) / 2, c["start"] + 1) - 1.5)
        v = selftest.sound(r["path"], t0, 3.0, channel)
        f, t, s = spectrogram(v, 48000, "hann", 1024, 1024 - 256)
        d = 10 * np.log10(s + 1e-20)
        d = (d - np.median(d, 1, keepdims=True))[f <= 1000 * top]
        ax.imshow(d, origin="lower", aspect="auto", extent=(0, 3, 0, top), vmin=-3, vmax=24, cmap="magma")
        a, b, lo, hi = c["start"] - t0 - 0.05, min(2.99, c["end"] - t0 + 0.05), c["low"] / 1000 - 0.35, c["high"] / 1000 + 0.35
        ax.plot([a, b, b, a, a], [lo, lo, hi, hi, lo], color="#7fd4ff", lw=0.9)
        ax.set(xlim=(0, 3), ylim=(0, top))
        ax.set_title(f"{n}. {c['type']}, {c['chance']:.0f}%", loc="left", fontsize=10)
        ax.tick_params(labelsize=7.5, colors=SOFT, length=2)
    for ax in axs[:, 0]:
        ax.set_ylabel("kHz", fontsize=8.5, color=SOFT)
    for ax in axs[-1]:
        ax.set_xlabel("seconds", fontsize=8.5, color=SOFT)
    return picture(fig, "Spectrograms of the most dugong-like sounds", "jpeg", pil_kwargs=dict(quality=85))


def table(head, rows, here=None, left=()):
    """An HTML table. here: number of the column to shade. left: columns of text."""
    look = lambda i: ' class="here"' if i == here else ' class="l"' if i in left else ""
    line = lambda tag, cells: "<tr>" + "".join(f"<{tag}{look(i)}>{c}</{tag}>" for i, c in enumerate(cells)) + "</tr>"
    return f"<table>{line('th', head)}{''.join(line('td', r) for r in rows)}</table>"


plural = lambda n, one, many=None: f"{n:,} {one if n == 1 else many or one + 's'}"
rate = lambda v: "0" if not v else f"{v:.2f}" if v < 0.3 else f"{v:.1f}" if v < 9.95 else f"{v:.0f}"
clock = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"


def nothing_read(table):
    """No summary.csv yet, or one of a run in which every recording failed, as when memory ran out. Only then may the report make the tables itself."""
    return not table.exists() or all(r.endswith("could not be read") for r in table.read_text().splitlines()[1:])


def write(recordings, results, channel=1, ear_file=find.EAR, names_file=find.NAMES, minutes=None, label="Label"):
    """Everything that is needed is heard if it has not been, then the page is written."""
    results, (files, base) = Path(results), find.recordings(recordings)
    listen = nothing_read(results / "summary.csv")
    if listen:
        find.find(recordings, results, ear_file=ear_file, names_file=names_file, channel=channel, minutes=minutes, label=label)
    kept, names, site = lambda p: results / "heard" / p.relative_to(base).with_suffix(f".ch{channel}.npz"), N.load(names_file), known(N.load(names_file))
    lost, files = [p for p in files if not kept(p).exists()], [p for p in files if kept(p).exists()]
    if not files:
        raise SystemExit("none of the recordings could be listened to, see the messages above" if listen else f"nothing that was heard is kept in {results}. Use marine-sound run first.")

    @lru_cache(4)
    def heard(p):
        with np.load(kept(p), allow_pickle=False) as z:
            h = {k: z[k] for k in z.files}
        if "beside" not in h:
            raise SystemExit(f"{results} was made by an early version of the dugong tool. Use marine-sound run once more, then this command.")
        return h

    z = selftest.kept(results, files, base, heard, ear_file, channel)
    if z is None:
        raise SystemExit("all recordings are shorter than a minute. That is too short for the report. The tables of marine-sound run are complete.")
    listed, noise = shares(z, names)
    rows = gather(files, base, heard, names)
    page = compose(Path(recordings).resolve().name, rows, listed, noise, float(z["noise_hours"]), site, lost, channel, Path(names_file).name)
    (results / "report.html").write_text(page, encoding="utf-8")
    print(f"report: {results / 'report.html'}")
    if lost:
        print(f"{len(lost)} recording(s) could not be listened to and are missing there, see the messages of marine-sound run.")
    return rows, listed, noise


def compose(title, rows, listed, noise, noise_hours, site, lost, channel, model):
    """The page as one string, pictures included."""
    import matplotlib
    matplotlib.use("Agg")
    none, sites = site["places without dugongs"], site["dugong sites"]
    exam = next(k for k, v in sites.items() if "listed" in v)        # whose calls are added to the recordings
    june = sites[exam]
    highest = max(p["strict"] / p["hours"] for p in none["by_place"].values())
    hours, every, use, usable, n = sum(r["hours"] for r in rows), stretches(rows), *counted(rows)
    strong, said, left_out = sum(k >= STRONG for k in n), answer(rows, highest), len(every) - len(use)
    unit = "recording" if len(every) == len(rows) else "hour"
    strict, default = (sum(len(r[k]) for r in rows) for k in ("strict", "default"))
    crowd, inside = sum(len(r["crowd"]) for r in rows), sum(c["crowd"] for r in rows for c in r["default"])
    dolphins, either = (sum(r[k] for r in rows) for k in ("dolphins", "either"))
    kinds = sum((Counter({t: n for t, n in r["types"].items() if find.other([t])[0]}) for r in rows), Counter())
    whens = [r["when"] for r in rows]
    span = ""
    if all(whens):
        a, b = min(whens), max(whens)
        start = f"{a.day}" + (f" {a:%B}" if (a.year, a.month) != (b.year, b.month) else "") + (f" {a.year}" if a.year != b.year else "")
        span = f", {start} to {b.day} {b:%B %Y}" if a.date() != b.date() else f", {b.day} {b:%B %Y}"
    per = lambda n, h: rate(n / max(h, 1e-9))
    hearing, there = listed["default"]["all"][0], june["listed"]["default"]["all"][0]
    expected = june["strict"] / june["hours"] * usable * listed["strict"]["all"][0] / june["listed"]["strict"]["all"][0]

    # the answer
    if said == "yes":
        head = "Dugongs very likely called here."
        text = [f"{plural(strong, unit)} of {len(use):,} hold at least three sounds that are almost certainly dugong calls. At places without dugongs, {none['strong'] or 'none'} of {none['counted']} does."]
    elif said == "perhaps":
        head = "Perhaps. Please look at the pictures below."
        text = [f"{plural(strong, unit)} of {len(use):,} {'holds' if strong == 1 else 'hold'} at least three sounds that look almost certainly like dugong calls. At places without dugongs, {none['strong'] or 'none'} of {none['counted']} does. "
                + ("Still, that is too little to be sure." if strong < SURE else f"But among so many {unit}s a few can do so by chance.") if strong else
                f"{plural(sum(n), 'sound')} look almost certainly like dugong calls, {per(sum(n), usable)} per hour. That is more than at places without dugongs, but never three within an hour."]
    elif said in ("no", "short"):
        head = "No sign of dugongs, but the tool hears badly here." if hearing < 60 else "No sign of dugongs." if said == "no" else f"No sign of dugongs, but {usable:.0f} hours are too few to be sure."
        text = [(f"In {usable:.0f} hours not one sound is almost certainly a dugong call. " if not sum(n) else f"In {usable:.0f} hours only {plural(sum(n), 'sound looks', 'sounds look')} almost certainly like a dugong call, never three within an hour. That happens at places without dugongs, too. ")
                + f"With as many calls as at the dugong site in {exam} there would be about {expected:.0f} such sounds."
                + ("" if said == "no" else f" But calls come in bursts: even there, stretches of ten hours were sometimes without a sign, stretches of {ENOUGH} hours never.")]
    else:
        head = "This deployment cannot answer whether dugongs called."
        text = ["Dolphins whistle in most recordings. Their whistles also get into the strict list, so it proves nothing there." if usable < 0.4 * hours else f"{usable:.1f} hours are too few."]
    lost_here, unheard = 100 - hearing, listed["unheard"]["all"][0]
    if said != "yes":
        text.append(f"If the dugongs of {exam} had called here, as loud above the background as there, the tool would have listed {hearing:.0f}% of their calls (at the dugong site itself: {there:.0f}%)."
                    + (" So it would have found them." if hearing >= 80 and said == "no" else " So an empty list proves little here." if hearing < 60 else "")
                    + ("" if hearing >= 85 else " Most of the others are not heard, because the background hides them." if unheard > lost_here / 2 else " It heard most of the others, but did not take them for dugongs, probably because of the people, fish or dolphins around them."))
    else:
        text.append(f"The tool hears {'as well as' if hearing >= there - 5 else 'less well than'} at the dugong site: of calls like those of {exam} it lists {hearing:.0f}% here, {there:.0f}% there.")
    if left_out and usable >= 0.4 * hours:
        text.append(f"{plural(left_out, unit)} with dolphin-like sounds {'does' if left_out == 1 else 'do'} not count for this answer, because whistles can look like dugong calls.")

    out = [f"<h1>Dugong report: {escape(title)}</h1><p class=sub>{plural(len(rows), 'recording')}, {hours:,.1f} hours{span}. Made with {escape(model)} on {datetime.now():%d %B %Y}. Nobody has listened for this page.</p>",
           f"<div class=answer><p><b>{head}</b></p>" + "".join(f"<p>{t}</p>" for t in text) + "</div>"]

    # how many
    out.append("<h2>How many calls</h2>" + table(["", "Here", "Places without dugongs", *(f"Dugong site, {k}" for k in sites)], [
        ["Strict list, per hour", f"<b>{per(strict, hours)}</b>", *(per(q["strict"], q["hours"]) for q in (none, *sites.values()))],
        ["Default list, per hour", f"<b>{per(default, hours)}</b>", *(per(q["default"], q["hours"]) for q in (none, *sites.values()))],
        [f"{unit.capitalize()}s with three or more sounds of the strict list", f"<b>{strong} of {len(use):,}</b>" if use else "none counts", *(f"{q['strong']} of {q['counted']}" for q in (none, *sites.values()))],
        ["Hours", f"{hours:,.0f}" if hours >= 10 else f"{hours:.1f}", *(f"{q['hours']:.0f}" for q in (none, *sites.values()))]], here=1))
    lo, hi = site["mistakes per hour"]
    least, most = max(0.0, default / hours - hi), max(0.0, default / hours - lo)
    out.append(f"<p>The strict list (<code>--setting clean</code>) holds almost only real calls, but misses many. The default list finds most calls, together with {lo} to {hi:.0f} mistakes per hour at the places known so far. "
               + (f"So expect between {rate(least)} and {rate(most)} real calls per hour here." if said == "yes" else "So the default list alone does not show that any of its sounds is a dugong." if default / hours <= hi else
                  "Here it holds more than that. " + ("Dolphins get in as well." if left_out else "It is either dugongs or a sound the tool does not know.")) + "</p>")

    # when
    if all(whens) and len(every) >= 8:
        when_, framed = diary(rows)
        out.append("<h2>When</h2>" + when_ + "<p>Number of sounds in the default list by the time in the file names" + (", without the minutes in which people or fish are heard" if inside else "") + ". Light gray: recorded, none listed. White: not recorded."
                   + (" Orange frame: at least three sounds of the strict list, and hardly any dolphin." if framed else "") + "</p>")

    # hearing
    out.append("<h2>Would the tool have heard dugongs here?</h2>" + fainter(listed["default"], june["listed"]["default"], exam)
               + f"<p>The marked calls of {exam} were drawn again and added to {noise_hours:.1f} hours of sound spread over this deployment, as loud above the background as there, and fainter. "
               "The lines show how many the default list holds. A call from twice as far away is about 6 dB fainter.</p>"
               + f"<p><b>Noise alone:</b> with every tone destroyed, the tool lists {'nothing' if not noise else plural(noise, 'sound')} in {noise_hours:.1f} hours of the same recordings.</p>")

    # company
    first = rows[0]["crowd"] and rows[0]["crowd"][0] < 10
    out.append("<h2>What else is heard</h2><ul>"
               + "<li><b>People talking or a chorus of fish:</b> " + (f"{plural(crowd, 'minute')} in {plural(sum(bool(r['crowd']) for r in rows), 'recording')}." + (f" {inside} of the {default:,} listed sounds {'is' if inside == 1 else 'are'} in these minutes, trust {'it' if inside == 1 else 'them'} less." if inside else "")
                                                                         + (" Some are at the start of the first recording: probably people putting the recorder into the water." if first else "") if crowd else "none.") + "</li>"
               + "<li><b>Dolphins:</b> " + (f"{plural(dolphins, 'sound')} in {plural(sum(r['dolphins'] > 0 for r in rows), 'recording')}." + (" " + ", ".join(f"{n:,} {'of a species that the tool cannot tell' if t == N.DOLPHIN else t + 's'}" for t, n in kinds.most_common()) + "." if set(kinds) - {N.DOLPHIN} else "") + (" A steady machine tone can look like one." if dolphins < 50 else "") if dolphins else "none.") + "</li>"
               + "<li><b>Could be a dolphin or a dugong:</b> " + (f"{plural(either, 'sound')} in {plural(sum(r['either'] > 0 for r in rows), 'recording')}. Please look at them yourself." if either else "none.") + "</li>"
               + (f"<li><b>Could not be read:</b> {', '.join(escape(p.name) for p in lost)}</li>" if lost else "") + "</ul>")

    # recordings
    some = sorted((r for r in rows if r["remarks"] or r["strict"] or len(r["default"]) >= 10), key=lambda r: (-len(r["strict"]), -len(r["default"])))
    if some:
        out.append("<h2>Recordings to look at first</h2>" + table(["Recording", "Strict list", "Default list", "Dolphins", "Minutes with people or fish", "Remark"], [
            [escape(r["file"]), len(r["strict"]) or "", len(r["default"]) or "", r["dolphins"] or "", len(r["crowd"]) or "", escape(", ".join(r["remarks"]))] for r in some[:15]], left=(0, 5)))
        meaning = {"one repeating sound?": "almost everything there was believed only because similar sounds are near it.", "dolphins?": "many calls above 7 kHz.", "people or fish?": "at least three such minutes."}
        out.append("<p>" + " ".join(f'"{k.capitalize()}": {v}' for k, v in meaning.items() if any(k in r["remarks"] for r in some)) + (f" {len(some) - 15} more are in <code>summary.csv</code>." if len(some) > 15 else "")
                   + " The Raven table of each recording has the same name and lies in this folder.</p>")

    # pictures
    chosen = best(rows)
    if chosen:
        out.append("<h2>The most dugong-like sounds</h2>" + sounds(chosen, channel) + "<p>Three seconds each, best first, at least a minute apart. The percentage assumes that there are dugongs.</p>"
                   + table(["", "Recording", "Time there", "Type", "Chance"], [[f"{k}.", escape(r["file"]), clock(c["start"]), c["type"], f"{c['chance']:.0f}%"] for k, (r, c) in enumerate(chosen, 1)], left=(1, 3)))

    alike = [f"{v:.0f}% of the marked whistles of {k}s" for k, v in site["taken for dugongs"].items() if v >= 5]
    out.append("""<h2>What this page cannot tell</h2><ul>
<li>Whether a sound is from a dugong. It compares with the places known so far. A sound that none of them had can look like a dugong. The pictures help.</li>
""" + (f"<li>Whether it was a dolphin that whistles as low as dugongs call. On trips that the tool had never heard, it listed {' and '.join(alike)} as dugongs. Where they live, look at the pictures before you believe a yes.</li>" if alike else "") + """
<li>How far away dugongs can be heard. That depends on how loud the background is, and on the recorder.</li>
<li>Whether there were dugongs that did not call.</li></ul>""")
    return f"<!DOCTYPE html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'><title>Dugong report: {escape(title)}</title><style>{STYLE}</style><body>{''.join(out)}</body></html>\n"
