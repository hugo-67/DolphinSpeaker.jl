"""Lines up a whole session: every recording's start on one clock, with the evidence and a verdict.

The clock is that of rig A's longest recording (without a rig A: the first GoPro rig's). A start is accepted when the sound
gives a clear answer, or when sound and lighter, each searched on its own, give the same one. Anything less is marked.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import lighter, machine
from .match import Curves, accepted, accepted_near_hint, link, rough_start
from .recordings import Recording, name_time


@dataclass
class Placed:
    """The result for one recording. start = None: not known."""
    recording: Recording
    start: float | None                             # of its first sample on the session clock, s
    drift: float                                    # ppm, 0 = not measured
    verdict: str                                    # ok, check or failed
    source: str                                     # reference, sound, sound+lighter, lighter, file_name or none
    uncertainty: float | None                       # s
    evidence: str
    sound: object = field(repr=False, default=None)


UNCERTAINTY = {"reference": 0.0, "sound": 0.01, "sound+lighter": 0.01, "lighter": 0.02, "file_name": 1.0, "none": None}
LIGHTER_FAINT = 0.25                                # s, when the tone was too faint to time by its edges
HINT_REACH_S = 2.0                                  # around the time in the file name


def choose_reference(recordings):
    rigs = [r for r in recordings if not r[0].is_old]
    first = "A" if any(r.rig == "A" for r, _ in rigs) else rigs[0][0].rig
    folder = next(r.folder for r, _ in rigs if r.rig == first) if first != "A" else None
    return max((x for x in rigs if x[0].rig == first and folder in (None, x[0].folder)), key=lambda x: x[1].sound.seconds)


def line_up(recordings):
    """recordings = [(Recording, Measured)] with at least one GoPro rig -> [Placed], the reference first."""
    with ThreadPoolExecutor(machine.cores()) as pool:
        curves = list(pool.map(lambda x: Curves(x[1].curves), recordings))
    items = [(r, m, c) for (r, m), c in zip(recordings, curves)]
    reference = choose_reference(recordings)[0]
    base = next(x for x in items if x[0] is reference)
    gopro = [x for x in items if not x[0].is_old and x is not base]
    old = [x for x in items if x[0].is_old]
    placed = [Placed(reference, 0.0, 0.0, "ok", "reference", 0.0, "reference", base[1].sound)]
    # what the next recordings are compared with: (curves, start on the clock, presses on the clock)
    known = [(base[2], 0.0, base[1].presses)]
    confirmed, only_lighter = [], []
    results, waiting = {}, gopro
    while waiting:                                  # a second take may only overlap with the other rig: try again
        left = []
        for item in waiting:
            p, presses, sure = place_gopro(item, known)
            results[id(item[0])] = p
            (confirmed if sure else only_lighter).extend(presses)
            if p.verdict == "ok":
                known.append((item[2], p.start, [q.on_clock(p.start, p.drift) for q in item[1].presses]))
            elif p.verdict == "failed":
                left.append(item)
        if len(left) == len(waiting):
            break
        waiting = left
    placed += [results[id(x[0])] for x in gopro]
    presses = confirmed or only_lighter or [p for p in base[1].presses if p.score >= lighter.LOUD]
    return placed + place_old(old, [(c, s) for c, s, _ in known], presses)


# ---- GoPro rigs

def place_gopro(item, known):
    """(Placed, the presses that both rigs heard, on the clock; are they sure?)"""
    recording, measured, curves = item
    guess = max(((g + s, z) for c, s, _ in known for g, z in [rough_start(curves, c)]), key=lambda x: x[1])[0]
    # windows further apart in long recordings: there are plenty
    k = link(curves, [(c, s) for c, s, _ in known], guess, step=30.0 if curves.seconds > 600 else 10.0)
    presses = [q for _, _, others in known for q in others]
    drift = k.drift if k and np.isfinite(k.drift) else 0.0
    alone = lighter.alone(measured.presses, presses)

    def result(start, drift, verdict, source, evidence):
        return Placed(recording, start, drift, verdict, source, UNCERTAINTY[source], evidence, measured.sound)

    if accepted(k):
        start = k.start_at_first_sample(drift)
        same = lighter.confirming(measured.presses, presses, start)
        if same:
            away = 1000 * (np.median([p[0] for p in same]) - start)
            note = f"{k}; lighter agrees ({len(same)} press{'es' if len(same) > 1 else ''}, {away:+.0f} ms)"
            return result(start, drift, "ok", "sound+lighter", note), [p[3] for p in same], True
        if alone:
            p = result(start, drift, "check", "sound", f"{k}; lighter DISAGREES ({alone[0]:.3f} s)")
            p.uncertainty = None                            # one of the two is wrong, and nobody knows which
            return p, [alone[3]], False
        return result(start, drift, "ok", "sound", f"{k}; lighter not used"), [], False
    if alone and k and abs(alone[0] - k.added) < 0.05:
        note = f"lighter and sound agree ({1000 * (k.added - alone[0]):+.0f} ms), each found on its own; {k}"
        return result(alone[0], 0.0, "ok", "sound+lighter", note), [alone[3]], False
    if alone:
        return result(alone[0], 0.0, "check", "lighter", f"lighter only; {k or 'no sound in common'}"), [alone[3]], False
    return result(None, 0.0, "failed", "none", f"no clear match; {k or 'no sound in common'}"), [], False


# ---- the old device: one start per recording, one drift for all, because it is one recorder

def place_old(items, references, presses):
    if not items:
        return []
    with ThreadPoolExecutor(machine.cores()) as pool:
        first = list(pool.map(lambda x: _link_old(x, references, presses), items))
        links = [k for k, _, _ in first]
        clock = [name_time(x[0].files[0]) for x in items]
        ahead = [k.start - t for k, t in zip(links, clock) if k and t is not None]
        ahead = float(np.median(ahead)) if ahead else None                      # session clock minus file-name time
        n_known = sum(k is not None and t is not None for k, t in zip(links, clock))

        def second(i):
            """Short files: the file-name time as a hint, searched only near it."""
            if links[i] or n_known < 2 or clock[i] is None:
                return first[i]
            seconds = items[i][2].seconds
            k = link(items[i][2], references, ahead + clock[i], reach=HINT_REACH_S,
                     window=min(20.0, seconds / 3), step=min(20.0, seconds / 6))
            return (k, f"near the file-name time: {k}", None) if accepted_near_hint(k) else first[i]

        final = list(pool.map(second, range(len(items))))
        drift = common_drift([k for k, _, _ in final if k])
        return list(pool.map(lambda x: _old_result(*x, ahead, drift, presses), zip(items, final, clock)))


def _link_old(item, references, presses):
    """(Link or None, evidence, place according to the lighter only or None)"""
    recording, measured, curves = item
    guess = max(((g + s, z) for c, s in references for g, z in [rough_start(curves, c)]), key=lambda x: x[1])[0]
    k = link(curves, references, guess)
    if accepted(k):
        return k, str(k), None
    places = [q for p in presses if p.seconds > 0.5 for q in [lighter.place_in(measured.sound, p)] if q]
    if not places:
        return None, "", None
    start, strength, exact = place = max(places, key=lambda q: q[1])
    if k and abs(k.added - start) < (0.05 if exact else 0.25):
        note = (f"lighter ({strength:.0f}x) and sound agree ({1000 * (k.added - start):+.0f} ms"
                f"{'' if exact else ', lighter timed roughly'}), each found on its own; {k}")
        return k, note, None
    return None, "", place


def common_drift(links):
    """ppm, from all recordings together: each has its own start, all have the same slope."""
    enough = [k for k in links if k.votes >= 6]
    t = np.concatenate([k.times - k.times.mean() for k in enough]) if enough else np.zeros(0)
    y = np.concatenate([k.lags - k.lags.mean() for k in enough]) if enough else np.zeros(0)
    return float(np.sum(t * y) / np.sum(t * t) * 1e6) if len(t) and np.any(t) else 0.0


def _old_result(item, found, clock, ahead, drift, presses):
    recording, measured, _ = item
    k, note, place = found

    def result(start, verdict, source, evidence, uncertainty=None):
        return Placed(recording, start, drift if start is not None else 0.0, verdict, source,
                      UNCERTAINTY[source] if uncertainty is None else uncertainty, evidence, measured.sound)

    if k is None and place:
        start, strength, exact = place
        return result(start, "check", "lighter", f"lighter only ({strength:.0f}x)", None if exact else LIGHTER_FAINT)
    if k is None:
        if ahead is None or clock is None:
            return result(None, "failed", "none", "no clear match")
        return result(ahead + clock, "check", "file_name", "no sound match, only the time in the file name")
    start, verdict = k.start_at_first_sample(drift), "ok"
    source = "sound+lighter" if note.startswith("lighter") else "sound"
    with ThreadPoolExecutor(max(1, len(presses))) as pool:
        heard = list(pool.map(lambda p: lighter.heard_at(measured.sound, p, (p.t0 - start) / (1 + drift * 1e-6)), presses))
    heard = max((h for h in heard if h), key=lambda h: h.strength, default=None)
    if heard and heard.strength >= 1.3:
        source = "sound+lighter"
        note += f"; lighter heard ({heard.strength:.1f}x, " + (f"{1000 * heard.error:+.0f} ms)" if heard.exact
                                                              else "too faint for exact timing)")
    elif heard:
        note += "; lighter not audible"
    if ahead is not None and clock is not None and abs(k.start - clock - ahead) > HINT_REACH_S:
        verdict, note = "check", note + "; far from the time in its file name"
    return result(start, verdict, source, note)
