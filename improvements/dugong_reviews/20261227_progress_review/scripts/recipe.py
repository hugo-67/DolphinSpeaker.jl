"""How the naming step of versions 2 and 3 is taught. The only annotation it uses are April's marks of dugong calls.

  marked calls      are dugongs. They are also taught about an octave higher, and with dolphins around them. Version 3: also among fish and people
  unmarked sounds   of the dugong site count partly as calls, by the chance that a first model gives them (Elkan and Noto 2008)
  other places      nothing there is a dugong. In a whistling stretch it is a dolphin, elsewhere a first model says how much of it is one
  single sounds     a few sounds of a whistling stretch laid over April recordings are dolphins, too. Version 3: and a few voices and fish are nothing

So the model cannot go by company alone: a run of high calls need not be dolphins, dolphins do not always come in a crowd, and a
dugong may call among them. teach.py runs this for each date and place held out.
"""
from common import *

OTHER, DUGONG, DOLPHIN = N.OTHER, N.DUGONG, N.DOLPHIN
INDEX = {n: i for i, n in enumerate(MEASURED)}
VISITS = 80                                                           # over how many April recordings single sounds are laid
MANY, SHARE, LOW = 10, 0.4, np.log2(4000)                             # a whistling stretch: so many sounds within a minute, and this share of them above 7 kHz
CROWD = 100                                                           # sounds that are no whistles, for a recording to serve as company of fish or people
# Weight of the copies of marked calls, as a share of the marked calls: an octave higher, among dolphins, among fish and people.
# Weight of all single whistles, and of all single voices and fish. other: how much more every sound of another place counts that is no whistle.
# most: sounds taken from one recording. low: the lower whistles of Irrawaddy dolphins count as whistling, too
VERSION2 = dict(higher=0.05, among=0.05, crowd=0, whistles=100, voices=0, other=1, most=None, low=False)
VERSION3 = dict(higher=0.2, among=0.3, crowd=0.1, whistles=200, voices=200, other=6, most=800, low=True)

own = lambda m: np.concatenate((m[:, :OWN], m[:, SIDE]), 1)                                              # what a sound is by itself, without its company


def whistling(m, low=False):
    """Which sounds are in a whistling stretch: 60 to 97% of a meeting with humpback dolphins, 8% of April (most of it in the two busy recordings of 13 April).

    low: a crowd around 4 kHz and higher counts, too. Only for trips with dolphins: Irrawaddy dolphins whistle at 4 to 6 kHz, but elsewhere this could be dugongs or fish.
    """
    return (np.expm1(m[:, INDEX["n60"]]) >= MANY) & ((m[:, INDEX["high60"]] >= SHARE) | (m[:, INDEX["pitch60"]] >= LOW) & low)


def octave_up(x, w, seed=1):
    """Each call twice more, 0.8 to 1.25 octaves up, together with everything around it."""
    rng, z = np.random.default_rng(seed), np.repeat(x, 2, 0)
    d = rng.uniform(0.8, 1.25, len(z)).astype(z.dtype)
    for n in ("log_f", "log_fmin", "log_fmax", "pitch60", "pitch600"):
        z[:, INDEX[n]] += d
    for s in (60, 600):
        h, up = z[:, INDEX[f"high{s}"]], z[:, INDEX[f"pitch{s}"]] > around.HIGH
        z[:, INDEX[f"high{s}"]] = np.where(up, np.maximum(h, rng.uniform(0.6, 1, len(z))), h)
    return z, np.repeat(w, 2) / 2


def in_company(guests, hosts, only):
    """The measurements of some guests when both sets of sounds are heard together. Each set: `own` measurements, start, end."""
    x, a, b = (np.concatenate(v) for v in zip(guests, hosts))
    g, new = guests[0][only], x.shape[1] > OWN                         # version 2 did not know what sounds beside a line
    return np.concatenate((g[:, :OWN], T.setting([dict(start=s, end=e) for s, e in zip(a, b)], x, only), around.surroundings(x, a, b, only), g[:, OWN:], *([beside.company(x[:, OWN], a, b, only)] if new else [])), 1)


def repeated(h, m, keep, shift, until):
    """The kept sounds of a recording, moved in time and repeated end to end until this second."""
    long = float(h["seconds"])
    k = np.arange(-1, int(until / long) + 2)[:, None] * long - shift
    return np.tile(own(m)[keep], (len(k), 1)), (h["start"][keep] + k).ravel(), (h["end"][keep] + k).ravel()


def with_others(d, x, marked, hosts, rng):
    """Marked calls with others around them: every April recording laid over one of the hosts, twice. Returns the rows, and which marked call each is.

    hosts: recordings, each (what was heard, its measurements, which of its sounds are company).
    """
    rows, which = [], []
    for _ in range(2):
        for r in np.unique(d["rec"][marked]):
            i = np.flatnonzero(d["rec"] == r)
            h, m, those = hosts[rng.integers(len(hosts))]
            only = np.flatnonzero(marked[i])
            rows.append(in_company((own(x[i]), d["start"][i], d["end"][i]), repeated(h, m, those, rng.uniform(0, float(h["seconds"])), d["end"][i].max()), only))
            which.append(i[only])
    return np.concatenate(rows), np.concatenate(which)


def singly(d, x, usable, hosts, rng, total):
    """A few of the hosts' sounds, 0.3 to 15%, laid over an April recording, where they have no company of their kind. Returns the rows and their weight."""
    rows, load, recs = [], [], np.unique(d["rec"][usable])
    for _ in range(VISITS):
        h, m, those = hosts[rng.integers(len(hosts))]
        z = np.flatnonzero(those)
        z = z[rng.random(len(z)) < np.exp(rng.uniform(np.log(0.003), np.log(0.15)))]
        i, shift = np.flatnonzero(d["rec"] == recs[rng.integers(len(recs))]), rng.uniform(0, 3000)
        if len(z):
            a = (h["start"][z] + shift) % 3000
            rows.append(in_company((own(m)[z], a, a + h["end"][z] - h["start"][z]), (own(x[i]), d["start"][i], d["end"][i]), np.arange(len(z))))
            load.append(np.full(len(z), len(z) ** -0.5))
    load = np.concatenate(load)
    return np.concatenate(rows), load * total / load.sum()


def teach(held, elsewhere, higher, among, crowd, whistles, voices, other, most, low, seed=0):
    """Models and the chirp-or-trill rule, without the April date `held` ("final": all dates).

    elsewhere: recordings without dugongs, each (what the tool heard, its measurements, weight of each sound, is it a meeting with dolphins).
    The width of its measurements decides what the model learns from: version 2 did not know what sounds beside a line.
    The other numbers: see VERSION2 and VERSION3.
    """
    d = april("april_b")
    x, y, g = np.concatenate((N.matrix(d["t"]), d["t"]["around"], d["t"]["beside"]), 1)[:, :elsewhere[0][1].shape[1]], N.target(d["t"]), d["group"]
    w, use, rng = N.weights(d["t"], y), (y >= 0) & (g != held), np.random.default_rng(seed + 2)
    whistle = [whistling(m, low and meeting) for _, m, _, meeting in elsewhere]
    meetings = [(h, m, q) for (h, m, _, meeting), q in zip(elsewhere, whistle) if meeting and q.any()]
    loud = [(h, m, ~q) for (h, m, _, _), q in zip(elsewhere, whistle) if (~q).sum() >= CROWD]                # fish, people
    company, single = [], []                                          # (rows, which marked call each is, weight), and (rows, class, weight)
    for hosts, share, total, kind in ((meetings, among, whistles, DOLPHIN), (loud, crowd, voices, OTHER)):
        if share:
            company.append((*with_others(d, x, use & (y == 1), hosts, rng), share))
        if total:
            rows, load = singly(d, x, use, hosts, rng, total)
            single.append((rows, kind, load))

    def fit(bags, *parts):
        """parts: (rows, class, weight)"""
        a, c, l = (np.concatenate(v) for v in zip(*[(r, np.broadcast_to(k, len(r)), v) for r, k, v in parts]))
        keep = l > 1e-3
        return [N.trees(s + seed).fit(a[keep], c[keep], sample_weight=l[keep]) for s in range(bags)]

    def copies(marked):
        up, up_w = octave_up(x[marked], w[marked], seed + 1)
        return (up, DUGONG, up_w * higher), *((rows[q], DUGONG, w[which[q]] / 2 * share) for rows, which, share in company for q in [marked[which]]), *single

    def some(m):
        """Enough of a long recording. What is left stands for the rest."""
        return np.sort(rng.choice(len(m), most, replace=False)) if most and len(m) > most else np.arange(len(m))

    chance = lambda models, rows: np.mean([m.predict_proba(rows) for m in models], 0)
    m, l, sure = (np.concatenate(v) for v in zip(*[(m[i], load[i] * len(m) / len(i), q[i]) for (_, m, load, _), q in zip(elsewhere, whistle) for i in [some(m)]]))
    l = np.where(sure, l, l * other)
    first = fit(2, (x[use], y[use], w[use]), (m[sure], DOLPHIN, l[sure]), *copies(use & (y == 1)))
    part = chance(first, m[~sure])[:, DOLPHIN]
    others = (m[sure], DOLPHIN, l[sure]), (m[~sure], OTHER, l[~sure] * (1 - part)), (m[~sure], DOLPHIN, l[~sure] * part)
    p = np.full(len(x), np.nan)
    for f in np.unique(g[use]):                                       # each date by a model of the other dates
        a, q = use & (g != f), use & (g == f)
        p[q] = chance(fit(2, (x[a], y[a], w[a]), *others, *copies(a & (y == 1))), x[q])[:, DUGONG]
    marked, free = use & (y == 1), use & (y == 0)
    rate = np.median(p[marked])                                       # how often a call gets marked
    share = np.clip((1 - rate) / rate * p / (1 - p + 1e-9), 0, 1)[free]
    models = fit(6, (x[marked], DUGONG, w[marked]), (x[free], DUGONG, share), (x[free], OTHER, 1 - share), *others, *copies(marked))
    kind, q = N.logistic(), np.isin(d["word"], KINDS) & (g != held)
    kind.fit(x[q], d["word"][q] == "trill")
    return models, kind, int(q.sum())
