"""Rotation-safe sampling and matched additive treatments."""
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy import fft, signal

from project import ART, CFG, GROUPS, KINDS, SAMPLES, SR, digest, inputs, read, stable_seed

TREATMENTS = ("flank_mask", "phase_scramble", "synthetic_nuisance")


@dataclass(frozen=True)
class Natural:
    key: str
    wave: np.ndarray
    meta: dict
    box: tuple
    kind: int
    group: str


@dataclass(frozen=True)
class Donor:
    key: str
    stem: np.ndarray
    sham: np.ndarray
    meta: dict
    kind: int
    group: str


@dataclass(frozen=True)
class Bed:
    key: str
    wave: np.ndarray
    meta: dict
    group: str


def load(directory, key):
    base = ART / "banks" / directory / key
    meta, array_path = base.with_suffix(".json"), base.with_suffix(".npz")
    doc = read(meta)
    if doc["arrays_sha256"] != digest(array_path):
        raise ValueError(f"Cache checksum drift: {array_path}")
    return doc, np.load(array_path, allow_pickle=False)


def index_tree(items):
    tree = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for item in items:
        tree[item.kind][item.group][item.meta["encounter"]].append(item)
    return {k: {g: tuple(tuple(items) for _, items in sorted(encounters.items()))
                for g, encounters in groups.items()} for k, groups in tree.items()}


def pick_tree(tree, kind, rng):
    groups = tree[kind]
    encounters = groups[sorted(groups)[rng.integers(len(groups))]]
    items = encounters[rng.integers(len(encounters))]
    return items[rng.integers(len(items))]


def interrupted_envelope(wave):
    size = SR // 200
    full = len(wave) // size
    if full < 24:
        return False
    level = np.sqrt(np.mean(wave[:full*size].reshape(full, size)**2, axis=1))
    high = np.quantile(level, .85)
    if high <= 1e-7:
        return False
    quiet = level < .24*high
    changes = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    return any(b-a >= 5 and a >= 5 and b+5 <= full
               and np.count_nonzero(level[a-5:a] > .42*high) >= 3
               and np.count_nonzero(level[b:b+5] > .42*high) >= 3
               for a, b in zip(changes[::2], changes[1::2], strict=True))


class Pool:
    def __init__(self, rotation, role="fit"):
        fit, cal = CFG["split"][rotation]
        groups = fit if role == "fit" else rotation if role == "held" else cal
        if role not in ("fit", "held", "cal"):
            raise ValueError(role)
        self.groups = groups
        self.role = role
        inventory, _ = inputs()
        naturals, donors, bed_lists, selection = [], [], defaultdict(lambda: defaultdict(list)), []
        for key, identity in inventory.items():
            group = identity["group"]
            if group not in groups or not identity["frames"]:
                continue
            source_doc, packed = load("source", key)
            assert source_doc["key"] == key and source_doc["group"] == group
            with packed:
                waves = packed["natural"]
                for item, wave in zip(source_doc["natural"], waves, strict=True):
                    naturals.append(Natural(key, wave, item, tuple(item["box"]),
                                            KINDS.index(item["row"]["disposition"]), group))
                offsets, stems, shams = packed["offsets"], packed["stem"], packed["sham"]
                owner = defaultdict(list)
                for entry in source_doc["estimates"]:
                    if entry["reason"] == "usable":
                        kind = entry["row"]["disposition"]
                        a, b = offsets[entry["stem_id"]:entry["stem_id"]+2]
                        entry = dict(entry, interrupted=entry["interrupted"] or
                                     (kind == "trill" and interrupted_envelope(stems[a:b])))
                        owner[(entry["encounter"], kind)].append(entry)
                for (encounter, kind), entries in sorted(owner.items()):
                    seed = stable_seed("cap", encounter, kind)
                    order = np.random.default_rng(seed).permutation(len(entries))
                    # Preserve an interrupted trill when capping a dense encounter.
                    if kind == "trill" and any(item["interrupted"] for item in entries):
                        first = next(i for i in order if entries[i]["interrupted"])
                        order = np.r_[first, order[order != first]]
                    for i in order[:CFG["source"]["max_per_type_encounter"]]:
                        entry = entries[i]
                        j = entry["stem_id"]
                        a, b = offsets[j:j+2]
                        selection.append((key, entry["row"]["selection"], kind, group, encounter))
                        donors.append(Donor(key, stems[a:b], shams[a:b], entry, KINDS.index(kind), group))
            names = ["random"]
            if role == "fit":
                partner, = set(fit) - {group}
                names.append(partner)
            for name in names:
                job, packed = load(f"beds/{name}", key)
                assert job["group"] == group and job["key"] == key
                assert job["generator"] == (None if name == "random" else name)
                if job["generator"] is not None:
                    assert set(job["generator"] + group) == set(fit)
                    assert not set(job["generator"] + group) & set(rotation+cal)
                with packed:
                    waves = packed["wave"]
                for item, wave in zip(job["centers"], waves, strict=True):
                    bed_lists[item["kind"]][group].append(Bed(key, wave, item, group))

        self.natural = index_tree(naturals)
        self.donor = index_tree(donors)
        self.intermittent = index_tree(x for x in donors if x.kind == 1 and x.meta["interrupted"])
        self.beds = bed_lists
        for kind in range(2):
            if kind not in self.natural or kind not in self.donor:
                raise ValueError(f"Missing {KINDS[kind]} in {rotation}/{role}")
        self.receipt = dict(
            role=role, rotation=rotation, groups=groups,
            natural_tiles=dict(Counter(f"{x.group}/{KINDS[x.kind]}" for x in naturals)),
            donor_entries=dict(Counter(f"{x.group}/{KINDS[x.kind]}" for x in donors)),
            donor_ids=selection,
            interrupted_donor_ids=[(x.key, x.meta["row"]["selection"], x.group, x.meta["encounter"])
                                   for x in donors if x.kind == 1 and x.meta["interrupted"]],
            donor_recordings=sorted({x.key for x in donors}),
            natural_recordings=sorted({x.key for x in naturals}),
            recipients={k: {g: dict(clips=len(v), files=sorted({x.key for x in v}))
                            for g, v in groups.items()} for k, groups in bed_lists.items()})

    def recipient(self, donor, rng, overlap):
        if overlap:
            for _ in range(100):
                n = pick_tree(self.natural, rng.integers(2), rng)
                if n.key != donor.key:
                    return Bed(n.key, n.wave, dict(start=n.meta["start"], kind="overlap",
                                                   box=n.box, weak=False,
                                                   recipient_reference=n.meta["row"]["selection"],
                                                   recipient_type=KINDS[n.kind]), n.group)
            raise ValueError("No distinct positive recipient")
        methods = sorted(self.beds)
        method = methods[rng.integers(len(methods))]
        pools = self.beds[method]
        for _ in range(100):
            group = sorted(pools)[rng.integers(len(pools))]
            candidates = pools[group]
            bed = candidates[rng.integers(len(candidates))]
            if bed.key != donor.key:
                return bed
        raise ValueError("No distinct random or confuser recipient")


def band_rms(wave, lo, hi):
    if not len(wave):
        return 0.
    x = fft.rfft(wave)
    f = fft.rfftfreq(len(wave), 1/SR)
    band = (f >= lo) & (f <= hi)
    if not band.any():
        band[np.argmin(abs(f-(lo+hi)/2))] = True
    return float(np.linalg.norm(x[band]) * np.sqrt(2) / len(wave))


def scale_to(wave, level, lo, hi):
    return wave * (level / max(band_rms(wave, lo, hi), 1e-7))


def scrambled(wave, rng):
    spec = fft.rfft(wave)
    phase = rng.uniform(-np.pi, np.pi, len(spec))
    phase[0] = np.angle(spec[0])
    if len(wave) % 2 == 0:
        phase[-1] = np.angle(spec[-1])
    return fft.irfft(abs(spec)*np.exp(1j*phase), len(wave)).astype(np.float32)


def nuisance(length, low, high, rng, broadband=None):
    """A nonbiological intervention with a shared envelope and varying spectral shape."""
    t = np.arange(length) / SR
    broadband = (rng.random() < .55) if broadband is None else broadband
    if broadband:
        waves = rng.standard_normal(length)
        cutoff = [max(60, low*.32), min(SR/2-100, high*2.6)]
        sos = signal.butter(2, cutoff, btype="bandpass", fs=SR, output="sos")
        waves = signal.sosfilt(sos, waves)
    else:
        tone = rng.uniform(low, high)
        side = rng.uniform(20, 90)
        waves = np.sin(2*np.pi*tone*t + rng.uniform(-np.pi, np.pi))
        waves += .32*np.sin(2*np.pi*(tone+side)*t + rng.uniform(-np.pi, np.pi))
    if broadband or rng.random() < .5:
        modulation = np.zeros(length)
        for _ in range(rng.integers(1, 5)):
            center = rng.uniform(0, t[-1])
            spread = rng.uniform(.002, min(.022, .3*t[-1]))
            modulation += np.exp(-.5*((t-center)/spread)**2)
        waves *= (.06 + modulation)
    return waves.astype(np.float32)


def render(donor, bed, rng, treatment, snr_db=None):
    cfg = CFG["render"]
    row = donor.meta["row"]
    low, high = row["low_hz"], row["high_hz"]
    max_length = round(CFG["source"]["max_insert_s"] * SR)
    length = min(len(donor.stem), max_length)
    offset = 0
    if length < len(donor.stem):
        # Sample a real contiguous section, including gaps, with a minimum signal norm.
        options = np.rint(np.linspace(0, len(donor.stem)-length, 9)).astype(int)
        energies = np.array([np.linalg.norm(donor.stem[i:i+length]) for i in options])
        offset = int(rng.choice(options[energies >= energies.max()*.20]))
    extracted = donor.stem[offset:offset+length].copy()
    if treatment == "phase_scramble":
        control = scrambled(extracted, rng)
    elif treatment == "flank_mask":
        control = donor.sham[offset:offset+length].copy()
    elif treatment == "synthetic_nuisance":
        control = nuisance(length, low, high, rng)
    else:
        raise ValueError(treatment)
    fade = min(int(rng.uniform(*cfg["fade_ms"])*SR/1000), length//4)
    envelope = np.ones(length, np.float32)
    envelope[:fade] = np.sin(np.linspace(0, np.pi/2, fade)) ** 2
    envelope[-fade:] = envelope[:fade][::-1]
    tilt = rng.uniform(-.28, .28)
    polarity = rng.choice([-1, 1])
    filt = np.asarray([1-tilt, 0, tilt], np.float32)
    extracted = signal.lfilter(filt, [np.float32(1)], extracted) * envelope * polarity
    control = signal.lfilter(filt, [np.float32(1)], control) * envelope * polarity
    if bed.meta["kind"] in ("overlap", "confuser"):
        first, last = bed.meta["box"][:2]
        insert = int((first+last-length)//2 + (0 if bed.meta["kind"] == "overlap" else
                                              rng.integers(-length//4, length//4+1)))
        place = int(np.clip(insert, 0, SAMPLES-length))
    else:
        place = int(rng.integers(0, SAMPLES-length+1))
    wave = bed.wave.copy()
    band_low, band_high = max(65, low-70), min(SR/2-100, high+70)
    db = rng.uniform(*cfg["relative_band_rms_db"]) if snr_db is None else snr_db
    bed_level = band_rms(wave[place:place+length], band_low, band_high)
    level = max(3e-6, bed_level) * 10**(db/20)
    source, sham = np.zeros(SAMPLES, np.float32), np.zeros(SAMPLES, np.float32)
    source[place:place+length] = scale_to(extracted, level, band_low, band_high)
    sham[place:place+length] = scale_to(control, level, band_low, band_high)
    # Preserve exactly the same sample grid and scale in all three variants.
    gain = float(10**(rng.uniform(-6, 6)/20))
    gain = min(gain, .96/max(float(np.max(abs(wave)+np.maximum(abs(source), abs(sham)))), .001))
    wave *= gain
    source *= gain
    sham *= gain
    target_box = (place, place+length, low, high)
    confidence = float(np.clip(.45+.55*donor.meta["covered"], .50, 1.))
    info = dict(donor=donor.key, selection=row["selection"], donor_group=donor.group,
                recipient=bed.key, recipient_group=bed.group, recipient_kind=bed.meta["kind"],
                start=bed.meta["start"], source_crop_offset=offset, target_box=target_box,
                relative_band_db=float(db), level=float(level), bed_band_rms=bed_level,
                source_band_rms=band_rms(source[place:place+length], band_low, band_high)/gain,
                sham_band_rms=band_rms(sham[place:place+length], band_low, band_high)/gain,
                gain=gain, treatment=treatment)
    return wave, source, sham, target_box, confidence, info
