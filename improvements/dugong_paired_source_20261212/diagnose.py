"""Holdout interventions and owner-confirmed nuisance spot checks."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
import torch

from fit import ARMS, restore
from project import ARCHIVE, ART, CFG, GROUPS, HERE, KINDS, ROOT, SAMPLES, SR, audio, digest, dump, inputs, read, stable_seed
from render import Bed, Pool, TREATMENTS, band_rms, index_tree, nuisance, pick_tree, render, scale_to
sys.path.insert(0, str(HERE))
from scan import score_stream
from separator import amp, roi_logits


def metrics(delta, insertion):
    target = np.asarray(insertion, dtype=np.float64)
    d = np.asarray(delta, dtype=np.float64)
    power = max(float(np.dot(target,target)), 1e-20)
    relative = float(np.linalg.norm(d-target)/np.sqrt(power))
    gain = float(np.dot(d,target)/power)
    unexplained = float(np.linalg.norm(d-gain*target)/np.sqrt(power))
    return relative, gain, unexplained


def power_relative(delta, intervention):
    return float(np.linalg.norm(delta)/max(1e-10, np.linalg.norm(intervention)))


def protected_pools(pool, rng):
    natural = [x for groups in pool.natural.values() for encounters in groups.values()
               for encounter in encounters for x in encounter]
    donor = [x for groups in pool.donor.values() for encounters in groups.values()
             for encounter in encounters for x in encounter]
    positive_files = sorted({x.key for x in natural})
    donor_files = {k:{x.key for x in donor if x.kind == k} for k in (0,1)}
    possible = []
    for a,b in combinations(positive_files,2):
        pair = {a,b}
        if all(len(donor_files[k]-pair) >= 2 for k in (0,1)):
            places = [x for x in natural if x.key in pair]
            possible.append((len({x.kind for x in places}), set(pair)))
    if not possible:
        raise ValueError("No file-disjoint marked overlap diagnostic cohort")
    priority = max(x[0] for x in possible)
    qualified = [p for n,p in possible if n == priority]
    overlap_files = qualified[int(rng.integers(len(qualified)))]
    after = [x for x in donor if x.key not in overlap_files]
    donor_tree = index_tree(after)
    donor_keys = {x.key for x in after}
    random = [x for x in pool.beds["random"][pool.groups] if x.key not in donor_keys]
    marked = index_tree(x for x in natural if x.key in overlap_files)
    return donor_tree, marked, random, donor_keys, overlap_files


def make_examples(rotation):
    pool = Pool(rotation, "held")
    rng = np.random.default_rng(stable_seed("independent_interventions", rotation))
    donors, marked, random, donor_keys, overlap_files = protected_pools(pool, rng)
    jobs = []
    n = CFG["evaluation"]["diagnostic_trials_per_fold"]
    for i in range(n):
        kind = i % 2
        treatment = TREATMENTS[(i//2) % len(TREATMENTS)]
        level = (-6,0,6)[(i//6) % 3]
        overlap = i//18 % 4 == 3
        donor = pick_tree(donors, kind, rng)
        if overlap:
            subtype = sorted(marked)[int(rng.integers(len(marked)))]
            n = pick_tree(marked, subtype, rng)
            bed = Bed(n.key, n.wave, dict(start=n.meta["start"], kind="overlap", box=n.box, weak=False), n.group)
        else:
            bed = random[int(rng.integers(len(random)))]
        b,s,c,roi,_,info = render(donor, bed, rng, treatment, snr_db=level)
        first,last,lo,hi = roi
        pulse = np.zeros_like(b)
        pulse[first:last] = scale_to(nuisance(last-first, lo, hi, rng, broadband=True),
                                    band_rms(s[first:last], lo, hi), lo, hi)
        # Common scaling maintains waveform identity even when the synthetic peak is large.
        headroom = min(1., .98/max(.001, float(np.max(abs(b)+abs(s)+abs(c)+abs(pulse)))))
        b,s,c,pulse = [wave*headroom for wave in (b,s,c,pulse)]
        waves = np.stack((b,b+s,b+c,b+pulse,b+s+pulse))
        info.update(subtype=KINDS[kind], rotation=rotation, interrupted=donor.meta["interrupted"],
                    relative_source_to_pulse_band_db=0,
                    difference_max_abs=float(np.max(np.abs((waves[1]-b)-s))),
                    relative_rms_error_control=float(abs(info["sham_band_rms"]-info["source_band_rms"])/
                                                     max(info["source_band_rms"], 1e-8)))
        if bed.meta["kind"] == "overlap":
            a, e = bed.meta["box"][:2]
            info["annotated_time_overlap_ms"] = 1000 * max(0, min(e,last)-max(a,first))/SR
        assert bed.key not in donor_keys and bed.group == donor.group == rotation
        jobs.append((waves,s,c,pulse,np.asarray(roi,np.float32),kind,info))
    receipt = dict(pool.receipt, eligible_donor_recordings=sorted(donor_keys),
                   reserved_overlap_recordings=sorted(overlap_files),
                   eligible_random_recipient_recordings=sorted({b.key for b in random}))
    return jobs, receipt


@torch.inference_mode()
def evaluate(jobs, model, device, real_only=False):
    rows = []
    for offset in range(0,len(jobs),8):
        part = jobs[offset:offset+8]
        wave = torch.as_tensor(np.concatenate([x[0] for x in part]),device=device)
        box = torch.as_tensor(np.repeat(np.stack([x[4] for x in part]),5,axis=0),device=device)
        z = model.stft(wave)
        with amp(device):
            pred = model.spectrum_outputs(z)
        if real_only:
            pred[:,2:] = 0
        source = model.decompose(z,pred).flatten(0,1)
        comp = model.inverse(source, length=SAMPLES).reshape(len(part),5,2,SAMPLES).cpu().numpy()
        scores = expit(roi_logits(pred[:,:2],box).cpu().numpy()).reshape(len(part),5,2)
        for out, score, (_,s,c,pulse,roi,kind,info) in zip(comp,scores,part,strict=True):
            diff = out[1]-out[0]
            err,gain,other = metrics(diff[kind],s)
            challenge = out[2]-out[0]
            pulse_diff = out[3]-out[0]
            mixed_diff = out[4]-out[3]
            mixed_err,mixed_gain,_ = metrics(mixed_diff[kind],s)
            rows.append(dict(info, relative_target_l2=err, target_gain=gain, unidentified_target_energy=other,
                             opposite_leakage=power_relative(diff[1-kind],s),
                             sham_leakage=power_relative(challenge,c),
                             pulse_leakage=power_relative(pulse_diff,pulse),
                             pulse_overlap_relative_target_l2=mixed_err, pulse_overlap_target_gain=mixed_gain,
                             probability_dry=float(score[0,kind]), probability_mixed=float(score[1,kind]),
                             probability_sham=float(score[2,kind]), probability_pulse=float(score[3,kind]),
                             probability_pulse_and_call=float(score[4,kind]),
                             correct_insert_subtype=bool(score[1].argmax()==kind)))
    return rows


def owner_checks(models, device, root):
    export = ARCHIVE/"review"/"public"/"human_annotation"/"april-b409d89fc5282a9d-review.json"
    chosen = {"case-08":"water sound", "case-10":"water sound", "case-11":"diffuse noise",
              "case-19":"diffuse noise"}
    cases = read(export)["cases"]
    rows = []
    inv,_ = inputs()
    for case in cases:
        code = case["id"]
        if code not in chosen:
            continue
        key = case["file"]
        group = inv[key]["group"]
        item = case["box"]
        row = np.asarray([[item["start"]/SR, item["end"]/SR, item["low"], item["high"],
                           0., 0., (item["start"]+item["end"])/(2*SR), 0.]])
        with audio(key, root) as sound:
            scores = score_stream(sound, {a:row for a in ARMS}, {a:models[group,a] for a in ARMS}, device)
        cut = ART/"evaluation"/"calibration"/f"{group}.json"
        cuts = read(cut)["arms"] if cut.exists() else None
        report = {}
        for a in ARMS:
            v = expit(scores[a][0].astype(np.float64))
            report[a] = dict(probabilities=v.tolist(), f2_accept=bool(v.max() >= cuts[a]["f2"]["cutoff"]) if cuts else None)
        rows.append(dict(case=code, judgement=chosen[code], group=group, recording=key, scores=report,
                         acquisition_groups=list(GROUPS)))
    return dict(cases=rows, review_export_sha256=digest(export))


def summarize(rows):
    categories = defaultdict(list)
    for row in rows:
        for key in ("all", row["subtype"], row["treatment"], row["rotation"],
                    f'{row["subtype"]}/{row["rotation"]}', f'snr/{row["relative_band_db"]}',
                    row["recipient_kind"]):
            categories[key].append(row)
    summary = {}
    for key, observations in categories.items():
        columns = ("relative_target_l2","target_gain","opposite_leakage","sham_leakage","pulse_leakage",
                   "pulse_overlap_relative_target_l2","pulse_overlap_target_gain","probability_dry",
                   "probability_mixed","probability_sham","probability_pulse","probability_pulse_and_call")
        rows_new = {k: [float(np.quantile([r[k] for r in observations],q)) for q in (.10,.50,.90)]
                    for k in columns}
        rows_new["call_probability_lift"] = float(np.median([r["probability_mixed"]-r["probability_dry"]
                                                           for r in observations]))
        rows_new["sham_probability_lift"] = float(np.median([r["probability_sham"]-r["probability_dry"]
                                                           for r in observations]))
        rows_new["pulse_overlap_call_probability_lift"] = float(np.median(
            [r["probability_pulse_and_call"]-r["probability_pulse"] for r in observations]))
        rows_new["correct_insert_subtypes"] = sum(r["correct_insert_subtype"] for r in observations)
        summary[key] = dict(trials=len(observations), donor_recordings=len({r["donor"] for r in observations}),
                            recipient_recordings=len({r["recipient"] for r in observations}), **rows_new)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    parser.add_argument("--audio-root",type=Path,default=ROOT)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(3)
    all_rows, models, source = {a:[] for a in (*ARMS,"ordinary_real_mask")}, {}, {}
    for group in GROUPS:
        jobs, receipt = make_examples(group)
        source[group] = dict(pool=receipt, checkpoints={})
        for a in ARMS:
            path = ART/"fit"/group/f"{a}.pt"
            model, spec = restore(path, device)
            assert group not in spec["training_groups"] and group == spec["held_group"]
            models[group,a] = model
            source[group]["checkpoints"][a] = digest(path)
            all_rows[a].extend(evaluate(jobs,model,device))
            if a == "ordinary":
                all_rows["ordinary_real_mask"].extend(evaluate(jobs,model,device,real_only=True))
    output = dict(quantile_order=[.10,.50,.90], trials=all_rows,
                  groups={a:summarize(rows) for a,rows in all_rows.items()}, provenance=source,
                  owner_confirmed_cases=owner_checks(models,device,args.audio_root))
    dump(ART/"diagnostics"/"held_interventions.json",output)
    for a in all_rows:
        all = output["groups"][a]["all"]
        print(a,{k:all[k] for k in ("relative_target_l2","target_gain","opposite_leakage",
                                     "sham_leakage","pulse_overlap_relative_target_l2",
                                     "correct_insert_subtypes")},flush=True)


if __name__ == "__main__":
    main()
