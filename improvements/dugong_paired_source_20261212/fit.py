"""Fit the matched ordinary and paired objectives on the same deterministic samples."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from project import ART, CFG, GROUPS, HERE, KINDS, SAMPLES, SR, digest, dump, inputs, stable_seed, verify_or_write
from render import Pool, TREATMENTS, pick_tree, render
from separator import Separator, amp, roi_logits

ARMS = ("ordinary", "paired")
CONFIG = CFG["fit"]


def makeshift_roi(rng, box):
    a, b, low, high = box
    shift = rng.uniform(-.16, .16) * (b-a)
    scale = rng.uniform(.82, 1.19)
    middle = (a+b)/2 + shift
    freq_shift = rng.uniform(-.14, .14)*(high-low)
    return (max(0, middle-scale*(b-a)/2), min(SAMPLES, middle+scale*(b-a)/2),
            max(0, low+freq_shift), min(SR/2, high+freq_shift))


def main_source_receipts():
    names = ("protocol.json", "PROTOCOL.md", "project.py", "prepare.py", "render.py", "separator.py", "fit.py")
    return {name: digest(HERE/name) for name in names}


def allowed_other(kind, key, start, mark):
    lo, hi = start + mark[0], start + mark[1]
    other = KINDS[1-kind]
    return not any(r["disposition"] == other and r["stop_sample"] > lo and r["start_sample"] < hi
                   for r in inputs()[1][key])


def make_batch(pool, rotation, step):
    rng = np.random.default_rng(stable_seed("train", rotation, step))
    size = CONFIG["batch"]
    signals = [[] for _ in range(6)]
    natural_type, inserted_type, natural_box, insertion_box, weak_box = [], [], [], [], []
    weak_mask, natural_other, inserted_other, confidence, lineage = [], [], [], [], []
    classes = rng.permutation(np.resize(np.arange(2), size))
    for idx, cls in enumerate(classes):
        n = pick_tree(pool.natural, int(classes[-1-idx]), rng)
        tree = pool.intermittent if cls == 1 and pool.intermittent and rng.random() < .20 else pool.donor
        d = pick_tree(tree, int(cls), rng)
        b = pool.recipient(d, rng, rng.random() < CFG["render"]["overlap_probability"])
        t = TREATMENTS[int(rng.integers(len(TREATMENTS)))]
        bed, source, control, box, weight, info = render(d, b, rng, t)
        natural_gain = min(float(10**(rng.uniform(-7, 7)/20)), .96/max(np.max(abs(n.wave)), .001))
        for bucket, wave in zip(signals, (n.wave*natural_gain, bed, bed+source, bed+control, source, control)):
            bucket.append(wave)
        locate = makeshift_roi(rng, box)
        natural_mark = makeshift_roi(rng, n.box)
        absent_mark = b.meta["box"] if b.meta["kind"] == "confuser" else locate
        natural_type.append(n.kind)
        inserted_type.append(d.kind)
        natural_box.append(natural_mark)
        insertion_box.append(locate)
        weak_box.append(absent_mark)
        weak_mask.append(b.meta["weak"])
        natural_other.append(allowed_other(n.kind, n.key, n.meta["start"], natural_mark))
        inserted_other.append(b.meta["weak"])
        confidence.append(weight)
        lineage.append(dict(**info, natural=n.key, natural_group=n.group,
                            natural_selection=n.meta["row"]["selection"],
                            natural_start=n.meta["start"], natural_encounter=n.meta["encounter"],
                            interrupted_donor=d.kind == 1 and d.meta["interrupted"],
                            donor_encounter=d.meta["encounter"], bed_calibrated_box=b.meta["box"],
                            recipient_reference=b.meta.get("recipient_reference")))
        assert d.key != b.key and {n.group, d.group, b.group} <= set(pool.groups)
    def asarray(items, dtype=np.float32):
        return np.ascontiguousarray(np.asarray(items, dtype=dtype))
    features = [asarray(signals), asarray(natural_type, np.int64), asarray(inserted_type, np.int64),
                asarray(natural_box), asarray(insertion_box), asarray(weak_box),
                asarray(weak_mask), asarray(natural_other), asarray(inserted_other), asarray(confidence)]
    return features, lineage


def training_spectra(model, waves):
    _, batch, samples = waves.shape
    with torch.no_grad():
        actual = model.stft(waves[:4].reshape(-1, samples))
        # Use the same STFT and clock for the exact wave additions.
        intervention = model.stft(waves[4:].reshape(-1, samples)).unflatten(0, (2, batch))
    return actual, intervention


def soft_absence(logits, weights):
    # Smoothly capped penalty so ambiguous beds cannot dominate a batch.
    bounded = 3.0 * torch.tanh(F.softplus(logits)/3.0)
    return (bounded * weights).mean()


def relative_error(delta, exact, support=None):
    error = (delta-exact).abs().square()
    if support is not None:
        error = error * support
    ratio = error.sum((-1, -2)) / exact.abs().square().sum((-1, -2)).clamp_min(1e-7)
    return (ratio+1e-4).sqrt()


def objectives(model, actual, interventions, meta, paired):
    natural_kind, source_kind, natural_box, insert_box, weak_box, weak, other_natural, other_mix, confidence = meta
    batch = len(confidence)
    which = torch.arange(batch, device=actual.device)
    with amp(actual.device):
        prediction = model.spectrum_outputs(actual)
    n, b, m, c = prediction.unflatten(0, (4, batch))[:, :, :2]
    nscore = roi_logits(n, natural_box)
    mscore = roi_logits(m, insert_box)
    bscore = roi_logits(b, weak_box)
    cscore = roi_logits(c, insert_box)
    natural_true, mix_true = nscore[which, natural_kind], mscore[which, source_kind]
    raw_box = (F.softplus(-natural_true).mean() + (F.softplus(-mix_true)*confidence).mean()) / 2
    weak_absence = soft_absence(bscore, weak[:, None])
    opposite = (soft_absence(nscore[which, 1-natural_kind], other_natural) +
                soft_absence(mscore[which, 1-source_kind], other_mix)) / 2
    order = (F.softplus(1+cscore[which, source_kind]-mix_true)*weak).mean()
    box_loss = raw_box + CONFIG["weak_unlabelled"]*weak_absence + .22*opposite
    box_loss = box_loss + CONFIG["ordinary_sham_order_weight"]*order
    if not paired:
        return box_loss, torch.stack((box_loss.detach(), raw_box.detach()))
    source, nuisance = interventions
    extracted = model.decompose(actual[batch:], prediction[batch:]).unflatten(0, (3, batch))
    receptor, inserted, challenged = extracted
    delta = inserted-receptor
    target = delta[which, source_kind]
    opposite_delta = delta[which, 1-source_kind]
    # Supported bins carry the fidelity loss while off-source changes still cost error.
    power = source.abs()
    support = power >= .03*power.amax(dim=(-1, -2), keepdim=True)
    weights = torch.where(support, 1., CONFIG["delta_outside_weight"])
    call_loss = (relative_error(target, source, weights) * confidence).mean()
    norm = source.abs().square().sum((-1, -2)).clamp_min(1e-7)
    interference = ((opposite_delta.abs().square().sum((-1, -2))/norm+1e-4).sqrt()).mean()
    norm_n = nuisance.abs().square().sum((-1, -2)).clamp_min(1e-7)
    invariant = (((challenged-receptor).abs().square().sum((-1, -2))/norm_n[:, None]+1e-4).sqrt()).mean()
    loss = (box_loss + CONFIG["call_delta"]*call_loss + CONFIG["other_delta"]*interference
            + CONFIG["nuisance_delta"]*invariant)
    return loss, torch.stack([x.detach() for x in (loss, raw_box, call_loss, interference, invariant)])


def save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".partial")
    torch.save(state, pending)
    pending.replace(path)


def restore(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = Separator().to(device, memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint["recipe"]


def smoke(device):
    seed = 13
    torch.manual_seed(seed)
    model = Separator().to(device, memory_format=torch.channels_last)
    size = CONFIG["batch"]
    waves = torch.rand((6, size, SAMPLES), device=device) * .009
    waves[2] = waves[1] + waves[4]
    waves[3] = waves[1] + waves[5]
    actual, interventions = training_spectra(model, waves)
    boxes = torch.tensor([[1220, 4500, 1600, 2500]]*size, device=device, dtype=torch.float32)
    cls = torch.arange(size, device=device) % 2
    ones = torch.ones(size, device=device)
    meta = cls, cls, boxes, boxes, boxes, ones, ones, ones, ones
    for paired in (False, True):
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.monotonic()
        loss, diagnostics = objectives(model, actual, interventions, meta, paired)
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        print(f"{paired=}: {diagnostics.tolist()} {time.monotonic()-start:.3f}s", flush=True)
        assert torch.isfinite(loss).item()
        assert all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)


def rotation_fit(rotation, device):
    fit, cal = CFG["split"][rotation]
    dest = ART / "fit" / rotation
    recipe = dict(rotation=rotation, training_groups=fit, calibration_group=cal, held_group=rotation,
                  seed=stable_seed("initialization", rotation) % (2**63-1), settings=CONFIG,
                  sources=main_source_receipts(), input_receipt_sha256=digest(ART/"banks"/"inputs.json"),
                  torch=str(torch.__version__), device=str(device))
    final = dest / "finished.json"
    if final.exists():
        verify_or_write(dest/"recipe.json", recipe)
        from project import read
        expected = {a: digest(dest/f"{a}.pt") for a in ARMS}
        if read(final)["checkpoint_sha256"] != expected:
            raise ValueError(f"Final fit checkpoint drift for {rotation}")
        print(f"{rotation} reused frozen checkpoints", flush=True)
        return
    pool = Pool(rotation)
    verify_or_write(dest/"recipe.json", recipe)
    verify_or_write(dest/"data.json", json.loads(json.dumps(pool.receipt)))
    torch.manual_seed(recipe["seed"])
    first = Separator().to(device, memory_format=torch.channels_last)
    models = (first, deepcopy(first))
    optimizers = [torch.optim.AdamW(m.parameters(), lr=CONFIG["learning_rate"], weight_decay=.01,
                                    fused=device.type == "cuda") for m in models]
    checkpoint = dest/"resume.pt"
    first_step, all_losses, counters, lineage_digest = 0, [], Counter(), "initial"
    if checkpoint.exists():
        resume = torch.load(checkpoint, map_location=device, weights_only=True)
        for model, optimizer, weights, optimizer_state in zip(
                models, optimizers, resume["weights"], resume["optimizers"], strict=True):
            model.load_state_dict(weights)
            optimizer.load_state_dict(optimizer_state)
        first_step = resume["step"]
        all_losses, counters = resume["trace"], Counter(resume["counts"])
        lineage_digest = resume["lineage_digest"]
    steps = CONFIG["steps"]
    print(f"{rotation} train {fit} -> calibration {cal}; starting at {first_step}/{steps}", flush=True)
    started = time.monotonic()
    window = []
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(make_batch, pool, rotation, first_step) if first_step < steps else None
        for step in range(first_step, steps):
            values, lineage = future.result()
            if step+1 < steps:
                future = worker.submit(make_batch, pool, rotation, step+1)
            if step < 2:
                dump(dest/f"render_batch_{step}.json", lineage)
            counters.update(f"recipient:{x['recipient_kind']}" for x in lineage)
            counters.update(f"donor:{x['donor_encounter']}" for x in lineage)
            counters.update(f"donor_group:{x['donor_group']}" for x in lineage)
            counters.update(f"treatment:{x['treatment']}" for x in lineage)
            counters["interrupted_trill"] += sum(x["interrupted_donor"] for x in lineage)
            token = json.dumps(lineage, sort_keys=True).encode()
            lineage_digest = hashlib.sha256(lineage_digest.encode() + token).hexdigest()
            waves, *meta = [torch.from_numpy(x).to(device) for x in values]
            actual, interventions = training_spectra(first, waves)
            status = []
            frac = (step+1)/steps
            factor = CONFIG["end_lr_fraction"]+(1-CONFIG["end_lr_fraction"])*(.5+.5*math.cos(frac*math.pi))
            factor *= min(1., (step+1)/60)
            for arm, model, optimizer in zip(ARMS, models, optimizers, strict=True):
                optimizer.param_groups[0]["lr"] = CONFIG["learning_rate"]*factor
                optimizer.zero_grad(set_to_none=True)
                loss, report = objectives(model, actual, interventions, meta, arm == "paired")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                status.append(torch.cat((report, norm.detach()[None])))
            window.append(torch.cat(status))
            if step == 0 or (step+1) % 100 == 0 or step+1 == steps:
                losses = torch.stack(window).mean(0).cpu().numpy()
                if not np.isfinite(losses).all():
                    raise ValueError(f"Non-finite training loss {rotation}/{step+1}: {losses}")
                entry = dict(step=step+1, ordinary=losses[:3].tolist(), paired=losses[3:].tolist())
                all_losses.append(entry)
                elapsed = time.monotonic()-started
                print(f"{rotation} {step+1}/{steps} {elapsed:.1f}s O={entry['ordinary']} P={entry['paired']}",
                      flush=True)
                window.clear()
            if (step+1) % 100 == 0 or step+1 == steps:
                save(checkpoint, dict(weights=[m.state_dict() for m in models],
                                      optimizers=[o.state_dict() for o in optimizers], step=step+1,
                                      lineage_digest=lineage_digest, trace=all_losses, counts=dict(counters)))
    for arm, model in zip(ARMS, models, strict=True):
        save(dest/f"{arm}.pt", dict(weights=model.state_dict(), recipe=recipe, arm=arm))
    dump(final, dict(checkpoint_sha256={a: digest(dest/f"{a}.pt") for a in ARMS}, steps=steps,
                     cumulative_batch_lineage_sha256=lineage_digest, observations=dict(counters), trace=all_losses,
                     peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None))
    checkpoint.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotation", choices=GROUPS, nargs="+", default=GROUPS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(3)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    if args.smoke:
        smoke(device)
    else:
        for rotation in args.rotation:
            rotation_fit(rotation, device)


if __name__ == "__main__":
    main()
