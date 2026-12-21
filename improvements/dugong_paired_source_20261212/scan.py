"""Apply a fitted separator to a candidate pool or export continuous component audio."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.special import expit
import soundfile as sf
import torch

from project import ART, CFG, GROUPS, HERE, HOP, ROOT, SR, atomic_npz, audio, candidate_path, digest, dump, inputs, proposals, read, segment, verify_or_write
from fit import ARMS, restore
from separator import CONTEXT, amp, roi_logits

CORE = 1_250 * HOP
UNKNOWN_FRAMES = (1 << 63) - 1
# Previous driver differs only in how an undeclared sample count is checked.
UNCHANGED_NONEMPTY_SCAN = "cc7b2d410e1a38ff1dcd997abf117e1c123438c54feced4eac34c0bb753b970c"


def source_hashes():
    return {name: digest(HERE / name) for name in ("scan.py", "separator.py", "protocol.json")}


def validate_boxes(boxes, frames):
    if (boxes.ndim != 2 or boxes.shape[1] != 8 or not np.isfinite(boxes).all()
            or (len(boxes) and (np.any(boxes[:, 0] < 0) or np.any(boxes[:, 1]*SR > frames+.001)
                                or np.any(boxes[:, 1] <= boxes[:, 0])
                                or np.any(boxes[:, 3] <= boxes[:, 2])))):
        raise ValueError("Expected finite N × 8 detector boxes within the recording")


def cell_map(rows, core):
    result = defaultdict(list)
    for i, row in enumerate(rows):
        result[int((row[0]+row[1])*SR/(2*core))].append(i)
    return result


@torch.inference_mode()
def score_stream(stream, pools, models, device, core=CORE, batch=8):
    if core <= 0 or core % HOP or batch < 1:
        raise ValueError("Core must be positive, aligned to the STFT hop, with a positive batch")
    for boxes in pools.values():
        validate_boxes(boxes, stream.frames)
    values = {role: np.full((len(boxes), 2), np.nan, dtype=np.float32)
              for role, boxes in pools.items()}
    indices = {role: cell_map(boxes, core) for role, boxes in pools.items()}
    cells = sorted(set().union(*(m.keys() for m in indices.values())))
    if not cells:
        return values
    longest = max(np.max(boxes[:, 1]-boxes[:, 0], initial=0) for boxes in pools.values())
    halo = (CONTEXT + int(np.ceil(longest * SR / (2*HOP))) + 4) * HOP
    trunk = next(iter(models.values()))
    for first in range(0, len(cells), batch):
        chunk = cells[first:first+batch]
        starts = np.asarray(chunk, dtype=np.int64) * core - halo
        count = core + 2*halo
        # A single seek for neighboring cores. Avoid reading large holes between them.
        if starts[-1] - starts[0] <= batch*core:
            merged = segment(stream, int(starts[0]), int(starts[-1]-starts[0]+count))
            waves = np.stack([merged[a:a+count] for a in starts-starts[0]])
        else:
            waves = np.stack([segment(stream, int(a), count) for a in starts])
        wave = torch.from_numpy(waves).to(device)
        z = trunk.stft(wave)
        with amp(device):
            features = trunk.features(z)
            for role, boxes in pools.items():
                selected = [indices[role].get(j, []) for j in chunk]
                nums = np.fromiter(map(len, selected), dtype=int)
                if not nums.sum():
                    continue
                row_ids = np.concatenate([a for a in selected if a]).astype(int)
                b = np.repeat(np.arange(len(chunk)), nums)
                local = boxes[row_ids, :4].copy()
                local[:, :2] = local[:, :2]*SR - starts[b, None]
                local = torch.as_tensor(local, device=device, dtype=torch.float32)
                b_tensor = torch.as_tensor(b, device=device)
                logits = models[role].from_features(features)[:, :2]
                output = roi_logits(logits, local, b_tensor)
                values[role][row_ids] = output.cpu().numpy()
    if any(not np.isfinite(y).all() for y in values.values()):
        raise ValueError("Scoring omitted a box or produced non-finite logits")
    return values


@torch.inference_mode()
def waveform_components(stream, model, device, core=CORE):
    """Yield sample-aligned [chirp, trill, residual] blocks for a valid stream."""
    if core <= 0 or core % HOP:
        raise ValueError("Core must be positive and hop-aligned")
    halo = (CONTEXT+4)*HOP
    for first in range(0, stream.frames, core):
        samples = min(core, stream.frames-first)
        buf = segment(stream, first-halo, core+2*halo)
        wave = torch.from_numpy(buf).to(device)[None, :]
        z = model.stft(wave)
        with amp(device):
            logits = model.spectrum_outputs(z)
        source = model.decompose(z, logits)[0]
        components = model.inverse(source, length=len(buf))[:, halo:halo+samples].cpu().numpy()
        mixed = buf[halo:halo+samples]
        residual = mixed - components.sum(axis=0)
        yield np.column_stack((components.T, residual))


def score_path(rotation, group, key):
    return ART / "natural" / rotation / group / f"{key}.npz"


def item_spec(rotation, group, key, checkpoints):
    generator, cal = CFG["split"][rotation]
    if group not in (cal, rotation) or group in generator:
        raise ValueError("Raw scoring role crosses the fitting boundary")
    return dict(recording=key, frames=inputs()[0][key]["frames"], group=group, rotation=rotation,
                role="calibration" if cal == group else "held", sample_rate=SR, fits=generator,
                checkpoint_sha256=checkpoints[rotation], sources=source_hashes(),
                proposal_sha256=digest(candidate_path(generator, group, key)), core=CORE)


def predict_april(args, device):
    inventory, _ = inputs()
    models, checkpoints = {}, {}
    for rotation in args.rotation:
        path = ART/"fit"/rotation
        finished = read(path/"finished.json")
        checkpoints[rotation] = finished["checkpoint_sha256"]
        for arm in ARMS:
            weight = path/f"{arm}.pt"
            if digest(weight) != checkpoints[rotation][arm]:
                raise ValueError(f"Different checkpoint from fit receipt: {weight}")
            model, recipe = restore(weight, device)
            assert recipe["rotation"] == rotation and recipe["training_groups"] == CFG["split"][rotation][0]
            models[rotation, arm] = model
    jobs = [(key, value) for key, value in inventory.items() if args.recording in (None, key)]
    if not jobs:
        raise ValueError("Recording is outside the April inventory")
    start = time.monotonic()

    def arrange(job):
        key, identity = job
        group = identity["group"]
        todo, pools = {}, {}
        for rotation in args.rotation:
            generator, cal = CFG["split"][rotation]
            wanted = group in (rotation, cal) if args.role == "both" else (
                group == (rotation if args.role == "held" else cal))
            if not wanted:
                continue
            dest = score_path(rotation, group, key)
            spec = item_spec(rotation, group, key, checkpoints)
            receipt_path = dest.with_suffix(".json")
            if dest.exists() and receipt_path.exists():
                receipt = read(receipt_path)
                prior_source = receipt["sources"]["scan.py"]
                if identity["frames"] and prior_source == UNCHANGED_NONEMPTY_SCAN:
                    receipt["sources"]["scan.py"] = spec["sources"]["scan.py"]
                if receipt.pop("output_sha256") != digest(dest) or receipt != spec:
                    raise ValueError(f"Natural score cache drift: {dest}")
                continue
            todo[rotation] = (dest, spec)
            boxes = proposals(generator, group, key)
            for arm in ARMS:
                pools[rotation, arm] = boxes
        return key, group, todo, pools

    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(arrange, jobs[0])
        for i, _ in enumerate(jobs):
            key, group, todo, pools = future.result()
            if i+1 < len(jobs):
                future = worker.submit(arrange, jobs[i+1])
            if not todo:
                continue
            if inputs()[0][key]["frames"] == 0:
                with sf.SoundFile(args.audio_root/key) as stream:
                    if stream.samplerate != SR or stream.channels != 1 or known_frames(stream) != 0:
                        raise ValueError(f"Expected a verified zero-frame recording: {key}")
                if any(len(boxes) for boxes in pools.values()):
                    raise ValueError(f"An empty recording has archived proposals: {key}")
                logits = {role: np.empty((0,2), np.float32) for role in pools}
            else:
                with audio(key, args.audio_root) as stream:
                    logits = score_stream(stream, pools, models, device, batch=args.batch)
            for rotation, (dest, spec) in todo.items():
                atomic_npz(dest, boxes=pools[rotation, ARMS[0]],
                           **{arm: logits[rotation, arm] for arm in ARMS})
                dump(dest.with_suffix(".json"), dict(**spec, output_sha256=digest(dest)))
            print(f"{i+1}/{len(jobs)} {group} {key} rotations={','.join(todo)} "
                  f"{time.monotonic()-start:.1f}s", flush=True)


def known_frames(stream):
    if stream.frames != UNKNOWN_FRAMES:
        return stream.frames
    decoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", stream.name, "-map", "0:a:0",
         "-t", "0.001", "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"],
        check=True, capture_output=True,
    ).stdout
    if not decoded:
        return 0
    raise ValueError("Unreported nonzero sample count. Supply an audio file with its sample count declared.")


def apply_one(args, device):
    model, recipe = restore(args.checkpoint, device)
    with sf.SoundFile(args.audio) as stream:
        if stream.channels != 1 or stream.samplerate != SR:
            raise ValueError("Inference expects 48 kHz mono PCM audio")
        frames = known_frames(stream)
        if args.pool:
            with np.load(args.pool, allow_pickle=False) as data:
                pool = data["boxes"] if "boxes" in data else data["reduced"]
            validate_boxes(pool, frames)
            logits = (score_stream(stream, {0: pool}, {0: model}, device, batch=args.batch)[0]
                      if frames else np.empty((0,2), np.float32))
            values = expit(logits.max(axis=1).astype(np.float64))
            rank_type = logits.argmax(axis=1)
            outputs = dict(boxes=pool, logits=logits, score=values, subtype=rank_type)
            if args.cutoff is not None:
                outputs["selected"] = values >= args.cutoff
            atomic_npz(args.output, **outputs)
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            temp = args.output.with_suffix(".partial.wav")
            with sf.SoundFile(temp, "w", samplerate=SR, channels=3, subtype="FLOAT") as writer:
                if frames:
                    for block in waveform_components(stream, model, device):
                        writer.write(block)
            temp.replace(args.output)
        dump(args.output.with_suffix(args.output.suffix + ".json"), dict(
            sample_rate=SR, frames=frames, checkpoint_sha256=digest(args.checkpoint),
            kind="candidate_scores" if args.pool else "waveform_components", recipe=recipe,
            cut=args.cutoff, scores="sigmoid(max subtype logit)" if args.pool else None,
            channel_order=None if args.pool else ["chirp", "trill", "residual"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch", type=int, default=8)
    mode = parser.add_subparsers(dest="mode", required=True)
    april = mode.add_parser("april")
    april.add_argument("--rotation", choices=GROUPS, nargs="+", default=GROUPS)
    april.add_argument("--role", choices=("calibration", "held", "both"), default="both")
    april.add_argument("--recording")
    april.add_argument("--audio-root", type=Path, default=ROOT)
    one = mode.add_parser("file")
    one.add_argument("checkpoint", type=Path)
    one.add_argument("audio", type=Path)
    one.add_argument("output", type=Path)
    one.add_argument("--pool", type=Path, help="NPZ with boxes or reduced array. Omit for component WAV.")
    one.add_argument("--cutoff", type=float, help="Optional raw probability threshold for saved selected mask.")
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    (predict_april if args.mode == "april" else apply_one)(args, device)


if __name__ == "__main__":
    main()
