"""How a crop becomes a picture for a vision transformer. Used by the other scripts."""
from pathlib import Path
import pickle

import numpy as np
import torch
import torch.nn.functional as F

from marine_sound.sound import B0, DF, FRAME

HERE = Path(__file__).resolve().parent
ARTIFACTS, RESULTS = HERE / "artifacts", HERE / "results"
HUMPBACK, IRRAWADDY = "humpback dolphin", "Irrawaddy dolphin"
SIZE, NOISE = 288, 0.125                                             # points of a crop in height and width, and the value of plain noise in it (0 to 1)
PHOTO = {"S": ("facebook/dinov3-vits16-pretrain-lvd1689m", "114c1379950215c8b35dfcd4e90a5c251dde0d32"),            # small vision transformer
         "L": ("facebook/dinov3-vitl16-pretrain-lvd1689m", "ea8dc2863c51be0a264bab82070e3e8836b02d51"),            # large one
         "C": ("facebook/dinov3-convnext-tiny-pretrain-lvd1689m", "10d30274b4d445111e2d5bf75ac93bbd94db274b")}     # no transformer: a convolutional network of the small one's size, taught by the same teacher with the same photos
power = lambda x: (x * 6 - 1).exp() - 0.05                           # from the value in a crop (0 to 1) to power, where noise has 1 on average, and back
value = lambda p: ((p.clamp_min(0) + 0.05).log() + 1) / 6
COLOURS = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)               # mean and spread of the pictures that DINOv3 was taught with


def data():
    """(rows, crops) as crops.py wrote them. A crop of the background gets the line of some dugong call, whatever sound it belongs to: so nothing but the background can tell where it is from."""
    with (ARTIFACTS / "rows.pkl").open("rb") as f:
        rows = pickle.load(f)
    calls, rng = [r for r in rows if "call" in r["roles"]], np.random.default_rng(1)
    for r in rows:
        if "background" in r["roles"]:
            some = calls[rng.integers(len(calls))]
            r["col"], r["row"] = some["col"], some["row"]
    return rows, np.load(ARTIFACTS / "crops.npy", mmap_mode="r")


def on_line(rows, wide, times=(1,)):
    """[crops, 1, SIZE, SIZE]: 1 up to `wide` points from the line of the sound, else 0. times: also around lines at so many times its pitch, where harmonics are."""
    m = np.zeros((len(rows), 1, SIZE, SIZE), np.float32)
    for n, r in enumerate(rows):
        c = np.arange(r["col"][0], r["col"][-1] + 1)
        pitch = np.interp(c, r["col"], r["row"]) + B0
        for k in times:
            y = np.round(k * pitch - B0).astype(int)
            q = (c >= 0) & (c < SIZE) & (y >= 0) & (y < SIZE)
            m[n, 0, y[q], c[q]] = 1
    return F.max_pool2d(torch.as_tensor(m, device="cuda"), 2 * wide + 1, 1, wide)


def picture(crops, line):
    """[crops, 3, 576, 576] with high pitches on top, and how much of the line is in each patch of 16 x 16 pixels. crops: 0 to 1, line: from `on_line`."""
    x = F.interpolate(crops.flip(2), scale_factor=2, mode="bilinear", align_corners=False)
    mean, std = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in COLOURS)
    w = F.avg_pool2d(line.flip(2), 8).flatten(1)
    return (x - mean) / std, w / w.sum(1, keepdim=True).clamp_min(1e-6)


def only_line(crops, line):
    """Everything that is not on the line becomes plain noise."""
    return crops * line + NOISE * (1 - line)


def laid(sound, water, line):
    """What is well above the noise on the line of a sound, laid over the background of another crop. All from 0 to 1, line from `on_line`."""
    p = power(sound)
    return value(power(water) + torch.where(p > 3, p - 1, 0.0) * line).clamp(0, 1)


def close_up(x, rows, fill):
    """Twice as near: 0.77 s and 6.75 kHz around the middle of the sound. What lies beyond the crop becomes `fill`."""
    y = torch.tensor([float(np.median(r["row"])) for r in rows], device=x.device).clamp(0, SIZE - 1) / (SIZE - 1) * 2 - 1
    turn = torch.zeros(len(rows), 2, 3, device=x.device)
    turn[:, 0, 0], turn[:, 1, 1], turn[:, 1, 2] = 0.5, 0.5, y
    return F.grid_sample(x - fill, F.affine_grid(turn, x.shape, align_corners=True), mode="bilinear", align_corners=True) + fill


def folds(rows):
    """Which of the four models must not hear a row: each leaves out one group of April dates and one group of trips and places. -1: June, which teaches nothing."""
    return np.array([{"A": 0, "B": 1, "C": 2, "D": 3, "1": 0, "2": 1, "3": 2, "4": 3}.get(r["group"], -1) for r in rows])


def numbers(rows, up=0):
    """Length and pitch of each sound, on a scale of about -2 to 2. A ViT knows well what is beside what, but hardly where in the picture it is. up: points by which the crops were moved up."""
    long = np.array([r["col"][-1] - r["col"][0] + 1 for r in rows]) * FRAME
    pitch = np.array([np.median(r["row"]) + up + B0 for r in rows]) * DF / 1000
    return np.stack(((np.log2(long) + 3) / 1.5, np.log2(pitch) - 2), 1).astype(np.float32)


def summary(z, w, skip):
    """What a ViT says about pictures, from its tokens z: its first token, the mean over the patches on the line, and the mean over all patches, end to end. skip: tokens before the patches."""
    return torch.cat((z[:, 0], (z[:, skip:] * w[..., None].to(z.dtype)).sum(1), z[:, skip:].mean(1)), 1)


def read(net, x, w, layers=None):
    """`summary` of a DINOv3 for each of these layers, or for the last. The layers of the convolutional one are its four stages, whose points get larger and larger."""
    out = net(pixel_values=x, output_hidden_states=layers is not None)
    if not hasattr(net.config, "num_register_tokens"):
        half = F.avg_pool2d(w.view(-1, 1, 36, 36), 2).flatten(1) * 4                                      # points of its last stage are twice as large as patches
        if layers is None:
            return summary(out.last_hidden_state, half, 1)
        maps = [out.hidden_states[k] for k in layers]
        said = [summary(torch.cat((m.mean((2, 3))[:, None], m.flatten(2).transpose(1, 2)), 1), w if m.shape[-1] == 36 else half, 1) for m in maps]
        return torch.stack([F.pad(s, (0, said[-1].shape[1] - s.shape[1])) for s in said], 1)
    skip, last = 1 + net.config.num_register_tokens, net.config.num_hidden_layers
    return summary(out.last_hidden_state, w, skip) if layers is None else torch.stack([summary(out.last_hidden_state if k == last else net.norm(out.hidden_states[k]), w, skip) for k in layers], 1)
