"""Networks taught end to end with our sounds.    uv run tune.py            # three hours on a graphics card. Writes artifacts/tuned_*.npz. What is there is kept
                                                uv run tune.py --again    # everything anew

The vision transformers DINOv3 S and Bird-MAE (B), and for comparison the convolutional DINOv3 ConvNeXt (C). See embed.py.

Four models of each, each without one group of April dates and one group of trips and places. June teaches nothing. Every model says of every crop: a sound from elsewhere,
a dugong call, an Irrawaddy dolphin, a humpback dolphin, or an unmarked sound of the dugong site. Crops are moved a little in time and pitch. The scores are taken at
several stages, to see whether longer teaching would help.

A network must not learn the places instead of the sounds. Two ways to teach:

  mixed      the background of other places is mixed into most crops. The own background stays, weaker
  swapped    only the line of the sound and its harmonics are taken, and laid over the background of any place, for every kind of sound. So the background says nothing
             at all. These are judged twice: with the crops as recorded, and with every sound laid over neutral water in the same way
"""
import sys
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModel

from bird import WIDE, Bird, sound
from pictures import ARTIFACTS, PHOTO, data, folds, laid, numbers, on_line, picture, power, read, summary, value

KINDS = ("call", "irrawaddy", "humpback", "unmarked", "place")       # classes, in this order
STEPS, BATCH, SHARES = 1000, 48, (0.25, 0.15, 0.15, 0.2, 0.25)       # steps, crops in each, share of each class
STAGES = (250, 500, 1000)                                            # steps after which all crops are judged
PARTS = 2                                                            # in which a batch goes through, one after the other. The result is the same, the memory is half: 12 GB for the convolutional one
RATE, NEW, SLOWER, DECAY = 5e-5, 1e-3, 0.8, 0.05                     # learning rates of the ViT and of the last layer, how much slower each deeper layer learns, weight decay
TIME, PITCH, MIXED = 24, 8, 0.6                                      # points by which a batch is moved at most, share of the crops with a second background
HARMONICS = (0.5, 1, 2, 3)                                            # times the pitch of a line: what is taken with it if the water is swapped
JOBS = (("S", "mixed", 1), ("C", "mixed", 1), ("B", "mixed", 1), ("S", "swapped", 1), ("B", "swapped", 1), ("C", "swapped", 1), ("S", "swapped", 2), ("S", "swapped", 3))      # network, way, draw: the same once more with other random numbers
file = lambda size, way, draw=1: ARTIFACTS / f"tuned_{size}_{way}{f'_{draw}' if draw > 1 else ''}.npz"
SPEED = "slowed down"                                                 # of the sounds for Bird-MAE, see bird.py


class Judge(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.bird = size == "B"
        self.vit = Bird() if self.bird else AutoModel.from_pretrained(PHOTO[size][0], revision=PHOTO[size][1])
        c = None if self.bird else self.vit.config
        self.stages = 4 if size == "C" else 0
        self.depth, wide = 12, 3 * (WIDE if self.bird else c.hidden_sizes[-1] if self.stages else c.hidden_size)
        self.even, self.last = nn.LayerNorm(wide), nn.Sequential(nn.Linear(wide + 2, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, len(KINDS)))

    def forward(self, crops, line, n):
        """crops: 0 to 1, line: from `on_line`, n: from `numbers`"""
        with torch.no_grad():
            x, w = sound(crops, line, SPEED) if self.bird else picture(crops, line)
        z = summary(self.vit(x)[-1], w, 1) if self.bird else read(self.vit, x, w)
        return self.last(torch.cat((self.even(z), 5 * n), 1))

    def rates(self):
        """The nearer to the input, the less a layer changes."""
        for name, p in self.vit.named_parameters():
            depth = next((int(s) for s in name.split(".") if s.isdigit()), self.depth - 1 if "norm" in name.split(".")[0] else -1)
            if self.stages and depth < self.stages:                  # a stage counts as three layers
                depth = 3 * depth + 2
            yield dict(params=[p], lr=RATE * SLOWER ** (self.depth - 1 - depth))
        yield dict(params=[*self.even.parameters(), *self.last.parameters()], lr=NEW)


def judge(net, rows, crops, water=None):
    """[crops, classes]: what the network says of every crop. water: numbers of background crops. Then every sound is laid over one of them first."""
    out, net, rng = [], net.eval(), np.random.default_rng(0)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for a in range(0, len(rows), 128):
            some, x = rows[a:a + 128], crops[a:a + 128].cuda().float() / 255
            if water is not None:
                x = laid(x, crops[rng.choice(water, len(some))].cuda().float() / 255, on_line(some, 6, HARMONICS))
            out.append(net(x, on_line(some, 1), torch.as_tensor(numbers(some), device="cuda")).float().cpu().numpy())
    net.train()
    return np.concatenate(out)


def teach(size, way, draw, fold, rows, crops, kind, folds_of, t):
    """(scores at every stage, scores in neutral water, loss of every step) of the model that never hears this group."""
    seed = fold + 10 * (draw - 1)
    torch.manual_seed(seed)
    rng, net = np.random.default_rng(seed), Judge(size).cuda().train()
    may = (folds_of >= 0) & (folds_of != fold)
    by, others = [np.flatnonzero(may & (kind == k)) for k in range(len(KINDS))], np.flatnonzero(may & (kind == -1))
    learn = torch.optim.AdamW(net.rates(), weight_decay=DECAY)
    plan = torch.optim.lr_scheduler.LambdaLR(learn, lambda s: min(1, (s + 1) / 100) * 0.5 * (1 + np.cos(np.pi * s / STEPS)))
    said, losses = [], []
    for step in range(STEPS):
        js = np.concatenate([rng.choice(by[k], round(BATCH * s)) for k, s in enumerate(SHARES)])
        some, move = [rows[j] for j in js], (int(rng.integers(-PITCH, PITCH + 1)), int(rng.integers(-TIME, TIME + 1)))
        x, line, n = crops[js].cuda().float() / 255, on_line(some, 1), torch.as_tensor(numbers(some, move[0]), device="cuda")
        water = crops[rng.choice(others, len(js))].cuda().float() / 255
        if way == "swapped":
            x = laid(torch.roll(x, move, (2, 3)), water, torch.roll(on_line(some, 6, HARMONICS), move, (2, 3)))
        else:
            much = torch.as_tensor(rng.uniform(0.2, 1, len(js)) * (rng.random(len(js)) < MIXED), device="cuda", dtype=torch.float32).view(-1, 1, 1, 1)
            x = value((power(torch.roll(x, move, (2, 3))) + much * power(water)) / (1 + much)).clamp(0, 1)
        line = torch.roll(line, move, (2, 3))
        learn.zero_grad(set_to_none=True)
        loss = 0.0
        for a, b, c, y in zip(*(torch.chunk(v, PARTS) for v in (x, line, n, torch.as_tensor(kind[js], device="cuda")))):
            with torch.autocast("cuda", torch.bfloat16):
                said_now = net(a, b, c)
            some = nn.functional.cross_entropy(said_now.float(), y, label_smoothing=0.05, reduction="sum") / len(js)
            some.backward()
            loss += some.item()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        learn.step()
        plan.step()
        losses.append(loss)
        if step + 1 in STAGES:
            said.append(judge(net, rows, crops))
        if step % 250 == 0:
            print(f"  {size}, {way}, draw {draw}, model {fold + 1} of 4, step {step} of {STEPS}, loss {loss:.2f}, {time.time() - t:.0f} s", flush=True)
    return np.stack(said), judge(net, rows, crops, others) if way == "swapped" else np.zeros(0), np.array(losses, np.float32)


def main():
    (rows, crops), t = data(), time.time()
    crops, kind = torch.as_tensor(np.array(crops)), np.array([next((k for k, name in enumerate(KINDS) if name in r["roles"]), -1 if "background" in r["roles"] else -2) for r in rows])
    for size, way, draw in JOBS:
        if file(size, way, draw).exists() and "--again" not in sys.argv:
            print(f"{size}, {way}, draw {draw}: is there already")
            continue
        began, got = time.time(), []
        for fold in range(4):
            got.append(teach(size, way, draw, fold, rows, crops, kind, folds(rows), t))
            torch.cuda.empty_cache()
        scores, neutral, loss = zip(*got)                            # scores: [stages, models, crops, classes], neutral: [models, crops, classes]
        np.savez_compressed(file(size, way, draw), scores=np.stack(scores, 1), neutral=np.stack(neutral), loss=np.stack(loss), stages=STAGES, minutes=(time.time() - began) / 60)
        print(f"{size}, {way}, draw {draw} done, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
