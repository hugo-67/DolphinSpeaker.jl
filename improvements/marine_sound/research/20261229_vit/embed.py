"""What ready-made networks see in each crop, without having been taught with our sounds.    uv run embed.py    # some minutes on a graphics card. Writes artifacts/frozen_*.npy

Vision transformers: DINOv3 was taught with photos, S has 22 million weights and L 303 million. Bird-MAE (B, 85 million) was taught with bird sounds. No transformer
but a convolutional network, for comparison: DINOv3 ConvNeXt (C, 28 million), which had the same teacher and the same photos as S.

Those for photos get three views: the whole crop, only the line of the sound with plain noise instead of everything else, and a close-up. Bird-MAE gets the crop as
recorded and slowed down. Kept is what several layers say, so that evaluate.py can take the one that suits our questions best.
"""
import time

import numpy as np
import torch
from transformers import AutoModel

from bird import SLOWER, Bird, sound
from pictures import ARTIFACTS, NOISE, PHOTO, close_up, data, on_line, only_line, picture, read, summary

LAYERS = {"S": (4, 6, 8, 10, 12), "L": (8, 12, 16, 20, 24), "C": (3, 4), "B": (4, 6, 8, 10, 12)}
VIEWS = dict.fromkeys("SLC", ("whole crop", "only the line", "close-up")) | {"B": tuple(SLOWER)}
BATCH = 32                                                           # crops at a time. The large one takes 5 GB for it
file = lambda size, view: ARTIFACTS / f"frozen_{size}_{view.replace(' ', '_')}.npy"


def see(net, size, view, some, x):
    """[crops, layers, numbers] for these rows and their crops (0 to 1)."""
    line = on_line(some, 1)
    if size == "B":
        x, w = sound(x, line, view)
        return torch.stack([summary(z, w, 1) for z in net(x, LAYERS[size])], 1)
    if view == "only the line":
        x = only_line(x, on_line(some, 6))
    if view == "close-up":
        x, line = close_up(x, some, NOISE), (close_up(line, some, 0) > 0.5).float()
    return read(net, *picture(x, line), LAYERS[size])


def main():
    (rows, crops), t = data(), time.time()
    for size, views in VIEWS.items():
        net = (Bird() if size == "B" else AutoModel.from_pretrained(PHOTO[size][0], revision=PHOTO[size][1])).cuda().eval()
        for view in views:
            out = []
            for a in range(0, len(rows), BATCH):
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):                          # with float16 the large one gives nothing but invalid numbers
                    out.append(see(net, size, view, rows[a:a + BATCH], torch.as_tensor(np.array(crops[a:a + BATCH]), device="cuda").float() / 255).float().cpu().numpy())
            out = np.concatenate(out).astype(np.float16)
            if not np.isfinite(out).all():
                raise SystemExit(f"{size}, {view}: invalid numbers")
            np.save(file(size, view), out)
            print(f"{size}, {view}: {len(rows)} crops, {time.time() - t:.0f} s", flush=True)
        del net
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
