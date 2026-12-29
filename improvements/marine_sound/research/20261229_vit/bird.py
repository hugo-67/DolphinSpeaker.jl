"""Bird-MAE: a ViT-B/16 (86 million weights) that was taught with nothing but bird sounds, by filling gaps in 5-second spectrograms (Rauch et al. 2025, arXiv 2504.12880).

It is loaded by the few lines below, without the code that comes with it. It wants 512 columns 10 ms apart and 128 rows on the mel scale up to 16 kHz. Our crops are turned
into that in two ways: as recorded, and played 1.875 times slower, which makes our columns 10 ms wide and brings a chirp of a tenth of a second closer to a bird's.
"""
from huggingface_hub import hf_hub_download
import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F

from marine_sound.sound import B0, DF, FRAME
from pictures import SIZE

NAME, VERSION = "DBD-research-group/Bird-MAE-Base", "6cc416d1a7ae2af29b6b866499b3b047a8f01304"
COLUMNS, ROWS, PATCH, WIDE, STEP = 512, 128, 16, 768, 0.010          # of its input, points of a patch, numbers for each patch, seconds between columns
SLOWER = {"as recorded": 1.0, "slowed down": STEP / FRAME}
SPREAD, MIDDLE = 2 * 4.43, 2.2                                       # its inputs were divided by twice their spread. The noise of our crops comes a quarter below the middle, as in its recordings
mel = lambda hz: 1127 * np.log(1 + hz / 700)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = (nn.LayerNorm(WIDE, eps=1e-6) for _ in range(2))
        self.attn = nn.ModuleDict(dict(qkv=nn.Linear(WIDE, 3 * WIDE), proj=nn.Linear(WIDE, WIDE)))
        self.mlp = nn.ModuleDict(dict(fc1=nn.Linear(WIDE, 4 * WIDE), fc2=nn.Linear(4 * WIDE, WIDE)))

    def forward(self, x):
        n = len(x), x.shape[1], 3, 12, WIDE // 12
        q, k, v = self.attn["qkv"](self.norm1(x)).view(n).permute(2, 0, 3, 1, 4)
        x = x + self.attn["proj"](F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape))
        return x + self.mlp["fc2"](F.gelu(self.mlp["fc1"](self.norm2(x))))


class Bird(nn.Module):
    """Gives what the asked layers say of every patch, after one token for the whole."""
    layers = 12

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.ModuleDict(dict(proj=nn.Conv2d(1, WIDE, PATCH, PATCH)))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, WIDE))
        self.register_buffer("pos_embed", torch.zeros(1, 1 + COLUMNS * ROWS // PATCH ** 2, WIDE))
        self.blocks, self.norm = nn.ModuleList(Block() for _ in range(self.layers)), nn.LayerNorm(WIDE, eps=1e-6)
        kept = load_file(hf_hub_download(NAME, "model.safetensors", revision=VERSION))
        self.load_state_dict({k: v for k, v in kept.items() if not k.startswith("fc_norm")})            # strict: a missing or unknown part is an error

    def forward(self, x, layers=(12,)):
        x = torch.cat((self.cls_token.expand(len(x), -1, -1), self.patch_embed["proj"](x).flatten(2).transpose(1, 2)), 1) + self.pos_embed
        out = []
        for n, block in enumerate(self.blocks, 1):
            x = block(x)
            if n in layers:
                out.append(self.norm(x))
        return out


def rows_to_mel(slower):
    """[ROWS, SIZE]: how much of each row of a crop is in each row of the input. Empty where the crop has nothing."""
    pitch = mel((B0 + np.arange(SIZE)) * DF / slower)
    edges = np.linspace(mel(20), mel(16000), ROWS + 2)
    wide = np.maximum(edges[1] - edges[0], np.gradient(pitch)[None])                                     # at least one row of the crop
    m = np.maximum(0, 1 - np.abs(pitch[None] - edges[1:-1, None]) / wide)
    m[(edges[1:-1] < pitch[0]) | (edges[1:-1] > pitch[-1])] = 0
    return (m / np.maximum(m.sum(1, keepdims=True), 1e-9)).astype(np.float32)


def sound(crops, line, speed):
    """Crops (0 to 1) and their lines as input for Bird-MAE, and how much of the line is in each patch."""
    slower = SLOWER[speed]
    m, columns = torch.as_tensor(rows_to_mel(slower), device=crops.device), round(SIZE * FRAME * slower / STEP)
    p = (crops[:, 1 if slower > 1 else 0] * 6 - 1).exp() - 0.05                                         # the window that is nearest to its own of 25 ms: 21 ms, or 11 ms slowed down
    p = torch.where(m.sum(1).view(1, -1, 1) > 0, m @ p, 1.0)
    x = ((F.interpolate(p, columns, mode="linear", align_corners=False).clamp_min(0) + 0.05).log() - MIDDLE) / SPREAD
    on = F.interpolate(((m > 0).float() @ line[:, 0]).clamp(max=1), columns, mode="linear", align_corners=False)
    side = (COLUMNS - columns) // 2, COLUMNS - columns - (COLUMNS - columns) // 2
    x, on = F.pad(x, side, value=-MIDDLE / SPREAD), F.pad(on, side)
    w = F.avg_pool2d(on.transpose(1, 2)[:, None], PATCH).flatten(1)
    return x.transpose(1, 2)[:, None], w / w.sum(1, keepdim=True).clamp_min(1e-6)
