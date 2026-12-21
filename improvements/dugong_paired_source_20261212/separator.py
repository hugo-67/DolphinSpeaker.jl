"""Compact full-band signed complex decomposition and a shared box readout."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from project import CFG, FFT, HOP, SR

BINS = FFT // 2 + 1
PACK = 4
WIDTH = CFG["stft"]["width"]
# Five temporal dilations sum to 31 frames. Two local feature operations add context.
CONTEXT = 48


class Separator(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(FFT), persistent=False)
        self.first = nn.Conv2d(4 * PACK, WIDTH, 1)
        self.blocks = nn.ModuleList()
        for dilation in (1, 2, 4, 8, 16):
            self.blocks.append(nn.Sequential(
                nn.Conv2d(WIDTH, WIDTH, (3, 3), padding=(1, dilation),
                          dilation=(1, dilation), groups=4),
                nn.SiLU(),
                nn.Conv2d(WIDTH, WIDTH, 1),
            ))
        self.last = nn.Conv2d(WIDTH, 4 * PACK, 1)
        with torch.no_grad():
            self.last.bias[:2 * PACK].fill_(-2.2)
            self.last.bias[2 * PACK:].zero_()

    def stft(self, wave):
        return torch.stft(wave, FFT, HOP, window=self.window, center=True,
                          pad_mode="constant", return_complex=True)

    def features(self, z):
        amplitude = (z.abs().clamp_min(1e-6).log() + 3) / 2
        band = amplitude[:, None]
        ambient = F.avg_pool2d(band, (1, 21), stride=1, padding=(0, 10), count_include_pad=False)
        shoulder = F.avg_pool2d(band, (11, 1), stride=1, padding=(5, 0), count_include_pad=False)
        broad = band.mean(dim=2, keepdim=True).expand_as(band)
        features = torch.cat((band, band-ambient, band-shoulder, broad), dim=1)
        b, c, f, t = features.shape
        padded = F.pad(features, (0, 0, 0, -f % PACK))
        packed = padded.reshape(b, c, -1, PACK, t).transpose(2, 3).reshape(b, c*PACK, -1, t)
        return packed.contiguous(memory_format=torch.channels_last)

    def from_features(self, packed):
        b, _, _, t = packed.shape
        x = F.silu(self.first(packed))
        for layer in self.blocks:
            x = x + .6 * layer(x)
        result = self.last(x).reshape(b, 4, PACK, -1, t).transpose(2, 3).reshape(b, 4, -1, t)
        return result[:, :, :BINS].float()

    def spectrum_outputs(self, z):
        return self.from_features(self.features(z))

    @staticmethod
    def decompose(z, result):
        magnitude = torch.softmax(F.pad(result[:, :2], (0, 0, 0, 0, 0, 1)), dim=1)[:, :2]
        quadrature = .65 * result[:, 2:].tanh() * magnitude
        return torch.complex(magnitude, quadrature) * z[:, None]

    def forward(self, wave):
        z = self.stft(wave)
        logits = self.spectrum_outputs(z)
        return self.decompose(z, logits), logits[:, :2]

    def inverse(self, coeff, length):
        return torch.istft(coeff, FFT, HOP, window=self.window, length=length)


def roi_logits(logits, boxes, batch=None):
    """Pool learned component logits in candidate boxes on the STFT sample clock.

    boxes use sample/sample/Hz/Hz coordinates relative to each waveform.
    A time mean and in-band smooth maximum let real gaps survive.
    """
    if batch is None:
        batch = torch.arange(len(boxes), device=boxes.device)
    t_weights = (torch.arange(16, device=boxes.device) + .5) / 16
    f_weights = (torch.arange(16, device=boxes.device) + .5) / 16
    time = (boxes[:, :1] + (boxes[:, 1:2]-boxes[:, :1])*t_weights) / HOP
    freq = (boxes[:, 2:3] + (boxes[:, 3:4]-boxes[:, 2:3])*f_weights) / (SR / FFT)
    ti = time.round().long().clamp(0, logits.shape[-1]-1)
    fi = freq.round().long().clamp(0, logits.shape[-2]-1)
    packed = logits.permute(0, 2, 3, 1)
    local = packed[batch[:, None, None], fi[:, :, None], ti[:, None, :], :]
    over_f = (torch.logsumexp(1.8*local, dim=1) - math.log(len(f_weights))) / 1.8
    return (torch.logsumexp(.75*over_f, dim=1) - math.log(len(t_weights))) / .75


def amp(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
