"""Width-parameterized autoencoder factories (docs/PROTOCOL.md).

FULLY IMPLEMENTED and tested for shape-correctness. The whole project depends
on being able to instantiate the SAME architecture family at arbitrary widths,
so sizing experiments stay apples-to-apples. Extend, don't restructure.
"""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn

FULL_MLP_WIDTHS = [512, 256, 128, 64]   # hidden encoder widths (docs/PROTOCOL.md)
FULL_MLP_LATENT = 32
FULL_CONV_CHANNELS = [32, 64, 128, 256]
FULL_CONV_LATENT = 64


class MLPAutoencoder(nn.Module):
    """MLP autoencoder. `widths` are hidden encoder widths.

    By default the decoder mirrors the encoder (reversed widths). Pass
    `decoder_widths` to use a different decoder width sequence — the oracle
    uses this to keep the decoder at full capacity while sweeping the encoder.

    Layer naming (used by ActivationCollector and configs):
        encoder.enc_0 ... encoder.enc_{k-1}, encoder.latent,
        decoder.dec_0 ... decoder.dec_{k-1}, decoder.out
    """

    def __init__(self, input_dim: int, widths: Sequence[int], latent_dim: int,
                 decoder_widths: Sequence[int] | None = None):
        super().__init__()
        if any(w <= 0 for w in widths) or latent_dim <= 0:
            raise ValueError("All widths and latent_dim must be positive.")
        self.input_dim = input_dim
        enc = nn.Sequential()
        prev = input_dim
        for i, w in enumerate(widths):
            enc.add_module(f"enc_{i}", nn.Sequential(nn.Linear(prev, w), nn.ReLU()))
            prev = w
        enc.add_module("latent", nn.Linear(prev, latent_dim))
        self.encoder = enc

        dec_ws = list(reversed(widths)) if decoder_widths is None else list(decoder_widths)
        dec = nn.Sequential()
        prev = latent_dim
        for i, w in enumerate(dec_ws):
            dec.add_module(f"dec_{i}", nn.Sequential(nn.Linear(prev, w), nn.ReLU()))
            prev = w
        dec.add_module("out", nn.Linear(prev, input_dim))
        self.decoder = dec

    def forward_with_latent(self, x: torch.Tensor):
        """Returns (reconstruction, latent code). Needed by penalties on z."""
        z = self.encoder(x.flatten(start_dim=1))
        return self.decoder(z).view_as(x), z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_latent(x)[0]

    @property
    def latent_in_weight(self) -> torch.Tensor:
        """Decoder weight that reads the latent — watched for L1 rescaling."""
        return self.decoder.dec_0[0].weight

    @property
    def probe_layer_names(self) -> List[str]:
        names = [f"encoder.enc_{i}" for i in range(len(self.encoder) - 1)]
        return names + ["encoder.latent"]


class ConvAutoencoder(nn.Module):
    """Mirrored conv autoencoder, stride-2 blocks (docs/PROTOCOL.md).

    Works for 28x28x1 (MNIST/Fashion, uses first 2 blocks' worth of downsampling
    padding-adjusted) and 32x32x3 (CIFAR-10). For simplicity inputs are expected
    to be square with side divisible by 2**len(channels) after padding; MNIST is
    padded to 32x32 by the data module.
    """

    def __init__(self, in_channels: int, channels: Sequence[int],
                 latent_dim: int, image_size: int = 32):
        super().__init__()
        if image_size % (2 ** len(channels)) != 0:
            raise ValueError("image_size must be divisible by 2**len(channels); "
                             "pad MNIST to 32 in the data module.")
        self.image_size = image_size
        enc = nn.Sequential()
        prev = in_channels
        for i, c in enumerate(channels):
            enc.add_module(f"enc_{i}", nn.Sequential(
                nn.Conv2d(prev, c, kernel_size=3, stride=2, padding=1), nn.ReLU()))
            prev = c
        self.encoder = enc
        self.feat_side = image_size // (2 ** len(channels))
        feat_dim = prev * self.feat_side * self.feat_side
        self.to_latent = nn.Linear(feat_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, feat_dim)

        dec = nn.Sequential()
        rev = list(reversed(channels))
        for i, c in enumerate(rev):
            out_c = rev[i + 1] if i + 1 < len(rev) else in_channels
            last = i + 1 == len(rev)
            block = [nn.ConvTranspose2d(c, out_c, kernel_size=4, stride=2, padding=1)]
            if not last:
                block.append(nn.ReLU())
            dec.add_module(f"dec_{i}", nn.Sequential(*block))
        self.decoder = dec
        self._top_channels = channels[-1]

    def forward_with_latent(self, x: torch.Tensor):
        """Returns (reconstruction, latent code). Needed by penalties on z."""
        h = self.encoder(x)
        z = self.to_latent(h.flatten(start_dim=1))
        h = self.from_latent(z).view(-1, self._top_channels, self.feat_side, self.feat_side)
        return self.decoder(h), z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_latent(x)[0]

    @property
    def latent_in_weight(self) -> torch.Tensor:
        """Decoder weight that reads the latent — watched for L1 rescaling."""
        return self.from_latent.weight

    @property
    def probe_layer_names(self) -> List[str]:
        names = [f"encoder.enc_{i}" for i in range(len(self.encoder))]
        return names + ["to_latent"]


def build_model(cfg: dict) -> nn.Module:
    """Single entry point used by train.py / oracle.py. Config-driven."""
    kind = cfg["model"]["kind"]
    if kind == "mlp_ae":
        return MLPAutoencoder(
            input_dim=cfg["model"]["input_dim"],
            widths=cfg["model"]["widths"],
            latent_dim=cfg["model"]["latent_dim"],
            decoder_widths=cfg["model"].get("decoder_widths"),
        )
    if kind == "conv_ae":
        return ConvAutoencoder(
            in_channels=cfg["model"]["in_channels"],
            channels=cfg["model"]["channels"],
            latent_dim=cfg["model"]["latent_dim"],
            image_size=cfg["model"].get("image_size", 32),
        )
    raise ValueError(f"Unknown model kind: {kind}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
