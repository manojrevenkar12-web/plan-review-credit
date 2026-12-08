"""The two learned components: a wall/door segmenter and a room-tag reader.

Both are small PyTorch models trained on CPU, deterministically: fixed seeds, one thread,
deterministic algorithms. Results reproduce byte for byte on the same torch build.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..world.plans import TYPES

TAG = 9  # reader crop size in pixels


def setup_torch() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _block(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.ReLU())


class UNet(nn.Module):
    """Three-level U-Net: image -> logits for background, wall, door."""

    def __init__(self, c: int = 8):
        super().__init__()
        self.e1, self.e2, self.e3 = _block(1, c), _block(c, 2 * c), _block(2 * c, 4 * c)
        self.u2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2)
        self.d2 = _block(4 * c, 2 * c)
        self.u1 = nn.ConvTranspose2d(2 * c, c, 2, stride=2)
        self.d1 = _block(2 * c, c)
        self.out = nn.Conv2d(c, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        b = self.d2(torch.cat([self.u2(c), b], 1))
        a = self.d1(torch.cat([self.u1(b), a], 1))
        return self.out(a)


class TagReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3), nn.ReLU(), nn.Conv2d(16, 32, 3), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * (TAG - 4) ** 2, 64), nn.ReLU(), nn.Linear(64, len(TYPES)),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


CLASS_WEIGHT = torch.tensor([1.0, 1.5, 5.0])


def _augment(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    k = int(rng.integers(4))
    x, y = np.rot90(x, k, axes=(-2, -1)), np.rot90(y, k, axes=(-2, -1))
    if rng.random() < 0.5:
        x, y = x[..., ::-1], y[..., ::-1]
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


def train_segmenter(images: np.ndarray, masks: np.ndarray, seed: int, epochs: int, model: UNet | None = None,
                    lr: float = 3e-3, batch: int = 16) -> UNet:  # fmt: skip
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model or UNet()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(images)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s : s + batch]
            x, y = _augment(images[idx], masks[idx], rng)
            logits = model(torch.from_numpy(x[:, None]))
            loss = F.cross_entropy(logits, torch.from_numpy(y.astype(np.int64)), weight=CLASS_WEIGHT)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def segment(model: UNet, images: np.ndarray, batch: int = 64) -> np.ndarray:
    """Class probabilities, float32 (N, 3, H, W)."""
    out = []
    for s in range(0, len(images), batch):
        out.append(F.softmax(model(torch.from_numpy(images[s : s + batch, None])), 1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 3) + images.shape[1:], np.float32)


def crop(image: np.ndarray, center: tuple[int, int]) -> np.ndarray:
    r = TAG // 2
    p = np.pad(image, r)
    y, x = int(center[0]) + r, int(center[1]) + r
    return p[y - r : y + r + 1, x - r : x + r + 1].copy()  # a copy: a view would keep the padded image alive


def train_reader(crops: np.ndarray, labels: np.ndarray, seed: int, epochs: int = 30, batch: int = 64) -> TagReader:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TagReader()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    x_all, y_all = torch.from_numpy(crops[:, None].astype(np.float32)), torch.from_numpy(labels.astype(np.int64))
    model.train()
    for _ in range(epochs):
        order = torch.from_numpy(rng.permutation(len(crops)))
        for s in range(0, len(crops), batch):
            idx = order[s : s + batch]
            loss = F.cross_entropy(model(x_all[idx]), y_all[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def read_tags(model: TagReader, crops: np.ndarray) -> np.ndarray:
    """Type probabilities, float32 (N, len(TYPES))."""
    if len(crops) == 0:
        return np.zeros((0, len(TYPES)), np.float32)
    return F.softmax(model(torch.from_numpy(crops[:, None].astype(np.float32))), 1).numpy()


class VerdictNet(nn.Module):
    """End-to-end baseline: image -> pass probability per rule, with no intermediate facts."""

    def __init__(self, n_rules: int, c: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, c, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c, 2 * c, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(2 * c, 4 * c, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(4 * c, 4 * c, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
            nn.Flatten(), nn.Linear(4 * c * 16, 64), nn.ReLU(), nn.Linear(64, n_rules),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_verdicts(images: np.ndarray, passed: np.ndarray, seed: int, epochs: int, model: VerdictNet | None = None,
                   lr: float = 2e-3, batch: int = 16) -> VerdictNet:  # fmt: skip
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model or VerdictNet(passed.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(images))
        for s in range(0, len(images), batch):
            idx = order[s : s + batch]
            x, _ = _augment(images[idx], images[idx], rng)
            loss = F.binary_cross_entropy_with_logits(model(torch.from_numpy(x[:, None])), torch.from_numpy(passed[idx].astype(np.float32)))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_verdicts(model: VerdictNet, images: np.ndarray, batch: int = 64) -> np.ndarray:
    out = [torch.sigmoid(model(torch.from_numpy(images[s : s + batch, None]))).numpy() for s in range(0, len(images), batch)]
    return np.concatenate(out)
