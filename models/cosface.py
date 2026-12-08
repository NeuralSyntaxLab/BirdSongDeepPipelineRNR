"""CosFace (Large Margin Cosine Loss, Wang et al. 2018) on frame-level encoder embeddings.

Every annotated frame is pulled towards a learned unit-norm prototype of its syllable type and away from
the other prototypes by an additive cosine margin m:

    logit_j = s * (cos(theta_j) - m * [j == y])

With within-bird negatives (cosface_within_bird) the softmax of a frame only runs over the classes of its own bird
(`allowed`), since label ids of different birds are unrelated and need not be pushed apart.

The loss acts on `features(x)`: a projector (LayerNorm -> Linear -> GELU -> Linear, projector_hidden_dim > 0) on
top of the encoder, or the encoder output itself (projector_hidden_dim = 0, the old architecture). With a
projector the encoder output stays the general-purpose ("foundation") embedding and the projector output is the
CosFace-shaped one; embed.py extracts either (--features encoder|projector). The projector is named `projector`
so load_pretrained_state from MAE/OSC (whose heads are `head` / `proj`) only transfers `encoder.*`; it gets the
full lr in engine/optim.py (no "encoder" in its name) while the encoder gets lr * encoder_lr_scale.
"""

import torch
from torch import nn
import torch.nn.functional as F

from .rmr import RMREncoder


class CosFaceHead(nn.Module):
    """Unit-norm class prototypes; returns cosine similarities (N, C)."""

    def __init__(self, dim: int, num_classes: int):
        super().__init__()
        self.prototypes = nn.Parameter(F.normalize(torch.randn(num_classes, dim), dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1, eps=1e-8) @ F.normalize(self.prototypes, dim=1, eps=1e-8).T


def cosface_loss(cos: torch.Tensor, targets: torch.Tensor, scale: float = 30.0, margin: float = 0.35,
                 allowed: torch.Tensor = None):
    """cos: (N, C) cosine similarities, targets: (N,) class ids in [0, C). allowed: optional (N, C) bool, the
    classes each row competes with (its target must be allowed); the others get -inf logits. Returns the mean loss."""
    logits = scale * (cos - margin * F.one_hot(targets, cos.shape[1]).to(cos.dtype))
    if allowed is not None:
        logits = logits.masked_fill(~allowed, float('-inf'))
    return F.cross_entropy(logits, targets)


class CosFaceNet(nn.Module):
    """RMR encoder [+ projector] + CosFace prototype head. Output: (B, T, C) cosines."""

    def __init__(self,
                 num_classes: int,
                 input_dim: int = 256,
                 hidden_dim: int = 512,
                 num_layers: int = 2,
                 encoder_dropout: float = 0.25,
                 projector_hidden_dim: int = 0,
                 projector_dim: int = 256):
        super().__init__()
        self.encoder = RMREncoder(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=num_layers,
                                  dropout=encoder_dropout)
        self.projector = None
        if projector_hidden_dim:
            self.projector = nn.Sequential(nn.LayerNorm(hidden_dim),
                                           nn.Linear(hidden_dim, projector_hidden_dim),
                                           nn.GELU(),
                                           nn.Linear(projector_hidden_dim, projector_dim))
        self.head = CosFaceHead(projector_dim if projector_hidden_dim else hidden_dim, num_classes)

    def features(self, x):
        """(B, T, D) embeddings the CosFace loss acts on (projector output, or the encoder output without one)."""
        h = self.encoder(x)
        return self.projector(h) if self.projector is not None else h

    def forward(self, x):
        return self.head(self.features(x))
