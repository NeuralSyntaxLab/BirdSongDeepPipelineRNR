"""Optional: run birdsong_mae's _QKNormAttention through torch's fused scaled_dot_product_attention.

birdsong_mae computes attention explicitly (q @ k^T, softmax, @ v), which materialises the (B, heads, N, N) matrix.
F.scaled_dot_product_attention computes the same softmax(q k^T * scale) v (same QK-LayerNorm, same scale
head_dim^-0.5, no dropout in SongMAE) with flash / memory-efficient kernels. Patched at runtime on the imported class,
the model file is not edited, and checkpoints are identical (no parameter changes). Only the path SongMAE uses
(no key_padding_mask, no query chunking) is replaced; the others fall through to the original method.
"""

import torch
import torch.nn.functional as F

_ORIG = {}


def enable(sm):
    """Patch sm._QKNormAttention.forward (idempotent). sm = birdsong_mae.models.songmae."""
    cls = sm._QKNormAttention
    if cls in _ORIG:
        return
    orig = cls.forward
    _ORIG[cls] = orig

    def forward(self, x, key_padding_mask=None, chunk_size=None):
        if key_padding_mask is not None or (chunk_size is not None and chunk_size < x.shape[1]):
            return orig(self, x, key_padding_mask=key_padding_mask, chunk_size=chunk_size)
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)  # LayerNorm runs in fp32 under autocast
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0,
                                             scale=self.scale)
        return self.proj_drop(self.proj(out.transpose(1, 2).reshape(B, N, C)))

    cls.forward = forward


def disable(sm):
    cls = sm._QKNormAttention
    if cls in _ORIG:
        cls.forward = _ORIG.pop(cls)
