"""Pure-PyTorch replacement for the NATTEN <=0.17 functional ops used by allin1.

NATTEN's legacy ops (natten1dqkrpb, natten1dav, natten2dqkrpb, natten2dav) were removed in newer
NATTEN releases and old wheels don't exist for current PyTorch. These are exact re-implementations
of the same semantics (window clamped at borders, dilation groups, relative positional bias),
built from gather + sum. Slower than the fused CUDA kernels but fine for inference.

Neighborhood semantics (per axis, length L, kernel K, dilation d):
  token i belongs to dilation group g = i % d at sub-index j = i // d; the group's sub-sequence has
  Ld = (L - 1 - g) // d + 1 tokens. Its window starts at clamp(j - K//2, 0, Ld - K) in sub-sequence
  coordinates; neighbor n is sub-index start + n, i.e. token g + (start + n) * d.
  The relative-position-bias index is (start + n) - j + K - 1, in [0, 2K - 2].
"""

import torch

__all__ = ["natten1dqkrpb", "natten1dav", "natten2dqkrpb", "natten2dav"]


def _neighbors(length: int, kernel_size: int, dilation: int, device):
    i = torch.arange(length, device=device)
    g = i % dilation
    j = torch.div(i, dilation, rounding_mode="floor")
    group_len = torch.div(length - 1 - g, dilation, rounding_mode="floor") + 1
    if int(group_len.min()) < kernel_size:
        raise ValueError(
            f"length {length} too small for kernel_size {kernel_size} with dilation {dilation}"
        )
    start = torch.minimum((j - kernel_size // 2).clamp(min=0), group_len - kernel_size)
    sub = start[:, None] + torch.arange(kernel_size, device=device)[None, :]  # (L, K)
    idx = g[:, None] + sub * dilation
    bias = sub - j[:, None] + kernel_size - 1
    return idx, bias


def natten1dqkrpb(query, key, rpb, kernel_size, dilation):
    """query/key: (B, H, L, D); rpb: (H, 2K-1) or None -> attn (B, H, L, K)."""
    idx, bias = _neighbors(query.shape[2], kernel_size, dilation, query.device)
    k_nb = key[:, :, idx]  # (B, H, L, K, D)
    attn = torch.einsum("bhld,bhlkd->bhlk", query, k_nb)
    if rpb is not None:
        attn = attn + rpb[:, bias].to(attn.dtype)  # (H, L, K)
    return attn


def natten1dav(attn, value, kernel_size, dilation):
    """attn: (B, H, L, K); value: (B, H, L, D) -> (B, H, L, D)."""
    idx, _ = _neighbors(value.shape[2], kernel_size, dilation, value.device)
    v_nb = value[:, :, idx]  # (B, H, L, K, D)
    return torch.einsum("bhlk,bhlkd->bhld", attn.to(v_nb.dtype), v_nb)


def _gather2d(x, ix, iy):
    # x: (B, H, X, Y, D) -> (B, H, X, Y, K, K, D)
    x = x[:, :, ix]  # (B, H, X, K, Y, D)
    x = x[:, :, :, :, iy]  # (B, H, X, K, Y, K, D)
    return x.permute(0, 1, 2, 4, 3, 5, 6)


def natten2dqkrpb(query, key, rpb, kernel_size, dilation):
    """query/key: (B, H, X, Y, D); rpb: (H, 2K-1, 2K-1) or None -> attn (B, H, X, Y, K*K)."""
    B, H, X, Y, _ = query.shape
    ix, bx = _neighbors(X, kernel_size, dilation, query.device)
    iy, by = _neighbors(Y, kernel_size, dilation, query.device)
    k_nb = _gather2d(key, ix, iy)
    attn = torch.einsum("bhxyd,bhxyijd->bhxyij", query, k_nb)
    if rpb is not None:
        attn = attn + rpb[:, bx[:, None, :, None], by[None, :, None, :]].to(attn.dtype)
    return attn.reshape(B, H, X, Y, kernel_size * kernel_size)


def natten2dav(attn, value, kernel_size, dilation):
    """attn: (B, H, X, Y, K*K); value: (B, H, X, Y, D) -> (B, H, X, Y, D)."""
    B, H, X, Y, _ = value.shape
    ix, _ = _neighbors(X, kernel_size, dilation, value.device)
    iy, _ = _neighbors(Y, kernel_size, dilation, value.device)
    v_nb = _gather2d(value, ix, iy)
    a = attn.reshape(B, H, X, Y, kernel_size, kernel_size).to(v_nb.dtype)
    return torch.einsum("bhxyij,bhxyijd->bhxyd", a, v_nb)
