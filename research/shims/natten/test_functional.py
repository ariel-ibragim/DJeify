"""Check the shim against a direct loop port of NATTEN's legacy CPU kernel index math."""

import itertools

import torch

from natten.functional import natten1dav, natten1dqkrpb, natten2dav, natten2dqkrpb


# --- loop port of NATTEN (<=0.17) natten_commons: get_window_start / get_pb_start ---
def window_start(index, length, K, d):
    ns = K // 2
    if d <= 1:
        return max(index - ns, 0) + (length - index - ns - 1 if index + ns >= length else 0)
    ni = index - ns * d
    if ni < 0:
        return index % d
    if index + ns * d >= length:
        imodd = index % d
        a = (length // d) * d
        b = length - a
        if imodd < b:
            return length - b + imodd - 2 * ns * d
        return a + imodd - K * d
    return ni


def pb_start(index, length, K, d):
    ns = K // 2
    if d <= 1:
        return ns + (ns - index if index < ns else 0) + (length - index - 1 - ns if index + ns >= length else 0)
    if index - ns * d < 0:
        return K - 1 - (index // d)
    if index + ns * d >= length:
        return (length - index - 1) // d
    return ns


def ref1d_qk(q, k, rpb, K, d):
    B, H, L, _ = q.shape
    out = torch.zeros(B, H, L, K, dtype=q.dtype)
    for i in range(L):
        s, p = window_start(i, L, K, d), pb_start(i, L, K, d)
        for n in range(K):
            out[:, :, i, n] = (q[:, :, i] * k[:, :, s + n * d]).sum(-1) + rpb[:, p + n]
    return out


def ref1d_av(a, v, K, d):
    B, H, L, D = v.shape
    out = torch.zeros(B, H, L, D, dtype=v.dtype)
    for i in range(L):
        s = window_start(i, L, K, d)
        for n in range(K):
            out[:, :, i] += a[:, :, i, n, None] * v[:, :, s + n * d]
    return out


def ref2d_qk(q, k, rpb, K, d):
    B, H, X, Y, _ = q.shape
    out = torch.zeros(B, H, X, Y, K * K, dtype=q.dtype)
    for x, y in itertools.product(range(X), range(Y)):
        sx, px = window_start(x, X, K, d), pb_start(x, X, K, d)
        sy, py = window_start(y, Y, K, d), pb_start(y, Y, K, d)
        for ki, kj in itertools.product(range(K), range(K)):
            out[:, :, x, y, ki * K + kj] = (q[:, :, x, y] * k[:, :, sx + ki * d, sy + kj * d]).sum(-1) + rpb[
                :, px + ki, py + kj
            ]
    return out


def ref2d_av(a, v, K, d):
    B, H, X, Y, D = v.shape
    out = torch.zeros(B, H, X, Y, D, dtype=v.dtype)
    for x, y in itertools.product(range(X), range(Y)):
        sx, sy = window_start(x, X, K, d), window_start(y, Y, K, d)
        for ki, kj in itertools.product(range(K), range(K)):
            out[:, :, x, y] += a[:, :, x, y, ki * K + kj, None] * v[:, :, sx + ki * d, sy + kj * d]
    return out


def test_1d():
    torch.manual_seed(0)
    for L, K, d in [(11, 3, 1), (23, 5, 2), (37, 5, 3), (40, 5, 8), (64, 7, 4)]:
        q, k, v = (torch.randn(2, 3, L, 4, dtype=torch.float64) for _ in range(3))
        rpb = torch.randn(3, 2 * K - 1, dtype=torch.float64)
        a = natten1dqkrpb(q, k, rpb, K, d)
        assert torch.allclose(a, ref1d_qk(q, k, rpb, K, d)), (L, K, d)
        p = a.softmax(-1)
        assert torch.allclose(natten1dav(p, v, K, d), ref1d_av(p, v, K, d)), (L, K, d)


def test_2d():
    torch.manual_seed(0)
    for X, Y, K, d in [(5, 9, 3, 1), (11, 13, 5, 2), (10, 16, 5, 2)]:
        q, k, v = (torch.randn(1, 2, X, Y, 4, dtype=torch.float64) for _ in range(3))
        rpb = torch.randn(2, 2 * K - 1, 2 * K - 1, dtype=torch.float64)
        a = natten2dqkrpb(q, k, rpb, K, d)
        assert torch.allclose(a, ref2d_qk(q, k, rpb, K, d)), (X, Y, K, d)
        p = a.softmax(-1)
        assert torch.allclose(natten2dav(p, v, K, d), ref2d_av(p, v, K, d)), (X, Y, K, d)


if __name__ == "__main__":
    test_1d()
    test_2d()
    print("natten shim matches reference")
