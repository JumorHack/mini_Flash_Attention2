"""朴素 PyTorch attention 参考实现，作为正确性 ground truth。"""
import math
import torch


def reference_attention(q, k, v, causal=False, sm_scale=None):
    """
    输入 / 输出形状: (B, H, N, D)
    用最直接的方式算 softmax(QK^T / sqrt(d)) V，作为 FA2 的对照。
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])

    s = torch.matmul(q, k.transpose(-2, -1)) * sm_scale  # (B, H, N, N)

    if causal:
        N = q.shape[-2]
        mask = torch.triu(
            torch.ones(N, N, device=q.device, dtype=torch.bool),
            diagonal=1,
        )
        s = s.masked_fill(mask, float("-inf"))

    p = torch.softmax(s, dim=-1)
    return torch.matmul(p, v)
