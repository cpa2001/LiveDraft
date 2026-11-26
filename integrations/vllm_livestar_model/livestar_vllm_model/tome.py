"""ToMe as LiveStar runs it: ``inference/modeling_livestar_chat.py`` ported line for line.

Torch only, so the equivalence test imports it without vLLM. Only the merge path is
kept (LiveStar never unmerges) and ``merge_tokens`` takes the head count instead of
reading ``self.config.llm_config``; every tensor operation is the original's, in the
original order, so the same input on the same device gives the same bits.
"""

import torch


def bipartite_soft_matching(metric, r):
    """ToMe with a balanced matching set (50%, 50%); ``metric`` is [batch, tokens, channels]."""
    t = metric.shape[1]
    r = min(r, t // 2)
    assert r > 0, r

    with torch.no_grad():
        metric = metric / metric.norm(dim=-1, keepdim=True)
        a, b = metric[..., ::2, :], metric[..., 1::2, :]
        scores = a @ b.transpose(-1, -2)

        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]

        unm_idx = edge_idx[..., r:, :]  # unmerged tokens
        src_idx = edge_idx[..., :r, :]  # merged tokens
        dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)

    def merge(x):
        src, dst = x[..., ::2, :], x[..., 1::2, :]
        n, t1, c = src.shape
        unm = src.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))
        src = src.gather(dim=-2, index=src_idx.expand(n, r, c))
        dst = dst.scatter_add(-2, dst_idx.expand(n, r, c), src)
        return torch.cat([unm, dst], dim=1)

    return merge


def merge_wavg(merge, x, size=None):
    """Merge by a size-weighted average; returns the merged tensor and the new sizes."""
    if size is None:
        size = torch.ones_like(x[..., 0, None])
    x = merge(x * size)
    size = merge(size)
    return x / size, size


def merge_schedule(tokens, target):
    """How many tokens each round removes: at most half, until ``target`` remain."""
    assert tokens > target, "%d should be greater than %d" % (tokens, target)
    rounds = []
    while tokens != target:
        if tokens - target <= tokens // 2:
            rounds.append(tokens - target)
            break
        rounds.append(tokens // 2)
        tokens -= tokens // 2
    return rounds


def merge_tokens(x, target, num_heads):
    """``InternVLChatModel.merge_tokens``: [b, p, c] -> [b, target, c]."""
    size = None
    b, p, c = x.shape
    dim = c // num_heads
    for r in merge_schedule(p, target):
        metric = x.reshape(b, p, num_heads, dim).mean(2)
        merge = bipartite_soft_matching(metric, r)
        x, size = merge_wavg(merge, x, size)
        _, p, _ = x.shape
    return x
