import math
from typing import Optional
import torch


def cosine_schedule(t: torch.Tensor) -> torch.Tensor:
    """Cosine mask schedule."""
    return torch.cos(0.5 * math.pi * t)


def gumbel_noise(
    t: torch.Tensor, *, generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    """Sample Gumbel noise."""
    if generator is None:
        u = torch.rand_like(t)
    else:
        u = torch.rand(t.shape, device=t.device, dtype=t.dtype, generator=generator)
    return -torch.log(-torch.log(u + 1e-20) + 1e-20)


def gumbel_max_sample(
    logits: torch.Tensor,
    tau: float = 1.0,
    *,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Gumbel-Max sampling; tau=0 uses argmax."""
    if tau == 0.0:
        return logits.argmax(dim=-1)
    g = gumbel_noise(logits, generator=generator)
    return (logits / tau + g).argmax(dim=-1)


def mask_by_random_topk(
    mask_len: torch.Tensor,  # (B,) number of tokens to keep masked
    probs: torch.Tensor,  # (B, L) sampled token probability
    *,
    temperature: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> torch.BoolTensor:
    """True positions remain masked in the next step."""
    g = gumbel_noise(probs, generator=generator)
    confidence = (
        torch.log(probs.clamp_min(1e-20)) + temperature * g
    )  # higher = more confident
    sorted_conf = torch.sort(confidence, dim=-1).values  # ascending
    k = mask_len.long().unsqueeze(1).clamp_(0, probs.size(1) - 1)
    cut_off = torch.gather(sorted_conf, 1, k)  # (B,1)
    return confidence < cut_off
