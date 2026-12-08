from typing import Callable, Optional, Tuple

import math
import torch
import torch.nn.functional as F
from utils.generation_utils import (
    cosine_schedule,
    gumbel_max_sample,
    mask_by_random_topk,
)


def _get_model_dtype(model: torch.nn.Module) -> torch.dtype:
    try:
        return next(model.parameters()).dtype
    except StopIteration:
        return torch.float32


def _infer_text_vocab_size(
    model: torch.nn.Module,
    device: torch.device,
    codebook_size: int,
    text_vocab_size: Optional[int],
) -> int:
    if text_vocab_size is not None:
        return text_vocab_size
    dummy = torch.zeros(1, 1, dtype=torch.long, device=device)
    vocab_total = model(dummy, infer=True).logits.size(-1)
    return int(vocab_total - codebook_size)


def _build_visual_mapping(
    x: torch.LongTensor,
    *,
    code_start: Optional[int],
    seq_len: int,
    newline_id: int,
    mask_token_id: int,
    code_end: Optional[int] = None,
) -> Tuple[int, int, torch.LongTensor, torch.LongTensor, torch.BoolTensor]:
    """Map sequence positions to the image grid, excluding newline tokens."""
    device = x.device
    _, P = x.shape

    if code_start is None:
        mask_pos = torch.where(x[0] == mask_token_id)[0]
        if mask_pos.numel() == 0:
            raise ValueError("Cannot infer code_start because no mask token is found.")
        code_start = int(mask_pos.min().item())

    if code_end is None:
        # Exclude the final image and answer delimiters.
        code_end = P - 2

    visual_region = torch.arange(code_start, code_end, device=device)
    visual_tokens = x[0, code_start:code_end]
    valid_visual_pos = visual_region[visual_tokens != newline_id]

    if valid_visual_pos.numel() != seq_len:
        raise ValueError(
            f"Expected {seq_len} visual tokens after removing newline tokens, "
            f"but got {valid_visual_pos.numel()}. Please check code_start/code_end/newline_id."
        )

    pos2compact = torch.full((P,), -1, dtype=torch.long, device=device)
    pos2compact[valid_visual_pos] = torch.arange(seq_len, device=device)

    visual_pos_mask = torch.zeros((P,), dtype=torch.bool, device=device)
    visual_pos_mask[valid_visual_pos] = True

    return code_start, code_end, valid_visual_pos, pos2compact, visual_pos_mask


def _grid_size(seq_len: int, newline_every: int) -> Tuple[int, int]:
    width = int(newline_every)
    height = int(seq_len // width) if width > 0 else int(math.sqrt(seq_len))
    if height * width != seq_len:
        side = int(math.sqrt(seq_len))
        height, width = side, side
    if height * width != seq_len:
        raise ValueError(f"seq_len={seq_len} cannot be reshaped into a valid 2D grid.")
    return height, width


def _make_kernel(*, window, device, dtype):
    if window <= 0 or window % 2 != 1:
        raise ValueError("neighbor_window must be a positive odd integer")
    kernel = torch.ones(1, 1, window, window, device=device) / float(window * window)
    return kernel.to(dtype=dtype)


@torch.no_grad()
def generate_i2i_with_scr(
    model,
    prompt: torch.LongTensor,
    *,
    seq_len: int = 1024,
    newline_every: int = 16,
    timesteps: int = 5,
    mask_token_id: int = 126336,
    newline_id: int = 126084,
    temperature: float = 1.0,
    code_start: Optional[int] = None,
    codebook_size: int = 8192,
    noise_schedule: Callable[[torch.Tensor], torch.Tensor] = cosine_schedule,
    text_vocab_size: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
    lambda_scr: float = 0.7,
    tau_scr: float = 0.5,
    neighbor_window: int = 5,
) -> torch.LongTensor:
    """Parallel decoding with spatial consistency ranking."""
    device = next(model.parameters()).device
    dtype = _get_model_dtype(model)
    prompt = prompt.to(device)
    (B, _) = prompt.shape
    if B != 1:
        raise ValueError(
            "batch > 1 is not supported; please wrap this function in a loop."
        )
    x = prompt.clone()
    (code_start, _, valid_visual_pos, pos2compact, visual_pos_mask) = (
        _build_visual_mapping(
            x,
            code_start=code_start,
            seq_len=seq_len,
            newline_id=newline_id,
            mask_token_id=mask_token_id,
        )
    )
    (height, width) = _grid_size(seq_len, newline_every)
    kernel = _make_kernel(window=neighbor_window, device=device, dtype=dtype)
    pad = neighbor_window // 2
    text_vocab_size = _infer_text_vocab_size(
        model, device, codebook_size, text_vocab_size
    )
    vocab_offset = text_vocab_size
    vq_token_start = vocab_offset
    vq_token_end = vocab_offset + codebook_size - 1
    vq_mask = (x == mask_token_id) & visual_pos_mask.unsqueeze(0)
    unknown_cnt = vq_mask.sum(dim=1, keepdim=True)
    init_vq_len = unknown_cnt.clone()
    for step in range(timesteps):
        if unknown_cnt.item() == 0:
            break
        if step < timesteps - 1:
            frac = noise_schedule(torch.tensor([(step + 1) / timesteps], device=device))
            keep_n = (init_vq_len.float() * frac).floor().clamp_min(1).long()
            keep_n = torch.minimum(keep_n, unknown_cnt)
        else:
            keep_n = torch.zeros_like(unknown_cnt)
        logits = model(x, infer=True).logits[
            :, vq_mask[0], vocab_offset : vocab_offset + codebook_size
        ]
        sampled = gumbel_max_sample(logits, temperature, generator=generator).clamp(
            0, codebook_size - 1
        )
        sampled_full = (sampled + vocab_offset).clamp(vq_token_start, vq_token_end)
        probs = torch.softmax(logits, dim=-1)
        raw_conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        flat_idx = vq_mask.nonzero(as_tuple=False)[:, 1]
        x.view(-1)[flat_idx] = sampled_full.view(-1)
        final_conf = raw_conf
        valid_pred = pos2compact[flat_idx] >= 0
        if lambda_scr > 0 and valid_pred.any():
            pred_indices = torch.where(valid_pred)[0]
            compact_idx = pos2compact[flat_idx[pred_indices]]
            r = compact_idx // width
            c = compact_idx % width
            valid_coords = (r >= 0) & (r < height) & (c >= 0) & (c < width)
            pred_indices = pred_indices[valid_coords]
            r = r[valid_coords]
            c = c[valid_coords]
            if pred_indices.numel() > 0:
                conf_field = torch.ones(
                    (1, 1, height, width), device=device, dtype=dtype
                )
                conf_values = raw_conf[0, pred_indices].to(dtype)
                conf_field[0, 0, r, c] = conf_values
                consensus_field = F.conv2d(conf_field, kernel, padding=pad)
                c_avg = consensus_field[0, 0, r, c].to(raw_conf.dtype)
                c_i = raw_conf[0, pred_indices]
                refined_values = torch.where(
                    c_i < tau_scr, (1.0 - lambda_scr) * c_i + lambda_scr * c_avg, c_i
                )
                refined_conf = raw_conf.clone()
                refined_conf[0, pred_indices] = refined_values
                final_conf = refined_conf
        mask_sel = mask_by_random_topk(
            keep_n.squeeze(1), final_conf, temperature=temperature, generator=generator
        )
        x.view(-1)[flat_idx[mask_sel.view(-1)]] = mask_token_id
        vq_mask = (x == mask_token_id) & visual_pos_mask.unsqueeze(0)
        unknown_cnt = vq_mask.sum(dim=1, keepdim=True)
    vq_ids = x[0, valid_visual_pos].view(1, seq_len)
    if (vq_ids == mask_token_id).any():
        raise RuntimeError("Some mask tokens remain before decoding.")
    if (vq_ids < vq_token_start).any() or (vq_ids > vq_token_end).any():
        raise RuntimeError(
            f"Invalid VQ token ids: min={int(vq_ids.min().item())}, max={int(vq_ids.max().item())}, valid range=[{vq_token_start}, {vq_token_end}]."
        )
    return vq_ids
