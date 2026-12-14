"""PyTorch scaled-dot-product attention for the Wan modules."""
import os

import torch
import torch.nn.functional as F


def sdpa_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0.0, softmax_scale=None, q_scale=None, causal=False,
                   window_size=(-1, -1), deterministic=False, dtype=None, version=None):
    """flash_attention of wan.modules.attention on torch SDPA."""
    assert q_lens is None and window_size == (-1, -1)
    dt = dtype or torch.bfloat16
    out_dtype = q.dtype
    if q_scale is not None:
        q = q * q_scale
    q, k, v = (x.to(dt).transpose(1, 2) for x in (q, k, v))
    mask = None
    if k_lens is not None:
        mask = (torch.arange(k.shape[2], device=k.device)[None, :] < k_lens.to(k.device)[:, None])[:, None, None, :]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale)
    return out.transpose(1, 2).contiguous().to(out_dtype)


def use_sdpa_attention():
    """Use torch SDPA in every attention layer unless DECODE_USE_FLASH_ATTN=1."""
    if os.environ.get("DECODE_USE_FLASH_ATTN", "") == "1":
        return False
    import wan.modules.attention as wan_attention
    import wan.modules.model as wan_model

    wan_attention.FLASH_ATTN_2_AVAILABLE = False
    wan_attention.FLASH_ATTN_3_AVAILABLE = False
    wan_model.flash_attention = sdpa_attention
    return True
