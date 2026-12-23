"""WanAR DiT with Gather/Scatter token routing between world / ego branches.

Architecture:

    1. Shared ``enc_blocks`` process the full noisy latent. Intermediate
       features at a configurable set of tap layers are cached for the mask
       head.
    2. After the encoder, a DPT-style mask head predicts a soft mask from
       those enc taps, conditioned on the ego_state tokens via
       cross-attention (zero-initialised so at step 0 the mask head is a pure
       enc-feature DPT).
    3. The predicted mask is thresholded into a hard 0/1 partition with
       optional spatial / temporal neighbor expansion (``routing_dilation``,
       ``routing_temporal_dilation``). Each decoder stack
       (``world_dec_blocks`` / ``ego_dec_blocks``) gathers only its routed
       subset of tokens (padded to per-batch max routed length, with 3D RoPE,
       causal chunk mask, and text context aligned via original token indices),
       processes them conditioned only on its own role state, and scatters the
       updated tokens back to their original spatiotemporal positions.
    4. Per-token hard fusion with the un-dilated partition:
       ``x = m · x_world + (1 - m) · x_ego`` (m in {0, 1}).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import (
        BlockMask as _FlexBlockMask,
        create_block_mask as _create_flex_block_mask,
        flex_attention as _flex_attention_fn,
    )
    _HAS_FLEX_ATTENTION = True
except Exception:  # pragma: no cover - older torch
    _FlexBlockMask = None
    _create_flex_block_mask = None
    _flex_attention_fn = None
    _HAS_FLEX_ATTENTION = False

_COMPILED_FLEX_ATTENTION = None


def _run_flex_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_mask: Any) -> torch.Tensor:
    if torch.compiler.is_compiling():
        return _flex_attention_fn(q, k, v, block_mask=block_mask)
    global _COMPILED_FLEX_ATTENTION
    if _COMPILED_FLEX_ATTENTION is None:
        _COMPILED_FLEX_ATTENTION = torch.compile(_flex_attention_fn)
    return _COMPILED_FLEX_ATTENTION(q, k, v, block_mask=block_mask)


def build_causal_block_mask(
    num_sink_frames: int,
    num_cond_frames: int,
    num_chunk_frames: int,
    num_chunks: int,
    h_patches: int,
    w_patches: int,
    device: torch.device,
) -> Any:
    """Build a FlexAttention BlockMask equivalent to ``build_causal_mask``."""
    tokens_per_frame = h_patches * w_patches
    tokens_sink = num_sink_frames * tokens_per_frame
    tokens_cond = num_cond_frames * tokens_per_frame
    tokens_chunk = num_chunk_frames * tokens_per_frame
    cond_end = tokens_sink + tokens_cond
    total = cond_end + tokens_chunk * num_chunks

    def mask_mod(b, h, q_idx, kv_idx):
        q_is_sink = q_idx < tokens_sink
        q_is_cond = (q_idx >= tokens_sink) & (q_idx < cond_end)
        q_is_chunk = q_idx >= cond_end
        allow_sink = q_is_sink & (kv_idx < tokens_sink)
        allow_cond = q_is_cond & (kv_idx >= tokens_sink) & (kv_idx < cond_end)
        q_chunk_id = (q_idx - cond_end) // tokens_chunk
        kv_chunk_id = (kv_idx - cond_end) // tokens_chunk
        allow_chunk = q_is_chunk & ((kv_idx < cond_end) | (kv_chunk_id <= q_chunk_id))
        return allow_sink | allow_cond | allow_chunk

    return _create_flex_block_mask(
        mask_mod, B=None, H=None, Q_LEN=total, KV_LEN=total, device=device
    )

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin

from wem.utils.masks import resize_soft_mask
from .mask_head import DPTMaskHead
from .primitives import (
    Head,
    WanCrossAttention,
    WanLayerNorm,
    WanRMSNorm,
    build_rope_cos_sin,
    rope_apply,
    rope_apply_cos_sin,
    rope_apply_indexed,
    rope_params,
    sinusoidal_embedding_1d,
)


def build_causal_mask(
    num_sink_frames: int,
    num_cond_frames: int,
    num_chunk_frames: int,
    num_chunks: int,
    h_patches: int,
    w_patches: int,
    device: torch.device,
) -> torch.Tensor:
    tokens_per_frame = h_patches * w_patches
    tokens_sink = num_sink_frames * tokens_per_frame
    tokens_cond = num_cond_frames * tokens_per_frame
    tokens_chunk = num_chunk_frames * tokens_per_frame
    total = tokens_sink + tokens_cond + tokens_chunk * num_chunks

    mask = torch.zeros(total, total, device=device, dtype=torch.bool)
    if tokens_sink > 0:
        mask[:tokens_sink, :tokens_sink] = 1

    cond_start = tokens_sink
    cond_end = cond_start + tokens_cond
    if tokens_cond > 0:
        mask[cond_start:cond_end, cond_start:cond_end] = 1

    for i in range(num_chunks):
        start = cond_end + i * tokens_chunk
        end = start + tokens_chunk
        if tokens_sink > 0:
            mask[start:end, :tokens_sink] = 1
        if tokens_cond > 0:
            mask[start:end, cond_start:cond_end] = 1
        mask[start:end, cond_end:end] = 1
    return mask


class WanARSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: Tuple[int, int] = (-1, -1),
        num_sink_frames: int = 0,
        num_cond_frames: int = 1,
        num_chunk_frames: int = 20,
        num_chunks: int = 2,
        qk_norm: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qk_norm = qk_norm
        self.eps = eps
        self.window_size = window_size

        self.num_sink_frames = num_sink_frames
        self.num_cond_frames = num_cond_frames
        self.num_chunk_frames = num_chunk_frames
        self.num_chunks = num_chunks

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self._causal_mask_cache: Dict[Tuple[int, int, str, int], torch.Tensor] = {}

    def _causal_mask(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        key = (h, w, device.type, -1 if device.index is None else device.index)
        cached = self._causal_mask_cache.get(key)
        if cached is not None and cached.device == device:
            return cached
        mask = build_causal_mask(
            num_sink_frames=self.num_sink_frames,
            num_cond_frames=self.num_cond_frames,
            num_chunk_frames=self.num_chunk_frames,
            num_chunks=self.num_chunks,
            h_patches=h,
            w_patches=w,
            device=device,
        )
        self._causal_mask_cache[key] = mask
        return mask

    def forward(
        self,
        x: torch.Tensor,
        seq_lens: torch.Tensor,
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor,
        key_bias: Optional[torch.Tensor] = None,
        token_indices: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        precomputed_attn_mask: Optional[torch.Tensor] = None,
        precomputed_block_mask: Optional[Any] = None,
    ) -> torch.Tensor:
        """
        Args:
            x:                     (B, L, C) or gathered (B, L_sub, C)
            seq_lens:              (B,) valid token count per sample
            grid_sizes:            (B, 3) = (F_patches, H_patches, W_patches)
            freqs:                 RoPE freqs
            key_bias:              optional (B, L) additive per-key bias (legacy full-seq mode)
            token_indices:         optional (B, L_sub) original flat token indices for gathered mode
            valid_mask:            optional (B, L_sub) bool mask for valid (non-padded) gathered tokens
            rope_cos_sin:          optional precomputed (cos, sin) tensors to avoid per-layer RoPE rebuilds
            precomputed_attn_mask: optional precomputed (1|B, 1, S, S) SDPA attention mask
        """
        target_dtype = self.q.weight.dtype
        if x.dtype != target_dtype:
            x = x.to(dtype=target_dtype)
        b, s = x.shape[:2]
        n, d = self.num_heads, self.head_dim

        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)

        if rope_cos_sin is not None:
            cos, sin = rope_cos_sin
            q = rope_apply_cos_sin(q, cos, sin)
            k = rope_apply_cos_sin(k, cos, sin)
        elif token_indices is not None:
            q = rope_apply_indexed(q, grid_sizes, freqs, token_indices)
            k = rope_apply_indexed(k, grid_sizes, freqs, token_indices)
        else:
            q = rope_apply(q, grid_sizes, freqs)
            k = rope_apply(k, grid_sizes, freqs)
        if q.dtype != v.dtype:
            q = q.to(dtype=v.dtype)
            k = k.to(dtype=v.dtype)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if precomputed_block_mask is not None and _HAS_FLEX_ATTENTION:
            out = _run_flex_attention(q, k, v, block_mask=precomputed_block_mask)
        else:
            if precomputed_attn_mask is not None:
                attn_mask = precomputed_attn_mask
            else:
                _, h, w = grid_sizes[0].tolist()
                causal = self._causal_mask(h, w, x.device)
                if token_indices is not None:
                    idx = token_indices.clamp(0, causal.size(0) - 1)
                    sub_causal = causal[idx[:, :, None], idx[:, None, :]]  # (B, L_sub, L_sub)
                    if valid_mask is not None:
                        diag = torch.eye(s, device=x.device, dtype=torch.bool).unsqueeze(0)
                        allow = (sub_causal & valid_mask[:, None, :]) | (diag & (~valid_mask[:, :, None]))
                    else:
                        allow = sub_causal
                    attn_mask = torch.zeros(b, 1, s, s, device=x.device, dtype=q.dtype)
                    attn_mask.masked_fill_(~allow.unsqueeze(1), float("-inf"))
                else:
                    attn_mask = torch.zeros_like(causal, dtype=q.dtype)
                    attn_mask.masked_fill_(causal == 0, float("-inf"))
                    attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)

                    if key_bias is not None:
                        if key_bias.dtype != q.dtype:
                            key_bias = key_bias.to(dtype=q.dtype)
                        attn_mask = attn_mask + key_bias[:, None, None, :]  # broadcast to (B, 1, L, L)

            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        out = out.transpose(1, 2).flatten(2)
        out = self.o(out)
        if valid_mask is not None:
            out = out * valid_mask.unsqueeze(-1).to(out.dtype)
        return out


class WanARAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        window_size: Tuple[int, int] = (-1, -1),
        num_sink_frames: int = 0,
        num_cond_frames: int = 1,
        num_chunk_frames: int = 10,
        num_chunks: int = 2,
        qk_norm: bool = True,
        cross_attn_norm: bool = False,
        state_attn_norm: bool = False,
        eps: float = 1e-6,
        layer_idx: int = -1,
        use_state_conditioning: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        self.layer_idx = layer_idx
        self.use_state_conditioning = use_state_conditioning

        self.num_sink_frames = num_sink_frames
        self.num_cond_frames = num_cond_frames
        self.num_chunk_frames = num_chunk_frames
        self.num_chunks = num_chunks

        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanARSelfAttention(
            dim,
            num_heads,
            window_size,
            num_sink_frames,
            num_cond_frames,
            num_chunk_frames,
            num_chunks,
            qk_norm,
            eps,
        )
        self.norm3 = (
            WanLayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        )
        self.cross_attn = WanCrossAttention(
            dim, num_heads, (-1, -1), qk_norm, eps
        )

        if use_state_conditioning:
            self.norm_state_1 = (
                WanLayerNorm(dim, eps, elementwise_affine=True)
                if state_attn_norm else nn.Identity()
            )
            self.state_cross_attn = WanCrossAttention(
                dim, num_heads, (-1, -1), qk_norm, eps
            )
            self.state_ffn = nn.Sequential(
                nn.Linear(dim, ffn_dim),
                nn.GELU(approximate="tanh"),
                nn.Linear(ffn_dim, dim),
            )
            self.norm_state_2 = WanLayerNorm(dim, eps)

        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )

        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim ** 0.5)

    def forward(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        seq_lens: torch.Tensor,
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor,
        context: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        context_lens: Optional[torch.Tensor],
        world_state: Optional[torch.Tensor],
        world_state_lens: Optional[torch.Tensor],
        ego_state: Optional[torch.Tensor],
        ego_state_lens: Optional[torch.Tensor],
        key_bias: Optional[torch.Tensor] = None,
        query_mask: Optional[torch.Tensor] = None,
        token_indices: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        precomputed_attn_mask: Optional[torch.Tensor] = None,
        precomputed_block_mask: Optional[Any] = None,
        split_tokens: Optional[int] = None,
        dual_ctx_routing: Optional[Tuple[bool, bool, int, Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        assert e.dtype == torch.float32
        with torch.amp.autocast("cuda", dtype=torch.float32):
            e = (self.modulation.unsqueeze(0) + e).chunk(6, dim=2)
        branch_query_mask = None
        if query_mask is not None:
            branch_query_mask = query_mask.to(device=x.device, dtype=x.dtype)
        elif valid_mask is not None:
            branch_query_mask = valid_mask.unsqueeze(-1).to(device=x.device, dtype=x.dtype)

        y = self.self_attn(
            self.norm1(x).float() * (1 + e[1].squeeze(2)) + e[0].squeeze(2),
            seq_lens,
            grid_sizes,
            freqs,
            key_bias=key_bias,
            token_indices=token_indices,
            valid_mask=valid_mask,
            rope_cos_sin=rope_cos_sin,
            precomputed_attn_mask=precomputed_attn_mask,
            precomputed_block_mask=precomputed_block_mask,
        )
        with torch.amp.autocast("cuda", dtype=torch.float32):
            self_attn_update = y * e[2].squeeze(2)
            if branch_query_mask is not None:
                self_attn_update = self_attn_update * branch_query_mask
            x = x + self_attn_update

        state_ffn_out = 0.0
        if self.use_state_conditioning:
            state_parts = [state for state in (world_state, ego_state) if state is not None]
            if state_parts:
                joint_state = torch.cat(state_parts, dim=1)
                if len(state_parts) == 1:
                    joint_state_lens = world_state_lens if world_state is not None else ego_state_lens
                else:
                    joint_state_lens = None
                z = self.state_cross_attn(
                    self.norm_state_1(x), joint_state, joint_state_lens
                )
                state_ffn_out = self.state_ffn(self.norm_state_2(z))
                if branch_query_mask is not None:
                    state_ffn_out = state_ffn_out * branch_query_mask

        x_norm = self.norm3(x)
        if isinstance(context, tuple) and len(context) == 2:
            context_prev, context_curr = context
            if dual_ctx_routing is not None:
                has_prev, has_curr, k_prev, is_prev = dual_ctx_routing
                if not has_curr:
                    cross = self.cross_attn(x_norm, context_prev, context_lens)
                elif not has_prev:
                    cross = self.cross_attn(x_norm, context_curr, context_lens)
                elif x_norm.size(0) == 1:
                    cross = torch.cat(
                        [
                            self.cross_attn(x_norm[:, :k_prev, :], context_prev, context_lens),
                            self.cross_attn(x_norm[:, k_prev:, :], context_curr, context_lens),
                        ],
                        dim=1,
                    )
                else:
                    cross_prev = self.cross_attn(x_norm, context_prev, context_lens)
                    cross_curr = self.cross_attn(x_norm, context_curr, context_lens)
                    cross = torch.where(is_prev.unsqueeze(-1), cross_prev, cross_curr)
            else:
                if split_tokens is None:
                    h_p = int(grid_sizes[0, 1].item())
                    w_p = int(grid_sizes[0, 2].item())
                    tokens_per_frame = h_p * w_p
                    split_tokens = (self.num_sink_frames + self.num_cond_frames + self.num_chunk_frames) * tokens_per_frame
                if token_indices is not None:
                    is_prev = token_indices < split_tokens
                    if valid_mask is not None:
                        active_prev = is_prev & valid_mask
                        active_curr = (~is_prev) & valid_mask
                    else:
                        active_prev = is_prev
                        active_curr = ~is_prev
                    has_prev = bool(active_prev.any().item())
                    has_curr = bool(active_curr.any().item())
                    if not has_curr:
                        cross = self.cross_attn(x_norm, context_prev, context_lens)
                    elif not has_prev:
                        cross = self.cross_attn(x_norm, context_curr, context_lens)
                    elif x_norm.size(0) == 1:
                        k_prev = int(active_prev[0].sum().item())
                        cross = torch.cat(
                            [
                                self.cross_attn(x_norm[:, :k_prev, :], context_prev, context_lens),
                                self.cross_attn(x_norm[:, k_prev:, :], context_curr, context_lens),
                            ],
                            dim=1,
                        )
                    else:
                        cross_prev = self.cross_attn(x_norm, context_prev, context_lens)
                        cross_curr = self.cross_attn(x_norm, context_curr, context_lens)
                        cross = torch.where(is_prev.unsqueeze(-1), cross_prev, cross_curr)
                else:
                    st = max(1, min(split_tokens, x_norm.size(1) - 1))
                    cross = torch.cat(
                        [
                            self.cross_attn(x_norm[:, :st, :], context_prev, context_lens),
                            self.cross_attn(x_norm[:, st:, :], context_curr, context_lens),
                        ],
                        dim=1,
                    )
        else:
            cross = self.cross_attn(x_norm, context, context_lens)
        if branch_query_mask is not None:
            cross = cross * branch_query_mask

        x = x + cross + state_ffn_out

        y = self.ffn(self.norm2(x).float() * (1 + e[4].squeeze(2)) + e[3].squeeze(2))
        with torch.amp.autocast("cuda", dtype=torch.float32):
            ffn_update = y * e[5].squeeze(2)
            if branch_query_mask is not None:
                ffn_update = ffn_update * branch_query_mask
            x = x + ffn_update
        return x


class WanARModel(ModelMixin, ConfigMixin):
    ignore_for_config = ["dtype"]
    _no_split_modules = ["WanARAttentionBlock"]

    @register_to_config
    def __init__(
        self,
        model_type: str = "ti2v",
        enc_layers: int = 6,
        num_sink_frames: int = 0,
        num_cond_frames: int = 1,
        num_chunk_frames: int = 10,
        num_chunks: int = 2,
        patch_size: Tuple[int, int, int] = (1, 2, 2),
        text_len: int = 512,
        in_dim: int = 48,
        dim: int = 3072,
        ffn_dim: int = 14336,
        freq_dim: int = 256,
        text_dim: int = 4096,
        state_dim: int = 2048,
        out_dim: int = 48,
        num_heads: int = 24,
        num_layers: int = 30,
        window_size: Tuple[int, int] = (-1, -1),
        mask_pred_layers: Optional[List[int]] = None,
        mask_fusion_channels: int = 256,
        mask_num_heads: int = 8,
        routing_threshold: float = 0.5,
        routing_dilation: int = 1,
        routing_temporal_dilation: int = 0,
        qk_norm: bool = True,
        cross_attn_norm: bool = True,
        state_attn_norm: bool = True,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.bfloat16,
        use_dual_branch: bool = True,
    ):
        super().__init__()

        assert model_type in ["t2v", "i2v", "ti2v", "s2v"]
        assert 1 <= enc_layers <= num_layers, (
            "This architecture requires at least one encoder layer to tap from."
        )

        self.model_type = model_type
        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.state_dim = state_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.enc_layers = enc_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        self.use_dual_branch = use_dual_branch
        self.routing_threshold = float(routing_threshold)
        self.routing_dilation = int(max(0, routing_dilation))
        self.routing_temporal_dilation = int(max(0, routing_temporal_dilation))

        self.num_sink_frames = num_sink_frames
        self.num_cond_frames = num_cond_frames
        self.num_chunk_frames = num_chunk_frames
        self.num_chunks = num_chunks

        # Default tap indices: evenly spaced across the encoder stack, always
        # including the final encoder layer output.
        if mask_pred_layers is None:
            num_taps = min(4, enc_layers)
            mask_pred_layers = list(
                sorted(set(round((i + 1) * enc_layers / num_taps) - 1 for i in range(num_taps)))
            )
        assert all(0 <= i < enc_layers for i in mask_pred_layers), (
            f"mask_pred_layers {mask_pred_layers} out of range for enc_layers={enc_layers}"
        )
        self.mask_pred_layers = list(mask_pred_layers)

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim, dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 6),
        )

        def _make_block(
            layer_idx: int,
            with_state: bool = True,
        ) -> WanARAttentionBlock:
            return WanARAttentionBlock(
                dim=dim,
                ffn_dim=ffn_dim,
                num_heads=num_heads,
                window_size=window_size,
                num_sink_frames=num_sink_frames,
                num_cond_frames=num_cond_frames,
                num_chunk_frames=num_chunk_frames,
                num_chunks=num_chunks,
                qk_norm=qk_norm,
                cross_attn_norm=cross_attn_norm,
                state_attn_norm=state_attn_norm,
                eps=eps,
                layer_idx=layer_idx,
                use_state_conditioning=with_state,
            )

        num_dec = num_layers - enc_layers

        self.enc_blocks = nn.ModuleList(
            [_make_block(i, with_state=use_dual_branch) for i in range(enc_layers)]
        )

        if use_dual_branch:
            self.null_world_state_embed = nn.Parameter(torch.zeros(1, 1, state_dim))
            self.null_ego_state_embed = nn.Parameter(torch.zeros(1, 1, state_dim))
            self.world_state_embedding = nn.Sequential(
                nn.Linear(state_dim, dim),
                nn.GELU(approximate="tanh"),
                nn.Linear(dim, dim),
            )
            self.ego_state_embedding = nn.Sequential(
                nn.Linear(state_dim, dim),
                nn.GELU(approximate="tanh"),
                nn.Linear(dim, dim),
            )
            self.world_dec_blocks = nn.ModuleList([_make_block(i, with_state=True) for i in range(num_dec)])
            self.ego_dec_blocks = nn.ModuleList([_make_block(i, with_state=True) for i in range(num_dec)])
            self.mask_head = DPTMaskHead(
                in_channels=dim,
                fusion_channels=mask_fusion_channels,
                num_taps=len(self.mask_pred_layers),
                num_heads=mask_num_heads,
                qk_norm=qk_norm,
                eps=eps,
            )
        else:
            self.dec_blocks = nn.ModuleList([_make_block(i, with_state=False) for i in range(num_dec)])

        self.head = Head(dim, out_dim, patch_size, eps)

        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat(
            [
                rope_params(1024, d - 4 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
            ],
            dim=1,
        )
        self._rope_cos_sin_cache: Dict[Tuple[int, int, int, str, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._causal_bool_cache: Dict[Tuple[int, int, str, int], torch.Tensor] = {}
        self._causal_attn_mask_cache: Dict[Tuple[int, int, str, int, torch.dtype], torch.Tensor] = {}
        self._causal_block_mask_cache: Dict[Tuple[int, int, str, int], Any] = {}

        self.init_weights()
        if dtype is not None:
            self.to(dtype=dtype)

    def compile_blocks(self, mode: str = "default") -> "WanARModel":
        """Compile DiT attention blocks with torch.compile for lossless fusion.

        Encoder blocks operate on fixed full-sequence shapes, while routed
        world/ego decoder blocks use ``dynamic=True`` so per-step Gather length
        variations do not trigger recompilation.
        """
        for i in range(len(self.enc_blocks)):
            self.enc_blocks[i] = torch.compile(self.enc_blocks[i], mode=mode)
        if self.use_dual_branch:
            for i in range(len(self.world_dec_blocks)):
                self.world_dec_blocks[i] = torch.compile(
                    self.world_dec_blocks[i], mode=mode, dynamic=True
                )
            for i in range(len(self.ego_dec_blocks)):
                self.ego_dec_blocks[i] = torch.compile(
                    self.ego_dec_blocks[i], mode=mode, dynamic=True
                )
        else:
            for i in range(len(self.dec_blocks)):
                self.dec_blocks[i] = torch.compile(self.dec_blocks[i], mode=mode)
        return self

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))

        if self.use_dual_branch:
            dec_blocks_all = (
                list(self.world_dec_blocks) + list(self.ego_dec_blocks)
            )
        else:
            dec_blocks_all = list(self.dec_blocks)
        all_blocks = list(self.enc_blocks) + dec_blocks_all
        for block in all_blocks:
            if hasattr(block, "state_ffn"):
                nn.init.zeros_(block.state_ffn[-1].weight)
                if block.state_ffn[-1].bias is not None:
                    nn.init.zeros_(block.state_ffn[-1].bias)
            if hasattr(block, "state_cross_attn"):
                nn.init.zeros_(block.state_cross_attn.o.weight)
                if block.state_cross_attn.o.bias is not None:
                    nn.init.zeros_(block.state_cross_attn.o.bias)

        nn.init.zeros_(self.head.head.weight)
        if self.head.head.bias is not None:
            nn.init.zeros_(self.head.head.bias)

        # Re-zero ego-conditioning output projections (init_weights xavier
        # would overwrite them otherwise).
        if self.use_dual_branch:
            for cond in self.mask_head.cond_blocks:
                nn.init.zeros_(cond.attn.o.weight)
                if cond.attn.o.bias is not None:
                    nn.init.zeros_(cond.attn.o.bias)

    def expand_token_timesteps(
        self,
        timesteps: torch.Tensor,
        grid_sizes: torch.Tensor,  # (B, 3)
    ) -> torch.Tensor:
        expected_cols = 4 if self.num_sink_frames > 0 else 3
        assert timesteps.dim() == 2 and timesteps.size(1) == expected_cols
        B = timesteps.size(0)
        token_ts = []
        for b in range(B):
            Fp, Hp, Wp = grid_sizes[b].tolist()
            tokens_per_frame = Hp * Wp
            T = Fp * self.patch_size[0]
            expected = self.num_sink_frames + self.num_cond_frames + self.num_chunk_frames * self.num_chunks
            assert T == expected, f"Frame count mismatch: {T} vs {expected}"

            ts_b = []
            t_idx = 0
            if self.num_sink_frames > 0:
                for _ in range(self.num_sink_frames):
                    ts_b.append(timesteps[b, t_idx].expand(tokens_per_frame))
                t_idx += 1
            for _ in range(self.num_cond_frames):
                ts_b.append(timesteps[b, t_idx].expand(tokens_per_frame))
            t_idx += 1
            if self.num_chunks > 0:
                for _ in range(self.num_chunk_frames):
                    ts_b.append(timesteps[b, t_idx].expand(tokens_per_frame))
            t_idx += 1
            for _ in range(1, self.num_chunks):
                for _ in range(self.num_chunk_frames):
                    ts_b.append(timesteps[b, t_idx].expand(tokens_per_frame))
            token_ts.append(torch.cat(ts_b, dim=0))
        return torch.stack(token_ts, dim=0)

    def _dilate_region(self, region: torch.Tensor) -> torch.Tensor:
        """Apply configured spatial + temporal dilation to a 0/1 mask.

        ``region`` shape: (B, 1, Fp, Hp, Wp), float {0, 1}. Spatial dilation
        uses a (1, 3, 3) max-pool; temporal uses (3, 1, 1). Each is applied
        ``routing_dilation`` / ``routing_temporal_dilation`` times.
        """
        out = region
        for _ in range(self.routing_dilation):
            out = F.max_pool3d(out, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        for _ in range(self.routing_temporal_dilation):
            out = F.max_pool3d(out, kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0))
        return out

    def _build_routing_masks(
        self,
        soft_mask: torch.Tensor,     # (B, 1, Fp, Hp, Wp)
        seq_len: int,
        seq_lens: torch.Tensor,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return un-dilated hard fusion mask and dilated world/ego routing masks.

        Outputs:
            mask_tokens_strict  (B, L, 1) — un-dilated hard mask for final fusion.
            world_region        (B, L)    — bool mask of tokens routed to World Expert.
            ego_region          (B, L)    — bool mask of tokens routed to Ego Expert.
        """
        B = soft_mask.shape[0]
        thr = self.routing_threshold
        mask_bin = (soft_mask >= thr).to(torch.float32)
        inv_mask_bin = 1.0 - mask_bin

        world_dilated = self._dilate_region(mask_bin)
        ego_dilated = self._dilate_region(inv_mask_bin)

        shared_patch_frames = (self.num_sink_frames + self.num_cond_frames) // self.patch_size[0]
        if shared_patch_frames > 0:
            mask_bin = mask_bin.clone()
            world_dilated = world_dilated.clone()
            ego_dilated = ego_dilated.clone()
            mask_bin[:, :, :shared_patch_frames, :, :] = 1.0
            world_dilated[:, :, :shared_patch_frames, :, :] = 1.0
            ego_dilated[:, :, :shared_patch_frames, :, :] = 1.0

        def _flatten_pad(m: torch.Tensor) -> torch.Tensor:
            m = m.flatten(2).transpose(1, 2)
            valid = m.size(1)
            if valid < seq_len:
                pad = m.new_zeros(B, seq_len - valid, 1)
                m = torch.cat([m, pad], dim=1)
            return m

        mask_strict_flat = _flatten_pad(mask_bin)
        world_region = _flatten_pad(world_dilated).squeeze(-1) > 0.5
        ego_region = _flatten_pad(ego_dilated).squeeze(-1) > 0.5

        if seq_lens is not None:
            key_idx = torch.arange(seq_len, device=soft_mask.device)
            valid_mask = key_idx[None, :] < seq_lens.to(soft_mask.device).view(-1, 1)
            world_region = world_region & valid_mask
            ego_region = ego_region & valid_mask

        return mask_strict_flat.to(dtype=dtype), world_region, ego_region

    @staticmethod
    def _gather_routed_tokens(
        x: torch.Tensor,
        e0: torch.Tensor,
        region_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather routed tokens per sample and pad to batch-max routed length.

        Args:
            x:           (B, L, C) full-sequence token features.
            e0:          (B, L, 6, C) full-sequence timestep modulation.
            region_mask: (B, L) bool mask of tokens routed to this expert.

        Returns:
            x_sub:         (B, L_max, C) gathered features (padded slots zeroed).
            e0_sub:        (B, L_max, 6, C) gathered timestep modulation.
            token_indices: (B, L_max) long original flat indices (0 on padding).
            valid_mask:    (B, L_max) bool mask (True on routed tokens, False on padding).
        """
        B, _, C = x.shape
        device = x.device
        idx_list = [
            torch.nonzero(region_mask[b], as_tuple=False).squeeze(-1)
            for b in range(B)
        ]
        max_len = max(1, max(int(idx.numel()) for idx in idx_list))

        token_indices = torch.zeros(B, max_len, device=device, dtype=torch.long)
        valid_mask = torch.zeros(B, max_len, device=device, dtype=torch.bool)
        for b, idx in enumerate(idx_list):
            n = int(idx.numel())
            if n > 0:
                token_indices[b, :n] = idx
                valid_mask[b, :n] = True

        x_sub = x.gather(1, token_indices.unsqueeze(-1).expand(-1, -1, C))
        x_sub = x_sub * valid_mask.unsqueeze(-1).to(x_sub.dtype)
        e0_sub = e0.gather(1, token_indices[:, :, None, None].expand(-1, -1, e0.size(2), C))
        return x_sub, e0_sub, token_indices, valid_mask

    @staticmethod
    def _scatter_routed_tokens(
        base: torch.Tensor,
        x_sub: torch.Tensor,
        token_indices: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Scatter routed expert outputs back to their original full-sequence positions."""
        B = base.size(0)
        outputs = []
        for b in range(B):
            n = int(valid_mask[b].sum().item())
            if n > 0:
                idx = token_indices[b, :n]
                outputs.append(base[b].index_copy(0, idx, x_sub[b, :n].to(base.dtype)))
            else:
                outputs.append(base[b])
        return torch.stack(outputs, dim=0)

    def forward(
        self,
        x: List[torch.Tensor],
        t: torch.Tensor,
        context: Union[List[torch.Tensor], Dict[str, List[torch.Tensor]]],
        seq_len: int,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        y: Optional[List[torch.Tensor]] = None,
        return_mask: bool = False,
        return_branches: bool = False,
        gt_mask: Optional[torch.Tensor] = None,
    ):
        device = self.patch_embedding.weight.device
        target_dtype = self.patch_embedding.weight.dtype
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if self.model_type == "i2v":
            assert y is not None
        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x]
        )
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat(
            [
                torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1)
                for u in x
            ]
        )

        t = self.expand_token_timesteps(t, grid_sizes)
        with torch.amp.autocast("cuda", dtype=torch.float32):
            bt = t.size(0)
            t_flat = t.flatten()
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, t_flat)
                .unflatten(0, (bt, seq_len))
                .float()
            )
            e0 = self.time_projection(e).unflatten(2, (6, self.dim))
            assert e.dtype == torch.float32 and e0.dtype == torch.float32

        def embed_context_list(ctx_list):
            return self.text_embedding(
                torch.stack(
                    [
                        torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                        for u in ctx_list
                    ]
                )
            )

        context_lens = None
        if isinstance(context, dict):
            context = (embed_context_list(context["curr"]), embed_context_list(context["next"]))
        else:
            context = embed_context_list(context)

        batch_size = x.size(0)
        if self.use_dual_branch:
            if state is None:
                world_state_raw = self.null_world_state_embed.expand(batch_size, -1, -1).to(
                    device=device, dtype=target_dtype
                )
                ego_state_raw = self.null_ego_state_embed.expand(batch_size, -1, -1).to(
                    device=device, dtype=target_dtype
                )
            else:
                world_state_raw, ego_state_raw = state
            world_state = self.world_state_embedding(world_state_raw.to(device=device, dtype=target_dtype))
            ego_state = self.ego_state_embedding(ego_state_raw.to(device=device, dtype=target_dtype))
        else:
            world_state = None
            ego_state = None

        Fp, Hp, Wp = [int(v) for v in grid_sizes[0].tolist()]
        dev_key = (device.type, -1 if device.index is None else device.index)
        same_grid = (batch_size == 1) or bool((grid_sizes == grid_sizes[0]).all().item())
        if same_grid:
            rope_key = (Fp, Hp, Wp, dev_key[0], dev_key[1])
            rope_cos_sin_full = self._rope_cos_sin_cache.get(rope_key)
            if rope_cos_sin_full is None or rope_cos_sin_full[0].device != device:
                rope_cos_sin_full = build_rope_cos_sin(Fp, Hp, Wp, self.freqs)
                self._rope_cos_sin_cache[rope_key] = rope_cos_sin_full
        else:
            rope_cos_sin_full = None

        causal_bool_key = (Hp, Wp, dev_key[0], dev_key[1])
        causal_bool = self._causal_bool_cache.get(causal_bool_key)
        if causal_bool is None or causal_bool.device != device:
            causal_bool = build_causal_mask(
                num_sink_frames=self.num_sink_frames,
                num_cond_frames=self.num_cond_frames,
                num_chunk_frames=self.num_chunk_frames,
                num_chunks=self.num_chunks,
                h_patches=Hp,
                w_patches=Wp,
                device=device,
            )
            self._causal_bool_cache[causal_bool_key] = causal_bool

        full_block_mask = None
        full_attn_mask = None
        head_dim = self.dim // self.num_heads
        if (
            _HAS_FLEX_ATTENTION
            and device.type == "cuda"
            and seq_len == causal_bool.size(0)
            and head_dim >= 16
            and (head_dim & (head_dim - 1)) == 0
        ):
            full_block_mask = self._causal_block_mask_cache.get(causal_bool_key)
            if full_block_mask is None:
                full_block_mask = build_causal_block_mask(
                    num_sink_frames=self.num_sink_frames,
                    num_cond_frames=self.num_cond_frames,
                    num_chunk_frames=self.num_chunk_frames,
                    num_chunks=self.num_chunks,
                    h_patches=Hp,
                    w_patches=Wp,
                    device=device,
                )
                self._causal_block_mask_cache[causal_bool_key] = full_block_mask
        else:
            attn_mask_key = (Hp, Wp, dev_key[0], dev_key[1], target_dtype)
            full_attn_mask = self._causal_attn_mask_cache.get(attn_mask_key)
            if full_attn_mask is None or full_attn_mask.device != device:
                full_attn_mask = torch.zeros_like(causal_bool, dtype=target_dtype)
                full_attn_mask.masked_fill_(causal_bool == 0, float("-inf"))
                full_attn_mask = full_attn_mask.unsqueeze(0).unsqueeze(0)
                self._causal_attn_mask_cache[attn_mask_key] = full_attn_mask

        split_tokens = (self.num_sink_frames + self.num_cond_frames + self.num_chunk_frames) * Hp * Wp

        enc_kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            world_state=world_state,
            world_state_lens=None,
            ego_state=ego_state,
            ego_state_lens=None,
            key_bias=None,
            rope_cos_sin=rope_cos_sin_full,
            precomputed_attn_mask=full_attn_mask,
            precomputed_block_mask=full_block_mask,
            split_tokens=split_tokens,
        )
        enc_taps: List[torch.Tensor] = []
        tap_set = set(self.mask_pred_layers) if self.use_dual_branch else set()
        for i, block in enumerate(self.enc_blocks):
            x = block(x, **enc_kwargs)
            if i in tap_set:
                enc_taps.append(x)

        if not self.use_dual_branch:
            dec_kwargs = dict(
                e=e0,
                seq_lens=seq_lens,
                grid_sizes=grid_sizes,
                freqs=self.freqs,
                context=context,
                context_lens=context_lens,
                world_state=None,
                world_state_lens=None,
                ego_state=None,
                ego_state_lens=None,
                key_bias=None,
                rope_cos_sin=rope_cos_sin_full,
                precomputed_attn_mask=full_attn_mask,
                precomputed_block_mask=full_block_mask,
                split_tokens=split_tokens,
            )
            for block in self.dec_blocks:
                x = block(x, **dec_kwargs)
            x = self.head(x, e)
            return self.unpatchify(x, grid_sizes)

        # Keep taps in the order specified by mask_pred_layers.
        order = {idx: pos for pos, idx in enumerate(sorted(self.mask_pred_layers))}
        enc_taps = [enc_taps[order[i]] for i in self.mask_pred_layers]

        mask_logits = self.mask_head(enc_taps, ego_state, Fp, Hp, Wp)

        if gt_mask is not None:
            fusion_mask = resize_soft_mask(gt_mask, (Fp, Hp, Wp))
        else:
            fusion_mask = torch.sigmoid(mask_logits)

        mask_tokens, world_region, ego_region = self._build_routing_masks(
            fusion_mask.detach(), seq_len, seq_lens, dtype=target_dtype
        )

        x_shared = x

        def _run_routed_expert(
            blocks: nn.ModuleList,
            region_mask: torch.Tensor,
            branch_world_state: Optional[torch.Tensor],
            branch_ego_state: Optional[torch.Tensor],
        ) -> torch.Tensor:
            x_sub, e0_sub, token_indices, valid_mask = self._gather_routed_tokens(
                x_shared, e0, region_mask
            )
            # Precompute gathered RoPE (cos, sin) once for all 6 expert blocks
            branch_rope = None
            if rope_cos_sin_full is not None:
                cos_full, sin_full = rope_cos_sin_full
                c_half = cos_full.size(-1)
                idx_clamped = token_indices.clamp(0, cos_full.size(1) - 1)
                idx_exp = idx_clamped[:, :, None, None].expand(-1, -1, 1, c_half)
                cos_sub = cos_full.expand(batch_size, -1, -1, -1).gather(1, idx_exp)
                sin_sub = sin_full.expand(batch_size, -1, -1, -1).gather(1, idx_exp)
                branch_rope = (cos_sub, sin_sub)

            # Precompute gathered SDPA causal mask once for all 6 expert blocks
            s_sub = token_indices.size(1)
            idx_c = token_indices.clamp(0, causal_bool.size(0) - 1)
            sub_causal = causal_bool[idx_c[:, :, None], idx_c[:, None, :]]
            diag = torch.eye(s_sub, device=device, dtype=torch.bool).unsqueeze(0)
            allow = (sub_causal & valid_mask[:, None, :]) | (diag & (~valid_mask[:, :, None]))
            branch_attn_mask = torch.zeros(batch_size, 1, s_sub, s_sub, device=device, dtype=target_dtype)
            branch_attn_mask.masked_fill_(~allow.unsqueeze(1), float("-inf"))

            # Precompute dual-context routing metadata once for all 6 expert blocks
            dual_ctx_routing = None
            if isinstance(context, tuple) and len(context) == 2:
                is_prev = token_indices < split_tokens
                active_prev = is_prev & valid_mask
                active_curr = (~is_prev) & valid_mask
                has_prev = bool(active_prev.any().item())
                has_curr = bool(active_curr.any().item())
                k_prev = int(active_prev[0].sum().item()) if batch_size == 1 else 0
                dual_ctx_routing = (has_prev, has_curr, k_prev, is_prev)

            branch_kwargs = dict(
                e=e0_sub,
                seq_lens=seq_lens,
                grid_sizes=grid_sizes,
                freqs=self.freqs,
                context=context,
                context_lens=context_lens,
                world_state=branch_world_state,
                world_state_lens=None,
                ego_state=branch_ego_state,
                ego_state_lens=None,
                key_bias=None,
                query_mask=None,
                token_indices=token_indices,
                valid_mask=valid_mask,
                rope_cos_sin=branch_rope,
                precomputed_attn_mask=branch_attn_mask,
                split_tokens=split_tokens,
                dual_ctx_routing=dual_ctx_routing,
            )
            for block in blocks:
                x_sub = block(x_sub, **branch_kwargs)
            return self._scatter_routed_tokens(x_shared, x_sub, token_indices, valid_mask)

        x_world = _run_routed_expert(
            self.world_dec_blocks,
            world_region,
            branch_world_state=world_state,
            branch_ego_state=None,
        )
        x_ego = _run_routed_expert(
            self.ego_dec_blocks,
            ego_region,
            branch_world_state=None,
            branch_ego_state=ego_state,
        )

        x = mask_tokens * x_world + (1.0 - mask_tokens) * x_ego
        x = self.head(x, e)
        out = self.unpatchify(x, grid_sizes)

        branch_outputs: Optional[Dict[str, List[torch.Tensor]]] = None
        if return_branches:
            branch_outputs = {
                "world": self.unpatchify(self.head(x_world, e), grid_sizes),
                "ego": self.unpatchify(self.head(x_ego, e), grid_sizes),
            }

        extras = []
        if return_mask:
            extras.append(mask_logits)
        if return_branches:
            extras.append(branch_outputs)
        return (out, *extras) if extras else out

    def unpatchify(self, x: torch.Tensor, grid_sizes: torch.Tensor) -> List[torch.Tensor]:
        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[: math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum("fhwpqrc->cfphqwr", u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    @classmethod
    def init_from_wan(
        cls,
        checkpoint_dir: str,
        num_sink_frames: int = 0,
        num_cond_frames: int = 1,
        num_chunk_frames: int = 20,
        num_chunks: int = 2,
        enc_layers: int = 6,
        dtype: torch.dtype = torch.bfloat16,
        use_dual_branch: bool = False,
    ) -> "WanARModel":
        """Load Wan's DiT weights, remapping flat ``blocks.i`` to the split layout.

        Wan's ``blocks.i.*`` are mapped to:
          ``i < enc_layers``  →  ``enc_blocks.i.*``
          ``i >= enc_layers`` →  ``dec_blocks.(i - enc_layers).*``
        All other keys are matched by name. Shape mismatches are skipped.
        WEM-specific parameters (mask head, state embeddings, dual decoder) keep
        their random init and appear in missing_keys.
        """
        import json
        import os
        from safetensors import safe_open

        with open(os.path.join(checkpoint_dir, "config.json")) as f:
            config = json.load(f)

        model = cls(
            model_type=config.get("model_type", "t2v"),
            enc_layers=enc_layers,
            num_sink_frames=num_sink_frames,
            num_cond_frames=num_cond_frames,
            num_chunk_frames=num_chunk_frames,
            num_chunks=num_chunks,
            patch_size=tuple(config.get("patch_size", (1, 2, 2))),
            text_len=config.get("text_len", 512),
            in_dim=config.get("in_dim", 48),
            dim=config.get("dim", 2048),
            ffn_dim=config.get("ffn_dim", 14336),
            freq_dim=config.get("freq_dim", 256),
            text_dim=config.get("text_dim", 4096),
            out_dim=config.get("out_dim", 48),
            num_heads=config.get("num_heads", 24),
            num_layers=config.get("num_layers", 30),
            qk_norm=config.get("qk_norm", True),
            cross_attn_norm=config.get("cross_attn_norm", True),
            eps=config.get("eps", 1e-6),
            dtype=dtype,
            use_dual_branch=use_dual_branch,
        )

        def _remap(key: str) -> str:
            parts = key.split(".")
            if parts[0] == "blocks" and len(parts) >= 2 and parts[1].isdigit():
                idx = int(parts[1])
                suffix = ".".join(parts[2:])
                if idx < enc_layers:
                    return f"enc_blocks.{idx}.{suffix}"
                else:
                    return f"dec_blocks.{idx - enc_layers}.{suffix}"
            return key

        index_path = os.path.join(checkpoint_dir, "diffusion_pytorch_model.safetensors.index.json")
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]

        model_sd = model.state_dict()
        shard_to_pairs: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for wan_key, shard_name in weight_map.items():
            wem_key = _remap(wan_key)
            if wem_key in model_sd:
                shard_to_pairs[shard_name].append((wan_key, wem_key))

        load_sd: dict[str, torch.Tensor] = {}
        for shard_name, pairs in shard_to_pairs.items():
            shard_path = os.path.join(checkpoint_dir, shard_name)
            if not os.path.exists(shard_path):
                continue
            with safe_open(shard_path, framework="pt") as sf:
                for wan_key, wem_key in pairs:
                    tensor = sf.get_tensor(wan_key)
                    if model_sd[wem_key].shape == tensor.shape:
                        load_sd[wem_key] = tensor
                    else:
                        print(
                            f"Skipping {wan_key} → {wem_key}: "
                            f"shape {tuple(tensor.shape)} vs {tuple(model_sd[wem_key].shape)}"
                        )

        incompatible = model.load_state_dict(load_sd, strict=False)
        print(f"Loaded {len(load_sd)} / {len(weight_map)} Wan tensors")
        if incompatible.missing_keys:
            print(f"Missing keys ({len(incompatible.missing_keys)}):", incompatible.missing_keys)
        if incompatible.unexpected_keys:
            print(f"Unexpected keys ({len(incompatible.unexpected_keys)}):", incompatible.unexpected_keys)
        return model
