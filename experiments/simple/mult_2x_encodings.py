#!/usr/bin/env python3
"""Compare positional encodings on decimal ``N -> 2 * N``.

This is a standalone copy of ``mult_2x.py`` with the data, transformer,
optimizer, loss, and stopping rule held fixed while ``--position-encoding``
selects the positional mechanism.

Example:
    uv run python experiments/simple/mult_2x_encodings.py \
        --position-encoding rope --batch-size 16 --num-layers 4 \
        --hidden-dim 64 --learning-rate 0.002
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Keep direct ``python experiments/simple/mult_2x_encodings.py`` convenient.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiments.harness import (  # noqa: E402
    DEFAULT_DB_PATH,
    ExperimentRun,
    ZERO_LOSS_STREAK_TO_SOLVE,
)


TOKEN_IDS = {
    "PAD": 0,
    "BOS": 1,
    "N": 2,
    "X": 3,
    "T": 4,
    "ANS": 5,
    "EOS": 6,
}
DIGIT_OFFSET = 7
VOCAB_SIZE = 17

POSITION_ENCODINGS = (
    "rope",
    "partial_rope",
    "xpos",
    "nope",
    "sinusoidal",
    "learned_absolute",
    "sinusoidal_reverse",
    "learned_absolute_reverse",
    "alibi",
    "t5_bias",
    "shaw",
    "transformer_xl",
    "tupe",
    "deberta",
    "kerple",
    "fire",
    "cope",
    "hybrid_rope_nope",
)
ADDITIVE_ENCODINGS = {
    "sinusoidal",
    "learned_absolute",
    "sinusoidal_reverse",
    "learned_absolute_reverse",
}
ROTARY_ENCODINGS = {
    "rope",
    "partial_rope",
    "xpos",
    "hybrid_rope_nope",
}


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    max_seq_len: int
    num_layers: int = 6
    hidden_dim: int = 32
    num_heads: int = 4
    attention_mode: str = "bidirectional"
    attend_to_bos: bool = True
    attention_window: int | None = None
    linear_bias: bool = False
    position_encoding: str = "rope"
    rope_base: float = 10_000.0
    rope_fraction: float = 0.5
    absolute_scale: float = 1.0
    xpos_scale_base: float = 512.0
    alibi_scale: float = 1.0
    relative_buckets: int = 16
    relative_max_distance: int = 32
    fire_hidden_dim: int = 16
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.hidden_dim % self.num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if (self.hidden_dim // self.num_heads) % 2:
            raise ValueError("attention head dimension must be even for RoPE")
        if self.attention_mode not in ("causal", "bidirectional", "mixed"):
            raise ValueError("invalid attention_mode")
        if self.attention_window is not None and self.attention_window < 1:
            raise ValueError("attention_window must be positive when provided")
        if self.position_encoding not in POSITION_ENCODINGS:
            raise ValueError("invalid position_encoding")
        if self.rope_base <= 0:
            raise ValueError("rope_base must be positive")
        if not 0 < self.rope_fraction <= 1:
            raise ValueError("rope_fraction must be in (0, 1]")
        if self.absolute_scale <= 0:
            raise ValueError("absolute_scale must be positive")
        if self.xpos_scale_base <= 0:
            raise ValueError("xpos_scale_base must be positive")
        if self.alibi_scale <= 0:
            raise ValueError("alibi_scale must be positive")
        if self.relative_buckets < 4 or self.relative_buckets % 2:
            raise ValueError("relative_buckets must be even and at least 4")
        if self.relative_max_distance < 1:
            raise ValueError("relative_max_distance is too small")
        if (
            self.position_encoding == "t5_bias"
            and self.relative_max_distance <= self.relative_buckets // 4
        ):
            raise ValueError(
                "T5 relative_max_distance must exceed one quarter "
                "of relative_buckets"
            )
        if self.fire_hidden_dim < 1:
            raise ValueError("fire_hidden_dim must be positive")


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def apply_rope(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    rotary_dim: int,
) -> Tensor:
    """Apply fixed rotary encodings to the leading pairs of (B, H, L, D)."""

    rotary = x[..., :rotary_dim]
    remainder = x[..., rotary_dim:]
    even = rotary[..., 0::2]
    odd = rotary[..., 1::2]
    pairs = rotary_dim // 2
    rotated = torch.stack(
        (
            even * cos[..., :pairs] - odd * sin[..., :pairs],
            even * sin[..., :pairs] + odd * cos[..., :pairs],
        ),
        dim=-1,
    ).flatten(-2)
    return torch.cat((rotated, remainder), dim=-1)


def sinusoidal_table(length: int, width: int, base: float) -> Tensor:
    positions = torch.arange(length, dtype=torch.float32)
    inv_freq = 1.0 / (
        base ** (torch.arange(0, width, 2, dtype=torch.float32) / width)
    )
    angles = torch.outer(positions, inv_freq)
    table = torch.empty(length, width, dtype=torch.float32)
    table[:, 0::2] = angles.sin()
    table[:, 1::2] = angles.cos()
    return table


def alibi_slopes(num_heads: int) -> Tensor:
    """Return the deterministic slopes from the original ALiBi recipe."""

    def power_of_two_slopes(count: int) -> list[float]:
        start = 2 ** (-(2 ** -(math.log2(count) - 3)))
        ratio = start
        return [start * ratio**index for index in range(count)]

    if math.log2(num_heads).is_integer():
        slopes = power_of_two_slopes(num_heads)
    else:
        closest = 2 ** math.floor(math.log2(num_heads))
        slopes = power_of_two_slopes(closest)
        extra = power_of_two_slopes(2 * closest)[0::2]
        slopes.extend(extra[: num_heads - closest])
    return torch.tensor(slopes, dtype=torch.float32)


def relative_position_buckets(
    relative_positions: Tensor,
    *,
    num_buckets: int,
    max_distance: int,
) -> Tensor:
    """Bidirectional logarithmic buckets following the T5 construction."""

    half = num_buckets // 2
    direction = (relative_positions > 0).long() * half
    distance = relative_positions.abs()
    max_exact = half // 2
    logarithmic = max_exact + (
        torch.log(distance.float().clamp_min(1) / max_exact)
        / math.log(max_distance / max_exact)
        * (half - max_exact)
    ).long()
    logarithmic = logarithmic.clamp(max=half - 1)
    magnitude = torch.where(distance < max_exact, distance, logarithmic)
    return direction + magnitude


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, layer_index: int) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_dim // config.num_heads
        self.max_seq_len = config.max_seq_len
        self.rope_base = config.rope_base
        self.xpos_scale_base = config.xpos_scale_base
        self.relative_buckets = config.relative_buckets
        self.relative_max_distance = config.relative_max_distance
        self.mode = (
            "causal"
            if config.attention_mode == "mixed" and layer_index % 2 == 0
            else "bidirectional"
            if config.attention_mode == "mixed"
            else config.attention_mode
        )
        self.attend_to_bos = config.attend_to_bos
        self.attention_window = config.attention_window
        self.position_encoding = config.position_encoding
        if self.position_encoding == "hybrid_rope_nope":
            self.layer_encoding = "rope" if layer_index % 2 == 0 else "nope"
        elif self.position_encoding in ADDITIVE_ENCODINGS:
            self.layer_encoding = "nope"
        else:
            self.layer_encoding = self.position_encoding

        requested_rotary_dim = int(self.head_dim * config.rope_fraction)
        requested_rotary_dim -= requested_rotary_dim % 2
        self.rotary_dim = (
            max(2, requested_rotary_dim)
            if self.layer_encoding == "partial_rope"
            else self.head_dim
        )

        self.qkv = nn.Linear(
            config.hidden_dim,
            3 * config.hidden_dim,
            bias=config.linear_bias,
        )
        self.out_proj = nn.Linear(
            config.hidden_dim,
            config.hidden_dim,
            bias=config.linear_bias,
        )

        if self.layer_encoding == "alibi":
            self.register_buffer(
                "alibi_slopes",
                alibi_slopes(self.num_heads) * config.alibi_scale,
                persistent=False,
            )
        elif self.layer_encoding == "t5_bias":
            self.relative_bias = nn.Embedding(
                config.relative_buckets,
                config.num_heads,
            )
        elif self.layer_encoding == "shaw":
            table_size = 2 * config.relative_max_distance + 1
            self.relative_key = nn.Embedding(table_size, self.head_dim)
            self.relative_value = nn.Embedding(table_size, self.head_dim)
        elif self.layer_encoding == "transformer_xl":
            self.content_bias = nn.Parameter(
                torch.zeros(config.num_heads, self.head_dim)
            )
            self.position_bias = nn.Parameter(
                torch.zeros(config.num_heads, self.head_dim)
            )
            offsets = torch.arange(
                -config.max_seq_len + 1,
                config.max_seq_len,
                dtype=torch.float32,
            )
            inv_freq = 1.0 / (
                config.rope_base
                ** (
                    torch.arange(0, self.head_dim, 2, dtype=torch.float32)
                    / self.head_dim
                )
            )
            angles = torch.outer(offsets, inv_freq)
            relative_table = torch.stack(
                (angles.cos(), angles.sin()),
                dim=-1,
            ).flatten(-2)
            self.register_buffer(
                "transformer_xl_relative",
                relative_table,
                persistent=False,
            )
        elif self.layer_encoding == "tupe":
            self.position_query = nn.Parameter(
                torch.empty(
                    config.max_seq_len,
                    config.num_heads,
                    self.head_dim,
                )
            )
            self.position_key = nn.Parameter(
                torch.empty(
                    config.max_seq_len,
                    config.num_heads,
                    self.head_dim,
                )
            )
            nn.init.normal_(self.position_query, mean=0.0, std=0.02)
            nn.init.normal_(self.position_key, mean=0.0, std=0.02)
        elif self.layer_encoding == "deberta":
            table_size = 2 * config.relative_max_distance + 1
            self.content_to_position = nn.Embedding(
                table_size,
                self.head_dim,
            )
            self.position_to_content = nn.Embedding(
                table_size,
                self.head_dim,
            )
        elif self.layer_encoding == "kerple":
            self.kerple_a = nn.Parameter(
                torch.full((config.num_heads,), -2.0)
            )
            self.kerple_b = nn.Parameter(
                torch.zeros(config.num_heads)
            )
        elif self.layer_encoding == "fire":
            self.fire_log_scale = nn.Parameter(torch.tensor(0.0))
            self.fire_mlp = nn.Sequential(
                nn.Linear(1, config.fire_hidden_dim),
                nn.SiLU(),
                nn.Linear(config.fire_hidden_dim, config.num_heads),
            )
        elif self.layer_encoding == "cope":
            table_size = 2 * config.max_seq_len - 1
            self.cope_positions = nn.Parameter(
                torch.empty(
                    config.num_heads,
                    table_size,
                    self.head_dim,
                )
            )
            nn.init.normal_(self.cope_positions, mean=0.0, std=0.02)

        if self.layer_encoding == "xpos":
            pair_indices = torch.arange(
                0,
                self.head_dim,
                2,
                dtype=torch.float32,
            )
            pair_scale = (
                pair_indices + 0.4 * self.head_dim
            ) / (1.4 * self.head_dim)
            self.register_buffer(
                "xpos_pair_scale",
                pair_scale,
                persistent=False,
            )

    def _allowed_attention(self, attention_mask: Tensor) -> Tensor:
        seq_len = attention_mask.shape[1]
        allowed = attention_mask[:, None, None, :]
        needs_position_mask = (
            self.mode == "causal"
            or not self.attend_to_bos
            or self.attention_window is not None
        )
        if not needs_position_mask:
            return allowed

        positions = torch.arange(seq_len, device=attention_mask.device)
        query_positions = positions[:, None]
        key_positions = positions[None, :]
        position_mask = torch.ones(
            (seq_len, seq_len),
            dtype=torch.bool,
            device=attention_mask.device,
        )
        if self.mode == "causal":
            position_mask &= key_positions <= query_positions
        if self.attention_window is not None:
            position_mask &= (
                query_positions - key_positions
            ).abs() <= self.attention_window
        if not self.attend_to_bos:
            position_mask &= key_positions != 0
        return allowed & position_mask[None, None, :, :]

    def _relative_offsets(self, seq_len: int, device: torch.device) -> Tensor:
        positions = torch.arange(seq_len, device=device)
        return positions[None, :] - positions[:, None]

    def _cope_bias(self, q: Tensor, k: Tensor) -> Tensor:
        """Bidirectional CoPE adaptation using content-gated signed distances."""

        raw_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(
            self.head_dim
        )
        gates = raw_scores.sigmoid()
        cumulative = gates.cumsum(dim=-1)
        query_cumulative = torch.diagonal(
            cumulative,
            dim1=-2,
            dim2=-1,
        ).unsqueeze(-1)
        contextual_offsets = query_cumulative - cumulative
        max_offset = self.max_seq_len - 1
        contextual_offsets = contextual_offsets.clamp(-max_offset, max_offset)

        grid = torch.arange(
            -max_offset,
            max_offset + 1,
            dtype=q.dtype,
            device=q.device,
        )
        interpolation = (
            1.0
            - (
                contextual_offsets.unsqueeze(-1)
                - grid[None, None, None, None, :]
            ).abs()
        ).clamp_min(0.0)
        relative_vectors = torch.einsum(
            "bhlmk,hkd->bhlmd",
            interpolation,
            self.cope_positions.to(dtype=q.dtype),
        )
        return torch.einsum(
            "bhld,bhlmd->bhlm",
            q,
            relative_vectors,
        ) / math.sqrt(self.head_dim)

    def _position_bias(self, q: Tensor, k: Tensor) -> Tensor | None:
        batch_size, _, seq_len, _ = q.shape
        offsets = self._relative_offsets(seq_len, q.device)
        distances = offsets.abs().to(dtype=q.dtype)

        if self.layer_encoding == "alibi":
            return (
                -self.alibi_slopes.to(dtype=q.dtype)[None, :, None, None]
                * distances[None, None, :, :]
            )
        if self.layer_encoding == "t5_bias":
            buckets = relative_position_buckets(
                offsets,
                num_buckets=self.relative_buckets,
                max_distance=self.relative_max_distance,
            )
            return self.relative_bias(buckets).permute(2, 0, 1)[None]
        if self.layer_encoding == "shaw":
            indices = offsets.clamp(
                -self.relative_max_distance,
                self.relative_max_distance,
            ) + self.relative_max_distance
            relative_keys = self.relative_key(indices)
            return torch.einsum(
                "bhld,lmd->bhlm",
                q,
                relative_keys,
            ) / math.sqrt(self.head_dim)
        if self.layer_encoding == "transformer_xl":
            indices = offsets + self.max_seq_len - 1
            relative = self.transformer_xl_relative[indices].to(dtype=q.dtype)
            content_term = torch.einsum(
                "hd,bhmd->bhm",
                self.content_bias,
                k,
            )[:, :, None, :]
            position_term = torch.einsum(
                "bhld,lmd->bhlm",
                q + self.position_bias[None, :, None, :],
                relative,
            )
            return (content_term + position_term) / math.sqrt(self.head_dim)
        if self.layer_encoding == "tupe":
            position_query = self.position_query[:seq_len].permute(1, 0, 2)
            position_key = self.position_key[:seq_len].permute(1, 0, 2)
            bias = torch.matmul(
                position_query,
                position_key.transpose(-2, -1),
            ) / math.sqrt(self.head_dim)
            return bias[None]
        if self.layer_encoding == "deberta":
            indices = offsets.clamp(
                -self.relative_max_distance,
                self.relative_max_distance,
            ) + self.relative_max_distance
            reverse_indices = (-offsets).clamp(
                -self.relative_max_distance,
                self.relative_max_distance,
            ) + self.relative_max_distance
            relative_keys = self.content_to_position(indices)
            relative_queries = self.position_to_content(reverse_indices)
            content_position = torch.einsum(
                "bhld,lmd->bhlm",
                q,
                relative_keys,
            )
            position_content = torch.einsum(
                "bhmd,lmd->bhlm",
                k,
                relative_queries,
            )
            return (
                content_position + position_content
            ) / math.sqrt(self.head_dim)
        if self.layer_encoding == "kerple":
            a = F.softplus(self.kerple_a)[None, :, None, None]
            b = F.softplus(self.kerple_b)[None, :, None, None]
            return -a * torch.log1p(
                b * distances[None, None, :, :]
            )
        if self.layer_encoding == "fire":
            scale = F.softplus(self.fire_log_scale) + 1e-4
            normalized = torch.sign(offsets) * (
                torch.log1p(scale * distances)
                / torch.log1p(scale * float(max(1, seq_len - 1)))
            )
            values = self.fire_mlp(normalized[..., None])
            return values.permute(2, 0, 1)[None]
        if self.layer_encoding == "cope":
            return self._cope_bias(q, k)
        return None

    def forward(
        self,
        x: Tensor,
        attention_mask: Tensor,
        cos: Tensor,
        sin: Tensor,
        position_ids: Tensor,
    ) -> Tensor:
        batch_size, seq_len, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def split_heads(value: Tensor) -> Tensor:
            return value.view(
                batch_size,
                seq_len,
                self.num_heads,
                self.head_dim,
            ).transpose(1, 2)

        q, k, v = map(split_heads, (q, k, v))
        q = F.rms_norm(q, (self.head_dim,))
        k = F.rms_norm(k, (self.head_dim,))

        if self.layer_encoding in ("rope", "partial_rope", "xpos"):
            q = apply_rope(q, cos, sin, self.rotary_dim)
            k = apply_rope(k, cos, sin, self.rotary_dim)
            if self.layer_encoding == "xpos":
                centered = (
                    position_ids.to(dtype=q.dtype)
                    - (seq_len - 1) / 2
                )
                pair_scale = (
                    self.xpos_pair_scale[None, None, None, :]
                    ** (
                        centered[:, None, :, None]
                        / self.xpos_scale_base
                    )
                )
                scale = pair_scale.repeat_interleave(2, dim=-1)
                q = q * scale
                k = k / scale

        allowed = self._allowed_attention(attention_mask)
        position_bias = self._position_bias(q, k)
        if position_bias is None:
            attention_bias: Tensor = allowed
        else:
            attention_bias = position_bias.expand(
                batch_size,
                self.num_heads,
                seq_len,
                seq_len,
            )
            expanded_allowed = allowed.expand(
                batch_size,
                self.num_heads,
                seq_len,
                seq_len,
            )
            attention_bias = attention_bias.masked_fill(
                ~expanded_allowed,
                float("-inf"),
            )

        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_bias,
            dropout_p=0.0,
            is_causal=False,
        )

        if self.layer_encoding == "shaw":
            assert position_bias is not None
            scores = (
                torch.matmul(q, k.transpose(-2, -1))
                / math.sqrt(self.head_dim)
                + position_bias
            )
            expanded_allowed = allowed.expand(
                batch_size,
                self.num_heads,
                seq_len,
                seq_len,
            )
            weights = scores.masked_fill(
                ~expanded_allowed,
                float("-inf"),
            ).softmax(dim=-1)
            offsets = self._relative_offsets(seq_len, q.device)
            indices = offsets.clamp(
                -self.relative_max_distance,
                self.relative_max_distance,
            ) + self.relative_max_distance
            relative_values = self.relative_value(indices)
            attended = attended + torch.einsum(
                "bhlm,lmd->bhld",
                weights,
                relative_values,
            )

        attended = attended.transpose(1, 2).contiguous().view(
            batch_size,
            seq_len,
            width,
        )
        return self.out_proj(attended)


class SwiGLU(nn.Module):
    def __init__(self, width: int, *, bias: bool) -> None:
        super().__init__()
        inner = math.ceil((8 * width / 3) / 16) * 16
        self.gate_and_value = nn.Linear(width, 2 * inner, bias=bias)
        self.down_proj = nn.Linear(inner, width, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.gate_and_value(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * value)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_index: int) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_dim, config.norm_eps)
        self.attention = Attention(config, layer_index)
        self.mlp_norm = RMSNorm(config.hidden_dim, config.norm_eps)
        self.mlp = SwiGLU(config.hidden_dim, bias=config.linear_bias)

    def forward(
        self,
        x: Tensor,
        attention_mask: Tensor,
        cos: Tensor,
        sin: Tensor,
        position_ids: Tensor,
    ) -> Tensor:
        x = x + self.attention(
            self.attention_norm(x),
            attention_mask,
            cos,
            sin,
            position_ids,
        )
        return x + self.mlp(self.mlp_norm(x))


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.absolute_scale = config.absolute_scale
        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.hidden_dim,
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(config, layer_index)
            for layer_index in range(config.num_layers)
        )
        self.final_norm = RMSNorm(config.hidden_dim, config.norm_eps)
        self.lm_head = nn.Linear(
            config.hidden_dim,
            config.vocab_size,
            bias=config.linear_bias,
        )

        positions = torch.arange(config.max_seq_len, dtype=torch.float32)
        head_dim = config.hidden_dim // config.num_heads
        inv_freq = 1.0 / (
            config.rope_base
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

        if config.position_encoding in (
            "learned_absolute",
            "learned_absolute_reverse",
        ):
            self.position_embedding: nn.Embedding | None = nn.Embedding(
                config.max_seq_len,
                config.hidden_dim,
            )
        else:
            self.position_embedding = None
        if config.position_encoding in (
            "sinusoidal",
            "sinusoidal_reverse",
        ):
            self.register_buffer(
                "absolute_sinusoidal",
                sinusoidal_table(
                    config.max_seq_len,
                    config.hidden_dim,
                    config.rope_base,
                ),
                persistent=False,
            )
        else:
            self.register_buffer(
                "absolute_sinusoidal",
                torch.empty(0),
                persistent=False,
            )

        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2 * config.num_layers)
        for block in self.blocks:
            nn.init.normal_(
                block.attention.out_proj.weight,
                std=residual_std,
            )
            nn.init.normal_(block.mlp.down_proj.weight, std=residual_std)

        # Coupled input embedding and vocabulary head, as in mult_2x.py.
        self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    @staticmethod
    def _left_position_ids(input_ids: Tensor) -> Tensor:
        return torch.arange(
            input_ids.shape[1],
            device=input_ids.device,
        )[None, :].expand(input_ids.shape[0], -1)

    @staticmethod
    def _reverse_position_ids(attention_mask: Tensor) -> Tensor:
        left = torch.arange(
            attention_mask.shape[1],
            device=attention_mask.device,
        )[None, :]
        return (
            attention_mask.sum(dim=1, keepdim=True) - 1 - left
        ).clamp_min(0)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, None]:
        if attention_mask is None:
            attention_mask = input_ids != TOKEN_IDS["PAD"]

        left_positions = self._left_position_ids(input_ids)
        reverse_positions = self._reverse_position_ids(attention_mask)
        if self.config.position_encoding.endswith("_reverse"):
            additive_positions = reverse_positions
        else:
            additive_positions = left_positions

        cos = self.rope_cos[left_positions].to(
            dtype=self.token_embedding.weight.dtype
        )[:, None]
        sin = self.rope_sin[left_positions].to(
            dtype=self.token_embedding.weight.dtype
        )[:, None]

        x = self.token_embedding(input_ids)
        if self.position_embedding is not None:
            x = x + self.absolute_scale * self.position_embedding(
                additive_positions
            )
        elif self.absolute_sinusoidal.numel():
            x = x + self.absolute_scale * (
                self.absolute_sinusoidal[additive_positions].to(dtype=x.dtype)
            )

        for block in self.blocks:
            x = block(
                x,
                attention_mask,
                cos,
                sin,
                left_positions,
            )
        logits = self.lm_head(self.final_norm(x))
        return logits, None


@dataclass
class Batch:
    input_ids: Tensor
    attention_mask: Tensor
    labels: Tensor
    target_positions: Tensor


class DoubleBatcher:
    """Generate variable-width decimal multiplication examples on demand."""

    def __init__(self, max_digits: int, seed: int) -> None:
        if not 1 <= max_digits <= 18:
            raise ValueError("max_digits must be between 1 and 18")
        self.max_digits = max_digits
        self.max_seq_len = max_digits + 1
        self.powers = torch.tensor(
            [10**power for power in range(max_digits + 1)],
            dtype=torch.long,
        )
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

    def __call__(self, batch_size: int, device: torch.device) -> Batch:
        lengths = torch.randint(
            1,
            self.max_digits + 1,
            (batch_size,),
            generator=self.generator,
        )
        lower = self.powers[lengths - 1].clone()
        lower[lengths == 1] = 0
        upper = self.powers[lengths]
        random_bits = torch.randint(
            0,
            torch.iinfo(torch.int64).max,
            (batch_size,),
            generator=self.generator,
        )
        numbers = lower + random_bits.remainder(upper - lower)

        prompt_positions = torch.arange(self.max_digits)
        prompt_exponents = (
            lengths[:, None] - 1 - prompt_positions[None, :]
        ).clamp_min(0)
        prompt_digits = (
            numbers[:, None] // self.powers[prompt_exponents]
        ).remainder(10)
        prompt_digit_mask = prompt_positions[None, :] < lengths[:, None]

        input_ids = torch.full(
            (batch_size, self.max_seq_len),
            TOKEN_IDS["PAD"],
            dtype=torch.long,
        )
        input_ids[:, 0] = TOKEN_IDS["N"]
        input_ids[:, 1:] = torch.where(
            prompt_digit_mask,
            prompt_digits + DIGIT_OFFSET,
            TOKEN_IDS["PAD"],
        )
        attention_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        attention_mask[:, 0] = True
        attention_mask[:, 1:] = prompt_digit_mask

        answers = 2 * numbers
        answer_lengths = 1 + (
            answers[:, None] >= self.powers[1:][None, :]
        ).sum(dim=1)
        answer_positions = torch.arange(self.max_seq_len)
        answer_exponents = (
            answer_lengths[:, None] - 1 - answer_positions[None, :]
        ).clamp_min(0)
        answer_digits = (
            answers[:, None] // self.powers[answer_exponents]
        ).remainder(10)
        answer_mask = answer_positions[None, :] < answer_lengths[:, None]

        labels = torch.full(
            (batch_size, self.max_seq_len),
            -100,
            dtype=torch.long,
        )
        labels[answer_mask] = answer_digits[answer_mask] + DIGIT_OFFSET

        starts = lengths + 1 - answer_lengths
        target_positions = torch.where(
            answer_mask,
            starts[:, None] + answer_positions[None, :],
            -1,
        )

        return Batch(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            labels=labels.to(device),
            target_positions=target_positions.to(device),
        )


def loss_and_exact_accuracy(
    logits: Tensor,
    labels: Tensor,
    target_positions: Tensor,
) -> tuple[Tensor, Tensor]:
    batch_indices = torch.arange(logits.shape[0], device=logits.device)[:, None]
    answer_logits = logits[
        batch_indices,
        target_positions.clamp_min(0),
    ].float()
    valid = labels != -100
    loss = F.cross_entropy(answer_logits[valid], labels[valid])
    predictions = answer_logits.argmax(dim=-1)
    exact = ((predictions == labels) | ~valid).all(dim=1).float().mean()
    return loss, exact


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare positional encodings on decimal 2*N."
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--steps",
        type=int,
        default=1_000_000,
        help="safety ceiling; normal termination is three exact zero-loss steps",
    )
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--digits",
        type=int,
        default=6,
        help="maximum number of decimal digits in N",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--tag",
        default="encoding_manual",
        help="non-functional label used to group research runs",
    )
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument(
        "--linear-bias",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="include zero-initialized biases in every nn.Linear layer",
    )
    parser.add_argument(
        "--attention-mode",
        choices=("causal", "bidirectional", "mixed"),
        default="bidirectional",
    )
    parser.add_argument(
        "--attend-to-bos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="allow attention to position zero, the BOS-like [N] marker",
    )
    parser.add_argument(
        "--attention-window",
        default="full",
        help="full or a positive local-attention radius",
    )
    parser.add_argument(
        "--position-encoding",
        choices=POSITION_ENCODINGS,
        default="rope",
    )
    parser.add_argument("--rope-base", type=float, default=10_000.0)
    parser.add_argument(
        "--rope-fraction",
        type=float,
        default=0.5,
        help="fraction of each head rotated by partial_rope",
    )
    parser.add_argument("--absolute-scale", type=float, default=1.0)
    parser.add_argument("--xpos-scale-base", type=float, default=512.0)
    parser.add_argument("--alibi-scale", type=float, default=1.0)
    parser.add_argument("--relative-buckets", type=int, default=16)
    parser.add_argument("--relative-max-distance", type=int, default=32)
    parser.add_argument("--fire-hidden-dim", type=int, default=16)
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, mps, cuda, or an explicit device such as cuda:1",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="SQLite experiment database",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or args.steps < 1 or args.log_every < 1:
        parser.error("--batch-size, --steps, and --log-every must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.num_layers < 1 or args.hidden_dim < 1 or args.num_heads < 1:
        parser.error(
            "--num-layers, --hidden-dim, and --num-heads must be positive"
        )
    if args.hidden_dim % args.num_heads:
        parser.error("--hidden-dim must be divisible by --num-heads")
    if (args.hidden_dim // args.num_heads) % 2:
        parser.error("attention head dimension must be even for RoPE")
    if not 1 <= args.digits <= 18:
        parser.error("--digits must be between 1 and 18")
    if args.rope_base <= 0:
        parser.error("--rope-base must be positive")
    if not 0 < args.rope_fraction <= 1:
        parser.error("--rope-fraction must be in (0, 1]")
    if args.absolute_scale <= 0:
        parser.error("--absolute-scale must be positive")
    if args.xpos_scale_base <= 0 or args.alibi_scale <= 0:
        parser.error("--xpos-scale-base and --alibi-scale must be positive")
    if args.relative_buckets < 4 or args.relative_buckets % 2:
        parser.error("--relative-buckets must be even and at least 4")
    if args.relative_max_distance < 1:
        parser.error("--relative-max-distance is too small")
    if (
        args.position_encoding == "t5_bias"
        and args.relative_max_distance <= args.relative_buckets // 4
    ):
        parser.error(
            "T5 --relative-max-distance must exceed one quarter "
            "of --relative-buckets"
        )
    if args.fire_hidden_dim < 1:
        parser.error("--fire-hidden-dim must be positive")
    if args.attention_window != "full":
        try:
            parsed_window = int(args.attention_window)
        except ValueError:
            parser.error(
                "--attention-window must be full or a positive integer"
            )
        if parsed_window < 1:
            parser.error(
                "--attention-window must be full or a positive integer"
            )
    return args


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = resolve_device(args.device)

    batcher = DoubleBatcher(args.digits, args.seed)
    config = ModelConfig(
        vocab_size=VOCAB_SIZE,
        max_seq_len=batcher.max_seq_len,
        num_layers=args.num_layers,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        linear_bias=args.linear_bias,
        attention_mode=args.attention_mode,
        attend_to_bos=args.attend_to_bos,
        attention_window=(
            None
            if args.attention_window == "full"
            else int(args.attention_window)
        ),
        position_encoding=args.position_encoding,
        rope_base=args.rope_base,
        rope_fraction=args.rope_fraction,
        absolute_scale=args.absolute_scale,
        xpos_scale_base=args.xpos_scale_base,
        alibi_scale=args.alibi_scale,
        relative_buckets=args.relative_buckets,
        relative_max_distance=args.relative_max_distance,
        fire_hidden_dim=args.fire_hidden_dim,
    )
    hyperparameters = {
        "cli": {
            key: value
            for key, value in vars(args).items()
            if key != "db"
        },
        "model": asdict(config),
        "data": {
            "task": "decimal_2x",
            "sampling": "uniform_decimal_width_then_uniform_value",
            "tail_aligned_targets": True,
        },
        "optimizer": {
            "name": "Adam",
            "learning_rate": args.learning_rate,
            "betas": [0.9, 0.95],
            "eps": 1e-8,
            "gradient_clip_norm": 1.0,
        },
        "stopping": {
            "loss_value": 0.0,
            "consecutive_steps": ZERO_LOSS_STREAK_TO_SOLVE,
        },
    }

    with ExperimentRun(
        script_path=__file__,
        hyperparameters=hyperparameters,
        database_path=args.db,
    ) as experiment:
        eager_model = Transformer(config).to(device)
        model: nn.Module = eager_model
        using_compile = args.compile
        if using_compile:
            model = torch.compile(eager_model, dynamic=False)

        optimizer = torch.optim.Adam(
            eager_model.parameters(),
            lr=args.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=device.type == "cuda",
        )
        parameter_count = sum(
            parameter.numel() for parameter in eager_model.parameters()
        )
        print(
            f"device={device} compiled={using_compile} "
            f"parameters={parameter_count:,} layers={config.num_layers} "
            f"hidden_dim={config.hidden_dim} heads={config.num_heads} "
            f"linear_bias={config.linear_bias} "
            f"attention={config.attention_mode} "
            f"attend_to_bos={config.attend_to_bos} "
            f"window={args.attention_window} max_digits={args.digits} "
            f"position_encoding={config.position_encoding} "
            f"rope_base={config.rope_base:g}"
        )

        model.train()
        running_loss = 0.0
        window_steps = 0
        for step in range(1, args.steps + 1):
            batch = batcher(args.batch_size, device)
            optimizer.zero_grad(set_to_none=True)
            try:
                logits, _ = model(
                    batch.input_ids,
                    attention_mask=batch.attention_mask,
                )
            except Exception as compile_error:
                if not using_compile:
                    raise
                print(
                    f"torch.compile failed ({type(compile_error).__name__}); "
                    "continuing eagerly"
                )
                model = eager_model
                using_compile = False
                logits, _ = model(
                    batch.input_ids,
                    attention_mask=batch.attention_mask,
                )

            loss, exact = loss_and_exact_accuracy(
                logits,
                batch.labels,
                batch.target_positions,
            )
            scalar_loss = loss.detach().item()
            loss.backward()
            nn.utils.clip_grad_norm_(eager_model.parameters(), 1.0)
            optimizer.step()

            should_stop = experiment.observe_step(
                step=step,
                loss=scalar_loss,
                samples=batch.input_ids.shape[0],
            )
            running_loss += scalar_loss
            window_steps += 1
            if (
                step == 1
                or step % args.log_every == 0
                or step == args.steps
                or should_stop
            ):
                print(
                    f"step={step:5d}/{args.steps} "
                    f"loss={running_loss / window_steps:.4f} "
                    f"step_loss={scalar_loss:.9g} "
                    f"batch_exact={exact.detach().item():.3f} "
                    f"zero_streak={experiment.zero_loss_streak} "
                    f"samples={experiment.total_samples:,} "
                    f"elapsed={experiment.elapsed_seconds:.1f}s"
                )
                running_loss = 0.0
                window_steps = 0
            if should_stop:
                break

        if experiment.stop_reason is None:
            experiment.mark_training_complete("max_steps")

        model.eval()
        eval_batcher = DoubleBatcher(args.digits, args.seed + 1)
        total_exact = 0.0
        eval_batches = 10
        with torch.no_grad():
            for _ in range(eval_batches):
                batch = eval_batcher(args.batch_size, device)
                logits, _ = model(
                    batch.input_ids,
                    attention_mask=batch.attention_mask,
                )
                _, exact = loss_and_exact_accuracy(
                    logits,
                    batch.labels,
                    batch.target_positions,
                )
                total_exact += exact.item()
        final_exact_accuracy = total_exact / eval_batches
        print(f"final_exact_accuracy={final_exact_accuracy:.4f}")
        experiment.finish(
            {
                "final_exact_accuracy": final_exact_accuracy,
                "evaluation_batches": eval_batches,
                "evaluation_samples": eval_batches * args.batch_size,
                "device": str(device),
                "compile_succeeded": using_compile,
                "parameter_count": parameter_count,
                "position_encoding": config.position_encoding,
            }
        )


if __name__ == "__main__":
    main()
