#!/usr/bin/env python3
"""Train a tiny Transformer to map ``[N] N [X] x`` to ``(x * x) mod N``.

This is ``mult_2x_modN.py`` with the target changed from ``2 * x`` to ``x * x``
and with the input representation made a first-class experimental factor. Each
modulus is sampled from a deterministic, precomputed pool of semiprimes, and
``x`` is sampled uniformly from ``[0, N)``. Outputs use the benchmark's
separate-input/output layout: each answer is aligned to the final non-padding
positions of its own prompt, not to the padded batch width.

``--embedding-format`` selects how a token becomes a residual-stream vector:

- ``learned``: the original ``vocab_size x hidden_dim`` lookup.
- ``onehot_abacus``: a fixed sum of two indicators. Coordinates
  ``[0, vocab_size)`` hold a one-hot of the token id. Coordinates
  ``[vocab_size, vocab_size + position_slots)`` hold a one-hot of an *abacus*
  position that restarts at every number, so the units digit of ``N`` and the
  units digit of ``x`` share a coordinate. Every remaining coordinate is zero,
  leaving the model free width to write into.
- ``onehot_absolute``: the same construction with the abacus index replaced by
  the absolute sequence index. This is the control that separates "one-hot
  inputs" from "place-value alignment".

Structured formats require an independent ``--output-head learned``: a tied
structured head is a known failure mode under this repository's exact-zero
stopping rule (see ``mult_2x_onehot.notes.md``).

Example:
    uv run python experiments/simple/x_squared_modN.py \
        --embedding-format onehot_abacus --output-head learned \
        --batch-size 16 --modulus-bits 10,11,12,13 --device cuda
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import random
import sys

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Keep direct ``python experiments/simple/mult_2x_modN.py`` execution convenient.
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
INT64_RANDOM_RANGE = torch.iinfo(torch.int64).max
EMBEDDING_FORMATS = ("learned", "onehot_abacus", "onehot_absolute")


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    max_seq_len: int
    num_layers: int = 12
    hidden_dim: int = 64
    num_heads: int = 4
    linear_bias: bool = True
    attention_mode: str = "bidirectional"
    attend_to_bos: bool = True
    attention_window: int | None = None
    rope_base: float = 10_000.0
    norm_eps: float = 1e-6
    embedding_format: str = "learned"
    position_slots: int = 0
    segment_slots: int = 0
    embedding_scale: float = 1.0
    embedding_trainable: bool = False
    output_head: str = "tied"
    use_rope: bool = True

    def __post_init__(self) -> None:
        if self.hidden_dim % self.num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if (self.hidden_dim // self.num_heads) % 2:
            raise ValueError("attention head dimension must be even for RoPE")
        if self.attention_mode not in ("causal", "bidirectional", "mixed"):
            raise ValueError("invalid attention_mode")
        if self.attention_window is not None and self.attention_window < 1:
            raise ValueError("attention_window must be positive when provided")
        if self.embedding_format not in EMBEDDING_FORMATS:
            raise ValueError("invalid embedding_format")
        if self.output_head not in ("tied", "learned"):
            raise ValueError("invalid output_head")
        if self.embedding_scale <= 0:
            raise ValueError("embedding_scale must be positive")
        if self.embedding_format != "learned":
            if self.position_slots < 1:
                raise ValueError(
                    "structured formats need a positive position_slots"
                )
            if self.segment_slots < 0:
                raise ValueError("segment_slots cannot be negative")
            required = (
                self.vocab_size + self.position_slots + self.segment_slots
            )
            if self.hidden_dim < required:
                raise ValueError(
                    f"embedding_format={self.embedding_format} needs "
                    f"hidden_dim >= vocab_size + position_slots + "
                    f"segment_slots ({required}), got {self.hidden_dim}"
                )
            if self.output_head == "tied":
                # A frozen structured matrix doubling as the classifier cannot
                # saturate cross-entropy; mult_2x_onehot.notes.md records this.
                raise ValueError(
                    "structured embedding formats require --output-head learned"
                )


class StructuredEmbedding(nn.Module):
    """Two indicators per token: one for its id, one for its position slot.

    Coordinates ``[0, vocab_size)`` carry the token indicator and coordinates
    ``[vocab_size, vocab_size + position_slots)`` carry the position
    indicator, so an input vector is exactly two ones (scaled by
    ``embedding_scale``) with every remaining coordinate zero. When
    ``embedding_trainable`` is set, both blocks become parameters initialized
    to that pattern and the zero tail is free to grow.

    ``segment_slots`` optionally adds a third indicator naming which operand a
    token belongs to. Abacus slots restart at every number, so without it the
    units digit of ``N`` and the units digit of ``x`` are literally the same
    vector and the two operands are only separable through RoPE.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        token_rows = torch.zeros(config.vocab_size, config.hidden_dim)
        token_indices = torch.arange(config.vocab_size)
        token_rows[token_indices, token_indices] = config.embedding_scale

        position_rows = torch.zeros(config.position_slots, config.hidden_dim)
        slot_indices = torch.arange(config.position_slots)
        position_rows[slot_indices, config.vocab_size + slot_indices] = (
            config.embedding_scale
        )

        segment_offset = config.vocab_size + config.position_slots
        segment_rows = torch.zeros(config.segment_slots, config.hidden_dim)
        segment_indices = torch.arange(config.segment_slots)
        segment_rows[segment_indices, segment_offset + segment_indices] = (
            config.embedding_scale
        )

        if config.embedding_trainable:
            self.token_rows = nn.Parameter(token_rows)
            self.position_rows = nn.Parameter(position_rows)
            self.segment_rows = nn.Parameter(segment_rows)
        else:
            self.register_buffer("token_rows", token_rows, persistent=False)
            self.register_buffer(
                "position_rows", position_rows, persistent=False
            )
            self.register_buffer(
                "segment_rows", segment_rows, persistent=False
            )
        self.use_segments = config.segment_slots > 0

    def forward(
        self,
        input_ids: Tensor,
        position_ids: Tensor,
        segment_ids: Tensor | None = None,
    ) -> Tensor:
        vectors = self.token_rows[input_ids] + self.position_rows[position_ids]
        if self.use_segments:
            if segment_ids is None:
                raise ValueError("segment_slots > 0 requires segment_ids")
            vectors = vectors + self.segment_rows[segment_ids]
        return vectors


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply fixed rotary positional encodings to (B, H, L, D) tensors."""

    even = x[..., 0::2]
    odd = x[..., 1::2]
    rotated = torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos),
        dim=-1,
    )
    return rotated.flatten(-2)


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, layer_index: int) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_dim // config.num_heads
        self.mode = (
            "causal"
            if config.attention_mode == "mixed" and layer_index % 2 == 0
            else "bidirectional"
            if config.attention_mode == "mixed"
            else config.attention_mode
        )
        self.attend_to_bos = config.attend_to_bos
        self.attention_window = config.attention_window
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

    def forward(
        self,
        x: Tensor,
        attention_mask: Tensor,
        cos: Tensor,
        sin: Tensor,
    ) -> Tensor:
        batch_size, seq_len, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def split_heads(value: Tensor) -> Tensor:
            return value.view(
                batch_size, seq_len, self.num_heads, self.head_dim
            ).transpose(1, 2)

        q, k, v = map(split_heads, (q, k, v))
        q = F.rms_norm(q, (self.head_dim,))
        k = F.rms_norm(k, (self.head_dim,))
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Position zero is the [N] marker and acts as the shared BOS-like anchor.
        key_mask = attention_mask[:, None, None, :]
        needs_position_mask = (
            self.mode == "causal"
            or not self.attend_to_bos
            or self.attention_window is not None
        )
        if needs_position_mask:
            positions = torch.arange(seq_len, device=x.device)
            query_positions = positions[:, None]
            key_positions = positions[None, :]
            position_mask = torch.ones(
                (seq_len, seq_len),
                dtype=torch.bool,
                device=x.device,
            )
            if self.mode == "causal":
                position_mask &= key_positions <= query_positions
            if self.attention_window is not None:
                position_mask &= (
                    query_positions - key_positions
                ).abs() <= self.attention_window
            if not self.attend_to_bos:
                position_mask &= key_positions != 0
            key_mask = key_mask & position_mask[None, None, :, :]
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=key_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, seq_len, width
        )
        return self.out_proj(attended)


class SwiGLU(nn.Module):
    def __init__(self, width: int, *, bias: bool) -> None:
        super().__init__()
        # SwiGLU uses roughly 8/3 times the model width, rounded for kernels.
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
    ) -> Tensor:
        x = x + self.attention(
            self.attention_norm(x), attention_mask, cos, sin
        )
        return x + self.mlp(self.mlp_norm(x))


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.hidden_dim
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

        head_dim = config.hidden_dim // config.num_heads
        positions = torch.arange(config.max_seq_len, dtype=torch.float32)
        inv_freq = 1.0 / (
            config.rope_base
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        angles = torch.outer(positions, inv_freq)[None, None, :, :]
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2 * config.num_layers)
        for block in self.blocks:
            nn.init.normal_(block.attention.out_proj.weight, std=residual_std)
            nn.init.normal_(block.mlp.down_proj.weight, std=residual_std)

        if config.embedding_format == "learned":
            if config.output_head == "tied":
                # Coupled input embedding and vocabulary head.
                self.lm_head.weight = self.token_embedding.weight
        else:
            # The lookup above was constructed and initialized purely to keep
            # the random stream identical across embedding formats, so every
            # arm of a comparison starts from the same block initialization.
            # It is unused here, so drop it before it reaches the optimizer.
            del self.token_embedding
            self.structured_embedding = StructuredEmbedding(config)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        segment_ids: Tensor | None = None,
    ) -> tuple[Tensor, None]:
        if attention_mask is None:
            attention_mask = input_ids != TOKEN_IDS["PAD"]
        seq_len = input_ids.shape[1]
        dtype = self.lm_head.weight.dtype
        cos = self.rope_cos[:, :, :seq_len].to(dtype=dtype)
        sin = self.rope_sin[:, :, :seq_len].to(dtype=dtype)
        if not self.config.use_rope:
            # Identity rotation keeps one attention implementation for both.
            cos = torch.ones_like(cos)
            sin = torch.zeros_like(sin)

        if self.config.embedding_format == "learned":
            x = self.token_embedding(input_ids)
        else:
            if position_ids is None:
                raise ValueError(
                    "structured embedding formats require position_ids"
                )
            x = self.structured_embedding(input_ids, position_ids, segment_ids)
        for block in self.blocks:
            x = block(x, attention_mask, cos, sin)
        logits = self.lm_head(self.final_norm(x))
        return logits, None


def _miller_rabin_bases(value: int) -> tuple[int, ...]:
    if value < 2_152_302_898_747:
        return (2, 3, 5, 7, 11)
    if value < 3_474_749_660_383:
        return (2, 3, 5, 7, 11, 13)
    if value < 341_550_071_728_321:
        return (2, 3, 5, 7, 11, 13, 17)
    return (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_probable_prime(value: int) -> bool:
    """Deterministic Miller-Rabin primality test over the supported range."""

    if value < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    if value in small_primes:
        return True
    if any(value % prime == 0 for prime in small_primes):
        return False

    odd_part = value - 1
    power_of_two = 0
    while odd_part % 2 == 0:
        power_of_two += 1
        odd_part //= 2

    for base in _miller_rabin_bases(value):
        if base % value == 0:
            continue
        witness = pow(base, odd_part, value)
        if witness in (1, value - 1):
            continue
        for _ in range(power_of_two - 1):
            witness = pow(witness, 2, value)
            if witness == value - 1:
                break
        else:
            return False
    return True


def build_semiprime_pool(
    *,
    modulus_bits: tuple[int, ...],
    modulus_count: int,
    seed: int,
) -> tuple[int, ...]:
    """Enumerate balanced semiprimes, then select a deterministic pool."""

    generator = random.Random(seed)
    candidates_by_bits: dict[int, list[int]] = {}
    for bit_width in modulus_bits:
        p_bits = bit_width // 2
        q_bits = bit_width - p_bits
        p_candidates = [
            value
            for value in range(1 << (p_bits - 1), 1 << p_bits)
            if is_probable_prime(value)
        ]
        q_candidates = [
            value
            for value in range(1 << (q_bits - 1), 1 << q_bits)
            if is_probable_prime(value)
        ]
        candidates = sorted(
            {
                p * q
                for p in p_candidates
                for q in q_candidates
                if p != q and (p * q).bit_length() == bit_width
            }
        )
        generator.shuffle(candidates)
        candidates_by_bits[bit_width] = candidates

    available = sum(len(candidates) for candidates in candidates_by_bits.values())
    requested = available if modulus_count == 0 else modulus_count
    if requested > available:
        capacities = {
            bit_width: len(candidates)
            for bit_width, candidates in candidates_by_bits.items()
        }
        raise ValueError(
            f"requested {requested} semiprimes but only {available} are "
            f"available for these balanced bit widths: {capacities}"
        )

    # Draw round-robin across bit widths so a capped pool remains stratified.
    moduli: list[int] = []
    offsets = {bit_width: 0 for bit_width in modulus_bits}
    while len(moduli) < requested:
        for bit_width in modulus_bits:
            candidates = candidates_by_bits[bit_width]
            offset = offsets[bit_width]
            if offset < len(candidates):
                moduli.append(candidates[offset])
                offsets[bit_width] += 1
                if len(moduli) == requested:
                    break
    return tuple(moduli)


def semiprime_pool_hash(moduli: tuple[int, ...]) -> str:
    serialized = ",".join(str(modulus) for modulus in moduli)
    return hashlib.sha256(serialized.encode("ascii")).hexdigest()


@dataclass
class Batch:
    input_ids: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    segment_ids: Tensor
    labels: Tensor
    target_positions: Tensor
    moduli: Tensor
    xs: Tensor
    reduced: Tensor


class SquareModBatcher:
    """Generate ``x*x mod N`` examples from a fixed semiprime pool.

    Alongside ``input_ids`` the batcher emits ``position_ids``: the abacus
    slot of every token. Digits are numbered by place value within their own
    number, counting up from the units digit, so the units digit of ``N`` and
    the units digit of ``x`` receive the same slot no matter how the two
    lengths differ. The ``[N]`` marker, the ``[X]`` marker, and padding each
    get a dedicated slot above the digit range.
    """

    def __init__(
        self,
        moduli: tuple[int, ...],
        seed: int,
        *,
        absolute_positions: bool = False,
    ) -> None:
        if not moduli:
            raise ValueError("the modulus pool cannot be empty")
        if max(moduli).bit_length() > 29:
            # x*x must stay exact in int64 for the largest supported modulus.
            raise ValueError("moduli must use at most 29 bits")
        self.moduli = torch.tensor(moduli, dtype=torch.long)
        self.max_digits = len(str(max(moduli)))
        self.max_seq_len = 2 + 2 * self.max_digits
        # Digit place values 0..max_digits-1, then [N], [X], and PAD.
        self.marker_n_slot = self.max_digits
        self.marker_x_slot = self.max_digits + 1
        self.pad_slot = self.max_digits + 2
        self.absolute_positions = absolute_positions
        self.position_slots = (
            self.max_seq_len if absolute_positions else self.max_digits + 3
        )
        # Segment 0 is the modulus side, 1 is the x side, 2 is padding.
        self.segment_slots = 3
        self.powers = torch.tensor(
            [10**power for power in range(self.max_digits + 1)],
            dtype=torch.long,
        )
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

    def _sample_uniform_below(self, upper_bounds: Tensor) -> Tensor:
        """Sample each row exactly uniformly from ``[0, upper_bounds[row])``."""

        samples = torch.empty_like(upper_bounds)
        pending = torch.arange(upper_bounds.numel())
        while pending.numel():
            bounds = upper_bounds[pending]
            random_values = torch.randint(
                0,
                INT64_RANDOM_RANGE,
                (pending.numel(),),
                dtype=torch.long,
                generator=self.generator,
            )
            random_range = torch.full_like(bounds, INT64_RANDOM_RANGE)
            limits = INT64_RANDOM_RANGE - random_range.remainder(bounds)
            accepted = random_values < limits
            samples[pending[accepted]] = random_values[accepted].remainder(
                bounds[accepted]
            )
            pending = pending[~accepted]
        return samples

    def sample(self, batch_size: int, device: torch.device) -> Batch:
        modulus_indices = torch.randint(
            0,
            self.moduli.numel(),
            (batch_size,),
            generator=self.generator,
        )
        moduli = self.moduli[modulus_indices]
        xs = self._sample_uniform_below(moduli)
        return self.make_batch(moduli, xs, device)

    def _decimal_digits(self, values: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        lengths = 1 + (
            values[:, None] >= self.powers[1:][None, :]
        ).sum(dim=1)
        positions = torch.arange(self.max_digits)
        exponents = (
            lengths[:, None] - 1 - positions[None, :]
        ).clamp_min(0)
        digits = (
            values[:, None] // self.powers[exponents]
        ).remainder(10)
        mask = positions[None, :] < lengths[:, None]
        return digits, mask, lengths

    def make_batch(
        self,
        moduli: Tensor,
        xs: Tensor,
        device: torch.device,
    ) -> Batch:
        if moduli.ndim != 1 or xs.shape != moduli.shape:
            raise ValueError("moduli and xs must be equal-length vectors")
        if (xs < 0).any().item() or (xs >= moduli).any().item():
            raise ValueError("every x must satisfy 0 <= x < N")

        moduli = moduli.to(device="cpu", dtype=torch.long)
        xs = xs.to(device="cpu", dtype=torch.long)
        answers = (xs * xs).remainder(moduli)
        # True when the square actually had to be reduced, i.e. x >= sqrt(N).
        reduced = xs * xs >= moduli
        n_digits, n_mask, n_lengths = self._decimal_digits(moduli)
        x_digits, x_mask, x_lengths = self._decimal_digits(xs)
        answer_digits, answer_mask, answer_lengths = self._decimal_digits(
            answers
        )

        batch_size = moduli.shape[0]
        digit_offsets = torch.arange(self.max_digits)
        row_indices = torch.arange(batch_size)[:, None].expand(
            -1, self.max_digits
        )

        input_ids = torch.full(
            (batch_size, self.max_seq_len),
            TOKEN_IDS["PAD"],
            dtype=torch.long,
        )
        position_ids = torch.full(
            (batch_size, self.max_seq_len),
            self.pad_slot,
            dtype=torch.long,
        )
        input_ids[:, 0] = TOKEN_IDS["N"]
        position_ids[:, 0] = self.marker_n_slot
        n_positions = 1 + digit_offsets[None, :].expand(batch_size, -1)
        input_ids[row_indices[n_mask], n_positions[n_mask]] = (
            n_digits[n_mask] + DIGIT_OFFSET
        )
        # Digits are written most significant first, so the place value of the
        # digit at offset j of an L-digit number is L - 1 - j.
        n_place_values = n_lengths[:, None] - 1 - digit_offsets[None, :]
        position_ids[row_indices[n_mask], n_positions[n_mask]] = (
            n_place_values[n_mask]
        )

        marker_positions = 1 + n_lengths
        input_ids[torch.arange(batch_size), marker_positions] = TOKEN_IDS["X"]
        position_ids[torch.arange(batch_size), marker_positions] = (
            self.marker_x_slot
        )
        x_positions = (
            2 + n_lengths[:, None] + digit_offsets[None, :]
        )
        input_ids[row_indices[x_mask], x_positions[x_mask]] = (
            x_digits[x_mask] + DIGIT_OFFSET
        )
        x_place_values = x_lengths[:, None] - 1 - digit_offsets[None, :]
        position_ids[row_indices[x_mask], x_positions[x_mask]] = (
            x_place_values[x_mask]
        )

        if self.absolute_positions:
            position_ids = (
                torch.arange(self.max_seq_len)[None, :]
                .expand(batch_size, -1)
                .clone()
            )

        prompt_lengths = 2 + n_lengths + x_lengths
        sequence_positions = torch.arange(self.max_seq_len)
        attention_mask = (
            sequence_positions[None, :] < prompt_lengths[:, None]
        )

        # The [N] marker and the modulus digits are segment 0; the [X] marker
        # and the x digits are segment 1; padding is segment 2. Positions
        # 0..n_lengths inclusive cover the marker plus every modulus digit.
        sequence_grid = sequence_positions[None, :].expand(batch_size, -1)
        segment_ids = torch.full(
            (batch_size, self.max_seq_len), 2, dtype=torch.long
        )
        segment_ids = torch.where(
            sequence_grid <= n_lengths[:, None],
            torch.zeros_like(segment_ids),
            segment_ids,
        )
        segment_ids = torch.where(
            (sequence_grid > n_lengths[:, None])
            & (sequence_grid < prompt_lengths[:, None]),
            torch.ones_like(segment_ids),
            segment_ids,
        )

        labels = torch.full(
            (batch_size, self.max_digits), -100, dtype=torch.long
        )
        labels[answer_mask] = answer_digits[answer_mask] + DIGIT_OFFSET

        # End at this row's final prompt token, before its PAD suffix.
        target_positions = torch.full_like(labels, -1)
        aligned_positions = (
            prompt_lengths[:, None]
            - answer_lengths[:, None]
            + digit_offsets[None, :]
        )
        target_positions[answer_mask] = aligned_positions[answer_mask]

        return Batch(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            position_ids=position_ids.to(device),
            segment_ids=segment_ids.to(device),
            labels=labels.to(device),
            target_positions=target_positions.to(device),
            moduli=moduli.to(device),
            xs=xs.to(device),
            reduced=reduced.to(device),
        )


def gather_answer_logits(
    logits: Tensor,
    target_positions: Tensor,
) -> Tensor:
    batch_indices = torch.arange(logits.shape[0], device=logits.device)[:, None]
    return logits[
        batch_indices,
        target_positions.clamp_min(0),
    ].float()


def exact_rows_from_logits(
    answer_logits: Tensor,
    labels: Tensor,
) -> Tensor:
    valid = labels != -100
    predictions = answer_logits.argmax(dim=-1)
    return ((predictions == labels) | ~valid).all(dim=1)


def loss_and_exact_accuracy(
    logits: Tensor,
    labels: Tensor,
    target_positions: Tensor,
) -> tuple[Tensor, Tensor]:
    answer_logits = gather_answer_logits(logits, target_positions)
    valid = labels != -100
    loss = F.cross_entropy(answer_logits[valid], labels[valid])
    exact = exact_rows_from_logits(answer_logits, labels).float().mean()
    return loss, exact


def deterministic_x_values(modulus: int, count: int) -> list[int]:
    """Choose deterministic, boundary-aware x values for capped evaluation."""

    if count == 0 or count >= modulus:
        return list(range(modulus))

    boundary_values = (
        0,
        (modulus - 1) // 2,
        (modulus + 1) // 2,
        modulus - 1,
    )
    selected = set(boundary_values)
    for index in range(count):
        selected.add((index * (modulus - 1)) // (count - 1))
        if len(selected) >= count:
            break
    if len(selected) < count:
        for value in range(modulus):
            selected.add(value)
            if len(selected) >= count:
                break
    return sorted(selected)[:count]


def evaluate_deterministically(
    *,
    model: nn.Module,
    batcher: SquareModBatcher,
    moduli: tuple[int, ...],
    x_per_modulus: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float | int | str]:
    evaluation_moduli: list[int] = []
    evaluation_xs: list[int] = []
    for modulus in moduli:
        xs = deterministic_x_values(modulus, x_per_modulus)
        evaluation_moduli.extend([modulus] * len(xs))
        evaluation_xs.extend(xs)

    total_correct = 0
    total_examples = 0
    reduced_correct = 0
    reduced_examples = 0
    unreduced_correct = 0
    unreduced_examples = 0
    per_modulus: dict[int, list[int]] = {
        modulus: [0, 0] for modulus in moduli
    }

    with torch.no_grad():
        for start in range(0, len(evaluation_moduli), batch_size):
            stop = start + batch_size
            batch = batcher.make_batch(
                torch.tensor(evaluation_moduli[start:stop]),
                torch.tensor(evaluation_xs[start:stop]),
                device,
            )
            logits, _ = model(
                batch.input_ids,
                attention_mask=batch.attention_mask,
                position_ids=batch.position_ids,
                segment_ids=batch.segment_ids,
            )
            answer_logits = gather_answer_logits(
                logits, batch.target_positions
            )
            exact_rows = exact_rows_from_logits(
                answer_logits, batch.labels
            )

            exact_cpu = exact_rows.to(device="cpu")
            reduced_cpu = batch.reduced.to(device="cpu")
            moduli_cpu = batch.moduli.to(device="cpu")
            total_correct += int(exact_cpu.sum().item())
            total_examples += exact_cpu.numel()
            reduced_correct += int(exact_cpu[reduced_cpu].sum().item())
            reduced_examples += int(reduced_cpu.sum().item())
            unreduced_correct += int(exact_cpu[~reduced_cpu].sum().item())
            unreduced_examples += int((~reduced_cpu).sum().item())
            for modulus, correct in zip(
                moduli_cpu.tolist(),
                exact_cpu.tolist(),
                strict=True,
            ):
                per_modulus[modulus][0] += int(correct)
                per_modulus[modulus][1] += 1

    per_modulus_accuracy = {
        modulus: correct / examples
        for modulus, (correct, examples) in per_modulus.items()
    }
    worst_modulus = min(
        per_modulus_accuracy,
        key=per_modulus_accuracy.__getitem__,
    )
    fully_solved_moduli = sum(
        accuracy == 1.0 for accuracy in per_modulus_accuracy.values()
    )
    def safe_ratio(correct: int, examples: int) -> float:
        return correct / examples if examples else float("nan")

    return {
        "final_exact_accuracy": total_correct / total_examples,
        "unreduced_exact_accuracy": safe_ratio(
            unreduced_correct, unreduced_examples
        ),
        "unreduced_examples": unreduced_examples,
        "reduced_exact_accuracy": safe_ratio(
            reduced_correct, reduced_examples
        ),
        "reduced_examples": reduced_examples,
        "worst_modulus_exact_accuracy": per_modulus_accuracy[worst_modulus],
        "worst_modulus": worst_modulus,
        "fully_solved_moduli_fraction": fully_solved_moduli / len(moduli),
        "evaluation_samples": total_examples,
        "evaluation_mode": (
            "exhaustive" if x_per_modulus == 0 else "deterministic_capped"
        ),
    }


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_modulus_bits(value: str) -> tuple[int, ...]:
    try:
        bit_widths = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "--modulus-bits must be comma-separated integers"
        ) from error
    if not bit_widths or any(width < 5 or width > 20 for width in bit_widths):
        raise argparse.ArgumentTypeError(
            "--modulus-bits values must be between 5 and 20"
        )
    if len(set(bit_widths)) != len(bit_widths):
        raise argparse.ArgumentTypeError(
            "--modulus-bits must not contain duplicates"
        )
    return bit_widths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a tiny Transformer to predict decimal (x*x) mod N."
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--steps",
        type=int,
        default=1_000_000,
        help="safety ceiling; normal termination is three exact zero-loss steps",
    )
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--modulus-bits",
        type=parse_modulus_bits,
        default=(10, 11, 12, 13),
        help="comma-separated semiprime bit widths (default: 10,11,12,13)",
    )
    parser.add_argument(
        "--modulus-count",
        type=int,
        default=0,
        help="pool size cap; 0 uses every semiprime at the requested bit widths",
    )
    parser.add_argument(
        "--pool-seed",
        type=int,
        default=45,
        help="seed used only to construct the fixed semiprime pool",
    )
    parser.add_argument(
        "--eval-x-per-modulus",
        type=int,
        default=0,
        help="0 for exhaustive evaluation, or at least 4 deterministic x values",
    )
    parser.add_argument("--eval-batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--tag",
        default="manual",
        help="non-functional label used to group research runs",
    )
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument(
        "--linear-bias",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use learnable biases in all linear layers (default: enabled)",
    )
    parser.add_argument(
        "--attention-mode",
        choices=("causal", "bidirectional", "mixed"),
        default="bidirectional",
        help="mixed alternates causal and bidirectional layers",
    )
    parser.add_argument(
        "--attend-to-bos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="allow attention to position zero, the [N] marker",
    )
    parser.add_argument(
        "--attention-window",
        default="full",
        help="full or a positive local-attention radius",
    )
    parser.add_argument(
        "--embedding-format",
        choices=EMBEDDING_FORMATS,
        default="learned",
        help=(
            "learned lookup, one-hot token plus abacus position one-hot, or "
            "one-hot token plus absolute position one-hot"
        ),
    )
    parser.add_argument(
        "--segment-indicator",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "add a third one-hot naming the operand a token belongs to; "
            "abacus slots alone cannot separate N's digits from x's"
        ),
    )
    parser.add_argument(
        "--embedding-scale",
        type=float,
        default=1.0,
        help="magnitude of each indicator in the structured formats",
    )
    parser.add_argument(
        "--embedding-trainable",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="let the structured blocks train from their indicator init",
    )
    parser.add_argument(
        "--output-head",
        choices=("tied", "learned"),
        default="tied",
        help="tied reuses the input lookup; structured formats require learned",
    )
    parser.add_argument(
        "--rope",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="apply rotary position encodings (default: enabled)",
    )
    parser.add_argument(
        "--rope-base",
        type=float,
        default=10_000.0,
        help="RoPE frequency base",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, mps, cuda, or an explicit device such as cuda:1",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use torch.compile (default: enabled)",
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
    if args.modulus_count < 0 or args.modulus_count == 1:
        parser.error("--modulus-count must be 0 or at least 2")
    if (
        args.eval_x_per_modulus < 0
        or 0 < args.eval_x_per_modulus < 4
    ):
        parser.error("--eval-x-per-modulus must be 0 or at least 4")
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be positive")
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
    if args.embedding_scale <= 0:
        parser.error("--embedding-scale must be positive")
    if args.rope_base <= 1:
        parser.error("--rope-base must be greater than one")
    if args.embedding_format != "learned" and args.output_head != "learned":
        parser.error(
            "--embedding-format "
            f"{args.embedding_format} requires --output-head learned"
        )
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

    moduli = build_semiprime_pool(
        modulus_bits=args.modulus_bits,
        modulus_count=args.modulus_count,
        seed=args.pool_seed,
    )
    pool_hash = semiprime_pool_hash(moduli)
    batcher = SquareModBatcher(
        moduli,
        args.seed,
        absolute_positions=args.embedding_format == "onehot_absolute",
    )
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
        rope_base=args.rope_base,
        embedding_format=args.embedding_format,
        position_slots=batcher.position_slots,
        segment_slots=batcher.segment_slots if args.segment_indicator else 0,
        embedding_scale=args.embedding_scale,
        embedding_trainable=args.embedding_trainable,
        output_head=args.output_head,
        use_rope=args.rope,
    )
    hyperparameters = {
        "cli": {
            key: value
            for key, value in vars(args).items()
            if key != "db"
        },
        "model": asdict(config),
        "data": {
            "task": "decimal_x_squared_mod_n",
            "prompt": "[N] digits(N) [X] digits(x)",
            "sampling": "uniform_modulus_then_uniform_x",
            "tail_aligned_before_pad": True,
            "semiprime_factorization": "distinct_balanced_primes",
            "modulus_pool": list(moduli),
            "modulus_pool_sha256": pool_hash,
        },
        "embedding": {
            "format": args.embedding_format,
            "position_slots": batcher.position_slots,
            "segment_indicator": args.segment_indicator,
            "indicators_per_token": 3 if args.segment_indicator else 2,
            "position_scheme": (
                "absolute"
                if args.embedding_format == "onehot_absolute"
                else "abacus_place_value_per_number"
            ),
            "scale": args.embedding_scale,
            "trainable": args.embedding_trainable,
            "output_head": args.output_head,
            "rope": args.rope,
            "rope_base": args.rope_base,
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
        "evaluation": {
            "deterministic": True,
            "x_per_modulus": args.eval_x_per_modulus,
            "zero_means_exhaustive": True,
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
            f"attention={config.attention_mode} "
            f"attend_to_bos={config.attend_to_bos} "
            f"window={args.attention_window} "
            f"embedding={config.embedding_format} "
            f"position_slots={config.position_slots} "
            f"segment_slots={config.segment_slots} "
            f"trainable_embedding={config.embedding_trainable} "
            f"head={config.output_head} rope={config.use_rope} "
            f"moduli={len(moduli)} bits={args.modulus_bits} "
            f"pool_sha256={pool_hash[:12]} max_seq_len={config.max_seq_len}"
        )

        model.train()
        running_loss = 0.0
        window_steps = 0
        for step in range(1, args.steps + 1):
            batch = batcher.sample(args.batch_size, device)
            optimizer.zero_grad(set_to_none=True)
            try:
                logits, _ = model(
                    batch.input_ids,
                    attention_mask=batch.attention_mask,
                    position_ids=batch.position_ids,
                    segment_ids=batch.segment_ids,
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
                    position_ids=batch.position_ids,
                    segment_ids=batch.segment_ids,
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
        evaluation = evaluate_deterministically(
            model=model,
            batcher=batcher,
            moduli=moduli,
            x_per_modulus=args.eval_x_per_modulus,
            batch_size=args.eval_batch_size,
            device=device,
        )
        print(
            f"final_exact_accuracy={evaluation['final_exact_accuracy']:.4f} "
            f"unreduced={evaluation['unreduced_exact_accuracy']:.4f} "
            f"reduced={evaluation['reduced_exact_accuracy']:.4f} "
            f"worst_modulus={evaluation['worst_modulus']} "
            f"worst_accuracy="
            f"{evaluation['worst_modulus_exact_accuracy']:.4f} "
            f"evaluation_samples={evaluation['evaluation_samples']}"
        )
        experiment.finish(
            evaluation
            | {
                "device": str(device),
                "compile_succeeded": using_compile,
                "parameter_count": parameter_count,
                "modulus_pool_size": len(moduli),
                "modulus_pool_sha256": pool_hash,
            }
        )


if __name__ == "__main__":
    main()
