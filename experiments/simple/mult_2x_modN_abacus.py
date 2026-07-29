#!/usr/bin/env python3
"""Train a tiny Transformer to map ``[N] N [X] x`` to ``(2 * x) mod N``.

Each modulus is sampled from a deterministic, precomputed pool of semiprimes,
and ``x`` is sampled uniformly from ``[0, N)``. Outputs use the benchmark's
separate-input/output layout: each answer is aligned to the final non-padding
positions of its own prompt, not to the padded batch width.

This variant adds an abacus-style input representation. With
``--embedding abacus`` every input vector is the sum of two one-hot rows inside
the residual width: a vocabulary one-hot on dimensions ``[0, VOCAB_SIZE)`` and a
*relative* position one-hot on dimensions ``[VOCAB_SIZE, VOCAB_SIZE + slots)``.
The relative index restarts at every number, so a digit's slot is its decimal
place value rather than its offset in the flattened prompt. ``N`` and ``x`` are
therefore column-aligned exactly as they would be on an abacus, and each answer
digit is read out at the ``x`` digit that shares its place value. Remaining
residual dimensions start at zero.

Three controls share the file so every arm runs from one source snapshot:
``--embedding learned`` reproduces the original learned-embedding baseline,
``--embedding onehot`` keeps the vocabulary one-hot but drops the position
channel, and ``--embedding absolute`` keeps the position channel but indexes it
by flattened sequence position instead of restarting at each number.

The defaults are the configuration measured as best in
``mult_2x_modN_abacus.notes.md``, so a bare run reproduces the winning arm:
abacus embeddings, untied head, RoPE retained, 12 layers, hidden 64, 4 heads,
no linear bias, full bidirectional attention, Adam at 2e-3, batch 16, over the
4-6 digit semiprime pool where the representation actually pays off. Two
defaults differ from ``mult_2x_modN.py`` on purpose: ``--modulus-bits`` is
``14,15,16,17`` with a 128-modulus cap rather than the original 3-4 digit pool,
and evaluation is deterministic-capped because that pool is far too large to
evaluate exhaustively. Pass ``--modulus-bits 10,11,12,13 --modulus-count 0
--eval-x-per-modulus 0`` to run the original task, where abacus and the learned
baseline tie.

Example:
    uv run python experiments/simple/mult_2x_modN_abacus.py --tag abacus_repro

    uv run python experiments/simple/mult_2x_modN_abacus.py \
        --embedding learned --output-head learned --tag matched_control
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


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    max_seq_len: int
    num_position_slots: int
    num_layers: int = 12
    hidden_dim: int = 64
    num_heads: int = 4
    linear_bias: bool = False
    attention_mode: str = "bidirectional"
    attend_to_bos: bool = True
    attention_window: int | None = None
    rope_base: float = 10_000.0
    norm_eps: float = 1e-6
    embedding: str = "abacus"
    embedding_trainable: bool = True
    output_head: str = "learned"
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
        if self.embedding not in ("abacus", "absolute", "onehot", "learned"):
            raise ValueError("invalid embedding")
        if self.output_head not in ("tied", "learned"):
            raise ValueError("invalid output_head")
        if self.num_position_slots < 1:
            raise ValueError("num_position_slots must be positive")
        required = self.vocab_size + self.uses_position_slots * (
            self.num_position_slots
        )
        if self.embedding != "learned" and self.hidden_dim < required:
            raise ValueError(
                "one-hot embeddings need hidden_dim >= "
                f"{required} (vocab {self.vocab_size} + "
                f"{self.num_position_slots} position slots)"
            )

    @property
    def uses_position_slots(self) -> bool:
        return self.embedding in ("abacus", "absolute")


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
        self.use_rope = config.use_rope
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
        if self.use_rope:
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


class OneHotEmbedding(nn.Module):
    """Vocabulary one-hot, optionally plus a disjoint position one-hot.

    Row ``t`` of the token table is ``e_t`` and row ``p`` of the position table
    is ``e_{vocab_size + p}``, so every input vector starts as exactly two ones
    inside an otherwise zero residual stream. Both tables are ordinary
    parameters, so the pattern is an initialization unless it is frozen.
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        num_position_slots: int,
        hidden_dim: int,
        trainable: bool,
        use_position: bool,
    ) -> None:
        super().__init__()
        self.use_position = use_position
        token_weight = torch.zeros(vocab_size, hidden_dim)
        token_weight[torch.arange(vocab_size), torch.arange(vocab_size)] = 1.0
        self.token_weight = nn.Parameter(token_weight, requires_grad=trainable)
        if use_position:
            position_slots = torch.arange(num_position_slots)
            position_weight = torch.zeros(num_position_slots, hidden_dim)
            position_weight[position_slots, vocab_size + position_slots] = 1.0
            self.position_weight = nn.Parameter(
                position_weight, requires_grad=trainable
            )

    @property
    def weight(self) -> Tensor:
        """Vocabulary table, exposed for optional output-head tying."""

        return self.token_weight

    def forward(self, input_ids: Tensor, position_ids: Tensor) -> Tensor:
        embedded = F.embedding(input_ids, self.token_weight)
        if not self.use_position:
            return embedded
        return embedded + F.embedding(position_ids, self.position_weight)


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding_mode = config.embedding
        if config.embedding != "learned":
            self.token_embedding = OneHotEmbedding(
                vocab_size=config.vocab_size,
                num_position_slots=config.num_position_slots,
                hidden_dim=config.hidden_dim,
                trainable=config.embedding_trainable,
                use_position=config.uses_position_slots,
            )
        else:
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

        if config.output_head == "tied":
            # Coupled input embedding and vocabulary head.
            self.lm_head.weight = self.token_embedding.weight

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
    ) -> tuple[Tensor, None]:
        if attention_mask is None:
            attention_mask = input_ids != TOKEN_IDS["PAD"]
        seq_len = input_ids.shape[1]
        cos = self.rope_cos[:, :, :seq_len].to(
            dtype=self.token_embedding.weight.dtype
        )
        sin = self.rope_sin[:, :, :seq_len].to(
            dtype=self.token_embedding.weight.dtype
        )

        if self.embedding_mode == "learned":
            x = self.token_embedding(input_ids)
        else:
            if position_ids is None:
                raise ValueError("one-hot embeddings require position_ids")
            x = self.token_embedding(input_ids, position_ids)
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
    labels: Tensor
    target_positions: Tensor
    moduli: Tensor
    xs: Tensor
    wrapped: Tensor


class DoubleModBatcher:
    """Generate ``2*x mod N`` examples from a fixed semiprime pool."""

    def __init__(
        self,
        moduli: tuple[int, ...],
        seed: int,
        *,
        position_scheme: str = "relative_lsd",
    ) -> None:
        if not moduli:
            raise ValueError("the modulus pool cannot be empty")
        if max(moduli).bit_length() > 59:
            raise ValueError("moduli must use at most 59 bits")
        if position_scheme not in (
            "relative_lsd",
            "relative_msd",
            "absolute",
            "none",
        ):
            raise ValueError(f"unknown position_scheme: {position_scheme}")
        self.position_scheme = position_scheme
        self.moduli = torch.tensor(moduli, dtype=torch.long)
        self.max_digits = len(str(max(moduli)))
        self.max_seq_len = 2 + 2 * self.max_digits
        # Relative schemes use digit slots ``[0, max_digits)`` plus one shared
        # slot for the ``[N]`` and ``[X]`` markers and for padding.
        self.marker_position_slot = self.max_digits
        self.num_position_slots = {
            "relative_lsd": self.max_digits + 1,
            "relative_msd": self.max_digits + 1,
            "absolute": self.max_seq_len,
            "none": 1,
        }[position_scheme]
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
        answers = (2 * xs).remainder(moduli)
        wrapped = 2 * xs >= moduli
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
        input_ids[:, 0] = TOKEN_IDS["N"]
        n_positions = 1 + digit_offsets[None, :].expand(batch_size, -1)
        input_ids[row_indices[n_mask], n_positions[n_mask]] = (
            n_digits[n_mask] + DIGIT_OFFSET
        )

        marker_positions = 1 + n_lengths
        input_ids[torch.arange(batch_size), marker_positions] = TOKEN_IDS["X"]
        x_positions = (
            2 + n_lengths[:, None] + digit_offsets[None, :]
        )
        input_ids[row_indices[x_mask], x_positions[x_mask]] = (
            x_digits[x_mask] + DIGIT_OFFSET
        )

        # Relative, per-number position slots. Digits are written most
        # significant first, so ``length - 1 - offset`` is the decimal place
        # value: units share slot 0 across N, x, and the answer read-out.
        if self.position_scheme == "absolute":
            position_ids = (
                torch.arange(self.max_seq_len)[None, :]
                .expand(batch_size, -1)
                .clone()
            )
        elif self.position_scheme == "none":
            position_ids = torch.zeros(
                (batch_size, self.max_seq_len), dtype=torch.long
            )
        else:
            position_ids = torch.full(
                (batch_size, self.max_seq_len),
                self.marker_position_slot,
                dtype=torch.long,
            )
            if self.position_scheme == "relative_lsd":
                n_slots = (
                    n_lengths[:, None] - 1 - digit_offsets[None, :]
                ).clamp_min(0)
                x_slots = (
                    x_lengths[:, None] - 1 - digit_offsets[None, :]
                ).clamp_min(0)
            else:
                n_slots = digit_offsets[None, :].expand(batch_size, -1)
                x_slots = digit_offsets[None, :].expand(batch_size, -1)
            position_ids[row_indices[n_mask], n_positions[n_mask]] = n_slots[
                n_mask
            ]
            position_ids[row_indices[x_mask], x_positions[x_mask]] = x_slots[
                x_mask
            ]

        prompt_lengths = 2 + n_lengths + x_lengths
        sequence_positions = torch.arange(self.max_seq_len)
        attention_mask = (
            sequence_positions[None, :] < prompt_lengths[:, None]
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
            labels=labels.to(device),
            target_positions=target_positions.to(device),
            moduli=moduli.to(device),
            xs=xs.to(device),
            wrapped=wrapped.to(device),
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
    batcher: DoubleModBatcher,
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
    wrapped_correct = 0
    wrapped_examples = 0
    unwrapped_correct = 0
    unwrapped_examples = 0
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
            )
            answer_logits = gather_answer_logits(
                logits, batch.target_positions
            )
            exact_rows = exact_rows_from_logits(
                answer_logits, batch.labels
            )

            exact_cpu = exact_rows.to(device="cpu")
            wrapped_cpu = batch.wrapped.to(device="cpu")
            moduli_cpu = batch.moduli.to(device="cpu")
            total_correct += int(exact_cpu.sum().item())
            total_examples += exact_cpu.numel()
            wrapped_correct += int(exact_cpu[wrapped_cpu].sum().item())
            wrapped_examples += int(wrapped_cpu.sum().item())
            unwrapped_correct += int(exact_cpu[~wrapped_cpu].sum().item())
            unwrapped_examples += int((~wrapped_cpu).sum().item())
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
    return {
        "final_exact_accuracy": total_correct / total_examples,
        "unwrapped_exact_accuracy": (
            unwrapped_correct / unwrapped_examples
        ),
        "wrapped_exact_accuracy": wrapped_correct / wrapped_examples,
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
        description="Train a tiny Transformer to predict decimal (2*x) mod N."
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
        default=(14, 15, 16, 17),
        help=(
            "comma-separated semiprime bit widths (default: 14,15,16,17, the "
            "4-6 digit pool where the abacus representation wins; the original "
            "mult_2x_modN.py task is 10,11,12,13)"
        ),
    )
    parser.add_argument(
        "--modulus-count",
        type=int,
        default=128,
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
        default=256,
        help=(
            "0 for exhaustive evaluation, or at least 4 deterministic x values; "
            "the default pool is far too large to evaluate exhaustively"
        ),
    )
    parser.add_argument("--eval-batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--tag",
        default="manual",
        help="non-functional label used to group research runs",
    )
    parser.add_argument(
        "--embedding",
        choices=("abacus", "absolute", "onehot", "learned"),
        default="abacus",
        help=(
            "abacus one-hot token+per-number relative position; absolute swaps "
            "in flattened sequence positions; onehot drops the position "
            "channel entirely; learned is the original baseline"
        ),
    )
    parser.add_argument(
        "--abacus-align",
        choices=("lsd", "msd"),
        default="lsd",
        help="relative slot 0 is the units digit (lsd) or the leading digit",
    )
    parser.add_argument(
        "--embedding-trainable",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="let the abacus one-hot tables train away from their init",
    )
    parser.add_argument(
        "--output-head",
        choices=("auto", "tied", "learned"),
        default="auto",
        help="auto ties the head for learned embeddings and frees it otherwise",
    )
    parser.add_argument(
        "--rope",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="apply rotary position encodings inside attention",
    )
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument(
        "--linear-bias",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="use learnable biases in all linear layers (default: disabled)",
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
    position_scheme = {
        "abacus": f"relative_{args.abacus_align}",
        "absolute": "absolute",
        "onehot": "none",
        "learned": "none",
    }[args.embedding]
    batcher = DoubleModBatcher(
        moduli, args.seed, position_scheme=position_scheme
    )
    output_head = args.output_head
    if output_head == "auto":
        output_head = "tied" if args.embedding == "learned" else "learned"
    config = ModelConfig(
        vocab_size=VOCAB_SIZE,
        max_seq_len=batcher.max_seq_len,
        num_position_slots=batcher.num_position_slots,
        embedding=args.embedding,
        embedding_trainable=args.embedding_trainable,
        output_head=output_head,
        use_rope=args.rope,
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
    )
    hyperparameters = {
        "cli": {
            key: value
            for key, value in vars(args).items()
            if key != "db"
        },
        "model": asdict(config),
        "data": {
            "task": "decimal_2x_mod_n",
            "prompt": "[N] digits(N) [X] digits(x)",
            "sampling": "uniform_modulus_then_uniform_x",
            "tail_aligned_before_pad": True,
            "position_slots": batcher.num_position_slots,
            "position_scheme": position_scheme,
            "semiprime_factorization": "distinct_balanced_primes",
            "modulus_pool": list(moduli),
            "modulus_pool_sha256": pool_hash,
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
            [
                parameter
                for parameter in eager_model.parameters()
                if parameter.requires_grad
            ],
            lr=args.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=device.type == "cuda",
        )
        parameter_count = sum(
            parameter.numel() for parameter in eager_model.parameters()
        )
        trainable_parameters = sum(
            parameter.numel()
            for parameter in eager_model.parameters()
            if parameter.requires_grad
        )
        print(
            f"embedding={config.embedding} positions={position_scheme} "
            f"head={config.output_head} rope={config.use_rope} "
            f"embedding_trainable={config.embedding_trainable} "
            f"position_slots={config.num_position_slots} "
            f"trainable_parameters={trainable_parameters:,}"
        )
        print(
            f"device={device} compiled={using_compile} "
            f"parameters={parameter_count:,} layers={config.num_layers} "
            f"hidden_dim={config.hidden_dim} heads={config.num_heads} "
            f"attention={config.attention_mode} "
            f"attend_to_bos={config.attend_to_bos} "
            f"window={args.attention_window} "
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
            f"unwrapped={evaluation['unwrapped_exact_accuracy']:.4f} "
            f"wrapped={evaluation['wrapped_exact_accuracy']:.4f} "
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
                "trainable_parameter_count": trainable_parameters,
                "embedding": config.embedding,
                "output_head": config.output_head,
                "use_rope": config.use_rope,
                "position_scheme": position_scheme,
                "modulus_pool_size": len(moduli),
                "modulus_pool_sha256": pool_hash,
            }
        )


if __name__ == "__main__":
    main()
