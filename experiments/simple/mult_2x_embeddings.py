#!/usr/bin/env python3
"""Compare token-to-embedding methods on decimal ``N -> 2 * N``.

This is a standalone copy of ``mult_2x.py`` that keeps its data, RoPE,
attention, transformer, optimizer, loss, and stopping rule fixed. Only the
mapping from token IDs to model-width vectors is configurable.

Example:
    uv run python experiments/simple/mult_2x_embeddings.py \
        --embedding-type fourier --fourier-harmonics 2 \
        --batch-size 16 --num-layers 4 --hidden-dim 64 \
        --linear-bias --learning-rate 0.002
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

# Keep direct ``python experiments/simple/mult_2x.py`` execution convenient.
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
NUM_DIGITS = 10
EMBEDDING_TYPES = (
    "learned",
    "one_hot",
    "numeric",
    "binary",
    "thermometer",
    "fourier",
    "helix",
    "rbf",
)
EMBEDDING_PROJECTIONS = ("linear", "fixed")
FEATURE_NORMALIZATIONS = ("l2", "none")
OUTPUT_HEADS = ("embedding", "learned")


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
    embedding_type: str = "learned"
    embedding_projection: str = "linear"
    feature_normalization: str = "l2"
    numeric_degree: int = 3
    fourier_harmonics: int = 2
    helix_pitch: float = 1.0
    rbf_centers: int = 5
    rbf_sigma: float = 0.35
    embedding_scale: float = 1.0
    output_head: str = "embedding"
    rope_base: float = 10_000.0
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
        if self.embedding_type not in EMBEDDING_TYPES:
            raise ValueError("invalid embedding_type")
        if self.embedding_projection not in EMBEDDING_PROJECTIONS:
            raise ValueError("invalid embedding_projection")
        if self.feature_normalization not in FEATURE_NORMALIZATIONS:
            raise ValueError("invalid feature_normalization")
        if self.numeric_degree < 1:
            raise ValueError("numeric_degree must be positive")
        if not 1 <= self.fourier_harmonics <= NUM_DIGITS // 2:
            raise ValueError("fourier_harmonics must be between 1 and 5")
        if self.helix_pitch < 0:
            raise ValueError("helix_pitch must be nonnegative")
        if self.rbf_centers < 2:
            raise ValueError("rbf_centers must be at least 2")
        if self.rbf_sigma <= 0:
            raise ValueError("rbf_sigma must be positive")
        if self.embedding_scale <= 0:
            raise ValueError("embedding_scale must be positive")
        if self.output_head not in OUTPUT_HEADS:
            raise ValueError("invalid output_head")
        if (
            self.embedding_type == "learned"
            and self.embedding_projection != "linear"
        ):
            raise ValueError("learned embedding requires linear projection mode")


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class LearnedTokenEmbedding(nn.Embedding):
    """The original unconstrained learned categorical lookup table."""

    def __init__(self, vocab_size: int, width: int, scale: float) -> None:
        super().__init__(vocab_size, width)
        self.scale = scale
        self.feature_dim = vocab_size

    @property
    def embedding_dtype(self) -> torch.dtype:
        return self.weight.dtype

    def all_embeddings(self) -> Tensor:
        return self.weight * self.scale

    def forward(self, input_ids: Tensor) -> Tensor:
        return F.embedding(input_ids, self.all_embeddings())


def digit_feature_table(config: ModelConfig) -> Tensor:
    """Build fixed analytic features for all special and digit tokens."""

    if config.vocab_size != DIGIT_OFFSET + NUM_DIGITS:
        raise ValueError(
            "structured embeddings require the 7-special + 10-digit vocabulary"
        )
    if config.embedding_type == "one_hot":
        return torch.eye(config.vocab_size, dtype=torch.float32)

    digits = torch.arange(NUM_DIGITS, dtype=torch.float32)
    centered = (digits - 4.5) / 4.5
    digit_indicator = torch.ones((NUM_DIGITS, 1), dtype=torch.float32)

    if config.embedding_type == "numeric":
        digit_features = torch.cat(
            (
                digit_indicator,
                torch.stack(
                    [
                        centered**degree
                        for degree in range(1, config.numeric_degree + 1)
                    ],
                    dim=1,
                ),
            ),
            dim=1,
        )
    elif config.embedding_type == "binary":
        bit_positions = torch.arange(4, dtype=torch.long)
        bits = (
            (digits.long()[:, None] >> bit_positions[None, :]) & 1
        ).float()
        digit_features = torch.cat((digit_indicator, 2.0 * bits - 1.0), dim=1)
    elif config.embedding_type == "thermometer":
        thresholds = torch.arange(1, NUM_DIGITS, dtype=torch.float32)
        thermometer = 2.0 * (digits[:, None] >= thresholds[None, :]).float() - 1.0
        digit_features = torch.cat((digit_indicator, thermometer), dim=1)
    elif config.embedding_type in ("fourier", "helix"):
        angle = 2.0 * math.pi * digits / NUM_DIGITS
        harmonics: list[Tensor] = []
        for frequency in range(1, config.fourier_harmonics + 1):
            harmonics.append(torch.cos(frequency * angle))
            # The Nyquist sine is zero at all integer digit positions.
            if frequency != NUM_DIGITS // 2:
                harmonics.append(torch.sin(frequency * angle))
        components = [digit_indicator, torch.stack(harmonics, dim=1)]
        if config.embedding_type == "helix":
            components.insert(1, (config.helix_pitch * centered)[:, None])
        digit_features = torch.cat(components, dim=1)
    elif config.embedding_type == "rbf":
        centers = torch.linspace(-1.0, 1.0, config.rbf_centers)
        radial = torch.exp(
            -0.5
            * ((centered[:, None] - centers[None, :]) / config.rbf_sigma) ** 2
        )
        digit_features = torch.cat((digit_indicator, radial), dim=1)
    else:
        raise ValueError(f"unsupported structured embedding: {config.embedding_type}")

    # Special tokens remain independently identifiable, while all digits share
    # the selected numeric feature system.
    feature_dim = DIGIT_OFFSET + digit_features.shape[1]
    table = torch.zeros((config.vocab_size, feature_dim), dtype=torch.float32)
    table[:DIGIT_OFFSET, :DIGIT_OFFSET] = torch.eye(
        DIGIT_OFFSET, dtype=torch.float32
    )
    table[DIGIT_OFFSET:, DIGIT_OFFSET:] = digit_features
    if config.feature_normalization == "l2":
        table = F.normalize(table, p=2.0, dim=1)
    return table


class FeatureTokenEmbedding(nn.Module):
    """Map analytic token features to model width without a learned lookup."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        features = digit_feature_table(config)
        self.feature_dim = features.shape[1]
        self.width = config.hidden_dim
        self.scale = config.embedding_scale
        self.projection_mode = config.embedding_projection
        self.register_buffer("features", features)
        if self.projection_mode == "linear":
            self.projection: nn.Linear | None = nn.Linear(
                self.feature_dim,
                self.width,
                bias=False,
            )
            self.register_buffer("fixed_embeddings", torch.empty(0))
        else:
            self.projection = None
            repeats = math.ceil(self.width / self.feature_dim)
            expanded = features.repeat(1, repeats)[:, : self.width]
            expanded = F.normalize(expanded, p=2.0, dim=1)
            # Match the expected norm of a width-D N(0, 0.02) lookup row.
            expanded = expanded * (0.02 * math.sqrt(self.width))
            self.register_buffer("fixed_embeddings", expanded)

    @property
    def embedding_dtype(self) -> torch.dtype:
        if self.projection is not None:
            return self.projection.weight.dtype
        return self.fixed_embeddings.dtype

    def all_embeddings(self) -> Tensor:
        if self.projection is not None:
            embeddings = self.projection(self.features)
        else:
            embeddings = self.fixed_embeddings
        return embeddings * self.scale

    def forward(self, input_ids: Tensor) -> Tensor:
        return F.embedding(input_ids, self.all_embeddings())


TokenEmbedding = LearnedTokenEmbedding | FeatureTokenEmbedding


def build_token_embedding(config: ModelConfig) -> TokenEmbedding:
    if config.embedding_type == "learned":
        return LearnedTokenEmbedding(
            config.vocab_size,
            config.hidden_dim,
            config.embedding_scale,
        )
    return FeatureTokenEmbedding(config)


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

        # Position zero is the BOS-like [N] marker in this experiment.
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
        self.token_embedding = build_token_embedding(config)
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
        if config.output_head == "embedding":
            if isinstance(self.token_embedding, LearnedTokenEmbedding):
                # Preserve the original model's coupled lookup and vocabulary
                # head.
                self.lm_head.weight = self.token_embedding.weight
            else:
                # Structured embeddings provide their tied output table
                # functionally, so the temporary independently initialized
                # weight must not become trainable model state.
                self.lm_head.register_parameter("weight", None)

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
    ) -> tuple[Tensor, None]:
        if attention_mask is None:
            attention_mask = input_ids != TOKEN_IDS["PAD"]
        seq_len = input_ids.shape[1]
        cos = self.rope_cos[:, :, :seq_len].to(
            dtype=self.token_embedding.embedding_dtype
        )
        sin = self.rope_sin[:, :, :seq_len].to(
            dtype=self.token_embedding.embedding_dtype
        )

        x = self.token_embedding(input_ids)
        for block in self.blocks:
            x = block(x, attention_mask, cos, sin)
        x = self.final_norm(x)
        if self.config.output_head == "learned":
            logits = self.lm_head(x)
        else:
            logits = F.linear(
                x,
                self.token_embedding.all_embeddings(),
                self.lm_head.bias,
            )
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
        # Sample the decimal width uniformly so short examples remain common.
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
            (batch_size, self.max_seq_len), -100, dtype=torch.long
        )
        labels[answer_mask] = (
            answer_digits[answer_mask] + DIGIT_OFFSET
        )

        # Match collate_squaring_mod: align each answer to the unpadded
        # prompt's final positions. These indices are not given to the model.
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
        description="Compare token embeddings on decimal 2*N."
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
        default="manual",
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
        "--embedding-type",
        choices=EMBEDDING_TYPES,
        default="learned",
        help="token-to-vector representation; learned reproduces mult_2x.py",
    )
    parser.add_argument(
        "--embedding-projection",
        choices=EMBEDDING_PROJECTIONS,
        default="linear",
        help="train a feature projection or use fixed expanded features",
    )
    parser.add_argument(
        "--feature-normalization",
        choices=FEATURE_NORMALIZATIONS,
        default="l2",
        help="normalize analytic feature rows before projection",
    )
    parser.add_argument("--numeric-degree", type=int, default=3)
    parser.add_argument("--fourier-harmonics", type=int, default=2)
    parser.add_argument("--helix-pitch", type=float, default=1.0)
    parser.add_argument("--rbf-centers", type=int, default=5)
    parser.add_argument("--rbf-sigma", type=float, default=0.35)
    parser.add_argument("--embedding-scale", type=float, default=1.0)
    parser.add_argument(
        "--output-head",
        choices=OUTPUT_HEADS,
        default="embedding",
        help="tie logits to token geometry or learn an independent classifier",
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
        help="allow attention to position zero, the BOS-like [N] marker",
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
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.num_layers < 1 or args.hidden_dim < 1 or args.num_heads < 1:
        parser.error("--num-layers, --hidden-dim, and --num-heads must be positive")
    if args.hidden_dim % args.num_heads:
        parser.error("--hidden-dim must be divisible by --num-heads")
    if (args.hidden_dim // args.num_heads) % 2:
        parser.error("attention head dimension must be even for RoPE")
    if args.embedding_type == "learned" and args.embedding_projection != "linear":
        parser.error("--embedding-type learned requires --embedding-projection linear")
    if args.numeric_degree < 1:
        parser.error("--numeric-degree must be positive")
    if not 1 <= args.fourier_harmonics <= NUM_DIGITS // 2:
        parser.error("--fourier-harmonics must be between 1 and 5")
    if args.helix_pitch < 0:
        parser.error("--helix-pitch must be nonnegative")
    if args.rbf_centers < 2:
        parser.error("--rbf-centers must be at least 2")
    if args.rbf_sigma <= 0:
        parser.error("--rbf-sigma must be positive")
    if args.embedding_scale <= 0:
        parser.error("--embedding-scale must be positive")
    if not 1 <= args.digits <= 18:
        parser.error("--digits must be between 1 and 18")
    if args.attention_window != "full":
        try:
            parsed_window = int(args.attention_window)
        except ValueError:
            parser.error("--attention-window must be full or a positive integer")
        if parsed_window < 1:
            parser.error("--attention-window must be full or a positive integer")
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
        embedding_type=args.embedding_type,
        embedding_projection=args.embedding_projection,
        feature_normalization=args.feature_normalization,
        numeric_degree=args.numeric_degree,
        fourier_harmonics=args.fourier_harmonics,
        helix_pitch=args.helix_pitch,
        rbf_centers=args.rbf_centers,
        rbf_sigma=args.rbf_sigma,
        embedding_scale=args.embedding_scale,
        output_head=args.output_head,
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
        embedding_parameter_count = sum(
            parameter.numel()
            for parameter in eager_model.token_embedding.parameters()
        )
        print(
            f"device={device} compiled={using_compile} "
            f"parameters={parameter_count:,} layers={config.num_layers} "
            f"hidden_dim={config.hidden_dim} heads={config.num_heads} "
            f"linear_bias={config.linear_bias} "
            f"embedding={config.embedding_type} "
            f"embedding_projection={config.embedding_projection} "
            f"embedding_features={eager_model.token_embedding.feature_dim} "
            f"embedding_parameters={embedding_parameter_count} "
            f"embedding_scale={config.embedding_scale:g} "
            f"output_head={config.output_head} "
            f"attention={config.attention_mode} "
            f"attend_to_bos={config.attend_to_bos} "
            f"window={args.attention_window} max_digits={args.digits}"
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
                "embedding_type": config.embedding_type,
                "embedding_projection": config.embedding_projection,
                "embedding_feature_dim": eager_model.token_embedding.feature_dim,
                "embedding_parameter_count": embedding_parameter_count,
                "output_head": config.output_head,
            }
        )


if __name__ == "__main__":
    main()
