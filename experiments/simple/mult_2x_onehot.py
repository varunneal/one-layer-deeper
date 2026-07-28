#!/usr/bin/env python3
"""``mult_2x.py`` with one-hot token embeddings and a tunable RoPE base.

This copy holds the data generator, target alignment, transformer body,
optimizer, and stopping rule of ``mult_2x.py`` fixed and adds two knobs:

- ``--embedding-type onehot`` replaces the learned ``vocab x hidden`` lookup
  with fixed standard-basis vectors ``scale * e_i``, and
  ``--embedding-type gaussian`` replaces them with those same one-hot rows
  smoothed by a Gaussian kernel of width ``--embedding-sigma``. Both require
  ``hidden_dim >= vocab_size`` and are frozen unless ``--no-freeze-embedding``
  is passed.
- ``--rope-base`` exposes the RoPE frequency base that ``mult_2x.py`` pins at
  10,000.

``--embedding-type learned --output-head tied --rope-base 10000`` reproduces
``mult_2x.py`` exactly at the same seed.

Example:
    uv run python experiments/simple/mult_2x_onehot.py \
        --embedding-type onehot --output-head learned --rope-base 10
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
    rope_base: float = 10_000.0
    norm_eps: float = 1e-6
    embedding_type: str = "learned"
    embedding_scale: float = 1.0
    embedding_sigma: float = 1.0
    gaussian_spread: str = "compact"
    freeze_embedding: bool = True
    output_head: str = "tied"

    def __post_init__(self) -> None:
        if self.hidden_dim % self.num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if (self.hidden_dim // self.num_heads) % 2:
            raise ValueError("attention head dimension must be even for RoPE")
        if self.attention_mode not in ("causal", "bidirectional", "mixed"):
            raise ValueError("invalid attention_mode")
        if self.attention_window is not None and self.attention_window < 1:
            raise ValueError("attention_window must be positive when provided")
        if self.embedding_type not in ("learned", "onehot", "gaussian"):
            raise ValueError("invalid embedding_type")
        if self.output_head not in ("tied", "learned"):
            raise ValueError("invalid output_head")
        if self.gaussian_spread not in ("compact", "full"):
            raise ValueError("invalid gaussian_spread")
        if self.embedding_type != "learned" and self.hidden_dim < self.vocab_size:
            raise ValueError(
                "structured embeddings need hidden_dim >= vocab_size"
            )
        if self.embedding_scale <= 0:
            raise ValueError("embedding_scale must be positive")
        if self.embedding_sigma <= 0:
            raise ValueError("embedding_sigma must be positive")
        if self.rope_base <= 1:
            raise ValueError("rope_base must be greater than one")


def structured_embedding_rows(config: ModelConfig) -> Tensor:
    """Build the fixed ``vocab_size x hidden_dim`` input vectors.

    ``onehot`` places standard-basis vectors on the first ``vocab_size``
    coordinates. ``gaussian`` convolves those indicators with a Gaussian
    kernel along the coordinate axis and renormalizes, so neighbouring token
    ids share coordinates and the ``embedding_sigma -> 0`` limit recovers the
    one-hot rows exactly. Digit ids are contiguous, so this gives digits an
    ordinal similarity structure that one-hot rows lack.
    """

    coordinates = torch.arange(config.hidden_dim, dtype=torch.float32)
    if config.gaussian_spread == "full":
        centers = torch.linspace(
            0.0, float(config.hidden_dim - 1), config.vocab_size
        )
    else:
        centers = torch.arange(config.vocab_size, dtype=torch.float32)

    if config.embedding_type == "onehot":
        rows = (coordinates[None, :] == centers[:, None]).float()
    else:
        distances = coordinates[None, :] - centers[:, None]
        rows = torch.exp(-0.5 * (distances / config.embedding_sigma) ** 2)
        rows = rows / rows.norm(dim=-1, keepdim=True)
    return config.embedding_scale * rows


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
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_dim)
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

        # Replace the learned lookup with fixed structured vectors. The random
        # draw above is kept so the learned control stays bit-for-bit identical
        # to mult_2x.py at the same seed.
        if config.embedding_type != "learned":
            with torch.no_grad():
                self.token_embedding.weight.copy_(
                    structured_embedding_rows(config)
                )
            if config.freeze_embedding:
                self.token_embedding.weight.requires_grad_(False)

        # Coupled input embedding and vocabulary head.
        if config.output_head == "tied":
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
    ) -> tuple[Tensor, None]:
        if attention_mask is None:
            attention_mask = input_ids != TOKEN_IDS["PAD"]
        seq_len = input_ids.shape[1]
        cos = self.rope_cos[:, :, :seq_len].to(dtype=self.token_embedding.weight.dtype)
        sin = self.rope_sin[:, :, :seq_len].to(dtype=self.token_embedding.weight.dtype)

        x = self.token_embedding(input_ids)
        for block in self.blocks:
            x = block(x, attention_mask, cos, sin)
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
        description="Train a tiny Transformer to predict decimal 2*N."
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
        choices=("learned", "onehot", "gaussian"),
        default="onehot",
        help=(
            "learned lookup table, fixed standard-basis one-hot vectors, or "
            "one-hot vectors smoothed by a Gaussian kernel"
        ),
    )
    parser.add_argument(
        "--embedding-scale",
        type=float,
        default=1.0,
        help="length of each fixed embedding row",
    )
    parser.add_argument(
        "--embedding-sigma",
        type=float,
        default=1.0,
        help="Gaussian kernel width in coordinates, for --embedding-type gaussian",
    )
    parser.add_argument(
        "--gaussian-spread",
        choices=("compact", "full"),
        default="compact",
        help=(
            "compact centers tokens on the first vocab_size coordinates; "
            "full spreads them evenly across hidden_dim"
        ),
    )
    parser.add_argument(
        "--freeze-embedding",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep structured embeddings fixed instead of training them",
    )
    parser.add_argument(
        "--output-head",
        choices=("tied", "learned"),
        default="tied",
        help="tie the vocabulary head to the embedding or learn it separately",
    )
    parser.add_argument(
        "--rope-base",
        type=float,
        default=10_000.0,
        help="RoPE frequency base; mult_2x.py pins this at 10000",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=256,
        help="post-check batch size; does not affect training or timing",
    )
    parser.add_argument(
        "--eval-batches",
        type=int,
        default=10,
        help="number of post-check batches",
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
    if not 1 <= args.digits <= 18:
        parser.error("--digits must be between 1 and 18")
    if args.embedding_scale <= 0:
        parser.error("--embedding-scale must be positive")
    if args.embedding_sigma <= 0:
        parser.error("--embedding-sigma must be positive")
    if args.rope_base <= 1:
        parser.error("--rope-base must be greater than one")
    if args.eval_batch_size < 1 or args.eval_batches < 1:
        parser.error("--eval-batch-size and --eval-batches must be positive")
    if args.embedding_type != "learned" and args.hidden_dim < VOCAB_SIZE:
        parser.error(
            f"--embedding-type {args.embedding_type} needs "
            f"--hidden-dim >= {VOCAB_SIZE}"
        )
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
        attention_mode=args.attention_mode,
        attend_to_bos=args.attend_to_bos,
        attention_window=(
            None
            if args.attention_window == "full"
            else int(args.attention_window)
        ),
        rope_base=args.rope_base,
        embedding_type=args.embedding_type,
        embedding_scale=args.embedding_scale,
        embedding_sigma=args.embedding_sigma,
        gaussian_spread=args.gaussian_spread,
        freeze_embedding=args.freeze_embedding,
        output_head=args.output_head,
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
        trainable_parameter_count = sum(
            parameter.numel()
            for parameter in eager_model.parameters()
            if parameter.requires_grad
        )
        print(
            f"device={device} compiled={using_compile} "
            f"parameters={parameter_count:,} "
            f"trainable={trainable_parameter_count:,} "
            f"layers={config.num_layers} "
            f"hidden_dim={config.hidden_dim} heads={config.num_heads} "
            f"linear_bias={config.linear_bias} "
            f"embedding={config.embedding_type} "
            f"embedding_scale={config.embedding_scale} "
            f"embedding_sigma={config.embedding_sigma} "
            f"gaussian_spread={config.gaussian_spread} "
            f"freeze_embedding={config.freeze_embedding} "
            f"output_head={config.output_head} "
            f"rope_base={config.rope_base:g} "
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

        # The post-check runs eagerly at its own batch size so a larger
        # diagnostic sample does not trigger a second compilation.
        eager_model.eval()
        eval_batcher = DoubleBatcher(args.digits, args.seed + 1)
        total_exact = 0.0
        eval_batches = args.eval_batches
        with torch.no_grad():
            for _ in range(eval_batches):
                batch = eval_batcher(args.eval_batch_size, device)
                logits, _ = eager_model(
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
                "evaluation_samples": eval_batches * args.eval_batch_size,
                "device": str(device),
                "compile_succeeded": using_compile,
                "parameter_count": parameter_count,
                "trainable_parameter_count": trainable_parameter_count,
                "embedding_type": config.embedding_type,
                "embedding_sigma": config.embedding_sigma,
                "gaussian_spread": config.gaussian_spread,
                "output_head": config.output_head,
                "rope_base": config.rope_base,
            }
        )


if __name__ == "__main__":
    main()
