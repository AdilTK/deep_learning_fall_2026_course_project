"""Four-block attention heads for predicting pathology answers and scoring choices."""

from __future__ import annotations

import hashlib

import torch
from torch import nn


def stream_seed(seed: int, name: str) -> int:
    """Derive a reproducible random stream for a named part of training."""
    digest = hashlib.sha256(f"pathology-vqa-v1:{seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


B1 = "B1_M_TF4"
B2 = "B2_P_TF4"
EXPECTED_COUNTS = {B1: 20759553, B2: 20575385}


def _architecture(value: str) -> str:
    aliases = {
        "B1": B1,
        "B2": B2,
        "B1-M-TF4-s0": B1,
        "B2-P-TF4-s0": B2,
        "joint_qa_option_scorer": B1,
        "fixed_3225_classifier": B2,
    }
    value = aliases.get(value, value)
    if value not in EXPECTED_COUNTS:
        raise ValueError("Unknown B1/B2 architecture")
    return value


class FusionBlock(nn.Module):
    """Attend to question tokens and image regions with residual connections."""

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(512, eps=1e-5)
        self.norm2 = nn.LayerNorm(512, eps=1e-5)
        self.norm3 = nn.LayerNorm(512, eps=1e-5)
        self.self_attention = nn.MultiheadAttention(512, 8, dropout=dropout, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(512, 8, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(512, 2048),
            nn.GELU(approximate="none"),
            nn.Dropout(dropout),
            nn.Linear(2048, 512),
        )
        self.self_dropout = nn.Dropout(dropout)
        self.cross_dropout = nn.Dropout(dropout)
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, visual: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        invalid = ~valid.unsqueeze(-1)
        u = self.norm1(h)
        attention = self.self_attention(u, u, u, key_padding_mask=~valid, need_weights=False)[0]
        h = (h + self.self_dropout(attention)).masked_fill(invalid, 0)
        u = self.norm2(h)
        attention = self.cross_attention(u, visual, visual, need_weights=False)[0]
        h = (h + self.cross_dropout(attention)).masked_fill(invalid, 0)
        return (h + self.ffn_dropout(self.ffn(self.norm3(h)))).masked_fill(invalid, 0)


class TokenFusionModel(nn.Module):
    """Score PathMMU options or classify PathVQA answers from frozen CONCH features."""

    def __init__(
        self,
        architecture: str = B1,
        seed: int = 0,
        attention_dropout: float = 0.1,
        residual_dropout: float = 0.1,
        ffn_intermediate_dropout: float = 0.1,
        head_dropout: float = 0.2,
        classes: int = 3225,
    ) -> None:
        super().__init__()
        self.architecture = _architecture(architecture)
        self.seed = int(seed)
        self.attention_dropout = float(attention_dropout)
        self.residual_dropout = float(residual_dropout)
        self.ffn_intermediate_dropout = float(ffn_intermediate_dropout)
        self.head_dropout = float(head_dropout)

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(stream_seed(seed, "init:b12:construction"))

            def adapter(width: int) -> nn.Sequential:
                return nn.Sequential(nn.Linear(width, 512), nn.LayerNorm(512, eps=1e-5))

            self.image_token_adapter = adapter(768)
            self.question_token_adapter = adapter(768)
            self.global_image_adapter = adapter(512)
            self.global_question_adapter = adapter(512)
            self.blocks = nn.ModuleList([FusionBlock(attention_dropout) for _ in range(4)])
            for block in self.blocks:
                block.self_dropout.p = block.cross_dropout.p = block.ffn_dropout.p = (
                    residual_dropout
                )
                block.ffn[2].p = ffn_intermediate_dropout
            self.final_norm = nn.LayerNorm(512, eps=1e-5)
            if self.architecture == B1:
                self.answer_adapter = adapter(512)
                self.joint_adapter = adapter(512)
                self.scorer = nn.Sequential(
                    nn.Linear(4096, 512),
                    nn.GELU(approximate="none"),
                    nn.Dropout(head_dropout),
                    nn.Linear(512, 1),
                )
            else:
                self.classifier = nn.Sequential(
                    nn.Linear(1536, 512),
                    nn.GELU(approximate="none"),
                    nn.Dropout(head_dropout),
                    nn.Linear(512, classes),
                )
        self._initialize()

    def _initialize(self) -> None:
        def xavier(tensor: torch.Tensor, name: str) -> None:
            name = "b12:" + name
            seed = stream_seed(self.seed, "init:" + name)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                nn.init.xavier_uniform_(tensor, gain=1.0)

        for name, module in self.named_modules():
            if isinstance(module, nn.MultiheadAttention):
                for tag, tensor in zip(("q", "k", "v"), module.in_proj_weight.chunk(3, dim=0)):
                    xavier(tensor, name + ".in_proj_weight." + tag)
                nn.init.zeros_(module.in_proj_bias)
            elif isinstance(module, nn.Linear):
                xavier(module.weight, name + ".weight")
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def parameter_counts(self) -> dict:
        groups = {}
        for name, p in self.named_parameters():
            if p.requires_grad:
                group = (
                    ".".join(name.split(".")[:2])
                    if name.startswith("blocks.")
                    else name.split(".")[0]
                )
                groups[group] = groups.get(group, 0) + p.numel()
        return {"total": sum(groups.values()), "modules": groups, "architecture": self.architecture}

    @staticmethod
    def _finite_float(value: torch.Tensor, shape: tuple[int, ...], name: str) -> None:
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(shape):
            raise ValueError(f"{name} must have shape {shape}")
        if value.dtype != torch.float32 or not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must contain finite float32 values")

    def encode_fusion(
        self, image_tokens: torch.Tensor, question_tokens: torch.Tensor, question_mask: torch.Tensor
    ) -> torch.Tensor:
        if question_tokens.ndim != 3:
            raise ValueError("question_tokens must be [B,T,768]")
        b, t, _ = question_tokens.shape
        self._finite_float(image_tokens, (b, 196, 768), "image_tokens")
        self._finite_float(question_tokens, (b, t, 768), "question_tokens")
        if (
            question_mask.dtype != torch.bool
            or question_mask.shape != (b, t)
            or not bool(question_mask.any(1).all())
        ):
            raise ValueError("question_mask must be bool [B,T] with a valid token in every row")
        visual = self.image_token_adapter(image_tokens)
        h = self.question_token_adapter(question_tokens).masked_fill(
            ~question_mask.unsqueeze(-1), 0
        )
        for block in self.blocks:
            h = block(h, visual, question_mask)
        h = self.final_norm(h).masked_fill(~question_mask.unsqueeze(-1), 0)
        return h.sum(1) / question_mask.sum(1, keepdim=True)

    def forward(
        self,
        image_tokens: torch.Tensor,
        question_tokens: torch.Tensor,
        question_mask: torch.Tensor,
        global_image: torch.Tensor,
        global_question: torch.Tensor,
        candidates: torch.Tensor | None = None,
        joint_features: torch.Tensor | None = None,
        candidate_mask: torch.Tensor | None = None,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        b = len(question_tokens)
        self._finite_float(global_image, (b, 512), "global_image")
        self._finite_float(global_question, (b, 512), "global_question")
        f = self.encode_fusion(image_tokens, question_tokens, question_mask)
        z, q = (
            self.global_image_adapter(global_image),
            self.global_question_adapter(global_question),
        )
        if self.architecture == B2:
            if any(x is not None for x in (candidates, joint_features, candidate_mask)):
                raise ValueError("B2 has no answer/joint input branch")
            return self.classifier(torch.cat((f, z, q), dim=-1))
        if candidates is None or candidates.ndim != 3:
            raise ValueError("B1 candidates must be [B,K,512]")
        k = candidates.shape[1]
        self._finite_float(candidates, (b, k, 512), "candidates")
        self._finite_float(joint_features, (b, k, 512), "joint_features")
        if (
            candidate_mask is None
            or candidate_mask.dtype != torch.bool
            or candidate_mask.shape != (b, k)
            or not bool((candidate_mask.sum(1) >= 2).all())
        ):
            raise ValueError(
                "B1 requires a bool candidate mask with at least two valid options per row"
            )
        chunk = k if chunk_size is None else chunk_size
        if chunk < 1:
            raise ValueError("Candidate chunk size must be positive")
        pieces = []
        for start in range(0, k, chunk):
            a = self.answer_adapter(candidates[:, start : start + chunk])
            c = self.joint_adapter(joint_features[:, start : start + chunk])
            count = a.shape[1]
            ff, zz, qq = [x.unsqueeze(1).expand(-1, count, -1) for x in (f, z, q)]
            h = torch.cat((ff, zz, qq, a, zz * a, qq * a, c, zz * c), dim=-1)
            pieces.append(self.scorer(h).squeeze(-1))
        return torch.cat(pieces, dim=1).masked_fill(~candidate_mask, -torch.inf)

    def forward_batch(
        self, batch: dict[str, torch.Tensor], chunk_size: int | None = None
    ) -> torch.Tensor:
        return self(
            batch["image_tokens"],
            batch["question_tokens"],
            batch["question_mask"],
            batch["global_image"],
            batch["global_question"],
            batch.get("candidates"),
            batch.get("joint_features"),
            batch.get("candidate_mask"),
            chunk_size,
        )


def make_optimizer(model: TokenFusionModel, settings: dict | None = None) -> torch.optim.AdamW:
    if not isinstance(model, TokenFusionModel):
        raise TypeError("Only the fresh TF4 head may enter this optimizer")
    settings = settings or {}
    owners = dict(model.named_modules())
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        owner_name, _, role = name.rpartition(".")
        owner = owners[owner_name]
        if (isinstance(owner, nn.Linear) and role == "weight") or (
            isinstance(owner, nn.MultiheadAttention) and role == "in_proj_weight"
        ):
            decay.append(p)
        elif (
            isinstance(owner, nn.LayerNorm)
            or (isinstance(owner, nn.Linear) and role == "bias")
            or (isinstance(owner, nn.MultiheadAttention) and role == "in_proj_bias")
        ):
            no_decay.append(p)
        else:
            raise ValueError(f"Unspecified TF4 optimizer parameter role: {name}")
    actual = [id(p) for p in decay + no_decay]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Optimizer parameter groups are not disjoint and exhaustive")
    return torch.optim.AdamW(
        [
            {
                "params": decay,
                "weight_decay": settings.get(
                    "matrix_weight_decay", settings.get("weight_decay_matrix", 0.01)
                ),
            },
            {
                "params": no_decay,
                "weight_decay": settings.get(
                    "bias_norm_weight_decay", settings.get("weight_decay_bias_and_layernorm", 0.0)
                ),
            },
        ],
        lr=settings.get("peak_lr", 0.0001),
        betas=tuple(settings.get("betas", (0.9, 0.999))),
        eps=settings.get("eps", 1e-8),
        fused=False,
        foreach=False,
    )
