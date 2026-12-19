"""The models: one encoder, different heads.

Every model encodes the pair jointly as <cls> A <sep> B <sep> with DeBERTa-v3-large
and reads the final <cls> state h (the bi-encoder encodes A and B separately). The
heads turn h into relation logits:

    single-head          MLP(h) -> 7 logits
    single-head-linear   Linear(h) -> 7 logits
    primitive-only       MLP(h) -> 4 primitive logits u, decoded as M u
    primitive-only-bce   the same network, trained on the four primitives directly
    dual-head            single-head and primitive-only side by side on the same h;
                         the 7-way head predicts, the decoded head is auxiliary
    dual-head-linear     the dual head with two linear heads
    hierarchical         p(bucket) * p(relation | bucket), five coarse buckets
    bi-encoder           the dual head on [u; v; u - v; |u - v|; u * v] of separately
                         encoded A and B
    frozen-probe         the dual head on an encoder that is not trained

M is the 7 x 4 matrix of signatures (relations.SIGNATURE). Decoding the primitives
as softmax(M u) is the distribution of four independent bits with probabilities
sigmoid(u_k), conditioned on the bits forming one of the seven valid signatures.

MLP = Dropout, Linear(1024, 256), GELU, Dropout, Linear(256, k), dropout 0.2.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, PretrainedConfig

from ..relations import NUM_RELATIONS, SIGNATURE

BOTTLENECK = 256
DROPOUT = 0.2
SIGNATURE_MATRIX = torch.tensor(SIGNATURE, dtype=torch.float)          # (7, 4)

# The hierarchical model's buckets: same claim, one implies the other,
# contradictory, incompatible, neutral.
BUCKET_OF = (0, 1, 1, 2, 3, 4, 4)
NUM_BUCKETS = 5


@dataclass
class Output:
    relation_logits: torch.Tensor                      # (B, 7): the prediction
    decoded_logits: Optional[torch.Tensor] = None      # (B, 7): M u of a primitive head
    primitive_logits: Optional[torch.Tensor] = None    # (B, 4): u


def mlp(n_in: int, n_out: int) -> nn.Module:
    return nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(n_in, BOTTLENECK), nn.GELU(),
                         nn.Dropout(DROPOUT), nn.Linear(BOTTLENECK, n_out))


def linear(n_in: int, n_out: int) -> nn.Module:
    return nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(n_in, n_out))


class CrossEncoder(nn.Module):
    """The encoder and the <cls> pooling every model shares."""

    def __init__(self, base_model: Union[str, PretrainedConfig]):
        super().__init__()
        # base_model is the pretrained encoder (a name or directory), or only its config
        # when the weights come from a trained model's state dict (load()).
        # .float(): the checkpoint is stored in fp16, and fp16 DeBERTa-v3 attention
        # overflows; training runs in bf16 autocast instead.
        if isinstance(base_model, PretrainedConfig):
            self.encoder = AutoModel.from_config(base_model).float()
        else:
            self.encoder = AutoModel.from_pretrained(base_model).float()
        self.hidden = self.encoder.config.hidden_size
        self.register_buffer("signatures", SIGNATURE_MATRIX.clone(), persistent=False)

    def encode(self, input_ids, attention_mask, token_type_ids=None) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                           token_type_ids=token_type_ids)
        return out.last_hidden_state[:, 0]

    def decode(self, u: torch.Tensor) -> torch.Tensor:
        return u.float() @ self.signatures.t()

    def forward(self, input_ids, attention_mask, token_type_ids=None) -> Output:
        return self.heads(self.encode(input_ids, attention_mask, token_type_ids))

    def heads(self, h: torch.Tensor) -> Output:
        raise NotImplementedError


class SingleHead(CrossEncoder):
    def __init__(self, base_model: str, head=mlp):
        super().__init__(base_model)
        self.relation_head = head(self.hidden, NUM_RELATIONS)

    def heads(self, h):
        return Output(self.relation_head(h))


class PrimitiveOnly(CrossEncoder):
    def __init__(self, base_model: str):
        super().__init__(base_model)
        self.primitive_head = mlp(self.hidden, 4)

    def heads(self, h):
        u = self.primitive_head(h)
        return Output(self.decode(u), primitive_logits=u)


class DualHead(CrossEncoder):
    def __init__(self, base_model: str, head=mlp, features: int = 1):
        super().__init__(base_model)
        self.relation_head = head(features * self.hidden, NUM_RELATIONS)
        self.primitive_head = head(features * self.hidden, 4)

    def heads(self, h):
        return Output(self.relation_head(h), decoded_logits=self.decode(self.primitive_head(h)))


class Hierarchical(CrossEncoder):
    """log p(r) = log p(bucket(r)) + log p(r | bucket(r)); the second factor is a
    softmax of the relation head's logits within the bucket."""

    def __init__(self, base_model: str):
        super().__init__(base_model)
        self.bucket_head = mlp(self.hidden, NUM_BUCKETS)
        self.relation_head = mlp(self.hidden, NUM_RELATIONS)
        bucket_of = torch.tensor(BUCKET_OF)
        member = torch.zeros(NUM_BUCKETS, NUM_RELATIONS, dtype=torch.bool)
        member[bucket_of, torch.arange(NUM_RELATIONS)] = True
        self.register_buffer("bucket_of", bucket_of, persistent=False)
        self.register_buffer("member", member, persistent=False)

    def heads(self, h):
        z = self.relation_head(h).float()                                    # (B, 7)
        log_bucket = torch.log_softmax(self.bucket_head(h).float(), -1)      # (B, 5)
        within = z.unsqueeze(1).expand(-1, NUM_BUCKETS, -1).masked_fill(
            ~self.member, torch.finfo(z.dtype).min)
        log_norm = torch.logsumexp(within, dim=2)                            # (B, 5)
        idx = self.bucket_of.expand(z.size(0), -1)
        return Output(z - log_norm.gather(1, idx) + log_bucket.gather(1, idx))


class BiEncoder(DualHead):
    """A and B encoded separately (inputs of shape (B, 2, L))."""

    def __init__(self, base_model: str):
        super().__init__(base_model, features=5)

    def forward(self, input_ids, attention_mask, token_type_ids=None) -> Output:
        n, _, length = input_ids.shape
        flat = lambda t: None if t is None else t.reshape(2 * n, length)
        pooled = self.encode(flat(input_ids), flat(attention_mask), flat(token_type_ids))
        u, v = pooled.view(n, 2, -1).unbind(1)
        return self.heads(torch.cat([u, v, u - v, (u - v).abs(), u * v], dim=-1))


class FrozenProbe(DualHead):
    """The dual head on an encoder whose weights are not trained (and whose
    dropout is off)."""

    def __init__(self, base_model: str):
        super().__init__(base_model)
        self.encoder.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self


ARCHITECTURES = {
    "single-head": lambda base: SingleHead(base),
    "single-head-linear": lambda base: SingleHead(base, head=linear),
    "primitive-only": PrimitiveOnly,
    "primitive-only-bce": PrimitiveOnly,
    "dual-head": lambda base: DualHead(base),
    "dual-head-linear": lambda base: DualHead(base, head=linear),
    "hierarchical": Hierarchical,
    "bi-encoder": BiEncoder,
    "frozen-probe": FrozenProbe,
}


def build(arch: str, base_model: Union[str, PretrainedConfig]) -> CrossEncoder:
    return ARCHITECTURES[arch](base_model)


def encoder_config(config: dict) -> Optional[PretrainedConfig]:
    """The encoder's config stored in a run's config.json ("encoder"), if it is there."""
    if "encoder" not in config:
        return None
    enc = dict(config["encoder"])
    return AutoConfig.for_model(enc.pop("model_type"), **enc)


def load_weights(run_dir) -> dict:
    """The state dict of a trained model: model.safetensors (the released models) or
    model.pt (a run of train.py)."""
    run_dir = Path(run_dir)
    if (run_dir / "model.safetensors").exists():
        from safetensors.torch import load_file
        return load_file(run_dir / "model.safetensors")
    return torch.load(run_dir / "model.pt", map_location="cpu")


def load(run_dir, base_model: str) -> tuple[CrossEncoder, dict]:
    """A trained model from its run directory (config.json, model.safetensors or
    model.pt). If config.json carries the encoder's config, the pretrained encoder is
    not needed (its weights come from the state dict anyway)."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    model = build(config["arch"], encoder_config(config) or base_model)
    model.load_state_dict(load_weights(run_dir))
    return model, config
