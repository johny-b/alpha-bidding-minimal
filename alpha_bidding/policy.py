"""The bidding policy: a small transformer reading (own hand embedding, auction so far) -> 36 call logits.

The auction bits are turned back into the sequence of calls (bit order is the order of the auction).
The hand embedding is the first token; its output feeds the call head.
"""

from dataclasses import asdict, dataclass

import torch
from torch import nn

from .auction import N_CALLS, legal_calls

PAD = N_CALLS  # token ids 0..35 are calls, 36 is padding


@dataclass
class PolicyConfig:
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 5
    dim_feedforward: int = 512
    dropout: float = 0.05


class BiddingTransformer(nn.Module):
    def __init__(self, config: PolicyConfig, hand_dim: int):
        super().__init__()
        self.config = config
        d = config.d_model
        self.tok_emb = nn.Embedding(N_CALLS + 1, d, padding_idx=PAD)
        self.hand_proj = nn.Linear(hand_dim, d)
        self.pos_emb = nn.Embedding(N_CALLS + 1, d)
        layer = nn.TransformerEncoderLayer(d, config.nhead, config.dim_feedforward, config.dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, config.num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_CALLS)

    def forward(self, hand: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
        """``hand`` ``(B, E)``, ``bits`` ``(B, 36)`` -> logits ``(B, 36)``, illegal calls set to -inf."""
        ids = torch.arange(N_CALLS, device=bits.device).expand(len(bits), -1)
        tokens, _ = torch.where(bits > 0.5, ids, PAD + 1).sort(dim=1)  # calls in auction order, then padding
        pad = tokens >= N_CALLS
        length = int((~pad).sum(dim=1).max())
        tokens, pad = tokens.masked_fill(pad, PAD)[:, :length], pad[:, :length]
        x = torch.cat([self.hand_proj(hand).unsqueeze(1), self.tok_emb(tokens)], dim=1)
        x = x + self.pos_emb.weight[: x.size(1)]
        pad = torch.cat([torch.zeros(len(pad), 1, dtype=torch.bool, device=pad.device), pad], dim=1)
        h = self.encoder(x, src_key_padding_mask=pad)
        logits = self.head(self.norm(h[:, 0]))
        return logits.masked_fill(~legal_calls(bits), float("-inf"))


def save_policy(path, policy: BiddingTransformer, **extra) -> None:
    torch.save({"config": asdict(policy.config), "hand_dim": policy.hand_proj.in_features,
                "state": policy.state_dict(), **extra}, path)


def load_policy(path, device="cpu") -> BiddingTransformer:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    policy = BiddingTransformer(PolicyConfig(**ckpt["config"]), ckpt["hand_dim"])
    policy.load_state_dict(ckpt["state"])
    return policy.to(device).eval()
