"""The frozen BridgeHand2Vec hand embedding: 52-bit hand -> vector. The policy sees hands only through it."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "hand2vec_128.pth"


class HandEncoder(nn.Module):
    """52 -> hidden -> hidden -> embedding, ELU, batch norm without affine parameters."""

    def __init__(self, hidden_dim: int, embedding_dim: int):
        super().__init__()
        self.emb1 = nn.Linear(52, hidden_dim)
        self.emb2 = nn.Linear(hidden_dim, hidden_dim)
        self.emb3 = nn.Linear(hidden_dim, embedding_dim)
        self.act = nn.ELU()
        self.batch_norm = nn.BatchNorm1d(embedding_dim, affine=False)

    def forward(self, hands: torch.Tensor) -> torch.Tensor:
        x = self.act(self.emb1(hands.float()))
        x = self.act(self.emb2(x))
        return self.batch_norm(self.emb3(x))


def load_hand_encoder(path=WEIGHTS) -> HandEncoder:
    """Load the encoder part of a BridgeHand2Vec weights file (the file also holds its trick-prediction head)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    encoder = HandEncoder(state["emb1.weight"].shape[0], state["emb3.weight"].shape[0])
    encoder.load_state_dict({k: v for k, v in state.items() if k.startswith(("emb", "batch_norm"))})
    return encoder.requires_grad_(False).eval()


@torch.no_grad()
def embed(encoder: HandEncoder, hands: np.ndarray) -> torch.Tensor:
    """``(N, 52)`` bool -> ``(N, E)`` float32 embeddings."""
    return encoder(torch.as_tensor(hands, device=encoder.emb1.weight.device))
