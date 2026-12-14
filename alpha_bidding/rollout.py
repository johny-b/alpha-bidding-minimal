"""Playing auctions with the policy, and scoring them.

North calls on even turns, South on odd turns. The policy only runs on the auctions still open.
"""

import torch

from .auction import MAX_CALLS, PASS, Auctions, expected_score, highest_bid, imps


def play(n_emb: torch.Tensor, s_emb: torch.Tensor, choose) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a batch of auctions; ``choose(rows, hand, bits)`` returns the calls of the open auctions ``rows``.
    Returns (final auction bits, number of calls per auction)."""
    auctions = Auctions(len(n_emb), n_emb.device)
    n_calls = torch.zeros(len(n_emb), dtype=torch.long, device=n_emb.device)
    for turn in range(MAX_CALLS):
        active = ~auctions.done
        rows = active.nonzero(as_tuple=True)[0]
        if len(rows) == 0:
            break
        hand = (n_emb if turn % 2 == 0 else s_emb)[rows]
        call = torch.zeros_like(n_calls).index_copy(0, rows, choose(rows, hand, auctions.bits[rows]))
        auctions.step(call, active)
        n_calls += active.long()
    return auctions.bits, n_calls


@torch.no_grad()
def greedy_auctions(policy, n_emb: torch.Tensor, s_emb: torch.Tensor) -> torch.Tensor:
    """The policy's first-choice auction (highest-logit call at every turn)."""
    return play(n_emb, s_emb, lambda rows, hand, bits: policy(hand, bits).argmax(dim=-1))[0]


def sampled_auctions(policy, n_emb: torch.Tensor, s_emb: torch.Tensor):
    """Auctions with every call sampled from the policy. Returns the auction bits and, per auction, the summed
    log-probability of its calls and the mean entropy of its decisions (both differentiable)."""
    log_prob = torch.zeros(len(n_emb), device=n_emb.device)
    entropy = torch.zeros_like(log_prob)

    def choose(rows, hand, bits):
        nonlocal log_prob, entropy
        dist = torch.distributions.Categorical(logits=policy(hand, bits))
        call = dist.sample()
        log_prob = log_prob.index_add(0, rows, dist.log_prob(call))
        entropy = entropy.index_add(0, rows, dist.entropy())
        return call

    bits, n_calls = play(n_emb, s_emb, choose)
    return bits, log_prob, entropy / n_calls


def imp_loss(bits: torch.Tensor, probs: torch.Tensor, best: torch.Tensor) -> torch.Tensor:
    """Per board: IMPs lost by the auction's contract against the best contract (best expected score)."""
    return imps(best - expected_score(bits, probs)).float()


@torch.no_grad()
def evaluate(policy, boards, batch_size: int = 1000) -> dict[str, float]:
    """First-choice auctions on all boards (dropout off): mean IMP loss, expected score, pass-out rate."""
    was_training = policy.training
    policy.eval()
    n_emb, s_emb, probs, best = boards.batch()
    bits = torch.cat([greedy_auctions(policy, n_emb[i : i + batch_size], s_emb[i : i + batch_size])
                      for i in range(0, len(probs), batch_size)])
    policy.train(was_training)
    return {"imp_loss": float(imp_loss(bits, probs, best).mean()),
            "score": float(expected_score(bits, probs).mean()),
            "passed_out": float((highest_bid(bits) == PASS).float().mean())}
