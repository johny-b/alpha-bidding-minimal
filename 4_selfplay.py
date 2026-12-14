"""Step 4: reinforcement learning by self-play, starting from the imitation checkpoint.

Each step draws a batch of training boards (each under a random relabelling of the suits), lets North and South
bid them by sampling calls from the policy, and scores every final contract by its expected score under the board's
double-dummy trick distribution. Policy gradient: the advantage of an auction is its score minus the score of the
policy's own first-choice auction on the same board (divided by the batch's standard deviation); an entropy bonus
keeps the policy exploring at first and fades out to zero.

    python 4_selfplay.py         # -> checkpoints/selfplay.pt
"""

import argparse
import math
import os
import time

import numpy as np
import torch

from alpha_bidding.auction import expected_score
from alpha_bidding.boards import Boards, BoardTensors
from alpha_bidding.hand_encoder import load_hand_encoder
from alpha_bidding.policy import load_policy, save_policy
from alpha_bidding.rollout import evaluate, greedy_auctions, sampled_auctions

parser = argparse.ArgumentParser()
parser.add_argument("--boards", default="data/boards_10k.npz")
parser.add_argument("--test", default="data/boards_test_2k.npz")
parser.add_argument("--init", default="checkpoints/imitation.pt")
parser.add_argument("--out", default="checkpoints/selfplay.pt")
parser.add_argument("--steps", type=int, default=2000)  # the full-size runs: 500,000 to 1,000,000
parser.add_argument("--batch-size", type=int, default=128)  # the full-size runs: 4096
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--lr-final", type=float, default=1e-6)
parser.add_argument("--entropy", type=float, default=0.15, help="entropy bonus at step 0, zero after half the steps")
parser.add_argument("--eval-every", type=int, default=250)
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--device", default="cpu")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)

encoder = load_hand_encoder()
train = BoardTensors(Boards.load(args.boards), encoder, args.device)
test = BoardTensors(Boards.load(args.test), encoder, args.device)
policy = load_policy(args.init, args.device)
optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.05)
print(f"step 0: held-out IMP loss {evaluate(policy, test)['imp_loss']:.3f}")
start = time.time()
for step in range(1, args.steps + 1):
    progress = step / args.steps
    for group in optimizer.param_groups:  # cosine decay of the learning rate
        group["lr"] = args.lr_final + (args.lr - args.lr_final) * 0.5 * (1 + math.cos(math.pi * progress))
    entropy_coef = args.entropy * max(0.0, 1 - 2 * progress)

    n_emb, s_emb, probs, _ = train.sample(args.batch_size, rng)
    policy.train()  # dropout on while sampling
    bits, log_prob, entropy = sampled_auctions(policy, n_emb, s_emb)
    score = expected_score(bits, probs)
    policy.eval()
    baseline = expected_score(greedy_auctions(policy, n_emb, s_emb), probs)
    advantage = score - baseline
    advantage = advantage / advantage.std().clamp(min=1.0)
    loss = -(advantage * log_prob).mean() - entropy_coef * entropy.mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()

    if step % args.eval_every == 0 or step == args.steps:
        result = evaluate(policy, test)
        print(f"step {step}: held-out IMP loss {result['imp_loss']:.3f}  score {result['score']:+.1f}  "
              f"passed out {result['passed_out']:.3f}  training score {score.mean():+.1f}  "
              f"({time.time() - start:.0f}s)")

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
save_policy(args.out, policy)
print(f"saved {args.out}")
