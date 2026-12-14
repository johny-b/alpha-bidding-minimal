# alpha_bidding (minimal)

A bridge bidding policy for a North-South pair, learned in two stages: first it imitates a rule-based natural
bidding system, then it improves by self-play, scored on double-dummy results. This is a small, readable version
of the method with a tiny example that runs on a laptop CPU.

The game: North and South bid; the opponents always pass; nobody is vulnerable. The final contract is scored by
its expected score over 100 random layouts of the East-West cards, each solved double dummy. A policy's result on
a board is its IMP loss: the IMPs between its contract and the best contract for that board.

```bash
pip install -r requirements.txt

python 1_get_boards.py         # look at the boards
python 2_natural_bidding.py    # the natural bidder bids random deals    -> data/natural_auctions.npz
python 3_imitation.py          # imitate the natural auctions            -> checkpoints/imitation.pt
python 4_selfplay.py           # self-play from the imitation            -> checkpoints/selfplay.pt
python 5_bid.py checkpoints/selfplay.pt AKT9.KT87532.Q4. QJ.A9.AKJ32.KQJ8
python 5_bid.py checkpoints/selfplay.pt --evaluate
```

**1. Boards.** `data/boards_10k.npz` (training) and `data/boards_test_2k.npz` (held out): North and South hands,
the trick distribution for every declarer and strain, and the natural bidder's auction for each deal.
`python 1_get_boards.py --generate 100` makes new boards with the [endplay](https://github.com/dominicprice/endplay)
double-dummy solver (a few seconds per board); they have no natural auction, so they can be used for self-play and
evaluation.

**2. Natural bidding.** A rule-based system with no built-in conventions: it learns what its calls mean from its
own earlier auctions and values contracts with a trick-predicting network. Its rules: [RULES.md](RULES.md). The
shipped auctions come from the full-size run (34 rounds x 20,000 deals, a history of 300,000 auctions); the tiny
run (3 rounds x 200 deals, about 8 minutes) gives a weaker bidder. Step 3 uses the shipped auctions unless
given `--auctions data/natural_auctions.npz`.

**3. Imitation.** A transformer reads the bidder's own hand and the auction so far and learns to predict the
natural bidder's next call. Hands enter only through the frozen [BridgeHand2Vec](https://github.com/johny-b/BridgeHand2Vec)
embedding (`weights/hand2vec_128.pth` is `model_128_256_1024.pth` from that repository).

**4. Self-play.** Policy gradient (REINFORCE). Each step both players sample their calls on a batch of training
boards; the reward is the expected score of the final contract minus the score of the policy's own first-choice
auction on the same board. An entropy bonus keeps exploration up early on and fades to zero halfway through.

**What to expect** from steps 3-5 with the defaults (seeds fixed, 4 CPU threads, about 13 minutes), IMP loss
on the 2,000 held-out boards:

| | IMP loss |
|---|---|
| natural bidder (shipped auctions) | 1.92 |
| after imitation | 2.21 |
| after self-play | 1.79 |

**Scaling up.** Every setting is a command-line option with its default at the top of each script; add
`--device cuda` for a GPU. The full-size runs used about 1.2 million solved boards, the larger network
(`--d-model 256 --layers 6`; 8 heads and feed-forward width 1024 follow from the width: 4.8M parameters),
batch size 4096 and 500,000 to 1,000,000 self-play steps (`--lr 1e-4`); they reach a held-out IMP loss of
about 1.1.

**Not included:** the large board set, the full-size training code (speed-ups, resuming, logging) and a variant
of the entropy bonus used in the full-size runs.
