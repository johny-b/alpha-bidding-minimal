# The natural bidder

A rule-based bidding system for the same game as the policy: North and South bid, the opponents always pass,
nobody is vulnerable, there are no doubles. North calls first; the auction ends at the first pass after a bid,
or after two opening passes. The code is `natural_bidder/rules.py` (`next_bid`); this page states what it does.

The bidder has no built-in meanings (no point counts, no conventions). It learns what its calls show from its
own past auctions, and it values contracts with the BridgeHand2Vec trick network.

## Rounds and the history

The bidder plays in **rounds**. Each round deals new random North-South hands and bids all of them; at the end of
the round the finished auctions (both hands and the auction) join the **history**, a first-in-first-out store of
the last 300,000 auctions. Calls in a round are therefore interpreted with the history of earlier rounds.
The full-size run played 34 rounds of 20,000 deals. The shipped auctions (`data/*.npz`) were bid by the bidder
with the history at the end of that run, without adding those deals to it.

**Hands consistent with the auction.** To guess what partner holds, the bidder takes the history auctions that
began exactly like the current auction and uses partner's hands from them (without repetition if there are
enough; otherwise each once, topped up by random repeats). If no history auction began that way, the last call is
dropped until some do. With an empty history (round 0) the hands are random hands from a fixed pool of 50,000.

**Card repair.** A sampled partner hand comes from another deal, so it may hold some cards of the hand it is
paired with (the bidder's hand, or a sampled hand of the bidder in the STRONG rule). Each such card is moved to
the nearest rank of the same suit that neither hand holds (clashes taken from the highest rank down; ties go to
the lower rank), and the repaired hand is embedded again. If a suit has no room (both hands together would hold
more than 13 cards of it) the sample is left out of the averages. If all samples are left out, all are used.

## Valuing contracts

For a pair of hands the trick network gives the expected number of tricks in each strain. The declarer of a
strain is the player who first bid it, or the player to call if nobody has. The expected number of tricks is
turned into a distribution of tricks with that mean (a discretised normal whose spread is 0.2 x sqrt(m (13 - m))
around its centre m, wider on the side toward 6.5 tricks, with m chosen so that the mean comes out right) and
into the expected score of each of the 35 contracts (non-vulnerable, undoubled; tabulated every 0.05 trick and
interpolated).

The **value** of a contract for the player to call is its expected score averaged over **256** hands of partner
consistent with the auction. The value of passing is the value of the current contract (0 before any bid).

## What a bid means

Every bid carries a tag: **N** natural, **P** natural chosen by the deviation rule, **S** strong, **Q** cue bid.
Whether a bid would be natural, strong or a cue bid follows from the auction alone:

* **Cue bids** exist once both players have bid the same suit naturally (tag N or P; notrump does not count):
  every 4- or 5-level bid in a suit that is not such an agreed suit.
* **The STRONG bid** is the lowest legal bid that is not 3NT, is below 4NT, is in a strain neither player has bid
  naturally, and is not a cue bid. Only a player who has not bid yet (an opening pass does not count), or whose
  previous bid was STRONG, has one.
* **Natural bids**: in each strain, the lowest legal bid that is neither the STRONG bid nor a cue bid.

A STRONG or cue bid as partner's last bid is forcing: the player may not pass (unless it has no natural bid).

## The decision rule

The player to call goes through these rules in order and makes the first call that applies.

1. **CUE.** If cue bids exist and, for at least **30%** of the 256 partner hands, the best legal contract is a
   slam, bid the cheapest cue bid (the 4-level bid of a suit if it is still legal, else the 5-level bid) in a
   non-agreed suit where the hand has a control: ace, king, singleton or void (only ace or void in a suit the
   player has cue-bid before).
2. **STRONG.** If the player has a STRONG bid and the hand is strong. A hand's strength: for each partner hand, the
   best value among one candidate bid per strain (the cheapest bid of the strain above the current contract; for
   the strain of the bid just above the current contract, one level higher), averaged over the partner hands:
   256 for the actual hand. The bar is the 70% quantile of the same strength over **128** hands that this player
   held in history auctions that began exactly like the current one, with **16** partner hands each (hands whose
   16 partner hands were all left out by card repair do not count); if no history auction began exactly like the
   current one, those 128 hands are copies of the actual hand. Bid STRONG if the hand's strength is above the bar.
3. **NATURAL** (with the deviation rule below). Compare passing and the natural bid of each strain: passing scores
   its value, a bid its value minus **10 points per step** of the bid ladder (1C = 1 step ... 7NT = 35 steps).
   Passing is only allowed when partner's last bid was not forcing and no legal non-STRONG bid has a value
   **30 points** or more above passing (or when there is no natural bid at all). Make the best-scoring call
   (ties: passing, then the strains in the order C, D, H, S, NT).
   * **Deviation (P).** If the chosen call is a bid and the player has bid naturally before: take the hand's
     embedding minus the mean embedding of **200** hands this player held in history auctions that began like the
     current one (sampled like partner's hands), and decode it as the average suit lengths of the **10** nearest
     of **5,000,000** random hands (nearest in embedding space). Among the suits that have a natural bid, take the
     longest (ties: the cheaper bid); if its natural bid is cheaper than the chosen bid, bid it instead.
4. **SUPPORT.** If the call so far is a pass, partner's last bid was a natural bid in a suit (it is the current
   contract) and that contract is below game (4 of a major, 5 of a minor): over the 256 partner hands compute
   * the share whose best contract (any strain, any level) is in partner's suit,
   * the share whose best contract in partner's suit is in a higher scoring band than the current contract
     (bands: partscore, game, small slam, grand slam),
   * the average value lost by raising: value of the current contract minus value of the raise.

   Raise partner's suit one level (tag N) if the first share is at least **0.90**, the second at least **0.10**
   and the loss at most **40 points**.

All random choices (sampled hands) use one random number generator, drawn for a whole batch of deals at a time;
with the same seed, the same deals and the same batches the bidder makes the same calls.

## What the bidder does not know or do

No opponents' bidding, no doubles, nobody vulnerable. No human conventions (no Stayman, Blackwood, transfers,
point ranges): a call means whatever the hands that made it in the history had. Contracts are valued with the
trick network's estimate, not with the real double-dummy result. The meanings drift from round to round as the
history changes; with a short history (the tiny run of `2_natural_bidding.py`) the bidder is weaker than the
full-size one.

## Example

Row 41 of `data/boards_test_2k.npz`: North `AJ73.A5.AT7.9842`, South `T654.K94.K54.AQJ`; auction `1C 1D 1S 2S 2NT 3S 4S P`; contract 4S by N.

The numbers below are from one run of the full-size bidder (history of the last 300,000 auctions) on this deal;
the sampled partner hands, and so the numbers, change from run to run, and in this run the auction came out
the same as the shipped one. Values are points (expected score averaged over partner hands); "a - b" is a bid's
value minus its height penalty.

| Call | By | What the bidder saw | Made |
|---|---|---|---|
| 1 | N | STRONG bid 1C: strength 127, bar 120, strong. (NATURAL alone would have bid 1S: 86 - 40 = 46.) | 1C (S) |
| 2 | S | Partner's 1C forces. STRONG bid 1D: strength 168, bar 163, strong. | 1D (S) |
| 3 | N | STRONG bid 1H (North's last bid was STRONG): strength 174, bar 190, not strong. Natural: 1S 143 - 40 = 103, 1NT 128 - 50 = 78, 2C 44 - 60 = -16. | 1S (N) |
| 4 | S | STRONG bid 1NT: strength 155, bar 182, not strong. Passing (155) is not allowed: 4S is worth 205. Natural: 2S 147 - 90 = 57, 2NT 70 - 100 = -30. | 2S (N) |
| 5 | N | Spades are agreed, so 4- and 5-level club, diamond and heart bids are now cue bids; a slam is best for only 5.5% of partner hands. No STRONG bid. Passing (154) is not allowed: 4S is worth 229. Natural: 2NT 94 - 100 = -6, 3S 133 - 140 = -7. Deviation: decoded lengths C 3.5, D 3.5, H 2.2, S 3.8 point to spades, but 3S is not cheaper than 2NT. | 2NT (N) |
| 6 | S | Natural: 3NT 230 - 150 = 80 is best, but the decoded lengths C 3.4, D 2.8, H 3.1, S 3.7 point to spades and 3S is cheaper. | 3S (P) |
| 7 | N | Natural: 4S 241 - 190 = 51, 3NT 145 - 150 = -5 (the natural club, diamond and heart bids are at the 6 level, below them are cue bids). | 4S (N) |
| 8 | S | Passing is worth 133 and allowed (the best other bid, 4NT, is worth 81). | Pass |

Row 48 of `data/boards_test_2k.npz`: North `K5.A52.KQJT7.KJ5`, South `A943.Q.9653.A432`; auction `1C 1S 2D 3D 4D 4H 5D 5S 6D P`; contract 6D by N.

From the same run: after 2D and 3D diamonds are agreed. At call 6 a slam is best for 48% of South's 256 partner
hands (at least 30%), so South cue-bids 4H (singleton queen: a control). North, forced, makes the best natural
call 5D (185 - 220 = -35). At call 8 a slam is best for all of South's partner hands and South cue-bids 5S (spade
ace; 4S is no longer legal), although passing (272) was allowed. North may not pass a cue bid and bids 6D
(75 - 270 = -195, its best natural call); South passes (243, allowed).
