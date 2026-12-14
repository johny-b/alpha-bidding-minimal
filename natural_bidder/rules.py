"""The natural bidder: a rule-based bidding system (the rules in plain words: RULES.md).

Every bid carries a tag giving its meaning: STRONG (S), NATURAL (N),
POSITIVE DEVIATION (P, a natural bid chosen by the PD rule) or CUE (Q).
Hands are evaluated with BridgeHand2Vec (:mod:`.valuation`); hands a
player could hold for an auction prefix are drawn from a FIFO history of
the system's own past auctions (:class:`HandHistory`); :func:`next_bid`
implements the rules for a batch of decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from alpha_bidding.auction import N_CALLS as N_ACTIONS
from alpha_bidding.auction import PASS, Auctions, bidder, highest_bid
from alpha_bidding.hand_encoder import HandEncoder

from .card_repair import PACKED_BYTES, PairRepair, masked_mean, pack_cards, unpack_cards
from .valuation import N_LEVELS, N_STRAINS, ContractValuer, bidder_declares, closest_skipping_candidates, encode_hands

STRONG, NATURAL, PD, CUE = 0, 1, 2, 3
TAG_LETTERS = "SNPQ"
NO_TAG = -1

BIDS = torch.arange(1, N_ACTIONS)  # 1..35
BID_STRAIN = (BIDS - 1) % N_STRAINS
BID_LEVEL = (BIDS - 1) // N_STRAINS + 1
BID_1NT, BID_3NT, BID_4NT = 5, 15, 20
CUE_LEVEL_SUIT = (BID_STRAIN < 4) & ((BID_LEVEL == 4) | (BID_LEVEL == 5))  # 4C..4S, 5C..5S
KEY_WEIGHTS = 1 << np.arange(N_ACTIONS, dtype=np.int64)  # auction bits -> integer prefix key


def random_deals(n_pairs: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``n_pairs`` uniformly random (N, S) hand pairs, ``(n_pairs, 52)`` bool each."""
    perms = rng.random((n_pairs, 52), dtype=np.float32).argsort(axis=1)
    n_hands = np.zeros((n_pairs, 52), dtype=bool)
    s_hands = np.zeros((n_pairs, 52), dtype=bool)
    rows = np.arange(n_pairs)[:, None]
    n_hands[rows, perms[:, :13]] = True
    s_hands[rows, perms[:, 13:26]] = True
    return n_hands, s_hands


class HandHistory:
    """Ring buffer of (N embedding, S embedding, final auction) rows, indexed by every auction prefix.

    The embedding dimension is the fallback pool's (``(P, E)`` encoded random hands). The cards of every
    hand are kept too (packed, 7 bytes per hand; ``fallback_cards`` ``(P, 52)`` for the pool) for the card
    repair (:meth:`sample_with_cards`).

    :meth:`sample` draws hands of one side from the rows whose auction passed
    through a given prefix. If no row did, the last call is dropped (repeatedly);
    with an empty history the hands come from a fixed pool of random hands.
    """

    def __init__(self, capacity: int, fallback_pool: np.ndarray, fallback_cards: np.ndarray) -> None:
        self.capacity = capacity
        self.hands = np.zeros((2, capacity, fallback_pool.shape[1]), dtype=np.float32)  # [side, row]
        self.cards = np.zeros((2, capacity, PACKED_BYTES), dtype=np.uint8)  # [side, row], np.packbits of 52 bits
        self.auctions = np.zeros((capacity, N_ACTIONS), dtype=np.uint8)
        self.n_filled = 0
        self.next_write = 0
        self.prefix_rows: dict[int, np.ndarray] = {}
        self.fallback_pool = fallback_pool
        self.fallback_cards = pack_cards(fallback_cards)

    def __len__(self) -> int:
        return self.n_filled

    def add(self, n_emb: np.ndarray, s_emb: np.ndarray, auctions: np.ndarray, n_cards: np.ndarray, s_cards: np.ndarray):
        """Append rows (overwriting the oldest ones once full) and rebuild the prefix index.

        ``n_cards``/``s_cards``: ``(N, 52)`` bool hands of the rows.
        """
        assert len(n_emb) == len(s_emb) == len(auctions) == len(n_cards) == len(s_cards)
        n = min(len(auctions), self.capacity)
        rows = (self.next_write + np.arange(n)) % self.capacity
        self.hands[0, rows], self.hands[1, rows] = n_emb[-n:], s_emb[-n:]
        self.cards[0, rows], self.cards[1, rows] = pack_cards(n_cards[-n:]), pack_cards(s_cards[-n:])
        self.auctions[rows] = auctions[-n:] > 0
        self.next_write = (self.next_write + n) % self.capacity
        self.n_filled = min(self.n_filled + n, self.capacity)
        self.reindex()

    def reindex(self) -> None:
        """Rebuild the prefix index over the filled rows; each prefix lists its rows in ring order."""
        # Prefix keys of every row: the empty prefix, then one per set bit (bits are set in index order).
        bits = self.auctions[: self.n_filled]
        set_rows, set_cols = np.nonzero(bits)
        keys = np.concatenate(
            [np.zeros(self.n_filled, np.int64), np.cumsum(bits * KEY_WEIGHTS, axis=1)[set_rows, set_cols]]
        )
        row_ids = np.concatenate([np.arange(self.n_filled), set_rows])
        order = np.lexsort((row_ids, keys))
        keys, row_ids = keys[order], row_ids[order]
        starts = np.flatnonzero(np.diff(keys)) + 1
        self.prefix_rows = dict(zip(keys[np.r_[0, starts]].tolist(), np.split(row_ids, starts), strict=True))

    @property
    def n_prefixes(self) -> int:
        return len(self.prefix_rows)

    def sample(
        self, keys: list[int], side: np.ndarray, n: int, rng: np.random.Generator, anchor: np.ndarray | None = None
    ) -> np.ndarray:
        """``(k, n, E)`` hands of ``side[i]`` for auction prefix ``keys[i]``.

        With ``anchor``, a row whose exact prefix is not in the history gets ``n`` copies of ``anchor[i]``.
        """
        return self._sample(keys, side, n, rng, anchor, None, with_cards=False)[0]

    def sample_with_cards(
        self,
        keys: list[int],
        side: np.ndarray,
        n: int,
        rng: np.random.Generator,
        anchor: np.ndarray | None = None,
        anchor_cards: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`sample` (same hands, same random numbers) plus their cards, ``(k, n, 7)`` packed uint8.

        ``anchor_cards``: ``(k, 7)`` packed cards of ``anchor``.
        """
        if anchor is not None and anchor_cards is None:
            raise ValueError("anchor needs anchor_cards")
        out, cards = self._sample(keys, side, n, rng, anchor, anchor_cards, with_cards=True)
        assert cards is not None
        return out, cards

    def _sample(
        self,
        keys: list[int],
        side: np.ndarray,
        n: int,
        rng: np.random.Generator,
        anchor: np.ndarray | None,
        anchor_cards: np.ndarray | None,
        with_cards: bool,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        out = np.empty((len(keys), n, self.hands.shape[2]), dtype=np.float32)
        cards = np.empty((len(keys), n, PACKED_BYTES), dtype=np.uint8) if with_cards else None
        for i, key in enumerate(keys):
            rows = self.prefix_rows.get(key)
            if rows is None and anchor is not None:
                out[i] = anchor[i]
                if cards is not None:
                    cards[i] = anchor_cards[i]
                continue
            while rows is None and key:
                key &= ~(1 << (key.bit_length() - 1))  # drop the last call
                rows = self.prefix_rows.get(key)
            if rows is None:
                pool_rows = rng.integers(0, len(self.fallback_pool), size=n)
                out[i] = self.fallback_pool[pool_rows]
                if cards is not None:
                    cards[i] = self.fallback_cards[pool_rows]
                continue
            if len(rows) >= n:
                pick = rng.choice(len(rows), size=n, replace=False)
            else:  # every row once, topped up with draws with replacement
                pick = np.concatenate([np.arange(len(rows)), rng.integers(0, len(rows), size=n - len(rows))])
                rng.shuffle(pick)
            out[i] = self.hands[side[i], rows[pick]]
            if cards is not None:
                cards[i] = self.cards[side[i], rows[pick]]
        return out, cards


class SuitLengthDecoder:
    """Decodes an embedding-space vector as the mean suit lengths of its nearest random hands."""

    CHUNK = 1024  # rows per distance matrix

    def __init__(self, embeddings: torch.Tensor, suit_lengths: torch.Tensor) -> None:
        self.embeddings = embeddings
        self.suit_lengths = suit_lengths.float()
        self.half_sq_norm = 0.5 * (embeddings * embeddings).sum(dim=1)

    @classmethod
    def build(cls, encoder: HandEncoder, size: int, seed: int) -> SuitLengthDecoder:
        """Corpus of ``size`` random hands (N hands of ``(size + 1) // 2`` random deals, then S hands)."""
        n_hands, s_hands = random_deals((size + 1) // 2, np.random.default_rng(seed))
        hands = np.concatenate([n_hands, s_hands])[:size]
        device = next(encoder.parameters()).device
        lengths = hands.reshape(size, 4, 13).sum(axis=2).astype(np.int8)
        return cls(torch.from_numpy(encode_hands(encoder, hands)).to(device), torch.from_numpy(lengths).to(device))

    @torch.no_grad()
    def decode(self, vectors: torch.Tensor, k: int) -> torch.Tensor:
        """``(B, E)`` -> ``(B, 4)`` mean C, D, H, S lengths of the ``k`` corpus hands nearest each vector."""
        out = torch.empty(len(vectors), 4, device=vectors.device)
        for start in range(0, len(vectors), self.CHUNK):
            scores = vectors[start : start + self.CHUNK] @ self.embeddings.T - self.half_sq_norm[None, :]
            out[start : start + self.CHUNK] = self.suit_lengths[
                scores.topk(min(k, len(scores[0])), dim=1).indices
            ].mean(1)
        return out


GAME_LEVEL = torch.tensor([5, 5, 4, 4, 3])  # game level per strain C D H S NT


def bonus_category(level: torch.Tensor, strain: torch.Tensor) -> torch.Tensor:
    """Contract level (1..7) x strain -> 0 partscore, 1 game, 2 small slam, 3 grand slam."""
    game = GAME_LEVEL.to(level.device)[strain]
    return torch.where(level == 7, 3, torch.where(level == 6, 2, (level >= game).long()))


@dataclass
class SupportRule:
    """The support rule (``RulesContext.support``): raise partner's natural suit bid one level when the other rules
    would pass, the suit is almost certainly right, playing higher has a chance and the raise costs little.

    Scope: partner's last call is a NATURAL (N or P tag) bid in a suit s (not NT) that is the current contract and the
    current contract is below game in s (4 of a major, 5 of a minor), so the raise (the same suit one level higher)
    exists. Earlier bids in s do not matter: a suit may be raised again (1H-2H-3H). Then, if the other rules (CUE,
    STRONG, NATURAL incl. PD) choose PASS, over the ``d`` partner hands of the NATURAL rule (``values``: every
    contract's expected score per partner hand, declarer by the system's who-declares rule; only the usable hands
    after card repair):

    * ``strain_share``: share of partner hands whose best contract (all 35 contracts) is in strain s;
    * ``up_share``: share of partner hands whose best contract in strain s (any level) is in a higher bonus
      category (:func:`bonus_category`) than the current contract;
    * ``cost``: mean value of the current contract minus mean value of the raise.

    The rule bids the raise (tag NATURAL) when ``strain_share >= min_strain_share``, ``up_share >= min_up_share``
    and ``cost <= max_cost``. It draws no random numbers.
    """

    min_strain_share: float = 0.90
    min_up_share: float = 0.10
    max_cost: float = 40.0

    @torch.no_grad()
    def apply(
        self,
        bits: torch.Tensor,
        partner_last_tag: torch.Tensor,
        action: torch.Tensor,
        values: torch.Tensor,
        ok: torch.Tensor,
    ) -> torch.Tensor:
        """``(k,)`` bool: rows where the rule replaces ``action`` (PASS) by the raise ``highest_bid + 5``.

        ``values`` ``(k, d, 35)``; ``ok`` ``(k, d)`` usable partner hands."""
        k, device = len(bits), bits.device
        high = highest_bid(bits)
        hi0 = (high - 1).clamp(min=0)
        strain, level = hi0 % N_STRAINS, hi0 // N_STRAINS + 1
        game = GAME_LEVEL.to(device)[strain]
        scope = (
            (high > 0)
            & (strain < 4)
            & ((partner_last_tag == NATURAL) | (partner_last_tag == PD))
            & (level < game)
        )
        passes = scope & (action == PASS)
        rows = passes.nonzero(as_tuple=True)[0]
        fires = torch.zeros(k, dtype=torch.bool, device=device)
        if len(rows):
            v = values[rows]  # (r, d, 35)
            s = strain[rows]
            best_strain = v.argmax(dim=-1) % N_STRAINS  # (r, d)
            in_s = v.view(len(rows), -1, N_LEVELS, N_STRAINS).gather(
                3, s[:, None, None, None].expand(-1, v.size(1), N_LEVELS, 1)
            ).squeeze(3)  # (r, d, 7) value of every level in strain s
            best_level = in_s.argmax(dim=-1) + 1
            up = bonus_category(best_level, s[:, None].expand_as(best_level)) > bonus_category(level[rows], s)[:, None]
            diff = v.gather(2, (high[rows] - 1)[:, None, None].expand(-1, v.size(1), 1)).squeeze(2) - v.gather(
                2, (high[rows] + 4)[:, None, None].expand(-1, v.size(1), 1)
            ).squeeze(2)
            per_hand = torch.stack([(best_strain == s[:, None]).float(), up.float(), diff], dim=2)  # (r, d, 3)
            st = masked_mean(per_hand, ok[rows][:, :, None], dim=1)
            fires[rows] = (
                (st[:, 0] >= self.min_strain_share) & (st[:, 1] >= self.min_up_share) & (st[:, 2] <= self.max_cost)
            )
        return fires


@dataclass
class RulesContext:
    """Everything :func:`next_bid` needs besides the decision state."""

    history: HandHistory
    valuer: ContractValuer
    decoder: SuitLengthDecoder
    a: int  # own-hand samples for the STRONG threshold
    b: int  # partner samples per own sample
    c: int  # partner samples for the actual hand's strength
    d: int  # partner samples for contract values (NATURAL, PASS, slam probability)
    threshold_q: float
    pass_slack: float
    height_penalty: float
    pd_own_samples: int
    pd_k_neighbors: int
    cue_slam_prob_threshold: float
    repair: PairRepair  # card repair of every (hand, sampled other hand) pair before valuation
    support: SupportRule  # the support (raise) rule


@dataclass
class DecisionState:
    """``k`` decisions: the auction and the tag-derived state, from the bidder's point of view."""

    bits: torch.Tensor  # (k, 36)
    own_natural: torch.Tensor  # (k, 5) strains the bidder bid with an N/P tag
    partner_natural: torch.Tensor  # (k, 5)
    own_cued: torch.Tensor  # (k, 5) strains the bidder cue-bid
    partner_forcing: torch.Tensor  # (k,) partner's last bid was STRONG or CUE
    own_last_tag: torch.Tensor  # (k,) tag of the bidder's last bid, NO_TAG if none
    partner_last_tag: torch.Tensor  # (k,) tag of partner's last bid, NO_TAG if none (support rule)


class TaggedAuctions:
    """An :class:`Auctions` batch plus the per-player tag bookkeeping."""

    def __init__(self, batch_size: int, device: torch.device) -> None:
        self.state = Auctions(batch_size, device)
        self.natural = torch.zeros(batch_size, 2, N_STRAINS, dtype=torch.bool, device=device)
        self.cued = torch.zeros(batch_size, 2, N_STRAINS, dtype=torch.bool, device=device)
        self.last_tag = torch.full((batch_size, 2), NO_TAG, dtype=torch.long, device=device)

    def decision_state(self, idx: torch.Tensor) -> tuple[DecisionState, torch.Tensor]:
        bits = self.state.bits[idx]
        me = bidder(bits)
        partner_tag = self.last_tag[idx, 1 - me]
        return DecisionState(
            bits=bits,
            own_natural=self.natural[idx, me],
            partner_natural=self.natural[idx, 1 - me],
            own_cued=self.cued[idx, me],
            partner_forcing=(partner_tag == STRONG) | (partner_tag == CUE),
            own_last_tag=self.last_tag[idx, me],
            partner_last_tag=partner_tag,
        ), me

    def apply(self, idx: torch.Tensor, me: torch.Tensor, action: torch.Tensor, tag: torch.Tensor) -> None:
        full = torch.zeros_like(self.state.done, dtype=torch.long)
        full[idx] = action
        active = torch.zeros_like(self.state.done)
        active[idx] = True
        self.state.step(full, active)
        bid = action != PASS
        idx, me, tag, strain = idx[bid], me[bid], tag[bid], (action[bid] - 1) % N_STRAINS
        self.last_tag[idx, me] = tag  # passes leave the last tag unchanged
        nat = (tag == NATURAL) | (tag == PD)
        self.natural[idx[nat], me[nat], strain[nat]] = True
        cue = tag == CUE
        self.cued[idx[cue], me[cue], strain[cue]] = True


def _lowest(ok: torch.Tensor) -> torch.Tensor:
    """``(k, 35)`` bool over bids -> lowest allowed bid, -1 if none."""
    return torch.where(ok.any(dim=1), ok.float().argmax(dim=1) + 1, torch.full_like(ok[:, 0], -1, dtype=torch.long))


def _lowest_per_strain(ok: torch.Tensor) -> torch.Tensor:
    """``(k, 35)`` bool over bids -> ``(k, 5)`` lowest allowed bid in each strain, -1 if none."""
    ok = ok.view(-1, N_LEVELS, N_STRAINS)
    lowest = 1 + N_STRAINS * ok.float().argmax(dim=1) + torch.arange(N_STRAINS, device=ok.device)
    return torch.where(ok.any(dim=1), lowest, torch.full_like(lowest, -1))


@torch.no_grad()
def next_bid(
    emb: torch.Tensor, cards: torch.Tensor, st: DecisionState, ctx: RulesContext, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(action, tag)`` for ``k`` decisions; ``emb`` ``(k, E)`` and ``cards`` ``(k, 52)`` are the bidder's hand.

    Random numbers are drawn in a fixed order: the d partner samples; then, if
    any row has a STRONG bid available, own-hand samples (a), partner samples
    (a * b) and partner samples (c) for every row; then, if any row may use PD,
    own-hand samples for every row.

    Every sampled partner hand is card-repaired against the hand it is paired with (the bidder's hand, or the
    own-hand sample in the STRONG threshold) and re-encoded; samples that cannot be repaired are left out of the
    means (and own-hand samples without a usable partner out of the threshold quantile). The repair draws no
    random numbers.

    The support rule (:class:`SupportRule`) may then replace a PASS by a raise of partner's natural suit bid, from
    the d partner hands' contract values already computed; it draws no random numbers either.
    """
    k, device = len(emb), emb.device
    bids, bid_strain = BIDS.to(device), BID_STRAIN.to(device)
    high = highest_bid(st.bits)
    me = bidder(st.bits)
    me_np, partner_np = me.cpu().numpy(), (1 - me).cpu().numpy()
    keys = ((st.bits > 0).cpu().numpy().astype(np.int64) @ KEY_WEIGHTS).tolist()
    own_declares = bidder_declares(st.bits)
    legal = bids[None, :] > high[:, None]
    hist, val = ctx.history, ctx.valuer

    repair = ctx.repair
    own_cards = cards.bool()

    def partner_samples(n: int, ref_cards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(k, n, E)`` partner hands and ``(k, n)`` usable flags; ``ref_cards`` ``(k, [n,] 52)``."""
        emb_np, packed = hist.sample_with_cards(keys, partner_np, n, rng)
        other = unpack_cards(torch.from_numpy(packed).to(device)).view(k * n, 52)
        ref = (ref_cards[:, None] if ref_cards.dim() == 2 else ref_cards).expand(k, n, 52).reshape(k * n, 52)
        emb_rep, ok = repair.apply(ref, other, torch.from_numpy(emb_np).to(device).view(k * n, -1))
        return emb_rep.view(k, n, -1), ok.view(k, n)

    def strain_tricks(own: torch.Tensor, partner: torch.Tensor) -> torch.Tensor:
        """Pairs ``(k, n, E)`` x ``(k, n, E)`` -> ``(k * n, 5)`` expected tricks per strain."""
        n = partner.size(1)
        return val.strain_tricks(
            own.reshape(k * n, -1), partner.reshape(k * n, -1), own_declares.repeat_interleave(n, 0)
        )

    # Contract values against d partner hands consistent with the auction.
    partner, ok_d = partner_samples(ctx.d, own_cards)
    values = val.all_contracts(strain_tricks(emb[:, None].expand(-1, ctx.d, -1), partner))
    values = values.view(k, ctx.d, N_ACTIONS - 1)
    mean_value = masked_mean(values, ok_d[:, :, None], dim=1)
    pass_value = mean_value.gather(1, (high.clamp(min=1) - 1)[:, None]).squeeze(1)
    pass_value = torch.where(high == 0, torch.zeros_like(pass_value), pass_value)

    # Meaning of each bid, from the auction alone.
    agreed = (st.own_natural & st.partner_natural)[:, :4]  # suits both players bid naturally
    cue_zone = agreed.any(dim=1)
    agreed_bid = agreed.gather(1, bid_strain.clamp(max=3)[None, :].expand(k, -1))
    cue_bid = cue_zone[:, None] & CUE_LEVEL_SUIT.to(device)[None, :] & ~agreed_bid
    locked = (st.own_natural | st.partner_natural).gather(1, bid_strain[None, :].expand(k, -1))
    strong_bid = _lowest(legal & (bids != BID_3NT) & (bids < BID_4NT) & ~locked & ~cue_bid)
    strong_allowed = (st.own_last_tag == NO_TAG) | (st.own_last_tag == STRONG)
    strong_bid = torch.where(strong_allowed, strong_bid, torch.full_like(strong_bid, -1))
    natural_bids = _lowest_per_strain(legal & (bids != strong_bid[:, None]) & ~cue_bid)  # (k, 5)

    # STRONG: the hand's mean best-strain value beats the threshold_q quantile of hands consistent with
    # the bidder's own bidding (or the hand itself if no history row matches the exact prefix).
    has_strong = strong_bid > 0
    strong = torch.zeros_like(has_strong)
    if bool(has_strong.any()):
        own_np, own_packed = hist.sample_with_cards(
            keys, me_np, ctx.a, rng, anchor=emb.cpu().numpy(), anchor_cards=pack_cards(own_cards.cpu().numpy())
        )
        own = torch.from_numpy(own_np).to(device)
        own_sample_cards = unpack_cards(torch.from_numpy(own_packed).to(device))  # (k, a, 52)
        partner, ok_ab = partner_samples(ctx.a * ctx.b, own_sample_cards.repeat_interleave(ctx.b, dim=1))
        candidates = closest_skipping_candidates(st.bits)
        best = val.best_candidate(
            strain_tricks(own.repeat_interleave(ctx.b, dim=1), partner), candidates.repeat_interleave(ctx.a * ctx.b, 0)
        )
        ok_ab = ok_ab.view(k, ctx.a, ctx.b)
        own_ok = ok_ab.any(dim=-1)  # own-hand samples with at least one usable partner sample
        own_ok = own_ok | ~own_ok.any(dim=1, keepdim=True)
        own_mean = masked_mean(best.view(k, ctx.a, ctx.b), ok_ab, dim=-1)
        threshold = torch.nanquantile(
            torch.where(own_ok, own_mean, torch.full_like(own_mean, float("nan"))), ctx.threshold_q, dim=1
        )
        partner, ok_c = partner_samples(ctx.c, own_cards)
        mine = val.best_candidate(
            strain_tricks(emb[:, None].expand(-1, ctx.c, -1), partner), candidates.repeat_interleave(ctx.c, 0)
        )
        strong = has_strong & (masked_mean(mine.view(k, ctx.c), ok_c, dim=-1) > threshold)

    # CUE: in the cue zone, if a slam is the best contract for >= cue_slam_prob_threshold of the partner
    # hands, cue-bid the lowest 4- or 5-level non-agreed suit holding a control.
    best_bid = torch.where(legal[:, None, :], values, torch.full_like(values, float("-inf"))).argmax(dim=-1)
    slam_prob = masked_mean((best_bid // N_STRAINS + 1 >= 6).float(), ok_d, dim=-1)
    suit_cards = cards.view(k, 4, 13).bool()
    length = suit_cards.sum(dim=2)
    ace, king = suit_cards[:, :, 12], suit_cards[:, :, 11]
    control = torch.where(st.own_cued[:, :4], ace | (length == 0), ace | king | (length <= 1))
    level4 = torch.arange(16, 20, device=device)[None, :]
    cue_cand = torch.where(level4 > high[:, None], level4, torch.where(level4 + 5 > high[:, None], level4 + 5, -1))
    cue_cand = torch.where(~agreed & control, cue_cand, -1)
    cue_target = _lowest_cue(cue_cand)
    cue = cue_zone & (slam_prob >= ctx.cue_slam_prob_threshold) & (cue_target > 0)

    # NATURAL: the best bid among PASS and the lowest natural bid of each strain, by mean value minus a
    # height penalty. PASS is not allowed after a forcing bid, nor when some non-STRONG bid beats it by
    # pass_slack.
    valid = natural_bids > 0
    nat_value = mean_value.gather(1, natural_bids.clamp(min=1) - 1)
    nat_value = torch.where(valid, nat_value, torch.full_like(nat_value, float("-inf")))
    other_ok = legal & (bids[None, :] != strong_bid[:, None])
    other = torch.where(other_ok, mean_value, float("-inf"))
    pass_allowed = (~st.partner_forcing & (pass_value + ctx.pass_slack > other.max(dim=1).values)) | ~valid.any(1)
    penalty = torch.where(valid, natural_bids.clamp(min=0).float() * ctx.height_penalty, torch.zeros_like(nat_value))
    scores = torch.cat([torch.where(pass_allowed, pass_value, float("-inf"))[:, None], nat_value - penalty], dim=1)
    choices = torch.cat([torch.zeros_like(natural_bids[:, :1]), natural_bids], dim=1)
    natural = choices.gather(1, scores.argmax(dim=1, keepdim=True)).squeeze(1)

    # PD: once the bidder has bid naturally, bid the suit of the decoded deviation of the hand from the
    # mean hand for its bidding (longest suit, lowest bid on ties) if that is lower than NATURAL.
    use_pd = torch.zeros_like(strong)
    pd_bid = natural
    may_pd = (natural > 0) & st.own_natural.any(dim=1)
    if bool(may_pd.any()):
        own = torch.from_numpy(hist.sample(keys, me_np, ctx.pd_own_samples, rng)).to(device)
        lengths = ctx.decoder.decode(emb - own.mean(dim=1), ctx.pd_k_neighbors)
        suit_bids = natural_bids[:, :4]
        valid4 = suit_bids >= 0
        lengths = torch.where(valid4, lengths, float("-inf"))
        longest = ((lengths.amax(dim=1, keepdim=True) - lengths).abs() < 1e-6) & valid4
        pd_strain = torch.where(longest, suit_bids, N_ACTIONS).argmin(dim=1)
        pd_bid = natural_bids.gather(1, pd_strain[:, None]).squeeze(1)
        use_pd = may_pd & valid4.any(dim=1) & (pd_bid > 0) & (pd_bid < natural)

    action = torch.where(cue, cue_target, torch.where(strong, strong_bid, torch.where(use_pd, pd_bid, natural)))
    tag = torch.where(cue, CUE, torch.where(strong, STRONG, torch.where(use_pd, PD, NATURAL)))
    # SUPPORT: raise partner's natural suit instead of passing (SupportRule; no random numbers)
    raise_ = ctx.support.apply(st.bits, st.partner_last_tag, action, values, ok_d)
    action = torch.where(raise_, high + N_STRAINS, action)
    tag = torch.where(raise_, NATURAL, tag)
    return action, tag


def _lowest_cue(cand: torch.Tensor) -> torch.Tensor:
    lowest = torch.where(cand > 0, cand, N_ACTIONS + 1).min(dim=1).values
    return torch.where(lowest <= N_ACTIONS, lowest, -1)


@torch.no_grad()
def bid_boards(
    n_emb: torch.Tensor,
    s_emb: torch.Tensor,
    n_cards: torch.Tensor,
    s_cards: torch.Tensor,
    ctx: RulesContext,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bid a batch of boards to the end: ``(bits (B, 36), decisions (B,), tags (B, T))``, tags -1 after the end."""
    batch, device = len(n_emb), n_emb.device
    emb, cards = torch.stack([n_emb, s_emb], dim=1), torch.stack([n_cards, s_cards], dim=1)
    auctions = TaggedAuctions(batch, device)
    tags = []
    while not bool(auctions.state.done.all()):
        idx = (~auctions.state.done).nonzero(as_tuple=True)[0]
        st, me = auctions.decision_state(idx)
        action, tag = next_bid(emb[idx, me], cards[idx, me], st, ctx, rng)
        auctions.apply(idx, me, action, tag)
        tags.append(torch.full((batch,), NO_TAG, dtype=torch.long, device=device).index_put((idx,), tag))
    tags_t = torch.stack(tags, dim=1)
    return auctions.state.bits, (tags_t >= 0).sum(dim=1), tags_t
