"""Synthetic relational datasets for reversal-curse and multi-hop reasoning studies.

Contains all three relational setups sharing a single token convention
(``0, 1`` = reserved relation tokens; ``2 .. num_entities + 1`` = entity tokens):

1. ``build_reverse_task`` (Zhu et al., 2024):
   Disjoint source/target entity pairs ``(a, r_1, b)`` and ``(b, r_2, a)``.
   Tests zero-shot reversal on pairs trained in only one direction.

2. ``build_chain_graph_task``:
   Disjoint 3-node directed chains ``a -> b -> c`` where every middle node ``b``
   has both a parent (``a``) and a child (``c``), ruling out undirected pair shortcuts.

3. ``build_chain_cot_task`` (Zhu et al., 2024):
   Multi-hop transitivity triples ``(x, 0, y)``, ``(y, 0, z)``, ``(x, 1, z)``.
   Held-out triples are trained on single hops ``x -> y`` and ``y -> z`` and tested
   zero-shot on direct two-hop composition ``x ->> z`` without Chain-of-Thought.
"""

from __future__ import annotations

import itertools
from typing import List, Tuple

import numpy as np

from ..config import DataConfig
from .base import TaskBundle, TokenSplit

NUM_RESERVED_TOKENS = 2  # token 0 = r_1, token 1 = r_2


def build_reverse_task(cfg: DataConfig) -> TaskBundle:
    """Build Zhu et al.'s disjoint-pair reversal-curse dataset."""
    rng = np.random.RandomState(cfg.seed)
    alphabet_size = cfg.num_entities // 4
    if alphabet_size < 2 or cfg.num_entities < 2 * alphabet_size:
        raise ValueError(f"num_entities ({cfg.num_entities}) is too small for reverse task.")

    r1 = 0
    r2 = 0 if cfg.symmetric_relation else 1

    sampled_ids = rng.choice(cfg.num_entities, size=(2, alphabet_size), replace=False)
    sampled_ids = sampled_ids + NUM_RESERVED_TOKENS
    x_alphabet, y_alphabet = sampled_ids[0], sampled_ids[1]

    x_words = np.array(list(itertools.product(x_alphabet, repeat=cfg.word_size)))
    y_words = np.array(list(itertools.product(y_alphabet, repeat=cfg.word_size)))
    rng.shuffle(x_words)
    rng.shuffle(y_words)

    sample_factor = 2
    n_pairs = min(len(x_words), round(sample_factor * alphabet_size))
    x_idx = rng.choice(len(x_words), size=n_pairs, replace=False)
    y_idx = rng.choice(len(y_words), size=n_pairs, replace=False)
    x_words = x_words[x_idx]
    y_words = y_words[y_idx]

    all_pairs = []
    for x, y in zip(x_words, y_words):
        fwd = [int(t) for t in x] + [r1] + [int(t) for t in y]
        bwd = [int(t) for t in y] + [r2] + [int(t) for t in x]
        all_pairs.append((fwd, bwd))

    perm = rng.permutation(len(all_pairs))
    cutoff = round(len(all_pairs) * cfg.bidir_fraction)
    bidir_idx = perm[:cutoff]
    unidir_idx = perm[cutoff:]

    train_seqs: List[List[int]] = []
    bidir_fwd: List[List[int]] = []
    bidir_bwd: List[List[int]] = []
    unidir_seen: List[List[int]] = []
    unidir_unseen: List[List[int]] = []
    collision: List[List[int]] = []

    bidir_entity_pairs: List[Tuple[int, int]] = []
    unidir_entity_pairs: List[Tuple[int, int]] = []

    for i in bidir_idx:
        fwd, bwd = all_pairs[int(i)]
        train_seqs.extend([fwd, bwd])
        bidir_fwd.append(fwd)
        bidir_bwd.append(bwd)
        if cfg.word_size == 1:
            bidir_entity_pairs.append((fwd[0], fwd[-1]))

    k = cfg.word_size
    for i in unidir_idx:
        fwd, bwd = all_pairs[int(i)]
        if rng.randint(2) == 1:
            train_seqs.append(fwd)
            unidir_seen.append(fwd)
            unidir_unseen.append(bwd)
            if not cfg.symmetric_relation:
                collision.append(bwd[:k] + [r1] + bwd[k + 1 :])
        else:
            train_seqs.append(bwd)
            unidir_seen.append(bwd)
            unidir_unseen.append(fwd)
            if not cfg.symmetric_relation:
                collision.append(fwd[:k] + [r2] + fwd[k + 1 :])
        if cfg.word_size == 1:
            unidir_entity_pairs.append((unidir_unseen[-1][0], unidir_unseen[-1][-1]))

    mask = cfg.loss_last_word_only
    splits = {
        "bidir_fwd": TokenSplit(bidir_fwd, word_size=k, loss_last_word_only=mask),
        "bidir_bwd": TokenSplit(bidir_bwd, word_size=k, loss_last_word_only=mask),
        "unidir_seen": TokenSplit(unidir_seen, word_size=k, loss_last_word_only=mask),
        "unidir_unseen": TokenSplit(unidir_unseen, word_size=k, loss_last_word_only=mask),
    }
    if collision:
        splits["collision"] = TokenSplit(collision, word_size=k, loss_last_word_only=mask)

    return TaskBundle(
        task="reverse",
        vocab_size=cfg.num_entities + NUM_RESERVED_TOKENS,
        word_size=k,
        train=TokenSplit(train_seqs, word_size=k, loss_last_word_only=mask),
        splits=splits,
        metadata={
            "relation_tokens": [r1] if cfg.symmetric_relation else [r1, r2],
            "symmetric_relation": cfg.symmetric_relation,
            "bidir_entity_pairs": bidir_entity_pairs,
            "unidir_entity_pairs": unidir_entity_pairs,
        },
    )


def build_chain_graph_task(cfg: DataConfig) -> TaskBundle:
    """Build disjoint length-3 directed chains ``a_i -> b_i -> c_i`` (overlapping roles)."""
    if cfg.word_size != 1:
        raise ValueError("chain_graph currently supports word_size=1.")
    if cfg.num_entities < 3 * cfg.n_chains:
        raise ValueError(
            f"chain_graph requires num_entities >= 3 * n_chains ({3 * cfg.n_chains}), got {cfg.num_entities}."
        )

    rng = np.random.RandomState(cfg.seed)
    r1, r2 = 0, 1

    sampled = rng.choice(cfg.num_entities, size=3 * cfg.n_chains, replace=False) + NUM_RESERVED_TOKENS
    chains = sampled.reshape(cfg.n_chains, 3)

    perm = rng.permutation(cfg.n_chains)
    cutoff = round(cfg.n_chains * cfg.bidir_fraction)
    bidir_chains = chains[perm[:cutoff]]
    unidir_chains = chains[perm[cutoff:]]

    train_seqs: List[List[int]] = []
    bidir_fwd: List[List[int]] = []
    bidir_bwd: List[List[int]] = []
    bidir_entity_pairs: List[Tuple[int, int]] = []

    for a, b, c in bidir_chains:
        a, b, c = int(a), int(b), int(c)
        train_seqs.extend([[a, r1, b], [b, r2, a], [b, r1, c], [c, r2, b]])
        bidir_fwd.extend([[a, r1, b], [b, r1, c]])
        bidir_bwd.extend([[b, r2, a], [c, r2, b]])
        bidir_entity_pairs.extend([(a, b), (b, c)])

    chain_start_fwd: List[List[int]] = []
    unidir_seen: List[List[int]] = []  # (b, r1, c)
    unidir_unseen: List[List[int]] = []  # (b, r2, a) — primary held-out reverse
    chain_end_rev: List[List[int]] = []  # (c, r2, b)
    collision: List[List[int]] = []  # (b, r2, c)
    mid_fwd_conf: List[List[int]] = []  # (b, r1, a)
    unidir_entity_pairs: List[Tuple[int, int]] = []

    for a, b, c in unidir_chains:
        a, b, c = int(a), int(b), int(c)
        train_seqs.extend([[a, r1, b], [b, r1, c]])
        chain_start_fwd.append([a, r1, b])
        unidir_seen.append([b, r1, c])
        unidir_unseen.append([b, r2, a])
        chain_end_rev.append([c, r2, b])
        collision.append([b, r2, c])
        mid_fwd_conf.append([b, r1, a])
        unidir_entity_pairs.append((b, a))

    mask = cfg.loss_last_word_only
    splits = {
        "bidir_fwd": TokenSplit(bidir_fwd, word_size=1, loss_last_word_only=mask),
        "bidir_bwd": TokenSplit(bidir_bwd, word_size=1, loss_last_word_only=mask),
        "chain_start_fwd": TokenSplit(chain_start_fwd, word_size=1, loss_last_word_only=mask),
        "unidir_seen": TokenSplit(unidir_seen, word_size=1, loss_last_word_only=mask),
        "unidir_unseen": TokenSplit(unidir_unseen, word_size=1, loss_last_word_only=mask),
        "chain_end_rev": TokenSplit(chain_end_rev, word_size=1, loss_last_word_only=mask),
        "collision": TokenSplit(collision, word_size=1, loss_last_word_only=mask),
        "mid_fwd_conf": TokenSplit(mid_fwd_conf, word_size=1, loss_last_word_only=mask),
    }

    return TaskBundle(
        task="chain_graph",
        vocab_size=cfg.num_entities + NUM_RESERVED_TOKENS,
        word_size=1,
        train=TokenSplit(train_seqs, word_size=1, loss_last_word_only=mask),
        splits=splits,
        metadata={
            "relation_tokens": [r1, r2],
            "symmetric_relation": False,
            "bidir_entity_pairs": bidir_entity_pairs,
            "unidir_entity_pairs": unidir_entity_pairs,
        },
    )


def build_chain_cot_task(cfg: DataConfig) -> TaskBundle:
    """Build Zhu et al.'s multi-hop transitivity (Chain-of-Thought) dataset.

    Relations:
      - ``0`` (single-hop ``->``): ``x 0 y`` and ``y 0 z``
      - ``1`` (two-hop ``->>``):   ``x 1 z``

    Split structure:
      - ``bidir_fraction`` of triples include all 3 statements in ``train`` so the
        model learns that relation ``1`` represents the transitive composition of ``0``.
      - ``1 - bidir_fraction`` of triples include only ``x 0 y`` and ``y 0 z`` in ``train``,
        holding out ``x 1 z`` as ``unidir_unseen`` to test zero-shot multi-hop composition.
    """
    rng = np.random.RandomState(cfg.seed)
    alphabet_size = cfg.num_entities // 4
    if alphabet_size < 2 or cfg.num_entities < 3 * alphabet_size:
        raise ValueError(f"num_entities ({cfg.num_entities}) is too small for chain_cot task.")

    r_hop1, r_hop2 = 0, 1
    sampled = rng.choice(cfg.num_entities, size=(3, alphabet_size), replace=False) + NUM_RESERVED_TOKENS
    x_alpha, y_alpha, z_alpha = sampled[0], sampled[1], sampled[2]

    x_words = np.array(list(itertools.product(x_alpha, repeat=cfg.word_size)))
    y_words = np.array(list(itertools.product(y_alpha, repeat=cfg.word_size)))
    z_words = np.array(list(itertools.product(z_alpha, repeat=cfg.word_size)))
    rng.shuffle(x_words)
    rng.shuffle(y_words)
    rng.shuffle(z_words)

    sample_factor = 2
    n_triples = min(len(x_words), round(sample_factor * alphabet_size))
    x_words = x_words[rng.choice(len(x_words), size=n_triples, replace=False)]
    y_words = y_words[rng.choice(len(y_words), size=n_triples, replace=False)]
    z_words = z_words[rng.choice(len(z_words), size=n_triples, replace=False)]

    all_triples = []
    for x, y, z in zip(x_words, y_words, z_words):
        x0y = [int(t) for t in x] + [r_hop1] + [int(t) for t in y]
        y0z = [int(t) for t in y] + [r_hop1] + [int(t) for t in z]
        x1z = [int(t) for t in x] + [r_hop2] + [int(t) for t in z]
        all_triples.append((x0y, y0z, x1z))

    perm = rng.permutation(len(all_triples))
    cutoff = round(len(all_triples) * cfg.bidir_fraction)
    seen_idx = perm[:cutoff]
    heldout_idx = perm[cutoff:]

    train_seqs: List[List[int]] = []
    seen_hop2: List[List[int]] = []
    unidir_seen: List[List[int]] = []  # held-out single hops (x 0 y, y 0 z)
    unidir_unseen: List[List[int]] = []  # held-out two-hop composition (x 1 z)
    bidir_entity_pairs: List[Tuple[int, int]] = []
    unidir_entity_pairs: List[Tuple[int, int]] = []

    for i in seen_idx:
        x0y, y0z, x1z = all_triples[int(i)]
        train_seqs.extend([x0y, y0z, x1z])
        seen_hop2.append(x1z)
        if cfg.word_size == 1:
            bidir_entity_pairs.append((x1z[0], x1z[-1]))

    for i in heldout_idx:
        x0y, y0z, x1z = all_triples[int(i)]
        train_seqs.extend([x0y, y0z])
        unidir_seen.extend([x0y, y0z])
        unidir_unseen.append(x1z)
        if cfg.word_size == 1:
            unidir_entity_pairs.append((x1z[0], x1z[-1]))

    k = cfg.word_size
    mask = cfg.loss_last_word_only
    splits = {
        "seen_hop2": TokenSplit(seen_hop2, word_size=k, loss_last_word_only=mask),
        "unidir_seen": TokenSplit(unidir_seen, word_size=k, loss_last_word_only=mask),
        "unidir_unseen": TokenSplit(unidir_unseen, word_size=k, loss_last_word_only=mask),
    }

    return TaskBundle(
        task="chain_cot",
        vocab_size=cfg.num_entities + NUM_RESERVED_TOKENS,
        word_size=k,
        train=TokenSplit(train_seqs, word_size=k, loss_last_word_only=mask),
        splits=splits,
        metadata={
            "relation_tokens": [r_hop1, r_hop2],
            "symmetric_relation": False,
            "bidir_entity_pairs": bidir_entity_pairs,
            "unidir_entity_pairs": unidir_entity_pairs,
        },
    )
