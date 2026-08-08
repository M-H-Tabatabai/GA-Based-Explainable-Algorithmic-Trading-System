"""
=============================================================================
GA-Based Algorithmic Trading Bot  —  Pittsburgh Approach
=============================================================================
Author  : (your name)
Course  : Big Data
Version : 2.0.0  (Experiment-0001: Evaluation-Alignment Baseline)

Architecture Overview
---------------------
* Pittsburgh-style GA: each individual IS a complete trading strategy
* Two-phase construction:
    Phase 1 – Rule GA: evolve high-quality individual rules
    Phase 2 – Strategy GA: assemble best rules into a final rule-set
* Every rule includes:
    - symbol_subset  : which of the 10 crypto symbols the rule applies to
    - feature_conditions : one value per feature (or Don't-Care sentinel)
    - tp             : take-profit %
    - sl             : stop-loss %
    - capital_pct    : % of total capital allocated
* Fitness uses a risk-adjusted return (Calmar-inspired) with penalties for
  too few trades, overfitting, high capital concentration, and rule bloat.
* Anti-overfitting: train/validation split + per-symbol cross-validation.
=============================================================================
"""

from __future__ import annotations

import json
import logging
import random
import time
import warnings
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from multiprocessing import Pool, cpu_count
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ga_bot")


# ============================================================================
# SECTION 1 – Configuration
# ============================================================================


@dataclass
class GAConfig:
    """Centralised hyperparameters.  Edit here — nowhere else."""

    # ── Data ──────────────────────────────────────────────────────────────
    data_path: str = "train_v3.csv"
    val_split: float = 0.10  # fraction held out for validation (model selection only)
    test_split: float = 0.10  # fraction held out for FINAL test — never touched during GA
    embargo_bars: int = 288  # gap (in rows) purged at each split boundary to prevent
    # label look-ahead leakage; must be >= the longest label horizon (label_*_288 => 288)
    train_check_frac: float = 0.25  # fraction of TRAIN carved out as an internal
    # "train-check" chunk used inside fitness to penalise train/train-check gap.
    # This is NOT the real val or test set — those are never touched by the GA.
    random_seed: int = 20

    # ── Walk-forward regime robustness (Phase 2) ─────────────────────────
    n_walk_forward_folds: int = 3  # non-overlapping chronological chunks
    # carved from train-fit; a strategy must hold up across SEVERAL
    # separated time windows, not just in aggregate -- this specifically
    # targets regime-shift failure (a real edge in one period, absent or
    # reversed in another), which a single train/check split cannot catch.
    walk_forward_embargo: int = 288  # gap between consecutive folds
    # (>= label horizon, same reasoning as embargo_bars)
    min_walk_forward_frac_profitable: float = 0.6  # fraction of folds that
    # must show positive profit before a strategy is treated as regime-robust
    penalty_walk_forward_inconsistency: float = 20.0  # penalty weight per
    # unit shortfall below min_walk_forward_frac_profitable
    penalty_walk_forward_worst_fold: float = 0.5  # extra penalty weight on
    # the magnitude of the worst single fold's loss -- guards against
    # "technically robust but occasionally catastrophic" strategies

    # ── Feature stability pre-filter ──────────────────────────────────────
    feature_stability_psi_threshold: float = 0.15  # Population Stability
    # Index threshold (standard rule of thumb: <0.10 negligible shift,
    # 0.10-0.25 moderate, >0.25 significant). Features whose distribution
    # already drifted this much between the first and second half of
    # train-fit are barred from being chosen as NEW active rule conditions
    # -- they're the features most likely to keep drifting into a new
    # regime, so rules keyed on them are least likely to transfer.

    # ── Backtest realism ─────────────────────────────────────────────────
    # ── Backtest realism ─────────────────────────────────────────────────
    bar_interval_minutes: int = 5  # candle size — must match the data
    holding_bars: int = 288  # matches the label_*_288 horizon; a trade is
    # assumed to occupy its capital_pct for this many bars (24h at 5-min bars)
    capital_ceiling: float = 1.0  # max total fraction of equity that can be
    # deployed across all concurrently open positions at once (1.0 = 100%)
    # -- matches the real evaluator's MAX_TOTAL_EXPOSURE_PCT / 100
    min_position_notional: float = 1.0  # dollar floor below which a
    # capacity-constrained trade is skipped rather than opened at a dust
    # size -- matches the real evaluator's MIN_POSITION_NOTIONAL exactly
    leverage: float = 1.0  # matches the real evaluator's LEVERAGE
    # ── Direction ─────────────────────────────────────────────────────────
    # "long" or "short" — determines P&L sign convention during backtest.
    direction: str = "short"

    # ── Rule parameters ───────────────────────────────────────────────────
    min_conditions: int = 2  # active feature conditions per rule
    # max_conditions=3: prevents exponential specificity explosion with strict AND.
    # At 3 conditions on 10-class features: P(match) ~ 1/1000 = ~560 train bars.
    # This is enough signal for meaningful optimization.
    max_conditions: int = 3
    tp_range: tuple = (3.0, 10.0)  # take-profit bounds (%)
    sl_range: tuple = (1.0, 3.0)  # stop-loss bounds (%)
    # capital_pct is stored and saved in PERCENTAGE units (e.g. 10.0 = 10%).
    # The evaluator reads capital_pct / 100 to get the capital fraction.
    capital_range: tuple = (5.0, 15.0)  # capital_pct bounds (%) -- tightened
    # from (10, 40) to cap single-trade risk. With p2_rules_per_strategy=4,
    # this still allows up to ~60% aggregate target exposure per strategy
    # (further capped by capital_ceiling), while preventing any one rule
    # from concentrating 40% of equity in a single trade.
    # ── Phase 1 – Rule Evolution ──────────────────────────────────────────
    p1_pop_size: int = 200
    p1_generations: int = 100
    p1_elite_frac: float = 0.06  # fraction kept unchanged each gen — lowered
    # from 0.10 to reduce premature convergence onto a lucky early individual
    p1_tournament_k: int = 4  # lowered from 5 (out of pop=100) — slightly
    # softer selection pressure, more exploration given the harder fitness
    # bar introduced in Step 3
    p1_cx_prob: float = 0.70  # crossover probability
    p1_mut_prob: float = 0.30  # raised from 0.25 — decay schedule brings this
    # down over generations, so a higher starting value buys more early
    # exploration without changing late-generation behavior much
    # p1_min_trades: with heavy GA search over a huge rule space, small
    # samples let noise look like edge (multiple-comparisons problem). 200
    # gives materially more statistical power than the old value of 25.
    p1_min_trades: int = 200
    p1_top_k: int = 40  # how many rules pass to Phase 2

    # ── Significance / stability filter (Phase 1) ───────────────────────
    min_tstat: float = 1.5  # min |t-stat| of per-trade PnL vs. zero before
    # a rule's edge is trusted; below this, penalise proportionally
    penalty_low_significance: float = 15.0
    n_stability_folds: int = 4  # rule's matched trades are split into this
    # many chronological chunks; each chunk needs its own profit check
    penalty_instability: float = 25.0  # penalty weight for chunks that lost money

    # ── Phase 2 – Strategy Evolution ──────────────────────────────────────────
    p2_pop_size: int = 200
    p2_generations: int = 100
    p2_elite_frac: float = 0.10  # lowered from 0.20 — same rationale as Phase 1
    p2_tournament_k: int = 4  # lowered from 5
    p2_cx_prob: float = 0.65
    p2_mut_prob: float = 0.30
    p2_rules_per_strategy: int = 4  # reduced from 5 — fewer rules per strategy
    # means fewer free parameters to memorize train-set noise
    p2_min_trades: int = 100  # raised from 15 — consistent with the Step-3
    # reasoning: a strategy segment with only 15 trades is not statistically
    # trustworthy regardless of how good the profit number looks

    # ── Fitness ────────────────────────────────────────────────────────────
    lambda_drawdown: float = 1.5  # Profit - λ * MaxDrawdown
    penalty_few_trades: float = 5.0  # subtracted when n_trades < min
    penalty_overfit: float = 2.0  # penalise train/val gap
    # capital_pct penalty threshold is in percentage units (30.0 = 30%).
    penalty_capital_conc: float = 3.0  # penalise capital_pct > 30%
    penalty_dont_care: float = 0.05  # per extra don't-care feature
    # Approximate round-trip fee (%) applied inside internal backtest.
    fee_pct: float = 0.20

    # ── Adaptive mutation ─────────────────────────────────────────────────
    adaptive_mutation: bool = True
    mut_decay: float = 0.98  # mut_prob *= decay each generation

    # ── Early stopping ────────────────────────────────────────────────────
    early_stop_patience: int = 15  # gens without improvement → stop

    # ── Multiprocessing ───────────────────────────────────────────────────
    n_workers: int = max(1, cpu_count() - 1)
    # Set to 1 to disable multiprocessing (useful for debugging)


# ============================================================================
# SECTION 2 – Feature Metadata
# ============================================================================

LABEL_COLS = [
    "label_open_next",
    "label_close_288",
    "label_min_288",
    "label_max_288",
    "label_max_before_min",
]
META_COLS = ["datetime", "symbol"]

# Vocabulary maps for human-readable output
BINARY_MAP = {0: "Inactive (0)", 1: "Active (1)"}
TERNARY_MAP = {0: "Negative (-1)", 1: "Neutral (0)", 2: "Positive (1)"}
POS_MAP = {0: "Very Low", 1: "Low", 2: "Medium", 3: "High", 4: "Very High"}
SP_SIGNED = {
    0: "Strong Negative",
    1: "Weak Negative",
    2: "Exactly Zero",
    3: "Weak Positive",
    4: "Strong Positive",
}
SIGNED_MAP = {
    0: "Extreme Bearish",
    1: "Strong Bearish",
    2: "Bearish",
    3: "Weak Bearish",
    4: "Neutral Negative",
    5: "Neutral Positive",
    6: "Weak Bullish",
    7: "Bullish",
    8: "Strong Bullish",
    9: "Extreme Bullish",
}


def detect_feature_mode(series: pd.Series) -> str:
    unique_vals = set(series.dropna().unique())
    n_unique = len(unique_vals)
    if n_unique <= 2 and unique_vals.issubset({0, 1}):
        return "binary"
    if n_unique <= 3 and unique_vals.issubset({-1, 0, 1}):
        return "ternary"
    zero_ratio = (series == 0).mean()
    if series.min() < 0:
        return "sparse_signed" if zero_ratio > 0.30 else "signed"
    return "sparse_positive" if zero_ratio > 0.30 else "positive"


def build_feature_info(df: pd.DataFrame, feature_cols: list[str]) -> list[dict]:
    """Return list of dicts with col, mode, num_classes, dont_care, vocab_map."""
    info = []
    for col in feature_cols:
        mode = detect_feature_mode(df[col])
        if mode == "binary":
            info.append(
                dict(col=col, mode=mode, num_classes=2, dont_care=2, vocab=BINARY_MAP)
            )
        elif mode == "ternary":
            info.append(
                dict(col=col, mode=mode, num_classes=3, dont_care=3, vocab=TERNARY_MAP)
            )
        elif mode == "positive":
            info.append(
                dict(col=col, mode=mode, num_classes=5, dont_care=5, vocab=POS_MAP)
            )
        elif mode == "sparse_signed":
            info.append(
                dict(col=col, mode=mode, num_classes=5, dont_care=5, vocab=SP_SIGNED)
            )
        else:  # signed  OR  sparse_positive (evaluator AdaptiveFuzzyEngine also uses
            # 10-class signed bins for sparse_positive via its else-branch)
            info.append(
                dict(col=col, mode=mode, num_classes=10, dont_care=10, vocab=SIGNED_MAP)
            )
    return info


def encode_features_aligned(
    df: pd.DataFrame,
    feature_cols: list[str],
    feature_info: list[dict],
) -> pd.DataFrame:
    """
    Encode features using the EXACT same fixed-bin thresholds as the
    evaluator's AdaptiveFuzzyEngine and apply_dynamic_rule().

    This guarantees that an integer condition value k produced by the
    optimizer (e.g. 6 = 'Weak Bullish') maps to the identical raw-value
    range that the evaluator will check when it reads the exported JSON.

    Encoding table (mirrors AdaptiveFuzzyEngine.__init__):
      binary        : {0, 1} -> kept as-is
      ternary       : {-1, 0, 1} -> shifted +1 -> {0, 1, 2}
      positive      : fixed bins [-inf, 0.2, 0.4, 0.6, 0.8, +inf] -> 0-4
      sparse_signed : fixed bins [-inf, -0.25, -1e-5, 1e-5, 0.25, +inf] -> 0-4
      signed /
      sparse_pos    : fixed bins [-inf,-0.8,-0.6,-0.4,-0.2,0,0.2,0.4,0.6,0.8,+inf] -> 0-9
    """
    df = df.copy()
    fi_map = {fi["col"]: fi for fi in feature_info}

    for col in feature_cols:
        fi = fi_map[col]
        mode = fi["mode"]
        series = df[col].values.astype(float)

        if mode == "binary":
            df[col] = np.nan_to_num(series, nan=0).astype(np.int32)

        elif mode == "ternary":
            # shift {-1,0,1} -> {0,1,2} to match TERNARY_MAP indices
            df[col] = (np.nan_to_num(series, nan=0) + 1).astype(np.int32)

        elif mode == "positive":
            bins = [-np.inf, 0.2, 0.4, 0.6, 0.8, np.inf]
            disc = pd.cut(series, bins=bins, labels=False)
            df[col] = np.nan_to_num(disc, nan=fi["dont_care"]).astype(np.int32)

        elif mode == "sparse_signed":
            bins = [-np.inf, -0.25, -1e-5, 1e-5, 0.25, np.inf]
            disc = pd.cut(series, bins=bins, labels=False)
            df[col] = np.nan_to_num(disc, nan=fi["dont_care"]).astype(np.int32)

        else:  # signed or sparse_positive -> 10-class signed bins
            bins = [
                -np.inf,
                -0.8,
                -0.6,
                -0.4,
                -0.2,
                0.0,
                0.2,
                0.4,
                0.6,
                0.8,
                np.inf,
            ]
            disc = pd.cut(series, bins=bins, labels=False)
            df[col] = np.nan_to_num(disc, nan=fi["dont_care"]).astype(np.int32)

    return df


# Keep old name as alias for callers that use it directly (now unused internally)
# Keep old name as alias for callers that use it directly (now unused internally)
def discretise_if_needed(
    df: pd.DataFrame, feature_cols: list[str], n_bins: int = 5
) -> pd.DataFrame:  # pragma: no cover
    raise RuntimeError(
        "discretise_if_needed is replaced by encode_features_aligned. "
        "Update the call site."
    )


def compute_feature_stability(
    df_enc: pd.DataFrame,
    feature_cols: list[str],
    feature_info: list[dict],
    fold_row_idx: list[np.ndarray],
    psi_threshold: float,
) -> None:
    """
    Flags each feature_info entry in place with:
        feature_info[i]['stability_psi'] -- WORST-CASE Population Stability
                                             Index seen across every pair of
                                             the given chronological folds
        feature_info[i]['stable']        -- bool, stability_psi <= psi_threshold

    PSI between two folds' encoded-class distributions:
        PSI = sum_over_bins( (p_b - p_a) * ln(p_b / p_a) )

    Using >=3 folds and taking the MAX over every pair (rather than a single
    first-half/second-half comparison) catches non-monotonic drift that a
    coarse 2-way split hides -- e.g. a feature that's stable early, spikes
    in the middle fold, then returns to its original range would show
    near-zero PSI first-half-vs-second-half but a large PSI against the
    middle fold specifically.

    `fold_row_idx` is expected to be the SAME fold partition used for the
    walk-forward fitness folds (cfg.n_walk_forward_folds), so "how many
    periods do we check drift across" and "how many periods must a
    strategy stay profitable across" stay consistent with each other.

    Flagged features aren't deleted -- they're excluded from being chosen
    as NEW active conditions in Rule.random() and mutate_rule().
    """
    n_folds = len(fold_row_idx)
    n_flagged = 0

    for col, info in zip(feature_cols, feature_info):
        n_classes = info["num_classes"]
        fold_dists = []
        for idx in fold_row_idx:
            vals = np.clip(df_enc[col].values[idx], 0, n_classes - 1)
            counts = np.bincount(vals, minlength=n_classes).astype(float)
            eps = 1e-6
            p = counts / max(counts.sum(), 1.0) + eps
            p /= p.sum()
            fold_dists.append(p)

        worst_psi = 0.0
        for a in range(n_folds):
            for b in range(a + 1, n_folds):
                psi_ab = float(
                    np.sum(
                        (fold_dists[b] - fold_dists[a])
                        * np.log(fold_dists[b] / fold_dists[a])
                    )
                )
                worst_psi = max(worst_psi, abs(psi_ab))

        info["stability_psi"] = worst_psi
        info["stable"] = worst_psi <= psi_threshold
        if not info["stable"]:
            n_flagged += 1

    log.info(
        "Feature stability check: %d/%d features flagged unstable "
        "(max pairwise PSI across %d folds > %.2f)",
        n_flagged,
        len(feature_info),
        n_folds,
        psi_threshold,
    )


# ============================================================================
# SECTION 3 – Gene / Rule Representation
# ============================================================================
NUM_SYMBOLS = 10  # symbols are 1-indexed up to 10


@dataclass
class Rule:
    """
    One trading rule in the Pittsburgh chromosome.

    Genes
    -----
    symbol_mask : set[int]     – subset of symbol IDs this rule applies to
    conditions  : list[int]    – one int per feature; == dont_care ⟹ ignored
    tp          : float        – take-profit (%)
    sl          : float        – stop-loss (%)
    capital_pct : float        – fraction of capital to deploy
    """

    symbol_mask: set = field(default_factory=set)
    conditions: list = field(default_factory=list)
    tp: float = 2.0
    sl: float = 1.0
    capital_pct: float = 0.10

    # ── Construction helpers ──────────────────────────────────────────────

    @classmethod
    def random(
        cls, feature_info: list[dict], cfg: GAConfig, rng: random.Random | None = None
    ) -> "Rule":
        if rng is None:
            rng = random
        n_feat = len(feature_info)
        # Start with all don't-care
        conds = [fi["dont_care"] for fi in feature_info]
        # Activate a random subset of conditions
        n_active = rng.randint(cfg.min_conditions, cfg.max_conditions)
        # Only STABLE features (see compute_feature_stability) may be chosen
        # as active conditions -- they're the ones least likely to have
        # already drifted, so rules built on them are more likely to
        # transfer to a new time period/regime. Falls back to the full
        # feature set if too few stable features exist to satisfy
        # min_conditions (shouldn't happen in practice with 50+ features).
        stable_pool = [
            i for i in range(n_feat) if feature_info[i].get("stable", True)
        ]
        pool = stable_pool if len(stable_pool) >= n_active else list(range(n_feat))
        active_idx = rng.sample(pool, min(n_active, len(pool)))
        for idx in active_idx:
            fi = feature_info[idx]
            conds[idx] = rng.randint(0, fi["num_classes"] - 1)
        # Symbol subset: random non-empty subset
        sym_size = rng.randint(1, NUM_SYMBOLS)
        sym_mask = set(rng.sample(range(1, NUM_SYMBOLS + 1), sym_size))
        return cls(
            symbol_mask=sym_mask,
            conditions=conds,
            tp=round(rng.uniform(*cfg.tp_range), 2),
            sl=round(rng.uniform(*cfg.sl_range), 2),
            capital_pct=round(rng.uniform(*cfg.capital_range), 3),
        )

    def n_active_conditions(self, feature_info: list[dict]) -> int:
        return sum(
            1
            for i, fi in enumerate(feature_info)
            if self.conditions[i] != fi["dont_care"]
        )

    def copy(self) -> "Rule":
        return Rule(
            symbol_mask=set(self.symbol_mask),
            conditions=list(self.conditions),
            tp=self.tp,
            sl=self.sl,
            capital_pct=self.capital_pct,
        )


# ============================================================================
# SECTION 4 – Backtesting Engine
# ============================================================================


def _match_rule_vectorised(
    rule: Rule,
    feature_arr: np.ndarray,
    symbol_arr: np.ndarray,
    feature_info: list[dict],
) -> np.ndarray:
    """
    Return a boolean mask of rows in (feature_arr, symbol_arr) that match
    the rule's conditions AND symbol mask.

    Matching logic uses STRICT AND (all active conditions must be satisfied),
    identical to the evaluator's build_rule_signal_mask / apply_dynamic_rule.

    feature_arr : (N, F)  int array of aligned-encoded feature values
    symbol_arr  : (N,)    int array of symbol IDs
    Returns     : (N,)    bool
    """
    # Symbol filter
    sym_set = np.array(list(rule.symbol_mask), dtype=np.int32)
    symbol_match = np.isin(symbol_arr, sym_set)

    # Strict-AND condition matching (mirrors evaluator's apply_dynamic_rule)
    active_indices = [
        feat_idx
        for feat_idx, fi in enumerate(feature_info)
        if rule.conditions[feat_idx] != fi["dont_care"]
    ]

    if len(active_indices) == 0:
        return np.zeros(len(symbol_arr), dtype=bool)

    # Build match matrix: (N,) bool, all conditions must hold
    match = symbol_match.copy()
    for feat_idx in active_indices:
        match &= feature_arr[:, feat_idx] == rule.conditions[feat_idx]

    return match


_FEE_PCT = 0.20  # round-trip fee % (entry + exit) - kept in sync with evaluator


def _ohlc_pnl(
    tp: float,
    sl: float,
    cap_frac: float,
    max_ret: np.ndarray,
    min_ret: np.ndarray,
    close_ret: np.ndarray,
    mbm_arr: np.ndarray,
    direction: str,
    fee_pct: float = _FEE_PCT,
) -> np.ndarray:
    """
    Compute per-trade net PnL fractions using actual OHLC label data.
    Mirrors the evaluator's _build_trade_outcomes() / _build_trade_outcome_single().
    cap_frac  : capital fraction (e.g. 0.10 for 10%)
    Returns   : (N,) float array of net PnL as fraction of trade notional
    """
    if direction == "long":
        hit_tp = max_ret >= tp
        hit_sl = min_ret <= -sl
        both = hit_tp & hit_sl
        price_ret = np.where(
            both,
            np.where(mbm_arr == 1, tp, -sl),
            np.where(hit_tp, tp, np.where(hit_sl, -sl, close_ret)),
        )
    else:  # short
        hit_tp = min_ret <= -tp
        hit_sl = max_ret >= sl
        both = hit_tp & hit_sl
        price_ret = np.where(
            both,
            np.where(mbm_arr == 1, -sl, tp),
            np.where(hit_tp, tp, np.where(hit_sl, -sl, -close_ret)),
        )
    # net return per trade as fraction of equity (fee deducted)
    net_price_ret = price_ret - fee_pct  # subtract round-trip fee
    return (net_price_ret / 100.0) * cap_frac  # scale by capital fraction


def _price_return_pct(
    tp: float,
    sl: float,
    max_ret: np.ndarray,
    min_ret: np.ndarray,
    close_ret: np.ndarray,
    mbm_arr: np.ndarray,
    direction: str,
) -> np.ndarray:
    """
    Raw price return (%) per trade -- BEFORE fees and BEFORE position sizing.
    Identical branch logic to the real evaluator's
    _build_trade_outcomes()/_build_trade_outcome_single(). Used by the
    portfolio-level engine in backtest_strategy(), which applies fees and
    equity-relative sizing separately -- mirroring the evaluator's split
    between "what happened to price" and "how much capital was actually
    risked".
    """
    if direction == "long":
        hit_tp = max_ret >= tp
        hit_sl = min_ret <= -sl
        both = hit_tp & hit_sl
        return np.where(
            both,
            np.where(mbm_arr == 1, tp, -sl),
            np.where(hit_tp, tp, np.where(hit_sl, -sl, close_ret)),
        )
    else:  # short
        hit_tp = min_ret <= -tp
        hit_sl = max_ret >= sl
        both = hit_tp & hit_sl
        return np.where(
            both,
            np.where(mbm_arr == 1, -sl, tp),
            np.where(hit_tp, tp, np.where(hit_sl, -sl, -close_ret)),
        )

def backtest_rule(
    rule: Rule,
    feature_arr: np.ndarray,
    symbol_arr: np.ndarray,
    price_arr: np.ndarray,
    max_ret: np.ndarray,
    min_ret: np.ndarray,
    close_ret: np.ndarray,
    mbm_arr: np.ndarray,
    feature_info: list[dict],
    direction: str = "short",
    initial_capital: float = 1_000.0,
    dt_arr: np.ndarray | None = None,
) -> dict:
    """
    Simulate a single rule using actual OHLC label outcomes.
    P&L is based on label_max_288 / label_min_288 / label_max_before_min,
    identical to the evaluator's CapitalManagedTradeSimulator.
    capital_pct is in PERCENTAGE units (e.g. 10.0 = 10% of equity).

    `dt_arr` is accepted but intentionally UNUSED: this is deliberate, see
    Step 5 notes. Phase-1 single-rule screening uses the simpler
    unconstrained sequential model on purpose — it's cheap and only needs
    to nominate candidates. The capital-overlap constraint that requires
    timestamps lives in backtest_strategy(), which is what Phase 2 and
    final reporting actually rely on. Present here only so that calls of
    the form backtest_rule(rule, **train_data, ...) don't break now that
    train_data/train_check_data dicts include a dt_arr key.
    """
    mask = _match_rule_vectorised(rule, feature_arr, symbol_arr, feature_info)
    n_trades = int(mask.sum())

    if n_trades == 0:
        return dict(
            profit_pct=0.0, max_drawdown=1.0, n_trades=0, sharpe=0.0, calmar=0.0
        )

    cap_frac = rule.capital_pct / 100.0  # convert % to fraction
    pnl_per_trade = _ohlc_pnl(
        tp=rule.tp,
        sl=rule.sl,
        cap_frac=cap_frac,
        max_ret=max_ret[mask],
        min_ret=min_ret[mask],
        close_ret=close_ret[mask],
        mbm_arr=mbm_arr[mask],
        direction=direction,
    )

    equity = np.cumprod(1 + pnl_per_trade) * initial_capital
    total_return = equity[-1] / initial_capital - 1.0
    peak = np.maximum.accumulate(equity)
    drawdowns = (equity - peak) / peak
    max_dd = float(-drawdowns.min())

    daily_mean = pnl_per_trade.mean() * 288
    daily_std = pnl_per_trade.std() * np.sqrt(288)
    sharpe = (daily_mean / daily_std) if daily_std > 1e-9 else 0.0
    calmar = total_return / max_dd if max_dd > 1e-9 else total_return * 10

    return dict(
        profit_pct=float(total_return * 100),
        max_drawdown=float(max_dd),
        n_trades=n_trades,
        sharpe=float(sharpe),
        calmar=float(calmar),
    )

def _trade_pnl_array(
    rule: Rule,
    data: dict,
    feature_info: list[dict],
    direction: str,
) -> np.ndarray:
    """
    Return the raw per-trade PnL array (fraction of equity) for a rule
    against a given data dict, in the same row order as `data` — which is
    chronological, since train/val/test arrays are pre-sorted by time.

    Used for significance/stability checks that need per-trade granularity,
    which the aggregated dict from backtest_rule() doesn't expose.
    """
    mask = _match_rule_vectorised(
        rule, data["feature_arr"], data["symbol_arr"], feature_info
    )
    if not mask.any():
        return np.array([])
    return _ohlc_pnl(
        tp=rule.tp,
        sl=rule.sl,
        cap_frac=rule.capital_pct / 100.0,
        max_ret=data["max_ret"][mask],
        min_ret=data["min_ret"][mask],
        close_ret=data["close_ret"][mask],
        mbm_arr=data["mbm_arr"][mask],
        direction=direction,
    )

def backtest_strategy(
    rules: list[Rule],
    feature_arr: np.ndarray,
    symbol_arr: np.ndarray,
    price_arr: np.ndarray,
    max_ret: np.ndarray,
    min_ret: np.ndarray,
    close_ret: np.ndarray,
    mbm_arr: np.ndarray,
    feature_info: list[dict],
    direction: str = "short",
    initial_capital: float = 1_000.0,
    min_trades: int = 10,
    dt_arr: np.ndarray | None = None,
    bar_interval_minutes: int = 5,
    holding_bars: int = 288,
    capital_ceiling: float = 1.0,
    fee_pct: float = _FEE_PCT,
    min_position_notional: float = 1.0,
    leverage: float = 1.0,
) -> dict:
    """
    Portfolio-level, capital-managed backtest -- a faithful port of the real
    evaluator's CapitalManagedTradeSimulator.simulate_rule_set():

      - Entries from every rule are merged into one chronological stream.
        Ties at the same timestamp break by (rule priority, row index) --
        matching the evaluator's (timestamp, rule_index, symbol_priority,
        idx) sort key (symbol_priority is always 0 here, since our Rule
        representation uses an unordered symbol_mask rather than an ordered
        per-rule symbol list).
      - Each trade's target size is equity * capital_pct, but it is CAPPED
        at whatever exposure capacity remains rather than rejected outright
        -- a trade is only skipped if the remaining capacity falls below
        `min_position_notional`. This mirrors the evaluator's partial-sizing
        behavior instead of an all-or-nothing admission rule.
      - PnL is realized -- equity updated, drawdown measured -- when a
        position is RELEASED (holding_bars after entry), not at entry.

    If `dt_arr` is None (legacy callers without per-row timestamps, e.g.
    per_symbol_cross_validation), falls back to a simplified unconstrained
    sequential-compounding model.
    """
    N = len(symbol_arr)
    fee_rate = fee_pct / 100.0

    # ── 1. Build entries: priority-claimed rows + raw price return (%) ────
    unclaimed = np.ones(N, dtype=bool)
    entry_rows: list[int] = []
    entry_rule_idx: list[int] = []
    entry_cap_pct: list[float] = []
    entry_price_ret: list[float] = []

    for rule_i, rule in enumerate(rules):
        mask = _match_rule_vectorised(rule, feature_arr, symbol_arr, feature_info)
        mask = mask & unclaimed
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue
        unclaimed[idx] = False

        pr = _price_return_pct(
            rule.tp,
            rule.sl,
            max_ret[idx],
            min_ret[idx],
            close_ret[idx],
            mbm_arr[idx],
            direction,
        )
        entry_rows.extend(idx.tolist())
        entry_rule_idx.extend([rule_i] * len(idx))
        entry_cap_pct.extend([rule.capital_pct] * len(idx))
        entry_price_ret.extend(pr.tolist())

    if not entry_rows:
        return dict(
            profit_pct=0.0, max_drawdown=1.0, n_trades=0, sharpe=0.0, calmar=0.0
        )

    entry_rows_arr = np.array(entry_rows)
    entry_rule_idx_arr = np.array(entry_rule_idx)
    entry_cap_pct_arr = np.array(entry_cap_pct)
    entry_price_ret_arr = np.array(entry_price_ret)

    if dt_arr is None:
        # Legacy fallback: no timestamps -> no real exposure/release
        # accounting possible. Simple full-sizing sequential compounding.
        pnl_frac = (entry_price_ret_arr / 100.0 - fee_rate) * (
            entry_cap_pct_arr / 100.0
        )
        equity_curve = np.cumprod(1 + pnl_frac) * initial_capital
        total_return = equity_curve[-1] / initial_capital - 1.0
        peak = np.maximum.accumulate(equity_curve)
        drawdowns = (equity_curve - peak) / peak
        max_dd = float(-drawdowns.min())
        total_trades = len(pnl_frac)

        daily_mean = pnl_frac.mean() * 288
        daily_std = pnl_frac.std() * np.sqrt(288)
        sharpe = (daily_mean / daily_std) if daily_std > 1e-9 else 0.0
        calmar = total_return / max_dd if max_dd > 1e-9 else total_return * 10

        return dict(
            profit_pct=float(total_return * 100),
            max_drawdown=float(max_dd),
            n_trades=total_trades,
            sharpe=float(sharpe),
            calmar=float(calmar),
        )

    # ── 2. Deterministic chronological ordering (timestamp, rule, row) ────
    entry_dt_arr = dt_arr[entry_rows_arr]
    order = np.lexsort((entry_rows_arr, entry_rule_idx_arr, entry_dt_arr))
    entry_dt_arr = entry_dt_arr[order]
    entry_cap_pct_arr = entry_cap_pct_arr[order]
    entry_price_ret_arr = entry_price_ret_arr[order]

    holding_period = np.timedelta64(bar_interval_minutes * holding_bars, "m")
    release_dt_arr = entry_dt_arr + holding_period

    # ── 3. Event-driven portfolio simulation ────────────────────────────
    equity = initial_capital
    peak_equity = initial_capital
    max_dd_pct = 0.0
    open_total_exposure = 0.0
    open_positions: deque = deque()  # (release_dt, notional, net_pnl), FIFO

    executed_trades = 0
    wins = 0
    loss_count = 0
    gross_profit_sum = 0.0
    gross_loss_sum = 0.0
    net_pnl_history: list[float] = []
    account_ruined = False

    def _release_due(t):
        nonlocal equity, peak_equity, max_dd_pct, open_total_exposure
        nonlocal wins, loss_count, gross_profit_sum, gross_loss_sum, account_ruined
        while open_positions and open_positions[0][0] <= t:
            _, freed_notional, net_pnl_i = open_positions.popleft()
            open_total_exposure -= freed_notional
            equity += net_pnl_i
            net_pnl_history.append(net_pnl_i)
            peak_equity = max(peak_equity, equity)
            dd = (
                (peak_equity - equity) / peak_equity * 100.0
                if peak_equity > 0
                else 100.0
            )
            max_dd_pct = max(max_dd_pct, dd)
            if net_pnl_i > 0:
                wins += 1
                gross_profit_sum += net_pnl_i
            elif net_pnl_i < 0:
                loss_count += 1
                gross_loss_sum += abs(net_pnl_i)
            if equity <= 0:
                account_ruined = True

    for i in range(len(entry_dt_arr)):
        t = entry_dt_arr[i]
        _release_due(t)
        if account_ruined:
            break

        target_notional = equity * (entry_cap_pct_arr[i] / 100.0) * leverage
        max_total_exposure = equity * capital_ceiling * leverage
        remaining_capacity = max(0.0, max_total_exposure - open_total_exposure)
        position_notional = min(target_notional, remaining_capacity)

        if position_notional < min_position_notional:
            continue  # dust-sized -- skipped, matching the evaluator

        gross_pnl = position_notional * (entry_price_ret_arr[i] / 100.0)
        fee = position_notional * fee_rate
        net_pnl = gross_pnl - fee

        open_positions.append((release_dt_arr[i], position_notional, net_pnl))
        open_total_exposure += position_notional
        executed_trades += 1

    # Final flush: release everything still open at the end of the window
    if open_positions:
        _release_due(open_positions[-1][0])

    if executed_trades == 0:
        return dict(
            profit_pct=0.0, max_drawdown=1.0, n_trades=0, sharpe=0.0, calmar=0.0
        )

    total_return = equity / initial_capital - 1.0
    max_dd = max_dd_pct / 100.0

    pnl_fracs = np.array(net_pnl_history) / max(initial_capital, 1e-9)
    if len(pnl_fracs) > 0 and pnl_fracs.std() > 1e-9:
        daily_mean = pnl_fracs.mean() * 288
        daily_std = pnl_fracs.std() * np.sqrt(288)
        sharpe = daily_mean / daily_std
    else:
        sharpe = 0.0
    calmar = total_return / max_dd if max_dd > 1e-9 else total_return * 10

    return dict(
        profit_pct=float(total_return * 100),
        max_drawdown=float(max_dd),
        n_trades=executed_trades,
        sharpe=float(sharpe),
        calmar=float(calmar),
    )

# ============================================================================
# SECTION 5 – Fitness Functions
# ============================================================================


def rule_fitness(
    rule: Rule,
    train_data: dict,
    train_check_data: dict,
    feature_info: list[dict],
    cfg: GAConfig,
) -> float:
    """
    Fitness for a single rule (Phase 1).

    f = Profit_train - λ·Drawdown_train
      - penalty_overfit · |Profit_train - Profit_train_check|
      - penalty_few_trades (if n_trades < min)
      - penalty_capital_conc (if capital_pct > 30%)
      - penalty_dont_care · n_dont_care_features

    NOTE: `train_check_data` is a held-out CHUNK OF THE TRAINING SET (never
    the real validation or test set) used only to keep the GA from
    overfitting to a single train slice. The real val/test sets are never
    passed into fitness — they're touched only for final, one-time reporting.

    direction is taken from cfg.direction and forwarded to the OHLC backtest.
    capital_pct thresholds are in PERCENTAGE units (30.0 = 30%).
    """
    direction = cfg.direction
    tr = backtest_rule(
        rule, **train_data, feature_info=feature_info, direction=direction
    )
    va = backtest_rule(
        rule, **train_check_data, feature_info=feature_info, direction=direction
    )
    coverage = tr["n_trades"] / max(1, len(train_data["symbol_arr"]))

    f = tr["profit_pct"] - cfg.lambda_drawdown * tr["max_drawdown"] * 100

    # Small coverage bonus to discourage degenerate zero-trade rules.
    # Profit_pct already naturally rewards higher trade counts; keep this small.
    f += 10.0 * coverage

    # Overfit penalty: large gap between train and val profit
    overfit_gap = abs(tr["profit_pct"] - va["profit_pct"])
    f -= cfg.penalty_overfit * overfit_gap

    # Underfitting penalty: too few trades
    if tr["n_trades"] < cfg.p1_min_trades:
        shortage = (cfg.p1_min_trades - tr["n_trades"]) / cfg.p1_min_trades
        f -= 100.0 * shortage

    # Capital concentration penalty (capital_pct is in % units, threshold 30%)
    if rule.capital_pct > 30.0:
        f -= cfg.penalty_capital_conc * (rule.capital_pct - 30.0)

    # Don't-care bloat penalty (more don't-care → less specific → penalise)
    n_dc = sum(
        1 for i, fi in enumerate(feature_info) if rule.conditions[i] == fi["dont_care"]
    )
    f -= cfg.penalty_dont_care * n_dc

    # ── Significance penalty ─────────────────────────────────────────────
    # Is mean per-trade PnL distinguishable from zero given the sample
    # size, or could this just as easily be noise? A GA searching a huge
    # rule space WILL find rules with a good-looking mean by chance alone;
    # this makes it pay for edges that aren't statistically credible yet.
    pnl = _trade_pnl_array(rule, train_data, feature_info, direction)
    if len(pnl) >= 2 and pnl.std() > 1e-9:
        t_stat = pnl.mean() / (pnl.std() / np.sqrt(len(pnl)))
        if abs(t_stat) < cfg.min_tstat:
            f -= cfg.penalty_low_significance * (cfg.min_tstat - abs(t_stat))
    else:
        f -= cfg.penalty_low_significance * cfg.min_tstat  # no usable signal

    # ── Stability penalty ────────────────────────────────────────────────
    # Split the rule's matched trades, in chronological order, into
    # cfg.n_stability_folds contiguous chunks. A rule that only made money
    # in one lucky chunk (and lost in the others) is exactly the kind of
    # thing extensive GA search finds by accident — penalise it even
    # though its AGGREGATE train profit might look fine.
    if len(pnl) >= cfg.n_stability_folds * 5:
        chunks = np.array_split(pnl, cfg.n_stability_folds)
        chunk_returns = [np.prod(1 + c) - 1 for c in chunks if len(c) > 0]
        frac_profitable = float(np.mean([r > 0 for r in chunk_returns]))
        f -= cfg.penalty_instability * (1.0 - frac_profitable)
    # else: too few trades per chunk to judge stability — min_trades and
    # the significance penalty above already cover that case.

    return float(f)


def strategy_fitness(
    rules: list[Rule],
    train_data: dict,
    train_check_data: dict,
    feature_info: list[dict],
    cfg: GAConfig,
    walk_forward_folds: list[dict] | None = None,
) -> float:
    """
    Fitness for a full strategy (Phase 2).

    Uses Calmar ratio as the primary metric (profit / max_drawdown).
    Additional penalties same as rule_fitness.
    direction is forwarded from cfg.direction.

    NOTE: `train_check_data` is a held-out chunk of the TRAINING set (not the
    real val/test set) — see rule_fitness docstring for why.

    `walk_forward_folds`, if provided, is a list of data dicts covering
    several separated chronological windows of train-fit. A strategy that
    only performs well in aggregate but fails in most individual windows is
    penalised here -- this targets regime-shift-style generalization
    failure specifically, which a single train/check split can't catch.
    """
    direction = cfg.direction
    tr = backtest_strategy(
        rules,
        **train_data,
        feature_info=feature_info,
        direction=direction,
        min_trades=cfg.p2_min_trades,
        bar_interval_minutes=cfg.bar_interval_minutes,
        holding_bars=cfg.holding_bars,
        capital_ceiling=cfg.capital_ceiling,
        fee_pct=cfg.fee_pct,
        min_position_notional=cfg.min_position_notional,
        leverage=cfg.leverage,
    )
    va = backtest_strategy(
        rules,
        **train_check_data,
        feature_info=feature_info,
        direction=direction,
        min_trades=cfg.p2_min_trades,
        bar_interval_minutes=cfg.bar_interval_minutes,
        holding_bars=cfg.holding_bars,
        capital_ceiling=cfg.capital_ceiling,
        fee_pct=cfg.fee_pct,
        min_position_notional=cfg.min_position_notional,
        leverage=cfg.leverage,
    )

    # Primary: risk-adjusted return (Calmar, capped at 100 to prevent
    # degenerate ultra-low-trade / zero-drawdown solutions)
    calmar_train = min(tr.get("calmar", 0.0), 100.0)
    f = calmar_train * 10  # scale up for readability (max contribution: 1000)

    # Drawdown penalty on top
    f -= cfg.lambda_drawdown * tr["max_drawdown"] * 100

    # Overfit gap
    f -= cfg.penalty_overfit * abs(tr["profit_pct"] - va["profit_pct"])

    # Underfitting
    if tr["n_trades"] < cfg.p1_min_trades:
        shortage = (cfg.p1_min_trades - tr["n_trades"]) / cfg.p1_min_trades
        f -= 100.0 * shortage

    # Capital concentration per-rule (capital_pct in % units, threshold 30%)
    for rule in rules:
        if rule.capital_pct > 30.0:
            f -= cfg.penalty_capital_conc * (rule.capital_pct - 30.0)

    # Rule complexity penalty (fewer rules preferred for generalization)
    # Rule complexity penalty (fewer rules preferred for generalization)
    f -= 0.5 * len(rules)

    # ── Walk-forward regime-consistency check ────────────────────────────
    if walk_forward_folds:
        fold_profits = []
        for fold_data in walk_forward_folds:
            fold_metrics = backtest_strategy(
                rules,
                **fold_data,
                feature_info=feature_info,
                direction=direction,
                min_trades=cfg.p2_min_trades,
                bar_interval_minutes=cfg.bar_interval_minutes,
                holding_bars=cfg.holding_bars,
                capital_ceiling=cfg.capital_ceiling,
                fee_pct=cfg.fee_pct,
                min_position_notional=cfg.min_position_notional,
                leverage=cfg.leverage,
            )
            fold_profits.append(fold_metrics["profit_pct"])

        frac_profitable = sum(1 for p in fold_profits if p > 0) / len(fold_profits)
        if frac_profitable < cfg.min_walk_forward_frac_profitable:
            shortfall = cfg.min_walk_forward_frac_profitable - frac_profitable
            f -= cfg.penalty_walk_forward_inconsistency * shortfall * 100

        worst_fold = min(fold_profits)
        if worst_fold < 0:
            f -= cfg.penalty_walk_forward_worst_fold * abs(worst_fold)

    return float(f)


# ============================================================================
# SECTION 6 – Genetic Operators
# ============================================================================


def tournament_select(
    population: list,
    fitnesses: list[float],
    k: int,
    rng: random.Random | None = None,
) -> Any:
    """Return the individual with best fitness from a random tournament of k."""
    src = rng or random
    idx = src.sample(range(len(population)), min(k, len(population)))
    best_idx = max(idx, key=lambda i: fitnesses[i])
    return population[best_idx]


def crossover_rules(
    r1: Rule,
    r2: Rule,
    feature_info: list[dict],
    cx_prob: float,
    rng: random.Random | None = None,
) -> tuple[Rule, Rule]:
    """
    Uniform crossover on condition genes + arithmetic crossover on TP/SL/cap.
    """
    src = rng or random
    if src.random() > cx_prob:
        return r1.copy(), r2.copy()

    c1, c2 = r1.copy(), r2.copy()
    # Condition crossover (uniform)
    for i in range(len(feature_info)):
        if src.random() < 0.5:
            c1.conditions[i], c2.conditions[i] = c2.conditions[i], c1.conditions[i]

    # Symbol mask crossover (union / intersection / swap halves)
    op = src.random()
    if op < 0.33:  # swap
        c1.symbol_mask, c2.symbol_mask = c2.symbol_mask.copy(), c1.symbol_mask.copy()
    elif op < 0.66:  # union split
        union = r1.symbol_mask | r2.symbol_mask
        lst = sorted(union)
        src.shuffle(lst)
        mid = len(lst) // 2
        c1.symbol_mask = set(lst[:mid]) or {src.randint(1, 10)}
        c2.symbol_mask = set(lst[mid:]) or {src.randint(1, 10)}

    # Arithmetic blend for numeric params (BLX-α, α=0.5)
    alpha = 0.5
    for attr in ("tp", "sl", "capital_pct"):
        v1, v2 = getattr(r1, attr), getattr(r2, attr)
        lo, hi = min(v1, v2), max(v1, v2)
        span = hi - lo
        new_v1 = lo - alpha * span + src.random() * (span * (1 + 2 * alpha))
        new_v2 = lo - alpha * span + src.random() * (span * (1 + 2 * alpha))
        setattr(c1, attr, round(float(np.clip(new_v1, lo, hi)), 3))
        setattr(c2, attr, round(float(np.clip(new_v2, lo, hi)), 3))

    return c1, c2


def mutate_rule(
    rule: Rule,
    feature_info: list[dict],
    cfg: GAConfig,
    mut_prob: float,
    rng: random.Random | None = None,
) -> Rule:
    """
    Non-uniform mutation:
    - Each gene (condition) flips with probability mut_prob.
    - TP/SL/capital_pct perturbed by Gaussian noise.
    - Symbol mask: add/remove one symbol with probability mut_prob.
    """
    src = rng or random
    r = rule.copy()

    # Condition mutations
    # Condition mutations
    for i, fi in enumerate(feature_info):
        if src.random() < mut_prob:
            # Toggle between don't-care and a random class value.
            # Only STABLE features may be newly activated from don't-care
            # (see compute_feature_stability). An already-active unstable
            # feature -- e.g. inherited via crossover -- can still be
            # turned off or reassigned; it just can't be freshly turned on.
            if r.conditions[i] == fi["dont_care"]:
                if fi.get("stable", True):
                    r.conditions[i] = src.randint(0, fi["num_classes"] - 1)
            elif src.random() < 0.3:
                r.conditions[i] = fi["dont_care"]
            else:
                r.conditions[i] = src.randint(0, fi["num_classes"] - 1)

    # Ensure at least min_conditions active conditions
    active = [
        i for i, fi in enumerate(feature_info) if r.conditions[i] != fi["dont_care"]
    ]
    stable_pool_idx = [
        i for i, fi in enumerate(feature_info) if fi.get("stable", True)
    ]
    while len(active) < cfg.min_conditions:
        pool = stable_pool_idx or list(range(len(feature_info)))
        idx = src.choice(pool)
        fi = feature_info[idx]
        r.conditions[idx] = src.randint(0, fi["num_classes"] - 1)
        active = [
            i for i, fi in enumerate(feature_info) if r.conditions[i] != fi["dont_care"]
        ]
    # --------------------------------------------------
    # Prevent rule explosion
    # --------------------------------------------------
    active = [
        i for i, fi in enumerate(feature_info) if r.conditions[i] != fi["dont_care"]
    ]

    if len(active) > cfg.max_conditions:
        keep = set(src.sample(active, cfg.max_conditions))

        for idx in active:
            if idx not in keep:
                r.conditions[idx] = feature_info[idx]["dont_care"]

    # TP / SL / capital_pct Gaussian perturbation
    tp_lo, tp_hi = cfg.tp_range
    sl_lo, sl_hi = cfg.sl_range
    cap_lo, cap_hi = cfg.capital_range

    if src.random() < mut_prob:
        r.tp = float(np.clip(r.tp + src.gauss(0, 0.5), tp_lo, tp_hi))
        r.tp = round(r.tp, 2)
    if src.random() < mut_prob:
        r.sl = float(np.clip(r.sl + src.gauss(0, 0.3), sl_lo, sl_hi))
        r.sl = round(r.sl, 2)
    if src.random() < mut_prob:
        r.capital_pct = float(
            np.clip(r.capital_pct + src.gauss(0, 0.03), cap_lo, cap_hi)
        )
        r.capital_pct = round(r.capital_pct, 3)

    # Symbol mask perturbation
    if src.random() < mut_prob:
        op = src.random()
        if op < 0.4 and len(r.symbol_mask) < NUM_SYMBOLS:
            candidates = set(range(1, NUM_SYMBOLS + 1)) - r.symbol_mask
            r.symbol_mask.add(src.choice(list(candidates)))
        elif op < 0.8 and len(r.symbol_mask) > 1:
            r.symbol_mask.discard(src.choice(list(r.symbol_mask)))
        else:
            size = src.randint(1, NUM_SYMBOLS)
            r.symbol_mask = set(src.sample(range(1, NUM_SYMBOLS + 1), size))

    return r


# ============================================================================
# SECTION 7 – Rule Pool  (Phase 1 GA)
# ============================================================================


class RuleGA:
    """
    Phase 1: evolve a population of single rules and return the top-k.
    """

    def __init__(
        self,
        feature_info: list[dict],
        train_data: dict,
        train_check_data: dict,
        cfg: GAConfig,
    ):
        self.feature_info = feature_info
        self.train_data = train_data
        self.train_check_data = train_check_data
        self.cfg = cfg
        self._rng = random.Random(cfg.random_seed)

    def _init_population(self) -> list[Rule]:
        return [
            Rule.random(self.feature_info, self.cfg, self._rng)
            for _ in range(self.cfg.p1_pop_size)
        ]

    def _evaluate(self, pop: list[Rule]) -> list[float]:
        return [
            rule_fitness(
                r,
                self.train_data,
                self.train_check_data,
                self.feature_info,
                self.cfg,
            )
            for r in pop
        ]

    def run(self) -> list[Rule]:
        cfg = self.cfg
        pop = self._init_population()
        fits = self._evaluate(pop)

        elite_n = max(1, int(cfg.p1_pop_size * cfg.p1_elite_frac))
        mut_prob = cfg.p1_mut_prob
        best_fit = -np.inf
        stagnant = 0

        log.info(
            "Phase 1 – Rule Evolution started  (pop=%d, gens=%d)",
            cfg.p1_pop_size,
            cfg.p1_generations,
        )

        for gen in range(cfg.p1_generations):
            t0 = time.time()

            # Elitism
            sorted_idx = np.argsort(fits)[::-1]
            elites = [pop[i].copy() for i in sorted_idx[:elite_n]]

            # Breed new offspring
            offspring: list[Rule] = []
            while len(offspring) < cfg.p1_pop_size - elite_n:
                p1 = tournament_select(pop, fits, cfg.p1_tournament_k, rng=self._rng)
                p2 = tournament_select(pop, fits, cfg.p1_tournament_k, rng=self._rng)
                c1, c2 = crossover_rules(
                    p1, p2, self.feature_info, cfg.p1_cx_prob, rng=self._rng
                )
                c1 = mutate_rule(c1, self.feature_info, cfg, mut_prob, rng=self._rng)
                c2 = mutate_rule(c2, self.feature_info, cfg, mut_prob, rng=self._rng)
                offspring.extend([c1, c2])

            pop = elites + offspring[: cfg.p1_pop_size - elite_n]
            fits = self._evaluate(pop)

            gen_best = max(fits)
            elapsed = time.time() - t0

            log.info(
                "P1 Gen %3d/%d | best=%.3f | mut=%.3f | %.2fs",
                gen + 1,
                cfg.p1_generations,
                gen_best,
                mut_prob,
                elapsed,
            )

            # Early stopping
            if gen_best > best_fit + 1e-4:
                best_fit = gen_best
                stagnant = 0
            else:
                stagnant += 1
            if stagnant >= cfg.early_stop_patience:
                log.info(
                    "Early stop (P1) at gen %d — no improvement for %d gens",
                    gen + 1,
                    cfg.early_stop_patience,
                )
                break

            # Adaptive mutation
            if cfg.adaptive_mutation:
                mut_prob = max(0.05, mut_prob * cfg.mut_decay)

        # Return unique top-k rules

        sorted_idx = np.argsort(fits)[::-1]

        def rule_signature(rule):

            return (
                tuple(sorted(rule.symbol_mask)),
                tuple(rule.conditions),
                round(rule.tp, 2),
                round(rule.sl, 2),
            )

        def rule_similarity(r1, r2):
            # Compare only ACTIVE (non-dont_care) positions from either rule.
            # Counting matching dont_care values inflates similarity for sparse rules.
            active_in_either = [
                i
                for i, fi in enumerate(self.feature_info)
                if r1.conditions[i] != fi["dont_care"]
                or r2.conditions[i] != fi["dont_care"]
            ]
            if not active_in_either:
                return 1.0
            same = sum(
                1 for i in active_in_either if r1.conditions[i] == r2.conditions[i]
            )
            return same / len(active_in_either)

        top_k = []
        seen = set()

        for idx in sorted_idx:
            rule = pop[idx]

            sig = rule_signature(rule)

            if sig in seen:
                continue

            too_similar = False

            for existing in top_k:
                if rule_similarity(rule, existing) > 0.70:
                    too_similar = True
                    break

            if too_similar:
                continue

            seen.add(sig)

            top_k.append(rule.copy())

            if len(top_k) >= cfg.p1_top_k:
                break

        log.info("Phase 1 complete – top %d unique rules selected", len(top_k))

        return top_k


# ============================================================================
# SECTION 8 – Strategy Builder  (Phase 2 GA)
# ============================================================================

Strategy = list[Rule]  # a strategy is just an ordered list of rules


class StrategyGA:
    """
    Phase 2: build complete strategies from the Phase-1 rule pool.
    Each individual is a Strategy (ordered list of rules).
    """

    def __init__(
        self,
        rule_pool: list[Rule],
        feature_info: list[dict],
        train_data: dict,
        train_check_data: dict,
        cfg: GAConfig,
        walk_forward_folds: list[dict] | None = None,
    ):
        self.rule_pool = rule_pool
        self.feature_info = feature_info
        self.train_data = train_data
        self.train_check_data = train_check_data
        self.walk_forward_folds = walk_forward_folds or []
        self.cfg = cfg
        self._rng = random.Random(cfg.random_seed + 1)

    def _init_population(self) -> list[Strategy]:
        pop = []
        k = min(self.cfg.p2_rules_per_strategy, len(self.rule_pool))
        for _ in range(self.cfg.p2_pop_size):
            # Always sample without replacement to prevent duplicate rules
            strategy = [r.copy() for r in self._rng.sample(self.rule_pool, k)]
            pop.append(strategy)
        return pop

    def _evaluate(self, pop: list[Strategy]) -> list[float]:
        return [
            strategy_fitness(
                s,
                self.train_data,
                self.train_check_data,
                self.feature_info,
                self.cfg,
                walk_forward_folds=self.walk_forward_folds,
            )
            for s in pop
        ]

    def _crossover_strategies(self, s1: Strategy, s2: Strategy) -> tuple:
        if self._rng.random() > self.cfg.p2_cx_prob or len(s1) < 2:
            return deepcopy(s1), deepcopy(s2)
        # One-point crossover on the rule lists
        k = len(s1)
        pt = self._rng.randint(1, k - 1)
        c1 = deepcopy(s1[:pt]) + deepcopy(s2[pt:])
        c2 = deepcopy(s2[:pt]) + deepcopy(s1[pt:])
        return c1, c2

    def _mutate_strategy(self, strategy: Strategy, mut_prob: float) -> Strategy:
        s = deepcopy(strategy)
        for i in range(len(s)):
            if self._rng.random() < mut_prob:
                op = self._rng.random()
                if op < 0.4 and self.rule_pool:
                    # Replace with a rule from pool
                    s[i] = self._rng.choice(self.rule_pool).copy()
                elif op < 0.7:
                    # Mutate the rule itself
                    s[i] = mutate_rule(
                        s[i], self.feature_info, self.cfg, mut_prob * 2, rng=self._rng
                    )
                else:
                    # Swap positions
                    j = self._rng.randint(0, len(s) - 1)
                    s[i], s[j] = s[j], s[i]
        return s

    def run(self) -> tuple[Strategy, float]:
        cfg = self.cfg
        pop = self._init_population()
        fits = self._evaluate(pop)

        elite_n = max(1, int(cfg.p2_pop_size * cfg.p2_elite_frac))
        mut_prob = cfg.p2_mut_prob
        best_fit = -np.inf
        best_strategy: Strategy = []
        stagnant = 0

        log.info(
            "Phase 2 – Strategy Evolution started  (pop=%d, gens=%d)",
            cfg.p2_pop_size,
            cfg.p2_generations,
        )

        for gen in range(cfg.p2_generations):
            t0 = time.time()
            sorted_idx = np.argsort(fits)[::-1]
            elites = [deepcopy(pop[i]) for i in sorted_idx[:elite_n]]

            # Track best
            if fits[sorted_idx[0]] > best_fit:
                best_fit = fits[sorted_idx[0]]
                best_strategy = deepcopy(pop[sorted_idx[0]])
                stagnant = 0
            else:
                stagnant += 1

            offspring: list[Strategy] = []
            while len(offspring) < cfg.p2_pop_size - elite_n:
                p1 = tournament_select(pop, fits, cfg.p2_tournament_k, rng=self._rng)
                p2 = tournament_select(pop, fits, cfg.p2_tournament_k, rng=self._rng)
                c1, c2 = self._crossover_strategies(p1, p2)
                c1 = self._mutate_strategy(c1, mut_prob)
                c2 = self._mutate_strategy(c2, mut_prob)
                offspring.extend([c1, c2])

            pop = elites + offspring[: cfg.p2_pop_size - elite_n]
            fits = self._evaluate(pop)

            elapsed = time.time() - t0
            log.info(
                "P2 Gen %3d/%d | best=%.3f | mut=%.3f | %.2fs",
                gen + 1,
                cfg.p2_generations,
                best_fit,
                mut_prob,
                elapsed,
            )

            if stagnant >= cfg.early_stop_patience:
                log.info("Early stop (P2) at gen %d", gen + 1)
                break

            if cfg.adaptive_mutation:
                mut_prob = max(0.05, mut_prob * cfg.mut_decay)

        log.info("Phase 2 complete – best strategy fitness=%.3f", best_fit)
        return best_strategy, best_fit


# ============================================================================
# SECTION 9 – Overfitting Control
# ============================================================================


def per_symbol_cross_validation(
    rules: list[Rule],
    df: pd.DataFrame,
    feature_arr_full: np.ndarray,
    ohlc_arrays: dict,  # keys: max_ret, min_ret, close_ret, mbm_arr (full-dataset arrays)
    feature_info: list[dict],
    cfg: GAConfig,
    n_folds: int = 5,
) -> dict[int, float]:
    """
    For each symbol in the dataset, perform k-fold CV and return mean profit.
    Helps identify rules overfit to specific time periods.
    ohlc_arrays must include max_ret, min_ret, close_ret, mbm_arr
    (same length as df, percentage returns vs. entry price).
    """
    symbols = sorted(df["symbol"].unique())
    results: dict[int, float] = {}
    direction = cfg.direction

    max_ret_full = ohlc_arrays["max_ret"]
    min_ret_full = ohlc_arrays["min_ret"]
    close_ret_full = ohlc_arrays["close_ret"]
    mbm_full = ohlc_arrays["mbm_arr"]

    for sym in symbols:
        sym_mask = df["symbol"].values == sym
        sym_feature = feature_arr_full[sym_mask]
        sym_symbol = df["symbol"].values[sym_mask]
        sym_price = df["label_open_next"].values[sym_mask]
        sym_max_ret = max_ret_full[sym_mask]
        sym_min_ret = min_ret_full[sym_mask]
        sym_close_ret = close_ret_full[sym_mask]
        sym_mbm = mbm_full[sym_mask]
        n = len(sym_feature)
        if n < n_folds * 2:
            results[sym] = 0.0
            continue

        fold_profits = []
        fold_size = n // n_folds
        for k in range(n_folds):
            val_start = k * fold_size
            val_end = (k + 1) * fold_size if k < n_folds - 1 else n
            tr_idx = np.concatenate([np.arange(0, val_start), np.arange(val_end, n)])

            tr_data = dict(
                feature_arr=sym_feature[tr_idx],
                symbol_arr=sym_symbol[tr_idx],
                price_arr=sym_price[tr_idx],
                max_ret=sym_max_ret[tr_idx],
                min_ret=sym_min_ret[tr_idx],
                close_ret=sym_close_ret[tr_idx],
                mbm_arr=sym_mbm[tr_idx],
            )

            m = backtest_strategy(
                rules,
                **tr_data,
                feature_info=feature_info,
                direction=direction,
            )
            fold_profits.append(m["profit_pct"])

        results[sym] = float(np.mean(fold_profits))

    return results


# ============================================================================
# SECTION 10 – Human-Readable Output Encoder
# ============================================================================


def decode_rule(rule: Rule, feature_info: list[dict]) -> dict:
    """
    Encode rule as a dict compatible with the evaluator's strategy_dict_to_rule_set.
    - Symbol filters are written inline as 'symbol is X' conditions (evaluator format).
    - capital_pct is in PERCENTAGE units (e.g. 10.0 = 10%), matching evaluator expectation.
    """
    conditions = []
    # Symbol filters first (evaluator OR-s multiple 'symbol is X' in one rule)
    for sym in sorted(rule.symbol_mask):
        conditions.append(f"symbol is {sym}")
    # Feature conditions
    for i, fi in enumerate(feature_info):
        val = rule.conditions[i]
        if val == fi["dont_care"]:
            continue
        label = fi["vocab"].get(val, f"class_{val}")
        conditions.append(f"[{fi['col']}] IS {label}")
    return {
        "tp": round(rule.tp, 2),
        "sl": round(rule.sl, 2),
        "capital_pct": round(rule.capital_pct, 2),
        "conditions": conditions,
    }


def encode_strategy(
    strategy: Strategy, feature_info: list[dict], direction: str = "short"
) -> dict:
    return {
        "direction": direction,
        "rules_set": [decode_rule(r, feature_info) for r in strategy],
    }


# ============================================================================
# SECTION 11 – Main Orchestrator
# ============================================================================


class GATradingSystem:
    """
    Top-level class that ties everything together.

    Usage
    -----
    system = GATradingSystem(cfg)
    system.load_data()
    best_strategy, metrics = system.run()
    system.save_submission("student_strategy_submission.json")
    """

    def __init__(self, cfg: GAConfig):
        self.cfg = cfg
        random.seed(cfg.random_seed)
        np.random.seed(cfg.random_seed)

        self.df: pd.DataFrame = None
        self.feature_info: list[dict] = []
        self.feature_arr: np.ndarray = None
        self.train_data: dict = {}
        self.train_fit_data: dict = {}
        self.train_check_data: dict = {}
        self.walk_forward_folds: list[dict] = []
        self.val_data: dict = {}
        self.test_data: dict = {}
        self.best_strategy: Strategy = []
        self.best_fit: float = -np.inf
        self.rule_pool: list[Rule] = []
        self.cv_scores: dict = {}

    # ── 11.1  Data loading & preprocessing ───────────────────────────────

    def load_data(self, path: str | None = None) -> None:
        p = path or self.cfg.data_path
        log.info("Loading data from %s", p)

        if p.endswith(".xlsx") or p.endswith(".xls"):
            df = pd.read_excel(p)
        else:
            df = pd.read_csv(p)

        # Normalise column name for symbol
        if "symbol_id" in df.columns and "symbol" not in df.columns:
            df.rename(columns={"symbol_id": "symbol"}, inplace=True)

        feature_cols = [c for c in df.columns if c not in LABEL_COLS + META_COLS]

        log.info("Raw shape: %s  |  features: %d", df.shape, len(feature_cols))

        # ── 1. Build feature metadata on RAW values (before encoding)
        self.feature_info = build_feature_info(df, feature_cols)

        # ── 2. Encode features using evaluator-aligned fixed bins
        df_enc = encode_features_aligned(df, feature_cols, self.feature_info)

        self.df = df  # keep raw df for CV OHLC label access
        self.df_enc = df_enc  # encoded df for feature matching

        # ── 3. OHLC label percentage returns (identical to evaluator's computation)
        entry = df["label_open_next"].values.astype(np.float64)
        max_ret = (df["label_max_288"].values - entry) / entry * 100.0
        min_ret = (df["label_min_288"].values - entry) / entry * 100.0
        close_ret = (df["label_close_288"].values - entry) / entry * 100.0
        mbm_arr = df["label_max_before_min"].values.astype(np.float64)

        # Store full-dataset OHLC for CV use
        self._ohlc_full = dict(
            max_ret=max_ret,
            min_ret=min_ret,
            close_ret=close_ret,
            mbm_arr=mbm_arr,
        )

        # Numpy arrays for fast vectorised ops
        # Numpy arrays for fast vectorised ops
        self.feature_arr = df_enc[feature_cols].values.astype(np.int32)
        symbol_arr = df["symbol"].values.astype(np.int32)
        price_arr = entry
        # Note: datetime strings use non-zero-padded hours (e.g. "9:55"), so
        # they do NOT sort correctly as plain strings — must parse first.
        dt_arr = pd.to_datetime(df["datetime"]).values

        # ── 4. Train / validation split (time-ordered)
        # ── 4. Train / validation / test split (time-ordered, embargoed)
        #
        # Layout:  [ train ] [ embargo ] [ val ] [ embargo ] [ test ]
        #
        # The embargo gaps are dropped entirely (not assigned to any split) so
        # that no row's forward-looking label window (up to 288 bars ahead)
        # can overlap a row belonging to a different split.
        # ── 4. Train / validation / test split — PER SYMBOL, then merged
        #
        # Each symbol spans the same date range (2024-01-01 -> 2024-08-31),
        # stored as contiguous per-symbol blocks. A single global index cut
        # would put entire symbols into only one split. Instead, split each
        # symbol's own timeline independently:
        #
        #   [ train ] [ embargo ] [ val ] [ embargo ] [ test ]
        #
        # then merge across symbols and sort by real timestamp, so the merged
        # sets are in true chronological order — required for a realistic
        # sequential equity curve in backtest_strategy.
        emb = self.cfg.embargo_bars
        tr_idx_parts, va_idx_parts, te_idx_parts = [], [], []

        for sym in np.unique(symbol_arr):
            sym_idx = np.where(symbol_arr == sym)[0]
            n_sym = len(sym_idx)

            test_n = int(n_sym * self.cfg.test_split)
            val_n = int(n_sym * self.cfg.val_split)
            train_n = n_sym - test_n - val_n - 2 * emb

            if train_n <= 0:
                raise ValueError(
                    f"Symbol {sym}: val_split + test_split + 2*embargo_bars "
                    "leaves no room for training data — reduce those settings."
                )

            tr_end = train_n
            va_start = tr_end + emb
            va_end = va_start + val_n
            te_start = va_end + emb
            te_end = te_start + test_n

            tr_idx_parts.append(sym_idx[0:tr_end])
            va_idx_parts.append(sym_idx[va_start:va_end])
            te_idx_parts.append(sym_idx[te_start:te_end])

        tr_idx = np.concatenate(tr_idx_parts)
        va_idx = np.concatenate(va_idx_parts)
        te_idx = np.concatenate(te_idx_parts)

        # Sort into true chronological order across symbols
        tr_idx = tr_idx[np.argsort(dt_arr[tr_idx])]
        va_idx = va_idx[np.argsort(dt_arr[va_idx])]
        te_idx = te_idx[np.argsort(dt_arr[te_idx])]

        def _slice(idx):
            return dict(
                feature_arr=self.feature_arr[idx],
                symbol_arr=symbol_arr[idx],
                price_arr=price_arr[idx],
                max_ret=max_ret[idx],
                min_ret=min_ret[idx],
                close_ret=close_ret[idx],
                mbm_arr=mbm_arr[idx],
                dt_arr=dt_arr[idx],
            )

        self.train_data = _slice(tr_idx)
        self.val_data = _slice(va_idx)
        self.test_data = _slice(te_idx)

        log.info(
            "Train rows: %d  |  Val rows: %d  |  Test rows: %d  |  Embargoed/symbol: %d",
            len(tr_idx),
            len(va_idx),
            len(te_idx),
            2 * emb,
        )

        # ── 5. Internal train-fit / train-check split (used ONLY inside GA
        # fitness, per symbol + embargoed, same logic as above but carved out
        # of the TRAIN set only). The real val_data/test_data above are never
        # passed into fitness — they stay untouched until final reporting.
        check_emb = emb  # reuse same embargo size (>= label horizon)
        fit_idx_parts, check_idx_parts = [], []

        for sym in np.unique(symbol_arr[tr_idx]):
            sym_tr_idx = tr_idx[symbol_arr[tr_idx] == sym]
            sym_tr_idx = sym_tr_idx[np.argsort(dt_arr[sym_tr_idx])]
            n_sym_tr = len(sym_tr_idx)

            check_n = int(n_sym_tr * self.cfg.train_check_frac)
            fit_n = n_sym_tr - check_n - check_emb

            if fit_n <= 0:
                raise ValueError(
                    f"Symbol {sym}: train_check_frac + embargo leaves no room "
                    "for train-fit data — reduce train_check_frac."
                )

            fit_idx_parts.append(sym_tr_idx[0:fit_n])
            check_idx_parts.append(sym_tr_idx[fit_n + check_emb :])

        fit_idx = np.concatenate(fit_idx_parts)
        check_idx = np.concatenate(check_idx_parts)
        fit_idx = fit_idx[np.argsort(dt_arr[fit_idx])]
        check_idx = check_idx[np.argsort(dt_arr[check_idx])]

        self.train_fit_data = _slice(fit_idx)
        self.train_check_data = _slice(check_idx)

        log.info(
            "  (internal) Train-fit rows: %d  |  Train-check rows: %d",
            len(fit_idx),
            len(check_idx),
        )

        # ── 6. Walk-forward regime folds (carved from TRAIN-FIT only) ─────
        # Same per-symbol, chronological, embargoed logic as the splits
        # above, but producing N non-overlapping chunks instead of one.
        # Used only inside Phase-2 strategy_fitness -- never touches
        # val_data/test_data.
        n_wf = self.cfg.n_walk_forward_folds
        wf_emb = self.cfg.walk_forward_embargo
        wf_fold_idx_parts = [[] for _ in range(n_wf)]

        for sym in np.unique(symbol_arr[fit_idx]):
            sym_fit_idx = fit_idx[symbol_arr[fit_idx] == sym]
            sym_fit_idx = sym_fit_idx[np.argsort(dt_arr[sym_fit_idx])]
            n_sym_fit = len(sym_fit_idx)

            fold_size = (n_sym_fit - (n_wf - 1) * wf_emb) // n_wf
            if fold_size <= 0:
                raise ValueError(
                    f"Symbol {sym}: n_walk_forward_folds={n_wf} with "
                    f"walk_forward_embargo={wf_emb} leaves no room per fold "
                    "-- reduce n_walk_forward_folds or walk_forward_embargo."
                )

            cursor = 0
            for f in range(n_wf):
                start = cursor
                end = start + fold_size if f < n_wf - 1 else n_sym_fit
                wf_fold_idx_parts[f].append(sym_fit_idx[start:end])
                cursor = end + wf_emb

        self.walk_forward_folds = []
        wf_fold_row_idx: list[np.ndarray] = []
        for f in range(n_wf):
            fold_idx = np.concatenate(wf_fold_idx_parts[f])
            fold_idx = fold_idx[np.argsort(dt_arr[fold_idx])]
            wf_fold_row_idx.append(fold_idx)
            self.walk_forward_folds.append(_slice(fold_idx))

        log.info(
            "  (internal) Walk-forward folds (rows): %s",
            [len(f["symbol_arr"]) for f in self.walk_forward_folds],
        )

        # ── 7. Feature stability pre-filter (flags self.feature_info in place)
        # Reuses the SAME fold partition as the walk-forward folds above --
        # see compute_feature_stability docstring for why a multi-fold
        # comparison is used instead of a single first/second-half split.
        compute_feature_stability(
            df_enc,
            feature_cols,
            self.feature_info,
            wf_fold_row_idx,
            psi_threshold=self.cfg.feature_stability_psi_threshold,
        )

    # ── 11.2  Run full GA pipeline ────────────────────────────────────────
    # ── 11.2  Run full GA pipeline ────────────────────────────────────────
    # ── 11.2  Run full GA pipeline ────────────────────────────────────────

    def run(self) -> tuple[Strategy, dict]:
        if self.df is None:
            raise RuntimeError("Call load_data() first.")

        t_start = time.time()

        # Phase 1 — fitness only ever sees train_fit_data / train_check_data.
        # val_data and test_data are NOT passed in here.
        rule_ga = RuleGA(
            self.feature_info, self.train_fit_data, self.train_check_data, self.cfg
        )
        self.rule_pool = rule_ga.run()

        # Phase 2
        # Phase 2
        strat_ga = StrategyGA(
            self.rule_pool,
            self.feature_info,
            self.train_fit_data,
            self.train_check_data,
            self.cfg,
            walk_forward_folds=self.walk_forward_folds,
        )
        self.best_strategy, self.best_fit = strat_ga.run()

        # Per-symbol cross-validation (overfitting check)
        self.cv_scores = per_symbol_cross_validation(
            self.best_strategy,
            self.df,
            self.feature_arr,
            ohlc_arrays=self._ohlc_full,
            feature_info=self.feature_info,
            cfg=self.cfg,
        )

        direction = self.cfg.direction

        # Final evaluation.
        # train_data = FULL train set (fit + check), reported for reference.
        # val_data = reported for monitoring; never used by the GA.
        # test_data = one-time, fully untouched holdout — the only number
        # that should be trusted as a real generalization estimate.
        bt_kwargs = dict(
            bar_interval_minutes=self.cfg.bar_interval_minutes,
            holding_bars=self.cfg.holding_bars,
            capital_ceiling=self.cfg.capital_ceiling,
            fee_pct=self.cfg.fee_pct,
            min_position_notional=self.cfg.min_position_notional,
            leverage=self.cfg.leverage,
        )
        tr_metrics = backtest_strategy(
            self.best_strategy,
            **self.train_data,
            feature_info=self.feature_info,
            direction=direction,
            **bt_kwargs,
        )
        va_metrics = backtest_strategy(
            self.best_strategy,
            **self.val_data,
            feature_info=self.feature_info,
            direction=direction,
            **bt_kwargs,
        )
        te_metrics = backtest_strategy(
            self.best_strategy,
            **self.test_data,
            feature_info=self.feature_info,
            direction=direction,
            **bt_kwargs,
        )

        metrics = {
            "train": tr_metrics,
            "val": va_metrics,
            "test": te_metrics,
            "fitness": self.best_fit,
            "cv_scores_by_symbol": self.cv_scores,
            "elapsed_seconds": round(time.time() - t_start, 1),
        }

        self._log_summary(metrics)
        return self.best_strategy, metrics

    # ── 11.3  Output ──────────────────────────────────────────────────────

    def save_submission(
        self, path: str = "student_strategy_submission.json", direction: str = "short"
    ) -> None:
        if not self.best_strategy:
            raise RuntimeError("Run the system first.")
        output = encode_strategy(self.best_strategy, self.feature_info, direction)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=4, ensure_ascii=False)
        log.info("Submission saved → %s", path)
        print("\n" + "=" * 60)
        print("Strategy Preview:")
        print(json.dumps(output, indent=4))

    def save_rule_pool(self, path: str = "rule_pool.json") -> None:
        pool_out = [decode_rule(r, self.feature_info) for r in self.rule_pool]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(pool_out, f, indent=4, ensure_ascii=False)
        log.info("Rule pool saved → %s  (%d rules)", path, len(pool_out))

    # ── 11.4  Logging ─────────────────────────────────────────────────────

    @staticmethod
    def _log_summary(metrics: dict) -> None:
        tr = metrics["train"]
        va = metrics["val"]
        te = metrics["test"]
        log.info("=" * 60)
        log.info("FINAL RESULTS")
        log.info(
            "  Train  → profit=%.2f%%  drawdown=%.2f%%  trades=%d  sharpe=%.2f",
            tr["profit_pct"],
            tr["max_drawdown"] * 100,
            tr["n_trades"],
            tr["sharpe"],
        )
        log.info(
            "  Val    → profit=%.2f%%  drawdown=%.2f%%  trades=%d  sharpe=%.2f"
            "   (monitoring only — NOT used by the GA)",
            va["profit_pct"],
            va["max_drawdown"] * 100,
            va["n_trades"],
            va["sharpe"],
        )
        log.info(
            "  Test   → profit=%.2f%%  drawdown=%.2f%%  trades=%d  sharpe=%.2f"
            "   (true generalization estimate — untouched holdout)",
            te["profit_pct"],
            te["max_drawdown"] * 100,
            te["n_trades"],
            te["sharpe"],
        )
        log.info("  Fitness: %.4f", metrics["fitness"])
        log.info("  Elapsed: %.1f s", metrics["elapsed_seconds"])
        log.info("  CV by symbol: %s", metrics["cv_scores_by_symbol"])
        log.info("=" * 60)


# ============================================================================
# SECTION 12 – Entry Point
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GA Trading Bot — Experiment Runner")
    parser.add_argument(
        "--data", default="train_v3.csv", help="Path to training dataset (CSV or XLSX)"
    )
    parser.add_argument(
        "--direction",
        default="short",
        choices=["long", "short"],
        help="Trade direction to optimise (long | short)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output JSON path (default: long_rules.json or short_rules.json)",
    )
    parser.add_argument(
        "--p1-pop", type=int, default=200, help="Phase-1 population size"
    )
    parser.add_argument("--p1-gens", type=int, default=100, help="Phase-1 generations")
    parser.add_argument(
        "--p2-pop", type=int, default=100, help="Phase-2 population size"
    )
    parser.add_argument("--p2-gens", type=int, default=60, help="Phase-2 generations")
    parser.add_argument("--seed", type=int, default=25)
    args = parser.parse_args()

    out_path = args.out or f"{args.direction}_rules.json"

    cfg = GAConfig(
        data_path=args.data,
        direction=args.direction,
        random_seed=args.seed,
        p1_pop_size=args.p1_pop,
        p1_generations=args.p1_gens,
        p2_pop_size=args.p2_pop,
        p2_generations=args.p2_gens,
    )

    system = GATradingSystem(cfg)
    system.load_data()
    best_strategy, metrics = system.run()
    system.save_submission(out_path, direction=args.direction)
    system.save_rule_pool(f"{args.direction}_rule_pool.json")
