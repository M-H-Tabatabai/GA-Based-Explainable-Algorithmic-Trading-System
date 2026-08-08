# 🧬 GA-Based Explainable Algorithmic Trading System

<p align="center">
  <b>Intelligent Trading Rule Discovery Using Genetic Algorithms, Fuzzy-Encoded Market Features, and the Pittsburgh Approach</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Genetic%20Algorithm-Pittsburgh%20Approach-FF6F00?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Algorithmic-Trading-2E7D32?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Fuzzy%20Features-Enabled-7B1FA2?style=for-the-badge" />
  <img src="https://img.shields.io/badge/NumPy-Vectorized-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-Data%20Processing-150458?style=for-the-badge&logo=pandas&logoColor=white" />
</p>

---

## 📌 Overview

This project implements an **evolutionary optimization system for discovering explainable cryptocurrency trading strategies** from large-scale, preprocessed market data.

Instead of directly training a black-box predictive model, the system searches for **human-readable trading rules** using a Genetic Algorithm (GA). Each discovered strategy is represented as a collection of interpretable rules containing feature conditions, symbol filters, Take-Profit (TP), Stop-Loss (SL), and capital allocation.

The system follows the **Pittsburgh approach**, where an individual in the genetic population represents an entire trading strategy rather than a single rule.

The optimization process is divided into two evolutionary stages:

1. 🧩 **Phase 1 — Rule Evolution:** Discover high-quality individual trading rules.
2. 🧠 **Phase 2 — Strategy Evolution:** Combine the strongest rules into complete trading strategies.

The resulting strategy can then be exported as a structured JSON file containing human-readable trading conditions.

---

## 🎯 Project Objective

Financial market data is highly noisy, continuous, and difficult to describe using deterministic rules. Searching manually through hundreds of possible features and their combinations quickly becomes infeasible.

This project addresses that problem by:

* 🔎 Searching a large trading-rule space automatically
* 🧬 Using Genetic Algorithms for evolutionary optimization
* 🧠 Representing complete strategies using the Pittsburgh architecture
* 📊 Working with discretized / fuzzy-style market features
* 🎯 Optimizing Take-Profit, Stop-Loss, and capital allocation
* 🛡️ Penalizing overfitting and statistically unreliable rules
* 📉 Considering both profitability and drawdown
* 🔄 Testing robustness across multiple chronological periods
* 📈 Evaluating strategies using realistic portfolio-level capital constraints
* 📝 Producing an interpretable JSON representation of the final strategy

The ultimate goal is not simply to maximize historical profit, but to discover **sparse, interpretable, statistically more credible, and more robust trading strategies**.

---

# 🏗️ System Architecture

```text
                         ┌─────────────────────────┐
                         │     Market Dataset      │
                         │      CSV / XLSX         │
                         └────────────┬────────────┘
                                      │
                                      ▼
                         ┌─────────────────────────┐
                         │   Data Preprocessing    │
                         │                         │
                         │ • Feature Detection     │
                         │ • Fuzzy Encoding        │
                         │ • OHLC Label Returns    │
                         │ • Time-based Splitting  │
                         └────────────┬────────────┘
                                      │
                                      ▼
                         ┌─────────────────────────┐
                         │ Feature Stability Check │
                         │                         │
                         │       PSI Analysis      │
                         └────────────┬────────────┘
                                      │
                                      ▼
              ┌───────────────────────┴───────────────────────┐
              │                                               │
              ▼                                               ▼
   ┌─────────────────────────┐                    ┌─────────────────────────┐
   │       PHASE 1           │                    │       Training Data     │
   │       Rule GA            │                    │     + Train Check       │
   │                         │                    └─────────────────────────┘
   │ Single Rule Evolution   │
   │                         │
   │ • Selection             │
   │ • Crossover             │
   │ • Mutation              │
   │ • Significance Check    │
   │ • Stability Check       │
   └────────────┬────────────┘
                │
                │ Top-K Rules
                ▼
   ┌─────────────────────────┐
   │       PHASE 2           │
   │     Strategy GA         │
   │                         │
   │ Complete Strategy       │
   │ Evolution               │
   │                         │
   │ • Rule Selection        │
   │ • Rule Crossover        │
   │ • Rule Mutation         │
   │ • Walk-Forward Check    │
   └────────────┬────────────┘
                │
                ▼
   ┌─────────────────────────┐
   │   Best Trading Strategy │
   └────────────┬────────────┘
                │
       ┌────────┴─────────┐
       ▼                  ▼
┌───────────────┐  ┌────────────────────┐
│ Cross-Symbol  │  │ Final Backtesting  │
│ Cross-Validation│ │                    │
└───────┬───────┘  │ Train / Val / Test │
        │          └─────────┬──────────┘
        └────────────┬───────┘
                     ▼
          ┌─────────────────────┐
          │ Human-Readable JSON │
          │      Strategy       │
          └─────────────────────┘
```

---

# 🧬 Pittsburgh Approach

The project uses the **Pittsburgh-style representation** for evolutionary rule-based learning.

In this architecture:

> **One chromosome = One complete trading strategy**

A strategy consists of multiple ordered rules:

```text
Strategy
│
├── Rule 1
│   ├── Symbol subset
│   ├── Feature conditions
│   ├── Take-Profit
│   ├── Stop-Loss
│   └── Capital allocation
│
├── Rule 2
│   ├── Symbol subset
│   ├── Feature conditions
│   ├── Take-Profit
│   ├── Stop-Loss
│   └── Capital allocation
│
├── Rule 3
│   └── ...
│
└── Rule N
```

This differs from the Michigan approach, where each individual typically represents a single rule.

The Pittsburgh representation allows the Genetic Algorithm to directly optimize **complete rule sets**, including the interaction and ordering of multiple rules.

---

# 🧩 Rule Representation

Each rule is represented by the following components:

| Component     | Description                                                |
| ------------- | ---------------------------------------------------------- |
| `symbol_mask` | Set of cryptocurrency symbol IDs to which the rule applies |
| `conditions`  | One encoded condition per feature                          |
| `tp`          | Take-Profit percentage                                     |
| `sl`          | Stop-Loss percentage                                       |
| `capital_pct` | Percentage of equity allocated to the position             |

A simplified rule can be viewed as:

```text
IF
    symbol ∈ {1, 4, 7}
    AND feature_A = High
    AND feature_B = Weak Bullish
    AND feature_C = Very Low
THEN
    Take Profit = 5.0%
    Stop Loss  = 2.0%
    Capital    = 10%
```

This representation makes the resulting strategies considerably easier to inspect than a neural-network policy.

---

# 🧠 Fuzzy / Discrete Feature Representation

The input dataset contains market features represented through discrete semantic classes rather than arbitrary continuous values.

The implementation automatically detects the feature representation based on the observed values.

Five main feature modes are supported:

| Feature Type     | Number of Classes | Example                           |
| ---------------- | ----------------: | --------------------------------- |
| 🔘 Binary        |                 2 | Inactive / Active                 |
| 🔘 Ternary       |                 3 | Negative / Neutral / Positive     |
| 📊 Positive      |                 5 | Very Low → Very High              |
| 📉 Sparse Signed |                 5 | Strong Negative → Strong Positive |
| 📈 Signed        |                10 | Extreme Bearish → Extreme Bullish |

### Binary

```text
0 → Inactive
1 → Active
```

### Ternary

```text
0 → Negative
1 → Neutral
2 → Positive
```

### Positive

```text
0 → Very Low
1 → Low
2 → Medium
3 → High
4 → Very High
```

### Sparse Signed

```text
0 → Strong Negative
1 → Weak Negative
2 → Exactly Zero
3 → Weak Positive
4 → Strong Positive
```

### Signed

```text
0 → Extreme Bearish
1 → Strong Bearish
2 → Bearish
3 → Weak Bearish
4 → Neutral Negative
5 → Neutral Positive
6 → Weak Bullish
7 → Bullish
8 → Strong Bullish
9 → Extreme Bullish
```

---

# 🚫 Don't-Care Conditions

One of the most important concepts in the system is the **Don't-Care condition**.

A rule does not need to specify a value for every available feature.

For example, if the dataset contains 50 features, a useful rule might only depend on three:

```text
Feature A = High
Feature B = Weak Bullish
Feature C = Low

Feature D = Don't-Care
Feature E = Don't-Care
Feature F = Don't-Care
...
```

The Don't-Care value is encoded as a value **one unit larger than the maximum valid class index**.

For example:

```text
Binary:
0 = Inactive
1 = Active
2 = Don't-Care
```

This allows the optimizer to search for **sparse rules** instead of highly specific rules involving dozens of simultaneous conditions.

The implementation also explicitly limits the number of active conditions per rule.

Default configuration:

```text
Minimum active conditions: 2
Maximum active conditions: 3
```

This helps control rule complexity and reduces the risk of overfitting.

---

# 🔄 Feature Encoding Alignment

A key part of the implementation is the `encode_features_aligned()` function.

The encoded feature values are generated using fixed thresholds designed to match the evaluator's rule interpretation.

For example, positive features use:

```text
[-∞, 0.2, 0.4, 0.6, 0.8, +∞]
```

Sparse signed features use:

```text
[-∞, -0.25, -1e-5, 1e-5, 0.25, +∞]
```

Signed features use ten fixed bins:

```text
[-∞, -0.8, -0.6, -0.4, -0.2,
  0.0, 0.2, 0.4, 0.6, 0.8, +∞]
```

This alignment is important because a condition discovered by the optimizer must represent the **same raw-value range** when interpreted by the external evaluator.

---

# 🧬 Phase 1 — Rule Evolution

The first stage is implemented by the `RuleGA` class.

Its objective is to discover a pool of high-quality individual trading rules.

### Workflow

```text
Random Rule Population
          │
          ▼
     Rule Fitness
          │
          ▼
   Tournament Selection
          │
          ▼
       Crossover
          │
          ▼
        Mutation
          │
          ▼
       New Rules
          │
          └───────────────┐
                          │
                     Repeat
                          │
                          ▼
                    Top-K Rules
```

The default configuration uses:

```text
Population size: 200
Generations:     100
Elite fraction:  6%
Tournament size: 4
Crossover rate:  70%
Mutation rate:   30%
Top-K rules:     40
```

The algorithm also supports:

* 🏆 Elitism
* 🎲 Tournament selection
* 🔀 Uniform condition crossover
* 🧮 Arithmetic crossover for TP/SL/capital
* 🧬 Symbol-mask crossover
* 🧪 Gaussian parameter mutation
* 🔄 Adaptive mutation
* ⏹️ Early stopping

---

# 🧠 Rule Fitness

The Phase-1 fitness function evaluates individual rules based on multiple criteria.

The main components include:

### 📈 Profitability

Higher trading profit improves fitness.

### 📉 Drawdown

Strategies with larger drawdowns are penalized.

### 🔢 Trade Count

Rules producing too few trades receive a penalty.

This prevents the optimizer from selecting extremely rare rules that happen to produce an attractive result by chance.

### 📊 Train / Train-Check Gap

The rule is evaluated on both the training subset and an internal train-check subset.

A large difference between their performance results in an overfitting penalty.

### 📐 Statistical Significance

The system calculates a per-trade t-statistic.

Rules whose average PnL is not sufficiently distinguishable from zero are penalized.

Default threshold:

```text
Minimum |t-stat| = 1.5
```

### 🔄 Temporal Stability

Matched trades are divided into chronological chunks.

A rule that only performs well during one isolated period receives a stability penalty.

### 🧩 Rule Complexity

Excessive use of Don't-Care conditions is penalized to discourage unnecessarily broad rules.

---

# 🧠 Phase 2 — Strategy Evolution

After Phase 1, the strongest rules are passed to `StrategyGA`.

Instead of evolving individual rules, Phase 2 evolves **complete strategies**.

Each individual contains multiple rules sampled from the Phase-1 rule pool.

Default configuration:

```text
Population size:      200
Generations:          100
Rules per strategy:   4
Elite fraction:       10%
Tournament size:      4
Crossover rate:       65%
Mutation rate:        30%
```

### Strategy-Level Crossover

The implementation uses one-point crossover on the ordered rule lists.

```text
Parent A:
[R1, R2, R3, R4]

Parent B:
[R5, R6, R7, R8]

              ↓ crossover

Child A:
[R1, R2, R7, R8]

Child B:
[R5, R6, R3, R4]
```

### Strategy-Level Mutation

Mutation can:

* Replace a rule with another rule from the pool
* Mutate an existing rule
* Swap rule positions

This allows the algorithm to optimize both the **composition** and **ordering** of the final strategy.

---

# 📊 Strategy Fitness

Phase 2 uses a risk-adjusted fitness function with **Calmar-inspired optimization**.

The main objective is based on:

```text
Calmar ≈ Return / Maximum Drawdown
```

The fitness also includes penalties for:

* 📉 Excessive drawdown
* ⚠️ Train / train-check performance gaps
* 🔢 Insufficient trades
* 💰 Excessive capital concentration
* 🧩 Strategy complexity
* 🔄 Walk-forward inconsistency
* 💥 Poor worst-fold performance

The Calmar contribution is capped to prevent extremely small-trade or near-zero-drawdown solutions from dominating the optimization.

---

# 🛡️ Overfitting Control

Overfitting is one of the major challenges when applying evolutionary algorithms to financial data.

Because a Genetic Algorithm can search through a huge number of possible rule combinations, it can easily discover patterns that exist only because of random historical noise.

This implementation includes several independent mechanisms to reduce that risk.

---

## 1. ⏳ Time-Based Data Splitting

The dataset is divided chronologically into training, validation, and final test sections.

The configuration includes:

```text
Validation split: 10%
Test split:       10%
```

The final test set is treated as an untouched holdout.

The GA does **not** use the final test set during optimization.

---

## 2. 🚧 Embargo Period

An embargo of 288 bars is used around split boundaries.

This is aligned with the longest label horizon:

```text
label_*_288
```

The purpose is to reduce look-ahead leakage caused by future-dependent labels.

---

## 3. 🔍 Train-Check Split

A portion of the training data is reserved as an internal train-check set.

Default:

```text
Train-check fraction = 25%
```

The GA evaluates candidates against both training and train-check data and penalizes large performance gaps.

Importantly, this is different from the final validation and test sets.

---

## 4. 🔄 Walk-Forward Robustness

Phase 2 evaluates strategies across multiple chronological folds.

Default:

```text
Number of walk-forward folds = 3
Embargo between folds        = 288 bars
Minimum profitable folds     = 60%
```

A strategy that performs well only during one historical period can therefore receive a significant penalty.

This specifically targets **regime-dependent strategies**.

---

## 5. 📐 Population Stability Index — PSI

Before rule evolution, the system checks feature stability across chronological folds.

The implementation calculates the Population Stability Index:

```text
PSI = Σ (p_b - p_a) × ln(p_b / p_a)
```

The worst pairwise PSI across the folds is recorded for every feature.

Default threshold:

```text
PSI threshold = 0.15
```

Features exceeding the threshold are flagged as unstable.

They are not deleted from the dataset, but they are prevented from being selected as **new active conditions** during rule generation and mutation.

---

## 6. 📊 Statistical Significance

Rules with weak statistical evidence are penalized.

The system uses the per-trade PnL distribution to calculate a t-statistic:

```text
t = mean(PnL) / (std(PnL) / √N)
```

This helps reduce the probability that the GA selects a rule simply because it achieved a favorable average return through random variation.

---

## 7. 🔬 Per-Symbol Cross-Validation

After the best strategy is discovered, the system performs cross-validation separately for each symbol.

This helps identify strategies whose performance is strongly dependent on a particular time period or symbol.

The final report includes:

```text
CV scores by symbol
```

---

# 💹 Realistic Portfolio Backtesting

The strategy-level backtester is designed to model portfolio-level capital management rather than simply summing independent trade returns.

The engine considers:

* ⏱️ Entry timestamps
* ⏳ Holding duration
* 💰 Available equity
* 📊 Position sizing
* 🔒 Maximum total exposure
* 💸 Trading fees
* 🪙 Minimum position notional
* ⚖️ Leverage
* 📉 Drawdown
* 🏁 Position release events

Default settings include:

```text
Bar interval:          5 minutes
Holding period:        288 bars
Capital ceiling:       100%
Minimum position size: $1
Leverage:              1×
Fee:                   0.20%
```

At a 5-minute interval, 288 bars correspond to approximately:

```text
24 hours
```

---

# 📈 Trade Outcome Modeling

The system uses the dataset's OHLC-style future labels to determine trade outcomes.

The relevant labels are:

```text
label_open_next
label_close_288
label_min_288
label_max_288
label_max_before_min
```

From these labels, the implementation derives:

```text
Maximum return
Minimum return
Closing return
Take-Profit / Stop-Loss ordering
```

This allows the backtester to determine whether TP or SL was reached first.

Both trading directions are supported:

```text
long
short
```

For example, for a short position:

```text
TP hit → minimum future return reaches -TP
SL hit → maximum future return reaches +SL
```

The `label_max_before_min` information is used when both TP and SL are reached within the future horizon.

---

# 💰 Capital Management

Each rule specifies a capital allocation:

```text
capital_pct
```

For example:

```text
capital_pct = 10.0
```

means approximately:

```text
10% of available equity
```

The portfolio simulator limits total concurrent exposure using:

```text
capital_ceiling
```

If the requested position cannot be fully allocated because of existing open positions, the available capacity is used.

Trades below the minimum notional threshold are skipped.

This makes Phase 2 and final reporting substantially closer to a capital-managed portfolio simulation than a simple independent-trade backtest.

---

# 🧪 Genetic Operators

The implementation contains several evolutionary operators.

## 🎯 Tournament Selection

A random subset of individuals is sampled and the highest-fitness individual wins the tournament.

```text
Population
    │
    ├── Random candidates
    │
    ├── Random candidates
    │
    └── Random candidates
            │
            ▼
      Best candidate
```

---

## 🔀 Rule Crossover

Rule crossover combines:

* Feature conditions
* Symbol masks
* TP
* SL
* Capital allocation

Condition genes use uniform crossover.

Numeric parameters use an arithmetic blending strategy.

---

## 🧬 Rule Mutation

Mutation can modify:

* Feature conditions
* Don't-Care states
* TP
* SL
* Capital allocation
* Symbol membership

New active feature conditions are restricted to stable features whenever possible.

The number of active conditions is also constrained by the configured minimum and maximum.

---

## 🔄 Adaptive Mutation

Mutation probability can decay throughout the evolutionary process.

Default decay:

```text
mutation_probability *= 0.98
```

with a lower bound of:

```text
0.05
```

This encourages greater exploration during early generations and more stable optimization later.

---

# 🏆 Elitism & Early Stopping

Both evolutionary phases use elitism.

The best individuals from the current generation are copied directly into the next generation.

The system also supports early stopping.

Default:

```text
Early stopping patience = 15 generations
```

If the best fitness does not improve for the configured number of generations, the evolutionary process terminates early.

This can significantly reduce unnecessary computation when the population has already converged.

---

# 🧹 Rule Diversity

At the end of Phase 1, the system does not simply select the top `K` rules.

It also attempts to avoid excessive similarity between selected rules.

Rules are compared using their active conditions, and highly similar rules are filtered.

The implementation uses:

```text
Similarity threshold > 70%
```

as the criterion for considering two rules too similar.

This encourages the Phase-2 rule pool to contain more diverse trading patterns.

---

# 📝 Human-Readable Strategy Output

The optimized internal representation is converted into a human-readable JSON structure.

For example:

```json
{
    "direction": "short",
    "rules_set": [
        {
            "tp": 5.0,
            "sl": 2.0,
            "capital_pct": 10.0,
            "conditions": [
                "symbol is 1",
                "symbol is 4",
                "[rsi_14] IS Weak Bearish",
                "[vol_over_ema20] IS Very High",
                "[breakout_strength_20] IS Low"
            ]
        }
    ]
}
```

The encoder automatically converts integer feature classes into their semantic labels.

For example:

```text
6
```

may become:

```text
Weak Bullish
```

depending on the feature's vocabulary.

This makes the final strategy significantly easier for humans to interpret and inspect.

---

# 📊 Evaluation Metrics

The backtesting engine reports several metrics:

| Metric            | Description                                    |
| ----------------- | ---------------------------------------------- |
| 💰 `profit_pct`   | Total portfolio return                         |
| 📉 `max_drawdown` | Maximum observed drawdown                      |
| 🔢 `n_trades`     | Number of executed trades                      |
| 📈 `sharpe`       | Annualized-style risk-adjusted return estimate |
| ⚖️ `calmar`       | Return relative to maximum drawdown            |

The final execution also reports:

* Fitness score
* Elapsed runtime
* Cross-validation scores by symbol

---

# 📁 Output Files

Running the program generates a human-readable strategy JSON file.

By default:

```text
long_rules.json
```

or:

```text
short_rules.json
```

depending on the selected direction.

A rule-pool file is also generated:

```text
long_rule_pool.json
```

or:

```text
short_rule_pool.json
```

The submission JSON follows the general structure:

```json
{
    "direction": "short",
    "rules_set": [
        {
            "tp": 3.5,
            "sl": 2.0,
            "capital_pct": 10.0,
            "conditions": [
                "symbol is 1",
                "[feature_a] IS High",
                "[feature_b] IS Weak Bullish"
            ]
        }
    ]
}
```

---

# ⚙️ Configuration

Most algorithmic parameters are centralized in the `GAConfig` dataclass.

This makes it possible to adjust the optimization process without changing the core algorithm.

Important parameters include:

```python
GAConfig(
    data_path="train_v3.csv",
    direction="short",

    p1_pop_size=200,
    p1_generations=100,

    p2_pop_size=200,
    p2_generations=100,

    p2_rules_per_strategy=4,

    min_conditions=2,
    max_conditions=3,

    tp_range=(3.0, 10.0),
    sl_range=(1.0, 3.0),

    capital_range=(5.0, 15.0),

    holding_bars=288,
    capital_ceiling=1.0,

    fee_pct=0.20,

    random_seed=20
)
```

---

# 🚀 Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Activate it on Linux/macOS:

```bash
source venv/bin/activate
```

Install the required dependencies:

```bash
pip install numpy pandas openpyxl
```

---

# ▶️ Running the System

The main program supports command-line arguments.

### Short Strategy

```bash
python code.py --data train_v3.csv --direction short
```

### Long Strategy

```bash
python code.py --data train_v3.csv --direction long
```

### Custom Output Path

```bash
python code.py \
    --data train_v3.csv \
    --direction short \
    --out short_strategy.json
```

### Custom Phase-1 Configuration

```bash
python code.py \
    --data train_v3.csv \
    --direction short \
    --p1-pop 200 \
    --p1-gens 100
```

### Custom Phase-2 Configuration

```bash
python code.py \
    --data train_v3.csv \
    --direction short \
    --p2-pop 100 \
    --p2-gens 60
```

### Custom Random Seed

```bash
python code.py \
    --data train_v3.csv \
    --direction short \
    --seed 25
```

The command-line interface supports:

```text
--data
--direction
--out
--p1-pop
--p1-gens
--p2-pop
--p2-gens
--seed
```

---

# 🧪 Input Data Requirements

The system supports:

```text
CSV
XLSX
```

The dataset is expected to contain metadata columns such as:

```text
datetime
symbol
```

or:

```text
symbol_id
```

which is normalized internally to:

```text
symbol
```

The trading labels expected by the backtesting engine are:

```text
label_open_next
label_close_288
label_min_288
label_max_288
label_max_before_min
```

All remaining columns are treated as candidate features.

---

# 🔬 Complete Optimization Pipeline

The complete workflow can be summarized as:

```text
1. Load Dataset
       ↓
2. Detect Feature Types
       ↓
3. Encode Features Using Evaluator-Aligned Bins
       ↓
4. Calculate Future OHLC Returns
       ↓
5. Create Chronological Train / Validation / Test Splits
       ↓
6. Apply Embargo Around Split Boundaries
       ↓
7. Build Walk-Forward Folds
       ↓
8. Calculate Feature Stability Using PSI
       ↓
9. Phase 1 — Evolve Individual Rules
       ↓
10. Apply Significance & Stability Filters
       ↓
11. Select Diverse Top-K Rules
       ↓
12. Phase 2 — Evolve Complete Strategies
       ↓
13. Apply Walk-Forward Robustness Checks
       ↓
14. Select Best Strategy
       ↓
15. Perform Per-Symbol Cross-Validation
       ↓
16. Evaluate on Train / Validation / Test
       ↓
17. Convert Strategy to Human-Readable JSON
       ↓
18. Save Final Strategy
```

---

# 📈 Why This Approach?

Traditional optimization of trading rules can suffer from several problems:

```text
Huge Search Space
       +
Financial Noise
       +
Multiple Comparisons
       +
Regime Changes
       +
Overfitting
       +
Capital Constraints
       ↓
Unreliable Trading Strategies
```

This project attempts to address these challenges through a combination of:

```text
Genetic Search
      +
Sparse Rules
      +
Risk-Adjusted Fitness
      +
Statistical Significance
      +
Feature Stability
      +
Walk-Forward Validation
      +
Cross-Symbol Validation
      +
Capital-Aware Backtesting
      +
Untouched Test Holdout
```

The result is an evolutionary trading system designed not only to find profitable historical patterns, but also to encourage **simplicity, robustness, and interpretability**.

---

# 🧠 Key Design Principles

### 1. 🎯 Optimize Strategies, Not Just Predictions

The objective is to discover complete trading strategies rather than simply predict the next market movement.

### 2. 🧩 Keep Rules Sparse

Only a small number of feature conditions are activated in each rule.

### 3. 📊 Optimize Risk-Adjusted Performance

Profit alone is not sufficient. Drawdown and risk-adjusted performance are explicitly considered.

### 4. 🛡️ Fight Overfitting

Multiple independent mechanisms are used to reduce the probability of discovering purely historical noise.

### 5. 🔄 Test Multiple Market Regimes

Walk-forward folds evaluate whether a strategy can remain profitable across separated chronological periods.

### 6. 🧠 Preserve Interpretability

The final output consists of understandable conditions such as:

```text
[rsi_14] IS Weak Bullish
[vol_over_ema20] IS Very High
```

rather than opaque model parameters.

### 7. 💰 Respect Portfolio Constraints

The strategy is evaluated with position sizing, capital ceilings, fees, holding periods, and exposure constraints.

---

# 📚 Technologies

The project is implemented primarily using:

* 🐍 **Python**
* 🧮 **NumPy**
* 🐼 **Pandas**
* 📊 **Pandas Excel support**
* 🧬 **Custom Genetic Algorithm implementation**
* 📈 **Vectorized numerical backtesting**
* 📦 **JSON-based strategy serialization**
* ⚡ **Multiprocessing support**

---

# 📂 Project Structure

A typical repository structure can look like:

```text
.
├── code.py
├── train_v3.csv
├── README.md
│
├── short_rules.json
├── short_rule_pool.json
│
├── long_rules.json
└── long_rule_pool.json
```

The exact dataset and generated output files depend on the experiment being executed.

---

# ⚠️ Important Notes

This project is an **algorithmic trading research and optimization system**.

The generated strategies are based on historical data and evolutionary optimization. Historical performance does not guarantee future performance.

The final test set is intentionally kept outside the optimization process and should be treated as the most meaningful estimate of out-of-sample generalization available within this experimental setup.

The system is designed for research, experimentation, and educational purposes rather than providing financial advice.

---

# 👨‍💻 Project Context

This project was developed as part of a **Big Data course project** focused on:

> **Designing an evolutionary optimization system for generating an explainable, data-driven trading knowledge base from financial market data.**

The project focuses on combining:

```text
Big Data
   +
Evolutionary Optimization
   +
Fuzzy / Discrete Feature Representation
   +
Algorithmic Trading
   +
Explainable Rule-Based Systems
```

---

# ⭐ Highlights

```text
🧬 Pittsburgh Genetic Algorithm
🧩 Two-Phase Rule & Strategy Evolution
🧠 Fuzzy-Encoded Market Features
🚫 Sparse Don't-Care Conditions
📈 Risk-Adjusted Fitness
📉 Drawdown-Aware Optimization
📊 Statistical Significance Testing
🔄 Walk-Forward Regime Validation
📐 PSI-Based Feature Stability
🔬 Per-Symbol Cross-Validation
💰 Capital-Constrained Backtesting
💸 Fee-Aware PnL Calculation
📝 Human-Readable JSON Strategies
⚡ Vectorized Numerical Computation
⏹️ Early Stopping
🔄 Adaptive Mutation
```

---

# 📜 License

Add your preferred license here, for example:

```text
MIT License
```

or include the full license text in a separate `LICENSE` file.

---

<p align="center">
  <b>🧬 Evolve Rules. Discover Strategies. Understand the Market.</b>
</p>

<p align="center">
  ⭐ If you find this project useful, consider giving the repository a star!
</p>
