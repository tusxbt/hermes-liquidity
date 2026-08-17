# Hermes

An onchain intelligence agent for Solana liquidity providers. It tracks wallets,
reads the narrative around a token, and answers the question that actually
matters when a chart moves: **who did that, and why.**

Hermes analyses. It never signs, sends, or moves funds — there is no wallet key
anywhere in this codebase.

```
$ hermes why 7GCihgDB8fe6KNjn2MYtkzZcRjQy3t9GHdC8uHYmW2hr
╭───────────────────────────── detected move ──────────────────────────────╮
│   move       ▼ -38.40%                                                   │
│   window     15 minutes                                                  │
│   price      $0.00004120 → $0.00002538                                   │
│   volume     $284.3k (11.4× normal)                                      │
│   z-score    -3.71                                                       │
│   severity   HIGH                                                        │
╰──────────────────────────────────────────────────────────────────────────╯
╭──────────────────────────── ranked hypotheses ───────────────────────────╮
│ 1. Single wallet dumped into the pool at size  (74% confidence)          │
│      9WzDXwBbmkg8ZTbNMqUxvQRAyrZzDsGYdLVL9zYtAWWM net $86,400            │
│      (29.1% of $297,000 liquidity) across 6 swaps                        │
│ 2. Social/narrative catalyst  (50% confidence)                           │
│      14 posts in the move window                                         │
╰──────────────────────────────────────────────────────────────────────────╯
```

## What it does

| Command | Question it answers |
|---|---|
| `hermes token <mint>` | Is this token safe? Mint/freeze authority, holder concentration, exit liquidity, scored risk flags |
| `hermes why <mint>` | Why did it pump or dump? Detects the move, pulls every swap around it, ranks causes with the transactions behind each |
| `hermes wallet <addr>` | Is this wallet worth copying? Holdings, realised PnL per token, win rate, smart-money score |
| `hermes lore <mint>` | What's the story? Mention volume, the accounts driving it, and whether the conversation is real or manufactured |
| `hermes lp <mint>` | Should I provide liquidity? Fee APR against impermanent loss and the cost of exiting |
| `hermes price <mint>` | Price plus a real exit test — what a $1,000 sale actually returns |
| `hermes ask "…"` | Anything, in plain language. Claude picks the tools and shows its evidence |
| `hermes chat` | The same, as a session |
| `hermes watch` | Poll your watchlist and alert to Telegram on pumps, dumps, and tracked-wallet activity |

## Install

```bash
git clone <this repo> && cd hermes-liquidity
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

cp config.example.yaml config.yaml
cp .env.example .env        # then fill in whichever keys you have
hermes doctor               # shows what's active
```

## API keys — what each one buys you

**Hermes works with zero keys.** Price, liquidity, holders, mint authorities,
risk flags, LP economics and exit tests all run on free endpoints. Each key
unlocks a layer:

| Key | Unlocks | Without it |
|---|---|---|
| `HELIUS_API_KEY` | Parsed swap data — net flow per wallet, whale detection, LP add/remove events, wallet PnL | Hermes sees *that* price moved, not *who* moved it. **This is the one worth getting first** (free tier at [helius.dev](https://helius.dev)) |
| `ANTHROPIC_API_KEY` | `ask` / `chat`, and Claude-written alert narratives | Heuristics still produce ranked hypotheses with evidence; you just read them yourself |
| `X_BEARER_TOKEN` | The lore layer — narrative, mention velocity, bot detection | Onchain analysis only |
| `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` | Alert delivery from `hermes watch` | Alerts print to the console |

GMGN (smart-money labels, wallet win rates, candles) needs no key but has no
official API and sits behind Cloudflare, so it fails intermittently by design.
Every conclusion Hermes draws is also derivable from Helius + RPC; GMGN is a
convenience layer, never the sole basis for a verdict. Set `enable_gmgn: false`
to skip it.

## Monitoring

```bash
hermes watchlist add token DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263
hermes watchlist add wallet 5Q544fKrFoe6tsEbD7S8EmxGTJYAKtTVhAW5Q5pge4j1 --label "smart money"
hermes watch --once    # single pass, verify it works
hermes watch           # daemon
```

Each pass records a price snapshot, detects anomalies, and for anything at
medium severity or above runs the full causal analysis before alerting. Alerts
are de-duplicated by a 15-minute fingerprint, so a move that keeps extending
re-alerts but the same detection across consecutive polls does not.

Detection needs candles. GMGN supplies them when reachable; otherwise Hermes
falls back to its own recorded snapshots, which means the first few hours of
watching a new token build the baseline before detection becomes useful.

## How it works

```
sources/    one module per upstream API (DexScreener, Helius, Jupiter, RPC, GMGN, X)
              ↓ normalised into models.py dataclasses
analysis/   deterministic heuristics — anomaly detection, risk scoring, PnL,
            hypothesis ranking, LP maths. No model calls happen here.
              ↓ evidence
agent/      Claude reads the evidence and writes the verdict
alerts/     composition and Telegram delivery
```

The split is deliberate: **the forensics work without an API key.** `hermes why`
produces ranked hypotheses with supporting transactions whether or not Claude is
in the loop; the agent turns that into prose and decides which tools to reach
for. That also makes the interesting logic testable — 70 tests run with no
network access.

### Pump/dump detection

A move must clear two bars: an absolute percentage floor *and* statistical
unusualness for that specific token (z-score against its own recent returns, or
a genuine volume spike). The floor alone would miss nothing on a stablecoin and
fire constantly on a low-float memecoin; the z-score alone would fire on any
quiet token's first real trade. Overlapping detections across a sustained move
are merged into one anomaly. Tune both in `config.yaml` under `thresholds`.

### Causality

For a detected window, Hermes pulls swaps and liquidity events from 15 minutes
before to 5 minutes after (sells that set up a dump usually land just before the
candle that registers it), aggregates net USD flow per wallet, then tests a fixed
set of hypotheses: liquidity pulled, single whale relative to pool depth, broad
participation, coordinated buy cluster, social catalyst. Each carries its
evidence and a confidence, and the ranking is a pure function — no model in the
loop, so it's reproducible and testable.

When nothing clears a threshold, it says "no dominant cause identified" and
explains what's missing. That's a feature.

## Known limits

- **PnL is reconstructed from swap history** with weighted-average cost basis.
  Transfers in, airdrops and cross-DEX routing distort it. The report gives you
  the trade count so you can discount accordingly.
- **A smart-money score from twelve trades is noise.** The score is labelled
  "thin sample" below ten trades; treat it as a filter, not a verdict.
- **Fee APR assumes today's volume repeats forever** and your pool share stays
  constant. Both are optimistic. The IL comparison next to it is the honest half.
- **Social data is the most manipulated input.** Hermes flags single-author
  conversations, sub-500-follower clusters and zero-engagement volume, but a
  well-funded campaign will still look organic.
- **Correlation in a 5-minute window is not causation.** Several wallets selling
  together may be reacting to one signal rather than coordinating. Hermes says
  which reading the evidence supports; it doesn't pretend the distinction is
  settled.
- **Robinhood is not integrated.** Hermes covers the Solana side only.

## Development

```bash
pip install -e ".[dev]"
pytest          # 70 tests, no network required
```

Tests stub `HttpClient.request_json` with a fixture router, so everything above
the HTTP boundary is the real code path — including SPL mint decoding from
actual 82-byte account bytes.

## Adding a data source

1. New module in `hermes/sources/`, returning `hermes.models` types.
2. Wire it into `Hermes.__init__` in `context.py`.
3. If it needs a key, add it to `Config` and to `capabilities()` so `hermes
   doctor` reports it.
4. Degrade gracefully — return empty, don't raise. A missing source should
   narrow the analysis, not break it.
