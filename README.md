# Hermes

An onchain intelligence agent for Solana liquidity providers. It tracks wallets,
reads the narrative around a token, and answers the question that actually
matters when a chart moves: **who did that, and why.**

Runs on **NousResearch Hermes** by default (self-hosted or hosted), with
Anthropic Claude available as an alternative backend — same tools, same data,
one line of config apart.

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
| `hermes ask "…"` | Anything, in plain language. The model picks the tools and shows its evidence |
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

## Choosing the model backend

The analysis layer never calls a model, so the backend only affects the
narrative and tool-selection layer. Switch with one line in `config.yaml`:

```yaml
agent:
  backend: hermes    # or: claude
```

### NousResearch Hermes (default)

Works against anything that speaks OpenAI-compatible `/v1/chat/completions`.
Point `base_url` at your server:

```bash
# vLLM — recommended: --tool-call-parser hermes makes the server parse tool
# calls natively, which is more reliable than parsing them out of the text
vllm serve NousResearch/Hermes-4-70B \
  --enable-auto-tool-choice --tool-call-parser hermes --port 8000
# → base_url: http://localhost:8000/v1

# Ollama — easiest to start with; no tool parser, so Hermes parses the
# <tool_call> text itself (native_tools: auto handles both)
ollama serve && ollama pull hermes3:8b
# → base_url: http://localhost:11434/v1   model: hermes3:8b

# OpenRouter — no GPU needed
# → base_url: https://openrouter.ai/api/v1
#   model: nousresearch/hermes-4-70b   + OPENROUTER_API_KEY in .env
#   and api_key_env: OPENROUTER_API_KEY in config.yaml
```

Confirm the exact model string against your provider's model list — a wrong
one returns 404, and the tags differ between vLLM, Ollama and OpenRouter.

**Model size matters more here than anywhere else in the stack.** The hard part
of this job is not describing data, it's deciding which tool answers a question
and then weighing conflicting evidence honestly. In testing, the 8B models
follow the tool-routing rules but are noticeably weaker at the second half —
they tend to report the top-ranked hypothesis as *the* answer rather than
weighing it against the alternatives. 70B is the size where the judgement holds
up. Start at 8B to check the plumbing, then move up.

### Anthropic Claude

```yaml
agent:
  backend: claude
```
Needs `ANTHROPIC_API_KEY`. Nothing else changes.

## API keys — what each one buys you

**Hermes works with zero keys.** Price, liquidity, holders, mint authorities,
risk flags, LP economics and exit tests all run on free endpoints. Each key
unlocks a layer:

| Key | Unlocks | Without it |
|---|---|---|
| `HELIUS_API_KEY` | Parsed swap data — net flow per wallet, whale detection, LP add/remove events, wallet PnL | Hermes sees *that* price moved, not *who* moved it. **This is the one worth getting first** (free tier at [helius.dev](https://helius.dev)) |
| A model backend | `ask` / `chat`, and written alert narratives | Heuristics still produce ranked hypotheses with evidence; you just read them yourself. A locally served Hermes needs **no key** — see above |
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
agent/      a model reads the evidence and writes the verdict
  backends/   nous.py (Hermes) | claude.py — swappable, loop-agnostic
alerts/     composition and Telegram delivery
```

The split is deliberate: **the forensics work with no model at all.** `hermes why`
produces ranked hypotheses with supporting transactions whether or not a model is
in the loop; the agent turns that into prose and decides which tools to reach
for. That also makes the interesting logic testable — 118 tests run with no
network access and no model.

### The backend boundary

`agent/backends/base.py` defines a neutral history (`Message`, `ToolCall`,
`ToolResult`) that the loop is written against. Providers have no common wire
format for tool use — Claude returns structured `tool_use` blocks, Hermes writes
`<tool_call>` JSON inside ChatML text — but both carry the same information, so
each backend renders the neutral history into its own format and parses the
response back.

The Hermes parser is deliberately tolerant. An open-weight model will sometimes
emit `parameters` instead of `arguments`, single-quoted JSON, an unclosed tag
after hitting the token limit, or prose trailing the JSON. Each of those is
recoverable, and a dropped tool call is worse than a lenient parse: the model
asks for data, silently gets nothing, and answers from memory instead. There are
46 tests on this path alone.

Two prompts exist for the same reason (`agent/prompts.py`). Claude Opus 5 does
better when you state the goal and leave the method to it. A smaller open model
needs the tool routing spelled out explicitly, or it skips the tools. This
inverts the usual "don't over-prescribe" advice, which is why the prompts are
separate files rather than one with conditionals — tuning one cannot regress the
other.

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
- **A local Hermes endpoint is only checked when it's called.** `hermes doctor`
  confirms the configuration is coherent, not that the server is up — run
  `hermes ask "hi"` for a real reachability test.

## Development

```bash
pip install -e ".[dev]"
pytest          # 118 tests, no network and no model required
```

Tests stub `HttpClient.request_json` with a fixture router, so everything above
the HTTP boundary is the real code path — including SPL mint decoding from
actual 82-byte account bytes.

## Adding a model backend

1. New module in `hermes/agent/backends/` implementing the `LLMBackend` protocol
   from `base.py`: `complete()`, `aclose()`, `describe()`, and a `name`.
2. Register it in `backends/__init__.py` → `build_backend`.
3. If its prompting needs differ, add a prompt in `prompts.py` and select it in
   `Agent.system_prompt`. Don't reuse a prompt tuned for a different model class.

The loop, the tools and the analysis layer need no changes.

## Adding a data source

1. New module in `hermes/sources/`, returning `hermes.models` types.
2. Wire it into `Hermes.__init__` in `context.py`.
3. If it needs a key, add it to `Config` and to `capabilities()` so `hermes
   doctor` reports it.
4. Degrade gracefully — return empty, don't raise. A missing source should
   narrow the analysis, not break it.
