# Design — speculative-decoding-impl

For findings and usage, see [README.md](README.md).

---

## Objective

Implement speculative decoding from scratch and measure when it helps in practice.

Core question:

> Can a small draft model plus parallel verification outperform target-only decoding on consumer GPU hardware?

---

## Experimental Configurations

### Draft model
- GPT-2 (117M)

### Target models
- GPT-2-medium (345M)
- GPT-2-large (774M)

The second target was added specifically to test the hypothesis that
speculative decoding works better when the target is sufficiently more expensive.

---

## Architecture

    ┌──────────────────────────────────────────────┐
    │                 Input prompt                 │
    └───────────────────┬──────────────────────────┘
                        │
                        ▼
    ┌──────────────────────────────────────────────┐
    │           Baseline target-only decode        │
    │  autoregressive generation with KV-cache     │
    └───────────────────┬──────────────────────────┘
                        │
                        ▼
    ┌──────────────────────────────────────────────┐
    │         Speculative decoding iteration       │
    │                                              │
    │  1. Draft model proposes K tokens            │
    │  2. Target verifies all K in one pass        │
    │  3. Accept / reject based on greedy match    │
    │  4. Commit accepted tokens                   │
    │  5. Update both KV-caches incrementally      │
    └───────────────────┬──────────────────────────┘
                        │
                        ▼
    ┌──────────────────────────────────────────────┐
    │              Metrics collection              │
    │  throughput, ms/token, acceptance, calls     │
    └──────────────────────────────────────────────┘

---

## Acceptance Rule

This implementation uses **greedy speculative decoding**:

- draft token is accepted if it matches the target model's `argmax`
- on rejection, target `argmax` is used
- if all K draft tokens are accepted, one bonus target token is added

This avoids stochastic noise and reflects deterministic serving.

---

## Key Optimizations

### Persistent KV-cache for both models
Both draft and target maintain KV-cache across iterations.

Without this, the draft or target would repeatedly re-prefill the whole context,
which would destroy any possible speedup.

### Incremental cache updates
Accepted prefixes are not recomputed from scratch.
Caches are cropped and extended in-place after each verify step.

### Dual-target comparison
The project explicitly compares:
- small → medium
- small → large

This isolates the effect of target-model cost on speculative decoding benefit.

---

## Prompt Sets

The benchmark includes 12 prompt types spanning:

- repetitive text
- code
- JSON-like structure
- list formatting
- technical prose
- Wikipedia-style exposition
- natural narrative
- dialogue
- creative fiction

This makes prompt dependence a first-class variable.

---

## Metrics

### throughput
Tokens generated per second.

### ms_per_tok
Average end-to-end milliseconds per token.

### accept_rate
Accepted draft tokens / total drafted tokens.

### target_calls
Total target-model forward passes.

### draft_calls
Total draft-model forward passes.

### speedup
Speculative throughput / baseline throughput.

---

## Interpretation Logic

### If speedup > 1×
Speculative decoding is beneficial:
- target cost is high enough
- acceptance is high enough
- overhead is sufficiently amortized

### If acceptance is high but speedup < 1×
Agreement is present, but target is too cheap or overhead too large.

### If larger target improves speedup
This supports the claim that speculative decoding depends strongly on the
relative cost gap between draft and target.

---

## Main Empirical Pattern

The final optimized sweep showed:

- **GPT-2 → GPT-2-medium**
  - mean best speedup: **1.013×**
  - positive prompts: **6 / 12**
  - best case: **1.495×**

- **GPT-2 → GPT-2-large**
  - mean best speedup: **1.253×**
  - positive prompts: **8 / 12**
  - best case: **1.846×**

This confirms:

> speculative decoding becomes more compelling as the target model gets larger.

---

## File Structure

    speculative-decoding-impl/
    ├── speculative_decoding.py
    ├── extended_sweep.py
    ├── optimized_sweep.py
    ├── plot_speculative.py
    ├── plot_final.py
    ├── README.md
    ├── DESIGN.md
    ├── LICENSE
    ├── requirements.txt
    ├── results/
    └── plots/
