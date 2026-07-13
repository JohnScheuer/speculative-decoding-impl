"""
speculative-decoding-impl
Real implementation of draft+verify speculative decoding.

Draft model:  gpt2 (117M)
Target model: gpt2-medium (345M)
"""

import gc
import json
import math
import os
import time
from datetime import UTC, datetime
from typing import Optional

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("plots", exist_ok=True)

PROMPTS = {
    "technical": (
        "The attention mechanism in transformer models computes queries, keys, "
        "and values to determine how much each token should attend to others. "
        "This allows the model to capture long-range dependencies efficiently."
    ),
    "code": (
        "def compute_attention(query, key, value, mask=None):\n"
        "    scores = torch.matmul(query, key.transpose(-2, -1))\n"
        "    scores = scores / math.sqrt(query.size(-1))\n"
    ),
    "natural": (
        "Once upon a time in a land far away, there was a brilliant researcher "
        "who spent years studying the mysteries of artificial intelligence and "
        "how machines could learn to understand human language."
    ),
    "repetitive": (
        "The cat sat on the mat. The cat sat on the mat. The cat sat on the mat. "
        "The cat sat on the mat. The cat sat on the mat."
    ),
}


def load_model(model_name: str, dtype=torch.float16):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None and tokenizer.eos_token:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)

    model.eval().to(DEVICE)
    return tokenizer, model


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


# ═══════════════════════════════════════════════════════════════════════════
# Baseline: target-only autoregressive decode
# ═══════════════════════════════════════════════════════════════════════════

def baseline_decode(
    target_model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> dict:
    cur_ids = input_ids.clone()
    fixed_token = 0

    # Warmup
    with torch.inference_mode():
        out = target_model(input_ids=cur_ids, use_cache=True, return_dict=True)
        pkv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur_ids = torch.cat([cur_ids, next_tok], dim=1)
        for _ in range(3):
            out = target_model(
                input_ids=next_tok,
                past_key_values=pkv,
                use_cache=True,
                return_dict=True,
            )
            pkv = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur_ids = torch.cat([cur_ids, next_tok], dim=1)

    # Timed run
    cur_ids = input_ids.clone()
    sync()
    t0 = time.perf_counter()

    tokens_generated = 0
    with torch.inference_mode():
        # Prefill
        out = target_model(input_ids=cur_ids, use_cache=True, return_dict=True)
        pkv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur_ids = torch.cat([cur_ids, next_tok], dim=1)
        tokens_generated += 1

        for _ in range(max_new_tokens - 1):
            out = target_model(
                input_ids=next_tok,
                past_key_values=pkv,
                use_cache=True,
                return_dict=True,
            )
            pkv = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur_ids = torch.cat([cur_ids, next_tok], dim=1)
            tokens_generated += 1

    sync()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "tokens_generated": tokens_generated,
        "elapsed_ms": elapsed_ms,
        "throughput_tok_s": tokens_generated / (elapsed_ms / 1000.0),
        "ms_per_token": elapsed_ms / tokens_generated,
        "generated_ids": cur_ids,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Speculative decoding: draft + verify
# ═══════════════════════════════════════════════════════════════════════════

def speculative_decode(
    draft_model,
    target_model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    k: int,
    temperature: float = 1.0,
) -> dict:
    """
    Draft+verify speculative decoding with persistent KV-cache for both models.
    """

    cur_ids = input_ids.clone()

    # Warmup both models
    with torch.inference_mode():
        _ = draft_model(input_ids=cur_ids[:, :4], use_cache=False, return_dict=True)
        _ = target_model(input_ids=cur_ids[:, :4], use_cache=False, return_dict=True)

    # Timed run
    cur_ids = input_ids.clone()
    sync()
    t0 = time.perf_counter()

    tokens_generated = 0
    total_draft_tokens = 0
    total_accepted_tokens = 0
    total_target_calls = 0
    total_draft_calls = 0
    step_accept_rates = []

    with torch.inference_mode():
        # Initial prefill — both models
        draft_out = draft_model(
            input_ids=cur_ids,
            use_cache=True,
            return_dict=True,
        )
        draft_pkv = draft_out.past_key_values
        total_draft_calls += 1

        target_out = target_model(
            input_ids=cur_ids,
            use_cache=True,
            return_dict=True,
        )
        target_pkv = target_out.past_key_values
        prev_target_last_logits = target_out.logits[:, -1, :]
        total_target_calls += 1

        while tokens_generated < max_new_tokens:
            remaining = max_new_tokens - tokens_generated
            k_actual = min(k, remaining)
            prefix_len = cur_ids.shape[1]

            # ── Step 1: Draft generates K tokens using its KV-cache ──
            draft_logits_list = []
            draft_tokens = []

            # First draft token: use logits from last draft forward
            draft_next_logits = draft_out.logits[:, -1:, :]

            for i in range(k_actual):
                tok = draft_next_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                draft_tokens.append(tok)
                draft_logits_list.append(draft_next_logits[:, -1, :])

                draft_out = draft_model(
                    input_ids=tok,
                    past_key_values=draft_pkv,
                    use_cache=True,
                    return_dict=True,
                )
                draft_pkv = draft_out.past_key_values
                draft_next_logits = draft_out.logits
                total_draft_calls += 1

            draft_seq = torch.cat(draft_tokens, dim=1)  # [1, k]
            total_draft_tokens += k_actual

            # ── Step 2: Target verifies all K tokens at once ──────────
            target_out = target_model(
                input_ids=draft_seq,
                past_key_values=target_pkv,
                use_cache=True,
                return_dict=True,
            )
            target_logits = target_out.logits  # [1, k, vocab]
            total_target_calls += 1

            # ── Step 3: Accept/reject ─────────────────────────────────
            # target_logits[:, i, :] = prediction AFTER seeing draft_tokens[0..i]
            # So target_logits[:, i, :] predicts the token at position i+1
            # But we need: P_target(draft_token[i] | context before draft_token[i])
            #
            # The target_pkv before this call had prefix_len positions.
            # target_logits[:, 0, :] = target's prediction given prefix + draft_token[0]
            #   => this is P(next | prefix, draft_0) => compares to draft_token[1]
            #
            # We need P_target(draft_0 | prefix) which was target_out's previous logits.
            # So we need to save the last target logits from the previous iteration.
            #
            # Fix: use the target's prediction from the PREVIOUS forward pass
            # for the first draft token, and target_logits for the rest.

            # Previous target prediction for first draft token
            # This comes from the last target forward (either prefill or previous verify)
            # We saved it as prev_target_logits

            n_accepted = 0
            accepted_tokens = []

            for i in range(k_actual):
                if i == 0:
                    # For draft_token[0]: use previous target output logits
                    # target_pkv before verify had prefix_len entries
                    # The last logit predicted the next token after prefix
                    t_logit = prev_target_last_logits
                else:
                    # target_logits[:, i-1, :] predicts token at position i
                    t_logit = target_logits[:, i - 1, :]

                d_logit = draft_logits_list[i]

                t_prob = F.softmax(t_logit, dim=-1)
                d_prob = F.softmax(d_logit, dim=-1)

                draft_tok = draft_tokens[i]
                tok_idx = draft_tok.item()

                p_t = t_prob[0, tok_idx].item()
                p_d = max(d_prob[0, tok_idx].item(), 1e-10)

                accept_prob = min(1.0, p_t / p_d)
                r = torch.rand(1).item()

                if r < accept_prob:
                    accepted_tokens.append(draft_tok)
                    n_accepted += 1
                else:
                    resampled = t_prob.argmax(dim=-1, keepdim=True)
                    accepted_tokens.append(resampled)
                    break

            all_accepted = (n_accepted == k_actual)

            if all_accepted:
                bonus_logit = target_logits[:, k_actual - 1, :]
                bonus_tok = bonus_logit.argmax(dim=-1, keepdim=True)
                accepted_tokens.append(bonus_tok)

            # ── Step 4: Update KV-caches ──────────────────────────────
            n_new = len(accepted_tokens)
            committed_seq = torch.cat(accepted_tokens, dim=1)
            cur_ids = torch.cat([cur_ids, committed_seq], dim=1)

            # Target KV-cache:
            # After verify, target_pkv has prefix_len + k_actual entries.
            # We keep prefix_len + n_accepted entries.
            if all_accepted:
                # All draft tokens accepted. Target cache has all of them.
                # Extend with bonus token.
                target_out_ext = target_model(
                    input_ids=bonus_tok,
                    past_key_values=target_out.past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
                target_pkv = target_out_ext.past_key_values
                prev_target_last_logits = target_out_ext.logits[:, -1:, :].squeeze(1)
                total_target_calls += 1
            else:
                # Trim target cache to prefix_len + n_accepted
                target_out.past_key_values.crop(prefix_len + n_accepted)
                # Extend with the replacement token
                target_out_ext = target_model(
                    input_ids=accepted_tokens[-1],
                    past_key_values=target_out.past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
                target_pkv = target_out_ext.past_key_values
                prev_target_last_logits = target_out_ext.logits[:, -1:, :].squeeze(1)
                total_target_calls += 1

            # Draft KV-cache:
            # Draft cache has prefix_len + k_actual entries.
            # We keep prefix_len + n_accepted entries.
            # Then extend with any remaining accepted tokens that came from target.
            draft_out.past_key_values.crop(prefix_len + n_accepted)

            if all_accepted:
                # Extend draft cache with bonus token
                draft_out = draft_model(
                    input_ids=bonus_tok,
                    past_key_values=draft_out.past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
                draft_pkv = draft_out.past_key_values
                total_draft_calls += 1
            else:
                # Extend draft cache with replacement token
                draft_out = draft_model(
                    input_ids=accepted_tokens[-1],
                    past_key_values=draft_out.past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
                draft_pkv = draft_out.past_key_values
                total_draft_calls += 1

            step_accept_rates.append(n_accepted / k_actual)
            total_accepted_tokens += n_accepted
            tokens_generated += n_new

    sync()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    mean_accept_rate = (
        total_accepted_tokens / total_draft_tokens if total_draft_tokens > 0 else 0.0
    )

    return {
        "tokens_generated": tokens_generated,
        "elapsed_ms": elapsed_ms,
        "throughput_tok_s": tokens_generated / (elapsed_ms / 1000.0),
        "ms_per_token": elapsed_ms / tokens_generated,
        "mean_accept_rate": mean_accept_rate,
        "total_draft_tokens": total_draft_tokens,
        "total_accepted_tokens": total_accepted_tokens,
        "total_target_calls": total_target_calls,
        "total_draft_calls": total_draft_calls,
        "step_accept_rates": step_accept_rates,
        "generated_ids": cur_ids,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Sweep
# ═══════════════════════════════════════════════════════════════════════════

def run_sweep(
    draft_model,
    target_model,
    tokenizer,
    k_values: list,
    max_new_tokens: int,
    prompts: dict,
):
    rows = []

    for prompt_name, prompt_text in prompts.items():
        input_ids = tokenizer(
            prompt_text, return_tensors="pt", add_special_tokens=True
        ).input_ids.to(DEVICE)

        print(f"\n  prompt={prompt_name} (len={input_ids.shape[1]})")

        # Baseline
        print(f"    [baseline]", end=" ")
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

        baseline = baseline_decode(target_model, input_ids, max_new_tokens)
        print(
            f"tput={baseline['throughput_tok_s']:.1f} tok/s  "
            f"ms_per_tok={baseline['ms_per_token']:.2f}"
        )

        rows.append({
            "prompt": prompt_name,
            "prompt_len": input_ids.shape[1],
            "method": "baseline",
            "k": 0,
            "max_new_tokens": max_new_tokens,
            "tokens_generated": baseline["tokens_generated"],
            "elapsed_ms": baseline["elapsed_ms"],
            "throughput_tok_s": baseline["throughput_tok_s"],
            "ms_per_token": baseline["ms_per_token"],
            "mean_accept_rate": None,
            "speedup_vs_baseline": 1.0,
            "total_draft_tokens": None,
            "total_accepted_tokens": None,
            "total_target_calls": None,
            "total_draft_calls": None,
        })

        baseline_tput = baseline["throughput_tok_s"]

        # Speculative decoding at each K
        for k in k_values:
            print(f"    [spec k={k}]", end=" ")
            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

            result = speculative_decode(
                draft_model=draft_model,
                target_model=target_model,
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                k=k,
            )

            speedup = result["throughput_tok_s"] / baseline_tput

            print(
                f"tput={result['throughput_tok_s']:.1f} tok/s  "
                f"accept={result['mean_accept_rate']:.3f}  "
                f"speedup={speedup:.3f}x"
            )

            rows.append({
                "prompt": prompt_name,
                "prompt_len": input_ids.shape[1],
                "method": "speculative",
                "k": k,
                "max_new_tokens": max_new_tokens,
                "tokens_generated": result["tokens_generated"],
                "elapsed_ms": result["elapsed_ms"],
                "throughput_tok_s": result["throughput_tok_s"],
                "ms_per_token": result["ms_per_token"],
                "mean_accept_rate": result["mean_accept_rate"],
                "speedup_vs_baseline": speedup,
                "total_draft_tokens": result["total_draft_tokens"],
                "total_accepted_tokens": result["total_accepted_tokens"],
                "total_target_calls": result["total_target_calls"],
                "total_draft_calls": result["total_draft_calls"],
            })

    return rows


def main():
    k_values = [1, 2, 4, 8, 16]
    max_new_tokens = 64
    dtype = torch.float16

    metadata = {
        "timestamp": datetime.now(UTC).isoformat(),
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "draft_model": "gpt2",
        "target_model": "gpt2-medium",
        "k_values": k_values,
        "max_new_tokens": max_new_tokens,
        "prompts": list(PROMPTS.keys()),
    }

    print(json.dumps(metadata, indent=2))

    print("\n=== Loading draft model (gpt2) ===")
    draft_tokenizer, draft_model = load_model("gpt2", dtype=dtype)

    print("=== Loading target model (gpt2-medium) ===")
    _, target_model = load_model("gpt2-medium", dtype=dtype)

    print("\n=== Running sweep ===")
    all_rows = []

    for prompt_name, prompt_text in PROMPTS.items():
        print(f"\nPrompt: {prompt_name}")
        rows = run_sweep(
            draft_model=draft_model,
            target_model=target_model,
            tokenizer=draft_tokenizer,
            k_values=k_values,
            max_new_tokens=max_new_tokens,
            prompts={prompt_name: prompt_text},
        )
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    out = os.path.join(RESULTS_DIR, "speculative_decoding_results.csv")
    df.to_csv(out, index=False)

    with open(os.path.join(RESULTS_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    ok = df[df["method"] == "speculative"]
    print(
        ok.groupby(["prompt", "k"])[
            ["throughput_tok_s", "mean_accept_rate", "speedup_vs_baseline"]
        ].mean().round(4).to_string()
    )

    print(f"\nSaved: {out}")
    print(f"Total rows: {len(df)}")


if __name__ == "__main__":
    main()
