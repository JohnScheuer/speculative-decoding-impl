"""
Optimized speculative decoding sweep:
- gpt2 (draft) → gpt2-large (target)
- Eliminates redundant forward passes
- Tests across 12 prompts
"""

import gc
import json
import math
import os
import time
from datetime import UTC, datetime

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

PROMPTS = {
    "repetitive": (
        "The cat sat on the mat. The cat sat on the mat. The cat sat on the mat. "
        "The cat sat on the mat. The cat sat on the mat."
    ),
    "code": (
        "def compute_attention(query, key, value, mask=None):\n"
        "    scores = torch.matmul(query, key.transpose(-2, -1))\n"
        "    scores = scores / math.sqrt(query.size(-1))\n"
    ),
    "code_python": (
        "import torch\nimport torch.nn as nn\n\n"
        "class TransformerBlock(nn.Module):\n"
        "    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):\n"
        "        super().__init__()\n"
        "        self.attention = nn.MultiheadAttention(d_model, n_heads)\n"
        "        self.feed_forward = nn.Sequential(\n"
        "            nn.Linear(d_model, d_ff),\n"
        "            nn.ReLU(),\n"
    ),
    "list_items": (
        "1. Load the model weights\n"
        "2. Tokenize the input prompt\n"
        "3. Run the forward pass\n"
        "4. Sample from the output distribution\n"
        "5. Append the new token\n"
        "6. Repeat until done\n"
        "7. Decode the token IDs\n"
        "8. Return the generated text\n"
    ),
    "repetitive_pattern": (
        "The model processes the input. The model processes the input. "
        "The model processes the input. The model processes the input. "
        "The model processes the input. The model processes the input. "
    ),
    "wikipedia_style": (
        "The Graphics Processing Unit (GPU) is a specialized electronic circuit "
        "designed to rapidly manipulate and alter memory to accelerate the creation "
        "of images in a frame buffer intended for output to a display device. GPUs "
        "are used in embedded systems, mobile phones, personal computers, workstations, "
        "and game consoles."
    ),
    "technical_ml": (
        "Transformer models use self-attention mechanisms to process sequences "
        "in parallel rather than sequentially. Each layer computes attention scores "
        "between all pairs of tokens, allowing the model to capture long-range "
        "dependencies effectively. The key innovation is the scaled dot-product "
        "attention, which computes Q, K, V matrices and produces a weighted sum "
        "of the values based on the similarity between queries and keys."
    ),
    "creative_fiction": (
        "The old lighthouse keeper climbed the winding stairs one last time, "
        "his weathered hands gripping the iron railing as the storm outside "
        "howled with a fury he had never witnessed in forty years at the cape."
    ),
    "natural": (
        "Once upon a time in a land far away, there was a brilliant researcher "
        "who spent years studying the mysteries of artificial intelligence and "
        "how machines could learn to understand human language."
    ),
    "technical": (
        "The attention mechanism in transformer models computes queries, keys, "
        "and values to determine how much each token should attend to others. "
        "This allows the model to capture long-range dependencies efficiently."
    ),
    "dialogue": (
        '"What do you think about the future of AI?" asked Sarah.\n'
        '"I think it will change everything," replied Marcus. "But not in the '
        'way most people expect."'
    ),
    "code_json": (
        '{"model": "gpt2", "parameters": {"num_layers": 12, "hidden_size": 768, '
        '"num_heads": 12, "vocab_size": 50257, "max_position_embeddings": 1024, '
        '"intermediate_size": 3072, "dropout": 0.1, "attention_dropout": 0.1, '
    ),
}


def load_model(name, dtype=torch.float16):
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None and tokenizer.eos_token:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model.eval().to(DEVICE)
    return tokenizer, model


def sync():
    torch.cuda.synchronize()


def baseline_decode(target_model, input_ids, max_new_tokens):
    cur = input_ids.clone()

    # Warmup
    with torch.inference_mode():
        out = target_model(input_ids=cur, use_cache=True, return_dict=True)
        pkv = out.past_key_values
        tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for _ in range(3):
            out = target_model(input_ids=tok, past_key_values=pkv,
                               use_cache=True, return_dict=True)
            pkv = out.past_key_values
            tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    # Timed
    cur = input_ids.clone()
    sync()
    t0 = time.perf_counter()

    n = 0
    with torch.inference_mode():
        out = target_model(input_ids=cur, use_cache=True, return_dict=True)
        pkv = out.past_key_values
        tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        n += 1

        for _ in range(max_new_tokens - 1):
            out = target_model(input_ids=tok, past_key_values=pkv,
                               use_cache=True, return_dict=True)
            pkv = out.past_key_values
            tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            n += 1

    sync()
    elapsed = (time.perf_counter() - t0) * 1000.0
    return {
        "tokens": n,
        "elapsed_ms": elapsed,
        "tput": n / (elapsed / 1000.0),
        "ms_per_tok": elapsed / n,
    }


def speculative_decode_optimized(
    draft_model, target_model, input_ids, max_new_tokens, k
):
    """
    Optimized speculative decoding:
    - persistent KV-cache for both models
    - no redundant forward passes when all tokens accepted
    - greedy decoding throughout
    """
    cur_ids = input_ids.clone()

    # Warmup
    with torch.inference_mode():
        _ = draft_model(input_ids=cur_ids[:, :4], use_cache=False)
        _ = target_model(input_ids=cur_ids[:, :4], use_cache=False)

    sync()
    t0 = time.perf_counter()

    generated = 0
    total_drafted = 0
    total_accepted = 0
    target_calls = 0
    draft_calls = 0

    with torch.inference_mode():
        # Prefill both
        d_out = draft_model(input_ids=cur_ids, use_cache=True, return_dict=True)
        d_pkv = d_out.past_key_values
        draft_calls += 1

        t_out = target_model(input_ids=cur_ids, use_cache=True, return_dict=True)
        t_pkv = t_out.past_key_values
        prev_t_logits = t_out.logits[:, -1, :]
        target_calls += 1

        while generated < max_new_tokens:
            remaining = max_new_tokens - generated
            k_actual = min(k, remaining)
            prefix_len = cur_ids.shape[1]

            # ── Draft: generate K tokens ──────────────────────────
            draft_logits_list = []
            draft_tokens = []
            d_logits = d_out.logits[:, -1:, :]

            for _ in range(k_actual):
                tok = d_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                draft_tokens.append(tok)
                draft_logits_list.append(d_logits[:, -1, :])

                d_out = draft_model(
                    input_ids=tok, past_key_values=d_pkv,
                    use_cache=True, return_dict=True,
                )
                d_pkv = d_out.past_key_values
                d_logits = d_out.logits
                draft_calls += 1

            draft_seq = torch.cat(draft_tokens, dim=1)
            total_drafted += k_actual

            # ── Target: verify all K at once ──────────────────────
            t_out = target_model(
                input_ids=draft_seq, past_key_values=t_pkv,
                use_cache=True, return_dict=True,
            )
            t_verify_logits = t_out.logits  # [1, k, vocab]
            target_calls += 1

            # ── Accept / reject ───────────────────────────────────
            n_accepted = 0
            accepted_tokens = []

            for i in range(k_actual):
                if i == 0:
                    t_logit = prev_t_logits
                else:
                    t_logit = t_verify_logits[:, i - 1, :]

                d_logit = draft_logits_list[i]
                # Greedy verification rule:
                # accept iff draft token matches target argmax
                target_argmax = t_logit.argmax(dim=-1, keepdim=True)
                draft_tok = draft_tokens[i]

                if torch.equal(draft_tok, target_argmax):
                    accepted_tokens.append(draft_tok)
                    n_accepted += 1
                else:
                    # Reject: use target argmax
                    accepted_tokens.append(target_argmax)
                    break

            all_accepted = (n_accepted == k_actual)

            if all_accepted:
                bonus = t_verify_logits[:, k_actual - 1, :].argmax(dim=-1, keepdim=True)
                accepted_tokens.append(bonus)

            # ── Update state ──────────────────────────────────────
            n_new = len(accepted_tokens)
            committed = torch.cat(accepted_tokens, dim=1)
            cur_ids = torch.cat([cur_ids, committed], dim=1)
            total_accepted += n_accepted
            generated += n_new

            # ── Update KV-caches ──────────────────────────────────
            last_new_tok = accepted_tokens[-1]

            if all_accepted:
                # Target cache already has prefix + all draft tokens
                # Just extend with bonus
                t_out2 = target_model(
                    input_ids=bonus, past_key_values=t_out.past_key_values,
                    use_cache=True, return_dict=True,
                )
                t_pkv = t_out2.past_key_values
                prev_t_logits = t_out2.logits[:, -1, :]
                target_calls += 1

                # Draft: extend with bonus
                d_out = draft_model(
                    input_ids=bonus, past_key_values=d_pkv,
                    use_cache=True, return_dict=True,
                )
                d_pkv = d_out.past_key_values
                draft_calls += 1
            else:
                # Trim both caches to prefix + accepted
                keep = prefix_len + n_accepted

                t_out.past_key_values.crop(keep)
                t_out2 = target_model(
                    input_ids=last_new_tok,
                    past_key_values=t_out.past_key_values,
                    use_cache=True, return_dict=True,
                )
                t_pkv = t_out2.past_key_values
                prev_t_logits = t_out2.logits[:, -1, :]
                target_calls += 1

                d_out.past_key_values.crop(keep)
                d_out = draft_model(
                    input_ids=last_new_tok,
                    past_key_values=d_out.past_key_values,
                    use_cache=True, return_dict=True,
                )
                d_pkv = d_out.past_key_values
                draft_calls += 1

    sync()
    elapsed = (time.perf_counter() - t0) * 1000.0

    accept_rate = total_accepted / total_drafted if total_drafted > 0 else 0

    return {
        "tokens": generated,
        "elapsed_ms": elapsed,
        "tput": generated / (elapsed / 1000.0),
        "ms_per_tok": elapsed / generated,
        "accept_rate": accept_rate,
        "total_drafted": total_drafted,
        "total_accepted": total_accepted,
        "target_calls": target_calls,
        "draft_calls": draft_calls,
    }


def main():
    k_values = [1, 2, 4, 8, 16]
    max_new_tokens = 128

    # Two configurations to compare
    configs = [
        ("gpt2", "gpt2-medium", "draft_small_target_medium"),
        ("gpt2", "gpt2-large", "draft_small_target_large"),
    ]

    all_rows = []

    for draft_name, target_name, config_label in configs:
        print(f"\n{'#'*60}")
        print(f"# Config: {draft_name} → {target_name}")
        print(f"{'#'*60}")

        draft_tok, draft_model = load_model(draft_name)
        _, target_model = load_model(target_name)

        for prompt_name, prompt_text in PROMPTS.items():
            input_ids = draft_tok(
                prompt_text, return_tensors="pt", add_special_tokens=True
            ).input_ids.to(DEVICE)

            print(f"\n  prompt={prompt_name} (len={input_ids.shape[1]})")

            # Baseline
            gc.collect()
            torch.cuda.empty_cache()
            b = baseline_decode(target_model, input_ids, max_new_tokens)
            print(
                f"    [baseline] tput={b['tput']:.1f} tok/s  "
                f"ms_per_tok={b['ms_per_tok']:.2f}"
            )

            all_rows.append({
                "config": config_label,
                "draft_model": draft_name,
                "target_model": target_name,
                "prompt": prompt_name,
                "prompt_len": input_ids.shape[1],
                "method": "baseline",
                "k": 0,
                "max_new_tokens": max_new_tokens,
                "tokens": b["tokens"],
                "elapsed_ms": b["elapsed_ms"],
                "tput": b["tput"],
                "ms_per_tok": b["ms_per_tok"],
                "accept_rate": None,
                "speedup": 1.0,
                "target_calls": b["tokens"],
                "draft_calls": 0,
            })

            baseline_tput = b["tput"]

            for k_val in k_values:
                gc.collect()
                torch.cuda.empty_cache()
                r = speculative_decode_optimized(
                    draft_model, target_model, input_ids, max_new_tokens, k_val,
                )
                speedup = r["tput"] / baseline_tput

                print(
                    f"    [spec k={k_val:2d}] tput={r['tput']:6.1f}  "
                    f"accept={r['accept_rate']:.3f}  "
                    f"speedup={speedup:.3f}x  "
                    f"tcalls={r['target_calls']}  dcalls={r['draft_calls']}"
                )

                all_rows.append({
                    "config": config_label,
                    "draft_model": draft_name,
                    "target_model": target_name,
                    "prompt": prompt_name,
                    "prompt_len": input_ids.shape[1],
                    "method": "speculative",
                    "k": k_val,
                    "max_new_tokens": max_new_tokens,
                    "tokens": r["tokens"],
                    "elapsed_ms": r["elapsed_ms"],
                    "tput": r["tput"],
                    "ms_per_tok": r["ms_per_tok"],
                    "accept_rate": r["accept_rate"],
                    "speedup": speedup,
                    "target_calls": r["target_calls"],
                    "draft_calls": r["draft_calls"],
                })

        del draft_model, target_model
        gc.collect()
        torch.cuda.empty_cache()

    df = pd.DataFrame(all_rows)
    out = os.path.join(RESULTS_DIR, "optimized_sweep_results.csv")
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")

    # Summary
    spec = df[df["method"] == "speculative"]

    print(f"\n{'='*60}")
    print("BEST K PER CONFIG × PROMPT")
    print(f"{'='*60}")

    for config in sorted(spec["config"].unique()):
        print(f"\n--- {config} ---")
        sub = spec[spec["config"] == config]
        for prompt in sorted(sub["prompt"].unique()):
            p_sub = sub[sub["prompt"] == prompt]
            best = p_sub.loc[p_sub["speedup"].idxmax()]
            base = df[(df["config"] == config) & (df["prompt"] == prompt) &
                       (df["method"] == "baseline")].iloc[0]
            print(
                f"  {prompt:25s}  baseline={base['tput']:6.1f}  "
                f"best_k={int(best['k']):2d}  "
                f"accept={best['accept_rate']:.3f}  "
                f"speedup={best['speedup']:.3f}x"
            )

    # Compare configs
    print(f"\n{'='*60}")
    print("CONFIG COMPARISON — mean best speedup")
    print(f"{'='*60}")

    for config in sorted(spec["config"].unique()):
        sub = spec[spec["config"] == config]
        best_per_prompt = sub.groupby("prompt")["speedup"].max()
        n_positive = (best_per_prompt > 1.0).sum()
        print(
            f"  {config:40s}  "
            f"mean_best={best_per_prompt.mean():.3f}  "
            f"positive={n_positive}/{len(best_per_prompt)}  "
            f"max={best_per_prompt.max():.3f}"
        )


if __name__ == "__main__":
    main()
