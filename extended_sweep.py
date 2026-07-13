"""
Extended sweep with more prompts, longer context, and more output tokens.
"""

import gc
import json
import os
from datetime import UTC, datetime

import pandas as pd
import torch

from speculative_decoding import (
    DEVICE,
    baseline_decode,
    load_model,
    speculative_decode,
    sync,
)

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

EXTENDED_PROMPTS = {
    # HIGH AGREEMENT expected (structured / predictable)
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
    "code_json": (
        '{"model": "gpt2", "parameters": {"num_layers": 12, "hidden_size": 768, '
        '"num_heads": 12, "vocab_size": 50257, "max_position_embeddings": 1024, '
        '"intermediate_size": 3072, "dropout": 0.1, "attention_dropout": 0.1, '
    ),
    "repetitive_pattern": (
        "The model processes the input. The model processes the input. "
        "The model processes the input. The model processes the input. "
        "The model processes the input. The model processes the input. "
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
    # MEDIUM AGREEMENT expected
    "technical_ml": (
        "Transformer models use self-attention mechanisms to process sequences "
        "in parallel rather than sequentially. Each layer computes attention scores "
        "between all pairs of tokens, allowing the model to capture long-range "
        "dependencies effectively. The key innovation is the scaled dot-product "
        "attention, which computes Q, K, V matrices and produces a weighted sum "
        "of the values based on the similarity between queries and keys."
    ),
    "wikipedia_style": (
        "The Graphics Processing Unit (GPU) is a specialized electronic circuit "
        "designed to rapidly manipulate and alter memory to accelerate the creation "
        "of images in a frame buffer intended for output to a display device. GPUs "
        "are used in embedded systems, mobile phones, personal computers, workstations, "
        "and game consoles."
    ),
    # LOW AGREEMENT expected (creative / unpredictable)
    "creative_fiction": (
        "The old lighthouse keeper climbed the winding stairs one last time, "
        "his weathered hands gripping the iron railing as the storm outside "
        "howled with a fury he had never witnessed in forty years at the cape."
    ),
    "dialogue": (
        '"What do you think about the future of AI?" asked Sarah.\n'
        '"I think it will change everything," replied Marcus. "But not in the '
        'way most people expect. The real revolution won\'t be in the technology '
        'itself, but in how it reshapes our understanding of intelligence."'
    ),
}


def main():
    k_values = [1, 2, 4, 8, 16]
    max_new_tokens = 128
    dtype = torch.float16

    metadata = {
        "timestamp": datetime.now(UTC).isoformat(),
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "draft_model": "gpt2",
        "target_model": "gpt2-medium",
        "k_values": k_values,
        "max_new_tokens": max_new_tokens,
        "prompts": list(EXTENDED_PROMPTS.keys()),
        "sweep_type": "extended",
    }

    print(json.dumps(metadata, indent=2))

    print("\n=== Loading models ===")
    draft_tok, draft_model = load_model("gpt2", dtype=dtype)
    _, target_model = load_model("gpt2-medium", dtype=dtype)

    all_rows = []

    for prompt_name, prompt_text in EXTENDED_PROMPTS.items():
        input_ids = draft_tok(
            prompt_text, return_tensors="pt", add_special_tokens=True
        ).input_ids.to(DEVICE)

        print(f"\n  prompt={prompt_name} (len={input_ids.shape[1]})")

        # Baseline
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

        b = baseline_decode(target_model, input_ids, max_new_tokens)
        print(
            f"    [baseline] tput={b['throughput_tok_s']:.1f} tok/s  "
            f"ms_per_tok={b['ms_per_token']:.2f}"
        )

        all_rows.append({
            "prompt": prompt_name,
            "prompt_len": input_ids.shape[1],
            "method": "baseline",
            "k": 0,
            "max_new_tokens": max_new_tokens,
            "tokens_generated": b["tokens_generated"],
            "elapsed_ms": b["elapsed_ms"],
            "throughput_tok_s": b["throughput_tok_s"],
            "ms_per_token": b["ms_per_token"],
            "mean_accept_rate": None,
            "speedup_vs_baseline": 1.0,
            "total_draft_tokens": None,
            "total_accepted_tokens": None,
            "total_target_calls": None,
            "total_draft_calls": None,
        })

        baseline_tput = b["throughput_tok_s"]

        for k in k_values:
            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

            r = speculative_decode(
                draft_model=draft_model,
                target_model=target_model,
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                k=k,
            )

            speedup = r["throughput_tok_s"] / baseline_tput

            print(
                f"    [spec k={k:2d}] tput={r['throughput_tok_s']:6.1f} tok/s  "
                f"accept={r['mean_accept_rate']:.3f}  "
                f"speedup={speedup:.3f}x"
            )

            all_rows.append({
                "prompt": prompt_name,
                "prompt_len": input_ids.shape[1],
                "method": "speculative",
                "k": k,
                "max_new_tokens": max_new_tokens,
                "tokens_generated": r["tokens_generated"],
                "elapsed_ms": r["elapsed_ms"],
                "throughput_tok_s": r["throughput_tok_s"],
                "ms_per_token": r["ms_per_token"],
                "mean_accept_rate": r["mean_accept_rate"],
                "speedup_vs_baseline": speedup,
                "total_draft_tokens": r["total_draft_tokens"],
                "total_accepted_tokens": r["total_accepted_tokens"],
                "total_target_calls": r["total_target_calls"],
                "total_draft_calls": r["total_draft_calls"],
            })

    df = pd.DataFrame(all_rows)
    out = os.path.join(RESULTS_DIR, "extended_sweep_results.csv")
    df.to_csv(out, index=False)

    with open(os.path.join(RESULTS_DIR, "extended_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Summary
    print(f"\n{'='*60}")
    print("EXTENDED SWEEP SUMMARY")
    print(f"{'='*60}")

    spec = df[df["method"] == "speculative"]
    summary = (
        spec.groupby(["prompt", "k"])[
            ["throughput_tok_s", "mean_accept_rate", "speedup_vs_baseline"]
        ]
        .mean()
        .round(4)
    )
    print(summary.to_string())

    # Best K per prompt
    print(f"\n{'='*60}")
    print("BEST K PER PROMPT")
    print(f"{'='*60}")

    for prompt in sorted(spec["prompt"].unique()):
        sub = spec[spec["prompt"] == prompt]
        best = sub.loc[sub["speedup_vs_baseline"].idxmax()]
        baseline_row = df[(df["prompt"] == prompt) & (df["method"] == "baseline")].iloc[0]
        print(
            f"  {prompt:25s}  baseline={baseline_row['throughput_tok_s']:6.1f}  "
            f"best_k={int(best['k']):2d}  "
            f"accept={best['mean_accept_rate']:.3f}  "
            f"speedup={best['speedup_vs_baseline']:.3f}x"
        )

    print(f"\nSaved: {out}")
    print(f"Total rows: {len(df)}")


if __name__ == "__main__":
    main()
