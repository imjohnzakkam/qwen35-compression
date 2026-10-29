#!/usr/bin/env python3
"""Collect every number the paper uses into paper/data/results.json.

Measured values are read from the run folders under logs/jarvis/ (kept out of git; each entry
names its run); values recorded only in docs/experiments/08-blaze.md and the earlier records are
copied here with that source. Run from the repository root:

    python paper/data/collect.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs" / "jarvis"
OUT = Path(__file__).with_name("results.json")


def load(path: str) -> dict:
    return json.loads((LOGS / path).read_text(encoding="utf-8"))


def domain_excess(folder: str, name: str) -> dict[str, float]:
    base = load(f"{folder}/domain_bf16.json")["scores"]
    result = load(f"{folder}/domain_{name}.json")["scores"]
    return {g: s["all"]["mean_nll"] - base[g]["all"]["mean_nll"] for g, s in result.items()}


def main() -> None:
    g1 = load("blaze-g1-a30-20261016/results/g1/g1_report.json")
    prices = load("blaze-g2-a30-20261016/results/g2/prices.json")["units"]
    plan = load("blaze-g2b-a30-20261016/results/g2b/plan.json")
    q6 = load("blaze-q6b-a30-20261017/results/q6/q6_report.json")
    mlq = load("blaze-mlq-a30-20261029/results/mlq/mlq_report.json")
    tasks = load("blaze-tasks2-a30-20261030/results/tasks/tasks_report.json")

    units = []
    for layer in range(32):
        for part in ("mixer", "mlp"):
            name = f"layers.{layer}.{part}"
            units.append(
                {
                    "layer": layer,
                    "part": "mixer" if part == "mixer" else "ffn",
                    "price_w4": prices[name]["prices"]["w4g128"],
                    "price_w6": prices[name]["prices"]["w6g128"],
                    "weights": prices[name]["weights"],
                    "eight_bit_in_blaze_q": name in plan["moved_units"],
                }
            )

    data = {
        "_sources": {
            "g1": "r_d95d713c",
            "prices": "r_1d1c68f2 (G2), KL to BF16 on 16 x 2,048 WikiText-2 training tokens",
            "plan": "r_512d8da6 (G2b)",
            "domains_english_ladder": "r_591df322 (Q6)",
            "multilingual_blaze_q": "r_2b4d13b6",
            "tasks_panel_long": "r_e83fd68d",
            "recorded": "docs/experiments/08-blaze.md and records 03, 04, 06",
        },
        "bf16_noise_floor_flip_rate": g1["bf16"]["flip_rate"],
        "drift_tokens": g1["bf16"]["tokens"],
        "drift_answers": g1["bf16"]["answers"],
        "g1": {
            "ladder": g1["ladder"],
            "six_bit_rtn": g1["six_bit"],
            "four_bit_rtn": g1["four_bit"],
            "bits_rule_factor": g1["bits_rule"]["measured_factor"],
            "ffn_concentration": g1["ffn_concentration"],
        },
        "units": units,
        # Excess loss (nats/token) and flip rate on BF16's 1,501 answers; sizes as stored.
        "drift_4b": [
            {"name": "GPTQ W4A16", "bytes": 3_780_662_272, "excess": 0.0541, "flips": 0.0570, "kind": "baseline"},
            {"name": "AWQ W4A16", "bytes": 3.79e9, "excess": 0.050, "flips": 0.0542, "kind": "baseline"},
            {"name": "AutoRound W4A16", "bytes": 3.80e9, "excess": 0.0417, "flips": 0.0496, "kind": "baseline"},
            {"name": "INT8 W8A8", "bytes": 5.51e9, "excess": 0.011, "flips": 0.0242, "kind": "baseline"},
            {"name": "Glaze v2 (in-domain)", "bytes": 3_795_765_945, "excess": 0.0143, "flips": 0.0329, "kind": "reference"},
            {"name": "Ladder + 6-bit RTN body", "bytes": 3_814_198_272, "excess": 0.00483, "flips": 0.0179, "kind": "ablation_over"},
            {"name": "Ladder + 6-bit GPTQ body", "bytes": 3_814_198_272, "excess": 0.00269, "flips": 0.0176, "kind": "ablation_over"},
            {"name": "Blaze-Q, vision BF16 (G2)", "bytes": 3_778_808_832, "excess": 0.0071, "flips": 0.0232, "kind": "ablation"},
            {"name": "Blaze-Q, 4/8-bit kernels", "bytes": 3.774e9, "excess": 0.0235, "flips": 0.0385, "kind": "ablation"},
            {"name": "Blaze-Q, English ladder", "bytes": 3_780_277_088, "excess": q6["modes"]["native"]["drift"]["excess_loss"], "flips": q6["modes"]["native"]["drift"]["flip_rate"], "kind": "blaze"},
            {"name": "Blaze-Q", "bytes": mlq["safetensors_bytes"]["blaze_q6_ml"], "excess": mlq["english"]["excess_loss"], "flips": mlq["english"]["flip_rate"], "kind": "blaze"},
            {"name": "Blaze-S", "bytes": 2_598_000_440, "excess": 0.0418, "flips": 0.0498, "kind": "blaze"},
            {"name": "GPTQ + ladder", "bytes": 2.92e9, "excess": 0.0542, "flips": 0.0570, "kind": "addon"},
            {"name": "AutoRound + ladder", "bytes": 2.92e9, "excess": 0.0417, "flips": 0.0496, "kind": "addon"},
            {"name": "Glaze v2 + ladder", "bytes": 2.91e9, "excess": 0.0144, "flips": 0.0330, "kind": "addon"},
        ],
        "bits_per_body_weight": {"AutoRound": 4.12, "GPTQ": 4.12, "AWQ": 4.12, "Glaze v2": 4.83, "Blaze-Q": 6.8},
        "levers_bits": {"rounding ceiling": 0.10, "vector-code ceiling": 0.25, "8-bit vision tower": 0.73, "vocabulary ladder": 1.93},
        "vocab_share": {
            "Qwen3.5-0.8B": {"share": 0.526, "tied": True, "export_gb": 0.97},
            "Qwen3.5-2B": {"share": 0.426, "tied": True, "export_gb": 2.39},
            "Qwen3.5-4B": {"share": 0.336, "tied": True, "export_gb": 3.78},
            "Qwen3.5-9B": {"share": 0.476, "tied": False, "export_gb": 8.55},
            "Qwen3.5-27B": {"share": 0.274, "tied": False, "export_gb": 18.56},
        },
        "composition_4b_gb": {"body (4-bit)": 1.84, "vision tower (BF16)": 0.67, "vocabulary (BF16)": 1.27},
        "coverage": {
            "rows_k": [1, 2, 4, 8, 16, 32, 64],
            "census_on_bf16_answers": [75.62, 81.61, 86.42, 90.86, 94.74, 98.11, 99.88],
            "chat_wiki_on_bf16_answers": [60.84, 68.18, 73.17, 80.02, 87.65, 92.12, 98.32],
            "token_id_order_on_bf16_answers": [63.73, 70.6, 76.49, 82.0, 89.18, 93.81, 98.04],
            "census_on_non_english": [9.54, 10.49, 11.39, 12.7, 14.35, 16.25, 26.52],
            "multilingual_census_at_64k": {"bf16_answers": 98.81, "code": 91.2, "non_english": 93.2},
            "rows_used": 80010,
            "rows_total": 248320,
            "census_tokens_m": 42.3,
            "zipf_slope": -1.08,
        },
        "suite_4b": {
            "tasks": ["MMLU-Pro", "GSM8K", "MATH-500", "IFEval", "HellaSwag", "ARC-Challenge", "WikiText-2 ppl", "MMBench", "MMMU", "MathVista", "OCRBench", "DocVQA", "TextVQA"],
            "BF16": [74.6, 83.2, 83.4, 82.3, 65.4, 51.1, 10.95, 85.4, 69.6, 81.0, 86.3, 95.3, 82.8],
            "GPTQ": [71.4, 81.9, 75.8, 80.8, 64.3, 50.8, 11.43, 84.1, 64.9, 78.0, 86.0, 94.8, 81.7],
            "AWQ": [71.9, 82.6, 73.4, 79.3, 64.8, 50.0, 11.55, 82.9, 65.7, 78.0, 87.1, 95.1, 81.8],
            "AutoRound": [72.8, 82.3, 73.2, 80.6, 64.8, 50.0, 11.45, 84.7, 66.9, 80.3, 87.2, 95.3, 82.5],
            "INT8 W8A8": [74.3, 83.5, 82.6, 82.1, 65.2, 49.7, 11.09, 83.7, 67.7, 81.8, 87.5, 95.3, 82.2],
            "Glaze v2": [73.7, 82.8, 83.2, 82.8, 64.8, 49.6, 11.30, 85.7, 66.7, 80.6, 86.3, 95.4, 82.2],
            "Blaze-Q": [75.2, 83.3, 83.0, 82.4, 65.3, 51.0, 10.96, 84.9, 68.7, 79.9, 86.5, 95.5, 82.9],
            "mathvista_paired": [-1.1, -2.6, 0.5],
        },
        "panel_4b_subset": {
            "tasks": ["MMLU-Pro (1,001)", "MATH-500", "IFEval"],
            "BF16": [73.6, 83.4, 82.3],
            "GPTQ": [70.1, 75.8, 80.8],
            "AutoRound": [71.4, 73.2, 80.6],
            "Glaze v2": [71.1, 83.2, 82.8],
            "Blaze-Q": [73.6, 83.0, 82.4],
            "Blaze-Q paired vs BF16": [[0.0, -1.9, 1.9], [-0.4, -3.2, 2.4], [0.2, -2.4, 2.6]],
            "Blaze-Q 4/8": [71.2, 80.4, 81.3],
        },
        "blaze_s_panel": tasks["panel"],
        "tasks": tasks["tasks"],
        "long_context": tasks["long_context"],
        "domains": {
            "English ladder, BF16 body": domain_excess("blaze-q6b-a30-20261017/results/q6", "ladder"),
            "Multilingual ladder, BF16 body": domain_excess("blaze-q6b-a30-20261017/results/q6", "ladder_ml"),
            "GPTQ W4A16": domain_excess("blaze-q6b-a30-20261017/results/q6", "gptq_w4a16_g128"),
            "Blaze-Q, English ladder": domain_excess("blaze-q6b-a30-20261017/results/q6", "blaze_q6"),
            "Blaze-Q": {g: v["excess_loss"] for g, v in mlq["domains"].items()},
        },
        "serving_4b": {
            "BF16": {"file_gb": 9.32, "gpu_gb": 9.21, "single": 80, "batched": 2670},
            "GPTQ W4A16": {"file_gb": 3.78, "gpu_gb": 3.92, "single": 151, "batched": 3128},
            "Blaze-Q": {"file_gb": 3.78, "gpu_gb": 3.92, "single": 147, "batched": 2843},
            "Blaze-Q, 6-bit run as 8-bit": {"file_gb": 3.78, "gpu_gb": 4.93, "single": 126, "batched": 2539},
            "GPTQ + ladder": {"file_gb": 2.92, "gpu_gb": 3.06, "single": 175, "batched": 2912},
            "Blaze-S": {"file_gb": 2.60, "gpu_gb": 2.74, "single": 175, "batched": 2901},
        },
        "two_b": {
            "BF16": {"bytes_gb": 4.43, "flips": 0.0038, "excess": None, "MATH-500": 64.6, "MMLU-Pro (1,001)": 56.4, "IFEval": 65.3},
            "GPTQ W4A16": {"bytes_gb": 2.3889, "flips": 0.0678, "excess": 0.0730, "MATH-500": 52.4, "MMLU-Pro (1,001)": 45.9, "IFEval": 64.5},
            "Blaze-Q": {"bytes_gb": 2.3884, "flips": 0.0071, "excess": 0.00046, "MATH-500": 67.8, "MMLU-Pro (1,001)": 56.7, "IFEval": 65.8},
        },
        "compute": {"a30_gpu_hours": 22.7, "runs": 17},
    }
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
