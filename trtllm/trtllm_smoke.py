#!/usr/bin/env python3
"""Does TensorRT-LLM's DSpark (optionally with confidence scheduling) run here?

Loads the runtime YAML, optionally points it at a DSpark cost table and turns on
confidence scheduling, generates a small greedy batch and reports throughput.
A feasibility check for H100 (SM90), not a benchmark.
"""

from __future__ import annotations

import argparse
import json
import time

import yaml

PROMPTS = [
    "Explain step by step how a compiler turns source code into machine code.",
    "Write a detailed history of the printing press.",
    "Describe how vaccines train the immune system.",
    "Write a long story about a lighthouse keeper.",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--config", required=True)
    p.add_argument("--cost-table", default=None,
                   help="Enable confidence scheduling with this cost table.")
    p.add_argument("--num-prompts", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--dump-tokens", default=None,
                   help="Write the generated token ids to this JSON file.")
    args = p.parse_args()

    import tensorrt_llm
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi.llm_args import update_llm_args_with_extra_dict

    with open(args.config) as f:
        config = yaml.safe_load(f)
    if args.cost_table:
        config["speculative_config"]["enable_confidence_scheduling"] = True
        config["speculative_config"]["confidence_cost_table_path"] = args.cost_table

    llm_args = update_llm_args_with_extra_dict(
        {"model": args.model, "backend": "pytorch"}, config)
    llm = LLM(**llm_args)
    print(f"TensorRT-LLM {tensorrt_llm.__version__} loaded; confidence "
          f"scheduling={'on' if args.cost_table else 'off'}", flush=True)

    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(args.num_prompts)]
    params = SamplingParams(max_tokens=args.max_tokens, temperature=0.0)
    llm.generate(prompts[:2], params)  # warmup
    start = time.perf_counter()
    outs = llm.generate(prompts, params)
    elapsed = time.perf_counter() - start
    tokens = sum(len(o.outputs[0].token_ids) for o in outs)
    print(f"{len(outs)} requests, {tokens} tokens in {elapsed:.2f}s "
          f"= {tokens / elapsed:.1f} tok/s", flush=True)
    print("sample:", outs[0].outputs[0].text[:300].replace("\n", " "), flush=True)
    if args.dump_tokens:
        with open(args.dump_tokens, "w") as f:
            json.dump([list(o.outputs[0].token_ids) for o in outs], f)
    llm.shutdown()


if __name__ == "__main__":
    main()
