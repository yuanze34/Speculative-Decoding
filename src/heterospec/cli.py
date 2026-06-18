from __future__ import annotations

import argparse
from pathlib import Path

from heterospec.mock_backend import build_mock_backend
from heterospec.reporting import summarize, write_round_csv
from heterospec.runtime import HeteroSpecRuntime
from heterospec.scheduler import AdaptiveScheduler, FixedScheduler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a heterogeneous speculative decoding prototype experiment."
    )
    parser.add_argument("--prompt", default="Write a compact JSON object with three fields.")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--scheduler", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--fixed-depth", type=int, default=4)
    parser.add_argument("--quality", type=float, default=0.72, help="Mock draft acceptance tendency.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--csv", type=Path, default=None, help="Optional per-round CSV output path.")
    parser.add_argument("--show-text", action="store_true", help="Print generated text.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tokenizer, draft, target = build_mock_backend(quality=args.quality, seed=args.seed)
    if args.scheduler == "adaptive":
        scheduler = AdaptiveScheduler()
    else:
        scheduler = FixedScheduler(depth=args.fixed_depth)

    runtime = HeteroSpecRuntime(
        tokenizer=tokenizer,
        draft_engine=draft,
        verify_engine=target,
        scheduler=scheduler,
    )
    result = runtime.generate(args.prompt, max_new_tokens=args.max_new_tokens)
    summary = summarize(result)

    print("HeteroSpec prototype result")
    print("---------------------------")
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    if args.show_text:
        print("\nGenerated text")
        print("--------------")
        print(result.text)

    if args.csv is not None:
        write_round_csv(result, args.csv)
        print(f"\nWrote per-round stats to {args.csv}")


if __name__ == "__main__":
    main()
