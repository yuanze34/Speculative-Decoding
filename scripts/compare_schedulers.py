from __future__ import annotations

import argparse
import csv
from pathlib import Path

from heterospec.mock_backend import build_mock_backend
from heterospec.reporting import summarize
from heterospec.runtime import HeteroSpecRuntime
from heterospec.scheduler import AdaptiveScheduler, FixedScheduler


def run_once(prompt: str, scheduler_name: str, max_new_tokens: int, quality: float, seed: int) -> dict[str, float | int | str]:
    tokenizer, draft, target = build_mock_backend(quality=quality, seed=seed)
    if scheduler_name == "adaptive":
        scheduler = AdaptiveScheduler()
    else:
        depth = int(scheduler_name.removeprefix("fixed-"))
        scheduler = FixedScheduler(depth=depth)
    runtime = HeteroSpecRuntime(tokenizer, draft, target, scheduler)
    result = runtime.generate(prompt, max_new_tokens=max_new_tokens)
    row = summarize(result)
    row["scheduler"] = scheduler_name
    row["quality"] = quality
    row["seed"] = seed
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare fixed-k and adaptive schedulers.")
    parser.add_argument("--prompt-file", type=Path, default=Path("examples/prompts.txt"))
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--quality", type=float, default=0.72)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 17])
    parser.add_argument("--out", type=Path, default=Path("runs/compare.csv"))
    args = parser.parse_args()

    prompts = [line.strip() for line in args.prompt_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    schedulers = ["fixed-1", "fixed-2", "fixed-4", "fixed-8", "adaptive"]
    rows: list[dict[str, float | int | str]] = []

    for prompt_index, prompt in enumerate(prompts):
        for seed in args.seeds:
            for scheduler in schedulers:
                row = run_once(prompt, scheduler, args.max_new_tokens, args.quality, seed)
                row["prompt_index"] = prompt_index
                rows.append(row)
                print(
                    f"prompt={prompt_index} seed={seed} scheduler={scheduler} "
                    f"tps={row['tokens_per_second']:.2f} accept={row['acceptance_rate']:.2f}"
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
