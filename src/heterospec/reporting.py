from __future__ import annotations

import csv
from pathlib import Path

from heterospec.types import GenerationResult


def summarize(result: GenerationResult) -> dict[str, float | int | str]:
    rounds = result.rounds
    drafted = sum(round_stat.drafted for round_stat in rounds)
    accepted = sum(round_stat.accepted for round_stat in rounds)
    rejected = sum(round_stat.rejected for round_stat in rounds)
    return {
        "generated_tokens": result.generated_tokens,
        "rounds": len(rounds),
        "drafted": drafted,
        "accepted": accepted,
        "rejected": rejected,
        "acceptance_rate": accepted / drafted if drafted else 0.0,
        "latency_s": result.total_latency_s,
        "tokens_per_second": result.tokens_per_second,
        "energy_j": result.total_energy_j,
        "energy_per_token_j": result.total_energy_j / result.generated_tokens if result.generated_tokens else 0.0,
        "mean_depth": drafted / len(rounds) if rounds else 0.0,
    }


def write_round_csv(result: GenerationResult, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "step",
                "policy",
                "requested_depth",
                "drafted",
                "accepted",
                "rejected",
                "acceptance_rate",
                "draft_latency_s",
                "verify_latency_s",
                "round_latency_s",
                "draft_energy_j",
                "verify_energy_j",
            ],
        )
        writer.writeheader()
        for round_stat in result.rounds:
            writer.writerow(
                {
                    "step": round_stat.step,
                    "policy": round_stat.policy,
                    "requested_depth": round_stat.requested_depth,
                    "drafted": round_stat.drafted,
                    "accepted": round_stat.accepted,
                    "rejected": round_stat.rejected,
                    "acceptance_rate": round_stat.acceptance_rate,
                    "draft_latency_s": round_stat.draft_latency_s,
                    "verify_latency_s": round_stat.verify_latency_s,
                    "round_latency_s": round_stat.round_latency_s,
                    "draft_energy_j": round_stat.draft_energy_j,
                    "verify_energy_j": round_stat.verify_energy_j,
                }
            )
