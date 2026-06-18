from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

Token = int


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[Token]:
        ...

    def decode(self, tokens: list[Token]) -> str:
        ...


@dataclass(slots=True)
class DraftBatch:
    tokens: list[Token]
    policy: str
    depth: int
    latency_s: float
    energy_j: float = 0.0


@dataclass(slots=True)
class VerifyResult:
    accepted: int
    correction: Token | None
    bonus: Token | None
    latency_s: float
    energy_j: float = 0.0


@dataclass(slots=True)
class RoundStats:
    step: int
    policy: str
    requested_depth: int
    drafted: int
    accepted: int
    rejected: int
    draft_latency_s: float
    verify_latency_s: float
    round_latency_s: float
    draft_energy_j: float
    verify_energy_j: float

    @property
    def acceptance_rate(self) -> float:
        if self.drafted == 0:
            return 0.0
        return self.accepted / self.drafted


@dataclass(slots=True)
class GenerationResult:
    prompt: str
    output_tokens: list[Token]
    text: str
    rounds: list[RoundStats] = field(default_factory=list)

    @property
    def generated_tokens(self) -> int:
        return len(self.output_tokens)

    @property
    def total_latency_s(self) -> float:
        return sum(round_stat.round_latency_s for round_stat in self.rounds)

    @property
    def total_energy_j(self) -> float:
        return sum(
            round_stat.draft_energy_j + round_stat.verify_energy_j
            for round_stat in self.rounds
        )

    @property
    def tokens_per_second(self) -> float:
        if self.total_latency_s <= 0:
            return 0.0
        return self.generated_tokens / self.total_latency_s

    @property
    def mean_acceptance_rate(self) -> float:
        drafted = sum(round_stat.drafted for round_stat in self.rounds)
        if drafted == 0:
            return 0.0
        accepted = sum(round_stat.accepted for round_stat in self.rounds)
        return accepted / drafted
