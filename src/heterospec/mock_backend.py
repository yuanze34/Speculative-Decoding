from __future__ import annotations

import random
import time
from dataclasses import dataclass

from heterospec.types import DraftBatch, Token, Tokenizer, VerifyResult


class ByteTokenizer:
    def encode(self, text: str) -> list[Token]:
        return list(text.encode("utf-8", errors="replace"))

    def decode(self, tokens: list[Token]) -> str:
        return bytes(token % 256 for token in tokens).decode("utf-8", errors="replace")


@dataclass(slots=True)
class MockTargetModel:
    vocab_size: int = 96
    seed: int = 7
    base_latency_s: float = 0.010
    per_token_latency_s: float = 0.002
    power_w: float = 60.0

    def next_token(self, context: list[Token]) -> Token:
        state = self.seed
        for token in context[-64:]:
            state = ((state * 1103515245) + token + 12345) & 0x7FFFFFFF
        # Printable ASCII range keeps CLI output readable.
        return 32 + (state % self.vocab_size)

    def verify(self, context: list[Token], drafted: list[Token]) -> VerifyResult:
        started = time.perf_counter()
        accepted = 0
        working = list(context)

        for token in drafted:
            target_token = self.next_token(working)
            if token != target_token:
                latency_s = self._simulate_latency(started, len(drafted))
                return VerifyResult(
                    accepted=accepted,
                    correction=target_token,
                    bonus=None,
                    latency_s=latency_s,
                    energy_j=latency_s * self.power_w,
                )
            accepted += 1
            working.append(token)

        bonus = self.next_token(working)
        latency_s = self._simulate_latency(started, len(drafted) + 1)
        return VerifyResult(
            accepted=accepted,
            correction=None,
            bonus=bonus,
            latency_s=latency_s,
            energy_j=latency_s * self.power_w,
        )

    def _simulate_latency(self, started: float, tokens: int) -> float:
        target = self.base_latency_s + self.per_token_latency_s * max(tokens, 1)
        while time.perf_counter() - started < target:
            pass
        return time.perf_counter() - started


@dataclass(slots=True)
class MockDraftModel:
    target: MockTargetModel
    quality: float = 0.72
    seed: int = 13
    base_latency_s: float = 0.002
    per_token_latency_s: float = 0.001
    power_w: float = 12.0
    policy: str = "mock-small-lm"

    def __post_init__(self) -> None:
        self._random = random.Random(self.seed)

    def propose(self, context: list[Token], depth: int) -> DraftBatch:
        started = time.perf_counter()
        working = list(context)
        tokens: list[Token] = []

        for _ in range(depth):
            target_token = self.target.next_token(working)
            if self._random.random() < self.quality:
                token = target_token
            else:
                token = 32 + self._random.randrange(self.target.vocab_size)
                if token == target_token:
                    token = 32 + ((token - 31) % self.target.vocab_size)
            tokens.append(token)
            working.append(token)

        latency_s = self._simulate_latency(started, depth)
        return DraftBatch(
            tokens=tokens,
            policy=self.policy,
            depth=depth,
            latency_s=latency_s,
            energy_j=latency_s * self.power_w,
        )

    def _simulate_latency(self, started: float, tokens: int) -> float:
        target = self.base_latency_s + self.per_token_latency_s * max(tokens, 1)
        while time.perf_counter() - started < target:
            pass
        return time.perf_counter() - started


def build_mock_backend(
    quality: float = 0.72,
    seed: int = 7,
) -> tuple[Tokenizer, MockDraftModel, MockTargetModel]:
    target = MockTargetModel(seed=seed)
    draft = MockDraftModel(target=target, quality=quality, seed=seed + 17)
    return ByteTokenizer(), draft, target
