from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

from heterospec.scheduler import Scheduler
from heterospec.types import DraftBatch, GenerationResult, RoundStats, Token, Tokenizer, VerifyResult


class DraftEngine(Protocol):
    def propose(self, context: list[Token], depth: int) -> DraftBatch:
        ...


class VerifyEngine(Protocol):
    def verify(self, context: list[Token], drafted: list[Token]) -> VerifyResult:
        ...


@dataclass(slots=True)
class HeteroSpecRuntime:
    tokenizer: Tokenizer
    draft_engine: DraftEngine
    verify_engine: VerifyEngine
    scheduler: Scheduler

    def generate(self, prompt: str, max_new_tokens: int = 128) -> GenerationResult:
        prompt_tokens = self.tokenizer.encode(prompt)
        context = list(prompt_tokens)
        output: list[Token] = []
        rounds: list[RoundStats] = []
        step = 0

        while len(output) < max_new_tokens:
            decision = self.scheduler.choose(step=step, context_tokens=len(context))
            depth = max(1, min(decision.depth, max_new_tokens - len(output)))
            round_started = time.perf_counter()

            draft = self.draft_engine.propose(context, depth)
            verification = self.verify_engine.verify(context, draft.tokens)

            accepted_tokens = draft.tokens[: verification.accepted]
            produced = list(accepted_tokens)
            if verification.correction is not None and len(output) + len(produced) < max_new_tokens:
                produced.append(verification.correction)
            elif verification.bonus is not None and len(output) + len(produced) < max_new_tokens:
                produced.append(verification.bonus)

            context.extend(produced)
            output.extend(produced)

            round_latency = time.perf_counter() - round_started
            stats = RoundStats(
                step=step,
                policy=decision.policy,
                requested_depth=depth,
                drafted=len(draft.tokens),
                accepted=verification.accepted,
                rejected=max(0, len(draft.tokens) - verification.accepted),
                draft_latency_s=draft.latency_s,
                verify_latency_s=verification.latency_s,
                round_latency_s=round_latency,
                draft_energy_j=draft.energy_j,
                verify_energy_j=verification.energy_j,
            )
            rounds.append(stats)
            self.scheduler.observe(stats)
            step += 1

        return GenerationResult(
            prompt=prompt,
            output_tokens=output[:max_new_tokens],
            text=self.tokenizer.decode(output[:max_new_tokens]),
            rounds=rounds,
        )
