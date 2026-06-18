from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from statistics import mean

from heterospec.types import RoundStats


@dataclass(slots=True)
class ScheduleDecision:
    policy: str
    depth: int


class Scheduler:
    def choose(self, step: int, context_tokens: int) -> ScheduleDecision:
        raise NotImplementedError

    def observe(self, stats: RoundStats) -> None:
        raise NotImplementedError


@dataclass(slots=True)
class FixedScheduler(Scheduler):
    depth: int = 4
    policy: str = "fixed"

    def choose(self, step: int, context_tokens: int) -> ScheduleDecision:
        return ScheduleDecision(policy=self.policy, depth=self.depth)

    def observe(self, stats: RoundStats) -> None:
        return None


@dataclass(slots=True)
class AdaptiveScheduler(Scheduler):
    candidate_depths: tuple[int, ...] = (1, 2, 4, 6, 8, 12)
    policy: str = "adaptive"
    window_size: int = 16
    energy_weight: float = 0.01
    min_depth: int = 1
    max_depth: int = 12
    _history: deque[RoundStats] = field(default_factory=deque, init=False)

    def choose(self, step: int, context_tokens: int) -> ScheduleDecision:
        if not self._history:
            return ScheduleDecision(policy=self.policy, depth=4)

        best_depth = self.min_depth
        best_score = float("-inf")
        acceptance = self._position_acceptance_estimate()
        draft_base, draft_per_token = self._latency_model("draft")
        verify_base, verify_per_token = self._latency_model("verify")
        draft_power, verify_power = self._power_model()

        for depth in self.candidate_depths:
            if depth < self.min_depth or depth > self.max_depth:
                continue
            expected_accepted = sum(acceptance ** index for index in range(1, depth + 1))
            draft_latency = draft_base + draft_per_token * depth
            verify_latency = verify_base + verify_per_token * (depth + 1)
            round_latency = max(draft_latency, 0.0) + verify_latency
            energy = draft_latency * draft_power + verify_latency * verify_power
            score = expected_accepted / max(round_latency + self.energy_weight * energy, 1e-9)
            if score > best_score:
                best_score = score
                best_depth = depth

        return ScheduleDecision(policy=self.policy, depth=best_depth)

    def observe(self, stats: RoundStats) -> None:
        self._history.append(stats)
        while len(self._history) > self.window_size:
            self._history.popleft()

    def _position_acceptance_estimate(self) -> float:
        rates = [stats.acceptance_rate for stats in self._history if stats.drafted > 0]
        if not rates:
            return 0.5
        # Keep exploration alive even after a bad burst.
        return min(0.98, max(0.05, mean(rates)))

    def _latency_model(self, kind: str) -> tuple[float, float]:
        if kind == "draft":
            latencies = [stats.draft_latency_s for stats in self._history if stats.drafted > 0]
        else:
            latencies = [stats.verify_latency_s for stats in self._history if stats.drafted > 0]
        if not latencies:
            return 0.001, 0.001
        avg = mean(latencies)
        avg_depth = max(mean([stats.drafted for stats in self._history if stats.drafted > 0]), 1.0)
        base = avg * 0.35
        per_token = max((avg - base) / avg_depth, 1e-6)
        return base, per_token

    def _power_model(self) -> tuple[float, float]:
        draft_samples = [
            stats.draft_energy_j / stats.draft_latency_s
            for stats in self._history
            if stats.draft_latency_s > 0
        ]
        verify_samples = [
            stats.verify_energy_j / stats.verify_latency_s
            for stats in self._history
            if stats.verify_latency_s > 0
        ]
        draft_power = mean(draft_samples) if draft_samples else 12.0
        verify_power = mean(verify_samples) if verify_samples else 60.0
        return draft_power, verify_power
