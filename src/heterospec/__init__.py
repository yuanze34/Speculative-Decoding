"""Heterogeneous speculative decoding prototype."""

from heterospec.runtime import HeteroSpecRuntime
from heterospec.scheduler import AdaptiveScheduler, FixedScheduler

__all__ = ["HeteroSpecRuntime", "AdaptiveScheduler", "FixedScheduler"]
