"""Abstract pipeline step and pipeline container."""
from abc import ABC, abstractmethod
from typing import Sequence

from .context import Context


class AlgorithmStep(ABC):
    """Every step implements process(ctx)."""

    name: str = "step"

    @abstractmethod
    def process(self, ctx: Context) -> None:
        """Read upstream context products and write this step's products."""

    def invoke(self, ctx: Context) -> Context:
        self.process(ctx)
        return ctx

    __call__ = invoke

    def __or__(self, other: "AlgorithmStep") -> "Pipeline":
        tail = other.steps if isinstance(other, Pipeline) else [other]
        return Pipeline([self] + list(tail))

    def __repr__(self):
        return "<%s>" % self.name


class Pipeline(AlgorithmStep):
    """Sequential step container that is itself an AlgorithmStep."""

    name = "pipeline"

    def __init__(self, steps: Sequence[AlgorithmStep] = (), name: str = None):
        self.steps = list(steps)
        if name:
            self.name = name

    def process(self, ctx: Context) -> None:
        for step in self.steps:
            step.invoke(ctx)

    def __or__(self, other: AlgorithmStep) -> "Pipeline":
        tail = other.steps if isinstance(other, Pipeline) else [other]
        return Pipeline(self.steps + list(tail))
