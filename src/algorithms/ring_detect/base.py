"""Abstract pipeline step and pipeline container."""
import time
from abc import ABC, abstractmethod
from typing import Sequence, Tuple

import numpy as np

from .context import Context, SHOW_TIMING


class AlgorithmStep(ABC):
    """Every step implements process(ctx); views/plots are optional previews."""

    name: str = "step"

    @abstractmethod
    def process(self, ctx: Context) -> None:
        """Read upstream context products and write this step's products."""

    def views(self, ctx: Context) -> Sequence[Tuple[str, np.ndarray, Sequence[str]]]:
        return ()

    def plots(self, ctx: Context) -> Sequence[Tuple[str, np.ndarray]]:
        return ()

    def invoke(self, ctx: Context) -> Context:
        t0 = time.perf_counter()
        self.process(ctx)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ctx.timings[self.name] = dt_ms
        if ctx.stepper is not None:
            for title, canvas, lines in self.views(ctx):
                extra = ["%.1f ms" % dt_ms] if SHOW_TIMING else []
                ctx.stepper.show(title, canvas, list(lines) + extra)
            for title, canvas in self.plots(ctx):
                ctx.stepper.show_plot(title, canvas)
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

    def append(self, step: AlgorithmStep) -> "Pipeline":
        self.steps.append(step)
        return self

    def describe(self) -> str:
        return " | ".join(s.name for s in self.steps)
