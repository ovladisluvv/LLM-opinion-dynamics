from abc import ABC, abstractmethod
from math import ulp

import numpy as np


def validate_weights(weights: np.ndarray) -> None:
    """Validate a row-stochastic influence matrix"""
    if weights.ndim != 2:
        raise ValueError("Weight matrix has to be two-dimensional")

    rows, cols = weights.shape
    if rows == 0 or cols == 0:
        raise ValueError("Weight matrix has to be not empty")

    if rows != cols:
        raise ValueError("Weight matrix has to be square")

    if np.any(weights < 0):
        raise ValueError("Weight matrix has to be non-negative")

    row_sums = weights.sum(axis=1)
    if not np.allclose(row_sums, 1.0):
        raise ValueError(f"Each row has to sum to 1. Current row sums: {row_sums}")


def validate_opinions(weights: np.ndarray, opinions: np.ndarray) -> None:
    """Validate an opinion vector against the weight matrix"""
    if opinions.ndim != 1:
        raise ValueError("Opinion vector has to be one-dimensional")

    if weights.shape[0] != opinions.shape[0]:
        raise ValueError("The size of the opinion vector has to match the weight matrix size")


def has_consensus(opinions: np.ndarray, eps: float = 1e-6, strict: bool = True) -> bool:
    """Compare the spread with eps, allowing for rounding of the two endpoints."""
    low, high = float(np.min(opinions)), float(np.max(opinions))
    spread = high - low
    # Subtracting nearby scores can lose precision relative to their difference.
    if spread > 0 and eps > 0 and abs(spread - eps) <= max(ulp(low), ulp(high), ulp(eps)):
        spread = eps
    return spread < eps if strict else spread <= eps


def has_converged(previous_opinions: np.ndarray, opinions: np.ndarray, eps: float = 1e-6) -> bool:
    """Stationarity: the maximum absolute change of any opinion between two consecutive steps is at most eps"""
    return np.max(np.abs(opinions - previous_opinions)) <= eps


class TrajectoryResult:
    """Numeric opinion trajectory of a mathematical model together with its stopping information"""
    def __init__(self):
        self.trajectory: list[np.ndarray] = []
        self.total_steps = 0
        self.converged = False
        self.convergence_step: int | None = None

    @property
    def final_opinions(self) -> np.ndarray:
        if not self.trajectory:
            return np.array([])

        return self.trajectory[-1].copy()

    def print_trajectory(self, precision: int = 6) -> None:
        print("Opinion trajectory:")

        for t, opinions in enumerate(self.trajectory):
            formatted_opinions = ", ".join(f"{opinion:.{precision}f}" for opinion in opinions)
            print(f"Step {t:>{len(str(self.total_steps))}}: {formatted_opinions}")

        print()

    def print_results(self) -> None:
        print("Simulation results:")
        print(f"- Total steps: {self.total_steps}")

        if self.trajectory:
            print("- Final opinions:")

            for i, opinion in enumerate(self.final_opinions):
                print(f"    Agent {i}: {opinion:.6f}")

        convergence_verb = "has" if self.converged else "hasn't"
        print(f"- Model {convergence_verb} converged")

        if self.converged:
            print(f"- Steps to convergence: {self.convergence_step}")

        print()


class MathModel(ABC):
    """
    Opinion dynamics model on a fixed row-stochastic weight matrix

    A model defines three things the experiment pipeline relies on:
    the numeric update rule (step), the stopping criterion (check_stop), which the
    LLM runner applies to judge scores as well, and the model-specific information
    shown to a participant agent (participant_prompt_fields)
    """
    name: str = ""

    def __init__(self, weights: np.ndarray):
        weights = np.asarray(weights, dtype=float)
        validate_weights(weights)
        self.weights = weights

    @property
    def size(self) -> int:
        return self.weights.shape[0]

    @abstractmethod
    def step(self, opinions: np.ndarray, initial_opinions: np.ndarray) -> np.ndarray:
        """Return one update, initial_opinions anchors FJ and is ignored by DeGroot"""

    @abstractmethod
    def check_stop(self, previous: np.ndarray | None, current: np.ndarray, eps: float) -> bool:
        """Check stopping, previous is None initially and is ignored by consensus rules"""

    def participant_prompt_fields(self, agent_index: int, agent) -> dict[str, str]:
        """Model-specific placeholders for the participant prompt block. Empty by default"""
        return {}

    def describe(self) -> dict:
        """JSON-serializable description for experiment metadata"""
        return {"name": self.name, "params": self.params()}

    def params(self) -> dict:
        """Model parameters as JSON-serializable values"""
        return {}

    def simulate(
        self,
        initial_opinions: np.ndarray,
        max_steps: int,
        eps: float = 1e-6,
        stop_on_convergence: bool = True,
    ) -> TrajectoryResult:
        """Record first convergence, optionally continuing through max_steps"""
        if max_steps < 0:
            raise ValueError("Maximum number of steps has to be non-negative")

        if eps < 0:
            raise ValueError("Epsilon has to be non-negative")

        initial_opinions = np.asarray(initial_opinions, dtype=float)
        validate_opinions(self.weights, initial_opinions)

        result = TrajectoryResult()
        current = initial_opinions.copy()
        previous = None

        for step in range(max_steps + 1):
            if step > 0:
                previous = current
                current = self.step(previous, initial_opinions)

            result.trajectory.append(current.copy())
            result.total_steps = step

            if not result.converged and self.check_stop(previous, current, eps):
                result.converged = True
                result.convergence_step = step

                if stop_on_convergence:
                    break

        return result
