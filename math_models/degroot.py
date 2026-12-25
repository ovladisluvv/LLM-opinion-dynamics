import numpy as np

from math_models.common import MathModel, has_consensus


class DegrootModel(MathModel):
    """
    DeGroot model. The update rule is:
        x(t + 1) = W @ x(t)
    Consensus requires spread below eps by default.
    """
    name = "degroot"

    def __init__(self, weights: np.ndarray, strict_consensus: bool = True):
        super().__init__(weights)
        if not isinstance(strict_consensus, bool):
            raise ValueError("strict_consensus must be a boolean")
        self.strict_consensus = strict_consensus

    def params(self) -> dict:
        return {"strict_consensus": self.strict_consensus}

    def step(self, opinions: np.ndarray, initial_opinions: np.ndarray) -> np.ndarray:
        return self.weights @ opinions

    def check_stop(self, previous: np.ndarray | None, current: np.ndarray, eps: float) -> bool:
        return has_consensus(current, eps, strict=self.strict_consensus)


if __name__ == "__main__":
    W = np.array([
        [0.5, 0.4, 0.0, 0.1],
        [0.2, 0.5, 0.3, 0.0],
        [0.1, 0.3, 0.6, 0.0],
        [0.1, 0.0, 0.2, 0.7]
    ], dtype=float)

    x0 = np.array([1.0, 0.5, 0.0, 0.2], dtype=float)
    T = 100

    result = DegrootModel(W).simulate(x0, T, eps=1e-6)

    result.print_trajectory()
    result.print_results()
