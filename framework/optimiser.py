# framework/optimiser.py
from .tensor import Tensor


class SGD:
    def __init__(self, params, lr=0.01):
        self.params = list(params)
        self.lr = lr

    def step(self):
        for p in self.params:
            if not p.requires_grad:
                continue
            if p.grad is None:
                continue

            for i in range(p.size):
                p._flat[i] -= self.lr * p.grad[i]

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()
