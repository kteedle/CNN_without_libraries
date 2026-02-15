# framework/loss.py
import math
from .tensor import Tensor


class CrossEntropyLoss:
    """
    Takes logits [B,C] and target indices [B,1] or [B]
    """

    def __init__(self, reduction="mean"):
        self.reduction = reduction

    def __call__(self, logits: Tensor, targets: Tensor) -> Tensor:
        if logits.ndim != 2:
            raise ValueError("CrossEntropyLoss expects logits shape [B,C]")

        B, C = logits.shape

        # targets to flat indices
        if targets.ndim == 2:
            t = [int(targets._flat[i * 1]) for i in range(B)]
        else:
            t = [int(x) for x in targets._flat]

        # softmax + loss forward
        probs = [0.0] * (B * C)
        losses = [0.0] * B

        for b in range(B):
            # numerical stability
            row = logits._flat[b * C : (b + 1) * C]
            maxv = max(row)

            exps = [math.exp(v - maxv) for v in row]
            sumexp = sum(exps)

            for c in range(C):
                probs[b * C + c] = exps[c] / sumexp

            losses[b] = -math.log(probs[b * C + t[b]] + 1e-12)

        if self.reduction == "mean":
            loss_val = sum(losses) / B
        elif self.reduction == "sum":
            loss_val = sum(losses)
        else:
            return Tensor(losses, shape=(B, 1), requires_grad=logits.requires_grad)

        out = Tensor(loss_val, requires_grad=logits.requires_grad)

        # backward: dlogits = (softmax - onehot)/B
        def _backward(grad_out):
            grad_logits = probs[:]  # copy
            for b in range(B):
                grad_logits[b * C + t[b]] -= 1.0

            if self.reduction == "mean":
                scale = grad_out._flat[0] / B
            else:
                scale = grad_out._flat[0]

            for i in range(len(grad_logits)):
                grad_logits[i] *= scale

            return [Tensor(grad_logits, shape=logits.shape)]

        if out.requires_grad:
            out._parents = [logits]
            out._backward = _backward

        return out
