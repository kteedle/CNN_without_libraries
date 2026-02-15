# framework/operations.py
from .tensor import Tensor, CPP_AVAILABLE, cpp_backend


def flatten(x: Tensor) -> Tensor:
    B = x.shape[0]
    F = x.size // B
    return x.reshape(B, F)


def relu(x: Tensor) -> Tensor:
    out_flat = [v if v > 0 else 0.0 for v in x._flat]
    out = Tensor(out_flat, shape=x.shape, requires_grad=x.requires_grad)

    def _backward(grad_out):
        gx = [grad_out._flat[i] if x._flat[i] > 0 else 0.0 for i in range(x.size)]
        return [Tensor(gx, shape=x.shape)]

    if out.requires_grad:
        out._parents = [x]
        out._backward = _backward

    return out


def matmul(a: Tensor, b: Tensor) -> Tensor:
    out_flat, out_shape = cpp_backend.matmul_flat(a._flat, list(a.shape), b._flat, list(b.shape))
    out = Tensor(out_flat, shape=tuple(out_shape), requires_grad=(a.requires_grad or b.requires_grad))

    def _backward(grad_out):
        return [grad_out.matmul(b.transpose()), a.transpose().matmul(grad_out)]

    if out.requires_grad:
        out._parents = [a, b]
        out._backward = _backward

    return out


def conv2d(x: Tensor, w: Tensor, b: Tensor, stride=1, padding=0) -> Tensor:
    out_flat, out_shape = cpp_backend.conv2d_forward_flat(
        x._flat, list(x.shape),
        w._flat, list(w.shape),
        b._flat, list(b.shape),
        stride, padding
    )

    out = Tensor(out_flat, shape=tuple(out_shape), requires_grad=(x.requires_grad or w.requires_grad or b.requires_grad))

    def _backward(grad_out):
        gx, gw, gb = cpp_backend.conv2d_backward_flat(
            x._flat, list(x.shape),
            w._flat, list(w.shape),
            grad_out._flat, list(grad_out.shape),
            stride, padding
        )

        return [
            Tensor(gx, shape=x.shape),
            Tensor(gw, shape=w.shape),
            Tensor(gb, shape=b.shape),
        ]

    if out.requires_grad:
        out._parents = [x, w, b]
        out._backward = _backward

    return out


def max_pool2d(x: Tensor, kernel_size: int, stride: int = None) -> Tensor:
    if stride is None:
        stride = kernel_size

    out_flat, out_shape, mask = cpp_backend.maxpool2d_forward_flat(
        x._flat, list(x.shape),
        kernel_size, stride
    )

    out = Tensor(out_flat, shape=tuple(out_shape), requires_grad=x.requires_grad)

    def _backward(grad_out):
        gx = cpp_backend.maxpool2d_backward_flat(
            grad_out._flat, list(grad_out.shape),
            mask,
            list(x.shape)
        )
        return [Tensor(gx, shape=x.shape)]

    if out.requires_grad:
        out._parents = [x]
        out._backward = _backward

    return out
