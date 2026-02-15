# framework/tensor.py
import math
import random
from typing import List, Tuple, Optional, Union
import sys
import os

# Windows DLL path fix (only needed on Windows)
if sys.platform == "win32":
    mingw_paths = [
        r"C:\msys64\ucrt64\bin",
        r"C:\msys64\mingw64\bin",
        r"C:\MinGW\bin",
    ]
    for p in mingw_paths:
        if os.path.exists(p):
            try:
                os.add_dll_directory(p)
                break
            except Exception:
                pass

# Try to import C++ backend
try:
    import cpp_backend  
    CPP_AVAILABLE = True
    print("✅ C++ backend loaded successfully")
except ImportError as e:
    CPP_AVAILABLE = False
    cpp_backend = None
    print(f"⚠️  C++ backend not available: {e}")
    print("   Using Python fallback")

Number = Union[int, float]


def _flatten(data):
    out = []
    if isinstance(data, list):
        for item in data:
            out.extend(_flatten(item))
    else:
        out.append(float(data))
    return out


def _compute_shape(data):
    shape = []
    while isinstance(data, list):
        shape.append(len(data))
        data = data[0] if len(data) > 0 else []
    return tuple(shape)


def _reshape_flat(flat: List[float], shape: Tuple[int, ...]):
    if len(shape) == 0:
        return flat[0]

    if len(shape) == 1:
        return flat[: shape[0]]

    size_rest = 1
    for d in shape[1:]:
        size_rest *= d

    out = []
    for i in range(shape[0]):
        start = i * size_rest
        out.append(_reshape_flat(flat[start : start + size_rest], shape[1:]))
    return out


class Tensor:
    """
    Minimal autograd tensor.
    Data is stored as flat list + shape.
    """

    def __init__(
        self,
        data: Union[List, Number, "Tensor"],
        shape: Optional[Tuple[int, ...]] = None,
        requires_grad: bool = False,
    ):
        if isinstance(data, Tensor):
            self._flat = data._flat.copy()
            self._shape = data._shape
        elif isinstance(data, (int, float)):
            self._flat = [float(data)]
            self._shape = (1,)
        elif isinstance(data, list):
            flat = _flatten(data)
            if shape is None:
                shape = _compute_shape(data)
            self._flat = flat
            self._shape = tuple(shape)
        else:
            raise TypeError(f"Unsupported type: {type(data)}")

        # validate shape
        total = 1
        for d in self._shape:
            total *= d
        if total != len(self._flat):
            raise ValueError(f"Shape {self._shape} does not match data length {len(self._flat)}")

        self.requires_grad = requires_grad
        self.grad: Optional[List[float]] = [0.0] * len(self._flat) if requires_grad else None

        # autograd internals
        self._parents = []
        self._backward = None

    # ---------------- Properties ----------------
    @property
    def shape(self):
        return self._shape

    @property
    def ndim(self):
        return len(self._shape)

    @property
    def size(self):
        return len(self._flat)

    def numpy(self):
        return _reshape_flat(self._flat, self._shape)

    def item(self):
        if self.size != 1:
            raise ValueError("item() only works for scalar tensors")
        return self._flat[0]

    # ---------------- Basic utilities ----------------
    def zero_grad(self):
        if self.grad is not None:
            for i in range(len(self.grad)):
                self.grad[i] = 0.0

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        else:
            shape = tuple(shape)

        out = Tensor(self._flat.copy(), shape=shape, requires_grad=self.requires_grad)

        def _backward(grad_out):
            return [Tensor(grad_out._flat.copy(), shape=self.shape)]

        if self.requires_grad:
            out._parents = [self]
            out._backward = _backward

        return out

    def transpose(self):
        if self.ndim != 2:
            raise ValueError("transpose() only supports 2D tensors")

        m, n = self.shape
        out_flat = [0.0] * (m * n)

        for i in range(m):
            for j in range(n):
                out_flat[j * m + i] = self._flat[i * n + j]

        out = Tensor(out_flat, shape=(n, m), requires_grad=self.requires_grad)

        def _backward(grad_out):
            return [grad_out.transpose()]

        if self.requires_grad:
            out._parents = [self]
            out._backward = _backward

        return out

    # ---------------- Autograd ----------------
    def backward(self, grad: Optional["Tensor"] = None):
        if not self.requires_grad:
            return

        if grad is None:
            grad = Tensor(1.0)

        if self.grad is None:
            self.grad = [0.0] * self.size

        for i in range(self.size):
            self.grad[i] += grad._flat[i] if i < len(grad._flat) else 0.0

        if self._backward is not None:
            parent_grads = self._backward(grad)
            for parent, g in zip(self._parents, parent_grads):
                if parent.requires_grad:
                    parent.backward(g)

    # ---------------- Operators ----------------
    def __add__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)

        # support bias add: [B,F] + [F]
        if self.shape == other.shape:
            out_flat = [a + b for a, b in zip(self._flat, other._flat)]
            out = Tensor(out_flat, shape=self.shape, requires_grad=(self.requires_grad or other.requires_grad))

            def _backward(grad_out):
                return [grad_out, grad_out]

        elif len(self.shape) == 2 and len(other.shape) == 1 and self.shape[1] == other.shape[0]:
            B, F = self.shape
            out_flat = []
            for b in range(B):
                for f in range(F):
                    out_flat.append(self._flat[b * F + f] + other._flat[f])

            out = Tensor(out_flat, shape=self.shape, requires_grad=(self.requires_grad or other.requires_grad))

            def _backward(grad_out):
                grad_other = [0.0] * F
                for b in range(B):
                    for f in range(F):
                        grad_other[f] += grad_out._flat[b * F + f]
                return [grad_out, Tensor(grad_other, shape=other.shape)]

        else:
            raise ValueError(f"Add shape mismatch {self.shape} vs {other.shape}")

        if out.requires_grad:
            out._parents = [self, other]
            out._backward = _backward

        return out

    def __sub__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        neg = other * Tensor(-1.0)
        return self + neg

    def __mul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)

        if self.shape != other.shape:
            raise ValueError(f"Mul requires same shape: {self.shape} vs {other.shape}")

        out_flat = [a * b for a, b in zip(self._flat, other._flat)]
        out = Tensor(out_flat, shape=self.shape, requires_grad=(self.requires_grad or other.requires_grad))

        def _backward(grad_out):
            grad_a = [grad_out._flat[i] * other._flat[i] for i in range(self.size)]
            grad_b = [grad_out._flat[i] * self._flat[i] for i in range(self.size)]
            return [Tensor(grad_a, shape=self.shape), Tensor(grad_b, shape=other.shape)]

        if out.requires_grad:
            out._parents = [self, other]
            out._backward = _backward

        return out

    # ---------------- Matmul ----------------
    def matmul(self, other: "Tensor"):
        from .operations import matmul
        return matmul(self, other)


    # ---------------- Factory ----------------
    @staticmethod
    def zeros(*shape, requires_grad=False):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        else:
            shape = tuple(shape)

        total = 1
        for d in shape:
            total *= d
        return Tensor([0.0] * total, shape=shape, requires_grad=requires_grad)

    @staticmethod
    def random_normal(*shape, mean=0.0, std=1.0, requires_grad=False):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        else:
            shape = tuple(shape)

        total = 1
        for d in shape:
            total *= d

        flat = []
        for _ in range(total):
            u1 = random.random()
            u2 = random.random()
            z0 = math.sqrt(-2.0 * math.log(u1 + 1e-12)) * math.cos(2.0 * math.pi * u2)
            flat.append(mean + std * z0)

        return Tensor(flat, shape=shape, requires_grad=requires_grad)
