# framework/layers.py
import math
from .tensor import Tensor
from .operations import conv2d, max_pool2d, relu, flatten


class Module:
    def __init__(self):
        self._parameters = {}
        self._modules = {}
        self.training = True

    def __setattr__(self, name, value):
        # Register modules
        if isinstance(value, Module):
            if not hasattr(self, "_modules"):
                super().__setattr__("_modules", {})
            self._modules[name] = value
            
        # Register parameters (Tensors with requires_grad=True)
        # We check for Tensor by type name or checking if it has requires_grad
        # Safe way is importing Tensor inside or checking type
        elif hasattr(value, "requires_grad") and value.requires_grad:
             if not hasattr(self, "_parameters"):
                super().__setattr__("_parameters", {})
             self._parameters[name] = value
                
        super().__setattr__(name, value)

    def forward(self, *args):
        raise NotImplementedError

    def __call__(self, *args):
        return self.forward(*args)

    def parameters(self):
        params = []
        for p in self._parameters.values():
            params.append(p)
        for m in self._modules.values():
            params.extend(m.parameters())
        return params

    def train(self, mode=True):
        self.training = mode
        for m in self._modules.values():
            m.train(mode)

    def eval(self):
        self.train(False)

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()


class Conv2d(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        Kh, Kw = kernel_size
        scale = math.sqrt(2.0 / (in_channels * Kh * Kw))

        self.weight = Tensor.random_normal(out_channels, in_channels, Kh, Kw, mean=0.0, std=scale, requires_grad=True)
        self.bias = Tensor.zeros(out_channels, requires_grad=True)

        self._parameters["weight"] = self.weight
        self._parameters["bias"] = self.bias

    def forward(self, x: Tensor):
        return conv2d(x, self.weight, self.bias, self.stride, self.padding)


class Linear(Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        scale = math.sqrt(2.0 / in_features)

        self.weight = Tensor.random_normal(out_features, in_features, mean=0.0, std=scale, requires_grad=True)
        self.bias = Tensor.zeros(out_features, requires_grad=True)

        self._parameters["weight"] = self.weight
        self._parameters["bias"] = self.bias

    def forward(self, x: Tensor):
        # x: [B, in_features]
        return x.matmul(self.weight.transpose()) + self.bias


class ReLU(Module):
    def forward(self, x: Tensor):
        return relu(x)


class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size

    def forward(self, x: Tensor):
        return max_pool2d(x, self.kernel_size, self.stride)


class Flatten(Module):
    def forward(self, x: Tensor):
        return flatten(x)
