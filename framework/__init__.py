# framework/__init__.py
"""
Custom Deep Learning Framework with C++ Backend
"""

from .tensor import Tensor, CPP_AVAILABLE
from .operations import conv2d, max_pool2d, relu, flatten
from .layers import Module, Conv2d, Linear, ReLU, MaxPool2d, Flatten
from .loss import CrossEntropyLoss
from .optimiser import SGD

# Version
__version__ = "1.0.0"
CPP_AVAILABLE = True
# Check if C++ backend is available
try:
    from .tensor import CPP_AVAILABLE
    if CPP_AVAILABLE:
        print(f"✅ Deep Learning Framework v{__version__} with C++ backend")
    else:
        print(f"⚠️  Deep Learning Framework v{__version__} (Python only)")
except:
    print(f"Deep Learning Framework v{__version__}")

# Export public API
__all__ = [
    "Tensor",
    "CPP_AVAILABLE",
    "conv2d",
    "max_pool2d",
    "relu",
    "flatten",
    "Module",
    "Conv2d",
    "Linear",
    "ReLU",
    "MaxPool2d",
    "Flatten",
    "CrossEntropyLoss",
    "SGD",
]