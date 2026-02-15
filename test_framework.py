# test_framework.py
#!/usr/bin/env python3
"""Test the framework with C++ backend"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from framework import Tensor, Conv2d, Linear, ReLU, MaxPool2d
from framework.operations import conv2d, max_pool2d, relu

def test_tensor():
    """Test Tensor class"""
    print("Testing Tensor class...")
    
    # Create tensors
    t1 = Tensor.zeros(2, 3, 4)
    t2 = Tensor.ones(2, 3, 4)
    
    print(f"t1 shape: {t1.shape}")
    print(f"t2 shape: {t2.shape}")
    
    # Test addition
    t3 = t1 + t2
    print(f"t1 + t2 shape: {t3.shape}")
    
    # Test random normal
    t4 = Tensor.random_normal(3, 4, requires_grad=True)
    print(f"Random tensor shape: {t4.shape}, requires_grad: {t4.requires_grad}")
    
    return True

def test_convolution():
    """Test convolution with C++ backend"""
    print("\nTesting convolution...")
    
    # Create test tensors
    input_tensor = Tensor.random_normal(1, 3, 32, 32)  # [batch, channels, height, width]
    weight = Tensor.random_normal(16, 3, 3, 3)         # [out_channels, in_channels, kernel_h, kernel_w]
    bias = Tensor.zeros(16)
    
    print(f"Input shape: {input_tensor.shape}")
    print(f"Weight shape: {weight.shape}")
    print(f"Bias shape: {bias.shape}")
    
    # Perform convolution
    output = conv2d(input_tensor, weight, bias, stride=1, padding=1)
    print(f"Output shape: {output.shape}")
    
    return True

def test_cnn_layer():
    """Test CNN layer"""
    print("\nTesting CNN layer...")
    
    # Create input
    input_tensor = Tensor.random_normal(4, 3, 32, 32)  # 4 images
    
    # Create layers
    conv = Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
    relu_layer = ReLU()
    pool = MaxPool2d(kernel_size=2, stride=2)
    
    # Forward pass
    x = conv(input_tensor)
    print(f"After conv: {x.shape}")
    
    x = relu_layer(x)
    print(f"After relu: {x.shape}")
    
    x = pool(x)
    print(f"After pool: {x.shape}")
    
    return True

def test_linear_layer():
    """Test linear layer"""
    print("\nTesting Linear layer...")
    
    # Create input
    input_tensor = Tensor.random_normal(4, 128)  # [batch, features]
    
    # Create linear layer
    linear = Linear(in_features=128, out_features=10)
    
    # Forward pass
    output = linear(input_tensor)
    print(f"Input shape: {input_tensor.shape}")
    print(f"Output shape: {output.shape}")
    
    # Test parameters
    params = list(linear.parameters())
    print(f"Number of parameters: {len(params)}")
    for i, param in enumerate(params):
        print(f"Parameter {i} shape: {param.shape}")
    
    return True

def main():
    """Run all tests"""
    print("=" * 60)
    print("Testing Custom DL Framework with C++ Backend")
    print("=" * 60)
    
    tests = [
        ("Tensor", test_tensor),
        ("Convolution", test_convolution),
        ("CNN Layer", test_cnn_layer),
        ("Linear Layer", test_linear_layer),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                print(f"✅ {test_name}: PASSED")
                passed += 1
            else:
                print(f"❌ {test_name}: FAILED")
        except Exception as e:
            print(f"❌ {test_name}: ERROR - {e}")
    
    print("=" * 60)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("✅ All tests passed! Framework is ready.")
        return 0
    else:
        print("⚠️  Some tests failed.")
        return 1

if __name__ == "__main__":
    sys.exit(main())