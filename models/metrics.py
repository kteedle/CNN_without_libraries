# models/metrics.py
from framework.layers import Conv2d, Linear, MaxPool2d
import math

def calculate_metrics(model, input_shape=(1, 3, 32, 32)):
    """Calculate parameters, MACs, and FLOPs"""
    
    total_params = 0
    total_macs = 0
    total_flops = 0
    
    # Simulate forward pass to calculate metrics
    current_shape = list(input_shape)
    
    for name, module in model._modules.items():
        if isinstance(module, Conv2d):
            # Parameters
            params = (module.out_channels * module.in_channels * 
                     module.kernel_size[0] * module.kernel_size[1] + 
                     module.out_channels)
            total_params += params
            
            # Output dimensions
            batch, channels, height, width = current_shape
            out_height = (height + 2*module.padding - module.kernel_size[0]) // module.stride + 1
            out_width = (width + 2*module.padding - module.kernel_size[1]) // module.stride + 1
            
            # MACs
            macs = (out_height * out_width * module.out_channels * 
                   module.in_channels * module.kernel_size[0] * module.kernel_size[1])
            total_macs += macs
            
            # FLOPs: 2*MACs + bias additions
            flops = 2 * macs + (out_height * out_width * module.out_channels)
            total_flops += flops
            
            # Update current shape
            current_shape = [batch, module.out_channels, out_height, out_width]
        
        elif isinstance(module, MaxPool2d):
            # No parameters for pooling
            batch, channels, height, width = current_shape
            out_height = (height - module.kernel_size) // module.stride + 1
            out_width = (width - module.kernel_size) // module.stride + 1
            
            # MACs/FLOPs for max pooling (comparisons)
            comparisons = out_height * out_width * channels * module.kernel_size * module.kernel_size
            total_macs += comparisons  # Each comparison counts as operation
            total_flops += comparisons
            
            current_shape = [batch, channels, out_height, out_width]
        
        elif isinstance(module, Linear):
            # Parameters
            params = module.in_features * module.out_features + module.out_features
            total_params += params
            
            # MACs
            macs = module.in_features * module.out_features
            total_macs += macs
            
            # FLOPs
            flops = 2 * macs + module.out_features  # multiplications + additions + bias
            total_flops += flops
            
            # Update shape
            current_shape = [current_shape[0], module.out_features]
    
    return {
        'total_params': total_params,
        'macs': total_macs,
        'flops': total_flops
    }