#ifndef OPERATIONS_H
#define OPERATIONS_H

#include <vector>

// ---------------- MATMUL ----------------
std::vector<float> matmul_flat(
    const std::vector<float>& A, const std::vector<int>& Ashape,
    const std::vector<float>& B, const std::vector<int>& Bshape,
    std::vector<int>& out_shape
);

// ---------------- CONV2D FORWARD ----------------
std::vector<float> conv2d_forward_flat(
    const std::vector<float>& input, const std::vector<int>& input_shape,
    const std::vector<float>& weight, const std::vector<int>& weight_shape,
    const std::vector<float>& bias, const std::vector<int>& bias_shape,
    int stride, int padding,
    std::vector<int>& out_shape
);

// ---------------- CONV2D BACKWARD ----------------
void conv2d_backward_flat(
    const std::vector<float>& input, const std::vector<int>& input_shape,
    const std::vector<float>& weight, const std::vector<int>& weight_shape,
    const std::vector<float>& grad_out, const std::vector<int>& grad_out_shape,
    int stride, int padding,
    std::vector<float>& grad_input,
    std::vector<float>& grad_weight,
    std::vector<float>& grad_bias
);

// ---------------- MAXPOOL FORWARD ----------------
std::vector<float> maxpool2d_forward_flat(
    const std::vector<float>& input, const std::vector<int>& input_shape,
    int kernel_size, int stride,
    std::vector<int>& out_shape,
    std::vector<int>& mask
);

// ---------------- MAXPOOL BACKWARD ----------------
std::vector<float> maxpool2d_backward_flat(
    const std::vector<float>& grad_out, const std::vector<int>& grad_out_shape,
    const std::vector<int>& mask,
    const std::vector<int>& input_shape
);

#endif
