#include "operations.h"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <algorithm>

static inline int idx4(int b, int c, int h, int w, int C, int H, int W) {
    return ((b * C + c) * H + h) * W + w;
}

// ---------------- MATMUL ----------------
std::vector<float> matmul_flat(
    const std::vector<float>& A, const std::vector<int>& Ashape,
    const std::vector<float>& B, const std::vector<int>& Bshape,
    std::vector<int>& out_shape
) {
    if (Ashape.size() != 2 || Bshape.size() != 2)
        throw std::invalid_argument("matmul_flat expects 2D matrices");

    int M = Ashape[0];
    int K = Ashape[1];
    int K2 = Bshape[0];
    int N = Bshape[1];

    if (K != K2)
        throw std::invalid_argument("matmul_flat shape mismatch");

    out_shape = {M, N};
    std::vector<float> out(M * N, 0.0f);

    // naive but fast enough in C++
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            out[i * N + j] = sum;
        }
    }

    return out;
}

// ---------------- CONV2D FORWARD ----------------
std::vector<float> conv2d_forward_flat(
    const std::vector<float>& input, const std::vector<int>& input_shape,
    const std::vector<float>& weight, const std::vector<int>& weight_shape,
    const std::vector<float>& bias, const std::vector<int>& bias_shape,
    int stride, int padding,
    std::vector<int>& out_shape
) {
    if (input_shape.size() != 4)
        throw std::invalid_argument("conv2d expects input shape [B,C,H,W]");
    if (weight_shape.size() != 4)
        throw std::invalid_argument("conv2d expects weight shape [Cout,Cin,Kh,Kw]");
    if (bias_shape.size() != 1)
        throw std::invalid_argument("conv2d expects bias shape [Cout]");

    int B = input_shape[0];
    int Cin = input_shape[1];
    int Hin = input_shape[2];
    int Win = input_shape[3];

    int Cout = weight_shape[0];
    int Kh = weight_shape[2];
    int Kw = weight_shape[3];

    int Hout = (Hin + 2 * padding - Kh) / stride + 1;
    int Wout = (Win + 2 * padding - Kw) / stride + 1;

    out_shape = {B, Cout, Hout, Wout};
    std::vector<float> out(B * Cout * Hout * Wout, 0.0f);

    for (int b = 0; b < B; b++) {
        for (int co = 0; co < Cout; co++) {
            for (int ho = 0; ho < Hout; ho++) {
                for (int wo = 0; wo < Wout; wo++) {

                    float sum = bias[co];

                    for (int ci = 0; ci < Cin; ci++) {
                        for (int kh = 0; kh < Kh; kh++) {
                            for (int kw = 0; kw < Kw; kw++) {

                                int ih = ho * stride + kh - padding;
                                int iw = wo * stride + kw - padding;

                                if (ih >= 0 && ih < Hin && iw >= 0 && iw < Win) {
                                    int in_idx = idx4(b, ci, ih, iw, Cin, Hin, Win);
                                    int w_idx = ((co * Cin + ci) * Kh + kh) * Kw + kw;

                                    sum += input[in_idx] * weight[w_idx];
                                }
                            }
                        }
                    }

                    int out_idx = idx4(b, co, ho, wo, Cout, Hout, Wout);
                    out[out_idx] = sum;
                }
            }
        }
    }

    return out;
}

// ---------------- CONV2D BACKWARD ----------------
void conv2d_backward_flat(
    const std::vector<float>& input, const std::vector<int>& input_shape,
    const std::vector<float>& weight, const std::vector<int>& weight_shape,
    const std::vector<float>& grad_out, const std::vector<int>& grad_out_shape,
    int stride, int padding,
    std::vector<float>& grad_input,
    std::vector<float>& grad_weight,
    std::vector<float>& grad_bias
) {
    int B = input_shape[0];
    int Cin = input_shape[1];
    int Hin = input_shape[2];
    int Win = input_shape[3];

    int Cout = weight_shape[0];
    int Kh = weight_shape[2];
    int Kw = weight_shape[3];

    int Hout = grad_out_shape[2];
    int Wout = grad_out_shape[3];

    grad_input.assign(input.size(), 0.0f);
    grad_weight.assign(weight.size(), 0.0f);
    grad_bias.assign(Cout, 0.0f);

    // bias grad
    for (int b = 0; b < B; b++) {
        for (int co = 0; co < Cout; co++) {
            for (int ho = 0; ho < Hout; ho++) {
                for (int wo = 0; wo < Wout; wo++) {
                    int go_idx = idx4(b, co, ho, wo, Cout, Hout, Wout);
                    grad_bias[co] += grad_out[go_idx];
                }
            }
        }
    }

    // weight grad + input grad
    for (int b = 0; b < B; b++) {
        for (int co = 0; co < Cout; co++) {
            for (int ho = 0; ho < Hout; ho++) {
                for (int wo = 0; wo < Wout; wo++) {

                    int go_idx = idx4(b, co, ho, wo, Cout, Hout, Wout);
                    float go = grad_out[go_idx];

                    for (int ci = 0; ci < Cin; ci++) {
                        for (int kh = 0; kh < Kh; kh++) {
                            for (int kw = 0; kw < Kw; kw++) {

                                int ih = ho * stride + kh - padding;
                                int iw = wo * stride + kw - padding;

                                if (ih >= 0 && ih < Hin && iw >= 0 && iw < Win) {
                                    int in_idx = idx4(b, ci, ih, iw, Cin, Hin, Win);
                                    int w_idx = ((co * Cin + ci) * Kh + kh) * Kw + kw;

                                    grad_weight[w_idx] += input[in_idx] * go;
                                    grad_input[in_idx] += weight[w_idx] * go;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------- MAXPOOL FORWARD ----------------
std::vector<float> maxpool2d_forward_flat(
    const std::vector<float>& input, const std::vector<int>& input_shape,
    int kernel_size, int stride,
    std::vector<int>& out_shape,
    std::vector<int>& mask
) {
    if (input_shape.size() != 4)
        throw std::invalid_argument("maxpool expects input shape [B,C,H,W]");

    int B = input_shape[0];
    int C = input_shape[1];
    int H = input_shape[2];
    int W = input_shape[3];

    int Hout = (H - kernel_size) / stride + 1;
    int Wout = (W - kernel_size) / stride + 1;

    out_shape = {B, C, Hout, Wout};

    std::vector<float> out(B * C * Hout * Wout, 0.0f);
    mask.assign(out.size(), -1);

    int out_i = 0;

    for (int b = 0; b < B; b++) {
        for (int c = 0; c < C; c++) {
            for (int ho = 0; ho < Hout; ho++) {
                for (int wo = 0; wo < Wout; wo++) {

                    float best_val = -std::numeric_limits<float>::infinity();
                    int best_idx = -1;

                    for (int kh = 0; kh < kernel_size; kh++) {
                        for (int kw = 0; kw < kernel_size; kw++) {
                            int ih = ho * stride + kh;
                            int iw = wo * stride + kw;

                            int in_idx = idx4(b, c, ih, iw, C, H, W);
                            float v = input[in_idx];

                            if (v > best_val) {
                                best_val = v;
                                best_idx = in_idx;
                            }
                        }
                    }

                    out[out_i] = best_val;
                    mask[out_i] = best_idx;
                    out_i++;
                }
            }
        }
    }

    return out;
}

// ---------------- MAXPOOL BACKWARD ----------------
std::vector<float> maxpool2d_backward_flat(
    const std::vector<float>& grad_out, const std::vector<int>& grad_out_shape,
    const std::vector<int>& mask,
    const std::vector<int>& input_shape
) {
    int total_in = input_shape[0] * input_shape[1] * input_shape[2] * input_shape[3];
    std::vector<float> grad_in(total_in, 0.0f);

    for (int i = 0; i < (int)grad_out.size(); i++) {
        int in_idx = mask[i];
        grad_in[in_idx] += grad_out[i];
    }

    return grad_in;
}
