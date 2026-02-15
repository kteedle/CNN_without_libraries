#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "operations.h"

namespace py = pybind11;

PYBIND11_MODULE(cpp_backend, m) {
    m.doc() = "High performance flat-array C++ backend";

    // ---------------- MATMUL ----------------
    m.def("matmul_flat",
        [](const std::vector<float>& A, const std::vector<int>& Ashape,
           const std::vector<float>& B, const std::vector<int>& Bshape) {
            std::vector<int> out_shape;
            std::vector<float> out = matmul_flat(A, Ashape, B, Bshape, out_shape);
            return py::make_tuple(out, out_shape);
        }
    );

    // ---------------- CONV2D FORWARD ----------------
    m.def("conv2d_forward_flat",
        [](const std::vector<float>& input, const std::vector<int>& input_shape,
           const std::vector<float>& weight, const std::vector<int>& weight_shape,
           const std::vector<float>& bias, const std::vector<int>& bias_shape,
           int stride, int padding) {

            std::vector<int> out_shape;
            std::vector<float> out = conv2d_forward_flat(
                input, input_shape,
                weight, weight_shape,
                bias, bias_shape,
                stride, padding,
                out_shape
            );

            return py::make_tuple(out, out_shape);
        }
    );

    // ---------------- CONV2D BACKWARD ----------------
    m.def("conv2d_backward_flat",
        [](const std::vector<float>& input, const std::vector<int>& input_shape,
           const std::vector<float>& weight, const std::vector<int>& weight_shape,
           const std::vector<float>& grad_out, const std::vector<int>& grad_out_shape,
           int stride, int padding) {

            std::vector<float> grad_input;
            std::vector<float> grad_weight;
            std::vector<float> grad_bias;

            conv2d_backward_flat(
                input, input_shape,
                weight, weight_shape,
                grad_out, grad_out_shape,
                stride, padding,
                grad_input,
                grad_weight,
                grad_bias
            );

            return py::make_tuple(grad_input, grad_weight, grad_bias);
        }
    );

    // ---------------- MAXPOOL FORWARD ----------------
    m.def("maxpool2d_forward_flat",
        [](const std::vector<float>& input, const std::vector<int>& input_shape,
           int kernel_size, int stride) {

            std::vector<int> out_shape;
            std::vector<int> mask;

            std::vector<float> out = maxpool2d_forward_flat(
                input, input_shape,
                kernel_size, stride,
                out_shape,
                mask
            );

            return py::make_tuple(out, out_shape, mask);
        }
    );

    // ---------------- MAXPOOL BACKWARD ----------------
    m.def("maxpool2d_backward_flat",
        [](const std::vector<float>& grad_out, const std::vector<int>& grad_out_shape,
           const std::vector<int>& mask,
           const std::vector<int>& input_shape) {

            std::vector<float> grad_in = maxpool2d_backward_flat(
                grad_out, grad_out_shape,
                mask,
                input_shape
            );

            return grad_in;
        }
    );
}
