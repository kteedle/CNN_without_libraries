#ifndef TENSOR_H
#define TENSOR_H

#include <vector>

struct TensorData {
    std::vector<float> data;
    std::vector<int> shape;
};

#endif
