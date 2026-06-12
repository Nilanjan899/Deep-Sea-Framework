#ifndef OPS_H
#define OPS_H
#include "tensor.h"

Tensor* tensor_add(Tensor* A, Tensor* B);
Tensor* tensor_sub(Tensor* A, Tensor* B);
Tensor* tensor_hadamard(Tensor* A, Tensor* B); // Element-wise multiplication
Tensor* tensor_scalar_mul(Tensor* A, float scalar);
Tensor* matmul(Tensor* A, Tensor* B);

#endif