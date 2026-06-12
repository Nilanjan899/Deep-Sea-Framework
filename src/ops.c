#include "ops.h"
#include <cblas.h>

Tensor* tensor_add(Tensor* A, Tensor* B) {
    Tensor* C = tensor_create(A->ndim, A->shape, A->requires_grad);
    cblas_scopy(A->size, A->data, 1, C->data, 1);
    cblas_saxpy(A->size, 1.0f, B->data, 1, C->data, 1);
    return C;
}

Tensor* tensor_sub(Tensor* A, Tensor* B) {
    Tensor* C = tensor_create(A->ndim, A->shape, A->requires_grad);
    cblas_scopy(A->size, A->data, 1, C->data, 1);
    cblas_saxpy(A->size, -1.0f, B->data, 1, C->data, 1);
    return C;
}

Tensor* tensor_hadamard(Tensor* A, Tensor* B) {
    Tensor* C = tensor_create(A->ndim, A->shape, A->requires_grad);
    for(int i=0; i<A->size; i++) C->data[i] = A->data[i] * B->data[i];
    return C;
}

Tensor* tensor_scalar_mul(Tensor* A, float scalar) {
    Tensor* C = tensor_create(A->ndim, A->shape, A->requires_grad);
    cblas_scopy(A->size, A->data, 1, C->data, 1);
    cblas_sscal(C->size, scalar, C->data, 1);
    return C;
}

Tensor* matmul(Tensor* A, Tensor* B) {
    Tensor* C = tensor_create_2d(A->shape[0], B->shape[1], A->requires_grad || B->requires_grad);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                A->shape[0], B->shape[1], A->shape[1],
                1.0f, A->data, A->shape[1],
                B->data, B->shape[1],
                0.0f, C->data, C->shape[1]);
    return C;
}