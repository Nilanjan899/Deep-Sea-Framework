#ifndef TENSOR_H
#define TENSOR_H

#include <stdbool.h>
#include <stdlib.h>

typedef struct {
    int ndim;
    int shape[4];
    int size;       // Total flat elements
    
    float *data;    // Flat array for BLAS
    float **matrix; // 2D view (only valid if tensor can be viewed as 2D)
    
    // Autograd & Optimization States
    bool requires_grad;
    float *grad;    // Gradient array (same size as data)
    float *m;       // Adam momentum state
    float *v;       // Adam velocity state
} Tensor;

// Core functions
Tensor* tensor_create(int ndim, int* shape, bool requires_grad);
void tensor_free(Tensor* t);
void tensor_fill(Tensor* t, float val);
void tensor_randomize(Tensor* t);

// Shape manipulations
void tensor_reshape(Tensor* t, int ndim, int* new_shape);
Tensor* tensor_transpose(Tensor* t); // Transposes last two dimensions

// Helper to easily create 2D tensors
Tensor* tensor_create_2d(int rows, int cols, bool requires_grad);

#endif