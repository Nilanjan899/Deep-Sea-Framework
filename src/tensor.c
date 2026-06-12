#include "tensor.h"
#include <stdio.h>
#include <string.h>
#include <math.h>

Tensor* tensor_create(int ndim, int* shape, bool requires_grad) {
    Tensor* t = (Tensor*)calloc(1, sizeof(Tensor));
    t->ndim = ndim;
    t->size = 1;
    for(int i=0; i<ndim; i++) {
        t->shape[i] = shape[i];
        t->size *= shape[i];
    }
    
    t->data = (float*)calloc(t->size, sizeof(float));
    t->requires_grad = requires_grad;
    
    if (requires_grad) {
        t->grad = (float*)calloc(t->size, sizeof(float));
        t->m = (float*)calloc(t->size, sizeof(float));
        t->v = (float*)calloc(t->size, sizeof(float));
    }

    // Map 2D pointers if it's conceptually a 2D matrix
    if (ndim == 2 || (ndim == 4 && shape[0] == 1 && shape[1] == 1)) {
        int rows = ndim == 2 ? shape[0] : shape[2];
        int cols = ndim == 2 ? shape[1] : shape[3];
        t->matrix = (float**)malloc(rows * sizeof(float*));
        for (int i = 0; i < rows; i++) {
            t->matrix[i] = t->data + (i * cols);
        }
    } else {
        t->matrix = NULL;
    }
    
    return t;
}

Tensor* tensor_create_2d(int rows, int cols, bool requires_grad) {
    int shape[2] = {rows, cols};
    return tensor_create(2, shape, requires_grad);
}

void tensor_free(Tensor* t) {
    if(!t) return;
    if(t->data) free(t->data);
    if(t->matrix) free(t->matrix);
    if(t->requires_grad) {
        free(t->grad); free(t->m); free(t->v);
    }
    free(t);
}

void tensor_fill(Tensor* t, float val) {
    for(int i=0; i<t->size; i++) t->data[i] = val;
}

void tensor_randomize(Tensor* t) {
    for(int i=0; i<t->size; i++) {
        t->data[i] = ((float)rand() / RAND_MAX) * 0.1f - 0.05f;
    }
}

void tensor_reshape(Tensor* t, int ndim, int* new_shape) {
    t->ndim = ndim;
    for(int i=0; i<ndim; i++) t->shape[i] = new_shape[i];
    
    if (t->matrix) { free(t->matrix); t->matrix = NULL; }
    if (ndim == 2) {
        t->matrix = (float**)malloc(t->shape[0] * sizeof(float*));
        for (int i = 0; i < t->shape[0]; i++) {
            t->matrix[i] = t->data + (i * t->shape[1]);
        }
    }
}

Tensor* tensor_transpose(Tensor* t) {
    if (t->ndim != 2) return NULL; // Implement N-dim transpose as needed
    Tensor* out = tensor_create_2d(t->shape[1], t->shape[0], t->requires_grad);
    for(int i=0; i<t->shape[0]; i++) {
        for(int j=0; j<t->shape[1]; j++) {
            out->matrix[j][i] = t->matrix[i][j];
        }
    }
    return out;
}