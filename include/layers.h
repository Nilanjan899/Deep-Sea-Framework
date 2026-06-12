#ifndef LAYERS_H
#define LAYERS_H
#include "tensor.h"

typedef enum { LAYER_DENSE, LAYER_CONV2D, LAYER_RELU, LAYER_NORM } LayerType;

// Base Layer structure
typedef struct Layer Layer;
struct Layer {
    LayerType type;
    void* context; // Points to DenseContext, Conv2DContext, etc.
    
    Tensor* (*forward)(Layer* self, Tensor* input);
    Tensor* (*backward)(Layer* self, Tensor* grad_output);
    void (*free_layer)(Layer* self);
};

// --- Specific Contexts ---
typedef struct {
    Tensor* weights;
    Tensor* bias;
    Tensor* input_cache; // Saved for backprop
} DenseContext;

typedef struct {
    Tensor* weights; // Shape: [out_c, in_c, kernel_h, kernel_w]
    Tensor* bias;    // Shape: [out_c]
    int stride;
    int padding;
    Tensor* input_cache;
} Conv2DContext;

typedef struct {
    Tensor* input_cache;
} ReluContext;

typedef struct {
    Tensor* gamma;
    Tensor* beta;
    Tensor* input_cache;
    Tensor* mean_cache;
    Tensor* var_cache;
} NormContext;

// Constructors
Layer* layer_dense_create(int in_features, int out_features);
Layer* layer_relu_create();
Layer* layer_conv2d_create(int in_c, int out_c, int k_size, int stride, int pad);
Layer* layer_norm_create(int features);

#endif