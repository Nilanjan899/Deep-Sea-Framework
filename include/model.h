#ifndef MODEL_H
#define MODEL_H
#include "layers.h"

#define MAX_LAYERS 100

typedef struct {
    Layer* layers[MAX_LAYERS];
    int layer_count;
} Model;

Model* model_create();
void model_add(Model* m, Layer* l);
Tensor* model_forward(Model* m, Tensor* input);
void model_backward(Model* m, Tensor* grad_output);
void model_free(Model* m);

#endif