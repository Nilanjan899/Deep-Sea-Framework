#include "model.h"

Model* model_create() {
    Model* m = (Model*)calloc(1, sizeof(Model));
    m->layer_count = 0;
    return m;
}

void model_add(Model* m, Layer* l) {
    m->layers[m->layer_count++] = l;
}

Tensor* model_forward(Model* m, Tensor* input) {
    Tensor* current = input;
    for(int i=0; i < m->layer_count; i++) {
        Tensor* next = m->layers[i]->forward(m->layers[i], current);
        // In a full framework, we free intermediates here IF they aren't cached
        current = next;
    }
    return current;
}

void model_backward(Model* m, Tensor* grad_output) {
    Tensor* current_grad = grad_output;
    for(int i = m->layer_count - 1; i >= 0; i--) {
        Tensor* next_grad = m->layers[i]->backward(m->layers[i], current_grad);
        if(i != m->layer_count - 1) tensor_free(current_grad);
        current_grad = next_grad;
    }
    tensor_free(current_grad);
}