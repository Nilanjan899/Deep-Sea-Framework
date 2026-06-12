#ifndef OPTIM_H
#define OPTIM_H
#include "model.h"

typedef struct {
    float lr;
    float beta1;
    float beta2;
    float epsilon;
    int t; // Timestep
} Optimizer;

Optimizer* optim_sgd_create(float lr);
Optimizer* optim_adam_create(float lr);

void optim_step(Optimizer* opt, Model* m);
void optim_zero_grad(Model* m);
void optim_free(Optimizer* opt);

#endif