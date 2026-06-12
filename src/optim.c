#include "optim.h"
#include <math.h>

Optimizer* optim_adam_create(float lr) {
    Optimizer* opt = (Optimizer*)calloc(1, sizeof(Optimizer));
    opt->lr = lr; opt->beta1 = 0.9f; opt->beta2 = 0.999f; opt->epsilon = 1e-8f; opt->t = 0;
    return opt;
}

void update_tensor_adam(Tensor* p, Optimizer* opt) {
    if(!p || !p->requires_grad) return;
    for(int i=0; i<p->size; i++) {
        p->m[i] = opt->beta1 * p->m[i] + (1.0f - opt->beta1) * p->grad[i];
        p->v[i] = opt->beta2 * p->v[i] + (1.0f - opt->beta2) * (p->grad[i] * p->grad[i]);
        
        float m_hat = p->m[i] / (1.0f - powf(opt->beta1, opt->t));
        float v_hat = p->v[i] / (1.0f - powf(opt->beta2, opt->t));
        
        p->data[i] -= opt->lr * m_hat / (sqrtf(v_hat) + opt->epsilon);
        p->grad[i] = 0; 
    }
}

void optim_step(Optimizer* opt, Model* m) {
    opt->t++;
    for(int i=0; i < m->layer_count; i++) {
        if(m->layers[i]->type == LAYER_DENSE) {
            DenseContext* ctx = (DenseContext*)m->layers[i]->context;
            update_tensor_adam(ctx->weights, opt);
            update_tensor_adam(ctx->bias, opt);
        } 
        else if(m->layers[i]->type == LAYER_CONV2D) {
            Conv2DContext* ctx = (Conv2DContext*)m->layers[i]->context;
            update_tensor_adam(ctx->weights, opt);
            update_tensor_adam(ctx->bias, opt);
        } 
        else if(m->layers[i]->type == LAYER_NORM) {
            NormContext* ctx = (NormContext*)m->layers[i]->context;
            if (ctx && ctx->gamma && ctx->beta) {
                update_tensor_adam(ctx->gamma, opt);
                update_tensor_adam(ctx->beta, opt);
            }
        }
    }
}