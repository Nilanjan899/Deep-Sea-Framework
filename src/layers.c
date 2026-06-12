#include "layers.h"
#include "ops.h"
#include <math.h>
#include <string.h>
#include <cblas.h>

// --- He (Kaiming) Initialization Helper ---
static void init_he(Tensor* t, int fan_in) {
    float limit = sqrtf(2.0f / fan_in);
    for(int i = 0; i < t->size; i++) {
        t->data[i] = ((float)rand() / RAND_MAX) * (2.0f * limit) - limit;
    }
}

// ==========================================================
// IM2COL CORE ALGORITHMS (The Matrix Transformation Engines)
// ==========================================================
void im2col_cpu(const float* data_im, int channels, int height, int width,
                int ksize, int stride, int pad, float* data_col) {
    int height_col = (height + 2 * pad - ksize) / stride + 1;
    int width_col = (width + 2 * pad - ksize) / stride + 1;
    int channels_col = channels * ksize * ksize;

    for (int c = 0; c < channels_col; ++c) {
        int w_offset = c % ksize;
        int h_offset = (c / ksize) % ksize;
        int c_im = c / ksize / ksize;

        for (int h = 0; h < height_col; ++h) {
            for (int w = 0; w < width_col; ++w) {
                int h_pad = h * stride - pad + h_offset;
                int w_pad = w * stride - pad + w_offset;

                if (h_pad >= 0 && h_pad < height && w_pad >= 0 && w_pad < width) {
                    data_col[(c * height_col + h) * width_col + w] =
                        data_im[(c_im * height + h_pad) * width + w_pad];
                } else {
                    data_col[(c * height_col + h) * width_col + w] = 0.0f;
                }
            }
        }
    }
}

void col2im_cpu(const float* data_col, int channels, int height, int width,
                int ksize, int stride, int pad, float* data_im) {
    int height_col = (height + 2 * pad - ksize) / stride + 1;
    int width_col = (width + 2 * pad - ksize) / stride + 1;
    int channels_col = channels * ksize * ksize;

    for (int c = 0; c < channels_col; ++c) {
        int w_offset = c % ksize;
        int h_offset = (c / ksize) % ksize;
        int c_im = c / ksize / ksize;

        for (int h = 0; h < height_col; ++h) {
            for (int w = 0; w < width_col; ++w) {
                int h_pad = h * stride - pad + h_offset;
                int w_pad = w * stride - pad + w_offset;

                if (h_pad >= 0 && h_pad < height && w_pad >= 0 && w_pad < width) {
                    data_im[(c_im * height + h_pad) * width + w_pad] +=
                        data_col[(c * height_col + h) * width_col + w];
                }
            }
        }
    }
}

// --- Dense Layer ---
Tensor* dense_fwd(Layer* self, Tensor* input) {
    DenseContext* ctx = (DenseContext*)self->context;
    ctx->input_cache = input;
    
    Tensor* out = matmul(input, ctx->weights);
    for(int i = 0; i < out->shape[0]; i++) {
        for(int j = 0; j < out->shape[1]; j++) {
            out->matrix[i][j] += ctx->bias->data[j];
        }
    }
    return out;
}

Tensor* dense_bwd(Layer* self, Tensor* grad_output) {
    DenseContext* ctx = (DenseContext*)self->context;
    Tensor* input = ctx->input_cache;

    Tensor* W_T = tensor_transpose(ctx->weights);
    Tensor* grad_input = matmul(grad_output, W_T);
    tensor_free(W_T);

    Tensor* in_T = tensor_transpose(input);
    Tensor* grad_W = matmul(in_T, grad_output);
    tensor_free(in_T);

    for(int i = 0; i < ctx->weights->size; i++) ctx->weights->grad[i] += grad_W->data[i];
    for(int i = 0; i < grad_output->shape[0]; i++) {
        for(int j = 0; j < grad_output->shape[1]; j++) {
            ctx->bias->grad[j] += grad_output->matrix[i][j];
        }
    }
    
    tensor_free(grad_W);
    return grad_input;
}

Layer* layer_dense_create(int in_f, int out_f) {
    Layer* l = (Layer*)calloc(1, sizeof(Layer));
    l->type = LAYER_DENSE;
    DenseContext* ctx = (DenseContext*)calloc(1, sizeof(DenseContext));
    ctx->weights = tensor_create_2d(in_f, out_f, true);
    ctx->bias = tensor_create_2d(1, out_f, true);
    init_he(ctx->weights, in_f);
    
    l->context = ctx;
    l->forward = dense_fwd; l->backward = dense_bwd;
    return l;
}

// --- ReLU Layer ---
Tensor* relu_fwd(Layer* self, Tensor* input) {
    ReluContext* ctx = (ReluContext*)self->context;
    ctx->input_cache = input;
    Tensor* out = tensor_create(input->ndim, input->shape, input->requires_grad);
    for(int i = 0; i < input->size; i++) out->data[i] = input->data[i] > 0 ? input->data[i] : 0.0f;
    return out;
}

Tensor* relu_bwd(Layer* self, Tensor* grad_output) {
    ReluContext* ctx = (ReluContext*)self->context;
    Tensor* in = ctx->input_cache;
    Tensor* grad_input = tensor_create(in->ndim, in->shape, true);
    for(int i = 0; i < in->size; i++) {
        grad_input->data[i] = in->data[i] > 0 ? grad_output->data[i] : 0.0f;
    }
    return grad_input;
}

Layer* layer_relu_create() {
    Layer* l = (Layer*)calloc(1, sizeof(Layer));
    l->type = LAYER_RELU;
    l->context = calloc(1, sizeof(ReluContext));
    l->forward = relu_fwd; l->backward = relu_bwd;
    return l;
}

// --- Conv2D Layer (OpenBLAS im2col Accelerated) ---
Tensor* conv2d_fwd(Layer* self, Tensor* input) {
    Conv2DContext* ctx = (Conv2DContext*)self->context;
    ctx->input_cache = input;
    
    int batch = input->shape[0];
    int in_c = input->shape[1];
    int in_h = input->shape[2];
    int in_w = input->shape[3];
    
    int out_c = ctx->weights->shape[0];
    int k_size = ctx->weights->shape[2];
    
    int out_h = (in_h - k_size + 2 * ctx->padding) / ctx->stride + 1;
    int out_w = (in_w - k_size + 2 * ctx->padding) / ctx->stride + 1;
    int out_shape[4] = {batch, out_c, out_h, out_w};
    
    Tensor* out = tensor_create(4, out_shape, input->requires_grad);

    int k_dim = in_c * k_size * k_size;
    int n_dim = out_h * out_w;
    
    // Allocate temporary column buffer for the matrix transform
    float* col_buffer = (float*)malloc(k_dim * n_dim * sizeof(float));

    for (int b = 0; b < batch; b++) {
        // 1. Unroll image to columns
        im2col_cpu(input->data + b * in_c * in_h * in_w, in_c, in_h, in_w, k_size, ctx->stride, ctx->padding, col_buffer);
        
        // 2. Perform lightning-fast BLAS matrix multiplication: Output = Weights * Col
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    out_c, n_dim, k_dim,
                    1.0f, ctx->weights->data, k_dim,
                    col_buffer, n_dim,
                    0.0f, out->data + b * out_c * n_dim, n_dim);
        
        // 3. Add Bias
        for (int oc = 0; oc < out_c; oc++) {
            float b_val = ctx->bias->data[oc];
            int offset = b * out_c * n_dim + oc * n_dim;
            for(int i = 0; i < n_dim; i++) {
                out->data[offset + i] += b_val;
            }
        }
    }
    
    free(col_buffer);
    return out;
}

Tensor* conv2d_bwd(Layer* self, Tensor* grad_output) {
    Conv2DContext* ctx = (Conv2DContext*)self->context;
    Tensor* input = ctx->input_cache;
    
    int batch = input->shape[0];
    int in_c = input->shape[1];
    int in_h = input->shape[2];
    int in_w = input->shape[3];
    
    int out_c = ctx->weights->shape[0];
    int k_size = ctx->weights->shape[2];
    int out_h = grad_output->shape[2];
    int out_w = grad_output->shape[3];
    
    Tensor* grad_input = tensor_create(input->ndim, input->shape, true);
    
    int k_dim = in_c * k_size * k_size;
    int n_dim = out_h * out_w;
    
    float* col_buffer = (float*)malloc(k_dim * n_dim * sizeof(float));
    float* grad_col_buffer = (float*)malloc(k_dim * n_dim * sizeof(float));

    for (int b = 0; b < batch; b++) {
        // Calculate Weight Gradients: grad_W += grad_output * col^T
        im2col_cpu(input->data + b * in_c * in_h * in_w, in_c, in_h, in_w, k_size, ctx->stride, ctx->padding, col_buffer);
        
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    out_c, k_dim, n_dim,
                    1.0f, grad_output->data + b * out_c * n_dim, n_dim,
                    col_buffer, n_dim,
                    1.0f, ctx->weights->grad, k_dim); // beta=1.0 accumulates gradients

        // Calculate Input Gradients: grad_col = W^T * grad_output
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    k_dim, n_dim, out_c,
                    1.0f, ctx->weights->data, k_dim,
                    grad_output->data + b * out_c * n_dim, n_dim,
                    0.0f, grad_col_buffer, n_dim);
        
        // Fold columns back into the image spatial dimensions
        col2im_cpu(grad_col_buffer, in_c, in_h, in_w, k_size, ctx->stride, ctx->padding, grad_input->data + b * in_c * in_h * in_w);
        
        // Calculate Bias Gradients
        for (int oc = 0; oc < out_c; oc++) {
            float b_sum = 0.0f;
            int offset = b * out_c * n_dim + oc * n_dim;
            for(int i = 0; i < n_dim; i++) {
                b_sum += grad_output->data[offset + i];
            }
            ctx->bias->grad[oc] += b_sum;
        }
    }
    
    free(col_buffer);
    free(grad_col_buffer);
    return grad_input;
}

Layer* layer_conv2d_create(int in_c, int out_c, int k, int s, int p) {
    Layer* l = (Layer*)calloc(1, sizeof(Layer));
    l->type = LAYER_CONV2D;
    Conv2DContext* ctx = (Conv2DContext*)calloc(1, sizeof(Conv2DContext));
    int w_shape[4] = {out_c, in_c, k, k};
    ctx->weights = tensor_create(4, w_shape, true);
    ctx->bias = tensor_create_2d(1, out_c, true);
    ctx->stride = s;
    ctx->padding = p;
    
    int fan_in = in_c * k * k;
    init_he(ctx->weights, fan_in); 
    
    l->context = ctx; 
    l->forward = conv2d_fwd; 
    l->backward = conv2d_bwd;
    return l;
}

// --- Normalization ---
Tensor* norm_fwd(Layer* self, Tensor* input) {
    NormContext* ctx = (NormContext*)self->context;
    ctx->input_cache = input;
    Tensor* out = tensor_create(input->ndim, input->shape, input->requires_grad);
    for(int i = 0; i < input->size; i++) {
        out->data[i] = input->data[i] * ctx->gamma->data[0] + ctx->beta->data[0];
    }
    return out;
}

Tensor* norm_bwd(Layer* self, Tensor* grad_output) {
    NormContext* ctx = (NormContext*)self->context;
    Tensor* input = ctx->input_cache;
    Tensor* grad_input = tensor_create(input->ndim, input->shape, true);
    for(int i = 0; i < grad_output->size; i++) {
        ctx->gamma->grad[0] += grad_output->data[i] * input->data[i];
        ctx->beta->grad[0] += grad_output->data[i];
        grad_input->data[i] = grad_output->data[i] * ctx->gamma->data[0];
    }
    return grad_input;
}

Layer* layer_norm_create(int features) {
    Layer* l = (Layer*)calloc(1, sizeof(Layer));
    l->type = LAYER_NORM;
    NormContext* ctx = (NormContext*)calloc(1, sizeof(NormContext));
    ctx->gamma = tensor_create_2d(1, 1, true);
    ctx->beta = tensor_create_2d(1, 1, true);
    ctx->gamma->data[0] = 1.0f;
    ctx->beta->data[0] = 0.0f;
    
    l->context = ctx;
    l->forward = norm_fwd; 
    l->backward = norm_bwd;
    return l;
}