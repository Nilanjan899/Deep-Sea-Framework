#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "include/glob.h"
#include "include/tensor.h"
#include "include/layers.h"
#include "include/model.h"
#include "include/optim.h"
#include "include/ops.h"

#define IMG_SIZE 224
#define CHANNELS 3
#define BATCH_SIZE 32

typedef struct {
    char* filepath;
    float label; 
} ImageRecord;

typedef struct {
    ImageRecord* records;
    int count;
} Dataset;

// --- Custom Flatten Layer ---
Tensor* flatten_fwd(Layer* self, Tensor* input) {
    self->context = input; 
    int shape[2] = {input->shape[0], input->shape[1] * input->shape[2] * input->shape[3]};
    Tensor* out = tensor_create(2, shape, input->requires_grad);
    memcpy(out->data, input->data, input->size * sizeof(float));
    return out;
}

Tensor* flatten_bwd(Layer* self, Tensor* grad_output) {
    Tensor* input = (Tensor*)self->context;
    Tensor* grad_input = tensor_create(input->ndim, input->shape, true);
    memcpy(grad_input->data, grad_output->data, grad_output->size * sizeof(float));
    return grad_input;
}

Layer* layer_flatten_create() {
    Layer* l = (Layer*)calloc(1, sizeof(Layer));
    l->type = (LayerType)4; 
    l->forward = flatten_fwd;
    l->backward = flatten_bwd;
    return l;
}

// --- Custom Sigmoid Layer ---
Tensor* sigmoid_layer_fwd(Layer* self, Tensor* input) {
    self->context = input;
    Tensor* out = tensor_create(input->ndim, input->shape, input->requires_grad);
    for(int i = 0; i < input->size; i++) {
        out->data[i] = 1.0f / (1.0f + expf(-input->data[i]));
    }
    return out;
}

Tensor* sigmoid_layer_bwd(Layer* self, Tensor* grad_output) {
    Tensor* input = (Tensor*)self->context;
    Tensor* grad_input = tensor_create(input->ndim, input->shape, true);
    for(int i = 0; i < input->size; i++) {
        float s = 1.0f / (1.0f + expf(-input->data[i]));
        grad_input->data[i] = grad_output->data[i] * s * (1.0f - s);
    }
    return grad_input;
}

Layer* layer_sigmoid_create() {
    Layer* l = (Layer*)calloc(1, sizeof(Layer));
    l->type = (LayerType)5; 
    l->forward = sigmoid_layer_fwd;
    l->backward = sigmoid_layer_bwd;
    return l;
}

typedef struct {
    Tensor* outputs[MAX_LAYERS];
} ForwardCache;

Tensor* model_forward_leak_free(Model* m, Tensor* input, ForwardCache* cache) {
    Tensor* current = input;
    for(int i = 0; i < m->layer_count; i++) {
        current = m->layers[i]->forward(m->layers[i], current);
        cache->outputs[i] = current; 
    }
    return current;
}

void shuffle_dataset(Dataset* ds) {
    for (int i = ds->count - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        ImageRecord temp = ds->records[i];
        ds->records[i] = ds->records[j];
        ds->records[j] = temp;
    }
}

void load_batch(Dataset* ds, int start_idx, int batch_size, Tensor** X_out, Tensor** Y_out) {
    int actual_batch = (start_idx + batch_size > ds->count) ? (ds->count - start_idx) : batch_size;
    
    int shape_x[4] = {actual_batch, CHANNELS, IMG_SIZE, IMG_SIZE};
    *X_out = tensor_create(4, shape_x, false);
    *Y_out = tensor_create_2d(actual_batch, 1, false);

    for (int b = 0; b < actual_batch; b++) {
        ImageRecord rec = ds->records[start_idx + b];
        (*Y_out)->matrix[b][0] = rec.label;

        int w, h, c;
        unsigned char *img = stbi_load(rec.filepath, &w, &h, &c, CHANNELS);
        if (!img) {
            memset((*X_out)->data + (b * CHANNELS * IMG_SIZE * IMG_SIZE), 0, CHANNELS * IMG_SIZE * IMG_SIZE * sizeof(float));
            continue;
        }

        float scale_x = (float)w / IMG_SIZE;
        float scale_y = (float)h / IMG_SIZE;

        for (int ch = 0; ch < CHANNELS; ch++) {
            for (int y = 0; y < IMG_SIZE; y++) {
                for (int x = 0; x < IMG_SIZE; x++) {
                    int src_x = (int)(x * scale_x);
                    int src_y = (int)(y * scale_y);
                    if(src_x >= w) src_x = w - 1;
                    if(src_y >= h) src_y = h - 1;
                    
                    int src_idx = (src_y * w + src_x) * CHANNELS + ch;
                    int dst_idx = (b * CHANNELS * IMG_SIZE * IMG_SIZE) + (ch * IMG_SIZE * IMG_SIZE) + (y * IMG_SIZE) + x;
                    
                    (*X_out)->data[dst_idx] = img[src_idx] / 255.0f;
                }
            }
        }
        stbi_image_free(img);
    }
}

float calculate_accuracy(Tensor* preds, Tensor* targets) {
    int correct = 0;
    for (int i = 0; i < preds->size; i++) {
        float p = preds->data[i] > 0.5f ? 1.0f : 0.0f;
        if (p == targets->data[i]) correct++;
    }
    return (float)correct / preds->size;
}

int main() {
    srand(42); 
    printf("==========================================\n");
    printf("   Initializing Deep C Framework CNN\n");
    printf("==========================================\n\n");

    int pizza_count = 0, not_pizza_count = 0;
    char** pizza_files = list_files("pizza_not_pizza/pizza_not_pizza/pizza", &pizza_count);
    char** not_pizza_files = list_files("pizza_not_pizza/pizza_not_pizza/not_pizza", &not_pizza_count);

    if (pizza_count == 0 || not_pizza_count == 0) {
        printf("Error: Dataset files not located.\n");
        return 1;
    }

    int total_files = pizza_count + not_pizza_count;
    Dataset full_ds;
    full_ds.count = total_files;
    full_ds.records = (ImageRecord*)malloc(total_files * sizeof(ImageRecord));

    for(int i=0; i<pizza_count; i++) {
        full_ds.records[i] = (ImageRecord){pizza_files[i], 1.0f};
    }
    for(int i=0; i<not_pizza_count; i++) {
        full_ds.records[pizza_count + i] = (ImageRecord){not_pizza_files[i], 0.0f};
    }

    shuffle_dataset(&full_ds);

    int train_size = (int)(total_files * 0.8f);
    Dataset train_ds = { full_ds.records, train_size };
    Dataset val_ds = { full_ds.records + train_size, total_files - train_size };

    printf("Dataset Scan Complete: %d Images Parsed\n", total_files);
    printf("Allocation Setup: %d Train Samples | %d Val Samples\n\n", train_ds.count, val_ds.count);

    printf("Assembling Bottleneck CNN Architecture Layers...\n");
    Model* model = model_create();
    
    model_add(model, layer_conv2d_create(3, 16, 3, 2, 1));
    model_add(model, layer_norm_create(16));
    model_add(model, layer_relu_create());

    model_add(model, layer_conv2d_create(16, 32, 3, 2, 1));
    model_add(model, layer_norm_create(32));
    model_add(model, layer_relu_create());

    model_add(model, layer_conv2d_create(32, 64, 3, 2, 1));
    model_add(model, layer_norm_create(64));
    model_add(model, layer_relu_create());

    model_add(model, layer_conv2d_create(64, 32, 3, 2, 1));
    model_add(model, layer_norm_create(32));
    model_add(model, layer_relu_create());

    model_add(model, layer_conv2d_create(32, 16, 3, 2, 1));
    model_add(model, layer_norm_create(16));
    model_add(model, layer_relu_create());

    model_add(model, layer_flatten_create());
    model_add(model, layer_dense_create(784, 1)); 
    model_add(model, layer_sigmoid_create()); 

    Optimizer* adam = optim_adam_create(0.001f);

    int EPOCHS = 10;

    printf("Engaging Engine Training Sequence Loops with Telemetry (%d Epochs)...\n", EPOCHS);
    printf("----------------------------------------------------\n");

    for (int epoch = 1; epoch <= EPOCHS; epoch++) {
        float epoch_loss = 0.0f;
        float epoch_acc = 0.0f;
        int train_batches = 0;
        
        clock_t epoch_start = clock();
        
        // --- Profiling Accumulators ---
        double time_data_load = 0.0;
        double time_forward = 0.0;
        double time_loss_math = 0.0;
        double time_backward = 0.0;
        double time_optim = 0.0;
        double time_cleanup = 0.0;

        // --- TRAIN BATCHES ---
        for (int i = 0; i < train_ds.count; i += BATCH_SIZE) {
            clock_t t_start, t_end;

            // 1. Data Loading Profiling
            t_start = clock();
            Tensor *X, *Y;
            load_batch(&train_ds, i, BATCH_SIZE, &X, &Y);
            t_end = clock();
            time_data_load += ((double)(t_end - t_start)) / CLOCKS_PER_SEC;

            // 2. Forward Pass Profiling (Contains Conv2D loops & OpenBLAS Dense Matmul)
            t_start = clock();
            ForwardCache train_cache;
            Tensor* preds = model_forward_leak_free(model, X, &train_cache);
            t_end = clock();
            time_forward += ((double)(t_end - t_start)) / CLOCKS_PER_SEC;

            // 3. Loss & Metric Mathematics Profiling (tensor_sub, tensor_hadamard, etc.)
            t_start = clock();
            Tensor* diff = tensor_sub(preds, Y);
            Tensor* sq_diff = tensor_hadamard(diff, diff);
            float batch_mse = 0.0f;
            for(int j=0; j<sq_diff->size; j++) batch_mse += sq_diff->data[j];
            batch_mse /= sq_diff->size;
            epoch_loss += sqrtf(batch_mse); 
            epoch_acc += calculate_accuracy(preds, Y);
            Tensor* grad_output = tensor_scalar_mul(diff, 2.0f / diff->size);
            t_end = clock();
            time_loss_math += ((double)(t_end - t_start)) / CLOCKS_PER_SEC;
            train_batches++;

            // 4. Backward Pass Profiling
            t_start = clock();
            model_backward(model, grad_output);
            t_end = clock();
            time_backward += ((double)(t_end - t_start)) / CLOCKS_PER_SEC;

            // 5. Optimizer Tuning Profiling
            t_start = clock();
            optim_step(adam, model);
            t_end = clock();
            time_optim += ((double)(t_end - t_start)) / CLOCKS_PER_SEC;

            // 6. Memory Cleanup Profiling
            t_start = clock();
            for(int l = 0; l < model->layer_count - 1; l++) {
                tensor_free(train_cache.outputs[l]);
            }
            tensor_free(X); tensor_free(Y); tensor_free(preds);
            tensor_free(diff); tensor_free(sq_diff); tensor_free(grad_output);
            t_end = clock();
            time_cleanup += ((double)(t_end - t_start)) / CLOCKS_PER_SEC;
        }

        epoch_loss /= train_batches;
        epoch_acc /= train_batches;

        // --- VALIDATION BATCHES ---
        clock_t val_start = clock();
        float total_val_acc = 0.0f;
        int val_batches = 0;
        for (int i = 0; i < val_ds.count; i += BATCH_SIZE) {
            Tensor *X_val, *Y_val;
            load_batch(&val_ds, i, BATCH_SIZE, &X_val, &Y_val);
            
            ForwardCache val_cache;
            Tensor* val_preds = model_forward_leak_free(model, X_val, &val_cache);
            total_val_acc += calculate_accuracy(val_preds, Y_val);
            val_batches++;

            for(int l = 0; l < model->layer_count - 1; l++) {
                tensor_free(val_cache.outputs[l]);
            }
            tensor_free(X_val); tensor_free(Y_val); tensor_free(val_preds);
        }
        float final_val_acc = total_val_acc / val_batches;
        clock_t val_end = clock();
        double time_val = ((double)(val_end - val_start)) / CLOCKS_PER_SEC;

        clock_t epoch_end = clock();
        double time_total_epoch = ((double)(epoch_end - epoch_start)) / CLOCKS_PER_SEC;
        double eta = time_total_epoch * (EPOCHS - epoch);

        // --- TELEMETRY DASHBOARD OUTPUT ---
        printf("\n==================== EPOCH [%d/%d] PROFILING REPORT ====================\n", epoch, EPOCHS);
        printf(" -> Train Loss (RMSE): %.4f | Train Acc: %.2f%% | Val Acc: %.2f%%\n", epoch_loss, epoch_acc * 100.0f, final_val_acc * 100.0f);
        printf(" -> Total Epoch Time:  %6.2f s | ETA: %6.1f s\n", time_total_epoch, eta);
        printf("-----------------------------------------------------------------------\n");
        printf("  [Task Telemetry Breakdown]\n");
        printf("  - Data Load (I/O)    : %6.3f s  (%.1f%%)\n", time_data_load, (time_data_load/time_total_epoch)*100.0);
        printf("  - Forward Pass       : %6.3f s  (%.1f%%)\n", time_forward, (time_forward/time_total_epoch)*100.0);
        printf("  - Loss/Metric Math   : %6.3f s  (%.1f%%)\n", time_loss_math, (time_loss_math/time_total_epoch)*100.0);
        printf("  - Backward Pass      : %6.3f s  (%.1f%%)\n", time_backward, (time_backward/time_total_epoch)*100.0);
        printf("  - Optimizer (Adam)   : %6.3f s  (%.1f%%)\n", time_optim, (time_optim/time_total_epoch)*100.0);
        printf("  - Memory Cleanup     : %6.3f s  (%.1f%%)\n", time_cleanup, (time_cleanup/time_total_epoch)*100.0);
        printf("  - Validation Run     : %6.3f s  (%.1f%%)\n", time_val, (time_val/time_total_epoch)*100.0);
        printf("=======================================================================\n");
    }

    printf("\n   Framework Task Optimization Complete!\n\n");

    free(full_ds.records);
    return 0;
}