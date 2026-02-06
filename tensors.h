// tensors.h - Simple tensor library for learning neural networks
//
// Usage:
//   #define TENSORS_IMPLEMENTATION
//   #include "tensors.h"

#ifndef TENSORS_H
#define TENSORS_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

/// TENSOR STRUCTURE

typedef struct {
    float *data;
    int *shape;
    int ndim;
    int size;

    // For [[https://en.wikipedia.org/wiki/Automatic_differentiation][automatic differentiation]] (backpropagation)
    float *grad;      // Gradient (same shape as data)
    int requires_grad; // Does this tensor need gradients?
} Tensor;

/// TENSOR CREATION AND MEMORY MANAGEMENT

Tensor* tensor_create(int *shape, int ndim);
void tensor_free(Tensor *t);

/// TENSOR INITIALIZATION

void tensor_fill(Tensor *t, float value);
void tensor_uniform(Tensor *t, float min, float max);
void tensor_xavier_uniform(Tensor *t);
void tensor_he_normal(Tensor *t);
void tensor_lecun_normal(Tensor *t);

/// TENSOR UTILITIES

void tensor_zero_grad(Tensor *t);
float tensor_mean(Tensor *t);
float tensor_std(Tensor *t);
void tensor_print(Tensor *t, const char *name);

/// TENSOR OPERATIONS

Tensor* tensor_matmul(Tensor *a, Tensor *b);
Tensor* tensor_add_bias(Tensor *input, Tensor *bias);
Tensor* tensor_sub(Tensor *a, Tensor *b);
Tensor* tensor_add(Tensor *a, Tensor *b);

/// ACTIVATION FUNCTIONS

Tensor* tensor_relu(Tensor *input);
float sigmoid(float x);
float sigmoid_derivative(float x);
Tensor* tensor_sigmoid(Tensor *input);

/// LOSS FUNCTIONS

float tensor_mse(Tensor *pred, Tensor *target);

/// NEURAL NETWORK LAYERS

typedef enum {
    INIT_XAVIER,    // Good for sigmoid/tanh
    INIT_HE,        // Good for ReLU
    INIT_LECUN,     // Good for SELU
    INIT_UNIFORM    // Simple uniform [-1, 1]
} InitType;

typedef struct {
    Tensor *weights;  // [input_size, output_size]
    Tensor *bias;     // [output_size]
} Linear;

Linear* linear_create_with_init(int input_size, int output_size, InitType init_type);
Linear* linear_create(int input_size, int output_size);
void linear_free(Linear *layer);
Tensor* linear_forward(Linear *layer, Tensor *input);

#endif // TENSORS_H

/// IMPLEMENTATION

#ifdef TENSORS_IMPLEMENTATION

/// TENSOR CREATION AND MEMORY MANAGEMENT

Tensor* tensor_create(int *shape, int ndim) {
    Tensor *t = malloc(sizeof(Tensor));

    t->ndim = ndim;
    t->shape = malloc(ndim * sizeof(int));

    // Calculate total size
    t->size = 1;
    for (int i = 0; i < ndim; i++) {
        t->shape[i] = shape[i];
        t->size *= shape[i];
    }

    // Allocate data and gradient
    t->data = calloc(t->size, sizeof(float));
    t->grad = calloc(t->size, sizeof(float));
    t->requires_grad = 0;

    return t;
}

void tensor_free(Tensor *t) {
    free(t->data);
    free(t->grad);
    free(t->shape);
    free(t);
}

/// TENSOR INITIALIZATION

void tensor_fill(Tensor *t, float value) {
    for (int i = 0; i < t->size; i++) {
        t->data[i] = value;
    }
}

void tensor_uniform(Tensor *t, float min, float max) {
    for (int i = 0; i < t->size; i++) {
        t->data[i] = min + ((float)rand() / RAND_MAX) * (max - min);
    }
}

// [[https://proceedings.mlr.press/v9/glorot10a.html][Xavier/Glorot initialization]] (good for sigmoid/tanh)
void tensor_xavier_uniform(Tensor *t) {
    if (t->ndim != 2) {
        printf("Warning: Xavier init designed for 2D weight matrices\n");
        return;
    }

    int fan_in = t->shape[0];
    int fan_out = t->shape[1];
    float limit = sqrtf(6.0f / (fan_in + fan_out));
    tensor_uniform(t, -limit, limit);
}

// [[https://arxiv.org/abs/1502.01852][He initialization]] (good for ReLU)
void tensor_he_normal(Tensor *t) {
    if (t->ndim != 2) {
        printf("Warning: He init designed for 2D weight matrices\n");
        return;
    }

    int fan_in = t->shape[0];
    float std = sqrtf(2.0f / fan_in);

    for (int i = 0; i < t->size; i++) {
        // [[https://en.wikipedia.org/wiki/Box%E2%80%93Muller_transform][Box-Muller transform]] for normal distribution
        float u1 = (float)rand() / RAND_MAX;
        float u2 = (float)rand() / RAND_MAX;
        t->data[i] = std * sqrtf(-2.0f * logf(u1)) * cosf(2.0f * M_PI * u2);
    }
}

void tensor_lecun_normal(Tensor *t) {
    if (t->ndim != 2) {
        printf("Warning: LeCun init designed for 2D weight matrices\n");
        return;
    }

    int fan_in = t->shape[0];
    float std = sqrtf(1.0f / fan_in);

    for (int i = 0; i < t->size; i++) {
        // [[https://en.wikipedia.org/wiki/Box%E2%80%93Muller_transform][Box-Muller transform]] for normal distribution
        float u1 = (float)rand() / RAND_MAX;
        float u2 = (float)rand() / RAND_MAX;
        t->data[i] = std * sqrtf(-2.0f * logf(u1)) * cosf(2.0f * M_PI * u2);
    }
}

/// TENSOR UTILITIES

void tensor_zero_grad(Tensor *t) {
    memset(t->grad, 0, t->size * sizeof(float));
}

float tensor_mean(Tensor *t) {
    float sum = 0.0f;
    for (int i = 0; i < t->size; i++) {
        sum += t->data[i];
    }
    return sum / t->size;
}

float tensor_std(Tensor *t) {
    float mean = tensor_mean(t);
    float variance = 0.0f;
    for (int i = 0; i < t->size; i++) {
        float diff = t->data[i] - mean;
        variance += diff * diff;
    }
    return sqrtf(variance / t->size);
}

void tensor_print(Tensor *t, const char *name) {
    printf("%s: shape=[", name);
    for (int i = 0; i < t->ndim; i++) {
        printf("%d", t->shape[i]);
        if (i < t->ndim - 1) printf(", ");
    }
    printf("]\n");

    if (t->ndim == 1) {
        printf("[");
        for (int i = 0; i < t->size && i < 10; i++) {
            printf("%.4f", t->data[i]);
            if (i < t->size - 1) printf(", ");
        }
        if (t->size > 10) printf(", ...");
        printf("]\n");
    } else if (t->ndim == 2) {
        for (int i = 0; i < t->shape[0] && i < 5; i++) {
            printf("[");
            for (int j = 0; j < t->shape[1] && j < 10; j++) {
                printf("%.4f", t->data[i * t->shape[1] + j]);
                if (j < t->shape[1] - 1) printf(", ");
            }
            if (t->shape[1] > 10) printf(", ...");
            printf("]\n");
        }
        if (t->shape[0] > 5) printf("...\n");
    }
    printf("\n");
}

/// TENSOR OPERATIONS

Tensor* tensor_matmul(Tensor *a, Tensor *b) {
    if (a->ndim != 2 || b->ndim != 2) {
        printf("Error: matmul requires 2D tensors\n");
        return NULL;
    }
    if (a->shape[1] != b->shape[0]) {
        printf("Error: incompatible shapes for matmul\n");
        return NULL;
    }

    int m = a->shape[0];
    int k = a->shape[1];
    int n = b->shape[1];

    int shape[] = {m, n};
    Tensor *c = tensor_create(shape, 2);

    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int p = 0; p < k; p++) {
                sum += a->data[i * k + p] * b->data[p * n + j];
            }
            c->data[i * n + j] = sum;
        }
    }

    return c;
}

Tensor* tensor_add_bias(Tensor *input, Tensor *bias) {
    int batch = input->shape[0];
    int features = input->shape[1];

    int shape[] = {batch, features};
    Tensor *out = tensor_create(shape, 2);

    for (int i = 0; i < batch; i++) {
        for (int j = 0; j < features; j++) {
            out->data[i * features + j] = input->data[i * features + j] + bias->data[j];
        }
    }

    return out;
}

Tensor* tensor_sub(Tensor *a, Tensor *b) {
    if (a->size != b->size) {
        printf("Error: tensors must have same size\n");
        return NULL;
    }

    Tensor *out = tensor_create(a->shape, a->ndim);

    for (int i = 0; i < a->size; i++) {
        out->data[i] = a->data[i] - b->data[i];
    }

    return out;
}

Tensor* tensor_add(Tensor *a, Tensor *b) {
    if (a->size != b->size) {
        printf("Error: tensors must have same size\n");
        return NULL;
    }

    Tensor *out = tensor_create(a->shape, a->ndim);

    for (int i = 0; i < a->size; i++) {
        out->data[i] = a->data[i] + b->data[i];
    }

    return out;
}

/// ACTIVATION FUNCTIONS

Tensor* tensor_relu(Tensor *input) {
    Tensor *out = tensor_create(input->shape, input->ndim);

    for (int i = 0; i < input->size; i++) {
        out->data[i] = fmaxf(0.0f, input->data[i]);
    }

    return out;
}

// [[https://en.wikipedia.org/wiki/Sigmoid_function][Sigmoid activation]]: 1 / (1 + e^(-x))
float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

float sigmoid_derivative(float x) {
    float s = sigmoid(x);
    return s * (1.0f - s);
}

Tensor* tensor_sigmoid(Tensor *input) {
    Tensor *out = tensor_create(input->shape, input->ndim);

    for (int i = 0; i < input->size; i++) {
        out->data[i] = sigmoid(input->data[i]);
    }

    return out;
}

/// LOSS FUNCTIONS

// [[https://en.wikipedia.org/wiki/Mean_squared_error][Mean Squared Error loss]]
float tensor_mse(Tensor *pred, Tensor *target) {
    float sum = 0.0f;
    for (int i = 0; i < pred->size; i++) {
        float diff = pred->data[i] - target->data[i];
        sum += diff * diff;
    }
    return sum / pred->size;
}

/// NEURAL NETWORK LAYERS

Linear* linear_create_with_init(int input_size, int output_size, InitType init_type) {
    Linear *layer = malloc(sizeof(Linear));

    int w_shape[] = {input_size, output_size};
    layer->weights = tensor_create(w_shape, 2);

    switch(init_type) {
        case INIT_XAVIER:
            tensor_xavier_uniform(layer->weights);
            break;
        case INIT_HE:
            tensor_he_normal(layer->weights);
            break;
        case INIT_LECUN:
            tensor_lecun_normal(layer->weights);
            break;
        case INIT_UNIFORM:
            tensor_uniform(layer->weights, -1.0f, 1.0f);
            break;
    }

    layer->weights->requires_grad = 1;

    int b_shape[] = {output_size};
    layer->bias = tensor_create(b_shape, 1);
    tensor_fill(layer->bias, 0.0f);
    layer->bias->requires_grad = 1;

    return layer;
}

Linear* linear_create(int input_size, int output_size) {
    return linear_create_with_init(input_size, output_size, INIT_HE);
}

void linear_free(Linear *layer) {
    tensor_free(layer->weights);
    tensor_free(layer->bias);
    free(layer);
}

Tensor* linear_forward(Linear *layer, Tensor *input) {
    Tensor *matmul_out = tensor_matmul(input, layer->weights);
    Tensor *out = tensor_add_bias(matmul_out, layer->bias);
    tensor_free(matmul_out);
    return out;
}

#endif // TENSORS_IMPLEMENTATION
