// main.c - Iris classification example

#define TENSORS_IMPLEMENTATION
#include "tensors.h"

#define CSV_IMPLEMENTATION
#include "csv.h"

#include <time.h>

int main() {
    srand(time(NULL));

    printf("=== Iris Dataset Classification ===\n\n");

    // Load Iris dataset from CSV file
    Dataset *iris = dataset_load_csv("iris.csv", 4);
    if (!iris) {
        printf("Failed to load dataset\n");
        return 1;
    }

    dataset_print_info(iris);

    printf("Showing ALL samples:\n");
    dataset_print_samples(iris, -1);

    // Clean up
    dataset_free(iris);

    return 0;
}


/// XOR example

/* #define TENSORS_IMPLEMENTATION */
/* #include "tensors.h" */
/* #include <time.h> */

/* /// MAIN - XOR LEARNING EXAMPLE */

/* // Simple 2-layer network to learn [[https://en.wikipedia.org/wiki/XOR_gate][XOR]] */
/* // XOR truth table: */
/* // [0,0] -> 0 */
/* // [0,1] -> 1 */
/* // [1,0] -> 1 */
/* // [1,1] -> 0 */

/* int main() { */
/*     srand(42); */

/*     printf("=== Learning XOR with a 2-Layer Network ===\n\n"); */

/*     // Network architecture: 2 inputs -> 2 hidden -> 1 output */
/*     // Layer 1: [2x2] weights + [2] bias */
/*     float w1[2][2], b1[2]; */
/*     // Layer 2: [2x1] weights + [1] bias */
/*     float w2[2], b2; */

/*     // Random initialization */
/*     for (int i = 0; i < 2; i++) { */
/*         for (int j = 0; j < 2; j++) { */
/*             w1[i][j] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f; */
/*         } */
/*         b1[i] = 0.0f; */
/*         w2[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f; */
/*     } */
/*     b2 = 0.0f; */

/*     // Training data (XOR truth table) */
/*     float X[4][2] = {{0,0}, {0,1}, {1,0}, {1,1}}; */
/*     float Y[4] = {0, 1, 1, 0}; */

/*     float learning_rate = 0.5f; */

/*     printf("Training XOR function...\n"); */
/*     printf("Target: [0,0]->0, [0,1]->1, [1,0]->1, [1,1]->0\n\n"); */

/*     // Train for 10000 steps */
/*     for (int epoch = 0; epoch < 10000; epoch++) { */
/*         float total_loss = 0.0f; */

/*         // Train on each example */
/*         for (int example = 0; example < 4; example++) { */
/*             float *x = X[example]; */
/*             float target = Y[example]; */

/*             // Forward pass - Hidden layer */
/*             float h[2]; */
/*             for (int i = 0; i < 2; i++) { */
/*                 h[i] = b1[i]; */
/*                 for (int j = 0; j < 2; j++) { */
/*                     h[i] += x[j] * w1[j][i]; */
/*                 } */
/*                 h[i] = sigmoid(h[i]); */
/*             } */

/*             // Forward pass - Output layer */
/*             float output = b2; */
/*             for (int i = 0; i < 2; i++) { */
/*                 output += h[i] * w2[i]; */
/*             } */
/*             output = sigmoid(output); */

/*             // Loss */
/*             float error = output - target; */
/*             total_loss += error * error; */

/*             // Backward pass - Output layer gradients */
/*             float d_output = 2.0f * error * sigmoid_derivative(output); */

/*             for (int i = 0; i < 2; i++) { */
/*                 w2[i] -= learning_rate * d_output * h[i]; */
/*             } */
/*             b2 -= learning_rate * d_output; */

/*             // Backward pass - Hidden layer gradients */
/*             for (int i = 0; i < 2; i++) { */
/*                 float d_h = d_output * w2[i] * sigmoid_derivative(h[i]); */

/*                 for (int j = 0; j < 2; j++) { */
/*                     w1[j][i] -= learning_rate * d_h * x[j]; */
/*                 } */
/*                 b1[i] -= learning_rate * d_h; */
/*             } */
/*         } */

/*         // Print progress */
/*         if (epoch % 1000 == 0) { */
/*             printf("Epoch %5d: Loss = %.6f\n", epoch, total_loss / 4.0f); */
/*         } */
/*     } */

/*     // Test the network */
/*     printf("\n=== Testing Trained Network ===\n"); */
/*     for (int i = 0; i < 4; i++) { */
/*         // Forward pass */
/*         float h[2]; */
/*         for (int j = 0; j < 2; j++) { */
/*             h[j] = b1[j]; */
/*             for (int k = 0; k < 2; k++) { */
/*                 h[j] += X[i][k] * w1[k][j]; */
/*             } */
/*             h[j] = sigmoid(h[j]); */
/*         } */

/*         float output = b2; */
/*         for (int j = 0; j < 2; j++) { */
/*             output += h[j] * w2[j]; */
/*         } */
/*         output = sigmoid(output); */

/*         printf("[%.0f, %.0f] -> %.4f (target: %.0f)\n", */
/*                X[i][0], X[i][1], output, Y[i]); */
/*     } */

/*     return 0; */
/* } */
