// csv.h - CSV parsing utilities for datasets

#ifndef CSV_H
#define CSV_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float *features;    // Flattened array: [n_samples * n_features]
    int *labels;        // Integer labels: [n_samples]
    char **label_names; // String label names
    int n_samples;
    int n_features;
    int n_classes;
} Dataset;

Dataset* dataset_create(int n_samples, int n_features);
void dataset_free(Dataset *data);
Dataset* dataset_load_csv(const char *filename, int n_features);
void dataset_print_info(Dataset *data);
void dataset_print_samples(Dataset *data, int n_samples);

#endif // CSV_H

/// IMPLEMENTATION

#ifdef CSV_IMPLEMENTATION

Dataset* dataset_create(int n_samples, int n_features) {
    Dataset *data = malloc(sizeof(Dataset));
    data->features = malloc(n_samples * n_features * sizeof(float));
    data->labels = malloc(n_samples * sizeof(int));
    data->label_names = NULL;
    data->n_samples = n_samples;
    data->n_features = n_features;
    data->n_classes = 0;
    return data;
}

void dataset_free(Dataset *data) {
    free(data->features);
    free(data->labels);
    if (data->label_names) {
        for (int i = 0; i < data->n_classes; i++) {
            free(data->label_names[i]);
        }
        free(data->label_names);
    }
    free(data);
}

// Helper: find or add label to label_names array
int get_label_index(Dataset *data, const char *label_str) {
    // Check if label already exists
    for (int i = 0; i < data->n_classes; i++) {
        if (strcmp(data->label_names[i], label_str) == 0) {
            return i;
        }
    }

    // Add new label
    data->n_classes++;
    data->label_names = realloc(data->label_names, data->n_classes * sizeof(char*));
    data->label_names[data->n_classes - 1] = malloc(strlen(label_str) + 1);
    strcpy(data->label_names[data->n_classes - 1], label_str);

    return data->n_classes - 1;
}

Dataset* dataset_load_csv(const char *filename, int n_features) {
    FILE *file = fopen(filename, "r");
    if (!file) {
        printf("Error: Could not open file %s\n", filename);
        return NULL;
    }

    // First pass: count non-empty lines
    int n_samples = 0;
    char line[1024];
    while (fgets(line, sizeof(line), file)) {
        // Skip empty lines and lines with only whitespace
        int has_content = 0;
        for (int i = 0; line[i] != '\0'; i++) {
            if (line[i] != ' ' && line[i] != '\t' && line[i] != '\n' && line[i] != '\r') {
                has_content = 1;
                break;
            }
        }
        if (has_content) n_samples++;
    }

    // Create dataset
    Dataset *data = dataset_create(n_samples, n_features);

    // Second pass: parse data
    rewind(file);
    int sample_idx = 0;

    while (fgets(line, sizeof(line), file) && sample_idx < n_samples) {
        // Skip empty lines
        int has_content = 0;
        for (int i = 0; line[i] != '\0'; i++) {
            if (line[i] != ' ' && line[i] != '\t' && line[i] != '\n' && line[i] != '\r') {
                has_content = 1;
                break;
            }
        }
        if (!has_content) continue;

        char *token = strtok(line, ",");

        // Parse features
        for (int i = 0; i < n_features && token != NULL; i++) {
            data->features[sample_idx * n_features + i] = atof(token);
            token = strtok(NULL, ",");
        }

        // Parse label (last token)
        if (token != NULL) {
            // Remove newline if present
            token[strcspn(token, "\n")] = 0;
            data->labels[sample_idx] = get_label_index(data, token);
        }

        sample_idx++;
    }

    fclose(file);
    return data;
}

void dataset_print_info(Dataset *data) {
    printf("Dataset Info:\n");
    printf("  Samples: %d\n", data->n_samples);
    printf("  Features: %d\n", data->n_features);
    printf("  Classes: %d\n", data->n_classes);

    if (data->label_names) {
        printf("  Class names: ");
        for (int i = 0; i < data->n_classes; i++) {
            printf("%s", data->label_names[i]);
            if (i < data->n_classes - 1) printf(", ");
        }
        printf("\n");
    }
    printf("\n");
}

void dataset_print_samples(Dataset *data, int n_samples) {
    // If n_samples is negative, print all samples
    int samples_to_show = (n_samples < 0) ? data->n_samples :
                          (n_samples < data->n_samples) ? n_samples : data->n_samples;

    // ANSI color codes
    const char *GREEN = "\033[32m";
    const char *RED = "\033[31m";
    const char *RESET = "\033[0m";

    int passed = 0;
    int total = samples_to_show;

    for (int i = 0; i < samples_to_show; i++) {
        printf("  [");
        for (int j = 0; j < data->n_features; j++) {
            printf("%.1f", data->features[i * data->n_features + j]);
            if (j < data->n_features - 1) printf(", ");
        }
        printf("] -> %s (%d)",
               data->label_names[data->labels[i]],
               data->labels[i]);

        // Validation: check if sample index matches expected class distribution
        // For iris: 0-49 should be class 0, 50-99 class 1, 100-149 class 2
        int expected_class = i / 50;
        if (expected_class >= data->n_classes) expected_class = data->n_classes - 1;

        if (data->labels[i] == expected_class) {
            printf(" %s[PASS]%s\n", GREEN, RESET);
            passed++;
        } else {
            printf(" %s[FAIL - expected class %d]%s\n", RED, expected_class, RESET);
        }
    }

    // Print summary
    float percentage = (total > 0) ? (100.0f * passed / total) : 0.0f;
    printf("\n");
    if (passed == total) {
        printf("%sAll tests passed: %d/%d (%.1f%%)%s\n", GREEN, passed, total, percentage, RESET);
    } else {
        printf("%sTests passed: %d/%d (%.1f%%)%s\n", RED, passed, total, percentage, RESET);
    }
    printf("\n");
}

#endif // CSV_IMPLEMENTATION
