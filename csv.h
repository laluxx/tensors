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

    // First pass: count lines
    int n_samples = 0;
    char line[1024];
    while (fgets(line, sizeof(line), file)) {
        n_samples++;
    }

    // Create dataset
    Dataset *data = dataset_create(n_samples, n_features);

    // Second pass: parse data
    rewind(file);
    int sample_idx = 0;

    while (fgets(line, sizeof(line), file) && sample_idx < n_samples) {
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
    int samples_to_show = (n_samples < data->n_samples) ? n_samples : data->n_samples;

    for (int i = 0; i < samples_to_show; i++) {
        printf("  [");
        for (int j = 0; j < data->n_features; j++) {
            printf("%.1f", data->features[i * data->n_features + j]);
            if (j < data->n_features - 1) printf(", ");
        }
        printf("] -> %s (%d)\n",
               data->label_names[data->labels[i]],
               data->labels[i]);
    }
    printf("\n");
}

#endif // CSV_IMPLEMENTATION
