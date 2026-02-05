// Copyright (c) 2023 by Rockchip Electronics Co., Ltd. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/*-------------------------------------------
                Includes
-------------------------------------------*/
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cstring>

#include "snake.h"

#if defined(RV1106_1103) 
    #include "dma_alloc.hpp"
#endif

/*-------------------------------------------
           Snake Model Initialization
-------------------------------------------*/
int init_snake_model(const char* model_path, snake_rknn_context_t* ctx)
{
    int ret;
    ret = rknn_init(&ctx->rknn_ctx, (char*)model_path, 0, RKNN_FLAG_PRIOR_HIGH, NULL);
    if (ret < 0) {
        printf("rknn_init fail! ret=%d\n", ret);
        return -1;
    }

    rknn_sdk_version version;
    ret = rknn_query(ctx->rknn_ctx, RKNN_QUERY_SDK_VERSION, &version, sizeof(rknn_sdk_version));
    if (ret < 0) {
        printf("rknn_query fail! ret=%d\n", ret);
        goto fail;
    }
    printf("sdk version: %s driver version: %s\n", version.api_version, version.drv_version);

    ret = rknn_query(ctx->rknn_ctx, RKNN_QUERY_IN_OUT_NUM, &ctx->io_num, sizeof(ctx->io_num));
    if (ret < 0) {
        printf("rknn_query RKNN_QUERY_IN_OUT_NUM fail! ret=%d\n", ret);
        goto fail;
    }
    printf("input num: %u, output num: %u\n", ctx->io_num.n_input, ctx->io_num.n_output);

    ctx->input_attrs = (rknn_tensor_attr*)malloc(ctx->io_num.n_input * sizeof(rknn_tensor_attr));
    memset(ctx->input_attrs, 0, ctx->io_num.n_input * sizeof(rknn_tensor_attr));
    for (uint32_t i = 0; i < ctx->io_num.n_input; i++) {
        ctx->input_attrs[i].index = i;
    }
    ret = rknn_query(ctx->rknn_ctx, RKNN_QUERY_INPUT_ATTR, ctx->input_attrs, ctx->io_num.n_input * sizeof(rknn_tensor_attr));
    if (ret < 0) {
        printf("rknn_query RKNN_QUERY_INPUT_ATTR fail! ret=%d\n", ret);
        goto fail;
    }

    ctx->output_attrs = (rknn_tensor_attr*)malloc(ctx->io_num.n_output * sizeof(rknn_tensor_attr));
    memset(ctx->output_attrs, 0, ctx->io_num.n_output * sizeof(rknn_tensor_attr));
    for (uint32_t i = 0; i < ctx->io_num.n_output; i++) {
        ctx->output_attrs[i].index = i;
    }
    ret = rknn_query(ctx->rknn_ctx, RKNN_QUERY_OUTPUT_ATTR, ctx->output_attrs, ctx->io_num.n_output * sizeof(rknn_tensor_attr));
    if (ret < 0) {
        printf("rknn_query RKNN_QUERY_OUTPUT_ATTR fail! ret=%d\n", ret);
        goto fail;
    }

    printf("\nInput Attributes:\n");
    for (uint32_t i = 0; i < ctx->io_num.n_input; i++) {
        printf("  [%u] name: %s, shape: [", i, ctx->input_attrs[i].name);
        for (uint32_t j = 0; j < ctx->input_attrs[i].n_dims; j++) {
            printf("%d%s", ctx->input_attrs[i].dims[j], (j < ctx->input_attrs[i].n_dims - 1) ? ", " : "");
        }
        printf("]\n");
    }

    printf("\nOutput Attributes:\n");
    for (uint32_t i = 0; i < ctx->io_num.n_output; i++) {
        printf("  [%u] name: %s, shape: [", i, ctx->output_attrs[i].name);
        for (uint32_t j = 0; j < ctx->output_attrs[i].n_dims; j++) {
            printf("%d%s", ctx->output_attrs[i].dims[j], (j < ctx->output_attrs[i].n_dims - 1) ? ", " : "");
        }
        printf("]\n");
    }

    return 0;

fail:
    if (ctx->input_attrs) {
        free(ctx->input_attrs);
        ctx->input_attrs = NULL;
    }
    if (ctx->output_attrs) {
        free(ctx->output_attrs);
        ctx->output_attrs = NULL;
    }
    rknn_destroy(ctx->rknn_ctx);
    return -1;
}

/*-------------------------------------------
           Snake Model Inference
-------------------------------------------*/
int inference_snake_model(snake_rknn_context_t* ctx, float* input_data, int input_size, float* output_data, int output_size)
{
    int ret;
    rknn_input inputs[1];
    rknn_output outputs[1];

    memset(inputs, 0, sizeof(inputs));
    memset(outputs, 0, sizeof(outputs));

    inputs[0].index = 0;
    inputs[0].buf = input_data;
    inputs[0].size = input_size * sizeof(float);
    inputs[0].pass_through = false;
    inputs[0].type = RKNN_TENSOR_FLOAT32;

    ret = rknn_inputs_set(ctx->rknn_ctx, 1, inputs);
    if (ret < 0) {
        printf("rknn_inputs_set fail! ret=%d\n", ret);
        return -1;
    }

    ret = rknn_run(ctx->rknn_ctx, NULL);
    if (ret < 0) {
        printf("rknn_run fail! ret=%d\n", ret);
        return -1;
    }

    outputs[0].want_float = 1;
    ret = rknn_outputs_get(ctx->rknn_ctx, 1, outputs, NULL);
    if (ret < 0) {
        printf("rknn_outputs_get fail! ret=%d\n", ret);
        return -1;
    }

    float* output_buf = (float*)outputs[0].buf;
    for (int i = 0; i < output_size; i++) {
        output_data[i] = output_buf[i];
    }

    rknn_outputs_release(ctx->rknn_ctx, 1, outputs);
    return 0;
}

/*-------------------------------------------
              Release Resources
-------------------------------------------*/
void release_snake_model(snake_rknn_context_t* ctx)
{
    if (ctx->input_attrs) {
        free(ctx->input_attrs);
        ctx->input_attrs = NULL;
    }
    if (ctx->output_attrs) {
        free(ctx->output_attrs);
        ctx->output_attrs = NULL;
    }
    rknn_destroy(ctx->rknn_ctx);
}

/*-------------------------------------------
              Test Data Definition
-------------------------------------------*/
// Test data from test_pytorch.py
const float test_states[5][20] = {
    {0.000000, 1.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 1.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000},
    {0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000},
    {0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000},
    {0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000},
    {0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000, 0.000000, 1.000000, 0.000000, 0.000000},
};

// Expected outputs from PyTorch model
const float expected_outputs[5][3] = {
    {6.150802, -7.089141, 3.576902},
    {6.787262, 3.055759, 3.133967},
    {6.787262, 3.055759, 3.133967},
    {6.787262, 3.055759, 3.133967},
    {6.787262, 3.055759, 3.133967},
};

/*-------------------------------------------
                  Main Function
-------------------------------------------*/
int main(int argc, char **argv)
{
    if (argc != 2)
    {
        printf("Usage: %s <rknn_model_path>\n", argv[0]);
        printf("Example: %s model.rknn\n", argv[0]);
        return -1;
    }

    const char *model_path = argv[1];
    int ret;
    snake_rknn_context_t snake_ctx;
    memset(&snake_ctx, 0, sizeof(snake_rknn_context_t));

    // Initialize RKNN model
    printf("Loading Snake RKNN model: %s\n", model_path);
    ret = init_snake_model(model_path, &snake_ctx);
    if (ret != 0) {
        printf("init_snake_model fail! ret=%d\n", ret);
        return -1;
    }
    printf("Snake model loaded successfully!\n\n");

    // Run inference on test data
    {
        float output_data[SNAKE_OUTPUT_SIZE];
        float max_error = 0.0f;
        float total_error = 0.0f;
        int num_tests = 5;

        printf("==================================================\n");
        printf("Running Model Tests with PyTorch Reference Data\n");
        printf("==================================================\n\n");

        for (int test_idx = 0; test_idx < num_tests; test_idx++) {
            // Use the same test data as test_pytorch.py
            ret = inference_snake_model(&snake_ctx, (float*)test_states[test_idx], SNAKE_INPUT_SIZE, 
                                      output_data, SNAKE_OUTPUT_SIZE);
            if (ret != 0) {
                printf("Test %d: inference failed!\n", test_idx + 1);
                continue;
            }

            printf("Sample %d:\n", test_idx);
            printf("  Input (first 5 dims): [%.6f, %.6f, %.6f, %.6f, %.6f, ...]\n",
                   test_states[test_idx][0], test_states[test_idx][1], 
                   test_states[test_idx][2], test_states[test_idx][3], 
                   test_states[test_idx][4]);
            
            printf("  Expected output: [%.6f, %.6f, %.6f]\n",
                   expected_outputs[test_idx][0], expected_outputs[test_idx][1], 
                   expected_outputs[test_idx][2]);
            
            printf("  Got output:      [%.6f, %.6f, %.6f]\n",
                   output_data[0], output_data[1], output_data[2]);

            // Calculate error for this sample
            float sample_max_error = 0.0f;
            float sample_total_error = 0.0f;
            for (int i = 0; i < SNAKE_OUTPUT_SIZE; i++) {
                float error = fabsf(output_data[i] - expected_outputs[test_idx][i]);
                sample_total_error += error;
                if (error > sample_max_error) {
                    sample_max_error = error;
                }
                if (error > max_error) {
                    max_error = error;
                }
            }
            total_error += sample_total_error;

            printf("  Error:           [%.6f, %.6f, %.6f]\n",
                   fabsf(output_data[0] - expected_outputs[test_idx][0]),
                   fabsf(output_data[1] - expected_outputs[test_idx][1]),
                   fabsf(output_data[2] - expected_outputs[test_idx][2]));
            printf("  Max error: %.6f, Mean error: %.6f\n\n",
                   sample_max_error, sample_total_error / SNAKE_OUTPUT_SIZE);
        }

        // Print overall statistics
        printf("==================================================\n");
        printf("Overall Statistics\n");
        printf("==================================================\n");
        printf("Mean absolute error: %.6f\n", total_error / (num_tests * SNAKE_OUTPUT_SIZE));
        printf("Max absolute error: %.6f\n\n", max_error);
    }

out:
    release_snake_model(&snake_ctx);
    printf("Snake model test completed!\n");
    return 0;
}
