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
#include <unistd.h>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/stat.h>

#include "snake.h"

#if defined(RV1106_1103) 
    #include "dma_alloc.hpp"
#endif

/*---------------------------------------------------
       Snake Model Initialization 初始化相关模型
--------------------------------------------------- */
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
    printf("SDK version: %s, Driver version: %s\n", version.api_version, version.drv_version);

    ret = rknn_query(ctx->rknn_ctx, RKNN_QUERY_IN_OUT_NUM, &ctx->io_num, sizeof(ctx->io_num));
    if (ret < 0) {
        printf("rknn_query RKNN_QUERY_IN_OUT_NUM fail! ret=%d\n", ret);
        goto fail;
    }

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
                  Main Function
-------------------------------------------*/
int main(int argc, char **argv)
{
    if (argc != 2)
    {
        printf("Usage: %s <rknn_model_path>\n", argv[0]);
        printf("Example: %s model.rknn\n", argv[0]);
        printf("\nThis program creates named pipes in /tmp:\n");
        printf("  - /tmp/snake_input_pipe  (write 20 floats)\n");
        printf("  - /tmp/snake_output_pipe (read 3 floats)\n");
        return -1;
    }

    const char *model_path = argv[1];
    const char *input_pipe = "/tmp/snake_input_pipe";
    const char *output_pipe = "/tmp/snake_output_pipe";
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

    // Remove old pipes if they exist
    unlink(input_pipe);
    unlink(output_pipe);

    // Create named pipes (FIFOs)
    printf("Creating named pipes...\n");
    if (mkfifo(input_pipe, 0666) < 0) {
        perror("mkfifo input_pipe failed");
        goto out;
    }
    if (mkfifo(output_pipe, 0666) < 0) {
        perror("mkfifo output_pipe failed");
        unlink(input_pipe);
        goto out;
    }

    printf("Named pipes created successfully:\n");
    printf("  Input pipe:  %s\n", input_pipe);
    printf("  Output pipe: %s\n", output_pipe);
    printf("\nWaiting for data on named pipes...\n");
    printf("You can send data from another terminal:\n");
    printf("  echo '0 1 0 1 0 0 0 0 1 0 0 1 0 1 0 0 0 1 0 0' | ./pipe_send.sh\n\n");

    // Main loop - listen for data on input pipe
    while (1) {
        int input_fd, output_fd;
        float input_data[SNAKE_INPUT_SIZE];
        float output_data[SNAKE_OUTPUT_SIZE];
        char input_buffer[512];
        char output_buffer[256];

        // Open input pipe for reading
        printf("Listening on input pipe...\n");
        input_fd = open(input_pipe, O_RDONLY);
        if (input_fd < 0) {
            perror("open input_pipe failed");
            break;
        }

        // Read data from input pipe
        ssize_t bytes_read = read(input_fd, input_buffer, sizeof(input_buffer) - 1);
        close(input_fd);

        if (bytes_read <= 0) {
            printf("No data received\n");
            continue;
        }

        input_buffer[bytes_read] = '\0';
        
        printf("Received data: %s\n", input_buffer);

        // Parse input data - improved parsing
        int count = 0;
        char* ptr = input_buffer;
        char* endptr;
        
        while (count < SNAKE_INPUT_SIZE && *ptr) {
            // Skip leading spaces
            while (*ptr == ' ' || *ptr == '\t' || *ptr == '\n' || *ptr == '\r') {
                ptr++;
            }
            
            if (*ptr == '\0') break;
            
            // Parse float
            input_data[count] = strtof(ptr, &endptr);
            
            if (ptr == endptr) {
                // No conversion happened
                break;
            }
            
            ptr = endptr;
            count++;
        }

        if (count != SNAKE_INPUT_SIZE) {
            printf("Error: Expected %d floats, got %d\n", SNAKE_INPUT_SIZE, count);
            continue;
        }

        printf("Received %d input values\n", count);

        // Run inference
        ret = inference_snake_model(&snake_ctx, input_data, SNAKE_INPUT_SIZE, output_data, SNAKE_OUTPUT_SIZE);
        if (ret != 0) {
            printf("Inference failed!\n");
            continue;
        }

        // Format output
        int offset = snprintf(output_buffer, sizeof(output_buffer), "%.6f", output_data[0]);
        for (int i = 1; i < SNAKE_OUTPUT_SIZE; i++) {
            offset += snprintf(output_buffer + offset, sizeof(output_buffer) - offset, " %.6f", output_data[i]);
        }
        offset += snprintf(output_buffer + offset, sizeof(output_buffer) - offset, "\n");

        // Open output pipe and write result
        output_fd = open(output_pipe, O_WRONLY);
        if (output_fd < 0) {
            perror("open output_pipe failed");
            continue;
        }

        write(output_fd, output_buffer, offset);
        close(output_fd);

        printf("Output written to pipe: %s", output_buffer);
    }

out:
    release_snake_model(&snake_ctx);

    // Clean up pipes
    unlink(input_pipe);
    unlink(output_pipe);

    printf("Pipe demo completed!\n");
    return 0;
}
