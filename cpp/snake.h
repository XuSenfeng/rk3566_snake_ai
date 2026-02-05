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

#ifndef _RKNN_DEMO_SNAKE_H_
#define _RKNN_DEMO_SNAKE_H_

#include "rknn_api.h"

/*-------------------------------------------
              Snake Model Config
-------------------------------------------*/
#define SNAKE_INPUT_SIZE 20
#define SNAKE_OUTPUT_SIZE 3

typedef struct {
    rknn_context rknn_ctx;
    rknn_input_output_num io_num;
    rknn_tensor_attr* input_attrs;
    rknn_tensor_attr* output_attrs;
    int is_quant;
} snake_rknn_context_t;

/*-------------------------------------------
           Snake Model Functions
-------------------------------------------*/

/**
 * Initialize Snake RKNN model
 * @param model_path Path to the RKNN model file
 * @param ctx Pointer to snake_rknn_context_t structure
 * @return 0 on success, -1 on failure
 */
int init_snake_model(const char* model_path, snake_rknn_context_t* ctx);

/**
 * Run inference on Snake model
 * @param ctx Pointer to snake_rknn_context_t structure
 * @param input_data Input state data (20-dimensional array)
 * @param input_size Size of input data (should be SNAKE_INPUT_SIZE)
 * @param output_data Output Q-values buffer (3-dimensional array)
 * @param output_size Size of output buffer (should be SNAKE_OUTPUT_SIZE)
 * @return 0 on success, -1 on failure
 */
int inference_snake_model(snake_rknn_context_t* ctx, float* input_data, int input_size, 
                         float* output_data, int output_size);

/**
 * Release Snake RKNN model resources
 * @param ctx Pointer to snake_rknn_context_t structure
 */
void release_snake_model(snake_rknn_context_t* ctx);

#endif // _RKNN_DEMO_SNAKE_H_
