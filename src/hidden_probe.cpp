// P0 probe: what does RKLLM_INFER_GET_LAST_HIDDEN_LAYER actually return?
#include <string.h>
#include <unistd.h>
#include <string>
#include "rkllm.h"
#include <iostream>
#include <vector>

using namespace std;
LLMHandle llmHandle = nullptr;

static uint64_t cb_count = 0;

int callback(RKLLMResult *result, void *userdata, LLMCallState state)
{
    if (state == RKLLM_RUN_NORMAL) {
        const auto &hl = result->last_hidden_layer;
        if (hl.embd_size != 0 && hl.num_tokens != 0) {
            ++cb_count;
            // checksum of first token vector + a few magnitudes
            float sum = 0.f;
            for (int i = 0; i < hl.embd_size && i < 2048; ++i) sum += hl.hidden_states[i];
            if (cb_count == 1) {
                printf("[PROBE] first callback: num_tokens=%d embd_size=%d sum0=%.4f\n",
                       hl.num_tokens, hl.embd_size, sum);
            } else if (cb_count % 20 == 0) {
                printf("[PROBE] cb#%llu num_tokens=%d embd_size=%d\n",
                       (unsigned long long)cb_count, hl.num_tokens, hl.embd_size);
            }
        }
        if (result->text && result->text[0]) printf("[TEXT] %s", result->text);
    } else if (state == RKLLM_RUN_FINISH) {
        printf("\n[PROBE] finish, total hidden callbacks=%llu\n", (unsigned long long)cb_count);
    } else if (state == RKLLM_RUN_ERROR) {
        printf("[PROBE] run error\n");
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "Usage: %s model_path max_new_tokens max_context_len\n", argv[0]);
        return 1;
    }
    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = argv[1];
    param.max_new_tokens = atoi(argv[2]);
    param.max_context_len = atoi(argv[3]);
    param.skip_special_token = true;
    param.extend_param.base_domain_id = 0;
    param.extend_param.embed_flash = 1;

    RKLLMCallback cb = {};
    cb.result_callback = callback;
    if (rkllm_init(&llmHandle, &param, &cb) != 0) { printf("init failed\n"); return 1; }
    printf("init ok\n");

    RKLLMInput in; memset(&in, 0, sizeof(in));
    in.input_type = RKLLM_INPUT_PROMPT;
    in.role = "user";
    in.prompt_input = (char *)"用一句话介绍你自己";

    RKLLMInferParam ip; memset(&ip, 0, sizeof(ip));
    ip.mode = RKLLM_INFER_GET_LAST_HIDDEN_LAYER;
    ip.keep_history = 0;

    printf("running with GET_LAST_HIDDEN_LAYER...\n");
    rkllm_run(llmHandle, &in, &ip, NULL);
    rkllm_destroy(llmHandle);
    return 0;
}
