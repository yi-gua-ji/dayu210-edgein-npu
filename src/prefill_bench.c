// E0: pure-text prefill throughput benchmark via RKLLM_INPUT_TOKEN.
// Usage: prefill_bench <model.rkllm> [N...]  (default N=64 128 256 512)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rkllm.h"

static float g_prefill_ms = -1;
static int g_prefill_tokens = -1;
static int g_gen_tokens = 0;

static int cb(RKLLMResult *result, void *userdata, LLMCallState state) {
    if (state == RKLLM_RUN_NORMAL || state == RKLLM_RUN_FINISH) {
        if (result->perf.prefill_tokens > 0) {
            g_prefill_ms = result->perf.prefill_time_ms;
            g_prefill_tokens = result->perf.prefill_tokens;
        }
        if (result->token_id >= 0) g_gen_tokens++;
    }
    return 0;
}

static int run_once(LLMHandle h, int n) {
    int32_t *ids = (int32_t *)malloc(n * sizeof(int32_t));
    for (int i = 0; i < n; i++) ids[i] = 100 + (i % 8000);  // no special tokens

    RKLLMInput in; memset(&in, 0, sizeof(in));
    in.role = "user";
    in.input_type = RKLLM_INPUT_TOKEN;
    in.token_input.input_ids = ids;
    in.token_input.n_tokens = n;

    RKLLMInferParam ip; memset(&ip, 0, sizeof(ip));
    ip.mode = RKLLM_INFER_GENERATE;
    ip.keep_history = 0;
    ip.max_new_tokens = 1;

    g_prefill_ms = -1; g_prefill_tokens = -1; g_gen_tokens = 0;
    int ret = rkllm_run(h, &in, &ip, NULL);
    free(ids);
    if (ret != 0) { printf("rkllm_run fail %d\n", ret); return 1; }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s model.rkllm [N...]\n", argv[0]); return 1; }
    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = argv[1];
    param.max_context_len = 4096;
    param.max_new_tokens = 1;
    param.skip_special_token = true;
    param.extend_param.base_domain_id = 0;
    param.extend_param.embed_flash = 1;
    RKLLMCallback cbk = {}; cbk.result_callback = cb;

    LLMHandle h = nullptr;
    if (rkllm_init(&h, &param, &cbk) != 0) { printf("rkllm_init fail\n"); return 1; }
    printf("MODEL %s\n", argv[1]); fflush(stdout);

    for (int a = 2; a < argc; a++) {
        int n = atoi(argv[a]);
        run_once(h, n);  // warmup
        double sum = 0, tok = 0;
        for (int k = 0; k < 3; k++) {
            if (run_once(h, n)) return 1;
            if (g_prefill_ms > 0) { sum += g_prefill_ms; tok += g_prefill_tokens; }
        }
        if (tok > 0) {
            double avg = sum / 3.0;
            printf("  N=%3d  prefill=%.1f ms  tokens=%.0f  %.1f tok/s\n",
                   n, avg, tok / 3.0, (tok / 3.0) / (avg / 1000.0));
        } else {
            printf("  N=%3d  no perf stat\n", n);
        }
        fflush(stdout);
    }
    rkllm_destroy(h);
    return 0;
}
