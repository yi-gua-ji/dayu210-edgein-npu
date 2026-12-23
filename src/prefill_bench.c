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

static int g_dbg = 0;
static int cb(RKLLMResult *result, void *userdata, LLMCallState state) {
    if (!g_dbg) {
        g_dbg = 1;
        printf("  cb state=%d prefill_tokens=%d prefill_ms=%.1f gen_tokens=%d gen_ms=%.1f text='%s'\n",
               state, result->perf.prefill_tokens, result->perf.prefill_time_ms,
               result->perf.generate_tokens, result->perf.generate_time_ms,
               result->text ? result->text : "");
        fflush(stdout);
    }
    if (state == RKLLM_RUN_NORMAL || state == RKLLM_RUN_FINISH) {
        if (result->perf.prefill_tokens > 0) {
            g_prefill_ms = result->perf.prefill_time_ms;
            g_prefill_tokens = result->perf.prefill_tokens;
        }
        if (result->token_id >= 0) g_gen_tokens++;
    }
    return 0;
}

static double g_last_ms = -1;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static int g_prompt_mode = 0;
static int g_seq = 0;  // vary input each run to defeat KV-cache prefix reuse

static int run_once(LLMHandle h, int n) {
    g_seq++;
    if (g_prompt_mode) {
        char *p = (char *)malloc(n * 3 + 1);
        for (int i = 0; i < n; i++) {
            // vary first token each call: "中" / "文" / "国"
            const char *ch = (i == 0 && g_seq % 3 == 1) ? "\xe6\x96\x87"
                           : (i == 0 && g_seq % 3 == 2) ? "\xe5\x9b\xbd"
                           : "\xe4\xb8\xad";
            memcpy(p + i * 3, ch, 3);
        }
        p[n * 3] = 0;
        RKLLMInput in; memset(&in, 0, sizeof(in));
        in.role = "user";
        in.input_type = RKLLM_INPUT_PROMPT;
        in.prompt_input = p;
        RKLLMInferParam ip; memset(&ip, 0, sizeof(ip));
        ip.mode = RKLLM_INFER_GENERATE;
        ip.keep_history = 0;
        ip.max_new_tokens = 1;
        g_prefill_ms = -1; g_prefill_tokens = -1; g_gen_tokens = 0;
        double t0 = now_ms();
        int ret = rkllm_run(h, &in, &ip, NULL);
        g_last_ms = now_ms() - t0;
        free(p);
        if (ret != 0) { printf("rkllm_run(prompt) fail %d\n", ret); return 1; }
        return 0;
    }
    int32_t *ids = (int32_t *)malloc(n * sizeof(int32_t));
    for (int i = 0; i < n; i++) ids[i] = 100 + ((i + g_seq * 7919) % 8000);  // no special tokens, unique prefix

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
    double t0 = now_ms();
    int ret = rkllm_run(h, &in, &ip, NULL);
    g_last_ms = now_ms() - t0;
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
    int start_arg = 2;
    if (argc > 2 && strcmp(argv[2], "prompt") == 0) { g_prompt_mode = 1; start_arg = 3; }

    for (int a = start_arg; a < argc; a++) {
        int n = atoi(argv[a]);
        run_once(h, n);  // warmup
        double sum = 0, sum_perf = 0;
        int perf_cnt = 0;
        for (int k = 0; k < 3; k++) {
            if (run_once(h, n)) return 1;
            sum += g_last_ms;
            if (g_prefill_ms > 0) { sum_perf += g_prefill_ms; perf_cnt++; }
        }
        double avg = sum / 3.0;
        printf("  N=%3d  wall=%.1f ms  %.1f tok/s  gen=%d", n, avg, n / (avg / 1000.0), g_gen_tokens);
        if (perf_cnt) printf("  perf=%.1f ms  %.1f tok/s", sum_perf / perf_cnt,
                             (double)n / (sum_perf / perf_cnt / 1000.0));
        printf("\n");
        fflush(stdout);
    }
    rkllm_destroy(h);
    return 0;
}
