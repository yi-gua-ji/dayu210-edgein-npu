// P2: resident vision+LLM assistant with screen-change detection and KV reuse.
// Usage: vision_llm_demo <vision.rknn> <model.rkllm> [script.txt] [history01]
// Script/stdin commands:
//   load <pixels.bin>   load new screen frame (marks change; N=(side/16)^2, side multiple of 32)
//   prefetch            encode current frame now (idle-time work)
//   ask <question>      answer about the screen (auto: reuse KV context if unchanged, else rebuild)
//   ask! <question>     force text-only round
//   clear               clear KV cache
//   exit                quit
#include <string.h>
#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>
#include <cmath>
#include <string>
#include <vector>
#include <iostream>
#include "rknn_api.h"
#include "rkllm.h"
#include <chrono>

using namespace std;
LLMHandle llmHandle = nullptr;

static int llm_cb(RKLLMResult *result, void *userdata, LLMCallState state)
{
    if (state == RKLLM_RUN_NORMAL && result->text) printf("%s", result->text);
    else if (state == RKLLM_RUN_FINISH) printf("\n");
    else if (state == RKLLM_RUN_ERROR) printf("[llm error]\n");
    return 0;
}

static long long ms_since(chrono::high_resolution_clock::time_point t)
{
    return (long long)chrono::duration_cast<chrono::milliseconds>(
        chrono::high_resolution_clock::now() - t).count();
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "Usage: %s vision.rknn model.rkllm [script.txt] [history01]\n", argv[0]); return 1; }
    const char *rknn_path = argv[1], *llm_path = argv[2];
    int keep_history = (argc > 4) ? atoi(argv[4]) : 1;
    const int D = 1536, EDIM = 2048;

    // ---- vision model (resident) ----
    rknn_context rctx;
    int ret = rknn_init(&rctx, (void *)rknn_path, 0, 0, NULL);
    if (ret < 0) { printf("rknn_init fail %d\n", ret); return 1; }
    rknn_set_core_mask(rctx, RKNN_NPU_CORE_0_1_2);
    rknn_tensor_attr in_attr, out_attr;
    in_attr.index = 0; rknn_query(rctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));
    out_attr.index = 0; rknn_query(rctx, RKNN_QUERY_OUTPUT_ATTR, &out_attr, sizeof(out_attr));
    int N = (int)in_attr.dims[0];
    int NTOK = (int)out_attr.dims[0];
    int side = (int)lround(sqrt((double)N) * 16.0);
    printf("rknn in [%d,%d] out [%d,%d] (image %dx%d, 3-core)\n",
           N, D, NTOK, EDIM, side, side);

    rknn_tensor_mem *in_mem = rknn_create_mem(rctx, N * D * 4);
    rknn_tensor_mem *out_mem = rknn_create_mem(rctx, NTOK * EDIM * 4);
    in_attr.type = RKNN_TENSOR_FLOAT32;
    out_attr.type = RKNN_TENSOR_FLOAT32;
    rknn_set_io_mem(rctx, in_mem, &in_attr);
    rknn_set_io_mem(rctx, out_mem, &out_attr);
    vector<float> pixels(N * D, 0.f);
    vector<float> img_vec(NTOK * EDIM);
    bool dirty = true;          // frame changed, embeddings stale
    bool kv_has_image = false;  // current image prefilled into KV

    // ---- think model (resident) ----
    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = llm_path;
    param.max_new_tokens = 128;
    param.max_context_len = 4096;
    param.skip_special_token = true;
    param.extend_param.base_domain_id = 0;
    param.extend_param.embed_flash = 1;
    RKLLMCallback cb = {};
    cb.result_callback = llm_cb;
    if (rkllm_init(&llmHandle, &param, &cb) != 0) { printf("rkllm init fail\n"); return 1; }
    printf("models resident. history=%d\n", keep_history);

    // ---- optional audio encoder context ----
    rknn_context actx = 0;
    int AN = 0, ATOK = 0;
    rknn_tensor_mem *a_in = nullptr, *a_out = nullptr;
    rknn_tensor_attr a_in_attr, a_out_attr;
    vector<float> a_vec;
    if (argc > 6 && string(argv[6]).size()) {
        int aret = rknn_init(&actx, (void *)argv[6], 0, 0, NULL);
        if (aret < 0) { printf("audio rknn_init fail %d\n", aret); return 1; }
        rknn_set_core_mask(actx, RKNN_NPU_CORE_0_1_2);
        a_in_attr.index = 0; rknn_query(actx, RKNN_QUERY_INPUT_ATTR, &a_in_attr, sizeof(a_in_attr));
        a_out_attr.index = 0; rknn_query(actx, RKNN_QUERY_OUTPUT_ATTR, &a_out_attr, sizeof(a_out_attr));
        AN = (int)a_in_attr.dims[2];           // mel frames
        ATOK = (int)a_out_attr.dims[0];
        a_in = rknn_create_mem(actx, AN * a_in_attr.dims[1] * 4);
        a_out = rknn_create_mem(actx, ATOK * EDIM * 4);
        a_in_attr.type = RKNN_TENSOR_FLOAT32;
        a_out_attr.type = RKNN_TENSOR_FLOAT32;
        rknn_set_io_mem(actx, a_in, &a_in_attr);
        rknn_set_io_mem(actx, a_out, &a_out_attr);
        a_vec.resize(ATOK * EDIM);
        printf("audio encoder ready: mel %d frames -> %d tokens\n", AN, ATOK);
    }

    string line;
    int round = 0;
    FILE *qf = (argc > 3 && string(argv[3]).find(".txt") != string::npos) ? fopen(argv[3], "rb") : NULL;
    vector<string> qs;
    if (qf) {
        char buf[1024];
        while (fgets(buf, sizeof(buf), qf)) {
            string s(buf);
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
            if (!s.empty() && s != "exit") qs.push_back(s);
        }
        fclose(qf);
    }
    size_t qi = 0;
    while (true) {
        printf("\ncmd> ");
        fflush(stdout);
        if (qf) {
            if (qi >= qs.size()) break;
            line = qs[qi++];
            printf("%s", line.c_str());
        } else {
            if (!getline(cin, line)) break;
            if (line == "exit") break;
        }
        ++round;

        // ---- audioask <mel.bin>: encode spoken audio, ask what was said ----
        if (line.rfind("audioask ", 0) == 0 && actx) {
            string bin = line.substr(9);
            FILE *af = fopen(bin.c_str(), "rb");
            if (!af) { printf("cannot open %s\n", bin.c_str()); continue; }
            fread(a_in->virt_addr, 4, AN * a_in_attr.dims[1], af);
            fclose(af);
            auto a0v = chrono::high_resolution_clock::now();
            rknn_run(actx, NULL);
            memcpy(a_vec.data(), a_out->virt_addr, ATOK * EDIM * 4);
            printf("[audio %lld ms] ", ms_since(a0v));

            string aprompt = "<audio>我说了什么？请直接回答。";
            RKLLMInput ain; memset(&ain, 0, sizeof(ain));
            RKLLMInferParam aip; memset(&aip, 0, sizeof(aip));
            ain.role = "user";
            ain.input_type = RKLLM_INPUT_MULTIMODAL;
            ain.multimodal_input.prompt = (char *)aprompt.c_str();
            ain.multimodal_input.audio.audio_embed = a_vec.data();
            ain.multimodal_input.audio.n_audio_tokens = ATOK;
            ain.multimodal_input.audio.n_audio = 1;
            ain.multimodal_input.audio.audio_start = "<|audio_start|>";
            ain.multimodal_input.audio.audio_end = "<|audio_end|>";
            ain.multimodal_input.audio.audio_content = "<|audio_pad|>";
            aip.mode = RKLLM_INFER_GENERATE;
            aip.keep_history = keep_history;
            printf("robot: ");
            fflush(stdout);
            auto a0 = chrono::high_resolution_clock::now();
            rkllm_run(llmHandle, &ain, &aip, NULL);
            printf("[answer %lld ms]\n", ms_since(a0));
            continue;
        }

        // ---- commands ----
        if (line.rfind("load ", 0) == 0) {
            string bin = line.substr(5);
            FILE *pf = fopen(bin.c_str(), "rb");
            if (!pf) { printf("cannot open %s\n", bin.c_str()); continue; }
            fseek(pf, 0, SEEK_END); long fsz = ftell(pf); fseek(pf, 0, SEEK_SET);
            if (fsz != (long)(N * D * 4)) { printf("bad size %ld (need %d)\n", fsz, N * D * 4); fclose(pf); continue; }
            if (fread(pixels.data(), 4, pixels.size(), pf) != pixels.size()) { fclose(pf); continue; }
            fclose(pf);
            dirty = true;
            printf("[screen change detected -> context rebuild on next ask]\n");
            continue;
        }
        if (line == "clear") {
            rkllm_clear_kv_cache(llmHandle, 1, nullptr, nullptr);
            kv_has_image = false;
            dirty = true;
            printf("[kv cleared]\n");
            continue;
        }
        if (line == "prefetch") {
            if (!dirty) { printf("[frame unchanged, encode skipped]\n"); continue; }
            memcpy(in_mem->virt_addr, pixels.data(), N * D * 4);
            auto v0 = chrono::high_resolution_clock::now();
            rknn_run(rctx, NULL);
            memcpy(img_vec.data(), out_mem->virt_addr, NTOK * EDIM * 4);
            dirty = false;
            printf("[prefetch encoded in %lld ms]\n", ms_since(v0));
            continue;
        }

        // ---- ask ----
        bool text_only = !line.empty() && line[0] == '!';
        if (line.rfind("ask", 0) == 0) line = line.substr(3);
        if (!line.empty() && line[0] == ' ') line = line.substr(1);
        if (text_only && !line.empty() && line[0] == '!') line = line.substr(1);
        long long vms = -1;
        bool need_encode = !text_only && dirty;
        bool fast_append = false;

        if (!text_only && !dirty && kv_has_image && keep_history == 1) {
            // screen unchanged & already prefilled: answer as text append (fast path)
            text_only = true;
            fast_append = true;
        }

        if (need_encode) {
            if (kv_has_image) rkllm_clear_kv_cache(llmHandle, 1, nullptr, nullptr);
            memcpy(in_mem->virt_addr, pixels.data(), N * D * 4);
            auto v0 = chrono::high_resolution_clock::now();
            rknn_run(rctx, NULL);
            vms = ms_since(v0);
            memcpy(img_vec.data(), out_mem->virt_addr, NTOK * EDIM * 4);
            dirty = false;
            printf("[vision %lld ms] ", vms);
        }

        string prompt = text_only ? line : ("<image>" + line);
        RKLLMInput in; memset(&in, 0, sizeof(in));
        RKLLMInferParam ip; memset(&ip, 0, sizeof(ip));
        in.role = "user";
        if (text_only) {
            in.input_type = RKLLM_INPUT_PROMPT;
            in.prompt_input = (char *)prompt.c_str();
        } else {
            in.input_type = RKLLM_INPUT_MULTIMODAL;
            in.multimodal_input.prompt = (char *)prompt.c_str();
            in.multimodal_input.image.image_embed = img_vec.data();
            in.multimodal_input.image.n_image_tokens = NTOK;
            in.multimodal_input.image.n_image = 1;
            in.multimodal_input.image.image_start = "<|vision_start|>";
            in.multimodal_input.image.image_end = "<|vision_end|>";
            in.multimodal_input.image.image_content = "<|image_pad|>";
            in.multimodal_input.image.image_height = side;
            in.multimodal_input.image.image_width = side;
            kv_has_image = (keep_history == 1);
        }
        ip.mode = RKLLM_INFER_GENERATE;
        ip.keep_history = keep_history;

        printf("robot: ");
        fflush(stdout);
        auto a0 = chrono::high_resolution_clock::now();
        rkllm_run(llmHandle, &in, &ip, NULL);
        long long ams = ms_since(a0);
        printf("[round %d: vision %s, answer %lld ms%s]\n", round,
               vms < 0 ? "(text-only)" : to_string(vms).c_str(), ams,
               fast_append ? " FAST-APPEND" : "");
    }
    rkllm_destroy(llmHandle);
    rknn_destroy(rctx);
    return 0;
}
