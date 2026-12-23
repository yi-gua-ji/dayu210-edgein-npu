// vision_llm_server: TCP control server for the DAYU210 NPU demo.
// Usage: vision_llm_server <vision.rknn> <model.rkllm> <port> [audio.rknn]
// Protocol (line based, then raw payload):
//   LOAD <nbytes>\n<fp32 pixel data>   -> OK | ERR ...
//   ASK <question>\n                   -> VTIME <ms>\n (if vision ran) ANS <text>\n ATIME <ms>\n
//   FOLLOW <question>\n                -> ANS <text>\n ATIME <ms>\n
//   AUDIO <nbytes>\n<fp32 mel data>    -> VTIME <ms>\n ANS <text>\n ATIME <ms>\n
//   CLEAR\n                            -> OK
//   BYE\n                              -> close
#include <string.h>
#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>
#include <cmath>
#include <string>
#include <vector>
#include "rknn_api.h"
#include "rkllm.h"
#include <chrono>
#include <csignal>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

using namespace std;
static LLMHandle llmHandle = nullptr;
static rknn_context rctx = 0, actx = 0;
static rknn_tensor_mem *in_mem = nullptr, *out_mem = nullptr, *a_in = nullptr, *a_out = nullptr;
static rknn_tensor_attr a_in_attr, a_out_attr;
static int N = 0, D = 1536, NTOK = 0, EDIM = 2048, AN = 0, ATOK = 0, side = 0;
static vector<float> pixels, img_vec, a_vec;
static bool dirty = true, kv_has_image = false, kv_cleared = false;
static int keep_history = 1;

// Clear RKLLM KV at most once per rebuild cycle: repeated clear_kv_cache calls
// within one cycle (e.g. CLEAR then JOINT-dirty) destabilize the RKNPU driver.
static void clear_kv_once(const char *where)
{
    if (kv_cleared) return;
    rkllm_clear_kv_cache(llmHandle, 1, nullptr, nullptr);
    usleep(100000);  // let RKNPU drain before next rknn_run
    kv_cleared = true;
    printf("clear_kv: %s\n", where); fflush(stdout);
}
static string last_answer;

static int sock_cb_ctx = 0;  // fd to stream answers to, 0 = stdout
static RKLLMPerfStat g_perf = {};

static void send_line(int fd, const string &s);

static int llm_cb(RKLLMResult *result, void *userdata, LLMCallState state)
{
    if (state == RKLLM_RUN_NORMAL && result->text) {
        last_answer += result->text;
        if (sock_cb_ctx) { string t = result->text; send(sock_cb_ctx, t.data(), t.size(), 0); }
        else printf("%s", result->text);
    } else if (state == RKLLM_RUN_FINISH && result) {
        g_perf = result->perf;
    }
    return 0;
}

static void send_perf(int fd);

static void send_perf(int fd)
{
    char pbuf[192];
    snprintf(pbuf, sizeof(pbuf), "PERF prefill=%.0fms/%dtok gen=%.0fms/%dtok mem=%.0fMB",
             g_perf.prefill_time_ms, g_perf.prefill_tokens,
             g_perf.generate_time_ms, g_perf.generate_tokens, g_perf.memory_usage_mb);
    send_line(fd, pbuf);
}

static void log_nn_perf(rknn_context ctx, const char *tag)
{
    rknn_perf_detail det;
    memset(&det, 0, sizeof(det));
    if (rknn_query(ctx, RKNN_QUERY_PERF_DETAIL, &det, sizeof(det)) == RKNN_SUCC && det.perf_data)
        fprintf(stderr, "[NPPROF %s] %.*s\n", tag, (int)det.data_len, det.perf_data);
    fflush(stderr);
}

static long long ms_since(chrono::high_resolution_clock::time_point t)
{
    return (long long)chrono::duration_cast<chrono::milliseconds>(
        chrono::high_resolution_clock::now() - t).count();
}

static void send_line(int fd, const string &s) { string o = s + "\n"; send(fd, o.data(), o.size(), 0); }

static bool recv_exact(int fd, void *buf, size_t n)
{
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, (char *)buf + got, n - got, 0);
        if (r <= 0) return false;
        got += r;
    }
    return true;
}

// returns answer length; fills vms if vision encoded
static void run_ask(int fd, const string &question, bool text_only, bool allow_vision,
                    bool force_text, long long *vms_out)
{
    long long vms = -1;
    bool use_text = text_only || force_text;
    last_answer.clear();
    sock_cb_ctx = 0;   // accumulate only; raw streaming would break line framing

    if (!use_text && dirty) {
        // Clear KV once before re-injecting a fresh vision embedding: a prior
        // AUDIO-only turn leaves KV history while kv_has_image stays false.
        clear_kv_once("vision rebuild (run_ask)");
        memcpy(in_mem->virt_addr, pixels.data(), N * D * 4);
        auto v0 = chrono::high_resolution_clock::now();
        rknn_run(rctx, NULL);
        usleep(100000);  // drain RKNPU queue before RKLLM prefill
        vms = ms_since(v0);
        memcpy(img_vec.data(), out_mem->virt_addr, NTOK * EDIM * 4);
        dirty = false;
        if (vms_out) *vms_out = vms;
    } else if (!use_text && !dirty && kv_has_image && keep_history == 1) {
        use_text = true;   // fast path: screen unchanged & prefilled
    }

    if (vms_out && *vms_out >= 0) send_line(fd, "VTIME " + to_string(*vms_out));

    string prompt = use_text ? question : ("<image>" + question);
    RKLLMInput in; memset(&in, 0, sizeof(in));
    RKLLMInferParam ip; memset(&ip, 0, sizeof(ip));
    in.role = "user";
    if (use_text) {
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
    auto a0 = chrono::high_resolution_clock::now();
    rkllm_run(llmHandle, &in, &ip, NULL);
    kv_cleared = false;  // KV now contains a new turn
    send_perf(fd);
    send_line(fd, "ANS " + last_answer);
    send_line(fd, "ATIME " + to_string(ms_since(a0)));
    sock_cb_ctx = 0;
}

int main(int argc, char **argv)
{
    signal(SIGPIPE, SIG_IGN);  // client disconnect must not kill the server mid-inference
    if (argc < 4) { fprintf(stderr, "Usage: %s vision.rknn model.rkllm port [audio.rknn]\n", argv[0]); return 1; }
    const char *rknn_path = argv[1], *llm_path = argv[2];
    int port = atoi(argv[3]);
    const char *audio_path = (argc > 4) ? argv[4] : NULL;

    int ret = rknn_init(&rctx, (void *)rknn_path, 0, RKNN_FLAG_COLLECT_PERF_MASK, NULL);
    if (ret < 0) { printf("rknn_init fail %d\n", ret); return 1; }
    rknn_set_core_mask(rctx, RKNN_NPU_CORE_0_1_2);
    rknn_tensor_attr in_attr, out_attr;
    in_attr.index = 0; rknn_query(rctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));
    out_attr.index = 0; rknn_query(rctx, RKNN_QUERY_OUTPUT_ATTR, &out_attr, sizeof(out_attr));
    N = (int)in_attr.dims[0]; NTOK = (int)out_attr.dims[0];
    side = (int)lround(sqrt((double)N) * 16.0);
    printf("vision: [%d,%d] -> [%d,%d], image %dx%d\n", N, D, NTOK, EDIM, side, side);
    in_mem = rknn_create_mem(rctx, N * D * 4);
    out_mem = rknn_create_mem(rctx, NTOK * EDIM * 4);
    in_attr.type = RKNN_TENSOR_FLOAT32; out_attr.type = RKNN_TENSOR_FLOAT32;
    rknn_set_io_mem(rctx, in_mem, &in_attr);
    rknn_set_io_mem(rctx, out_mem, &out_attr);
    pixels.resize(N * D, 0.f);
    img_vec.resize(NTOK * EDIM);

    if (audio_path && audio_path[0]) {
        if (rknn_init(&actx, (void *)audio_path, 0, RKNN_FLAG_COLLECT_PERF_MASK, NULL) < 0) { printf("audio rknn_init fail\n"); return 1; }
        rknn_set_core_mask(actx, RKNN_NPU_CORE_0_1_2);
        rknn_tensor_attr &ai = a_in_attr, &ao = a_out_attr;
        ai.index = 0; rknn_query(actx, RKNN_QUERY_INPUT_ATTR, &ai, sizeof(ai));
        ao.index = 0; rknn_query(actx, RKNN_QUERY_OUTPUT_ATTR, &ao, sizeof(ao));
        AN = (int)ai.dims[2]; ATOK = (int)ao.dims[0];
        int amel = (int)ai.dims[1];
        a_in = rknn_create_mem(actx, AN * amel * 4);
        a_out = rknn_create_mem(actx, ATOK * EDIM * 4);
        ai.type = RKNN_TENSOR_FLOAT32; ao.type = RKNN_TENSOR_FLOAT32;
        rknn_set_io_mem(actx, a_in, &ai);
        rknn_set_io_mem(actx, a_out, &ao);
        a_vec.resize(ATOK * EDIM);
        printf("audio: mel %d -> %d tokens\n", AN, ATOK);
    }

    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = llm_path;
    param.max_new_tokens = 128;
    param.max_context_len = 4096;
    param.skip_special_token = true;
    param.extend_param.base_domain_id = 0;
    param.extend_param.embed_flash = 1;
    RKLLMCallback cb = {}; cb.result_callback = llm_cb;
    if (rkllm_init(&llmHandle, &param, &cb) != 0) { printf("rkllm init fail\n"); return 1; }
    printf("models resident, listening on %d\n", port);
    fflush(stdout);

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1; setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr = {}; addr.sin_family = AF_INET; addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(port);
    if (bind(sfd, (sockaddr *)&addr, sizeof(addr)) < 0 || listen(sfd, 2) < 0) { printf("bind fail\n"); return 1; }

    while (true) {
        int fd = accept(sfd, NULL, NULL);
        if (fd < 0) continue;
        printf("client connected\n"); fflush(stdout);
        send_line(fd, "READY " + to_string(N) + " " + to_string(NTOK) + " " + to_string(side)
                        + (actx ? (" AUDIO " + to_string(AN) + " " + to_string(ATOK)) : ""));
        char cmdbuf[2048];
        while (true) {
            // read a line
            size_t len = 0;
            bool ok = true;
            while (len < sizeof(cmdbuf) - 1) {
                char c;
                if (!recv_exact(fd, &c, 1)) { ok = false; break; }
                if (c == '\n') break;
                cmdbuf[len++] = c;
            }
            if (!ok) break;
            cmdbuf[len] = 0;
            string cmd = cmdbuf;
            if (cmd.rfind("LOAD ", 0) == 0) {
                long nb = atol(cmd.c_str() + 5);
                if (nb != (long)(N * D * 4)) { send_line(fd, "ERR bad size " + to_string(nb)); continue; }
                if (!recv_exact(fd, in_mem->virt_addr, nb)) break;
                memcpy(pixels.data(), in_mem->virt_addr, nb);
                dirty = true;
                send_line(fd, "OK loaded");
            } else if (cmd.rfind("ASK ", 0) == 0) {
                long long vms = -1;
                run_ask(fd, cmd.c_str() + 4, false, true, false, &vms);
            } else if (cmd.rfind("FOLLOW ", 0) == 0) {
                run_ask(fd, cmd.c_str() + 7, true, false, true, nullptr);
            } else if (cmd.rfind("JOINT ", 0) == 0) {
                // joint vision+audio: "JOINT <melbytes> <question>\n" + mel payload; requires image loaded
                if (!actx) { send_line(fd, "ERR no audio model"); continue; }
                size_t sp = cmd.find(' ', 6);
                if (sp == string::npos) { send_line(fd, "ERR usage"); continue; }
                long nb = atol(cmd.substr(6, sp - 6).c_str());
                string q = cmd.substr(sp + 1);
                if (nb != (long)(AN * a_in_attr.dims[1] * 4)) { send_line(fd, "ERR bad mel size"); continue; }
                if (!recv_exact(fd, a_in->virt_addr, nb)) break;
                auto v0 = chrono::high_resolution_clock::now();
                rknn_run(actx, NULL);
                usleep(100000);  // drain RKNPU queue before RKLLM prefill
                memcpy(a_vec.data(), a_out->virt_addr, ATOK * EDIM * 4);
                long long vms = ms_since(v0);
                send_line(fd, "VTIME " + to_string(vms));
                log_nn_perf(actx, "audio-joint");
                // vision: encode if dirty, else reuse cached embeddings
                bool include_image = !(kv_has_image && !dirty);
                if (dirty) {
                    // Clear KV once before re-injecting vision in JOINT as well.
                    clear_kv_once("vision rebuild (joint)");
                    memcpy(in_mem->virt_addr, pixels.data(), N * D * 4);
                    auto vv0 = chrono::high_resolution_clock::now();
                    rknn_run(rctx, NULL);
                    usleep(100000);  // drain RKNPU queue before RKLLM prefill
                    memcpy(img_vec.data(), out_mem->virt_addr, NTOK * EDIM * 4);
                    dirty = false;
                    send_line(fd, "VTIME2 " + to_string(ms_since(vv0)));
                    log_nn_perf(rctx, "vision");
                }
                string prompt = include_image ? ("<image><audio>" + q) : ("<audio>" + q);
                last_answer.clear(); sock_cb_ctx = 0;
                RKLLMInput in; memset(&in, 0, sizeof(in));
                RKLLMInferParam ip; memset(&ip, 0, sizeof(ip));
                in.role = "user";
                in.input_type = RKLLM_INPUT_MULTIMODAL;
                in.multimodal_input.prompt = (char *)prompt.c_str();
                if (include_image) {
                    in.multimodal_input.image.image_embed = img_vec.data();
                    in.multimodal_input.image.n_image_tokens = NTOK;
                    in.multimodal_input.image.n_image = 1;
                    in.multimodal_input.image.image_start = "<|vision_start|>";
                    in.multimodal_input.image.image_end = "<|vision_end|>";
                    in.multimodal_input.image.image_content = "<|image_pad|>";
                    in.multimodal_input.image.image_height = side;
                    in.multimodal_input.image.image_width = side;
                    kv_has_image = (keep_history == 1);
                } // else: screen already in KV, only append audio tokens
                in.multimodal_input.audio.audio_embed = a_vec.data();
                in.multimodal_input.audio.n_audio_tokens = ATOK;
                in.multimodal_input.audio.n_audio = 1;
                in.multimodal_input.audio.audio_start = "<|audio_start|>";
                in.multimodal_input.audio.audio_end = "<|audio_end|>";
                in.multimodal_input.audio.audio_content = "<|audio_pad|>";
                ip.mode = RKLLM_INFER_GENERATE;
                ip.keep_history = keep_history;
                auto a0 = chrono::high_resolution_clock::now();
                rkllm_run(llmHandle, &in, &ip, NULL);
                kv_cleared = false;  // KV now contains a new turn
                send_perf(fd);
                sock_cb_ctx = 0;
                send_line(fd, "ANS " + last_answer);
                send_line(fd, "ATIME " + to_string(ms_since(a0)));
            } else if (cmd.rfind("AUDIO ", 0) == 0) {
                if (!actx) { send_line(fd, "ERR no audio model"); continue; }
                // "AUDIO <melbytes> [question]\n" + payload; default question echoes speech
                size_t sp = cmd.find(' ', 6);
                long nb = atol(cmd.c_str() + 6);
                string q = (sp == string::npos) ? "我说了什么？请直接回答。" : cmd.substr(sp + 1);
                if (nb != (long)(AN * a_in_attr.dims[1] * 4)) { send_line(fd, "ERR bad mel size"); continue; }
                if (!recv_exact(fd, a_in->virt_addr, nb)) break;
                auto v0 = chrono::high_resolution_clock::now();
                rknn_run(actx, NULL);
                usleep(100000);  // drain RKNPU queue before RKLLM prefill
                memcpy(a_vec.data(), a_out->virt_addr, ATOK * EDIM * 4);
                long long vms = ms_since(v0);
                send_line(fd, "VTIME " + to_string(vms));
                log_nn_perf(actx, "audio");
                string prompt = "<audio>" + q;
                last_answer.clear(); sock_cb_ctx = 0;
                RKLLMInput in; memset(&in, 0, sizeof(in));
                RKLLMInferParam ip; memset(&ip, 0, sizeof(ip));
                in.role = "user";
                in.input_type = RKLLM_INPUT_MULTIMODAL;
                in.multimodal_input.prompt = (char *)prompt.c_str();
                in.multimodal_input.audio.audio_embed = a_vec.data();
                in.multimodal_input.audio.n_audio_tokens = ATOK;
                in.multimodal_input.audio.n_audio = 1;
                in.multimodal_input.audio.audio_start = "<|audio_start|>";
                in.multimodal_input.audio.audio_end = "<|audio_end|>";
                in.multimodal_input.audio.audio_content = "<|audio_pad|>";
                ip.mode = RKLLM_INFER_GENERATE;
                ip.keep_history = keep_history;
                auto a0 = chrono::high_resolution_clock::now();
                rkllm_run(llmHandle, &in, &ip, NULL);
                kv_cleared = false;  // KV now contains a new turn
                sock_cb_ctx = 0;
                send_line(fd, "ANS " + last_answer);
                send_line(fd, "ATIME " + to_string(ms_since(a0)));
            } else if (cmd == "CLEAR") {
                clear_kv_once("CLEAR");
                kv_has_image = false; dirty = true;
                send_line(fd, "OK cleared");
            } else if (cmd == "PREFILL") {
                // Warm up visual KV before the user speaks: encode the dirty image
                // and run a 1-token prefill so a later question only appends its tokens.
                if (dirty || !kv_has_image) {
                    clear_kv_once("PREFILL");
                    memcpy(in_mem->virt_addr, pixels.data(), N * D * 4);
                    auto v0 = chrono::high_resolution_clock::now();
                    rknn_run(rctx, NULL);
                    usleep(100000);
                    memcpy(img_vec.data(), out_mem->virt_addr, NTOK * EDIM * 4);
                    dirty = false;
                    send_line(fd, "VTIME " + to_string(ms_since(v0)));
                    string prompt = "<image>。";
                    last_answer.clear(); sock_cb_ctx = 0;
                    RKLLMInput in; memset(&in, 0, sizeof(in));
                    RKLLMInferParam ip; memset(&ip, 0, sizeof(ip));
                    in.role = "user";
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
                    ip.mode = RKLLM_INFER_GENERATE;
                    ip.keep_history = keep_history;
                    ip.max_new_tokens = 1;
                    auto a0 = chrono::high_resolution_clock::now();
                    rkllm_run(llmHandle, &in, &ip, NULL);
                    kv_cleared = false;
                    kv_has_image = (keep_history == 1);
                    send_line(fd, "OK prefill " + to_string(ms_since(a0)));
                } else {
                    send_line(fd, "OK cached");
                }
            } else if (cmd == "BYE") {
                break;
            } else {
                send_line(fd, "ERR unknown cmd");
            }
        }
        close(fd);
        printf("client disconnected\n"); fflush(stdout);
    }
    return 0;
}
