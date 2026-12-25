// E7.3: CPU DecisionHead inference (matches edgeinstant/runtime/decision.py).
// Usage: e73_decision <e73_data_dir>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define TAPS 6
#define INW 4096
#define PROJ 24
#define MIXIN 154
#define HID 48
#define NOUT 6

static float *load_f32(const char *dir, const char *name, size_t n) {
    char p[640]; snprintf(p, sizeof(p), "%s/%s.bin", dir, name);
    FILE *f = fopen(p, "rb"); if (!f) { printf("missing %s\n", p); exit(1); }
    float *a = (float *)malloc(n * sizeof(float));
    if (fread(a, sizeof(float), n, f) != n) { printf("short %s\n", p); exit(1); }
    fclose(f); return a;
}
static void linear(const float *x, const float *w, const float *b, float *y, int in, int out) {
    for (int o = 0; o < out; o++) {
        float s = b ? b[o] : 0.0f;
        for (int i = 0; i < in; i++) s += x[i] * w[o * in + i];
        y[o] = s;
    }
}
static inline float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f)); }
static void softmax3(const float *in, float *out) {
    float mx = in[0] > in[1] ? in[0] : in[1]; if (in[2] > mx) mx = in[2];
    float e[3], s = 0;
    for (int i = 0; i < 3; i++) { e[i] = expf(in[i] - mx); s += e[i]; }
    for (int i = 0; i < 3; i++) out[i] = e[i] / s;
}

static void rms_norm(const float *x, int n, float *y) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / n + 1e-6f);
    for (int i = 0; i < n; i++) y[i] = x[i] * inv;
}
// position_features: hidden [3 timepoints][3 layers][2048] -> pf [6 taps][4096]
static void position_features(const float *hidden, float *pf) {
    float a[2048], diff[2048];
    for (int t = 0; t < 2; t++) {
        for (int l = 0; l < 3; l++) {
            const float *h = hidden + ((size_t)t * 3 + l) * 2048;
            const float *first = hidden + ((size_t)2 * 3 + l) * 2048;
            rms_norm(h, 2048, pf + ((size_t)(t * 3 + l)) * 4096);
            for (int i = 0; i < 2048; i++) diff[i] = h[i] - first[i];
            rms_norm(diff, 2048, pf + ((size_t)(t * 3 + l)) * 4096 + 2048);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <e73_data_dir>\n", argv[0]); return 1; }
    const char *d = argv[1];
    float *pf = (float *)malloc((size_t)TAPS * INW * sizeof(float));
    char p[640]; snprintf(p, sizeof(p), "%s/hidden.bin", d);
    FILE *hf = fopen(p, "rb");
    if (hf) {
        float *hidden = (float *)malloc((size_t)3 * 3 * 2048 * sizeof(float));
        if (fread(hidden, sizeof(float), 3 * 3 * 2048, hf) != 3 * 3 * 2048) { printf("short hidden\n"); return 1; }
        fclose(hf);
        position_features(hidden, pf);
        float *ref_pf = load_f32(d, "pf", (size_t)TAPS * INW);
        float md = 0;
        for (size_t i = 0; i < (size_t)TAPS * INW; i++) {
            float e = fabsf(pf[i] - ref_pf[i]); if (e > md) md = e;
        }
        printf("E73 position_features maxdiff=%.8f\n", md);
        free(ref_pf); free(hidden);
    } else {
        free(pf); pf = load_f32(d, "pf", (size_t)TAPS * INW);
    }
    float *state = load_f32(d, "state", 10);
    float *temp = load_f32(d, "temperature", 2);
    float pw[TAPS][PROJ], pb[TAPS][PROJ];
    for (int i = 0; i < TAPS; i++) {
        char n[64];
        snprintf(n, sizeof(n), "projections_%d_weight", i);
        float *w = load_f32(d, n, (size_t)PROJ * INW);
        snprintf(n, sizeof(n), "projections_%d_bias", i);
        float *b = load_f32(d, n, PROJ);
        linear(pf + (size_t)i * INW, w, b, pw[i], INW, PROJ);
        free(w); free(b);
    }
    float st[10];
    for (int i = 0; i < 8; i++) st[i] = state[i];
    st[8] = log1pf(state[8]);
    st[9] = state[9] / 50.0f;
    float mix[MIXIN];
    for (int i = 0; i < TAPS; i++) memcpy(mix + i * PROJ, pw[i], PROJ * sizeof(float));
    memcpy(mix + TAPS * PROJ, st, 10 * sizeof(float));
    float *w0 = load_f32(d, "mixer_0_weight", (size_t)HID * MIXIN);
    float *b0 = load_f32(d, "mixer_0_bias", HID);
    float *w2 = load_f32(d, "mixer_2_weight", (size_t)NOUT * HID);
    float *b2 = load_f32(d, "mixer_2_bias", NOUT);
    float h[HID], logits[NOUT];
    linear(mix, w0, b0, h, MIXIN, HID);
    for (int i = 0; i < HID; i++) h[i] = gelu(h[i]);
    linear(h, w2, b2, logits, HID, NOUT);
    for (int pb = 0; pb < 2; pb++) {
        float out[3], probs[3];
        for (int i = 0; i < 3; i++) out[i] = logits[pb * 3 + i] / temp[pb];
        softmax3(out, probs);
        printf("C playback=%d logits=%.6f,%.6f,%.6f probs=%.6f,%.6f,%.6f\n",
               pb, logits[pb*3], logits[pb*3+1], logits[pb*3+2], probs[0], probs[1], probs[2]);
        char n[64];
        snprintf(n, sizeof(n), "c_logits%d.bin", pb);
        FILE *f = fopen(n, "wb"); if (f) { fwrite(logits + pb * 3, sizeof(float), 3, f); fclose(f); }
        snprintf(n, sizeof(n), "c_probs%d.bin", pb);
        f = fopen(n, "wb"); if (f) { fwrite(probs, sizeof(float), 3, f); fclose(f); }
    }
    return 0;
}
