// E7.3/7.4: DecisionHead CPU inference, matches edgeinstant/runtime/decision.py.
// hidden layout: [DT=3 captures: suffix, last_audio, first_audio][DL=3 layers][DHID=2048]
#ifndef E73_DECISION_H
#define E73_DECISION_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define DHID 2048
#define DL 3
#define DT 3
#define DP 24
#define DMIX 154
#define DH 48
#define DNOUT 6

typedef struct {
    float *pw[6], *pb[6], *m0w, *m0b, *m2w, *m2b, *temp;
} Dec;

static float *dec_rf(const char *dir, const char *name, size_t n) {
    char p[640]; snprintf(p, sizeof(p), "%s/%s.bin", dir, name);
    FILE *f = fopen(p, "rb"); if (!f) { printf("DEC missing %s\n", p); return NULL; }
    float *a = (float *)malloc(n * sizeof(float));
    if (fread(a, sizeof(float), n, f) != n) { fclose(f); free(a); return NULL; }
    fclose(f); return a;
}
static int dec_load(Dec *d, const char *dir) {
    memset(d, 0, sizeof(*d));
    char n[64];
    for (int i = 0; i < 6; i++) {
        snprintf(n, sizeof(n), "projections_%d_weight", i); d->pw[i] = dec_rf(dir, n, (size_t)DP * DHID);
        snprintf(n, sizeof(n), "projections_%d_bias", i);    d->pb[i] = dec_rf(dir, n, DP);
        if (!d->pw[i] || !d->pb[i]) return 1;
    }
    d->m0w = dec_rf(dir, "mixer_0_weight", (size_t)DH * DMIX);
    d->m0b = dec_rf(dir, "mixer_0_bias", DH);
    d->m2w = dec_rf(dir, "mixer_2_weight", (size_t)DNOUT * DH);
    d->m2b = dec_rf(dir, "mixer_2_bias", DNOUT);
    d->temp = dec_rf(dir, "temperature", 2);
    return (d->m0w && d->m0b && d->m2w && d->m2b && d->temp) ? 0 : 1;
}
static void dec_linear(const float *x, const float *w, const float *b, float *y, int in, int out) {
    for (int o = 0; o < out; o++) {
        float s = b ? b[o] : 0.0f;
        for (int i = 0; i < in; i++) s += x[i] * w[o * in + i];
        y[o] = s;
    }
}
static void dec_rms(const float *x, float *y) {
    float ss = 0; for (int i = 0; i < DHID; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / DHID + 1e-6f);
    for (int i = 0; i < DHID; i++) y[i] = x[i] * inv;
}
static inline float dec_gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f)); }

// Returns 3 probabilities for playback=0/1; action index 0/1/2 from argmax.
static void dec_run(const Dec *d, const float *hidden, const float *state, int playback, float *probs) {
    float pf[6][2 * DHID], diff[DHID];
    for (int t = 0; t < 2; t++) for (int l = 0; l < DL; l++) {
        const float *h = hidden + ((size_t)t * DL + l) * DHID;
        const float *first = hidden + ((size_t)2 * DL + l) * DHID;
        float *p = pf[t * DL + l];
        dec_rms(h, p);
        for (int i = 0; i < DHID; i++) diff[i] = h[i] - first[i];
        dec_rms(diff, p + DHID);
    }
    float proj[6][DP];
    for (int i = 0; i < 6; i++) dec_linear(pf[i], d->pw[i], d->pb[i], proj[i], 2 * DHID, DP);
    float st[10];
    for (int i = 0; i < 8; i++) st[i] = state[i];
    st[8] = log1pf(state[8]);
    st[9] = state[9] / 50.0f;
    float mix[DMIX], h[DH], logits[6];
    for (int i = 0; i < 6; i++) memcpy(mix + i * DP, proj[i], DP * sizeof(float));
    memcpy(mix + 6 * DP, st, 10 * sizeof(float));
    dec_linear(mix, d->m0w, d->m0b, h, DMIX, DH);
    for (int i = 0; i < DH; i++) h[i] = dec_gelu(h[i]);
    dec_linear(h, d->m2w, d->m2b, logits, DH, DNOUT);
    float mx = -1e30f, e[3], s = 0;
    for (int i = 0; i < 3; i++) {
        logits[playback * 3 + i] /= d->temp[playback];
        if (logits[playback * 3 + i] > mx) mx = logits[playback * 3 + i];
    }
    for (int i = 0; i < 3; i++) { e[i] = expf(logits[playback * 3 + i] - mx); s += e[i]; }
    for (int i = 0; i < 3; i++) probs[i] = e[i] / s;
}
#endif
