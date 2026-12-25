// E7.1: compare two saved Session state directories on the board.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define NL 24
#define H 16
#define D 128
#define QKV 6144
#define HKV 2
#define HD 256
#define MAXSEQ 1024

static float *rd(const char *dir, const char *name, size_t n) {
    char p[640]; snprintf(p, sizeof(p), "%s/%s.bin", dir, name);
    FILE *f = fopen(p, "rb"); if (!f) { printf("MISSING %s\n", p); return NULL; }
    float *a = (float *)malloc(n * sizeof(float));
    if (fread(a, sizeof(float), n, f) != n) { printf("SHORT %s\n", p); fclose(f); free(a); return NULL; }
    fclose(f); return a;
}
static int rd_i(const char *dir, const char *name, int *v) {
    char p[640]; snprintf(p, sizeof(p), "%s/%s.bin", dir, name);
    FILE *f = fopen(p, "rb"); if (!f) return 1;
    int ok = (fread(v, sizeof(int), 1, f) == 1); fclose(f); return !ok;
}
static void cmp(const char *tag, const float *a, const float *b, size_t n) {
    double dot = 0, na = 0, nb = 0, mx = 0;
    size_t nan_cnt = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) { nan_cnt++; continue; }
        dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i];
        double d = fabs((double)a[i] - b[i]); if (d > mx) mx = d;
    }
    printf("%-20s cos=%+.6f normA=%9.4f normB=%9.4f maxdiff=%.6f nonfinite=%zu\n",
           tag, dot / (sqrt(na) * sqrt(nb) + 1e-30), sqrt(na), sqrt(nb), mx, nan_cnt);
    fflush(stdout);
}
int main(int argc, char **argv) {
    if (argc < 3) { printf("usage: %s <stateA> <stateB>\n", argv[0]); return 1; }
    const char *A = argv[1], *B = argv[2];
    int pa = 0, pb = 0;
    if (rd_i(A, "state_pos", &pa) || rd_i(B, "state_pos", &pb)) return 1;
    printf("STATE CMP posA=%d posB=%d\n", pa, pb);
    int kl = (pa < pb ? pa : pb); if (kl > MAXSEQ) kl = MAXSEQ;
    for (int i = 0; i < NL; i++) {
        char n[32]; snprintf(n, sizeof(n), "L%02d", i);
        if (i % 4 == 3) {
            char k[64], v[64], l[64];
            snprintf(k, sizeof(k), "k_cache_%s", n);
            snprintf(v, sizeof(v), "v_cache_%s", n);
            snprintf(l, sizeof(l), "kv_len_%s", n);
            int la = 0, lb = 0; rd_i(A, l, &la); rd_i(B, l, &lb);
            int kk = (la < lb ? la : lb); if (kk > kl) kk = kl;
            float *ka = rd(A, k, (size_t)kk * HKV * HD), *kb = rd(B, k, (size_t)kk * HKV * HD);
            float *va = rd(A, v, (size_t)kk * HKV * HD), *vb = rd(B, v, (size_t)kk * HKV * HD);
            printf("L%02d kv_lenA=%d kv_lenB=%d\n", i, la, lb);
            if (ka && kb) cmp(k, ka, kb, (size_t)kk * HKV * HD);
            if (va && vb) cmp(v, va, vb, (size_t)kk * HKV * HD);
            free(ka); free(kb); free(va); free(vb);
        } else {
            char g[64], c[64];
            snprintf(g, sizeof(g), "gdn_state_%s", n);
            snprintf(c, sizeof(c), "conv_hist_%s", n);
            float *ga = rd(A, g, (size_t)H * D * D), *gb = rd(B, g, (size_t)H * D * D);
            float *ca = rd(A, c, (size_t)3 * QKV), *cb = rd(B, c, (size_t)3 * QKV);
            if (ga && gb) cmp(g, ga, gb, (size_t)H * D * D);
            if (ca && cb) cmp(c, ca, cb, (size_t)3 * QKV);
            free(ga); free(gb); free(ca); free(cb);
        }
    }
    return 0;
}
