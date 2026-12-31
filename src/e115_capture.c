/* E11.5 board-side capture client for e114_bg_resident.
 * Runs on DAYU210 (no Python on board). Connects to 127.0.0.1:18890 and
 * drives RESET -> VISION -> PREFILL -> ASK for five promo timestamps,
 * saving board-native PCM and timing stats for the E11.5 video mix.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
static int send_all(int fd, const void *b, int n) {
    const char *p = (const char *)b;
    while (n > 0) { int r = (int)send(fd, p, n, 0); if (r <= 0) return -1; p += r; n -= r; }
    return 0;
}
static int recv_all(int fd, void *b, int n) {
    char *p = (char *)b;
    while (n > 0) { int r = (int)recv(fd, p, n, 0); if (r <= 0) return -1; p += r; n -= r; }
    return 0;
}
static int read_line(int fd, char *buf, int cap) {
    int n = 0;
    while (n < cap - 1) {
        char c;
        if (recv(fd, &c, 1, 0) != 1) return -1;
        if (c == '\n') { buf[n] = 0; return n; }
        buf[n++] = c;
    }
    buf[cap - 1] = 0; return n;
}
static int parse_ids(const char *path, int *ids, int cap) {
    FILE *f = fopen(path, "r"); if (!f) return -1;
    int n = 0;
    while (n < cap && fscanf(f, "%d", &ids[n]) == 1) n++;
    fclose(f); return n;
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    int port = argc > 2 ? atoi(argv[2]) : 18890;
    int max_new = argc > 3 ? atoi(argv[3]) : 7;
    int ts[5] = {3, 8, 14, 85, 100};
    char path[512], cmd[8192];
    int pre[256], ask[256];

    int npre = parse_ids(dir ? strcat(strcpy(path, dir), "/e115_pre.ids") : "e115_pre.ids", pre, 256);
    if (npre < 1) { printf("ERR no pre ids\n"); return 1; }
    printf("E115 CAPTURE pre=%d max_new=%d\n", npre, max_new); fflush(stdout);

    for (int i = 0; i < 5; i++) {
        snprintf(path, sizeof(path), "%s/e115_ask_%d.ids", dir, i);
        int nask = parse_ids(path, ask, 256);
        if (nask < 1) { printf("ERR no ask %d\n", i); return 1; }
        snprintf(path, sizeof(path), "%s/e115_px_%ds.bin", dir, ts[i]);
        FILE *pf = fopen(path, "rb");
        if (!pf) { printf("ERR no pixels %s\n", path); return 1; }
        static unsigned char px[256 * 1536 * 4];
        int nb = (int)fread(px, 1, sizeof(px), pf); fclose(pf);
        if (nb != (int)sizeof(px)) { printf("ERR pixels size %d\n", nb); return 1; }

        struct sockaddr_in sa; memset(&sa, 0, sizeof(sa));
        sa.sin_family = AF_INET; sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK); sa.sin_port = htons(port);
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) < 0) { printf("ERR connect\n"); return 1; }
        char line[512];
        send_all(fd, "RESET\n", 6); read_line(fd, line, sizeof(line));
        printf("E115 [%d] RESET %s\n", i, line); fflush(stdout);

        snprintf(cmd, sizeof(cmd), "VISION %d\n", nb);
        send_all(fd, cmd, (int)strlen(cmd)); send_all(fd, px, nb);
        read_line(fd, line, sizeof(line));
        char vtime[64] = ""; sscanf(line, "VTIME %63s", vtime);

        char *p = cmd; int off = snprintf(cmd, sizeof(cmd), "PREFILL %d ", npre); p = cmd + off;
        for (int k = 0; k < npre; k++) off += snprintf(p + off, sizeof(cmd) - off, "%d%s", pre[k], k + 1 < npre ? " " : "\n");
        send_all(fd, cmd, off);
        read_line(fd, line, sizeof(line));
        char ptime[64] = ""; sscanf(line, "PREFILL %63s", ptime);
        printf("E115 [%d] VISION=%s PREFILL=%s\n", i, vtime, ptime); fflush(stdout);

        double t0 = now_ms(), first_audio = -1, inc = -1, gen = 0, talk = 0;
        off = snprintf(cmd, sizeof(cmd), "ASK %d %d ", nask, max_new); p = cmd + off;
        for (int k = 0; k < nask; k++) off += snprintf(p + off, sizeof(cmd) - off, "%d%s", ask[k], k + 1 < nask ? " " : "\n");
        send_all(fd, cmd, off);

        snprintf(path, sizeof(path), "%s/e115_tok_%d.txt", dir, i);
        FILE *tf = fopen(path, "w");
        snprintf(path, sizeof(path), "%s/e115_pcm_%d.wav", dir, i);
        FILE *wf = fopen(path, "wb");
        if (wf) {
            unsigned char hdr[44];
            memset(hdr, 0, sizeof(hdr));
            memcpy(hdr, "RIFF", 4); hdr[4] = 0; /* patched later */
            memcpy(hdr + 8, "WAVEfmt ", 8);
            hdr[16] = 16; hdr[20] = 1; hdr[22] = 1;
            hdr[24] = 0x40; hdr[25] = 0x5D; /* 24000 */
            hdr[28] = 0x80; hdr[29] = 0x3E; /* byte rate */
            hdr[32] = 2; hdr[34] = 16;
            memcpy(hdr + 36, "data", 4);
            fwrite(hdr, 1, 44, wf);
        }
        int nsamp = 0, ntok = 0;
        char done[256] = "";
        for (;;) {
            if (read_line(fd, line, sizeof(line)) < 0) break;
            if (!strncmp(line, "TOKEN ", 6)) {
                int tid = atoi(line + 6);
                double ms = atof(strchr(line + 6, ' ') + 1);
                if (tf) fprintf(tf, "%d ", tid);
                ntok++; gen += ms;
                if (read_line(fd, line, sizeof(line)) < 0) break;
                int ab = 0; sscanf(line, "AUDIO %d", &ab);
                if (ab > 0 && ab < 100000) {
                    static float buf[25000];
                    if (recv_all(fd, buf, ab) < 0) break;
                    if (first_audio < 0) first_audio = now_ms() - t0;
                    int n = ab / 4;
                    if (wf) for (int k = 0; k < n; k++) {
                        float v = buf[k]; if (v > 1) v = 1; if (v < -1) v = -1;
                        short s = (short)(v * 32767);
                        fwrite(&s, 2, 1, wf);
                    }
                    nsamp += n;
                }
                if (read_line(fd, line, sizeof(line)) < 0) break;
                talk += atof(line + 6);
            } else if (!strncmp(line, "DONE ", 5)) {
                snprintf(done, sizeof(done), "%s", line);
                double tot = atof(line + 5), fa = atof(strchr(line + 5, ' ') + 1);
                const char *q = strstr(line, "inc=");
                if (q) inc = atof(q + 4);
                printf("E115 [%d] DONE tot=%.1f first_audio=%.1f inc=%.1f gen=%.1f talk=%.1f tok=%d pcm=%d\n",
                       i, tot, fa, inc, gen, talk, ntok, nsamp); fflush(stdout);
                break;
            } else {
                printf("E115 [%d] SRV %s\n", i, line); fflush(stdout);
                if (!strncmp(line, "ERR", 3)) break;
            }
        }
        if (tf) { fprintf(tf, "\n"); fclose(tf); }
        if (wf) {
            long sz = ftell(wf);
            unsigned int riff = (unsigned int)(sz - 8), data = (unsigned int)(sz - 44);
            fseek(wf, 4, SEEK_SET); fwrite(&riff, 4, 1, wf);
            fseek(wf, 40, SEEK_SET); fwrite(&data, 4, 1, wf);
            fclose(wf);
        }
        char sp[512];
        snprintf(sp, sizeof(sp), "%s/e115_stat_%d.txt", dir, i);
        FILE *sf = fopen(sp, "w");
        if (sf) {
            fprintf(sf, "vtime=%s\nptime=%s\nfirst_audio_ms=%.1f\ntokens=%d\npcm=%d\n%s\n",
                    vtime, ptime, first_audio, ntok, nsamp, done);
            fclose(sf);
        }
        send_all(fd, "BYE\n", 4); close(fd);
    }
    printf("E115 CAPTURE DONE\n");
    return 0;
}
