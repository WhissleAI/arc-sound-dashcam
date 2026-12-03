/* arcsound_vision: DINOv2-small (ViT-S/14) forward pass for one 280 x 154 frame, plain C99 + libm.
 * Follows transformers' Dinov2Model (eval) step for step; tests/vision_parity.py checks the two agree.
 * Optional OpenMP (ARCSOUND_OPENMP): the matmuls and attention are split over threads; without it, all serial. */
#include "arcsound_vision.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../third_party/cjson/cJSON.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#define VW ARCSOUND_VISION_W
#define VH ARCSOUND_VISION_H_PX
#define PS 14
#define GW (VW / PS)            /* 20 patch columns */
#define GH (VH / PS)            /* 11 patch rows */
#define NT (1 + GW * GH)        /* 221 tokens: CLS + patches */
#define NP ((NT + 3) / 4 * 4)   /* rows padded to the matmul row block (224) */
#define D 384
#define NHEAD 6
#define HD (D / NHEAD)
#define FF (4 * D)
#define NL 12
#define PIN (3 * PS * PS)       /* 588 values per patch */
#define RB 4                    /* matmul row block */
#define CB 16                   /* matmul column block (packed weight panel width) */

typedef struct {
    float *n1w, *n1b, *qkv, *qkvb, *o, *ob, *ls1, *n2w, *n2b, *up, *upb, *dn, *dnb, *ls2;
} vlayer;

struct arcsound_vision {
    float *patch, *patchb, *cls, *pos, *nw, *nb;
    vlayer l[NL];
    float eps, mean[3], std[3];
    int threads;                             /* read-only after load except via set_threads */
    void **blobs;
    int nblobs;
};

static void verr(char *err, int n, const char *fmt, const char *a) {
    if (err && n > 0) snprintf(err, (size_t)n, fmt, a ? a : "");
}

static float half2float(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, f;
    if (e == 0) {
        if (m == 0) f = s;
        else {                                  /* subnormal: normalise */
            e = 127 - 15 + 1;
            while (!(m & 0x400)) { m <<= 1; e--; }
            f = s | (e << 23) | ((m & 0x3ff) << 13);
        }
    } else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 127 - 15) << 23) | (m << 13);
    float r;
    memcpy(&r, &f, 4);
    return r;
}

typedef struct {
    cJSON *hdr;
    const unsigned char *data;
    size_t datalen;
    arcsound_vision *v;
    char *err;
    int errlen, bad;
} vloader;

static void *keep(vloader *ld, void *p) {
    if (!p) { verr(ld->err, ld->errlen, "out of memory%s", ""); ld->bad = 1; return NULL; }
    void **nb = (void **)realloc(ld->v->blobs, sizeof(void *) * (size_t)(ld->v->nblobs + 1));
    if (!nb) { free(p); verr(ld->err, ld->errlen, "out of memory%s", ""); ld->bad = 1; return NULL; }
    ld->v->blobs = nb; nb[ld->v->nblobs++] = p;
    return p;
}

/* tensor as float32 (converted from F16 / F32), checked to hold numel values */
static float *vget(vloader *ld, const char *name, size_t numel) {
    if (ld->bad) return NULL;
    cJSON *t = cJSON_GetObjectItemCaseSensitive(ld->hdr, name);
    cJSON *dt = t ? cJSON_GetObjectItemCaseSensitive(t, "dtype") : NULL;
    cJSON *sh = t ? cJSON_GetObjectItemCaseSensitive(t, "shape") : NULL;
    cJSON *off = t ? cJSON_GetObjectItemCaseSensitive(t, "data_offsets") : NULL;
    int f16 = cJSON_IsString(dt) && !strcmp(dt->valuestring, "F16");
    if (!t || !cJSON_IsString(dt) || (!f16 && strcmp(dt->valuestring, "F32")) || !cJSON_IsArray(sh) ||
        cJSON_GetArraySize(off) != 2) {
        verr(ld->err, ld->errlen, "vision tensor %s missing or not float16 / float32", name); ld->bad = 1; return NULL;
    }
    size_t n = 1, es = f16 ? 2 : 4;
    cJSON *d;
    cJSON_ArrayForEach(d, sh) n *= (size_t)d->valuedouble;
    size_t a = (size_t)cJSON_GetArrayItem(off, 0)->valuedouble, b = (size_t)cJSON_GetArrayItem(off, 1)->valuedouble;
    if (n != numel || a > b || b - a != n * es || b > ld->datalen) {
        verr(ld->err, ld->errlen, "vision tensor %s has an unexpected shape", name); ld->bad = 1; return NULL;
    }
    float *p = (float *)keep(ld, malloc(n * sizeof(float)));
    if (!p) return NULL;
    const unsigned char *src = ld->data + a;   /* safetensors is little-endian; so are all supported targets */
    if (f16) for (size_t i = 0; i < n; i++) { uint16_t h; memcpy(&h, src + 2 * i, 2); p[i] = half2float(h); }
    else memcpy(p, src, n * 4);
    return p;
}

/* linear weight (out, in) -> panels of CB output columns: P[c][k][j] = W[c * CB + j][k] (contiguous per panel) */
static float *vget_lin(vloader *ld, const char *name, int out, int in) {
    float *w = vget(ld, name, (size_t)out * in);
    if (!w) return NULL;
    float *p = (float *)keep(ld, malloc((size_t)out * in * sizeof(float)));
    if (!p) return NULL;
    for (int c = 0; c < out / CB; c++)
        for (int k = 0; k < in; k++)
            for (int j = 0; j < CB; j++) p[((size_t)c * in + k) * CB + j] = w[(size_t)(c * CB + j) * in + k];
    return p;
}

static char *vread(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = n >= 0 ? (char *)malloc((size_t)n + 1) : NULL;
    if (b && fread(b, 1, (size_t)n, f) != (size_t)n) { free(b); b = NULL; }
    fclose(f);
    if (b) { b[n] = 0; *len = (size_t)n; }
    return b;
}

static double meta_num(cJSON *md, const char *k, double dflt) {   /* safetensors metadata values are strings */
    cJSON *v = cJSON_GetObjectItemCaseSensitive(md, k);
    return cJSON_IsString(v) ? atof(v->valuestring) : dflt;
}

void arcsound_vision_free(arcsound_vision *v) {
    if (!v) return;
    for (int i = 0; i < v->nblobs; i++) free(v->blobs[i]);
    free(v->blobs);
    free(v);
}

arcsound_vision *arcsound_vision_load(const char *path, char *err, int errlen) {
    size_t wlen = 0;
    char *w = vread(path, &wlen);
    if (!w || wlen < 8) { verr(err, errlen, "cannot read %s", path); free(w); return NULL; }
    uint64_t hl = 0;
    for (int i = 7; i >= 0; i--) hl = (hl << 8) | (unsigned char)w[i];
    if (hl > wlen - 8) { verr(err, errlen, "%s: bad header", path); free(w); return NULL; }
    char *htxt = (char *)malloc((size_t)hl + 1);
    if (!htxt) { verr(err, errlen, "out of memory%s", ""); free(w); return NULL; }
    memcpy(htxt, w + 8, (size_t)hl); htxt[hl] = 0;
    arcsound_vision *v = (arcsound_vision *)calloc(1, sizeof *v);
    vloader ld = {cJSON_Parse(htxt), (const unsigned char *)w + 8 + hl, wlen - 8 - (size_t)hl, v, err, errlen, 0};
    free(htxt);
    if (!v || !ld.hdr) { verr(err, errlen, "%s: bad header", path); cJSON_Delete(ld.hdr); free(w); free(v); return NULL; }
    cJSON *md = cJSON_GetObjectItemCaseSensitive(ld.hdr, "__metadata__");
    cJSON *fmt = md ? cJSON_GetObjectItemCaseSensitive(md, "format") : NULL;
    if (!cJSON_IsString(fmt) || strcmp(fmt->valuestring, "arcsound-vision") || meta_num(md, "width", 0) != VW ||
        meta_num(md, "height", 0) != VH || meta_num(md, "dim", 0) != D || meta_num(md, "layers", 0) != NL ||
        meta_num(md, "heads", 0) != NHEAD || meta_num(md, "patch", 0) != PS) {
        verr(err, errlen, "%s: not an arcsound-vision file for this runtime (DINOv2-small, 280x154)", path);
        cJSON_Delete(ld.hdr); free(w); free(v); return NULL;
    }
    v->eps = (float)meta_num(md, "ln_eps", 1e-6);
    const float mean[3] = {0.485f, 0.456f, 0.406f}, std[3] = {0.229f, 0.224f, 0.225f};
    memcpy(v->mean, mean, sizeof mean); memcpy(v->std, std, sizeof std);
    v->patch = vget_lin(&ld, "vis.patch.w", D, PIN); v->patchb = vget(&ld, "vis.patch.b", D);
    v->cls = vget(&ld, "vis.cls", D); v->pos = vget(&ld, "vis.pos", (size_t)NT * D);
    v->nw = vget(&ld, "vis.norm.w", D); v->nb = vget(&ld, "vis.norm.b", D);
    char k[64];
#define G(field, nm, n) (snprintf(k, sizeof k, "vis.%d." nm, i), L->field = vget(&ld, k, (size_t)(n)))
#define GL(field, nm, o, in) (snprintf(k, sizeof k, "vis.%d." nm, i), L->field = vget_lin(&ld, k, o, in))
    for (int i = 0; i < NL; i++) {
        vlayer *L = &v->l[i];
        G(n1w, "n1.w", D); G(n1b, "n1.b", D); GL(qkv, "qkv.w", 3 * D, D); G(qkvb, "qkv.b", 3 * D);
        GL(o, "o.w", D, D); G(ob, "o.b", D); G(ls1, "ls1", D); G(n2w, "n2.w", D); G(n2b, "n2.b", D);
        GL(up, "up.w", FF, D); G(upb, "up.b", FF); GL(dn, "down.w", D, FF); G(dnb, "down.b", D); G(ls2, "ls2", D);
    }
#undef G
#undef GL
    cJSON_Delete(ld.hdr); free(w);
    if (ld.bad) { arcsound_vision_free(v); return NULL; }
    return v;
}

void arcsound_vision_set_threads(arcsound_vision *v, int n) {
    if (v) v->threads = n > 0 ? n : 0;
}

static int nthreads(const arcsound_vision *v) {
#ifdef _OPENMP
    return v->threads > 0 ? v->threads : omp_get_max_threads();
#else
    (void)v;
    return 1;
#endif
}

/* Matmul micro-kernel: RB rows x KC columns of one weight panel, accumulators in registers. With GCC / clang it uses
 * vector extensions (no intrinsics, so it builds for any target): KC = 16 with AVX (8-wide), else 8 (SSE2 / NEON);
 * 2 * RB = 8 vector accumulators either way. Other compilers (or -DARCSOUND_NO_VECEXT) get the plain C loop. */
#if (defined(__GNUC__) || defined(__clang__)) && !defined(ARCSOUND_NO_VECEXT)
#if defined(__AVX__)
#define VL 8
typedef float vf __attribute__((vector_size(32)));
#else
#define VL 4
typedef float vf __attribute__((vector_size(16)));
#endif
#define KC (2 * VL)
static void kernel(const float *x0, int ldx, int in, const float *pc, const float *b, float *y, int ldy) {
    const float *x1 = x0 + ldx, *x2 = x1 + ldx, *x3 = x2 + ldx;
    vf b0, b1;
    memcpy(&b0, b, sizeof b0); memcpy(&b1, b + VL, sizeof b1);
    vf a00 = b0, a01 = b1, a10 = b0, a11 = b1, a20 = b0, a21 = b1, a30 = b0, a31 = b1;
    for (int k = 0; k < in; k++) {
        vf w0, w1;
        memcpy(&w0, pc + (size_t)k * CB, sizeof w0); memcpy(&w1, pc + (size_t)k * CB + VL, sizeof w1);
        float v0 = x0[k], v1 = x1[k], v2 = x2[k], v3 = x3[k];
        a00 += v0 * w0; a01 += v0 * w1; a10 += v1 * w0; a11 += v1 * w1;
        a20 += v2 * w0; a21 += v2 * w1; a30 += v3 * w0; a31 += v3 * w1;
    }
    memcpy(y, &a00, sizeof a00); memcpy(y + VL, &a01, sizeof a01); y += ldy;
    memcpy(y, &a10, sizeof a10); memcpy(y + VL, &a11, sizeof a11); y += ldy;
    memcpy(y, &a20, sizeof a20); memcpy(y + VL, &a21, sizeof a21); y += ldy;
    memcpy(y, &a30, sizeof a30); memcpy(y + VL, &a31, sizeof a31);
}
#else
#define KC CB
static void kernel(const float *x0, int ldx, int in, const float *pc, const float *b, float *y, int ldy) {
    const float *x1 = x0 + ldx, *x2 = x1 + ldx, *x3 = x2 + ldx;
    float a0[CB], a1[CB], a2[CB], a3[CB];
    for (int j = 0; j < CB; j++) a0[j] = a1[j] = a2[j] = a3[j] = b[j];
    for (int k = 0; k < in; k++) {
        const float *wk = pc + (size_t)k * CB;
        float v0 = x0[k], v1 = x1[k], v2 = x2[k], v3 = x3[k];
        for (int j = 0; j < CB; j++) { a0[j] += v0 * wk[j]; a1[j] += v1 * wk[j]; a2[j] += v2 * wk[j]; a3[j] += v3 * wk[j]; }
    }
    memcpy(y, a0, sizeof a0); memcpy(y + ldy, a1, sizeof a1); memcpy(y + 2 * ldy, a2, sizeof a2); memcpy(y + 3 * ldy, a3, sizeof a3);
}
#endif

/* Y[r][0..out) = X[r] . W^T + b for rows [0, rows), rows a multiple of RB; W packed by vget_lin. ldx / ldy: row strides. */
static void linear(const float *X, int ldx, int rows, int in, const float *P, const float *b, int out, float *Y, int ldy,
                   int nt) {
    int nrb = rows / RB, nkc = out / KC;
    (void)nt;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) num_threads(nt)
#endif
    for (int c = 0; c < nkc; c++)
        for (int r = 0; r < nrb; r++) {
            int col = c * KC;   /* panel col / CB, offset col % CB inside it */
            kernel(X + (size_t)(r * RB) * ldx, ldx, in, P + (size_t)(col / CB) * in * CB + col % CB, b + col,
                   Y + (size_t)(r * RB) * ldy + col, ldy);
        }
}

static void layernorm(const float *x, float *y, int rows, const float *w, const float *b, float eps, int nt) {
    (void)nt;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if (rows > RB)
#endif
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * D;
        float *yr = y + (size_t)r * D;
        float m = 0, var = 0;
        for (int i = 0; i < D; i++) m += xr[i];
        m /= D;
        for (int i = 0; i < D; i++) { float d = xr[i] - m; var += d * d; }
        float s = 1.0f / sqrtf(var / D + eps);
        for (int i = 0; i < D; i++) yr[i] = (xr[i] - m) * s * w[i] + b[i];
    }
}

/* att[q][h * HD ..] = softmax(Q K^T / sqrt(HD)) V over the NT real tokens, queries [0, nq) */
/* kt: scratch for K transposed per head, kt[(h * HD + d) * NP + j] */
static void attention(const float *qkv, float *kt, float *att, int nq, int nt) {
    (void)nt;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int c = 0; c < D; c++)
        for (int j = 0; j < NT; j++) kt[(size_t)c * NP + j] = qkv[(size_t)j * 3 * D + D + c];
    const float scale = 1.0f / sqrtf((float)HD);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) num_threads(nt)
#endif
    for (int h = 0; h < NHEAD; h++)
        for (int q = 0; q < nq; q++) {
            float s[NP], o[HD];
            const float *qv = qkv + (size_t)q * 3 * D + h * HD;
            for (int j = 0; j < NT; j++) s[j] = 0;
            for (int d = 0; d < HD; d++) {
                const float *kr = kt + (size_t)(h * HD + d) * NP;
                float qd = qv[d] * scale;
                for (int j = 0; j < NT; j++) s[j] += qd * kr[j];
            }
            float mx = s[0];
            for (int j = 1; j < NT; j++) mx = s[j] > mx ? s[j] : mx;
            float sum = 0;
            for (int j = 0; j < NT; j++) { s[j] = expf(s[j] - mx); sum += s[j]; }
            float inv = 1.0f / sum;
            for (int d = 0; d < HD; d++) o[d] = 0;
            for (int j = 0; j < NT; j++) {
                const float *vr = qkv + (size_t)j * 3 * D + 2 * D + h * HD;
                float p = s[j] * inv;
                for (int d = 0; d < HD; d++) o[d] += p * vr[d];
            }
            memcpy(att + (size_t)q * D + h * HD, o, sizeof o);
        }
}

/* per-call scratch (about 4 MB): calls on one handle may run concurrently on different threads */
#define WS_FLOATS ((size_t)NP * (D + PIN + 3 * D + D + FF) + (size_t)D * NP)

/* x[t] += ls * y[t] for rows [0, rows) */
static void residual(float *x, const float *y, const float *ls, int rows, int nt) {
    (void)nt;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if (rows > RB)
#endif
    for (int t = 0; t < rows; t++)
        for (int i = 0; i < D; i++) x[(size_t)t * D + i] += ls[i] * y[(size_t)t * D + i];
}

static void gelu(float *a, int rows, int nt) {    /* exact (erf) GELU, as transformers' "gelu" */
    (void)nt;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if (rows > RB)
#endif
    for (int t = 0; t < rows; t++)
        for (int i = 0; i < FF; i++) {
            float v = a[(size_t)t * FF + i];
            a[(size_t)t * FF + i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
        }
}

int arcsound_vision_embed(const arcsound_vision *v, const unsigned char *rgb, float *out) {
    if (!v || !rgb || !out) return -1;
    int nt = nthreads(v);
    float *ws = (float *)calloc(WS_FLOATS, sizeof(float));
    if (!ws) return -1;
    float *x = ws, *y = x + (size_t)NP * D, *qkvbuf = y + (size_t)NP * PIN, *att = qkvbuf + (size_t)NP * 3 * D,
          *ff = att + (size_t)NP * D, *kt = ff + (size_t)NP * FF;
    /* patches (channel, row, col) of the normalised frame -> y rows 1..NT-1 (row 0 = CLS slot, unused here) */
    for (int gy = 0; gy < GH; gy++)
        for (int gx = 0; gx < GW; gx++) {
            float *p = y + (size_t)(1 + gy * GW + gx) * PIN;
            for (int c = 0; c < 3; c++)
                for (int r = 0; r < PS; r++)
                    for (int q = 0; q < PS; q++) {
                        unsigned char px = rgb[((size_t)(gy * PS + r) * VW + gx * PS + q) * 3 + c];
                        p[(c * PS + r) * PS + q] = ((float)px / 255.0f - v->mean[c]) / v->std[c];
                    }
        }
    linear(y, PIN, NP, PIN, v->patch, v->patchb, D, x, D, nt);
    memcpy(x, v->cls, D * sizeof(float));
    for (int t = 0; t < NT; t++)
        for (int i = 0; i < D; i++) x[(size_t)t * D + i] += v->pos[(size_t)t * D + i];
    memset(x + (size_t)NT * D, 0, (size_t)(NP - NT) * D * sizeof(float));
    for (int li = 0; li < NL; li++) {
        const vlayer *L = &v->l[li];
        int last = li == NL - 1, rows = last ? RB : NP;     /* last layer: only the CLS row is needed after attention */
        layernorm(x, y, NP, L->n1w, L->n1b, v->eps, nt);
        linear(y, D, NP, D, L->qkv, L->qkvb, 3 * D, qkvbuf, 3 * D, nt);
        attention(qkvbuf, kt, att, last ? 1 : NT, nt);
        if (last) memset(att + D, 0, (size_t)(RB - 1) * D * sizeof(float));
        linear(att, D, rows, D, L->o, L->ob, D, y, D, nt);
        residual(x, y, L->ls1, rows, nt);
        layernorm(x, y, rows, L->n2w, L->n2b, v->eps, nt);
        linear(y, D, rows, D, L->up, L->upb, FF, ff, FF, nt);
        gelu(ff, rows, nt);
        linear(ff, FF, rows, FF, L->dn, L->dnb, D, y, D, nt);
        residual(x, y, L->ls2, rows, nt);
    }
    layernorm(x, out, 1, v->nw, v->nb, v->eps, nt);
    free(ws);
    return 0;
}
