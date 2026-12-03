/* arcsound_vision_cli: embed raw RGB frames with the C DINOv2-small encoder (parity tests, benchmarks).
 *
 *   arcsound_vision_cli arcsound_vision.safetensors frames.rgb out.f32 [threads]
 *
 * frames.rgb: back-to-back 280 x 154 rgb24 frames, e.g.
 *   ffmpeg -i video.mp4 -vf scale=280:154:flags=bilinear -f rawvideo -pix_fmt rgb24 frames.rgb
 * out.f32: n x 384 float32 (little-endian). Prints frames and ms per frame to stderr. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "../src/arcsound_vision.h"

static double now(void) {   /* wall clock (OpenMP threads make CPU time meaningless) */
#if defined(CLOCK_MONOTONIC)
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s arcsound_vision.safetensors frames.rgb out.f32 [threads]\n", argv[0]);
        return 2;
    }
    char err[256];
    arcsound_vision *v = arcsound_vision_load(argv[1], err, sizeof err);
    if (!v) { fprintf(stderr, "%s\n", err); return 1; }
    if (argc > 4) arcsound_vision_set_threads(v, atoi(argv[4]));
    FILE *in = fopen(argv[2], "rb"), *out = fopen(argv[3], "wb");
    if (!in || !out) { fprintf(stderr, "cannot open input / output\n"); return 1; }
    const size_t fb = (size_t)ARCSOUND_VISION_W * ARCSOUND_VISION_H_PX * 3;
    unsigned char *rgb = (unsigned char *)malloc(fb);
    float e[ARCSOUND_VISION_DIM];
    int n = 0;
    double t = 0;
    while (fread(rgb, 1, fb, in) == fb) {
        double t0 = now();
        if (arcsound_vision_embed(v, rgb, e)) { fprintf(stderr, "embed failed\n"); return 1; }
        t += now() - t0;
        fwrite(e, sizeof(float), ARCSOUND_VISION_DIM, out);
        n++;
    }
    fprintf(stderr, "%d frames, %.1f ms per frame\n", n, n ? 1000 * t / n : 0.0);
    fclose(in); fclose(out); free(rgb);
    arcsound_vision_free(v);
    return 0;
}
