/* arcsound_vision: DINOv2-small image encoder in plain C99 (+ libm, optional OpenMP), the frame encoder of the
 * audio-visual Arc Sound model. Internal header: the public audio-visual API is in arcsound.h.
 *
 * Input: one RGB frame of exactly 280 x 154 pixels (the caller resizes; see arcsound.h for the resize the model was
 * trained with). Output: the 384-d DINOv2-small embedding (Hugging Face pooler_output = final LayerNorm of the CLS
 * token). Weights: arcsound_vision.safetensors (tools/export_vision.py), float16 or float32 tensors. */
#ifndef ARCSOUND_VISION_H
#define ARCSOUND_VISION_H

#ifdef __cplusplus
extern "C" {
#endif

#define ARCSOUND_VISION_W 280
#define ARCSOUND_VISION_H_PX 154
#define ARCSOUND_VISION_DIM 384

typedef struct arcsound_vision arcsound_vision;

/* NULL on failure (message in err). */
arcsound_vision *arcsound_vision_load(const char *safetensors_path, char *err, int errlen);
void arcsound_vision_free(arcsound_vision *v);
/* rgb: 154 rows x 280 cols x 3 uint8, row-major. out: 384 floats. Returns 0, or -1 on failure (out of memory).
 * Reentrant: the weights are read-only after load and each call allocates its own scratch (~4 MB), so one loaded
 * handle can be shared by many streams embedding concurrently on different threads. */
int arcsound_vision_embed(const arcsound_vision *v, const unsigned char *rgb, float *out);
/* OpenMP threads used inside each embed call (0 = OpenMP default), stored on the handle and read at the start of every
 * call: set it once after load, before sharing the handle across threads. No-op when built without OpenMP. */
void arcsound_vision_set_threads(arcsound_vision *v, int n);

#ifdef __cplusplus
}
#endif
#endif
