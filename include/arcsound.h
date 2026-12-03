/* arcsound: C API for Arc Sound (dashcam / in-cabin sound events).
 *
 * Streaming: push 16 kHz mono PCM in any chunk size; the library emits presence / onset / offset probabilities for
 * every category at 10 frames per second and turns them into timed events (start, end, category, score).
 *
 *   arcsound_model  *m = arcsound_load("model", err, sizeof err);
 *   arcsound_stream *s = arcsound_stream_new(m);
 *   while (read pcm) {
 *       arcsound_push(s, pcm, n);                         // or arcsound_push_s16
 *       arcsound_event ev[64]; int k = arcsound_poll(s, ev, 64);   // finished events
 *       int act[ARCSOUND_MAX_CATS]; int na = arcsound_active(s, act, ARCSOUND_MAX_CATS);   // what is sounding now
 *   }
 *   arcsound_flush(s);  // end of input: finishes the last frames and events, then poll again
 *   arcsound_stream_free(s); arcsound_free(m);
 *
 * Audio-visual mode (models with a "video" block in arcsound_meta.json, 2.0 and later): the road camera helps the
 * model hear. Load the image encoder once, switch a stream to video before its first push, and push camera frames
 * (any size, RGB) with their time on the audio clock:
 *
 *   arcsound_load_vision(m, err, sizeof err);            // arcsound_vision.safetensors next to the model
 *   arcsound_stream_set_video(s, 1);
 *   arcsound_push_frame(s, t_seconds, rgb, width, height, stride);   // 10 frames/s is enough; more are skipped
 *   arcsound_push(s, pcm, n);                             // as before
 *
 * In video mode a 10 Hz frame is computed once the camera frame for its time has arrived, or after
 * arcsound_set_video_wait() frames without one (then it runs as if the camera were covered). Frames pushed late
 * (older than the newest computed frame) are ignored.
 *
 * Model frames are causal (no lookahead). A finished event is reported once no later audio can change it: about
 * 1.5 s after its end. arcsound_active() reports a category as soon as its smoothed presence crosses the threshold
 * (0.1-0.2 s; longer for categories with wider smoothing, such as siren). One model can serve many streams; a stream
 * must be used by one thread at a time.
 */
#ifndef ARCSOUND_H
#define ARCSOUND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ARCSOUND_VERSION "2.0.0"
#define ARCSOUND_MAX_CATS 64

typedef struct arcsound_model arcsound_model;
typedef struct arcsound_stream arcsound_stream;

typedef struct {
    double start, end;   /* seconds from the start of the stream */
    int category;        /* index, see arcsound_category_name */
    float score;         /* peak presence probability inside the event */
} arcsound_event;

/* Load arcsound.safetensors + arcsound_meta.json from a directory. NULL on error (message in err). */
arcsound_model *arcsound_load(const char *model_dir, char *err, size_t errlen);
void arcsound_free(arcsound_model *m);

int arcsound_num_categories(const arcsound_model *m);
const char *arcsound_category_name(const arcsound_model *m, int i);
int arcsound_category_index(const arcsound_model *m, const char *name);   /* -1 if unknown */
int arcsound_is_impulsive(const arcsound_model *m, int i);
/* Presence threshold per category (the release default is tuned per category); off threshold = off_ratio x on.
 * A model may ship separate settings for audio-only and video streams; arcsound_threshold reports the audio-only
 * one, arcsound_set_threshold changes both. */
float arcsound_threshold(const arcsound_model *m, int i);
void arcsound_set_threshold(arcsound_model *m, int i, float on);

/* ------------------------------------------------------------------ audio-visual (models 2.0 and later) */
/* 1 if the model has a video input (the fusion weights), else 0. Audio-only use works either way. */
int arcsound_has_video(const arcsound_model *m);
/* Load the image encoder named in the model's meta (default arcsound_vision.safetensors, in the model directory).
 * Needed for arcsound_push_frame, not for arcsound_push_vis. Call once, before the streams use it. 0 ok, -1 error. */
int arcsound_load_vision(arcsound_model *m, char *err, size_t errlen);
/* Image-encoder threads for arcsound_push_frame (builds with OpenMP; 0 = all cores). */
void arcsound_set_vision_threads(arcsound_model *m, int n);
/* Length of a visual feature vector (arcsound_push_vis), 0 for audio-only models. */
int arcsound_video_dim(const arcsound_model *m);

/* Switch a stream between audio-only (0, the default) and audio-visual (1). Only before the first push.
 * Returns 0, or -1 if the model has no video input or the stream already started. */
int arcsound_stream_set_video(arcsound_stream *s, int on);
/* Video mode: compute a frame anyway after this many 10 Hz frames without its camera frame (default 10 = 1 s). */
void arcsound_set_video_wait(arcsound_stream *s, int frames);
/* Push one camera frame: t in seconds on the audio clock (0 = first sample pushed), packed RGB (3 bytes per pixel),
 * stride = bytes per row. Runs the image encoder at 5 frames/s (the first frame of each 0.2 s). Returns the number
 * of new 10 Hz frames it released, or -1 (not in video mode / no image encoder / bad size), -2 if ignored as late. */
int arcsound_push_frame(arcsound_stream *s, double t, const unsigned char *rgb, int width, int height, int stride);
/* Advanced: your own visual features for 10 Hz frame k (arcsound_video_dim floats, in the order of the meta's video
 * sources: motion / cut / replay, then the 384-d image embedding), instead of arcsound_push_frame. features = NULL:
 * no camera input for frame k (it runs without video, now rather than after the wait). */
int arcsound_push_vis(arcsound_stream *s, int k, const float *features);

/* ------------------------------------------------------------------ streams */
arcsound_stream *arcsound_stream_new(const arcsound_model *m);
void arcsound_stream_reset(arcsound_stream *s);   /* keeps the video setting */
void arcsound_stream_free(arcsound_stream *s);

/* Push samples (16 kHz mono; float in [-1, 1] or int16). Returns the number of new 10 Hz frames, or -1 after flush. */
int arcsound_push(arcsound_stream *s, const float *pcm, size_t n);
int arcsound_push_s16(arcsound_stream *s, const int16_t *pcm, size_t n);
/* End of input: computes the remaining frames and finishes all events. Returns new frames. */
int arcsound_flush(arcsound_stream *s);

/* Frames computed so far; probabilities of frame t: out[0..C) presence, [C..2C) onset, [2C..3C) offset. */
int arcsound_num_frames(const arcsound_stream *s);
int arcsound_frame_probs(const arcsound_stream *s, int t, float *out);
/* Video mode: 1 if frame t had camera input, 0 if it ran without (no frame in time, or audio-only stream). */
int arcsound_frame_has_video(const arcsound_stream *s, int t);

/* Finished events not yet returned, in order of completion. Returns how many were written (<= max). */
int arcsound_poll(arcsound_stream *s, arcsound_event *out, int max);
/* Categories currently on (smoothed presence above threshold at the newest decodable frame). Returns the count. */
int arcsound_active(const arcsound_stream *s, int *cats, int max);

#ifdef __cplusplus
}
#endif
#endif
