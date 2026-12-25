#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/input.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "whisper.h"

// ---------------------------------------------------------------------------
// Dynamic loader for libwhisper.so + libggml*.so (zero hardcoded rpath in manifest)
// ---------------------------------------------------------------------------

typedef void (*fn_whisper_log_set)(ggml_log_callback, void *);
typedef struct whisper_context_params (*fn_whisper_context_default_params)(void);
typedef struct whisper_context *(*fn_whisper_init_from_file_with_params)(const char *, struct whisper_context_params);
typedef void (*fn_whisper_free)(struct whisper_context *);
typedef struct whisper_full_params (*fn_whisper_full_default_params)(enum whisper_sampling_strategy);
typedef int (*fn_whisper_full)(struct whisper_context *, struct whisper_full_params, const float *, int);
typedef int (*fn_whisper_full_n_segments)(struct whisper_context *);
typedef const char *(*fn_whisper_full_get_segment_text)(struct whisper_context *, int);

static void *g_dl_ggml_base = NULL;
static void *g_dl_ggml_cpu = NULL;
static void *g_dl_ggml = NULL;
static void *g_dl_whisper = NULL;

static fn_whisper_log_set p_whisper_log_set = NULL;
static fn_whisper_context_default_params p_whisper_context_default_params = NULL;
static fn_whisper_init_from_file_with_params p_whisper_init_from_file_with_params = NULL;
static fn_whisper_free p_whisper_free = NULL;
static fn_whisper_full_default_params p_whisper_full_default_params = NULL;
static fn_whisper_full p_whisper_full = NULL;
static fn_whisper_full_n_segments p_whisper_full_n_segments = NULL;
static fn_whisper_full_get_segment_text p_whisper_full_get_segment_text = NULL;

static void wf_silent_log_cb(enum ggml_log_level level, const char *text, void *user_data) {
    (void)level;
    (void)text;
    (void)user_data;
}

static void *try_dlopen_paths(const char *const *paths, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!paths[i] || !paths[i][0]) continue;
        void *h = dlopen(paths[i], RTLD_NOW | RTLD_GLOBAL);
        if (h) return h;
    }
    return NULL;
}

static int ensure_whisper_loaded(void) {
    if (p_whisper_full != NULL) return 1;

    const char *home = getenv("HOME");
    if (!home) home = "";
    const char *env_dir = getenv("TYPE_NEGATIVE_LIB_DIR");
    if (!env_dir || !env_dir[0]) env_dir = getenv("WHISPER_LIB_DIR");

    char e_base[512], e_cpu[512], e_ggml[512], e_wh[512];
    char l_base[512], l_cpu[512], l_ggml[512], l_wh[512];
    char c_base[512], c_cpu[512], c_ggml[512], c_wh[512];
    e_base[0] = e_cpu[0] = e_ggml[0] = e_wh[0] = '\0';

    snprintf(l_base, sizeof(l_base), "%s/.local/share/type-negative/lib/libggml-base.so.0", home);
    snprintf(l_cpu,  sizeof(l_cpu),  "%s/.local/share/type-negative/lib/libggml-cpu.so.0", home);
    snprintf(l_ggml, sizeof(l_ggml), "%s/.local/share/type-negative/lib/libggml.so.0", home);
    snprintf(l_wh,   sizeof(l_wh),   "%s/.local/share/type-negative/lib/libwhisper.so.1", home);

    snprintf(c_base, sizeof(c_base), "%s/.cache/hyperframes/whisper/whisper.cpp/build/ggml/src/libggml-base.so.0", home);
    snprintf(c_cpu,  sizeof(c_cpu),  "%s/.cache/hyperframes/whisper/whisper.cpp/build/ggml/src/libggml-cpu.so.0", home);
    snprintf(c_ggml, sizeof(c_ggml), "%s/.cache/hyperframes/whisper/whisper.cpp/build/ggml/src/libggml.so.0", home);
    snprintf(c_wh,   sizeof(c_wh),   "%s/.cache/hyperframes/whisper/whisper.cpp/build/src/libwhisper.so.1", home);

    if (env_dir && env_dir[0]) {
        snprintf(e_base, sizeof(e_base), "%s/libggml-base.so.0", env_dir);
        snprintf(e_cpu,  sizeof(e_cpu),  "%s/libggml-cpu.so.0", env_dir);
        snprintf(e_ggml, sizeof(e_ggml), "%s/libggml.so.0", env_dir);
        snprintf(e_wh,   sizeof(e_wh),   "%s/libwhisper.so.1", env_dir);
    }

    const char *base_cands[] = { e_base, l_base, c_base, "/usr/local/lib/libggml-base.so.0", "libggml-base.so.0", "libggml-base.so" };
    const char *cpu_cands[]  = { e_cpu,  l_cpu,  c_cpu,  "/usr/local/lib/libggml-cpu.so.0",  "libggml-cpu.so.0",  "libggml-cpu.so"  };
    const char *ggml_cands[] = { e_ggml, l_ggml, c_ggml, "/usr/local/lib/libggml.so.0",      "libggml.so.0",      "libggml.so"      };
    const char *wh_cands[]   = { e_wh,   l_wh,   c_wh,   "/usr/local/lib/libwhisper.so.1",   "libwhisper.so.1",   "libwhisper.so"   };

    g_dl_ggml_base = try_dlopen_paths(base_cands, 6);
    g_dl_ggml_cpu  = try_dlopen_paths(cpu_cands, 6);
    g_dl_ggml      = try_dlopen_paths(ggml_cands, 6);
    g_dl_whisper   = try_dlopen_paths(wh_cands, 6);
    if (!g_dl_whisper) {
        fprintf(stderr, "type-negative: failed to dlopen libwhisper.so: %s\n", dlerror());
        return 0;
    }

    p_whisper_log_set = (fn_whisper_log_set)dlsym(g_dl_whisper, "whisper_log_set");
    p_whisper_context_default_params = (fn_whisper_context_default_params)dlsym(g_dl_whisper, "whisper_context_default_params");
    p_whisper_init_from_file_with_params = (fn_whisper_init_from_file_with_params)dlsym(g_dl_whisper, "whisper_init_from_file_with_params");
    p_whisper_free = (fn_whisper_free)dlsym(g_dl_whisper, "whisper_free");
    p_whisper_full_default_params = (fn_whisper_full_default_params)dlsym(g_dl_whisper, "whisper_full_default_params");
    p_whisper_full = (fn_whisper_full)dlsym(g_dl_whisper, "whisper_full");
    p_whisper_full_n_segments = (fn_whisper_full_n_segments)dlsym(g_dl_whisper, "whisper_full_n_segments");
    p_whisper_full_get_segment_text = (fn_whisper_full_get_segment_text)dlsym(g_dl_whisper, "whisper_full_get_segment_text");

    if (!p_whisper_context_default_params || !p_whisper_init_from_file_with_params ||
        !p_whisper_free || !p_whisper_full_default_params || !p_whisper_full ||
        !p_whisper_full_n_segments || !p_whisper_full_get_segment_text) {
        fprintf(stderr, "type-negative: missing required whisper symbols\n");
        return 0;
    }
    if (p_whisper_log_set) {
        p_whisper_log_set(wf_silent_log_cb, NULL);
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Time helpers
// ---------------------------------------------------------------------------

uint64_t wf_mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000uLL + (uint64_t)(ts.tv_nsec / 1000000L);
}

void wf_sleep_ms(uint64_t ms) {
    if (ms > 0uLL) usleep((useconds_t)(ms * 1000uLL));
}

// ---------------------------------------------------------------------------
// PipeWire live mic capture (16 kHz mono f32 raw PCM)
// ---------------------------------------------------------------------------

#define WF_RING_CAP    512u
#define WF_MAX_SAMPLES (16000u * 120u) // 2 minutes max per utterance

static pthread_mutex_t g_audio_mu = PTHREAD_MUTEX_INITIALIZER;
static float    *g_pcm = NULL;
static size_t    g_pcm_len = 0;
static size_t    g_pcm_cap = 0;
static float     g_ring[WF_RING_CAP];
static size_t    g_ring_pos = 0;
static uint64_t  g_ring_total = 0;

static pid_t     g_pw_pid = -1;
static int       g_pw_fd = -1;
static bool      g_audio_running = false;
static pthread_t g_audio_thread;
static bool      g_audio_thread_alive = false;

static void *audio_reader_main(void *arg) {
    (void)arg;
    float chunk[320]; // 20 ms @ 16 kHz
    uint8_t *raw = (uint8_t *)chunk;
    size_t carry = 0;

    while (1) {
        pthread_mutex_lock(&g_audio_mu);
        int fd = g_pw_fd;
        bool run = g_audio_running;
        pthread_mutex_unlock(&g_audio_mu);
        if (!run || fd < 0) break;

        ssize_t n = read(fd, raw + carry, sizeof(chunk) - carry);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;

        size_t total_bytes = carry + (size_t)n;
        size_t n_floats = total_bytes / sizeof(float);
        size_t rem_bytes = total_bytes % sizeof(float);

        if (n_floats > 0) {
            pthread_mutex_lock(&g_audio_mu);
            for (size_t i = 0; i < n_floats; i++) {
                float s = chunk[i];
                if (!isfinite(s)) s = 0.0f;
                g_ring[g_ring_pos] = s;
                g_ring_pos = (g_ring_pos + 1u) % WF_RING_CAP;
                g_ring_total++;
            }
            if (g_pcm_len + n_floats <= WF_MAX_SAMPLES) {
                if (g_pcm_len + n_floats > g_pcm_cap) {
                    size_t ncap = g_pcm_cap ? g_pcm_cap * 2u : 16000u * 10u;
                    while (ncap < g_pcm_len + n_floats) ncap *= 2u;
                    if (ncap > WF_MAX_SAMPLES) ncap = WF_MAX_SAMPLES;
                    float *nbuf = (float *)realloc(g_pcm, ncap * sizeof(float));
                    if (nbuf) {
                        g_pcm = nbuf;
                        g_pcm_cap = ncap;
                    }
                }
                if (g_pcm && g_pcm_len + n_floats <= g_pcm_cap) {
                    memcpy(g_pcm + g_pcm_len, chunk, n_floats * sizeof(float));
                    g_pcm_len += n_floats;
                }
            }
            pthread_mutex_unlock(&g_audio_mu);
        }

        if (rem_bytes > 0) {
            memmove(raw, raw + n_floats * sizeof(float), rem_bytes);
        }
        carry = rem_bytes;
    }
    return NULL;
}

void wf_audio_stop(void) {
    pthread_mutex_lock(&g_audio_mu);
    g_audio_running = false;
    pid_t pid = g_pw_pid;
    g_pw_pid = -1;
    int fd = g_pw_fd;
    g_pw_fd = -1;
    bool alive = g_audio_thread_alive;
    g_audio_thread_alive = false;
    pthread_mutex_unlock(&g_audio_mu);

    if (pid > 0) {
        kill(pid, SIGTERM);
    }
    if (fd >= 0) {
        close(fd);
    }
    if (alive) {
        pthread_join(g_audio_thread, NULL);
    }
    if (pid > 0) {
        int st = 0;
        waitpid(pid, &st, 0);
    }
}

int32_t wf_audio_start(void) {
    wf_audio_stop();

    pthread_mutex_lock(&g_audio_mu);
    g_pcm_len = 0;
    memset(g_ring, 0, sizeof(g_ring));
    g_ring_pos = 0;
    g_ring_total = 0;
    pthread_mutex_unlock(&g_audio_mu);

    int pipefd[2];
    if (pipe(pipefd) != 0) return 0;
    fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
    fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return 0;
    }
    if (pid == 0) {
        dup2(pipefd[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        close(pipefd[0]);
        close(pipefd[1]);
        char *const argv[] = {
            "pw-cat", "--record", "--raw",
            "--format", "f32",
            "--rate", "16000",
            "--channels", "1",
            "-", NULL
        };
        execvp("pw-cat", argv);
        _exit(127);
    }
    close(pipefd[1]);

    pthread_mutex_lock(&g_audio_mu);
    g_pw_pid = pid;
    g_pw_fd = pipefd[0];
    g_audio_running = true;
    if (pthread_create(&g_audio_thread, NULL, audio_reader_main, NULL) == 0) {
        g_audio_thread_alive = true;
    } else {
        g_audio_running = false;
        close(g_pw_fd);
        g_pw_fd = -1;
        kill(pid, SIGTERM);
        waitpid(pid, NULL, 0);
        g_pw_pid = -1;
        pthread_mutex_unlock(&g_audio_mu);
        return 0;
    }
    pthread_mutex_unlock(&g_audio_mu);
    return 1;
}

uint64_t wf_audio_read_recent(float *dst, size_t len) {
    if (!dst || len == 0) return 0;
    size_t want = len < WF_RING_CAP ? len : WF_RING_CAP;
    pthread_mutex_lock(&g_audio_mu);
    size_t pos = g_ring_pos;
    size_t start = (pos + WF_RING_CAP - want) % WF_RING_CAP;
    for (size_t i = 0; i < want; i++) {
        dst[i] = g_ring[(start + i) % WF_RING_CAP];
    }
    pthread_mutex_unlock(&g_audio_mu);
    return (uint64_t)want;
}

uint64_t wf_audio_sample_count(void) {
    pthread_mutex_lock(&g_audio_mu);
    uint64_t n = (uint64_t)g_pcm_len;
    pthread_mutex_unlock(&g_audio_mu);
    return n;
}

void wf_audio_clear(void) {
    pthread_mutex_lock(&g_audio_mu);
    g_pcm_len = 0;
    memset(g_ring, 0, sizeof(g_ring));
    g_ring_pos = 0;
    g_ring_total = 0;
    pthread_mutex_unlock(&g_audio_mu);
}

// ---------------------------------------------------------------------------
// Async Whisper worker thread
// ---------------------------------------------------------------------------

static pthread_mutex_t g_wh_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_wh_cv = PTHREAD_COND_INITIALIZER;
static struct whisper_context *g_wh_ctx = NULL;
static int32_t   g_wh_threads = 10;
static bool      g_wh_worker_started = false;
static bool      g_wh_worker_stop = false;
static pthread_t g_wh_worker_thread;

// Pending job
static bool      g_job_pending = false;
static bool      g_job_busy = false;
static int32_t   g_job_fast = 1;
static int32_t   g_job_final = 0;
static float    *g_job_pcm = NULL;
static size_t    g_job_pcm_len = 0;
static size_t    g_job_pcm_cap = 0;

// Latest result
static char      g_res_text[16384];
static size_t    g_res_len = 0;
static uint64_t  g_res_seq = 0;
static int32_t   g_res_is_final = 0;
static uint64_t  g_session_gen = 1;
static uint64_t  g_job_gen = 0;
static bool      g_silent_settled = false;

static void clean_whisper_text(const char *src, char *dst, size_t dst_cap) {
    if (!dst || dst_cap == 0) return;
    size_t out = 0;
    bool in_bracket = false;
    bool in_paren = false;
    bool prev_space = true; // trim leading spaces

    for (size_t i = 0; src && src[i] != '\0'; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '[') { in_bracket = true; continue; }
        if (c == ']' && in_bracket) { in_bracket = false; continue; }
        if (in_bracket) continue;
        // Skip common Whisper non-speech parentheticals like (music), (sighs), (clicking)
        if (c == '(') { in_paren = true; continue; }
        if (c == ')' && in_paren) { in_paren = false; continue; }
        if (in_paren) continue;

        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            if (!prev_space && out + 1 < dst_cap) {
                dst[out++] = ' ';
                prev_space = true;
            }
            continue;
        }
        if (out + 1 < dst_cap) {
            dst[out++] = (char)c;
            prev_space = false;
        }
    }
    while (out > 0 && dst[out - 1] == ' ') out--;
    dst[out] = '\0';
}

static void *whisper_worker_main(void *arg) {
    (void)arg;
    float *local_pcm = NULL;
    size_t local_cap = 0;

    while (1) {
        pthread_mutex_lock(&g_wh_mu);
        while (!g_job_pending && !g_wh_worker_stop) {
            pthread_cond_wait(&g_wh_cv, &g_wh_mu);
        }
        if (g_wh_worker_stop) {
            pthread_mutex_unlock(&g_wh_mu);
            break;
        }
        size_t n = g_job_pcm_len;
        int32_t fast = g_job_fast;
        int32_t is_final = g_job_final;
        uint64_t my_gen = g_job_gen;
        struct whisper_context *ctx = g_wh_ctx;
        int32_t threads = g_wh_threads;

        if (n > 0) {
            if (n > local_cap) {
                float *nb = (float *)realloc(local_pcm, n * sizeof(float));
                if (nb) { local_pcm = nb; local_cap = n; }
                else { n = 0; }
            }
            if (n > 0 && g_job_pcm) {
                memcpy(local_pcm, g_job_pcm, n * sizeof(float));
            }
        }
        g_job_pending = false;
        g_job_busy = true;
        pthread_mutex_unlock(&g_wh_mu);

        char raw_text[16384];
        raw_text[0] = '\0';
        size_t raw_pos = 0;

        if (ctx && n >= 1600u) { // at least 100ms of audio
            // Check both RMS and peak amplitude so quiet starts never get skipped,
            // AND inspect the trailing 0.85s window so holding PTT in silence stops re-decoding jitter!
            double sum_sq = 0.0;
            float peak = 0.0f;
            for (size_t i = 0; i < n; i++) {
                float s = local_pcm[i];
                float a = s < 0.0f ? -s : s;
                if (a > peak) peak = a;
                sum_sq += (double)s * (double)s;
            }
            double rms = sqrt(sum_sq / (double)n);

            size_t tail_len = n < 13600u ? n : 13600u; // last 0.85s
            float tail_peak = 0.0f;
            for (size_t i = n - tail_len; i < n; i++) {
                float s = local_pcm[i];
                float a = s < 0.0f ? -s : s;
                if (a > tail_peak) tail_peak = a;
            }

            bool skip_silent_partial = false;
            if (fast && !is_final) {
                if (tail_peak > 0.0022f) {
                    g_silent_settled = false;
                } else if (g_silent_settled && n > 16000u) {
                    skip_silent_partial = true;
                } else if (n > 16000u) {
                    // Run one final clean partial right after speech stops, then freeze until speech resumes!
                    g_silent_settled = true;
                }
            }

            if (!skip_silent_partial && (rms > 0.00022 || peak > 0.0014f || is_final)) {
                struct whisper_full_params wp = p_whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
                wp.n_threads = threads > 0 ? threads : 16;
                wp.language = "en";
                wp.translate = false;
                wp.print_progress = false;
                wp.print_realtime = false;
                wp.print_special = false;
                wp.print_timestamps = false;
                wp.no_timestamps = true;
                wp.no_context = true;
                // NEVER use single_segment=true: pauses/breaths can abort decoding early & blank live text!
                wp.single_segment = false;
                wp.suppress_blank = true;
                wp.suppress_nst = true;
                wp.greedy.best_of = fast ? 1 : 2;
                // Safety token cap on live partials prevents runaway decode loops
                wp.max_tokens = (fast && !is_final) ? 96 : 0;
                // For live streaming previews (>10s), decode a sliding 10s tail window with generous audio_ctx
                // headroom (+192 frames, 384..768) so Whisper NEVER blanks/loops and stays ~70-145ms!
                const float *eval_pcm = local_pcm;
                size_t eval_n = n;
                if (fast && !is_final && eval_n > 16000u * 10u) {
                    eval_pcm = local_pcm + (eval_n - 16000u * 10u);
                    eval_n = 16000u * 10u;
                }
                if (fast && !is_final) {
                    int ctx_frames = (int)(eval_n / 320u) + 192;
                    ctx_frames = ((ctx_frames + 63) / 64) * 64;
                    if (ctx_frames < 384) ctx_frames = 384;
                    if (ctx_frames > 768) ctx_frames = 768;
                    wp.audio_ctx = ctx_frames;
                }

                if (p_whisper_full(ctx, wp, eval_pcm, (int)eval_n) == 0) {
                    int nseg = p_whisper_full_n_segments(ctx);
                    for (int s = 0; s < nseg; s++) {
                        const char *seg = p_whisper_full_get_segment_text(ctx, s);
                        if (!seg) continue;
                        size_t sl = strlen(seg);
                        if (raw_pos + sl + 1 < sizeof(raw_text)) {
                            memcpy(raw_text + raw_pos, seg, sl);
                            raw_pos += sl;
                            raw_text[raw_pos] = '\0';
                        }
                    }
                }
            }
        }

        char cleaned[16384];
        clean_whisper_text(raw_text, cleaned, sizeof(cleaned));

        pthread_mutex_lock(&g_wh_mu);
        if (my_gen == g_session_gen) {
            size_t cl = strlen(cleaned);
            if (cl > 0 || is_final) {
                memcpy(g_res_text, cleaned, cl + 1);
                g_res_len = cl;
                g_res_is_final = is_final;
                g_res_seq++;
            }
        }
        g_job_busy = false;
        pthread_mutex_unlock(&g_wh_mu);
    }

    free(local_pcm);
    return NULL;
}

int32_t wf_whisper_init(const uint8_t *model_path, size_t model_path_len, uint32_t threads) {
    if (!model_path || model_path_len == 0 || model_path_len >= 1024) return 0;
    if (!ensure_whisper_loaded()) return 0;

    char path_c[1024];
    memcpy(path_c, model_path, model_path_len);
    path_c[model_path_len] = '\0';

    // Auto-resolve across standard local model directories if the primary path isn't present
    if (access(path_c, R_OK) != 0) {
        const char *slash = strrchr(path_c, '/');
        const char *base = slash ? (slash + 1) : path_c;
        const char *home = getenv("HOME");
        if (home && home[0]) {
            char alt[1024];
            const char *dirs[] = {
                ".local/share/type-negative/models",
                ".cache/whisper",
                ".cache/hyperframes/whisper/models",
            };
            for (size_t i = 0; i < 3; i++) {
                snprintf(alt, sizeof(alt), "%s/%s/%s", home, dirs[i], base);
                if (access(alt, R_OK) == 0) {
                    snprintf(path_c, sizeof(path_c), "%s", alt);
                    break;
                }
            }
        }
    }

    struct whisper_context_params cparams = p_whisper_context_default_params();
    cparams.use_gpu = false;
    struct whisper_context *ctx = p_whisper_init_from_file_with_params(path_c, cparams);
    if (!ctx) {
        fprintf(stderr, "type-negative: failed to load model %s\n", path_c);
        return 0;
    }

    pthread_mutex_lock(&g_wh_mu);
    // Wait until any in-flight job finishes before swapping context
    while (g_job_busy) {
        pthread_mutex_unlock(&g_wh_mu);
        usleep(5000);
        pthread_mutex_lock(&g_wh_mu);
    }
    if (g_wh_ctx) {
        p_whisper_free(g_wh_ctx);
    }
    g_wh_ctx = ctx;
    g_wh_threads = threads > 0 ? (int32_t)threads : 10;
    if (!g_wh_worker_started) {
        g_wh_worker_stop = false;
        if (pthread_create(&g_wh_worker_thread, NULL, whisper_worker_main, NULL) == 0) {
            g_wh_worker_started = true;
        }
    }
    pthread_mutex_unlock(&g_wh_mu);
    return 1;
}

void wf_whisper_shutdown(void) {
    wf_audio_stop();
    pthread_mutex_lock(&g_wh_mu);
    bool started = g_wh_worker_started;
    g_wh_worker_stop = true;
    pthread_cond_signal(&g_wh_cv);
    pthread_mutex_unlock(&g_wh_mu);

    if (started) {
        pthread_join(g_wh_worker_thread, NULL);
    }
    pthread_mutex_lock(&g_wh_mu);
    g_wh_worker_started = false;
    if (g_wh_ctx && p_whisper_free) {
        p_whisper_free(g_wh_ctx);
        g_wh_ctx = NULL;
    }
    free(g_job_pcm);
    g_job_pcm = NULL;
    g_job_pcm_cap = 0;
    g_job_pcm_len = 0;
    pthread_mutex_unlock(&g_wh_mu);

    pthread_mutex_lock(&g_audio_mu);
    free(g_pcm);
    g_pcm = NULL;
    g_pcm_cap = 0;
    g_pcm_len = 0;
    pthread_mutex_unlock(&g_audio_mu);
}

void wf_transcribe_reset(void) {
    pthread_mutex_lock(&g_wh_mu);
    g_session_gen++;
    g_res_text[0] = '\0';
    g_res_len = 0;
    g_res_is_final = 0;
    g_res_seq = 0;
    g_job_pending = false;
    g_silent_settled = false;
    pthread_mutex_unlock(&g_wh_mu);
}

int32_t wf_transcribe_trigger(int32_t fast_mode, int32_t is_final) {
    pthread_mutex_lock(&g_wh_mu);
    if (!g_wh_ctx || !g_wh_worker_started) {
        pthread_mutex_unlock(&g_wh_mu);
        return 0;
    }
    if (!is_final && (g_job_busy || g_job_pending)) {
        pthread_mutex_unlock(&g_wh_mu);
        return 0;
    }
    pthread_mutex_unlock(&g_wh_mu);

    pthread_mutex_lock(&g_audio_mu);
    size_t n = g_pcm_len;
    float *snap = NULL;
    if (n > 0 && g_pcm) {
        snap = (float *)malloc(n * sizeof(float));
        if (snap) memcpy(snap, g_pcm, n * sizeof(float));
        else n = 0;
    }
    pthread_mutex_unlock(&g_audio_mu);

    pthread_mutex_lock(&g_wh_mu);
    if (n > 0 && snap) {
        if (n > g_job_pcm_cap) {
            float *nb = (float *)realloc(g_job_pcm, n * sizeof(float));
            if (nb) { g_job_pcm = nb; g_job_pcm_cap = n; }
            else { n = 0; }
        }
        if (n > 0) {
            memcpy(g_job_pcm, snap, n * sizeof(float));
        }
    }
    free(snap);

    g_job_pcm_len = n;
    g_job_fast = fast_mode;
    g_job_final = is_final;
    g_job_gen = g_session_gen;
    g_job_pending = true;
    pthread_cond_signal(&g_wh_cv);
    pthread_mutex_unlock(&g_wh_mu);
    return 1;
}

uint64_t wf_transcribe_poll(uint8_t *out_buf, size_t out_cap, uint64_t *meta, size_t meta_len) {
    pthread_mutex_lock(&g_wh_mu);
    if (meta && meta_len >= 3) {
        meta[0] = g_res_seq;
        meta[1] = (uint64_t)(g_res_is_final ? 1uLL : 0uLL);
        meta[2] = (uint64_t)((g_job_busy || g_job_pending) ? 1uLL : 0uLL);
    }
    size_t n = g_res_len;
    if (out_buf && out_cap > 0 && n > 0) {
        if (n > out_cap) n = out_cap;
        memcpy(out_buf, g_res_text, n);
    } else if (!out_buf || out_cap == 0) {
        n = 0;
    }
    pthread_mutex_unlock(&g_wh_mu);
    return (uint64_t)n;
}

// ---------------------------------------------------------------------------
// Local Unix IPC socket (hotkey -> daemon)
// ---------------------------------------------------------------------------

int32_t wf_ipc_listen(const uint8_t *path, size_t path_len) {
    if (!path || path_len == 0 || path_len >= 104) return -1;
    char spath[108];
    memcpy(spath, path, path_len);
    spath[path_len] = '\0';

    // Probe if another daemon is already listening
    int probe = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (probe >= 0) {
        struct sockaddr_un pa;
        memset(&pa, 0, sizeof(pa));
        pa.sun_family = AF_UNIX;
        memcpy(pa.sun_path, spath, path_len + 1);
        if (connect(probe, (struct sockaddr *)&pa, sizeof(pa)) == 0) {
            close(probe);
            return -2; // Already running!
        }
        close(probe);
    }
    unlink(spath);

    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, spath, path_len + 1);

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    chmod(spath, 0600);
    if (listen(fd, 8) != 0) {
        close(fd);
        unlink(spath);
        return -1;
    }
    return fd;
}

int32_t wf_ipc_poll(int32_t listen_fd) {
    if (listen_fd < 0) return 0;
    int cfd = accept4(listen_fd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
    if (cfd < 0) return 0;

    char buf[64];
    memset(buf, 0, sizeof(buf));
    // Give client up to 20ms to push its tiny command
    for (int i = 0; i < 4; i++) {
        ssize_t n = read(cfd, buf, sizeof(buf) - 1);
        if (n > 0) break;
        if (n == 0) break;
        if (errno == EAGAIN || errno == EWOULDBLOCK) { usleep(5000); continue; }
        break;
    }
    close(cfd);

    if (strncmp(buf, "toggle", 6) == 0) return 1;
    if (strncmp(buf, "start", 5) == 0)  return 2;
    if (strncmp(buf, "stop", 4) == 0)   return 3;
    if (strncmp(buf, "cancel", 6) == 0) return 4;
    if (strncmp(buf, "mode_a", 6) == 0) return 5;
    if (strncmp(buf, "mode_b", 6) == 0) return 6;
    if (strncmp(buf, "quit", 4) == 0)   return 7;
    if (strncmp(buf, "demo", 4) == 0)   return 8;
    return 1; // default toggle on empty ping
}

void wf_ipc_close(int32_t listen_fd, const uint8_t *path, size_t path_len) {
    if (listen_fd >= 0) close(listen_fd);
    if (path && path_len > 0 && path_len < 104) {
        char spath[108];
        memcpy(spath, path, path_len);
        spath[path_len] = '\0';
        unlink(spath);
    }
}

int32_t wf_ipc_send(const uint8_t *path, size_t path_len, const uint8_t *cmd, size_t cmd_len) {
    if (!path || path_len == 0 || path_len >= 104) return 0;
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return 0;

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path, path_len);
    addr.sun_path[path_len] = '\0';

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return 0;
    }
    if (cmd && cmd_len > 0) {
        ssize_t w = write(fd, cmd, cmd_len);
        (void)w;
    }
    close(fd);
    return 1;
}

// ---------------------------------------------------------------------------
// Hardware evdev Push-to-Talk keyboard monitor (true press + release on Wayland)
// ---------------------------------------------------------------------------

#define WF_MAX_KBDS 16

static pthread_mutex_t g_ptt_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_t g_ptt_thread;
static bool      g_ptt_running = false;
static bool      g_ptt_started = false;
static int32_t   g_ptt_key_mode = 0; // 0 = Ctrl+Alt+Space, 1 = Right Alt, 2 = F9

static bool      g_key_lctrl = false, g_key_rctrl = false;
static bool      g_key_lalt = false,  g_key_ralt = false;
static bool      g_key_lshift = false, g_key_rshift = false;
static bool      g_key_lmeta = false, g_key_rmeta = false;
static bool      g_key_space = false, g_key_f9 = false;
static bool      g_ptt_held = false;

// Small lock-protected FIFO of PTT events: 1=START, 2=STOP, 3=CANCEL
static int32_t   g_ptt_q[32];
static int       g_ptt_q_head = 0;
static int       g_ptt_q_tail = 0;

static void ptt_push_event_locked(int32_t ev) {
    int next = (g_ptt_q_tail + 1) % 32;
    if (next != g_ptt_q_head) {
        g_ptt_q[g_ptt_q_tail] = ev;
        g_ptt_q_tail = next;
    }
}

static bool wf_any_modifier_held(void) {
    pthread_mutex_lock(&g_ptt_mu);
    bool held = g_key_lctrl || g_key_rctrl || g_key_lalt || g_key_ralt
        || g_key_lshift || g_key_rshift || g_key_lmeta || g_key_rmeta || g_key_space;
    pthread_mutex_unlock(&g_ptt_mu);
    return held;
}

static bool test_ev_bit(const uint8_t *bits, int bit) {
    return (bits[bit / 8] & (1u << (bit % 8))) != 0;
}

static bool is_real_keyboard_fd(int fd) {
    char name[256];
    memset(name, 0, sizeof(name));
    if (ioctl(fd, EVIOCGNAME(sizeof(name) - 1), name) < 0) return false;
    // Never listen to ydotool's own virtual input device!
    for (size_t i = 0; name[i]; i++) {
        if (strncasecmp(name + i, "ydotool", 7) == 0) return false;
    }
    uint8_t evbits[(EV_MAX + 7) / 8];
    memset(evbits, 0, sizeof(evbits));
    if (ioctl(fd, EVIOCGBIT(0, sizeof(evbits)), evbits) < 0) return false;
    if (!test_ev_bit(evbits, EV_KEY)) return false;

    uint8_t keybits[(KEY_MAX + 7) / 8];
    memset(keybits, 0, sizeof(keybits));
    if (ioctl(fd, EVIOCGBIT(EV_KEY, sizeof(keybits)), keybits) < 0) return false;
    return test_ev_bit(keybits, KEY_SPACE) && test_ev_bit(keybits, KEY_LEFTCTRL);
}

static int scan_keyboards(int fds[WF_MAX_KBDS]) {
    int count = 0;
    DIR *d = opendir("/dev/input");
    if (!d) return 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && count < WF_MAX_KBDS) {
        if (strncmp(ent->d_name, "event", 5) != 0) continue;
        char path[128];
        snprintf(path, sizeof(path), "/dev/input/%s", ent->d_name);
        int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) continue;
        if (is_real_keyboard_fd(fd)) {
            fds[count++] = fd;
        } else {
            close(fd);
        }
    }
    closedir(d);
    return count;
}

static void close_keyboards(int fds[WF_MAX_KBDS], int count) {
    for (int i = 0; i < count; i++) {
        if (fds[i] >= 0) close(fds[i]);
        fds[i] = -1;
    }
}

static void *ptt_thread_main(void *arg) {
    (void)arg;
    int fds[WF_MAX_KBDS];
    for (int i = 0; i < WF_MAX_KBDS; i++) fds[i] = -1;
    int n_kbds = scan_keyboards(fds);
    uint64_t last_scan_ms = wf_mono_ms();

    while (1) {
        pthread_mutex_lock(&g_ptt_mu);
        bool run = g_ptt_running;
        int32_t mode = g_ptt_key_mode;
        pthread_mutex_unlock(&g_ptt_mu);
        if (!run) break;

        uint64_t now = wf_mono_ms();
        if (n_kbds == 0 && now - last_scan_ms >= 2000uLL) {
            n_kbds = scan_keyboards(fds);
            last_scan_ms = now;
        }
        if (n_kbds == 0) {
            usleep(100000);
            continue;
        }

        struct pollfd pfds[WF_MAX_KBDS];
        for (int i = 0; i < n_kbds; i++) {
            pfds[i].fd = fds[i];
            pfds[i].events = POLLIN;
            pfds[i].revents = 0;
        }

        int pr = poll(pfds, (nfds_t)n_kbds, 80);
        if (pr <= 0) continue;

        bool need_rescan = false;
        for (int i = 0; i < n_kbds; i++) {
            if (pfds[i].revents & (POLLERR | POLLHUP | POLLNVAL)) {
                need_rescan = true;
                continue;
            }
            if (!(pfds[i].revents & POLLIN)) continue;

            struct input_event ev;
            while (read(fds[i], &ev, sizeof(ev)) == (ssize_t)sizeof(ev)) {
                if (ev.type != EV_KEY) continue;
                if (ev.value != 0 && ev.value != 1) continue; // ignore autorepeat (2)
                bool down = (ev.value == 1);

                pthread_mutex_lock(&g_ptt_mu);
                switch (ev.code) {
                    case KEY_LEFTCTRL:  g_key_lctrl = down; break;
                    case KEY_RIGHTCTRL: g_key_rctrl = down; break;
                    case KEY_LEFTALT:   g_key_lalt = down; break;
                    case KEY_RIGHTALT:  g_key_ralt = down; break;
                    case KEY_LEFTSHIFT: g_key_lshift = down; break;
                    case KEY_RIGHTSHIFT:g_key_rshift = down; break;
                    case KEY_LEFTMETA:  g_key_lmeta = down; break;
                    case KEY_RIGHTMETA: g_key_rmeta = down; break;
                    case KEY_SPACE:     g_key_space = down; break;
                    case KEY_F9:        g_key_f9 = down; break;
                    case KEY_ESC:
                        if (down && g_ptt_held) {
                            g_ptt_held = false;
                            ptt_push_event_locked(3); // CANCEL
                        }
                        break;
                    default: break;
                }

                bool chord_now = false;
                if (mode == 1) {
                    chord_now = g_key_ralt;
                } else if (mode == 2) {
                    chord_now = g_key_f9;
                } else {
                    chord_now = (g_key_lctrl || g_key_rctrl) && (g_key_lalt || g_key_ralt) && g_key_space;
                }

                if (!g_ptt_held && chord_now) {
                    g_ptt_held = true;
                    ptt_push_event_locked(1); // START (key held down!)
                } else if (g_ptt_held && !chord_now) {
                    g_ptt_held = false;
                    ptt_push_event_locked(2); // STOP (key released!)
                }
                pthread_mutex_unlock(&g_ptt_mu);
            }
        }

        if (need_rescan) {
            close_keyboards(fds, n_kbds);
            n_kbds = scan_keyboards(fds);
            last_scan_ms = wf_mono_ms();
        }
    }

    close_keyboards(fds, n_kbds);
    return NULL;
}

int32_t wf_ptt_start(int32_t key_mode) {
    pthread_mutex_lock(&g_ptt_mu);
    if (g_ptt_started) {
        g_ptt_key_mode = key_mode;
        pthread_mutex_unlock(&g_ptt_mu);
        return 1;
    }
    g_ptt_key_mode = key_mode;
    g_ptt_running = true;
    g_ptt_held = false;
    g_ptt_q_head = 0;
    g_ptt_q_tail = 0;
    int ok = (pthread_create(&g_ptt_thread, NULL, ptt_thread_main, NULL) == 0);
    if (ok) g_ptt_started = true;
    else g_ptt_running = false;
    pthread_mutex_unlock(&g_ptt_mu);
    return ok ? 1 : 0;
}

int32_t wf_ptt_poll(void) {
    pthread_mutex_lock(&g_ptt_mu);
    int32_t ev = 0;
    if (g_ptt_q_head != g_ptt_q_tail) {
        ev = g_ptt_q[g_ptt_q_head];
        g_ptt_q_head = (g_ptt_q_head + 1) % 32;
    }
    pthread_mutex_unlock(&g_ptt_mu);
    return ev;
}

void wf_ptt_stop(void) {
    pthread_mutex_lock(&g_ptt_mu);
    bool started = g_ptt_started;
    g_ptt_running = false;
    pthread_mutex_unlock(&g_ptt_mu);
    if (started) {
        pthread_join(g_ptt_thread, NULL);
        pthread_mutex_lock(&g_ptt_mu);
        g_ptt_started = false;
        pthread_mutex_unlock(&g_ptt_mu);
    }
}

// ---------------------------------------------------------------------------
// Wayland clipboard (wl-copy) + auto-paste / auto-type (ydotool)
// ---------------------------------------------------------------------------

typedef struct {
    char *text;
    size_t len;
    int32_t paste_mode; // 0 = wl-copy + Ctrl+V, 1 = wl-copy + ydotool type, 2 = wl-copy only
} DeliverJob;

static void run_pipe_stdin_cmd(char *const argv[], const char *data, size_t len, bool wait_child) {
    int pfd[2];
    if (pipe(pfd) != 0) return;
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]); close(pfd[1]);
        return;
    }
    if (pid == 0) {
        dup2(pfd[0], STDIN_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        close(pfd[0]);
        close(pfd[1]);
        execvp(argv[0], argv);
        _exit(127);
    }
    close(pfd[0]);
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(pfd[1], data + off, len - off);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            break;
        }
        off += (size_t)w;
    }
    close(pfd[1]);
    if (wait_child) {
        int st = 0;
        waitpid(pid, &st, 0);
    }
}

static void ensure_ydotool_socket_env(void) {
    if (getenv("YDOTOOL_SOCKET")) return;
    const char *rt = getenv("XDG_RUNTIME_DIR");
    if (rt && rt[0]) {
        char sock[256];
        snprintf(sock, sizeof(sock), "%s/.ydotool_socket", rt);
        setenv("YDOTOOL_SOCKET", sock, 0);
    }
}

static void *deliver_thread_main(void *arg) {
    DeliverJob *job = (DeliverJob *)arg;
    if (!job) return NULL;

    ensure_ydotool_socket_env();

    // 1. Always place text on Wayland clipboard via wl-copy (wl-copy forks a daemon to serve clipboard)
    char *const wl_argv[] = { "wl-copy", NULL };
    run_pipe_stdin_cmd(wl_argv, job->text, job->len, true);

    // 2. Wait briefly for GNOME Mutter focus restoration AND ensure user's fingers have
    // fully lifted off Ctrl/Alt/Shift/Super/Space so Ctrl+V never becomes Ctrl+Alt+V!
    usleep(100000);
    for (int w = 0; w < 35; w++) {
        if (!wf_any_modifier_held()) break;
        usleep(10000);
    }
    usleep(35000);

    // 3. Auto-paste or direct-type via ydotool
    if (job->paste_mode == 0) {
        // Ctrl+V (KEY_LEFTCTRL=29, KEY_V=47)
        char *const yd_argv[] = { "ydotool", "key", "29:1", "47:1", "47:0", "29:0", NULL };
        pid_t pid = fork();
        if (pid == 0) {
            int devnull = open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                dup2(devnull, STDOUT_FILENO);
                dup2(devnull, STDERR_FILENO);
                close(devnull);
            }
            execvp("ydotool", yd_argv);
            _exit(127);
        } else if (pid > 0) {
            int st = 0;
            waitpid(pid, &st, 0);
        }
    } else if (job->paste_mode == 1) {
        // Direct type works in terminals + browsers + editors alike without Ctrl+V vs Ctrl+Shift+V issues
        char *const yd_argv[] = { "ydotool", "type", "--key-delay", "2", "--file", "-", NULL };
        run_pipe_stdin_cmd(yd_argv, job->text, job->len, true);
    }

    free(job->text);
    free(job);
    return NULL;
}

int32_t wf_deliver_text(const uint8_t *text, size_t text_len, int32_t paste_mode) {
    if (!text || text_len == 0) return 0;
    DeliverJob *job = (DeliverJob *)calloc(1, sizeof(DeliverJob));
    if (!job) return 0;
    job->text = (char *)malloc(text_len + 1);
    if (!job->text) { free(job); return 0; }
    memcpy(job->text, text, text_len);
    job->text[text_len] = '\0';
    job->len = text_len;
    job->paste_mode = paste_mode;

    pthread_t th;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    int ok = pthread_create(&th, &attr, deliver_thread_main, job) == 0;
    pthread_attr_destroy(&attr);
    if (!ok) {
        free(job->text);
        free(job);
        return 0;
    }
    return 1;
}

void wf_append_history(const uint8_t *text, size_t text_len, uint64_t duration_ms) {
    if (!text || text_len == 0) return;
    const char *home = getenv("HOME");
    if (!home || !home[0]) return;
    char dir1[512], dir2[512], dir[512], path[576];
    snprintf(dir1, sizeof(dir1), "%s/.local", home);
    mkdir(dir1, 0755);
    snprintf(dir2, sizeof(dir2), "%s/.local/share", home);
    mkdir(dir2, 0755);
    snprintf(dir, sizeof(dir), "%s/.local/share/type-negative", home);
    mkdir(dir, 0755);
    snprintf(path, sizeof(path), "%s/history.jsonl", dir);

    FILE *f = fopen(path, "ab");
    if (!f) return;
    time_t now = time(NULL);
    fprintf(f, "{\"ts\":%lld,\"duration_ms\":%llu,\"text\":\"",
            (long long)now, (unsigned long long)duration_ms);
    for (size_t i = 0; i < text_len; i++) {
        unsigned char c = text[i];
        if (c == '"' || c == '\\') { fputc('\\', f); fputc(c, f); }
        else if (c == '\n') { fputs("\\n", f); }
        else if (c == '\r') { fputs("\\r", f); }
        else if (c == '\t') { fputs("\\t", f); }
        else if (c >= 0x20) { fputc(c, f); }
    }
    fputs("\"}\n", f);
    fclose(f);
}

// Synchronous helper to transcribe a 16 kHz mono 16-bit PCM WAV file directly via libwhisper.so
uint64_t wf_transcribe_wav(const uint8_t *wav_path, size_t path_len, uint8_t *out_buf, size_t out_cap) {
    if (!wav_path || path_len == 0 || path_len >= 1024 || !out_buf || out_cap == 0) return 0;
    pthread_mutex_lock(&g_wh_mu);
    struct whisper_context *ctx = g_wh_ctx;
    int32_t threads = g_wh_threads;
    pthread_mutex_unlock(&g_wh_mu);
    if (!ctx || !p_whisper_full) return 0;

    char p[1024];
    memcpy(p, wav_path, path_len);
    p[path_len] = '\0';
    FILE *f = fopen(p, "rb");
    if (!f) return 0;

    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    if (fsz <= 44) { fclose(f); return 0; }
    fseek(f, 44, SEEK_SET);
    size_t n_samples = (size_t)(fsz - 44) / 2u;
    int16_t *i16 = (int16_t *)malloc(n_samples * sizeof(int16_t));
    float *f32 = (float *)malloc(n_samples * sizeof(float));
    if (!i16 || !f32) { free(i16); free(f32); fclose(f); return 0; }
    size_t rd = fread(i16, sizeof(int16_t), n_samples, f);
    fclose(f);
    for (size_t i = 0; i < rd; i++) f32[i] = (float)i16[i] / 32768.0f;
    free(i16);

    struct whisper_full_params wp = p_whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    wp.n_threads = threads > 0 ? threads : 10;
    wp.language = "en";
    wp.print_progress = false;
    wp.print_realtime = false;
    wp.print_special = false;
    wp.print_timestamps = false;
    wp.no_timestamps = true;
    wp.suppress_blank = true;
    wp.suppress_nst = true;

    char raw[16384];
    raw[0] = '\0';
    size_t pos = 0;
    if (p_whisper_full(ctx, wp, f32, (int)rd) == 0) {
        int nseg = p_whisper_full_n_segments(ctx);
        for (int s = 0; s < nseg; s++) {
            const char *seg = p_whisper_full_get_segment_text(ctx, s);
            if (!seg) continue;
            size_t sl = strlen(seg);
            if (pos + sl + 1 < sizeof(raw)) {
                memcpy(raw + pos, seg, sl);
                pos += sl;
                raw[pos] = '\0';
            }
        }
    }
    free(f32);

    char cleaned[16384];
    clean_whisper_text(raw, cleaned, sizeof(cleaned));
    size_t cl = strlen(cleaned);
    if (cl > out_cap) cl = out_cap;
    memcpy(out_buf, cleaned, cl);
    return (uint64_t)cl;
}
