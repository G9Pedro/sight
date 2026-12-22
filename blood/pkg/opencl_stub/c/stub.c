/* A stand-in OpenCL runtime for the fault tests of sight.gpu: the entry points the program calls,
   made to fail in one chosen way. All calls are synchronous and the state is per thread. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum { CONTEXT = 1, QUEUE = 2, PROGRAM = 3, BUFFER = 4, KERNEL = 5 };
enum { NONE, PLATFORMS, DEVICES, INFO, NUMERIC_ERROR, NUMERIC_SIZE, DIMENSIONS, LIMITS,
       CREATE_ERROR, NULL_SUCCESS, HANDLE_WITH_ERROR, BUILD, DISPATCH };
enum { NORMAL, COUNT, ABSENT, NONE_WRITTEN, CHANGED, SIZE_ERROR, DATA_ERROR, SIZE, ACTUAL, UNTERMINATED };

#define FAIL (-42)
#define LOG 64

static _Thread_local struct {
    int32_t fault;
    uint64_t a, b, c;
    uint64_t probes, n_created, n_released, n_ranges;
    uint64_t created[LOG], released[LOG];
    uint32_t dims[LOG];
    size_t global[LOG][2], local[LOG][2];
} s;

static int query_of(int32_t fault) { return s.fault == fault ? (int)s.a : NORMAL; }

static int32_t ids(int q, uint32_t n, void **out, uint32_t *count) {
    if (n == 0) {
        if (count) *count = q == COUNT ? (uint32_t)s.b : 1;
        if (q == SIZE_ERROR) return FAIL;
    } else {
        if (count) *count = q == CHANGED ? 2 : 1;
        if (q != NONE_WRITTEN && out) *out = (void *)(uintptr_t)8;
        if (q == DATA_ERROR) return FAIL;
    }
    return 0;
}

static int32_t platforms(uint32_t n, void **out, uint32_t *count) {
    if (n == 0) s.probes++;
    int q = query_of(PLATFORMS);
    if (q == ABSENT) return -1001;
    return ids(q, n, out, count);
}

static int32_t devices(void *platform, uint64_t kind, uint32_t n, void **out, uint32_t *count) {
    (void)kind;
    if (!platform) return FAIL;
    int q = query_of(DEVICES);
    if (q == ABSENT) return -1;
    return ids(q, n, out, count);
}

static int32_t bytes(const void *data, size_t len, int q, size_t size, void *out, size_t *actual) {
    if (size == 0) {
        if (actual) *actual = q == SIZE ? (size_t)s.b : len;
        if (q == SIZE_ERROR) return FAIL;
    } else {
        if (!out || len > size) return FAIL;
        memcpy(out, data, len);
        if (actual) *actual = q == ACTUAL ? (size_t)s.b : len;
        if (q == DATA_ERROR) return FAIL;
    }
    return 0;
}

static int32_t string(int q, size_t size, void *out, size_t *actual) {
    return bytes(q == UNTERMINATED ? "bad" : "ok", 3, q, size, out, actual);
}

static int32_t info(void *device, uint32_t key, size_t size, void *out, size_t *actual) {
    if (!device) return FAIL;
    size_t group = 256, x = 256, y = 256;
    if (s.fault == LIMITS) group = s.a, x = s.b, y = s.c;
    if (s.fault == NUMERIC_ERROR) return FAIL;
    int q = NORMAL;
    size_t wrong = 0;
    int numeric = s.fault == NUMERIC_SIZE;
    if (numeric) q = ACTUAL;
#define WORD(v) do { int32_t rc = bytes(&(v), sizeof(v), q, size, out, actual); \
        if (numeric && actual) *actual = wrong; return rc; } while (0)
    switch (key) {
    case 0x1003: { uint32_t dims = s.fault == DIMENSIONS ? (uint32_t)s.a : 3; WORD(dims); }
    case 0x1005: { size_t sizes[3] = { x, y, 1 }; WORD(sizes); }
    case 0x1004: WORD(group);
    case 0x1002: case 0x100C: { uint32_t v = UINT32_MAX; WORD(v); }
    case 0x101F: { uint64_t v = UINT64_MAX; WORD(v); }
    case 0x102B: case 0x102C: case 0x102D: case 0x102F:
        return string(query_of(INFO), size, out, actual);
    default: return FAIL;
    }
}

static void *create(uint64_t kind, int32_t *err) {
    int hit = s.a == kind;
    if (err) *err = hit && (s.fault == CREATE_ERROR || s.fault == HANDLE_WITH_ERROR) ? FAIL : 0;
    if (hit && (s.fault == CREATE_ERROR || s.fault == NULL_SUCCESS)) return NULL;
    if (s.n_created < LOG) s.created[s.n_created++] = kind;
    return (void *)(uintptr_t)kind; /* never dereferenced */
}

static int32_t release(void *raw, uint64_t kind) {
    if ((uintptr_t)raw != kind) return FAIL;
    if (s.n_released < LOG) s.released[s.n_released++] = kind;
    return 0;
}
static int32_t release_context(void *h) { return release(h, CONTEXT); }
static int32_t release_queue(void *h) { return release(h, QUEUE); }
static int32_t release_program(void *h) { return release(h, PROGRAM); }
static int32_t release_mem(void *h) { return release(h, BUFFER); }
static int32_t release_kernel(void *h) { return release(h, KERNEL); }

static void *context(const intptr_t *p, uint32_t n, void *const *d, void *cb, void *user, int32_t *err) {
    (void)p; (void)n; (void)d; (void)cb; (void)user;
    return create(CONTEXT, err);
}
static void *queue(void *c, void *d, uint64_t p, int32_t *err) { (void)c; (void)d; (void)p; return create(QUEUE, err); }
static void *program(void *c, uint32_t n, const char **t, const size_t *l, int32_t *err) {
    (void)c; (void)n; (void)t; (void)l;
    return create(PROGRAM, err);
}
static void *kernel(void *p, const char *name, int32_t *err) { (void)p; (void)name; return create(KERNEL, err); }
static void *buffer(void *c, uint64_t f, size_t n, void *host, int32_t *err) {
    (void)c; (void)f; (void)n; (void)host;
    return create(BUFFER, err);
}

static int32_t build(void *p, uint32_t n, void *const *d, const char *o, void *cb, void *user) {
    (void)p; (void)n; (void)d; (void)o; (void)cb; (void)user;
    return s.fault == BUILD ? FAIL : 0;
}
static int32_t build_log(void *p, void *d, uint32_t key, size_t size, void *out, size_t *actual) {
    (void)p; (void)d; (void)key;
    if (s.fault != BUILD) return FAIL;
    return string((int)s.a, size, out, actual);
}

static int32_t enqueue(void *q, void *k, uint32_t dims, const size_t *offset, const size_t *global,
                       const size_t *local, uint32_t waits, void *list, void *event) {
    (void)q; (void)k; (void)offset; (void)waits; (void)list; (void)event;
    if (dims < 1 || dims > 2 || !global || !local) return FAIL;
    if (s.n_ranges < LOG) {
        uint64_t i = s.n_ranges++;
        s.dims[i] = dims;
        memcpy(s.global[i], global, dims * sizeof(size_t));
        memcpy(s.local[i], local, dims * sizeof(size_t));
    }
    return s.fault == DISPATCH ? FAIL : 0;
}
static int32_t transfer(void *q, void *m, uint32_t blocking, size_t offset, size_t size, void *ptr,
                        uint32_t waits, void *list, void *event) {
    (void)q; (void)m; (void)blocking; (void)offset; (void)size; (void)ptr; (void)waits; (void)list; (void)event;
    return FAIL;
}
static int32_t argument(void *k, uint32_t i, size_t size, const void *value) {
    (void)k; (void)i; (void)size; (void)value;
    return FAIL;
}
static int32_t finish(void *q) { (void)q; return FAIL; }

/* The test's side. */

void stub_reset(int32_t fault, uint64_t a, uint64_t b, uint64_t c) {
    memset(&s, 0, sizeof s);
    s.fault = fault, s.a = a, s.b = b, s.c = c;
}

/* In the order of opencl.symbol_name. */
uint64_t stub_entry(uint32_t i) {
    void *const table[] = {
        (void *)platforms, (void *)devices, (void *)info, (void *)context, (void *)release_context,
        (void *)release_queue, (void *)release_program, (void *)queue, (void *)buffer, (void *)release_mem,
        (void *)transfer, (void *)transfer, (void *)program, (void *)build, (void *)build_log,
        (void *)kernel, (void *)release_kernel, (void *)argument, (void *)enqueue, (void *)finish,
    };
    return i < sizeof table / sizeof *table ? (uint64_t)(uintptr_t)table[i] : 0;
}

uint64_t stub_probes(void) { return s.probes; }

static uint64_t copy_log(const uint64_t *from, uint64_t n, uint64_t *out, size_t cap) {
    for (uint64_t i = 0; i < n && i < cap; i++) out[i] = from[i];
    return n;
}
uint64_t stub_created(uint64_t *out, size_t cap) { return copy_log(s.created, s.n_created, out, cap); }
uint64_t stub_released(uint64_t *out, size_t cap) { return copy_log(s.released, s.n_released, out, cap); }
uint64_t stub_range_count(void) { return s.n_ranges; }

/* The dimensions of the i-th dispatch, writing its global and local sizes. */
uint32_t stub_range(uint64_t i, uint64_t *global, size_t global_cap, uint64_t *local, size_t local_cap) {
    if (i >= s.n_ranges) return 0;
    for (uint32_t d = 0; d < s.dims[i] && d < global_cap && d < local_cap; d++)
        global[d] = s.global[i][d], local[d] = s.local[i][d];
    return s.dims[i];
}
