/* l0run: the forward-path reference arm (zeolite #3 rung 0).
 * Loads a compiled VCL ELF blob through Intel's REAL driver stack
 * (libze_loader + libze_intel_npu), queries the argument properties,
 * stages a deterministic input at DEVICE precision, executes ONCE,
 * and dumps the output bytes — the behavioral oracle the zeolite exec
 * path is diffed against (the l0diff class, at full-model scope).
 *
 * usage: l0run <blob> <in-file> <out-file> [dump-args]
 *   in-file:  raw device-precision input bytes (sized from the graph's
 *             own argument metadata); "-" = deterministic pattern fill
 *   out-file: where the device-precision output bytes are written
 *
 * build: cc -O2 -o l0run l0run.c -I<ze_api.h dir> -I<ze_graph_ext.h dir> -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <sys/stat.h>
#include "ze_api.h"
#include "ze_graph_ext.h"

#define CHECK(call, name) do { \
    ze_result_t r_ = (call); \
    if (r_ != ZE_RESULT_SUCCESS) { fprintf(stderr, "%s -> 0x%x\n", name, r_); return 3; } \
} while (0)

static const char *prec_name(uint32_t p) {
    switch (p) {
    case ZE_GRAPH_ARGUMENT_PRECISION_FP32: return "FP32";
    case ZE_GRAPH_ARGUMENT_PRECISION_FP16: return "FP16";
    case ZE_GRAPH_ARGUMENT_PRECISION_BF16: return "BF16";
    case ZE_GRAPH_ARGUMENT_PRECISION_INT64: return "I64";
    case ZE_GRAPH_ARGUMENT_PRECISION_INT32: return "I32";
    case ZE_GRAPH_ARGUMENT_PRECISION_INT16: return "I16";
    case ZE_GRAPH_ARGUMENT_PRECISION_INT8: return "I8";
    case ZE_GRAPH_ARGUMENT_PRECISION_UINT64: return "U64";
    case ZE_GRAPH_ARGUMENT_PRECISION_UINT32: return "U32";
    case ZE_GRAPH_ARGUMENT_PRECISION_UINT16: return "U16";
    case ZE_GRAPH_ARGUMENT_PRECISION_UINT8: return "U8";
    default: return "?";
    }
}

static size_t prec_size(uint32_t p) {
    switch (p) {
    case ZE_GRAPH_ARGUMENT_PRECISION_FP64: case ZE_GRAPH_ARGUMENT_PRECISION_UINT64:
    case ZE_GRAPH_ARGUMENT_PRECISION_INT64: return 8;
    case ZE_GRAPH_ARGUMENT_PRECISION_FP32: case ZE_GRAPH_ARGUMENT_PRECISION_UINT32:
    case ZE_GRAPH_ARGUMENT_PRECISION_INT32: return 4;
    case ZE_GRAPH_ARGUMENT_PRECISION_FP16: case ZE_GRAPH_ARGUMENT_PRECISION_BF16:
    case ZE_GRAPH_ARGUMENT_PRECISION_UINT16: case ZE_GRAPH_ARGUMENT_PRECISION_INT16: return 2;
    case ZE_GRAPH_ARGUMENT_PRECISION_UINT8: case ZE_GRAPH_ARGUMENT_PRECISION_INT8: return 1;
    default: return 0;
    }
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <blob> <in-file|-> <out-file> [dump-args]\n", argv[0]);
        return 1;
    }
    int dump_args = argc > 4;
    setvbuf(stdout, NULL, _IONBF, 0);
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("open blob"); return 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *blob = malloc(sz);
    if (fread(blob, 1, sz, f) != (size_t)sz) return 1;
    fclose(f);
    printf("blob: %ld bytes\n", sz);

    void *h = dlopen("libze_loader.so.1", RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }

    typedef ze_result_t (*pfnInit__)(uint32_t);
    typedef ze_result_t (*pfnDriverGet__)(uint32_t *, ze_driver_handle_t *);
    typedef ze_result_t (*pfnDeviceGet__)(ze_driver_handle_t, uint32_t *, ze_device_handle_t *);
    typedef ze_result_t (*pfnCtxCreate__)(ze_driver_handle_t, const ze_context_desc_t *, ze_context_handle_t *);
    typedef ze_result_t (*pfnGetExtFn__)(ze_driver_handle_t, const char *, void **);
    typedef ze_result_t (*pfnAlloc__)(ze_context_handle_t, ze_device_mem_alloc_desc_t *, ze_host_mem_alloc_desc_t *, size_t, size_t, ze_device_handle_t, void **);
    typedef ze_result_t (*pfnQCreate__)(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t *, ze_command_queue_handle_t *);
    typedef ze_result_t (*pfnLCreate__)(ze_context_handle_t, ze_device_handle_t, const ze_command_list_desc_t *, ze_command_list_handle_t *);
    typedef ze_result_t (*pfnListClose__)(ze_command_list_handle_t);
    typedef ze_result_t (*pfnQueueExec__)(ze_command_queue_handle_t, uint32_t, ze_command_list_handle_t *, void *);
    typedef ze_result_t (*pfnQueueSync__)(ze_command_queue_handle_t, uint64_t);

    pfnInit__ zeInit = dlsym(h, "zeInit");
    pfnDriverGet__ zeDriverGet = dlsym(h, "zeDriverGet");
    pfnDeviceGet__ zeDeviceGet = dlsym(h, "zeDeviceGet");
    pfnCtxCreate__ zeContextCreate = dlsym(h, "zeContextCreate");
    pfnGetExtFn__ zeGetExt = dlsym(h, "zeDriverGetExtensionFunctionAddress");
    pfnAlloc__ allocShared = dlsym(h, "zeMemAllocShared");
    pfnQCreate__ qCreate = dlsym(h, "zeCommandQueueCreate");
    pfnLCreate__ lCreate = dlsym(h, "zeCommandListCreate");
    pfnListClose__ listClose = dlsym(h, "zeCommandListClose");
    pfnQueueExec__ qExec = dlsym(h, "zeCommandQueueExecuteCommandLists");
    pfnQueueSync__ qSync = dlsym(h, "zeCommandQueueSynchronize");

    CHECK(zeInit(0), "zeInit");
    ze_driver_handle_t drv; uint32_t n = 1;
    CHECK(zeDriverGet(&n, &drv), "zeDriverGet");
    ze_device_handle_t dev; n = 1;
    CHECK(zeDeviceGet(drv, &n, &dev), "zeDeviceGet");
    ze_context_handle_t ctx;
    ze_context_desc_t cdesc = {ZE_STRUCTURE_TYPE_CONTEXT_DESC, 0, 0};
    CHECK(zeContextCreate(drv, &cdesc, &ctx), "zeContextCreate");

    ze_graph_dditable_ext_t *gtable;
    CHECK(zeGetExt(drv, ZE_GRAPH_EXT_NAME, (void **)&gtable), "GetExtension(graph)");

    double t0 = (double)clock() / CLOCKS_PER_SEC;
    ze_graph_desc_t gdesc = {ZE_STRUCTURE_TYPE_GRAPH_DESC, 0, ZE_GRAPH_FORMAT_NATIVE,
                             (size_t)sz, blob, 0, 0};
    ze_graph_handle_t graph;
    CHECK(gtable->pfnCreate(ctx, dev, &gdesc, &graph), "zeGraphCreate");
    double t1 = (double)clock() / CLOCKS_PER_SEC;
    printf("graph create: %.1f ms\n", (t1 - t0) * 1e3);

    ze_graph_properties_t gprops = {ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES, 0, 0};
    CHECK(gtable->pfnGetProperties(graph, &gprops), "zeGraphGetProperties");
    uint32_t nargs = gprops.numGraphArgs;
    printf("args: %u\n", nargs);

    /* query every argument: name, type, dims, precisions */
    uint32_t n_in = 0, n_out = 0;
    size_t in_sizes[64] = {0}, out_sizes[64] = {0};
    uint32_t in_dev_prec[64] = {0}, out_dev_prec[64] = {0};
    char in_names[64][256] = {{0}}, out_names[64][256] = {{0}};
    for (uint32_t i = 0; i < nargs && i < 128; i++) {
        ze_graph_argument_properties_t ap = {ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES, 0};
        CHECK(gtable->pfnGetArgumentProperties(graph, i, &ap), "zeGraphGetArgumentProperties");
        size_t elems = 1;
        for (uint32_t d = 0; d < ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE; d++)
            if (ap.dims[d] != 0) elems *= ap.dims[d];
        size_t bytes = elems * prec_size(ap.devicePrecision);
        if (dump_args)
            printf("  arg[%u] %s name '%s' dims [%u,%u,%u,%u,%u] net %s dev %s = %zu B\n",
                   i, ap.type == ZE_GRAPH_ARGUMENT_TYPE_INPUT ? "IN " : "OUT",
                   ap.name, ap.dims[0], ap.dims[1], ap.dims[2], ap.dims[3], ap.dims[4],
                   prec_name(ap.networkPrecision), prec_name(ap.devicePrecision), bytes);
        if (ap.type == ZE_GRAPH_ARGUMENT_TYPE_INPUT) {
            if (n_in < 64) { in_sizes[n_in] = bytes; in_dev_prec[n_in] = ap.devicePrecision;
                             snprintf(in_names[n_in], 256, "%s", ap.name); }
            n_in++;
        } else {
            if (n_out < 64) { out_sizes[n_out] = bytes; out_dev_prec[n_out] = ap.devicePrecision;
                              snprintf(out_names[n_out], 256, "%s", ap.name); }
            n_out++;
        }
    }
    printf("inputs %u outputs %u\n", n_in, n_out);
    if (n_in == 0 || n_out == 0) { fprintf(stderr, "no IO args\n"); return 2; }

    /* allocate + fill the IO buffers (role-aware: one buffer per arg) */
    ze_device_mem_alloc_desc_t dd = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, 0, 0};
    ze_host_mem_alloc_desc_t hd = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, 0, 0};
    void *bufs[128] = {0};
    uint32_t in_arg[64], out_arg[64];
    for (uint32_t k = 0; k < n_in && k < 64; k++) in_arg[k] = 0;
    for (uint32_t k = 0; k < n_out && k < 64; k++) out_arg[k] = 0;
    {
        uint32_t ii = 0, oo = 0;
        for (uint32_t i = 0; i < nargs && i < 128; i++) {
            ze_graph_argument_properties_t ap = {ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES, 0};
            CHECK(gtable->pfnGetArgumentProperties(graph, i, &ap), "zeGraphGetArgumentProperties");
            size_t elems = 1;
            for (uint32_t d = 0; d < ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE; d++)
                if (ap.dims[d] != 0) elems *= ap.dims[d];
            size_t bytes = elems * prec_size(ap.devicePrecision);
            if (bytes == 0) { fprintf(stderr, "arg %u has zero size\n", i); return 2; }
            CHECK(allocShared(ctx, &dd, &hd, bytes, 64, dev, &bufs[i]), "alloc arg");
            if (ap.type == ZE_GRAPH_ARGUMENT_TYPE_INPUT) in_arg[ii++] = i;
            else out_arg[oo++] = i;
        }
    }

    /* The dtype-aware default fill (arm parity with exec-graph — the
     * forward-path protocol, docs/forward-path.md §4 rung 2): integer
     * tensors are the id/length class (input_ids, seqlens_k, ...) and
     * get 1s — LCG garbage there faults the gather/window on ANY stack
     * (DEVICE_LOST at sync, measured on Intel's own UMD); float tensors
     * get the LCG-modulated small-magnitude pattern (f16: 0x3800|lcg in
     * [0.5,1.0); f32: 0x3F000000|lcg in [0.5,1.0)) — finite, spread,
     * never NaN/Inf. */
    void fill_default(void *p, size_t len, uint32_t prec) {
        uint32_t st = 0x20261228u;
        if (prec == ZE_GRAPH_ARGUMENT_PRECISION_INT32 || prec == ZE_GRAPH_ARGUMENT_PRECISION_UINT32 ||
            prec == ZE_GRAPH_ARGUMENT_PRECISION_INT64 || prec == ZE_GRAPH_ARGUMENT_PRECISION_UINT64) {
            memset(p, 0, len);
            if (prec == ZE_GRAPH_ARGUMENT_PRECISION_INT64 || prec == ZE_GRAPH_ARGUMENT_PRECISION_UINT64) {
                for (size_t i = 0; i < len / 8; i++) ((uint32_t *)p)[i * 2] = 1;
            } else {
                for (size_t i = 0; i < len / 4; i++) ((uint32_t *)p)[i] = 1;
            }
            return;
        }
        if (prec == ZE_GRAPH_ARGUMENT_PRECISION_FP16 || prec == ZE_GRAPH_ARGUMENT_PRECISION_BF16) {
            for (size_t i = 0; i < len / 2; i++) {
                st = st * 1664525u + 1013904223u;
                ((uint16_t *)p)[i] = (uint16_t)(0x3800u | (st & 0x03FFu));
            }
            memset((uint8_t *)p + len / 2 * 2, 0, len % 2);
            return;
        }
        /* f32 (and any other 4-byte float class) */
        for (size_t i = 0; i < len / 4; i++) {
            st = st * 1664525u + 1013904223u;
            ((uint32_t *)p)[i] = 0x3F000000u | (st & 0x007FFFFFu);
        }
        memset((uint8_t *)p + len / 4 * 4, 0, len % 4);
    }

    /* stage every input: from the in-DIR when given (each input[k] reads
     * <dir>/input<k>.bin, missing files fall back to the default fill),
     * else the dtype-aware default. input[0] also accepts a plain FILE
     * (the captured replay form). */
    struct stat st_arg;
    int have_dir = (stat(argv[2], &st_arg) == 0 && S_ISDIR(st_arg.st_mode));
    for (uint32_t k = 0; k < n_in; k++) {
        ze_graph_argument_properties_t ap = {ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES, 0};
        CHECK(gtable->pfnGetArgumentProperties(graph, in_arg[k], &ap), "arg props");
        size_t elems = 1;
        for (uint32_t d = 0; d < ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE; d++)
            if (ap.dims[d] != 0) elems *= ap.dims[d];
        size_t len = elems * prec_size(ap.devicePrecision);
        int staged = 0;
        if (have_dir) {
            char path[1024];
            snprintf(path, sizeof path, "%s/input%u.bin", argv[2], k);
            FILE *g = fopen(path, "rb");
            if (g) {
                if (fread(bufs[in_arg[k]], 1, len, g) != len) {
                    fprintf(stderr, "short read on %s\n", path);
                    return 1;
                }
                fclose(g);
                staged = 1;
            }
        } else if (k == 0 && strcmp(argv[2], "-") != 0) {
            FILE *g = fopen(argv[2], "rb");
            if (!g) { perror("open in-file"); return 1; }
            if (fread(bufs[in_arg[k]], 1, len, g) != len) { fprintf(stderr, "short read on input\n"); return 1; }
            fclose(g);
            staged = 1;
        }
        if (!staged)
            fill_default(bufs[in_arg[k]], len, ap.devicePrecision);
    }
    void *inbuf = bufs[in_arg[0]];

    /* zero every output, then bind every argument */
    for (uint32_t k = 0; k < n_out; k++)
        memset(bufs[out_arg[k]], 0, out_sizes[k]);
    for (uint32_t i = 0; i < nargs && i < 128; i++)
        CHECK(gtable->pfnSetArgumentValue(graph, i, bufs[i]), "set arg");

    ze_command_queue_handle_t q;
    ze_command_queue_desc_t qd = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, 0, 0, 0, 0, 0};
    CHECK(qCreate(ctx, dev, &qd, &q), "queue create");
    ze_command_list_handle_t cl;
    ze_command_list_desc_t ld = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, 0, 0};
    CHECK(lCreate(ctx, dev, &ld, &cl), "cmdlist create");
    CHECK(gtable->pfnAppendGraphInitialize(cl, graph, NULL, 0, NULL), "append init");
    CHECK(gtable->pfnAppendGraphExecute(cl, graph, NULL, NULL, 0, NULL), "append execute");
    CHECK(listClose(cl), "close");

    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    CHECK(qExec(q, 1, &cl, NULL), "execute");
    CHECK(qSync(q, 60000000000ull), "sync");
    clock_gettime(CLOCK_MONOTONIC, &b);
    double ms = (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6;
    printf("exec: %.3f ms (cold)\n", ms);

    /* write EVERY output (the arm-B diff set) */
    for (uint32_t k = 0; k < n_out; k++) {
        char outpath[512];
        if (k == 0) snprintf(outpath, sizeof outpath, "%s", argv[3]);
        else snprintf(outpath, sizeof outpath, "%s.%u", argv[3], k);
        FILE *o = fopen(outpath, "wb");
        if (!o) { perror("open out-file"); return 1; }
        if (fwrite(bufs[out_arg[k]], 1, out_sizes[k], o) != out_sizes[k]) { fprintf(stderr, "short write\n"); return 1; }
        fclose(o);
        printf("wrote %zu B output%u\n", out_sizes[k], k);
    }
    void *outbuf = bufs[out_arg[0]];
    (void)outbuf;

    /* also dump EVERY input for the zeolite arm to replay exactly */
    for (uint32_t k = 0; k < n_in; k++) {
        char inpath[512];
        if (k == 0) snprintf(inpath, sizeof inpath, "%s.in", argv[3]);
        else snprintf(inpath, sizeof inpath, "%s.in%u", argv[3], k);
        FILE *io_ = fopen(inpath, "wb");
        fwrite(bufs[in_arg[k]], 1, in_sizes[k], io_);
        fclose(io_);
        printf("wrote %zu B input%u replay\n", in_sizes[k], k);
    }
    return 0;
}
