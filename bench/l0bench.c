/* l0bench: timing arm of the zeolite benchmark suite (docs/benchmarks.md).
 * Runs the SAME one-DMA blob the zeolite `bench latency` suite executes,
 * through the REAL Level-Zero stack (libze_loader + libze_intel_npu), and
 * wall-clocks zeCommandQueueExecuteCommandLists + zeCommandQueueSynchronize
 * per iteration — the submit->complete cycle the zeolite suite measures on
 * its own path. Diagnostic tool only — not part of the zeolite build.
 *
 * build: cc -O2 -o l0bench bench/l0bench.c -I<headers> -ldl
 * run:   LD_LIBRARY_PATH=<loader>:<driver-lib> ZE_ENABLE_ALT_DRIVERS=<driver-lib>/libze_intel_npu.so.1 ./l0bench one-dma.blob 4096 4096 [N]
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include "ze_api.h"
#include "ze_graph_ext.h"

#define CHECK(call, name) do { \
    ze_result_t r_ = (call); \
    if (r_ != ZE_RESULT_SUCCESS) { fprintf(stderr, "%s -> 0x%x\n", name, r_); return 3; } \
} while (0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <blob> [insize] [outsize] [iters] [idle_s]\n", argv[0]); return 1; }
    size_t in_size = argc > 2 ? atol(argv[2]) : 4096;
    size_t out_size = argc > 3 ? atol(argv[3]) : 4096;
    int iters = argc > 4 ? atoi(argv[4]) : 1000;
    int idle_s = argc > 5 ? atoi(argv[5]) : 0;
    setvbuf(stdout, NULL, _IONBF, 0);
    FILE *f = fopen(argv[1], "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *blob = malloc(sz);
    if (fread(blob, 1, sz, f) != (size_t)sz) return 1;
    fclose(f);
    printf("blob: %ld bytes, in %zu out %zu, %d iters\n", sz, in_size, out_size, iters);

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

    double t_setup0 = now_ms();
    ze_graph_desc_t gdesc = {ZE_STRUCTURE_TYPE_GRAPH_DESC, 0, ZE_GRAPH_FORMAT_NATIVE,
                             (size_t)sz, blob, 0, 0};
    ze_graph_handle_t graph;
    CHECK(gtable->pfnCreate(ctx, dev, &gdesc, &graph), "zeGraphCreate");

    void *inbuf, *outbuf;
    ze_device_mem_alloc_desc_t dd = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, 0, 0};
    ze_host_mem_alloc_desc_t hd = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, 0, 0};
    CHECK(allocShared(ctx, &dd, &hd, in_size, 64, dev, &inbuf), "alloc in");
    CHECK(allocShared(ctx, &dd, &hd, out_size, 64, dev, &outbuf), "alloc out");
    memset(inbuf, 0xA5, in_size);
    memset(outbuf, 0, out_size);
    CHECK(gtable->pfnSetArgumentValue(graph, 0, inbuf), "set arg 0");
    CHECK(gtable->pfnSetArgumentValue(graph, 1, outbuf), "set arg 1");

    ze_command_queue_handle_t q;
    ze_command_queue_desc_t qd = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, 0, 0, 0, 0, 0};
    CHECK(qCreate(ctx, dev, &qd, &q), "queue create");
    ze_command_list_handle_t cl;
    ze_command_list_desc_t ld = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, 0, 0};
    CHECK(lCreate(ctx, dev, &ld, &cl), "cmdlist create");
    CHECK(gtable->pfnAppendGraphInitialize(cl, graph, NULL, 0, NULL), "append init");
    CHECK(gtable->pfnAppendGraphExecute(cl, graph, NULL, NULL, 0, NULL), "append execute");
    CHECK(listClose(cl), "close");
    double setup_ms = now_ms() - t_setup0;
    printf("graph+queue+list setup: %.3f ms\n", setup_ms);

    double *t = malloc(sizeof(double) * iters);
    double *t_idle = malloc(sizeof(double) * iters);
    int n_idle = 0;
    for (int i = 0; i < iters; i++) {
        int idled = 0;
        if (idle_s > 0 && (i % 50) == 25) { sleep(idle_s); idled = 1; }
        double t0 = now_ms();
        CHECK(qExec(q, 1, &cl, NULL), "execute");
        CHECK(qSync(q, 60000000000ull), "sync");
        double dt = now_ms() - t0;
        if (idled) t_idle[n_idle++] = dt; else t[i - n_idle] = dt;
    }
    int copy_ok = memcmp(inbuf, outbuf, in_size < out_size ? in_size : out_size) == 0;
    int n_warm = iters - n_idle;
    qsort(t, n_warm, sizeof(double), cmp);
    printf("cold(first) %.3f ms | p50 %.3f | min %.3f | max %.3f | copy %s\n",
           t[0], t[n_warm / 2], t[1], t[n_warm - 1], copy_ok ? "VERIFIED" : "MISMATCH");
    if (n_idle > 0) {
        qsort(t_idle, n_idle, sizeof(double), cmp);
        printf("after %ds idle: n=%d p50 %.3f ms | min %.3f | max %.3f (autosuspend wake via this stack)\n",
               idle_s, n_idle, t_idle[n_idle / 2], t_idle[0], t_idle[n_idle - 1]);
    }
    return 0;
}
