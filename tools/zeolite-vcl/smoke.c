/*
 * smoke.c — drives the zeolite-vcl cdylib through the real C ABI
 * (dlopen + the npu_driver_compiler.h surface), the way the OpenVINO
 * NPU plugin consumes libopenvino_intel_npu_compiler.so.
 *
 * Build: cc smoke.c -o smoke -ldl && LD_LIBRARY_PATH=../target/debug ./smoke
 */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

/* the ABI types, verbatim from npu_driver_compiler.h */
typedef struct __vcl_compiler_handle_t *vcl_compiler_handle_t;
typedef struct __vcl_log_handle_t *vcl_log_handle_t;
typedef struct { uint16_t major; uint16_t minor; } vcl_version_info_t;
typedef enum { VCL_RESULT_SUCCESS = 0, VCL_RESULT_ERROR_INVALID_ARGUMENT = 0x78000004 } vcl_result_t;
typedef enum { VCL_LOG_NONE = 0, VCL_LOG_ERROR = 1, VCL_LOG_INFO = 3 } vcl_log_level_t;
typedef struct { uint64_t size; uint32_t deviceID; uint16_t revision; uint32_t tileCount; } vcl_device_desc_t;
typedef struct { vcl_version_info_t version; vcl_log_level_t debugLevel; } vcl_compiler_desc_t;
typedef struct { const char *id; vcl_version_info_t version; uint32_t supportedOpsets; } vcl_compiler_properties_t;

typedef vcl_result_t (*fn_get_version)(vcl_version_info_t *, vcl_version_info_t *);
typedef vcl_result_t (*fn_create)(vcl_compiler_desc_t *, vcl_device_desc_t *, vcl_compiler_handle_t *,
                                  vcl_log_handle_t *);
typedef vcl_result_t (*fn_get_props)(vcl_compiler_handle_t, vcl_compiler_properties_t *);
typedef vcl_result_t (*fn_get_options)(vcl_compiler_handle_t, char *, uint64_t *);
typedef vcl_result_t (*fn_log_string)(vcl_log_handle_t, size_t *, char *);
typedef vcl_result_t (*fn_destroy)(vcl_compiler_handle_t);

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { printf("FAIL: %s\n", #cond); failures++; } } while (0)

int main(void) {
    void *h = dlopen("libzeolite_vcl.so", RTLD_NOW);
    if (!h) { printf("FAIL: dlopen: %s\n", dlerror()); return 1; }

    fn_get_version vclGetVersion = (fn_get_version)dlsym(h, "vclGetVersion");
    fn_create vclCompilerCreate = (fn_create)dlsym(h, "vclCompilerCreate");
    fn_get_props vclCompilerGetProperties = (fn_get_props)dlsym(h, "vclCompilerGetProperties");
    fn_get_options vclGetCompilerSupportedOptions = (fn_get_options)dlsym(h, "vclGetCompilerSupportedOptions");
    fn_log_string vclLogHandleGetString = (fn_log_string)dlsym(h, "vclLogHandleGetString");
    fn_destroy vclCompilerDestroy = (fn_destroy)dlsym(h, "vclCompilerDestroy");
    CHECK(vclGetVersion && vclCompilerCreate && vclCompilerGetProperties &&
          vclGetCompilerSupportedOptions && vclLogHandleGetString && vclCompilerDestroy);

    vcl_version_info_t cv = {0, 0}, pv = {0, 0};
    CHECK(vclGetVersion(&cv, &pv) == VCL_RESULT_SUCCESS);
    CHECK(cv.major == 7 && cv.minor == 10);
    CHECK(pv.major == 2 && pv.minor == 0);

    /* create a compiler for LunarLake (deviceID 0x643E) */
    vcl_compiler_desc_t cdesc = { {7, 10}, VCL_LOG_ERROR };
    vcl_device_desc_t ddesc = { sizeof(ddesc), 0x643E, 0, 2 };
    vcl_compiler_handle_t compiler = NULL;
    vcl_log_handle_t log = NULL;
    CHECK(vclCompilerCreate(&cdesc, &ddesc, &compiler, &log) == VCL_RESULT_SUCCESS);
    CHECK(compiler != NULL && log != NULL);

    vcl_compiler_properties_t props = {0};
    CHECK(vclCompilerGetProperties(compiler, &props) == VCL_RESULT_SUCCESS);
    CHECK(props.version.major == 8 && props.version.minor == 5);
    CHECK(props.supportedOpsets == 11);
    CHECK(props.id != NULL && strlen(props.id) > 0);
    printf("compiler id: %s, version %u.%u, opsets %u\n",
           props.id, props.version.major, props.version.minor, props.supportedOpsets);

    /* two-call options protocol */
    uint64_t size = 0;
    CHECK(vclGetCompilerSupportedOptions(compiler, NULL, &size) == VCL_RESULT_SUCCESS);
    CHECK(size > 100);
    char *opts = calloc(1, size);
    CHECK(vclGetCompilerSupportedOptions(compiler, opts, &size) == VCL_RESULT_SUCCESS);
    CHECK(strstr(opts, "NPU_TILES") != NULL);
    CHECK(strstr(opts, "NPU_ENABLE_STRIDES_FOR") != NULL); /* NPU40XX family */
    printf("options (%llu bytes): %.60s...\n", (unsigned long long)size, opts);
    free(opts);

    /* the log handle carries the deferred-backend error message */
    size_t log_size = 0;
    CHECK(vclLogHandleGetString(log, &log_size, NULL) == VCL_RESULT_SUCCESS);
    CHECK(log_size == 0); /* no errors yet */

    CHECK(vclCompilerDestroy(compiler) == VCL_RESULT_SUCCESS);

    if (failures == 0) {
        printf("smoke: PASS\n");
        return 0;
    }
    printf("smoke: %d FAILURES\n", failures);
    return 1;
}
