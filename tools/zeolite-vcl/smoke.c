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
typedef struct __vcl_executable_handle_t *vcl_executable_handle_t;
typedef struct { uint16_t major; uint16_t minor; } vcl_version_info_t;
typedef enum { VCL_RESULT_SUCCESS = 0, VCL_RESULT_ERROR_UNSUPPORTED_FEATURE = 0x78000003,
               VCL_RESULT_ERROR_INVALID_ARGUMENT = 0x78000004 } vcl_result_t;
typedef enum { VCL_LOG_NONE = 0, VCL_LOG_ERROR = 1, VCL_LOG_INFO = 3 } vcl_log_level_t;
typedef struct { uint64_t size; uint32_t deviceID; uint16_t revision; uint32_t tileCount; } vcl_device_desc_t;
typedef struct { vcl_version_info_t version; vcl_log_level_t debugLevel; } vcl_compiler_desc_t;
typedef struct { const char *id; vcl_version_info_t version; uint32_t supportedOpsets; } vcl_compiler_properties_t;
typedef struct { const uint8_t *model_ir_data; uint64_t model_ir_size; const char *options;
                 uint64_t options_size; } vcl_executable_desc_t;

typedef vcl_result_t (*fn_get_version)(vcl_version_info_t *, vcl_version_info_t *);
typedef vcl_result_t (*fn_create)(vcl_compiler_desc_t *, vcl_device_desc_t *, vcl_compiler_handle_t *,
                                  vcl_log_handle_t *);
typedef vcl_result_t (*fn_get_props)(vcl_compiler_handle_t, vcl_compiler_properties_t *);
typedef vcl_result_t (*fn_get_options)(vcl_compiler_handle_t, char *, uint64_t *);
typedef vcl_result_t (*fn_log_string)(vcl_log_handle_t, size_t *, char *);
typedef vcl_result_t (*fn_destroy)(vcl_compiler_handle_t);
typedef vcl_result_t (*fn_exec_create)(vcl_compiler_handle_t, vcl_executable_desc_t,
                                       vcl_executable_handle_t *);

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { printf("FAIL: %s\n", #cond); failures++; } } while (0)

static uint8_t *read_file(const char *path, uint64_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc(n ? n : 1);
    if (fread(buf, 1, n, f) != (size_t)n) { fclose(f); free(buf); return NULL; }
    fclose(f);
    *out_size = (uint64_t)n;
    return buf;
}

/* The vcl model-ir stream: vcl_version_info_t(8.5) + u32 count(2) +
 * u64 xml_size + xml + u64 bin_size + bin (xml_deserializer.cpp:76-160). */
static uint8_t *marshal_stream(const uint8_t *xml, uint64_t xml_size, const uint8_t *bin, uint64_t bin_size,
                               uint64_t *out_size) {
    *out_size = 4 + 4 + 8 + xml_size + 8 + bin_size;
    uint8_t *s = malloc(*out_size);
    uint8_t *p = s;
    uint16_t maj = 8, min = 5; uint32_t cnt = 2;
    memcpy(p, &maj, 2); p += 2; memcpy(p, &min, 2); p += 2;
    memcpy(p, &cnt, 4); p += 4;
    memcpy(p, &xml_size, 8); p += 8; memcpy(p, xml, xml_size); p += xml_size;
    memcpy(p, &bin_size, 8); p += 8; memcpy(p, bin, bin_size);
    return s;
}

int main(int argc, char **argv) {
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

    /* wave-2 import smoke: drive a real corpus OV IR through
     * vclExecutableCreate — the frontend parses + imports it (the log
     * reports the imported graph); the COMPILE step is still the honest
     * UNSUPPORTED_FEATURE (the pass pipeline is a later wave). */
    if (argc >= 3) {
        fn_exec_create vclExecutableCreate = (fn_exec_create)dlsym(h, "vclExecutableCreate");
        CHECK(vclExecutableCreate != NULL);
        uint64_t xml_size = 0, bin_size = 0;
        uint8_t *xml = read_file(argv[1], &xml_size);
        uint8_t *bin = read_file(argv[2], &bin_size);
        CHECK(xml != NULL && bin != NULL);
        if (xml && bin) {
            uint64_t stream_size = 0;
            uint8_t *stream = marshal_stream(xml, xml_size, bin, bin_size, &stream_size);
            vcl_executable_desc_t edesc = { stream, stream_size, "", 0 };
            vcl_executable_handle_t exe = NULL;
            vcl_result_t r = vclExecutableCreate(compiler, edesc, &exe);
            CHECK(r == VCL_RESULT_ERROR_UNSUPPORTED_FEATURE);
            CHECK(exe == NULL);
            /* the log now carries the import report */
            CHECK(vclLogHandleGetString(log, &log_size, NULL) == VCL_RESULT_SUCCESS);
            char *logbuf = calloc(1, log_size + 1);
            CHECK(vclLogHandleGetString(log, &log_size, logbuf) == VCL_RESULT_SUCCESS);
            CHECK(strstr(logbuf, "imported") != NULL);
            printf("import: %s", strstr(logbuf, "imported"));
            free(logbuf);
            free(stream);
        }
        free(xml);
        free(bin);
    }

    CHECK(vclCompilerDestroy(compiler) == VCL_RESULT_SUCCESS);

    if (failures == 0) {
        printf("smoke: PASS\n");
        return 0;
    }
    printf("smoke: %d FAILURES\n", failures);
    return 1;
}
