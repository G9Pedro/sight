/* One C function per call through an OpenCL entry point: `fp` is its address, the rest its arguments. */
#include <stdint.h>

int32_t sight_cl_platform_count(uint64_t fp, uint32_t n, uint64_t out, uint32_t * count) {
    return ((int32_t (*)(uint32_t, uint64_t, uint32_t *))(uintptr_t)fp)(n, out, count);
}

int32_t sight_cl_platforms(uint64_t fp, uint32_t n, uint64_t * out, uint32_t * count) {
    return ((int32_t (*)(uint32_t, uint64_t *, uint32_t *))(uintptr_t)fp)(n, out, count);
}

int32_t sight_cl_device_count(uint64_t fp, uint64_t platform, uint64_t kind, uint32_t n, uint64_t out, uint32_t * count) {
    return ((int32_t (*)(uint64_t, uint64_t, uint32_t, uint64_t, uint32_t *))(uintptr_t)fp)(platform, kind, n, out, count);
}

int32_t sight_cl_devices(uint64_t fp, uint64_t platform, uint64_t kind, uint32_t n, uint64_t * out, uint32_t * count) {
    return ((int32_t (*)(uint64_t, uint64_t, uint32_t, uint64_t *, uint32_t *))(uintptr_t)fp)(platform, kind, n, out, count);
}

int32_t sight_cl_info_u32(uint64_t fp, uint64_t device, uint32_t param, uint64_t size, uint32_t * out, uint64_t * actual) {
    return ((int32_t (*)(uint64_t, uint32_t, uint64_t, uint32_t *, uint64_t *))(uintptr_t)fp)(device, param, size, out, actual);
}

int32_t sight_cl_info_u64(uint64_t fp, uint64_t device, uint32_t param, uint64_t size, uint64_t * out, uint64_t * actual) {
    return ((int32_t (*)(uint64_t, uint32_t, uint64_t, uint64_t *, uint64_t *))(uintptr_t)fp)(device, param, size, out, actual);
}

int32_t sight_cl_info_size(uint64_t fp, uint64_t device, uint32_t param, uint64_t size, uint64_t out, uint64_t * actual) {
    return ((int32_t (*)(uint64_t, uint32_t, uint64_t, uint64_t, uint64_t *))(uintptr_t)fp)(device, param, size, out, actual);
}

int32_t sight_cl_info_bytes(uint64_t fp, uint64_t device, uint32_t param, uint64_t size, uint8_t * out, uint64_t * actual) {
    return ((int32_t (*)(uint64_t, uint32_t, uint64_t, uint8_t *, uint64_t *))(uintptr_t)fp)(device, param, size, out, actual);
}

int32_t sight_cl_log_size(uint64_t fp, uint64_t program, uint64_t device, uint32_t param, uint64_t size, uint64_t out, uint64_t * actual) {
    return ((int32_t (*)(uint64_t, uint64_t, uint32_t, uint64_t, uint64_t, uint64_t *))(uintptr_t)fp)(program, device, param, size, out, actual);
}

int32_t sight_cl_log_bytes(uint64_t fp, uint64_t program, uint64_t device, uint32_t param, uint64_t size, uint8_t * out, uint64_t * actual) {
    return ((int32_t (*)(uint64_t, uint64_t, uint32_t, uint64_t, uint8_t *, uint64_t *))(uintptr_t)fp)(program, device, param, size, out, actual);
}

uint64_t sight_cl_create_context(uint64_t fp, uint64_t properties, uint32_t n, const uint64_t * devices, uint64_t notify, uint64_t user, int32_t * err) {
    return ((uint64_t (*)(uint64_t, uint32_t, const uint64_t *, uint64_t, uint64_t, int32_t *))(uintptr_t)fp)(properties, n, devices, notify, user, err);
}

int32_t sight_cl_release(uint64_t fp, uint64_t handle) {
    return ((int32_t (*)(uint64_t))(uintptr_t)fp)(handle);
}

uint64_t sight_cl_create_queue(uint64_t fp, uint64_t context, uint64_t device, uint64_t properties, int32_t * err) {
    return ((uint64_t (*)(uint64_t, uint64_t, uint64_t, int32_t *))(uintptr_t)fp)(context, device, properties, err);
}

uint64_t sight_cl_create_program(uint64_t fp, uint64_t context, uint32_t n, const uint64_t * strings, const uint64_t * lengths, int32_t * err) {
    return ((uint64_t (*)(uint64_t, uint32_t, const uint64_t *, const uint64_t *, int32_t *))(uintptr_t)fp)(context, n, strings, lengths, err);
}

int32_t sight_cl_build_program(uint64_t fp, uint64_t program, uint32_t n, const uint64_t * devices, const char * options, uint64_t notify, uint64_t user) {
    return ((int32_t (*)(uint64_t, uint32_t, const uint64_t *, const char *, uint64_t, uint64_t))(uintptr_t)fp)(program, n, devices, options, notify, user);
}

uint64_t sight_cl_create_kernel(uint64_t fp, uint64_t program, const char * name, int32_t * err) {
    return ((uint64_t (*)(uint64_t, const char *, int32_t *))(uintptr_t)fp)(program, name, err);
}

uint64_t sight_cl_create_buffer_empty(uint64_t fp, uint64_t context, uint64_t flags, uint64_t size, uint64_t host, int32_t * err) {
    return ((uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, int32_t *))(uintptr_t)fp)(context, flags, size, host, err);
}

int32_t sight_cl_enqueue_range(uint64_t fp, uint64_t queue, uint64_t kernel, uint32_t dims, uint64_t offset, const uint64_t * global, const uint64_t * local, uint32_t waits, uint64_t wait_list, uint64_t event) {
    return ((int32_t (*)(uint64_t, uint64_t, uint32_t, uint64_t, const uint64_t *, const uint64_t *, uint32_t, uint64_t, uint64_t))(uintptr_t)fp)(queue, kernel, dims, offset, global, local, waits, wait_list, event);
}

int32_t sight_cl_finish(uint64_t fp, uint64_t queue) {
    return ((int32_t (*)(uint64_t))(uintptr_t)fp)(queue);
}

uint64_t sight_cl_create_buffer_f32(uint64_t fp, uint64_t context, uint64_t flags, uint64_t size, const float * host, int32_t * err) {
    return ((uint64_t (*)(uint64_t, uint64_t, uint64_t, const float *, int32_t *))(uintptr_t)fp)(context, flags, size, host, err);
}

int32_t sight_cl_write_f32(uint64_t fp, uint64_t queue, uint64_t buffer, uint32_t blocking, uint64_t offset, uint64_t size, const float * data, uint32_t waits, uint64_t wait_list, uint64_t event) {
    return ((int32_t (*)(uint64_t, uint64_t, uint32_t, uint64_t, uint64_t, const float *, uint32_t, uint64_t, uint64_t))(uintptr_t)fp)(queue, buffer, blocking, offset, size, data, waits, wait_list, event);
}

int32_t sight_cl_read_f32(uint64_t fp, uint64_t queue, uint64_t buffer, uint32_t blocking, uint64_t offset, uint64_t size, float * out, uint32_t waits, uint64_t wait_list, uint64_t event) {
    return ((int32_t (*)(uint64_t, uint64_t, uint32_t, uint64_t, uint64_t, float *, uint32_t, uint64_t, uint64_t))(uintptr_t)fp)(queue, buffer, blocking, offset, size, out, waits, wait_list, event);
}

uint64_t sight_cl_create_buffer_u32(uint64_t fp, uint64_t context, uint64_t flags, uint64_t size, const uint32_t * host, int32_t * err) {
    return ((uint64_t (*)(uint64_t, uint64_t, uint64_t, const uint32_t *, int32_t *))(uintptr_t)fp)(context, flags, size, host, err);
}

int32_t sight_cl_write_u32(uint64_t fp, uint64_t queue, uint64_t buffer, uint32_t blocking, uint64_t offset, uint64_t size, const uint32_t * data, uint32_t waits, uint64_t wait_list, uint64_t event) {
    return ((int32_t (*)(uint64_t, uint64_t, uint32_t, uint64_t, uint64_t, const uint32_t *, uint32_t, uint64_t, uint64_t))(uintptr_t)fp)(queue, buffer, blocking, offset, size, data, waits, wait_list, event);
}

int32_t sight_cl_read_u32(uint64_t fp, uint64_t queue, uint64_t buffer, uint32_t blocking, uint64_t offset, uint64_t size, uint32_t * out, uint32_t waits, uint64_t wait_list, uint64_t event) {
    return ((int32_t (*)(uint64_t, uint64_t, uint32_t, uint64_t, uint64_t, uint32_t *, uint32_t, uint64_t, uint64_t))(uintptr_t)fp)(queue, buffer, blocking, offset, size, out, waits, wait_list, event);
}

uint64_t sight_cl_create_buffer_u8(uint64_t fp, uint64_t context, uint64_t flags, uint64_t size, const uint8_t * host, int32_t * err) {
    return ((uint64_t (*)(uint64_t, uint64_t, uint64_t, const uint8_t *, int32_t *))(uintptr_t)fp)(context, flags, size, host, err);
}

int32_t sight_cl_write_u8(uint64_t fp, uint64_t queue, uint64_t buffer, uint32_t blocking, uint64_t offset, uint64_t size, const uint8_t * data, uint32_t waits, uint64_t wait_list, uint64_t event) {
    return ((int32_t (*)(uint64_t, uint64_t, uint32_t, uint64_t, uint64_t, const uint8_t *, uint32_t, uint64_t, uint64_t))(uintptr_t)fp)(queue, buffer, blocking, offset, size, data, waits, wait_list, event);
}

int32_t sight_cl_read_u8(uint64_t fp, uint64_t queue, uint64_t buffer, uint32_t blocking, uint64_t offset, uint64_t size, uint8_t * out, uint32_t waits, uint64_t wait_list, uint64_t event) {
    return ((int32_t (*)(uint64_t, uint64_t, uint32_t, uint64_t, uint64_t, uint8_t *, uint32_t, uint64_t, uint64_t))(uintptr_t)fp)(queue, buffer, blocking, offset, size, out, waits, wait_list, event);
}

uint64_t sight_cl_create_buffer_plane(uint64_t fp, uint64_t context, uint64_t flags, uint64_t size, const float * host, int32_t * err) {
    return ((uint64_t (*)(uint64_t, uint64_t, uint64_t, const float *, int32_t *))(uintptr_t)fp)(context, flags, size, host, err);
}

int32_t sight_cl_write_plane(uint64_t fp, uint64_t queue, uint64_t buffer, uint32_t blocking, uint64_t offset, uint64_t size, const float * data, uint32_t waits, uint64_t wait_list, uint64_t event) {
    return ((int32_t (*)(uint64_t, uint64_t, uint32_t, uint64_t, uint64_t, const float *, uint32_t, uint64_t, uint64_t))(uintptr_t)fp)(queue, buffer, blocking, offset, size, data, waits, wait_list, event);
}

int32_t sight_cl_read_plane(uint64_t fp, uint64_t queue, uint64_t buffer, uint32_t blocking, uint64_t offset, uint64_t size, float * out, uint32_t waits, uint64_t wait_list, uint64_t event) {
    return ((int32_t (*)(uint64_t, uint64_t, uint32_t, uint64_t, uint64_t, float *, uint32_t, uint64_t, uint64_t))(uintptr_t)fp)(queue, buffer, blocking, offset, size, out, waits, wait_list, event);
}

int32_t sight_cl_set_arg_mem(uint64_t fp, uint64_t kernel, uint32_t index, uint64_t size, uint64_t * value) {
    return ((int32_t (*)(uint64_t, uint32_t, uint64_t, uint64_t *))(uintptr_t)fp)(kernel, index, size, value);
}

int32_t sight_cl_set_arg_i32(uint64_t fp, uint64_t kernel, uint32_t index, uint64_t size, int32_t * value) {
    return ((int32_t (*)(uint64_t, uint32_t, uint64_t, int32_t *))(uintptr_t)fp)(kernel, index, size, value);
}

int32_t sight_cl_set_arg_u32(uint64_t fp, uint64_t kernel, uint32_t index, uint64_t size, uint32_t * value) {
    return ((int32_t (*)(uint64_t, uint32_t, uint64_t, uint32_t *))(uintptr_t)fp)(kernel, index, size, value);
}

int32_t sight_cl_set_arg_f32(uint64_t fp, uint64_t kernel, uint32_t index, uint64_t size, float * value) {
    return ((int32_t (*)(uint64_t, uint32_t, uint64_t, float *))(uintptr_t)fp)(kernel, index, size, value);
}
