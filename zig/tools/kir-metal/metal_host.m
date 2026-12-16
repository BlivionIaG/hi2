// HIX2-KIR-METAL Objective-C runtime shim. C ABI consumed by host.zig.
// Creates a Metal device, compiles an MSL file at runtime, binds shared
// buffers, dispatches a named kernel, synchronizes, and copies results back.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum {
    KIR_METAL_BUFFER_READ = 1u << 0,
    KIR_METAL_BUFFER_WRITE = 1u << 1,
};

typedef struct KirMetalBuffer {
    uint32_t index;
    uint32_t flags;
    void *data;
    size_t length;
} KirMetalBuffer;

static void kir_metal_set_error_cstr(char *buf, size_t cap, const char *message) {
    if (buf == NULL || cap == 0) return;
    if (message == NULL) message = "unknown Metal error";
    size_t n = strlen(message);
    if (n >= cap) n = cap - 1;
    memcpy(buf, message, n);
    buf[n] = '\0';
}

static void kir_metal_set_error(char *buf, size_t cap, NSString *message) {
    if (buf == NULL || cap == 0) return;
    const char *text = message != nil ? [message UTF8String] : NULL;
    kir_metal_set_error_cstr(buf, cap, text != NULL ? text : "unknown Metal error");
}

int kir_metal_dispatch_file(
    const char *msl_path,
    const char *kernel_name,
    const KirMetalBuffer *buffers,
    size_t buffer_count,
    uint32_t threads_per_threadgroup,
    uint32_t threadgroups,
    char *error_buf,
    size_t error_cap)
{
    if (msl_path == NULL || kernel_name == NULL ||
        threads_per_threadgroup == 0 || threadgroups == 0 ||
        (buffer_count != 0 && buffers == NULL)) {
        kir_metal_set_error_cstr(error_buf, error_cap, "invalid dispatch arguments");
        return 1;
    }
    for (size_t i = 0; i < buffer_count; i++) {
        if (buffers[i].data == NULL || buffers[i].length == 0) {
            kir_metal_set_error_cstr(error_buf, error_cap, "invalid buffer descriptor");
            return 1;
        }
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            kir_metal_set_error_cstr(error_buf, error_cap, "no Metal device");
            return 2;
        }

        NSError *error = nil;
        NSString *path = [NSString stringWithUTF8String:msl_path];
        if (path == nil) {
            kir_metal_set_error_cstr(error_buf, error_cap, "invalid MSL path encoding");
            return 2;
        }
        NSString *source = [NSString stringWithContentsOfFile:path
                                                     encoding:NSUTF8StringEncoding
                                                        error:&error];
        if (source == nil) {
            kir_metal_set_error(error_buf, error_cap, error != nil ? error.localizedDescription : @"failed to read MSL file");
            return 3;
        }

        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        if (library == nil) {
            kir_metal_set_error(error_buf, error_cap, error != nil ? error.localizedDescription : @"failed to compile MSL");
            return 4;
        }

        NSString *function_name = [NSString stringWithUTF8String:kernel_name];
        if (function_name == nil) {
            kir_metal_set_error_cstr(error_buf, error_cap, "invalid kernel name encoding");
            return 2;
        }
        id<MTLFunction> function = [library newFunctionWithName:function_name];
        if (function == nil) {
            kir_metal_set_error(error_buf, error_cap, [NSString stringWithFormat:@"kernel not found: %s", kernel_name]);
            return 5;
        }

        error = nil;
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (pipeline == nil) {
            kir_metal_set_error(error_buf, error_cap, error != nil ? error.localizedDescription : @"failed to create pipeline state");
            return 6;
        }

        NSMutableArray *metal_buffers = [NSMutableArray arrayWithCapacity:buffer_count];
        for (size_t i = 0; i < buffer_count; i++) {
            const KirMetalBuffer *desc = &buffers[i];
            id<MTLBuffer> metal_buffer = [device newBufferWithLength:desc->length
                                                             options:MTLResourceStorageModeShared];
            if (metal_buffer == nil) {
                kir_metal_set_error_cstr(error_buf, error_cap, "failed to create shared Metal buffer");
                return 7;
            }
            void *contents = [metal_buffer contents];
            if (contents == NULL) {
                kir_metal_set_error_cstr(error_buf, error_cap, "shared Metal buffer has no host contents");
                return 7;
            }
            if ((desc->flags & KIR_METAL_BUFFER_READ) != 0) {
                memcpy(contents, desc->data, desc->length);
            } else {
                memset(contents, 0, desc->length);
            }
            [metal_buffers addObject:metal_buffer];
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            kir_metal_set_error_cstr(error_buf, error_cap, "failed to create Metal command queue");
            return 8;
        }
        id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
        if (command_buffer == nil) {
            kir_metal_set_error_cstr(error_buf, error_cap, "failed to create Metal command buffer");
            return 8;
        }
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (encoder == nil) {
            kir_metal_set_error_cstr(error_buf, error_cap, "failed to create Metal compute encoder");
            return 8;
        }

        [encoder setComputePipelineState:pipeline];
        for (size_t i = 0; i < buffer_count; i++) {
            id<MTLBuffer> metal_buffer = (id<MTLBuffer>)[metal_buffers objectAtIndex:i];
            [encoder setBuffer:metal_buffer offset:0 atIndex:buffers[i].index];
        }
        [encoder dispatchThreadgroups:MTLSizeMake(threadgroups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads_per_threadgroup, 1, 1)];
        [encoder endEncoding];

        [command_buffer commit];
        [command_buffer waitUntilCompleted];

        if (command_buffer.status != MTLCommandBufferStatusCompleted) {
            NSError *command_error = command_buffer.error;
            kir_metal_set_error(error_buf, error_cap,
                command_error != nil ? command_error.localizedDescription : @"Metal command buffer failed");
            return 9;
        }

        for (size_t i = 0; i < buffer_count; i++) {
            if ((buffers[i].flags & KIR_METAL_BUFFER_WRITE) != 0) {
                id<MTLBuffer> metal_buffer = (id<MTLBuffer>)[metal_buffers objectAtIndex:i];
                memcpy(buffers[i].data, [metal_buffer contents], buffers[i].length);
            }
        }
    }
    return 0;
}
