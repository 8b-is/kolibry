#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef struct KolibryMetalModelConfigC {
    uint32_t n_layers;
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq;
    float    rope_theta;
    float    rms_eps;
    uint32_t rope_neox;
} KolibryMetalModelConfigC;

typedef struct KolibryMetalLayerDescC {
    const float*   attn_norm_f32;
    const float*   ffn_norm_f32;
    const uint8_t* wq_packed;
    float          wq_scale;
    const uint8_t* wk_packed;
    float          wk_scale;
    const uint8_t* wv_packed;
    float          wv_scale;
    const uint8_t* wo_packed;
    float          wo_scale;
    const uint8_t* w_gate_packed;
    float          w_gate_scale;
    const uint8_t* w_up_packed;
    float          w_up_scale;
    const uint8_t* w_down_packed;
    float          w_down_scale;
    const float*   steer_vec_f32;
    float          steer_alpha;
} KolibryMetalLayerDescC;

@interface KolibryMetalCtxObj : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLComputePipelineState> pso_gemv_i8_exact;
@property (nonatomic, strong) id<MTLComputePipelineState> pso_gemv_lut_f32;
@property (nonatomic, strong) id<MTLComputePipelineState> pso_swiglu_lut_f32;
@property (nonatomic, strong) id<MTLComputePipelineState> pso_embed_f32;
@property (nonatomic, strong) id<MTLComputePipelineState> pso_rmsnorm_h16;
@property (nonatomic, strong) id<MTLComputePipelineState> pso_rope_kv_write;
@property (nonatomic, strong) id<MTLComputePipelineState> pso_gqa_attn_h16;
@property (nonatomic, strong) id<MTLComputePipelineState> pso_argmax_f32;
@property (nonatomic, strong) id<MTLComputePipelineState> pso_int2_g32_i8;
@property (nonatomic, strong) id<MTLComputePipelineState> pso_q4k_f32;
@property (nonatomic, strong) id<MTLComputePipelineState> pso_pack5_gemv_f32;
@property (nonatomic, strong) id<MTLComputePipelineState> pso_steer_add_f32;
@end

@implementation KolibryMetalCtxObj
@end

@interface KolibryMetalBufferPairObj : NSObject
@property (nonatomic, strong) id<MTLBuffer> buf;
@property (nonatomic, assign) size_t bytes;
@end

@implementation KolibryMetalBufferPairObj
@end

@interface KolibryMetalGemvScratchObj : NSObject
@property (nonatomic, strong) id<MTLBuffer> buf_w;
@property (nonatomic, strong) id<MTLBuffer> buf_x;
@property (nonatomic, strong) id<MTLBuffer> buf_y;
@property (nonatomic, assign) size_t cap_w;
@property (nonatomic, assign) size_t cap_x;
@property (nonatomic, assign) size_t cap_y;
@end

@implementation KolibryMetalGemvScratchObj
@end

@interface KolibryMetalLayerObj : NSObject
@property (nonatomic, strong) id<MTLBuffer> buf_attn_norm;
@property (nonatomic, strong) id<MTLBuffer> buf_ffn_norm;
@property (nonatomic, strong) id<MTLBuffer> buf_wq;
@property (nonatomic, strong) id<MTLBuffer> buf_wk;
@property (nonatomic, strong) id<MTLBuffer> buf_wv;
@property (nonatomic, strong) id<MTLBuffer> buf_wo;
@property (nonatomic, strong) id<MTLBuffer> buf_w_gate;
@property (nonatomic, strong) id<MTLBuffer> buf_w_up;
@property (nonatomic, strong) id<MTLBuffer> buf_w_down;
@property (nonatomic, strong) id<MTLBuffer> buf_k_cache;
@property (nonatomic, strong) id<MTLBuffer> buf_v_cache;
@property (nonatomic, strong) id<MTLBuffer> buf_steer_vec;
@property (nonatomic, assign) float wq_scale;
@property (nonatomic, assign) float wk_scale;
@property (nonatomic, assign) float wv_scale;
@property (nonatomic, assign) float wo_scale;
@property (nonatomic, assign) float w_gate_scale;
@property (nonatomic, assign) float w_up_scale;
@property (nonatomic, assign) float w_down_scale;
@property (nonatomic, assign) float steer_alpha;
@end

@implementation KolibryMetalLayerObj
@end

@interface KolibryMetalModelObj : NSObject
@property (nonatomic, strong) KolibryMetalCtxObj* ctx;
@property (nonatomic, assign) KolibryMetalModelConfigC cfg;
@property (nonatomic, strong) id<MTLBuffer> buf_token_emb;
@property (nonatomic, strong) id<MTLBuffer> buf_norm_out;
@property (nonatomic, strong) id<MTLBuffer> buf_lm_head;
@property (nonatomic, assign) float lm_head_scale;
@property (nonatomic, strong) NSMutableArray<KolibryMetalLayerObj*>* layers;
@property (nonatomic, strong) id<MTLBuffer> buf_x_f32;
@property (nonatomic, strong) id<MTLBuffer> buf_xn_h16;
@property (nonatomic, strong) id<MTLBuffer> buf_q_f32;
@property (nonatomic, strong) id<MTLBuffer> buf_k_f32;
@property (nonatomic, strong) id<MTLBuffer> buf_v_f32;
@property (nonatomic, strong) id<MTLBuffer> buf_att_h16;
@property (nonatomic, strong) id<MTLBuffer> buf_hb_h16;
@property (nonatomic, strong) id<MTLBuffer> buf_logits_f32;
@property (nonatomic, strong) id<MTLBuffer> buf_next_token;
@end

@implementation KolibryMetalModelObj
@end

static id<MTLComputePipelineState> kolibry_make_pso(
    id<MTLDevice> dev,
    id<MTLLibrary> lib,
    NSString* fn_name
) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) {
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso || err) {
        return nil;
    }
    return pso;
}

static id<MTLBuffer> kolibry_shared_buf_from_bytes(
    id<MTLDevice> dev,
    const void* src,
    size_t len
) {
    if (len == 0) {
        len = 16;
    }
    if (src) {
        return [dev newBufferWithBytes:src length:len options:MTLResourceStorageModeShared];
    }
    id<MTLBuffer> b = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    if (b) {
        memset(b.contents, 0, len);
    }
    return b;
}

void* kolibry_metal_ctx_create_from_data(
    const uint8_t* metallib_bytes,
    size_t metallib_len,
    char* name_out,
    size_t name_cap,
    uint64_t* max_working_set_out
) {
    if (!metallib_bytes || metallib_len == 0) {
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            return NULL;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            return NULL;
        }
        dispatch_data_t ddata = dispatch_data_create(
            metallib_bytes,
            metallib_len,
            NULL,
            DISPATCH_DATA_DESTRUCTOR_DEFAULT
        );
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithData:ddata error:&err];
        if (!lib || err) {
            return NULL;
        }

        KolibryMetalCtxObj* obj = [[KolibryMetalCtxObj alloc] init];
        obj.device = dev;
        obj.queue = q;
        obj.pso_gemv_i8_exact = kolibry_make_pso(dev, lib, @"kolibry_ternary_gemv_i8_exact");
        obj.pso_gemv_lut_f32  = kolibry_make_pso(dev, lib, @"kolibry_ternary_gemv_lut_f32");
        obj.pso_swiglu_lut_f32 = kolibry_make_pso(dev, lib, @"kolibry_ternary_swiglu_lut_f32");
        obj.pso_embed_f32     = kolibry_make_pso(dev, lib, @"kolibry_embed_lookup_f32");
        obj.pso_rmsnorm_h16   = kolibry_make_pso(dev, lib, @"kolibry_rmsnorm_f32_to_h16");
        obj.pso_rope_kv_write = kolibry_make_pso(dev, lib, @"kolibry_rope_kv_write_f32");
        obj.pso_gqa_attn_h16  = kolibry_make_pso(dev, lib, @"kolibry_gqa_attn_decode_h16");
        obj.pso_argmax_f32    = kolibry_make_pso(dev, lib, @"kolibry_argmax_f32");
        obj.pso_int2_g32_i8   = kolibry_make_pso(dev, lib, @"kolibry_int2_g32_gemv_i8");
        obj.pso_q4k_f32       = kolibry_make_pso(dev, lib, @"kolibry_q4k_gemv_f32");
        obj.pso_pack5_gemv_f32 = kolibry_make_pso(dev, lib, @"kolibry_pack5_gemv_f32");
        obj.pso_steer_add_f32  = kolibry_make_pso(dev, lib, @"kolibry_steer_add_f32");

        if (!obj.pso_gemv_i8_exact || !obj.pso_gemv_lut_f32 || !obj.pso_swiglu_lut_f32 ||
            !obj.pso_embed_f32 || !obj.pso_rmsnorm_h16 || !obj.pso_rope_kv_write ||
            !obj.pso_gqa_attn_h16 || !obj.pso_argmax_f32 || !obj.pso_int2_g32_i8 ||
            !obj.pso_q4k_f32 || !obj.pso_pack5_gemv_f32 || !obj.pso_steer_add_f32) {
            return NULL;
        }

        if (name_out && name_cap > 0) {
            const char* cname = [dev.name UTF8String];
            if (cname) {
                strncpy(name_out, cname, name_cap - 1);
                name_out[name_cap - 1] = '\0';
            } else {
                name_out[0] = '\0';
            }
        }
        if (max_working_set_out) {
            *max_working_set_out = (uint64_t)dev.recommendedMaxWorkingSetSize;
        }

        return (void*)CFBridgingRetain(obj);
    }
}

void kolibry_metal_ctx_destroy(void* ctx_ptr) {
    if (ctx_ptr) {
        @autoreleasepool {
            KolibryMetalCtxObj* obj = (KolibryMetalCtxObj*)CFBridgingRelease(ctx_ptr);
            (void)obj;
        }
    }
}

void* kolibry_metal_scratch_create(
    void* ctx_ptr,
    size_t cap_w,
    size_t cap_x,
    size_t cap_y
) {
    if (!ctx_ptr) {
        return NULL;
    }
    @autoreleasepool {
        KolibryMetalCtxObj* ctx = (__bridge KolibryMetalCtxObj*)ctx_ptr;
        KolibryMetalGemvScratchObj* sc = [[KolibryMetalGemvScratchObj alloc] init];
        sc.buf_w = kolibry_shared_buf_from_bytes(ctx.device, NULL, cap_w);
        sc.buf_x = kolibry_shared_buf_from_bytes(ctx.device, NULL, cap_x);
        sc.buf_y = kolibry_shared_buf_from_bytes(ctx.device, NULL, cap_y);
        sc.cap_w = cap_w;
        sc.cap_x = cap_x;
        sc.cap_y = cap_y;
        if (!sc.buf_w || !sc.buf_x || !sc.buf_y) {
            return NULL;
        }
        return (void*)CFBridgingRetain(sc);
    }
}

void kolibry_metal_scratch_destroy(void* scratch_ptr) {
    if (scratch_ptr) {
        @autoreleasepool {
            KolibryMetalGemvScratchObj* sc = (KolibryMetalGemvScratchObj*)CFBridgingRelease(scratch_ptr);
            (void)sc;
        }
    }
}

int kolibry_metal_scratch_upload_w(void* scratch_ptr, const uint8_t* w, size_t bytes) {
    if (!scratch_ptr || !w) return -1;
    KolibryMetalGemvScratchObj* sc = (__bridge KolibryMetalGemvScratchObj*)scratch_ptr;
    if (bytes > sc.cap_w) return -2;
    memcpy(sc.buf_w.contents, w, bytes);
    return 0;
}

int kolibry_metal_scratch_upload_x(void* scratch_ptr, const void* x, size_t bytes) {
    if (!scratch_ptr || !x) return -1;
    KolibryMetalGemvScratchObj* sc = (__bridge KolibryMetalGemvScratchObj*)scratch_ptr;
    if (bytes > sc.cap_x) return -2;
    memcpy(sc.buf_x.contents, x, bytes);
    return 0;
}

int kolibry_metal_scratch_gemv_i8_exact(
    void* ctx_ptr,
    void* scratch_ptr,
    uint32_t rows,
    uint32_t cols,
    int32_t* y_out
) {
    if (!ctx_ptr || !scratch_ptr || !y_out) return -1;
    @autoreleasepool {
        KolibryMetalCtxObj* ctx = (__bridge KolibryMetalCtxObj*)ctx_ptr;
        KolibryMetalGemvScratchObj* sc = (__bridge KolibryMetalGemvScratchObj*)scratch_ptr;
        if (cols > sc.cap_x || (size_t)rows * sizeof(int32_t) > sc.cap_y) return -2;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pso_gemv_i8_exact];
        [enc setBuffer:sc.buf_w offset:0 atIndex:0];
        [enc setBuffer:sc.buf_x offset:0 atIndex:1];
        [enc setBuffer:sc.buf_y offset:0 atIndex:2];
        [enc setBytes:&rows length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&cols length:sizeof(uint32_t) atIndex:4];
        MTLSize tgs = MTLSizeMake((rows + 3u) >> 2, 1, 1);
        MTLSize thr = MTLSizeMake(128, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:thr];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -3;

        memcpy(y_out, sc.buf_y.contents, (size_t)rows * sizeof(int32_t));
        return 0;
    }
}

int kolibry_metal_scratch_gemv_lut_f32(
    void* ctx_ptr,
    void* scratch_ptr,
    uint32_t rows,
    uint32_t cols,
    float scale,
    uint32_t iters,
    float* y_out
) {
    if (!ctx_ptr || !scratch_ptr || iters == 0) return -1;
    @autoreleasepool {
        KolibryMetalCtxObj* ctx = (__bridge KolibryMetalCtxObj*)ctx_ptr;
        KolibryMetalGemvScratchObj* sc = (__bridge KolibryMetalGemvScratchObj*)scratch_ptr;
        if ((size_t)cols * 2 > sc.cap_x || (size_t)rows * sizeof(float) > sc.cap_y) return -2;

        uint32_t add_res = 0u;
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pso_gemv_lut_f32];
        [enc setBuffer:sc.buf_w offset:0 atIndex:0];
        [enc setBuffer:sc.buf_x offset:0 atIndex:1];
        [enc setBuffer:sc.buf_y offset:0 atIndex:2];
        [enc setBytes:&rows length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&cols length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&scale length:sizeof(float) atIndex:5];
        [enc setBytes:&add_res length:sizeof(uint32_t) atIndex:6];
        MTLSize tgs = MTLSizeMake((rows + 7u) >> 3, 1, 1);
        MTLSize thr = MTLSizeMake(128, 1, 1);
        for (uint32_t i = 0; i < iters; ++i) {
            [enc dispatchThreadgroups:tgs threadsPerThreadgroup:thr];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -3;

        if (y_out) {
            memcpy(y_out, sc.buf_y.contents, (size_t)rows * sizeof(float));
        }
        return 0;
    }
}

int kolibry_metal_scratch_gemv_pack5_f32(
    void* ctx_ptr,
    void* scratch_ptr,
    uint32_t rows,
    uint32_t cols,
    float scale,
    uint32_t add_residual,
    uint32_t iters,
    float* y_out
) {
    if (!ctx_ptr || !scratch_ptr || iters == 0) return -1;
    @autoreleasepool {
        KolibryMetalCtxObj* ctx = (__bridge KolibryMetalCtxObj*)ctx_ptr;
        KolibryMetalGemvScratchObj* sc = (__bridge KolibryMetalGemvScratchObj*)scratch_ptr;
        if ((size_t)cols * 2 > sc.cap_x || (size_t)rows * sizeof(float) > sc.cap_y) return -2;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pso_pack5_gemv_f32];
        [enc setBuffer:sc.buf_w offset:0 atIndex:0];
        [enc setBuffer:sc.buf_x offset:0 atIndex:1];
        [enc setBuffer:sc.buf_y offset:0 atIndex:2];
        [enc setBytes:&rows length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&cols length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&scale length:sizeof(float) atIndex:5];
        [enc setBytes:&add_residual length:sizeof(uint32_t) atIndex:6];
        MTLSize tgs = MTLSizeMake((rows + 7u) >> 3, 1, 1);
        MTLSize thr = MTLSizeMake(128, 1, 1);
        for (uint32_t i = 0; i < iters; ++i) {
            [enc dispatchThreadgroups:tgs threadsPerThreadgroup:thr];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -3;

        if (y_out) {
            memcpy(y_out, sc.buf_y.contents, (size_t)rows * sizeof(float));
        }
        return 0;
    }
}

int kolibry_metal_run_pack5_diff_f32(
    void* ctx_ptr,
    const uint8_t* w_base,
    size_t w_base_bytes,
    float base_scale,
    const uint8_t* w_delta,
    size_t w_delta_bytes,
    float delta_scale,
    const uint16_t* x_h16,
    float* y_out,
    uint32_t rows,
    uint32_t cols,
    uint32_t iters
) {
    if (!ctx_ptr || !w_base || !w_delta || !x_h16 || iters == 0) return -1;
    @autoreleasepool {
        KolibryMetalCtxObj* ctx = (__bridge KolibryMetalCtxObj*)ctx_ptr;
        id<MTLBuffer> bb = kolibry_shared_buf_from_bytes(ctx.device, w_base, w_base_bytes);
        id<MTLBuffer> bd = kolibry_shared_buf_from_bytes(ctx.device, w_delta, w_delta_bytes);
        id<MTLBuffer> bx = kolibry_shared_buf_from_bytes(ctx.device, x_h16, (size_t)cols * sizeof(uint16_t));
        id<MTLBuffer> by = kolibry_shared_buf_from_bytes(ctx.device, NULL, (size_t)rows * sizeof(float));
        if (!bb || !bd || !bx || !by) return -2;

        const uint32_t zero_u = 0u;
        const uint32_t one_u = 1u;
        MTLSize tgs = MTLSizeMake((rows + 7u) >> 3, 1, 1);
        MTLSize thr = MTLSizeMake(128, 1, 1);

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pso_pack5_gemv_f32];
        for (uint32_t i = 0; i < iters; ++i) {
            [enc setBuffer:bb offset:0 atIndex:0];
            [enc setBuffer:bx offset:0 atIndex:1];
            [enc setBuffer:by offset:0 atIndex:2];
            [enc setBytes:&rows length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&cols length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&base_scale length:sizeof(float) atIndex:5];
            [enc setBytes:&zero_u length:sizeof(uint32_t) atIndex:6];
            [enc dispatchThreadgroups:tgs threadsPerThreadgroup:thr];

            [enc setBuffer:bd offset:0 atIndex:0];
            [enc setBytes:&delta_scale length:sizeof(float) atIndex:5];
            [enc setBytes:&one_u length:sizeof(uint32_t) atIndex:6];
            [enc dispatchThreadgroups:tgs threadsPerThreadgroup:thr];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -3;

        if (y_out) {
            memcpy(y_out, by.contents, (size_t)rows * sizeof(float));
        }
        return 0;
    }
}

int kolibry_metal_run_int2_g32_i8(
    void* ctx_ptr,
    const uint8_t* codes,
    size_t codes_bytes,
    const uint8_t* scales_q,
    size_t scales_bytes,
    const int8_t* x,
    int32_t* y_out,
    uint32_t rows,
    uint32_t cols
) {
    if (!ctx_ptr || !codes || !scales_q || !x || !y_out) return -1;
    if ((cols & 127u) != 0u) return -2;
    @autoreleasepool {
        KolibryMetalCtxObj* ctx = (__bridge KolibryMetalCtxObj*)ctx_ptr;
        id<MTLBuffer> bw = kolibry_shared_buf_from_bytes(ctx.device, codes, codes_bytes);
        id<MTLBuffer> bq = kolibry_shared_buf_from_bytes(ctx.device, scales_q, scales_bytes);
        id<MTLBuffer> bx = kolibry_shared_buf_from_bytes(ctx.device, x, (size_t)cols);
        id<MTLBuffer> by = kolibry_shared_buf_from_bytes(ctx.device, NULL, (size_t)rows * sizeof(int32_t));
        if (!bw || !bq || !bx || !by) return -3;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pso_int2_g32_i8];
        [enc setBuffer:bw offset:0 atIndex:0];
        [enc setBuffer:bq offset:0 atIndex:1];
        [enc setBuffer:bx offset:0 atIndex:2];
        [enc setBuffer:by offset:0 atIndex:3];
        [enc setBytes:&rows length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&cols length:sizeof(uint32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) >> 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(y_out, by.contents, (size_t)rows * sizeof(int32_t));
        return 0;
    }
}

int kolibry_metal_run_q4k_f32(
    void* ctx_ptr,
    const uint8_t* blocks,
    size_t blocks_bytes,
    const uint16_t* x_h16,
    float* y_out,
    uint32_t rows,
    uint32_t cols
) {
    if (!ctx_ptr || !blocks || !x_h16 || !y_out) return -1;
    if ((cols & 255u) != 0u) return -2;
    @autoreleasepool {
        KolibryMetalCtxObj* ctx = (__bridge KolibryMetalCtxObj*)ctx_ptr;
        id<MTLBuffer> bw = kolibry_shared_buf_from_bytes(ctx.device, blocks, blocks_bytes);
        id<MTLBuffer> bx = kolibry_shared_buf_from_bytes(ctx.device, x_h16, (size_t)cols * sizeof(uint16_t));
        id<MTLBuffer> by = kolibry_shared_buf_from_bytes(ctx.device, NULL, (size_t)rows * sizeof(float));
        if (!bw || !bx || !by) return -3;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pso_q4k_f32];
        [enc setBuffer:bw offset:0 atIndex:0];
        [enc setBuffer:bx offset:0 atIndex:1];
        [enc setBuffer:by offset:0 atIndex:2];
        [enc setBytes:&rows length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&cols length:sizeof(uint32_t) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) >> 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -4;

        memcpy(y_out, by.contents, (size_t)rows * sizeof(float));
        return 0;
    }
}

void* kolibry_metal_model_create(
    void* ctx_ptr,
    const KolibryMetalModelConfigC* cfg,
    const float* token_emb_f32,
    const uint8_t* lm_head_packed,
    float lm_head_scale,
    const float* norm_out_f32,
    const KolibryMetalLayerDescC* layers_in
) {
    if (!ctx_ptr || !cfg || !token_emb_f32 || !lm_head_packed || !norm_out_f32 || !layers_in) {
        return NULL;
    }
    @autoreleasepool {
        KolibryMetalCtxObj* ctx = (__bridge KolibryMetalCtxObj*)ctx_ptr;
        KolibryMetalModelObj* m = [[KolibryMetalModelObj alloc] init];
        m.ctx = ctx;
        m.cfg = *cfg;
        m.lm_head_scale = lm_head_scale;

        const size_t dim = cfg->dim;
        const size_t hd = cfg->head_dim;
        const size_t q_dim = (size_t)cfg->n_heads * hd;
        const size_t kv_dim = (size_t)cfg->n_kv_heads * hd;
        const size_t hid = cfg->hidden_dim;
        const size_t vocab = cfg->vocab_size;

        const size_t dim_packed = (dim + 3) >> 2;
        const size_t qdim_packed = (q_dim + 3) >> 2;
        const size_t hid_packed = (hid + 3) >> 2;
        const size_t kv_cache_bytes = kv_dim * (size_t)cfg->max_seq * sizeof(uint16_t);

        m.buf_token_emb = kolibry_shared_buf_from_bytes(ctx.device, token_emb_f32, vocab * dim * sizeof(float));
        m.buf_norm_out  = kolibry_shared_buf_from_bytes(ctx.device, norm_out_f32, dim * sizeof(float));
        m.buf_lm_head   = kolibry_shared_buf_from_bytes(ctx.device, lm_head_packed, vocab * dim_packed);
        if (!m.buf_token_emb || !m.buf_norm_out || !m.buf_lm_head) return NULL;

        m.buf_x_f32      = kolibry_shared_buf_from_bytes(ctx.device, NULL, dim * sizeof(float));
        m.buf_xn_h16     = kolibry_shared_buf_from_bytes(ctx.device, NULL, dim * sizeof(uint16_t));
        m.buf_q_f32      = kolibry_shared_buf_from_bytes(ctx.device, NULL, q_dim * sizeof(float));
        m.buf_k_f32      = kolibry_shared_buf_from_bytes(ctx.device, NULL, kv_dim * sizeof(float));
        m.buf_v_f32      = kolibry_shared_buf_from_bytes(ctx.device, NULL, kv_dim * sizeof(float));
        m.buf_att_h16    = kolibry_shared_buf_from_bytes(ctx.device, NULL, q_dim * sizeof(uint16_t));
        m.buf_hb_h16     = kolibry_shared_buf_from_bytes(ctx.device, NULL, hid * sizeof(uint16_t));
        m.buf_logits_f32 = kolibry_shared_buf_from_bytes(ctx.device, NULL, vocab * sizeof(float));
        m.buf_next_token = kolibry_shared_buf_from_bytes(ctx.device, NULL, sizeof(uint32_t));

        if (!m.buf_x_f32 || !m.buf_xn_h16 || !m.buf_q_f32 || !m.buf_k_f32 ||
            !m.buf_v_f32 || !m.buf_att_h16 || !m.buf_hb_h16 || !m.buf_logits_f32 ||
            !m.buf_next_token) {
            return NULL;
        }

        m.layers = [NSMutableArray arrayWithCapacity:cfg->n_layers];
        for (uint32_t l = 0; l < cfg->n_layers; ++l) {
            const KolibryMetalLayerDescC* ld = &layers_in[l];
            KolibryMetalLayerObj* lo = [[KolibryMetalLayerObj alloc] init];
            lo.buf_attn_norm = kolibry_shared_buf_from_bytes(ctx.device, ld->attn_norm_f32, dim * sizeof(float));
            lo.buf_ffn_norm  = kolibry_shared_buf_from_bytes(ctx.device, ld->ffn_norm_f32, dim * sizeof(float));
            lo.buf_wq        = kolibry_shared_buf_from_bytes(ctx.device, ld->wq_packed, q_dim * dim_packed);
            lo.buf_wk        = kolibry_shared_buf_from_bytes(ctx.device, ld->wk_packed, kv_dim * dim_packed);
            lo.buf_wv        = kolibry_shared_buf_from_bytes(ctx.device, ld->wv_packed, kv_dim * dim_packed);
            lo.buf_wo        = kolibry_shared_buf_from_bytes(ctx.device, ld->wo_packed, dim * qdim_packed);
            lo.buf_w_gate    = kolibry_shared_buf_from_bytes(ctx.device, ld->w_gate_packed, hid * dim_packed);
            lo.buf_w_up      = kolibry_shared_buf_from_bytes(ctx.device, ld->w_up_packed, hid * dim_packed);
            lo.buf_w_down    = kolibry_shared_buf_from_bytes(ctx.device, ld->w_down_packed, dim * hid_packed);
            lo.buf_k_cache   = kolibry_shared_buf_from_bytes(ctx.device, NULL, kv_cache_bytes);
            lo.buf_v_cache   = kolibry_shared_buf_from_bytes(ctx.device, NULL, kv_cache_bytes);
            lo.buf_steer_vec = ld->steer_vec_f32
                ? kolibry_shared_buf_from_bytes(ctx.device, ld->steer_vec_f32, dim * sizeof(float))
                : nil;
            lo.wq_scale = ld->wq_scale;
            lo.wk_scale = ld->wk_scale;
            lo.wv_scale = ld->wv_scale;
            lo.wo_scale = ld->wo_scale;
            lo.w_gate_scale = ld->w_gate_scale;
            lo.w_up_scale   = ld->w_up_scale;
            lo.w_down_scale = ld->w_down_scale;
            lo.steer_alpha  = ld->steer_alpha;

            if (!lo.buf_attn_norm || !lo.buf_ffn_norm || !lo.buf_wq || !lo.buf_wk ||
                !lo.buf_wv || !lo.buf_wo || !lo.buf_w_gate || !lo.buf_w_up ||
                !lo.buf_w_down || !lo.buf_k_cache || !lo.buf_v_cache ||
                (ld->steer_vec_f32 && !lo.buf_steer_vec)) {
                return NULL;
            }
            [m.layers addObject:lo];
        }

        return (void*)CFBridgingRetain(m);
    }
}

void kolibry_metal_model_destroy(void* model_ptr) {
    if (model_ptr) {
        @autoreleasepool {
            KolibryMetalModelObj* m = (KolibryMetalModelObj*)CFBridgingRelease(model_ptr);
            (void)m;
        }
    }
}

int kolibry_metal_model_forward(
    void* model_ptr,
    uint32_t token_id,
    uint32_t pos,
    uint32_t* next_token_out,
    float* logits_out
) {
    if (!model_ptr) return -1;
    @autoreleasepool {
        KolibryMetalModelObj* m = (__bridge KolibryMetalModelObj*)model_ptr;
        KolibryMetalCtxObj* ctx = m.ctx;
        const KolibryMetalModelConfigC cfg = m.cfg;
        if (token_id >= cfg.vocab_size || pos >= cfg.max_seq) return -2;

        const uint32_t dim = cfg.dim;
        const uint32_t hid = cfg.hidden_dim;
        const uint32_t n_heads = cfg.n_heads;
        const uint32_t n_kv = cfg.n_kv_heads;
        const uint32_t hd = cfg.head_dim;
        const uint32_t q_dim = n_heads * hd;
        const uint32_t kv_dim = n_kv * hd;
        const uint32_t vocab = cfg.vocab_size;
        const uint32_t zero_u = 0u;
        const uint32_t one_u  = 1u;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Embedding lookup
        [enc setComputePipelineState:ctx.pso_embed_f32];
        [enc setBuffer:m.buf_token_emb offset:0 atIndex:0];
        [enc setBuffer:m.buf_x_f32 offset:0 atIndex:1];
        [enc setBytes:&token_id length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) >> 8, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const MTLSize thr_128 = MTLSizeMake(128, 1, 1);
        const MTLSize thr_256 = MTLSizeMake(256, 1, 1);
        const uint32_t half_hd = hd >> 1;
        const uint32_t rope_pairs = (n_heads + n_kv) * half_hd;

        // 2. Transformer layers inside single command buffer + single encoder
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            KolibryMetalLayerObj* lo = m.layers[l];
            const float wq_s = lo.wq_scale;
            const float wk_s = lo.wk_scale;
            const float wv_s = lo.wv_scale;
            const float wo_s = lo.wo_scale;
            const float wg_s = lo.w_gate_scale;
            const float wu_s = lo.w_up_scale;
            const float wd_s = lo.w_down_scale;

            // 2a. Attention RMSNorm -> fp16
            [enc setComputePipelineState:ctx.pso_rmsnorm_h16];
            [enc setBuffer:m.buf_x_f32 offset:0 atIndex:0];
            [enc setBuffer:lo.buf_attn_norm offset:0 atIndex:1];
            [enc setBuffer:m.buf_xn_h16 offset:0 atIndex:2];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&cfg.rms_eps length:sizeof(float) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:thr_256];

            // 2b. Q, K, V ternary LUT GEMVs
            [enc setComputePipelineState:ctx.pso_gemv_lut_f32];
            [enc setBuffer:lo.buf_wq offset:0 atIndex:0];
            [enc setBuffer:m.buf_xn_h16 offset:0 atIndex:1];
            [enc setBuffer:m.buf_q_f32 offset:0 atIndex:2];
            [enc setBytes:&q_dim length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&wq_s length:sizeof(float) atIndex:5];
            [enc setBytes:&zero_u length:sizeof(uint32_t) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((q_dim + 7u) >> 3, 1, 1) threadsPerThreadgroup:thr_128];

            [enc setBuffer:lo.buf_wk offset:0 atIndex:0];
            [enc setBuffer:m.buf_k_f32 offset:0 atIndex:2];
            [enc setBytes:&kv_dim length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&wk_s length:sizeof(float) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((kv_dim + 7u) >> 3, 1, 1) threadsPerThreadgroup:thr_128];

            [enc setBuffer:lo.buf_wv offset:0 atIndex:0];
            [enc setBuffer:m.buf_v_f32 offset:0 atIndex:2];
            [enc setBytes:&wv_s length:sizeof(float) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((kv_dim + 7u) >> 3, 1, 1) threadsPerThreadgroup:thr_128];

            // 2c. RoPE + half KV cache store
            [enc setComputePipelineState:ctx.pso_rope_kv_write];
            [enc setBuffer:m.buf_q_f32 offset:0 atIndex:0];
            [enc setBuffer:m.buf_k_f32 offset:0 atIndex:1];
            [enc setBuffer:m.buf_v_f32 offset:0 atIndex:2];
            [enc setBuffer:lo.buf_k_cache offset:0 atIndex:3];
            [enc setBuffer:lo.buf_v_cache offset:0 atIndex:4];
            [enc setBytes:&n_heads length:sizeof(uint32_t) atIndex:5];
            [enc setBytes:&n_kv length:sizeof(uint32_t) atIndex:6];
            [enc setBytes:&hd length:sizeof(uint32_t) atIndex:7];
            [enc setBytes:&pos length:sizeof(uint32_t) atIndex:8];
            [enc setBytes:&cfg.max_seq length:sizeof(uint32_t) atIndex:9];
            [enc setBytes:&cfg.rope_theta length:sizeof(float) atIndex:10];
            [enc setBytes:&cfg.rope_neox length:sizeof(uint32_t) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((rope_pairs + 63u) >> 6, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            // 2d. Online-softmax GQA attention decode -> att_h16
            [enc setComputePipelineState:ctx.pso_gqa_attn_h16];
            [enc setBuffer:m.buf_q_f32 offset:0 atIndex:0];
            [enc setBuffer:lo.buf_k_cache offset:0 atIndex:1];
            [enc setBuffer:lo.buf_v_cache offset:0 atIndex:2];
            [enc setBuffer:m.buf_att_h16 offset:0 atIndex:3];
            [enc setBytes:&n_heads length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&n_kv length:sizeof(uint32_t) atIndex:5];
            [enc setBytes:&hd length:sizeof(uint32_t) atIndex:6];
            [enc setBytes:&pos length:sizeof(uint32_t) atIndex:7];
            [enc setBytes:&cfg.max_seq length:sizeof(uint32_t) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            // 2e. Output projection + fused residual add directly into x_f32
            [enc setComputePipelineState:ctx.pso_gemv_lut_f32];
            [enc setBuffer:lo.buf_wo offset:0 atIndex:0];
            [enc setBuffer:m.buf_att_h16 offset:0 atIndex:1];
            [enc setBuffer:m.buf_x_f32 offset:0 atIndex:2];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&q_dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&wo_s length:sizeof(float) atIndex:5];
            [enc setBytes:&one_u length:sizeof(uint32_t) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((dim + 7u) >> 3, 1, 1) threadsPerThreadgroup:thr_128];

            // 2f. FFN RMSNorm -> fp16
            [enc setComputePipelineState:ctx.pso_rmsnorm_h16];
            [enc setBuffer:m.buf_x_f32 offset:0 atIndex:0];
            [enc setBuffer:lo.buf_ffn_norm offset:0 atIndex:1];
            [enc setBuffer:m.buf_xn_h16 offset:0 atIndex:2];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&cfg.rms_eps length:sizeof(float) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:thr_256];

            // 2g. Fused Gate + Up + SwiGLU -> hb_h16
            [enc setComputePipelineState:ctx.pso_swiglu_lut_f32];
            [enc setBuffer:lo.buf_w_gate offset:0 atIndex:0];
            [enc setBuffer:lo.buf_w_up offset:0 atIndex:1];
            [enc setBuffer:m.buf_xn_h16 offset:0 atIndex:2];
            [enc setBuffer:m.buf_hb_h16 offset:0 atIndex:3];
            [enc setBytes:&hid length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:5];
            [enc setBytes:&wg_s length:sizeof(float) atIndex:6];
            [enc setBytes:&wu_s length:sizeof(float) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((hid + 3u) >> 2, 1, 1) threadsPerThreadgroup:thr_128];

            // 2h. FFN Down projection + fused residual add directly into x_f32
            [enc setComputePipelineState:ctx.pso_gemv_lut_f32];
            [enc setBuffer:lo.buf_w_down offset:0 atIndex:0];
            [enc setBuffer:m.buf_hb_h16 offset:0 atIndex:1];
            [enc setBuffer:m.buf_x_f32 offset:0 atIndex:2];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&hid length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&wd_s length:sizeof(float) atIndex:5];
            [enc setBytes:&one_u length:sizeof(uint32_t) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((dim + 7u) >> 3, 1, 1) threadsPerThreadgroup:thr_128];

            if (lo.buf_steer_vec != nil && lo.steer_alpha != 0.0f) {
                const float s_alpha = lo.steer_alpha;
                [enc setComputePipelineState:ctx.pso_steer_add_f32];
                [enc setBuffer:m.buf_x_f32 offset:0 atIndex:0];
                [enc setBuffer:lo.buf_steer_vec offset:0 atIndex:1];
                [enc setBytes:&dim length:sizeof(uint32_t) atIndex:2];
                [enc setBytes:&s_alpha length:sizeof(float) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) >> 8, 1, 1)
                    threadsPerThreadgroup:thr_256];
            }
        }

        // 3. Final RMSNorm -> LM head -> Argmax
        [enc setComputePipelineState:ctx.pso_rmsnorm_h16];
        [enc setBuffer:m.buf_x_f32 offset:0 atIndex:0];
        [enc setBuffer:m.buf_norm_out offset:0 atIndex:1];
        [enc setBuffer:m.buf_xn_h16 offset:0 atIndex:2];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&cfg.rms_eps length:sizeof(float) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:thr_256];

        const float lm_s = m.lm_head_scale;
        [enc setComputePipelineState:ctx.pso_gemv_lut_f32];
        [enc setBuffer:m.buf_lm_head offset:0 atIndex:0];
        [enc setBuffer:m.buf_xn_h16 offset:0 atIndex:1];
        [enc setBuffer:m.buf_logits_f32 offset:0 atIndex:2];
        [enc setBytes:&vocab length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&lm_s length:sizeof(float) atIndex:5];
        [enc setBytes:&zero_u length:sizeof(uint32_t) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((vocab + 7u) >> 3, 1, 1) threadsPerThreadgroup:thr_128];

        [enc setComputePipelineState:ctx.pso_argmax_f32];
        [enc setBuffer:m.buf_logits_f32 offset:0 atIndex:0];
        [enc setBuffer:m.buf_next_token offset:0 atIndex:1];
        [enc setBytes:&vocab length:sizeof(uint32_t) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:thr_256];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -3;

        if (next_token_out) {
            const uint32_t* ptok = (const uint32_t*)m.buf_next_token.contents;
            *next_token_out = *ptok;
        }
        if (logits_out) {
            memcpy(logits_out, m.buf_logits_f32.contents, (size_t)vocab * sizeof(float));
        }
        return 0;
    }
}
