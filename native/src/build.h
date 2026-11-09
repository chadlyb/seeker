// Opens a dsconvert build (~/models/dsv41-mac): the model's settings, the dense safetensors
// files, the routed-expert record files, the Engram row files and the embeddings. Every size is
// checked against the settings and the layout before anything is used. See ../ARCHITECTURE.md.

#ifndef DSN_BUILD_H
#define DSN_BUILD_H

#include "safetensors.h"

#include <stddef.h>
#include <stdint.h>

#define DSN_MAX_LAYERS 64
#define DSN_MAX_MTP 4
#define DSN_MAX_ENGRAM 4

// The settings from inference_config.json that the engine uses.
typedef struct {
    int vocab_size, dim, moe_inter_dim;
    int n_layers, n_mtp_layers;
    int n_routed_experts, n_activated_experts, n_shared_experts;
    int mtp_routed_experts, mtp_activated_experts;
    int n_heads, head_dim, rope_head_dim, q_lora_rank, o_groups, o_lora_rank;
    int window_size;
    int index_n_heads, index_head_dim, index_topk;
    int hc_mult, hc_sinkhorn_iters;
    double norm_eps, hc_eps, route_scale, swiglu_limit;
    double rope_theta, compress_rope_theta, rope_factor;
    int original_seq_len, beta_fast, beta_slow;
    int candidate_source_layer, candidate_topk_blocks, candidate_block_size;
    int compress_ratios[DSN_MAX_LAYERS + DSN_MAX_MTP];
    int n_kv_source, kv_source_layers[DSN_MAX_LAYERS];
    int n_index_source, index_source_layers[DSN_MAX_LAYERS];
    int n_engram, engram_layer_ids[DSN_MAX_ENGRAM];
} dsn_args;

typedef enum { DSN_EXPERT_MXFP4, DSN_EXPERT_AFFINE } dsn_expert_mode;

// Where one projection's arrays sit inside an expert record.
typedef struct {
    int out, in, bits;
    uint64_t q_off, q_len;        // uint32 codes, [out, in * bits / 32]
    uint64_t s_off, s_len;        // mxfp4: uint8 e8m0 [out, in/32]; affine: bf16 [out, in/64]
    uint64_t b_off, b_len;        // affine only: bf16 biases [out, in/64]
} dsn_proj;

// One layer's file of fixed-stride expert records: w1 | w3 | w2.
typedef struct {
    char *path;
    int fd;  // opened with F_NOCACHE
    dsn_expert_mode mode;
    int count;
    uint64_t stride, nbytes;
    dsn_proj proj[3];  // w1, w3, w2
} dsn_expert_file;

typedef struct {
    char *path;
    int fd;  // opened with F_NOCACHE
    uint64_t rows, row_bytes;
} dsn_engram_file;

typedef struct {
    char *dir;
    dsn_args args;
    st_file dense[DSN_MAX_LAYERS];  // dense/L{nn}.safetensors
    st_file mtp[DSN_MAX_MTP];       // dense/M{n}.safetensors
    st_file globals;                // dense/globals.safetensors
    dsn_expert_file experts[DSN_MAX_LAYERS];
    dsn_expert_file mtp_experts[DSN_MAX_MTP];
    dsn_engram_file engram[DSN_MAX_ENGRAM];  // in the order of args.engram_layer_ids
    const uint16_t *embed;  // embed.bf16 mapped: [vocab_size, dim] bf16
    size_t embed_len;
} dsn_build;

int dsn_build_open(dsn_build *b, const char *dir, char *err, size_t errlen);
void dsn_build_close(dsn_build *b);

// Reads expert e's record into dst, which must hold f->stride bytes and be page-aligned for an
// uncached read. Returns 0, or -1.
int dsn_expert_read(const dsn_expert_file *f, int e, void *dst);

#endif
