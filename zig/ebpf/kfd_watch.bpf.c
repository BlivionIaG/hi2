// SPDX-License-Identifier: GPL-2.0-only
#include <linux/bpf.h>
#include <bpf/bpf_helpers.h>

char LICENSE[] SEC("license") = "GPL";

enum hix2_watch_event_kind {
    HIX2_EVT_RECLAIM_BEGIN = 1,
    HIX2_EVT_COMPACTION_BEGIN = 2,
    HIX2_EVT_KFD_EVICT = 3,
    HIX2_EVT_KFD_RESTORE = 4,
    HIX2_EVT_RECLAIM_END = 5,
    HIX2_EVT_COMPACTION_END = 6,
    HIX2_EVT_AMDGPU_BO_CREATE = 7,
    HIX2_EVT_AMDGPU_BO_MOVE = 8,
    HIX2_EVT_IO_URING_SUBMIT = 9,
    HIX2_EVT_IO_URING_COMPLETE = 10,
    HIX2_EVT_KFD_ALLOC_MEM = 11,
    HIX2_EVT_TTM_BO_EVICT = 12,
    HIX2_EVT_SVM_RANGE_EVICT = 13,
};

struct hix2_watch_event {
    __u64 timestamp_ns;
    __u64 pid_tgid;
    __u32 kind;
    __u32 cpu_id;
};

struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, 256 * 1024);
} kfd_events SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __type(key, __u32);
    __type(value, __u64);
    __uint(max_entries, 32);
} kfd_stats SEC(".maps");

static __always_inline int emit_event(__u32 kind) {
    __u32 key = kind & 31u;
    __u64 *cnt = bpf_map_lookup_elem(&kfd_stats, &key);
    if (cnt) {
        __sync_fetch_and_add(cnt, 1);
    }
    struct hix2_watch_event *evt = bpf_ringbuf_reserve(&kfd_events, sizeof(*evt), 0);
    if (!evt) {
        return 0;
    }
    evt->timestamp_ns = bpf_ktime_get_ns();
    evt->pid_tgid = bpf_get_current_pid_tgid();
    evt->kind = kind;
    evt->cpu_id = bpf_get_smp_processor_id();
    bpf_ringbuf_submit(evt, 0);
    return 0;
}

SEC("tracepoint/vmscan/mm_vmscan_direct_reclaim_begin")
int handle_reclaim_begin(void *ctx) {
    (void)ctx;
    return emit_event(HIX2_EVT_RECLAIM_BEGIN);
}

SEC("tracepoint/vmscan/mm_vmscan_direct_reclaim_end")
int handle_reclaim_end(void *ctx) {
    (void)ctx;
    return emit_event(HIX2_EVT_RECLAIM_END);
}

SEC("tracepoint/compaction/mm_compaction_begin")
int handle_compaction_begin(void *ctx) {
    (void)ctx;
    return emit_event(HIX2_EVT_COMPACTION_BEGIN);
}

SEC("tracepoint/compaction/mm_compaction_end")
int handle_compaction_end(void *ctx) {
    (void)ctx;
    return emit_event(HIX2_EVT_COMPACTION_END);
}

SEC("tracepoint/amdgpu/amdgpu_bo_create")
int handle_amdgpu_bo_create(void *ctx) {
    (void)ctx;
    return emit_event(HIX2_EVT_AMDGPU_BO_CREATE);
}

SEC("tracepoint/amdgpu/amdgpu_bo_move")
int handle_amdgpu_bo_move(void *ctx) {
    (void)ctx;
    return emit_event(HIX2_EVT_AMDGPU_BO_MOVE);
}

SEC("tracepoint/io_uring/io_uring_submit_req")
int handle_io_uring_submit_req(void *ctx) {
    (void)ctx;
    return emit_event(HIX2_EVT_IO_URING_SUBMIT);
}

SEC("tracepoint/io_uring/io_uring_complete")
int handle_io_uring_complete(void *ctx) {
    (void)ctx;
    return emit_event(HIX2_EVT_IO_URING_COMPLETE);
}

SEC("kprobe/evict_process_queues_cpsch")
int handle_kfd_evict(void *ctx) {
    (void)ctx;
    return emit_event(HIX2_EVT_KFD_EVICT);
}

SEC("kprobe/restore_process_queues_cpsch")
int handle_kfd_restore(void *ctx) {
    (void)ctx;
    return emit_event(HIX2_EVT_KFD_RESTORE);
}

SEC("kprobe/kfd_ioctl_alloc_memory_of_gpu")
int handle_kfd_alloc_mem(void *ctx) {
    (void)ctx;
    return emit_event(HIX2_EVT_KFD_ALLOC_MEM);
}

SEC("kprobe/ttm_bo_evict")
int handle_ttm_bo_evict(void *ctx) {
    (void)ctx;
    return emit_event(HIX2_EVT_TTM_BO_EVICT);
}

SEC("kprobe/svm_range_evict")
int handle_svm_range_evict(void *ctx) {
    (void)ctx;
    return emit_event(HIX2_EVT_SVM_RANGE_EVICT);
}
