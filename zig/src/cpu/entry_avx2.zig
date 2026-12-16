comptime {
    @import("kernels_isa.zig").exportAll("_avx2", 8);
}
