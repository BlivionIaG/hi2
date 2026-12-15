const std = @import("std");
const pack = @import("pack.zig");

test "checkBf16FitsF16 rejects values that overflow fp16" {
    // bf16 0x4780 = 65536.0 (> 65504), bf16 0x3f80 = 1.0
    var ok = [_]u8{ 0x80, 0x3f };
    try pack.checkBf16FitsF16(&ok);
    var bad = [_]u8{ 0x80, 0x47 };
    try std.testing.expectError(error.Bf16OutOfFp16Range, pack.checkBf16FitsF16(&bad));
}
