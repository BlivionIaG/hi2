const std = @import("std");

/// Normative HI2 v4.1 Lloyd-Max unit Gaussian FP16 levels (ascending order),
/// exact bit-for-bit match to `hi2/format_v4.py`.
pub const GAUSS_LM_2 = [4]u16{ 0xbe0b, 0xb73f, 0x373f, 0x3e0b };
pub const GAUSS_LM_3 = [8]u16{ 0xc04e, 0xbd60, 0xba0c, 0xb3d8, 0x33d8, 0x3a0c, 0x3d60, 0x404e };
pub const GAUSS_LM_4 = [16]u16{
    0xc177, 0xc023, 0xbe78, 0xbd06, 0xbb89, 0xb940, 0xb635, 0xb01b,
    0x301b, 0x3635, 0x3940, 0x3b89, 0x3d06, 0x3e78, 0x4023, 0x4177,
};

/// Normative symmetric uniform FP16 levels (ascending order),
/// exact bit-for-bit match to `hi2/format_v4.py`.
pub const UNIFORM_SYM_2 = [4]u16{ 0xbdf9, 0xb7f7, 0x37f7, 0x3df9 };
pub const UNIFORM_SYM_3 = [8]u16{ 0xc01a, 0xbddc, 0xbb08, 0xb4b0, 0x34b0, 0x3b08, 0x3ddc, 0x401a };
pub const UNIFORM_SYM_4 = [16]u16{
    0xc107, 0xc05c, 0xbf60, 0xbe09, 0xbcb1, 0xbab4, 0xb806, 0xb15d,
    0x315d, 0x3806, 0x3ab4, 0x3cb1, 0x3e09, 0x3f60, 0x405c, 0x4107,
};

/// Normative HI2 v5.0 signed `int8` Lloyd-Max N(0,1) codebooks (ascending logical code order),
/// exact match to `hi2/format_v5.py`.
pub const GAUSS_LM_I8_2 = [4]i8{ -127, -38, 38, 127 };
pub const GAUSS_LM_I8_3 = [8]i8{ -127, -79, -45, -14, 14, 45, 79, 127 };
pub const GAUSS_LM_I8_4 = [16]i8{
    -127, -96, -75, -58, -44, -31, -18, -6,
    6,    18,  31,  44,  58,  75,  96,  127,
};

test "HI2 v5.0 GAUSS_LM_I8 codebooks match normative format_v5.py vectors" {
    try std.testing.expectEqualSlices(i8, &[_]i8{ -127, -38, 38, 127 }, &GAUSS_LM_I8_2);
    try std.testing.expectEqualSlices(
        i8,
        &[_]i8{ -127, -79, -45, -14, 14, 45, 79, 127 },
        &GAUSS_LM_I8_3,
    );
    try std.testing.expectEqualSlices(
        i8,
        &[_]i8{
            -127, -96, -75, -58, -44, -31, -18, -6,
            6,    18,  31,  44,  58,  75,  96,  127,
        },
        &GAUSS_LM_I8_4,
    );
}
