const std = @import("std");

pub const AccessKind = enum {
    read,
    write,
};

pub const Range = struct {
    va_start: u64,
    va_end: u64,
    kind: AccessKind,

    pub fn overlaps(a: Range, b: Range) bool {
        return a.va_start < b.va_end and b.va_start < a.va_end;
    }
};

/// Lightweight GPU device-VA hazard tracker (`RAW`, `WAR`, `WAW`) enforcing
/// minimal barrier insertion between asynchronous kernel dispatches on `VramArena`.
pub const HazardTracker = struct {
    pending: [MAX_TRACKED]Range = undefined,
    len: usize = 0,
    barriers_emitted: u64 = 0,
    hazards_avoided: u64 = 0,

    pub const MAX_TRACKED: usize = 64;

    pub fn init() HazardTracker {
        return .{};
    }

    pub fn needsBarrier(self: *const HazardTracker, va_start: u64, size: u64, kind: AccessKind) bool {
        if (size == 0) return false;
        const probe = Range{
            .va_start = va_start,
            .va_end = va_start + size,
            .kind = kind,
        };
        for (self.pending[0..self.len]) |prev| {
            if (prev.overlaps(probe)) {
                // Concurrent reads without intervening write do not hazard.
                if (prev.kind == .read and kind == .read) continue;
                return true;
            }
        }
        return false;
    }

    pub fn flushBarrier(self: *HazardTracker) void {
        self.len = 0;
        self.barriers_emitted += 1;
    }

    /// Records an access range, automatically flushing pending accesses (returning `true`
    /// when caller must emit a hardware AQL barrier before dispatching).
    pub fn recordAccess(self: *HazardTracker, va_start: u64, size: u64, kind: AccessKind) bool {
        if (size == 0) return false;
        var flushed = false;
        if (self.needsBarrier(va_start, size, kind)) {
            self.flushBarrier();
            flushed = true;
        } else {
            self.hazards_avoided += 1;
        }
        if (self.len == MAX_TRACKED) {
            self.flushBarrier();
            flushed = true;
        }
        self.pending[self.len] = .{
            .va_start = va_start,
            .va_end = va_start + size,
            .kind = kind,
        };
        self.len += 1;
        return flushed;
    }

    pub fn recordRead(self: *HazardTracker, va_start: u64, size: u64) bool {
        return self.recordAccess(va_start, size, .read);
    }

    pub fn recordWrite(self: *HazardTracker, va_start: u64, size: u64) bool {
        return self.recordAccess(va_start, size, .write);
    }
};

test "HazardTracker detects RAW/WAR/WAW, allows parallel RAR, and clears on barrier" {
    var ht = HazardTracker.init();
    const buf_a: u64 = 0x1_0000_0000;
    const buf_b: u64 = 0x2_0000_0000;

    // Initial write + disjoint write: no barrier needed
    try std.testing.expect(!ht.recordWrite(buf_a, 4096));
    try std.testing.expect(!ht.recordWrite(buf_b, 4096));
    // RAW on buf_a: barrier needed!
    try std.testing.expect(ht.recordRead(buf_a, 1024));
    // Subsequent read-after-read on buf_a: no barrier needed!
    try std.testing.expect(!ht.recordRead(buf_a + 512, 512));
    // WAR on buf_a: barrier needed!
    try std.testing.expect(ht.recordWrite(buf_a, 256));
    // WAW on overlapping range: barrier needed!
    try std.testing.expect(ht.recordWrite(buf_a + 128, 256));
    try std.testing.expectEqual(@as(u64, 3), ht.barriers_emitted);
}
