const std = @import("std");
const util = @import("util");

pub const MergeInfo = struct {
    rank: u32,
    merged_id: u32,
};

pub const AddedToken = struct {
    id: u32,
    content: []const u8,
    special: bool,
};

pub const BpeTokenizer = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    vocab: std.StringHashMap(u32),
    id_to_token: [][]const u8,
    id_to_bytes: [][]const u8,
    id_is_special: []bool,
    merges: std.AutoHashMap(u64, MergeInfo),
    added_buckets: [256]std.ArrayList(AddedToken),
    byte_to_id: [256]?u32,
    bos_id: ?u32,
    eos_id: ?u32,
    eos_ids: [4]u32 = .{ 0, 0, 0, 0 },
    eos_count: u8 = 0,
    image_token_id: ?u32 = null,
    single_digit_numbers: bool = false,

    // Precomputed ByteLevel bijection
    byte_to_utf8: [256][4]u8,
    byte_to_utf8_len: [256]u8,
    cp_to_byte: [324]i16,

    pub fn addEosId(self: *BpeTokenizer, id: u32) void {
        if (self.eos_id == null) self.eos_id = id;
        for (self.eos_ids[0..self.eos_count]) |ex| {
            if (ex == id) return;
        }
        if (self.eos_count < self.eos_ids.len) {
            self.eos_ids[self.eos_count] = id;
            self.eos_count += 1;
        }
    }

    pub fn eosSlice(self: *const BpeTokenizer) []const u32 {
        return self.eos_ids[0..self.eos_count];
    }

    pub fn isEos(self: *const BpeTokenizer, id: u32) bool {
        for (self.eos_ids[0..self.eos_count]) |eid| {
            if (eid == id) return true;
        }
        if (self.eos_id) |eid| return id == eid;
        return false;
    }

    pub fn loadFromFile(allocator: std.mem.Allocator, path: []const u8) !BpeTokenizer {
        const data = try util.common.readFileMalloc(allocator, path, 128 * 1024 * 1024);
        defer allocator.free(data);
        return loadFromSlice(allocator, data);
    }

    pub fn loadFromSlice(allocator: std.mem.Allocator, json_bytes: []const u8) !BpeTokenizer {
        var self = BpeTokenizer{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
            .vocab = undefined,
            .id_to_token = &.{},
            .id_to_bytes = &.{},
            .id_is_special = &.{},
            .merges = std.AutoHashMap(u64, MergeInfo).init(allocator),
            .added_buckets = @splat(std.ArrayList(AddedToken).empty),
            .byte_to_id = @splat(null),
            .bos_id = null,
            .eos_id = null,
            .image_token_id = null,
            .byte_to_utf8 = undefined,
            .byte_to_utf8_len = undefined,
            .cp_to_byte = @splat(-1),
        };
        errdefer self.deinit();

        self.initByteLevelTables();
        const aa = self.arena.allocator();
        self.vocab = std.StringHashMap(u32).init(allocator);

        var parse_arena = std.heap.ArenaAllocator.init(allocator);
        defer parse_arena.deinit();

        const parsed = try std.json.parseFromSlice(std.json.Value, parse_arena.allocator(), json_bytes, .{});
        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidTokenizerJson,
        };

        const model_val = root.get("model") orelse return error.InvalidTokenizerJson;
        const model_obj = switch (model_val) {
            .object => |o| o,
            else => return error.InvalidTokenizerJson,
        };
        const vocab_val = model_obj.get("vocab") orelse return error.InvalidTokenizerJson;
        const vocab_obj = switch (vocab_val) {
            .object => |o| o,
            else => return error.InvalidTokenizerJson,
        };

        var max_id: u32 = 0;
        var vit = vocab_obj.iterator();
        while (vit.next()) |entry| {
            const id_i = switch (entry.value_ptr.*) {
                .integer => |v| v,
                else => return error.InvalidTokenizerJson,
            };
            if (id_i < 0) return error.InvalidTokenizerJson;
            const id_u: u32 = @intCast(id_i);
            if (id_u > max_id) max_id = id_u;
        }

        if (root.get("added_tokens")) |at_val| {
            const at_arr = switch (at_val) {
                .array => |a| a,
                else => return error.InvalidTokenizerJson,
            };
            for (at_arr.items) |item| {
                const obj = switch (item) {
                    .object => |o| o,
                    else => continue,
                };
                const id_v = obj.get("id") orelse continue;
                const id_i = switch (id_v) {
                    .integer => |v| v,
                    else => continue,
                };
                if (id_i >= 0 and @as(u32, @intCast(id_i)) > max_id) {
                    max_id = @intCast(id_i);
                }
            }
        }

        const total_ids: usize = @as(usize, max_id) + 1;
        self.id_to_token = try aa.alloc([]const u8, total_ids);
        @memset(self.id_to_token, "");
        self.id_is_special = try aa.alloc(bool, total_ids);
        @memset(self.id_is_special, false);

        try self.vocab.ensureTotalCapacity(@intCast(vocab_obj.count() + 1024));
        vit = vocab_obj.iterator();
        while (vit.next()) |entry| {
            const id_u: u32 = @intCast(entry.value_ptr.*.integer);
            const tok_dup = try aa.dupe(u8, entry.key_ptr.*);
            try self.vocab.put(tok_dup, id_u);
            self.id_to_token[id_u] = tok_dup;
        }

        // Parse added_tokens (into vocab + first-byte buckets sorted longest-first).
        if (root.get("added_tokens")) |at_val| {
            const at_arr = switch (at_val) {
                .array => |a| a,
                else => return error.InvalidTokenizerJson,
            };
            for (at_arr.items) |item| {
                const obj = switch (item) {
                    .object => |o| o,
                    else => continue,
                };
                const id_i = (obj.get("id") orelse continue).integer;
                const content = (obj.get("content") orelse continue).string;
                const special = if (obj.get("special")) |sv| sv.bool else false;
                if (id_i < 0 or content.len == 0) continue;
                const id_u: u32 = @intCast(id_i);
                const c_dup = try aa.dupe(u8, content);
                if (!self.vocab.contains(c_dup)) {
                    try self.vocab.put(c_dup, id_u);
                }
                if (id_u < total_ids) {
                    self.id_to_token[id_u] = c_dup;
                    self.id_is_special[id_u] = special;
                }
                try self.added_buckets[c_dup[0]].append(self.allocator, .{
                    .id = id_u,
                    .content = c_dup,
                    .special = special,
                });
                if (std.mem.eql(u8, c_dup, "<｜hy_start:opensource｜>") or std.mem.eql(u8, c_dup, "<|begin_of_text|>") or std.mem.eql(u8, c_dup, "<s>")) {
                    if (self.bos_id == null) self.bos_id = id_u;
                }
                if (std.mem.eql(u8, c_dup, "<｜hy_pad:opensource｜>") or
                    std.mem.eql(u8, c_dup, "<|end_of_text|>") or
                    std.mem.eql(u8, c_dup, "<|endoftext|>") or
                    std.mem.eql(u8, c_dup, "<|im_end|>") or
                    std.mem.eql(u8, c_dup, "</s>"))
                {
                    self.addEosId(id_u);
                }
                if (std.mem.eql(u8, c_dup, "<|content_image|>") or
                    std.mem.eql(u8, c_dup, "<image>") or
                    std.mem.eql(u8, c_dup, "<|image_pad|>"))
                {
                    if (self.image_token_id == null) self.image_token_id = id_u;
                }
            }
            for (&self.added_buckets) |*b| {
                if (b.items.len > 1) {
                    std.mem.sort(AddedToken, b.items, {}, struct {
                        fn lessThan(_: void, x: AddedToken, y: AddedToken) bool {
                            return x.content.len > y.content.len;
                        }
                    }.lessThan);
                }
            }
        }

        // Precompute single-byte ByteLevel -> vocab ID map
        for (0..256) |b| {
            const sym = self.byte_to_utf8[b][0..self.byte_to_utf8_len[b]];
            self.byte_to_id[b] = self.vocab.get(sym);
        }

        // Precompute decoded byte slice per token ID (stored in arena)
        self.id_to_bytes = try aa.alloc([]const u8, total_ids);
        {
            var dec_scratch = std.ArrayList(u8).empty;
            defer dec_scratch.deinit(allocator);
            for (0..total_ids) |tid| {
                const tok = self.id_to_token[tid];
                if (tok.len == 0 or self.id_is_special[tid]) {
                    self.id_to_bytes[tid] = tok;
                    continue;
                }
                dec_scratch.clearRetainingCapacity();
                var ti: usize = 0;
                var identical = true;
                while (ti < tok.len) {
                    const cl = utf8SeqLen(tok[ti..]);
                    const cp = decodeUtf8Safe(tok[ti..][0..cl]);
                    if (cp < self.cp_to_byte.len and self.cp_to_byte[cp] >= 0) {
                        const b: u8 = @intCast(self.cp_to_byte[cp]);
                        if (cl != 1 or b != tok[ti]) identical = false;
                        try dec_scratch.append(allocator, b);
                    } else {
                        try dec_scratch.appendSlice(allocator, tok[ti..][0..cl]);
                    }
                    ti += cl;
                }
                self.id_to_bytes[tid] = if (identical) tok else try aa.dupe(u8, dec_scratch.items);
            }
        }

        // Parse pre_tokenizer regex hint (single-digit \p{N}| e.g. Qwen4 vs default \p{N}{1,3})
        if (root.get("pre_tokenizer")) |pt_val| {
            self.single_digit_numbers = hasSingleDigitRegex(pt_val);
        }

        // Parse merges (supports both `"A B"` string and `["A", "B"]` 2-elem array)
        if (model_obj.get("merges")) |m_val| {
            const m_arr = switch (m_val) {
                .array => |a| a,
                else => return error.InvalidTokenizerJson,
            };
            try self.merges.ensureTotalCapacity(@intCast(m_arr.items.len));
            var concat_buf = std.ArrayList(u8).empty;
            defer concat_buf.deinit(allocator);

            for (m_arr.items, 0..) |m_item, rank_idx| {
                var part_a: []const u8 = "";
                var part_b: []const u8 = "";
                switch (m_item) {
                    .string => |s| {
                        const sp = std.mem.indexOfScalar(u8, s, ' ') orelse continue;
                        part_a = s[0..sp];
                        part_b = s[sp + 1 ..];
                    },
                    .array => |a| {
                        if (a.items.len != 2) continue;
                        part_a = switch (a.items[0]) {
                            .string => |s| s,
                            else => continue,
                        };
                        part_b = switch (a.items[1]) {
                            .string => |s| s,
                            else => continue,
                        };
                    },
                    else => continue,
                }
                const id_a = self.vocab.get(part_a) orelse continue;
                const id_b = self.vocab.get(part_b) orelse continue;
                concat_buf.clearRetainingCapacity();
                try concat_buf.appendSlice(allocator, part_a);
                try concat_buf.appendSlice(allocator, part_b);
                const merged_id = self.vocab.get(concat_buf.items) orelse continue;
                const key = packPair(id_a, id_b);
                if (!self.merges.contains(key)) {
                    try self.merges.put(key, .{ .rank = @intCast(rank_idx), .merged_id = merged_id });
                }
            }
        }

        return self;
    }

    pub fn deinit(self: *BpeTokenizer) void {
        self.merges.deinit();
        for (&self.added_buckets) |*b| b.deinit(self.allocator);
        self.vocab.deinit();
        self.arena.deinit();
    }

    fn initByteLevelTables(self: *BpeTokenizer) void {
        @memset(&self.cp_to_byte, -1);
        var next_extra: u21 = 256;
        for (0..256) |b| {
            const direct = (b >= '!' and b <= '~') or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE and b <= 0xFF);
            const cp: u21 = if (direct) @intCast(b) else blk: {
                const v = next_extra;
                next_extra += 1;
                break :blk v;
            };
            const enc_len = std.unicode.utf8Encode(cp, &self.byte_to_utf8[b]) catch 1;
            self.byte_to_utf8_len[b] = @intCast(enc_len);
            if (cp < self.cp_to_byte.len) {
                self.cp_to_byte[@intCast(cp)] = @intCast(b);
            }
        }
    }

    inline fn packPair(a: u32, b: u32) u64 {
        return (@as(u64, a) << 32) | @as(u64, b);
    }

    fn matchAddedAt(self: *const BpeTokenizer, text: []const u8, pos: usize) ?AddedToken {
        const list = self.added_buckets[text[pos]].items;
        for (list) |tok| {
            if (pos + tok.content.len <= text.len and std.mem.eql(u8, text[pos..][0..tok.content.len], tok.content)) {
                return tok;
            }
        }
        return null;
    }

    pub fn encode(self: *const BpeTokenizer, allocator: std.mem.Allocator, text: []const u8, add_bos: bool) ![]u32 {
        var out = std.ArrayList(u32).empty;
        errdefer out.deinit(allocator);
        if (add_bos) {
            if (self.bos_id) |bid| try out.append(allocator, bid);
        }

        var pos: usize = 0;
        var span_start: usize = 0;
        while (pos < text.len) {
            if (self.matchAddedAt(text, pos)) |tok| {
                if (pos > span_start) {
                    try self.encodeNormalSpan(allocator, text[span_start..pos], &out);
                }
                try out.append(allocator, tok.id);
                pos += tok.content.len;
                span_start = pos;
            } else {
                pos += 1;
            }
        }
        if (text.len > span_start) {
            try self.encodeNormalSpan(allocator, text[span_start..], &out);
        }
        return try out.toOwnedSlice(allocator);
    }

    fn encodeNormalSpan(self: *const BpeTokenizer, allocator: std.mem.Allocator, span: []const u8, out: *std.ArrayList(u32)) !void {
        // Stage 1 + Stage 2: isolate \p{N}{1,3} (or \p{N} for Qwen4) and CJK/Kana runs (exact HF Sequence pretokenizer),
        // then apply Stage 3 ByteLevel regex splitting within remaining chunks.
        const max_digits: usize = if (self.single_digit_numbers) 1 else 3;
        var idx: usize = 0;
        var rem_start: usize = 0;
        while (idx < span.len) {
            const cp_len = std.unicode.utf8ByteSequenceLength(span[idx]) catch 1;
            const safe_len = @min(cp_len, span.len - idx);
            const cp = decodeUtf8Safe(span[idx..][0..safe_len]);
            if (isUnicodeNumber(cp)) {
                if (idx > rem_start) try self.pretokStage3(allocator, span[rem_start..idx], out);
                var count: usize = 0;
                const num_start = idx;
                while (idx < span.len and count < max_digits) {
                    const cl = std.unicode.utf8ByteSequenceLength(span[idx]) catch 1;
                    const sl = @min(cl, span.len - idx);
                    const ncp = decodeUtf8Safe(span[idx..][0..sl]);
                    if (!isUnicodeNumber(ncp)) break;
                    idx += sl;
                    count += 1;
                }
                try self.bpeChunk(allocator, span[num_start..idx], out);
                rem_start = idx;
            } else if (isCjkOrKana(cp)) {
                if (idx > rem_start) try self.pretokStage3(allocator, span[rem_start..idx], out);
                const cjk_start = idx;
                idx += safe_len;
                while (idx < span.len) {
                    const cl = std.unicode.utf8ByteSequenceLength(span[idx]) catch 1;
                    const sl = @min(cl, span.len - idx);
                    const ccp = decodeUtf8Safe(span[idx..][0..sl]);
                    if (!isCjkOrKana(ccp)) break;
                    idx += sl;
                }
                try self.bpeChunk(allocator, span[cjk_start..idx], out);
                rem_start = idx;
            } else {
                idx += safe_len;
            }
        }
        if (span.len > rem_start) {
            try self.pretokStage3(allocator, span[rem_start..], out);
        }
    }

    /// Stage 3 regex approximation matching:
    /// `[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    fn pretokStage3(self: *const BpeTokenizer, allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        while (i < text.len) {
            const start = i;
            const c0 = text[i];

            // Branch 1: ASCII punctuation followed by [A-Za-z]+ (e.g. 't, 'm, 'll, .b)
            if (isAsciiPunctForWord(c0) and i + 1 < text.len and isAsciiAlpha(text[i + 1])) {
                i += 1;
                while (i < text.len and isAsciiAlpha(text[i])) i += 1;
                try self.bpeChunk(allocator, text[start..i], out);
                continue;
            }

            const cp0_len = utf8SeqLen(text[i..]);
            const cp0 = decodeUtf8Safe(text[i..][0..cp0_len]);

            // Branch 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
            if (isLetterOrMark(cp0)) {
                i += cp0_len;
                while (i < text.len) {
                    const l = utf8SeqLen(text[i..]);
                    const cp = decodeUtf8Safe(text[i..][0..l]);
                    if (!isLetterOrMark(cp)) break;
                    i += l;
                }
                try self.bpeChunk(allocator, text[start..i], out);
                continue;
            }
            if (c0 != '\r' and c0 != '\n' and !isUnicodePunctOrSym(cp0)) {
                if (i + cp0_len < text.len) {
                    const l1 = utf8SeqLen(text[i + cp0_len ..]);
                    const cp1 = decodeUtf8Safe(text[i + cp0_len ..][0..l1]);
                    if (isLetterOrMark(cp1)) {
                        i += cp0_len + l1;
                        while (i < text.len) {
                            const l = utf8SeqLen(text[i..]);
                            const cp = decodeUtf8Safe(text[i..][0..l]);
                            if (!isLetterOrMark(cp)) break;
                            i += l;
                        }
                        try self.bpeChunk(allocator, text[start..i], out);
                        continue;
                    }
                }
            }

            // Branch 3: " ?[\p{P}\p{S}]+[\r\n]*"
            if (isUnicodePunctOrSym(cp0)) {
                i += cp0_len;
                while (i < text.len) {
                    const l = utf8SeqLen(text[i..]);
                    const cp = decodeUtf8Safe(text[i..][0..l]);
                    if (!isUnicodePunctOrSym(cp)) break;
                    i += l;
                }
                while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
                try self.bpeChunk(allocator, text[start..i], out);
                continue;
            }
            if (c0 == ' ' and i + 1 < text.len) {
                const l1 = utf8SeqLen(text[i + 1 ..]);
                const cp1 = decodeUtf8Safe(text[i + 1 ..][0..l1]);
                if (isUnicodePunctOrSym(cp1)) {
                    i += 1 + l1;
                    while (i < text.len) {
                        const l = utf8SeqLen(text[i..]);
                        const cp = decodeUtf8Safe(text[i..][0..l]);
                        if (!isUnicodePunctOrSym(cp)) break;
                        i += l;
                    }
                    while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
                    try self.bpeChunk(allocator, text[start..i], out);
                    continue;
                }
            }

            // Branch 4/5/6: whitespace & newlines:
            // Newline sequence [\r\n]+ or horizontal whitespace run before non-whitespace / newline.
            if (c0 == '\r' or c0 == '\n') {
                while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
                try self.bpeChunk(allocator, text[start..i], out);
                continue;
            }

            if (isWhitespace(cp0)) {
                var j = i + cp0_len;
                while (j < text.len) {
                    const l = utf8SeqLen(text[j..]);
                    const cp = decodeUtf8Safe(text[j..][0..l]);
                    if (cp == '\r' or cp == '\n' or !isWhitespace(cp)) break;
                    j += l;
                }
                if (j < text.len and (text[j] == '\r' or text[j] == '\n')) {
                    // Check if followed directly by more non-whitespace vs multi-space + newline:
                    // If only 1..N horizontal spaces before newline, keep trailing newline separate
                    // unless single space or end-of-line; emit spaces then newline.
                    i = j;
                    try self.bpeChunk(allocator, text[start..i], out);
                    continue;
                }
                if (j < text.len and j - start > cp0_len) {
                    // `\s+(?!\S)` leaves the final single whitespace attached to the following token!
                    const prev = prevUtf8Start(text, j);
                    i = prev;
                    try self.bpeChunk(allocator, text[start..i], out);
                    continue;
                }
                i = j;
                try self.bpeChunk(allocator, text[start..i], out);
                continue;
            }

            // Fallback single codepoint
            i += cp0_len;
            try self.bpeChunk(allocator, text[start..i], out);
        }
    }

    fn bpeChunk(self: *const BpeTokenizer, allocator: std.mem.Allocator, chunk: []const u8, out: *std.ArrayList(u32)) !void {
        if (chunk.len == 0) return;

        // Fast exact check when entire chunk has <= 64 bytes and matches a single vocab symbol
        if (chunk.len <= 32) {
            var sym_buf: [128]u8 = undefined;
            var sym_len: usize = 0;
            for (chunk) |b| {
                const l = self.byte_to_utf8_len[b];
                if (sym_len + l > sym_buf.len) {
                    sym_len = 0;
                    break;
                }
                @memcpy(sym_buf[sym_len..][0..l], self.byte_to_utf8[b][0..l]);
                sym_len += l;
            }
            if (sym_len > 0) {
                if (self.vocab.get(sym_buf[0..sym_len])) |direct_id| {
                    try out.append(allocator, direct_id);
                    return;
                }
            }
        }

        const STACK_CAP: usize = 64;
        var stack_toks: [STACK_CAP]u32 = undefined;
        var stack_prev: [STACK_CAP]i32 = undefined;
        var stack_next: [STACK_CAP]i32 = undefined;
        var stack_rank: [STACK_CAP]u32 = undefined;
        var stack_merged: [STACK_CAP]u32 = undefined;

        const heap_toks: ?[]u32 = if (chunk.len > STACK_CAP) try allocator.alloc(u32, chunk.len) else null;
        defer if (heap_toks) |ht| allocator.free(ht);
        const heap_prev: ?[]i32 = if (chunk.len > STACK_CAP) try allocator.alloc(i32, chunk.len) else null;
        defer if (heap_prev) |hp| allocator.free(hp);
        const heap_next: ?[]i32 = if (chunk.len > STACK_CAP) try allocator.alloc(i32, chunk.len) else null;
        defer if (heap_next) |hn| allocator.free(hn);
        const heap_rank: ?[]u32 = if (chunk.len > STACK_CAP) try allocator.alloc(u32, chunk.len) else null;
        defer if (heap_rank) |hr| allocator.free(hr);
        const heap_merged: ?[]u32 = if (chunk.len > STACK_CAP) try allocator.alloc(u32, chunk.len) else null;
        defer if (heap_merged) |hm| allocator.free(hm);

        const toks = if (heap_toks) |ht| ht else stack_toks[0..chunk.len];
        const prev = if (heap_prev) |hp| hp else stack_prev[0..chunk.len];
        const next = if (heap_next) |hn| hn else stack_next[0..chunk.len];
        const pair_rank = if (heap_rank) |hr| hr else stack_rank[0..chunk.len];
        const pair_merged = if (heap_merged) |hm| hm else stack_merged[0..chunk.len];

        var n: usize = 0;
        for (chunk) |b| {
            if (self.byte_to_id[b]) |bid| {
                toks[n] = bid;
                n += 1;
            } else {
                var hex_buf: [8]u8 = undefined;
                const hex_tok = std.fmt.bufPrint(&hex_buf, "<0x{X:0>2}>", .{b}) catch continue;
                if (self.vocab.get(hex_tok)) |hid| {
                    toks[n] = hid;
                    n += 1;
                }
            }
        }
        if (n == 0) return;
        if (n == 1) {
            try out.append(allocator, toks[0]);
            return;
        }

        for (0..n) |i| {
            prev[i] = @as(i32, @intCast(i)) - 1;
            next[i] = if (i + 1 < n) @as(i32, @intCast(i + 1)) else -1;
            if (i + 1 < n) {
                if (self.merges.get(packPair(toks[i], toks[i + 1]))) |mi| {
                    pair_rank[i] = mi.rank;
                    pair_merged[i] = mi.merged_id;
                } else {
                    pair_rank[i] = std.math.maxInt(u32);
                }
            } else {
                pair_rank[i] = std.math.maxInt(u32);
            }
        }

        const head: i32 = 0;
        var live: usize = n;
        while (live >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var first_match: i32 = -1;
            var cur: i32 = head;
            while (cur >= 0) {
                const c: usize = @intCast(cur);
                const r = pair_rank[c];
                if (r < best_rank) {
                    best_rank = r;
                    first_match = cur;
                }
                cur = next[c];
            }
            if (best_rank == std.math.maxInt(u32) or first_match < 0) break;

            const fm: usize = @intCast(first_match);
            const best_a = toks[fm];
            const best_b = toks[@intCast(next[fm])];

            cur = first_match;
            while (cur >= 0) {
                const c: usize = @intCast(cur);
                const nx = next[c];
                if (nx >= 0 and toks[c] == best_a and toks[@intCast(nx)] == best_b) {
                    const nxu: usize = @intCast(nx);
                    const nnx = next[nxu];
                    toks[c] = pair_merged[c];
                    next[c] = nnx;
                    if (nnx >= 0) prev[@intCast(nnx)] = cur;
                    live -= 1;

                    if (nnx >= 0) {
                        if (self.merges.get(packPair(toks[c], toks[@intCast(nnx)]))) |mi| {
                            pair_rank[c] = mi.rank;
                            pair_merged[c] = mi.merged_id;
                        } else {
                            pair_rank[c] = std.math.maxInt(u32);
                        }
                    } else {
                        pair_rank[c] = std.math.maxInt(u32);
                    }

                    if (prev[c] >= 0) {
                        const pc: usize = @intCast(prev[c]);
                        if (self.merges.get(packPair(toks[pc], toks[c]))) |mi| {
                            pair_rank[pc] = mi.rank;
                            pair_merged[pc] = mi.merged_id;
                        } else {
                            pair_rank[pc] = std.math.maxInt(u32);
                        }
                    }

                    cur = nnx;
                } else {
                    cur = nx;
                }
            }
        }

        var emit: i32 = head;
        while (emit >= 0) {
            const c: usize = @intCast(emit);
            try out.append(allocator, toks[c]);
            emit = next[c];
        }
    }

    pub fn decodedTokenBytes(self: *const BpeTokenizer, id: u32, skip_special: bool) []const u8 {
        if (id >= self.id_to_bytes.len) return "";
        if (skip_special and self.id_is_special[id]) return "";
        return self.id_to_bytes[id];
    }

    pub fn decode(self: *const BpeTokenizer, allocator: std.mem.Allocator, ids: []const u32, skip_special: bool) ![]u8 {
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        for (ids) |id| {
            try self.appendDecodedToken(allocator, id, skip_special, &out);
        }
        return try out.toOwnedSlice(allocator);
    }

    fn appendDecodedToken(self: *const BpeTokenizer, allocator: std.mem.Allocator, id: u32, skip_special: bool, out: *std.ArrayList(u8)) !void {
        const bytes = self.decodedTokenBytes(id, skip_special);
        if (bytes.len > 0) try out.appendSlice(allocator, bytes);
    }

    pub const StreamDecoder = struct {
        tok: *const BpeTokenizer,
        allocator: std.mem.Allocator,
        skip_special: bool,
        pending: [8]u8 = undefined,
        pending_len: usize = 0,

        pub fn init(tok: *const BpeTokenizer, allocator: std.mem.Allocator, skip_special: bool) StreamDecoder {
            return .{ .tok = tok, .allocator = allocator, .skip_special = skip_special };
        }

        pub fn pushToken(self: *StreamDecoder, id: u32) ![]u8 {
            const tok_bytes = self.tok.decodedTokenBytes(id, self.skip_special);
            if (self.pending_len == 0) {
                const valid_end = validUtf8PrefixLen(tok_bytes);
                const rem = tok_bytes.len - valid_end;
                if (rem > 0 and rem <= self.pending.len) {
                    @memcpy(self.pending[0..rem], tok_bytes[valid_end..]);
                    self.pending_len = rem;
                    return try self.allocator.dupe(u8, tok_bytes[0..valid_end]);
                }
                return try self.allocator.dupe(u8, tok_bytes);
            }

            const total_len = self.pending_len + tok_bytes.len;
            var stack_buf: [64]u8 = undefined;
            const heap_buf: ?[]u8 = if (total_len > stack_buf.len) try self.allocator.alloc(u8, total_len) else null;
            defer if (heap_buf) |hb| self.allocator.free(hb);
            const combined = if (heap_buf) |hb| hb else stack_buf[0..total_len];
            @memcpy(combined[0..self.pending_len], self.pending[0..self.pending_len]);
            @memcpy(combined[self.pending_len..total_len], tok_bytes);
            self.pending_len = 0;

            const valid_end = validUtf8PrefixLen(combined);
            const rem = combined.len - valid_end;
            if (rem > 0 and rem <= self.pending.len) {
                @memcpy(self.pending[0..rem], combined[valid_end..]);
                self.pending_len = rem;
                return try self.allocator.dupe(u8, combined[0..valid_end]);
            }
            return try self.allocator.dupe(u8, combined);
        }

        pub fn flush(self: *StreamDecoder) ![]u8 {
            if (self.pending_len == 0) return try self.allocator.alloc(u8, 0);
            const out = try self.allocator.dupe(u8, self.pending[0..self.pending_len]);
            self.pending_len = 0;
            return out;
        }
    };
};

fn hasSingleDigitRegex(val: std.json.Value) bool {
    switch (val) {
        .string => |s| {
            return std.mem.indexOf(u8, s, "\\p{N}|") != null and std.mem.indexOf(u8, s, "\\p{N}{") == null;
        },
        .array => |arr| {
            for (arr.items) |it| {
                if (hasSingleDigitRegex(it)) return true;
            }
            return false;
        },
        .object => |obj| {
            var it = obj.iterator();
            while (it.next()) |e| {
                if (hasSingleDigitRegex(e.value_ptr.*)) return true;
            }
            return false;
        },
        else => return false,
    }
}

fn validUtf8PrefixLen(bytes: []const u8) usize {
    var i: usize = 0;
    while (i < bytes.len) {
        const b0 = bytes[i];
        const expected: usize = if (b0 < 0x80) 1 else if ((b0 & 0xE0) == 0xC0) 2 else if ((b0 & 0xF0) == 0xE0) 3 else if ((b0 & 0xF8) == 0xF0) 4 else 1;
        if (i + expected > bytes.len) {
            return i;
        }
        i += expected;
    }
    return bytes.len;
}

fn utf8SeqLen(s: []const u8) usize {
    const l = std.unicode.utf8ByteSequenceLength(s[0]) catch return 1;
    return @min(l, s.len);
}

fn prevUtf8Start(s: []const u8, end: usize) usize {
    if (end == 0) return 0;
    var p = end - 1;
    while (p > 0 and (s[p] & 0xC0) == 0x80) p -= 1;
    return p;
}

fn decodeUtf8Safe(bytes: []const u8) u21 {
    return std.unicode.utf8Decode(bytes) catch @intCast(bytes[0]);
}

fn isAsciiAlpha(c: u8) bool {
    return (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z');
}

fn isAsciiPunctForWord(c: u8) bool {
    return switch (c) {
        '!', '"', '#', '$', '%', '&', '\'', '(', ')', '*', '+', ',', '-', '.', '/', ':', ';', '<', '=', '>', '?', '@', '[', '\\', ']', '^', '_', '`', '{', '|', '}', '~' => true,
        else => false,
    };
}

fn isUnicodeNumber(cp: u21) bool {
    return cp >= '0' and cp <= '9';
}

fn isCjkOrKana(cp: u21) bool {
    return (cp >= 0x4E00 and cp <= 0x9FA5) or (cp >= 0x3040 and cp <= 0x309F) or (cp >= 0x30A0 and cp <= 0x30FF);
}

fn isLetterOrMark(cp: u21) bool {
    if (cp < 0x80) return isAsciiAlpha(@intCast(cp));
    if (cp >= 0x00C0 and cp <= 0x024F) return cp != 0x00D7 and cp != 0x00F7;
    if (cp >= 0x0300 and cp <= 0x036F) return true; // Combining diacritics \p{M}
    if (cp >= 0x0370 and cp <= 0x1FFF) return true;
    if (cp >= 0x2C00 and cp <= 0xD7AF) return true;
    return false;
}

fn isUnicodePunctOrSym(cp: u21) bool {
    if (cp < 0x80) return isAsciiPunctForWord(@intCast(cp));
    if (cp >= 0x2000 and cp <= 0x2BFF) return true;
    if (cp >= 0x3000 and cp <= 0x303F) return true;
    if (cp >= 0xFE00 and cp <= 0xFE6F) return true;
    if (cp >= 0xFF00 and cp <= 0xFFEF) return true;
    if (cp >= 0x1F000) return true;
    return false;
}

fn isWhitespace(cp: u21) bool {
    return cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0x0B or cp == 0x0C or cp == 0xA0;
}

pub fn runTokenizerSelfTest(allocator: std.mem.Allocator, tok_path: []const u8, out: anytype) !void {
    var tok = try BpeTokenizer.loadFromFile(allocator, tok_path);
    defer tok.deinit();

    const samples = [_][]const u8{
        "Hello, world!",
        "  123456 foo",
        "I'm don't we'll",
        "fn main() -> !void { const x = 42; }\n  ",
        "<｜hy_start:opensource｜>Hi there<｜hy_middle:opensource｜>",
        "a.b :func   \n\n  x",
    };

    for (samples) |s| {
        const ids = try tok.encode(allocator, s, false);
        defer allocator.free(ids);
        const dec = try tok.decode(allocator, ids, false);
        defer allocator.free(dec);
        if (!std.mem.eql(u8, dec, s)) {
            try out.print("FAIL tokenizer roundtrip for {s}: got {s}\n", .{ s, dec });
            return error.VerificationFailed;
        }
        try out.print("[TOK] n={d} ids[0..min(6)]=", .{ids.len});
        const show = @min(ids.len, 6);
        for (ids[0..show], 0..) |id, i| {
            if (i > 0) try out.print(",", .{});
            try out.print("{d}", .{id});
        }
        try out.print("\n", .{});
    }
    try out.print("[PASS] tokenizer ({s}): vocab={d} merges={d} roundtrip=exact\n", .{
        tok_path,
        tok.vocab.count(),
        tok.merges.count(),
    });
}

test "bytelevel BPE encode, decode, special tokens, and streaming UTF-8" {
    const allocator = std.testing.allocator;
    const sample_json =
        \\{
        \\  "added_tokens": [
        \\    {"id": 100, "content": "<|im_start|>", "special": true}
        \\  ],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "a": 0, "b": 1, "c": 2, "d": 3, "h": 4, "i": 5, "Ġ": 6,
        \\      "hi": 7, "ab": 8, "Ġhi": 9, "ä": 10, "½": 11, "ł": 12
        \\    },
        \\    "merges": [
        \\      ["h", "i"],
        \\      "a b",
        \\      ["Ġ", "hi"]
        \\    ]
        \\  }
        \\}
    ;
    var tok = try BpeTokenizer.loadFromSlice(allocator, sample_json);
    defer tok.deinit();

    const ids = try tok.encode(allocator, "<|im_start|>hi ab", false);
    defer allocator.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 100, 7, 6, 8 }, ids);

    const dec = try tok.decode(allocator, ids, false);
    defer allocator.free(dec);
    try std.testing.expectEqualStrings("<|im_start|>hi ab", dec);

    // StreamDecoder must buffer split 3-byte UTF-8 rune ("你" = E4 BD A0 -> mapped across tokens 10, 11, 12 -> E4 BD A0)
    // Using raw bytes directly via byte-level mapping of E4, BD, A0:
    // Notice E4 (0xE4=228 -> direct cp 228 'ä' = tok 10), BD (0xBD=189 -> cp 189 '½' = tok 11), A0 (0xA0=160 -> cp 323 'Ń').
    // Test partial UTF-8 buffering over two calls by feeding split bytes through vocab check:
    var sd = BpeTokenizer.StreamDecoder.init(&tok, allocator, false);
    const p0 = try sd.pushToken(10); // 0xE4
    defer allocator.free(p0);
    try std.testing.expectEqual(@as(usize, 0), p0.len);
    const p1 = try sd.pushToken(11); // 0xBD
    defer allocator.free(p1);
    try std.testing.expectEqual(@as(usize, 0), p1.len);
    const tail = try sd.flush();
    defer allocator.free(tail);
    try std.testing.expectEqualSlices(u8, &.{ 0xE4, 0xBD }, tail);
}

test "BpeTokenizer recognizes ChatML multi-EOS and Qwen4 image_pad special tokens" {
    const allocator = std.testing.allocator;
    const sample_json =
        \\{
        \\  "added_tokens": [
        \\    {"id": 248044, "content": "<|endoftext|>", "special": true},
        \\    {"id": 248046, "content": "<|im_end|>", "special": true},
        \\    {"id": 248056, "content": "<|image_pad|>", "special": true}
        \\  ],
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {"h": 0, "i": 1},
        \\    "merges": []
        \\  }
        \\}
    ;
    var tok = try BpeTokenizer.loadFromSlice(allocator, sample_json);
    defer tok.deinit();

    try std.testing.expectEqual(@as(?u32, 248044), tok.eos_id);
    try std.testing.expectEqual(@as(usize, 2), tok.eosSlice().len);
    try std.testing.expect(tok.isEos(248044));
    try std.testing.expect(tok.isEos(248046));
    try std.testing.expect(!tok.isEos(0));
    try std.testing.expectEqual(@as(?u32, 248056), tok.image_token_id);
}

test "BpeTokenizer single-digit \\p{N}| regex pretokenizer splits multi-digit runs" {
    const allocator = std.testing.allocator;
    const single_digit_json =
        \\{
        \\  "pre_tokenizer": {
        \\    "type": "Sequence",
        \\    "pretokenizers": [
        \\      {"type": "Split", "pattern": {"Regex": "|\\p{N}|"}}
        \\    ]
        \\  },
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {"1": 16, "5": 20, "15": 99},
        \\    "merges": [["1", "5"]]
        \\  }
        \\}
    ;
    var tok_q4 = try BpeTokenizer.loadFromSlice(allocator, single_digit_json);
    defer tok_q4.deinit();
    try std.testing.expect(tok_q4.single_digit_numbers);
    const ids_q4 = try tok_q4.encode(allocator, "15", false);
    defer allocator.free(ids_q4);
    try std.testing.expectEqualSlices(u32, &.{ 16, 20 }, ids_q4);

    const grouped_digit_json =
        \\{
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {"1": 16, "5": 20, "15": 99},
        \\    "merges": [["1", "5"]]
        \\  }
        \\}
    ;
    var tok_def = try BpeTokenizer.loadFromSlice(allocator, grouped_digit_json);
    defer tok_def.deinit();
    try std.testing.expect(!tok_def.single_digit_numbers);
    const ids_def = try tok_def.encode(allocator, "15", false);
    defer allocator.free(ids_def);
    try std.testing.expectEqualSlices(u32, &.{99}, ids_def);
}
