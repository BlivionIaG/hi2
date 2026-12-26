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
    tekken_bytes_vocab: std.StringHashMap(u32),
    is_tekken: bool = false,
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

    fn readFilePortable(allocator: std.mem.Allocator, io: std.Io, path: []const u8, max_bytes: usize) ![]u8 {
        const file = if (std.fs.path.isAbsolute(path))
            try std.Io.Dir.openFileAbsolute(io, path, .{})
        else
            try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        var fr = file.reader(io, &.{});
        return fr.interface.allocRemaining(allocator, .limited(max_bytes)) catch |err| switch (err) {
            error.ReadFailed => return fr.err.?,
            error.OutOfMemory, error.StreamTooLong => |e| return e,
        };
    }

    pub fn loadFromFile(allocator: std.mem.Allocator, path: []const u8) !BpeTokenizer {
        const io = std.Io.Threaded.global_single_threaded.io();
        const data = try readFilePortable(allocator, io, path, 128 * 1024 * 1024);
        defer allocator.free(data);
        return loadFromSlice(allocator, data);
    }

    pub fn loadTekkenFromFile(allocator: std.mem.Allocator, path: []const u8) !BpeTokenizer {
        const io = std.Io.Threaded.global_single_threaded.io();
        return loadTekkenFromFileIo(allocator, io, path);
    }

    pub fn loadTekkenFromFileIo(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !BpeTokenizer {
        const data = try readFilePortable(allocator, io, path, 128 * 1024 * 1024);
        defer allocator.free(data);
        return loadTekkenFromSlice(allocator, data);
    }

    pub fn loadAutoFromDir(allocator: std.mem.Allocator, dir_path: []const u8) !BpeTokenizer {
        return loadAutoFromDirIo(allocator, std.Io.Threaded.global_single_threaded.io(), dir_path);
    }

    pub fn loadAutoFromDirIo(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !BpeTokenizer {
        const tekken_path = try std.fs.path.join(allocator, &.{ dir_path, "tekken.json" });
        defer allocator.free(tekken_path);
        if (loadTekkenFromFileIo(allocator, io, tekken_path)) |tok| {
            return tok;
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }
        const tok_path = try std.fs.path.join(allocator, &.{ dir_path, "tokenizer.json" });
        defer allocator.free(tok_path);
        const data = readFilePortable(allocator, io, tok_path, 128 * 1024 * 1024) catch |err| switch (err) {
            error.FileNotFound => blk: {
                const compat_path = try std.fs.path.join(allocator, &.{ dir_path, "tokenizer-compat", "tokenizer.json" });
                defer allocator.free(compat_path);
                break :blk try readFilePortable(allocator, io, compat_path, 128 * 1024 * 1024);
            },
            else => return err,
        };
        defer allocator.free(data);
        return loadFromSlice(allocator, data);
    }

    fn looksLikeTekkenJson(json_bytes: []const u8) bool {
        const head = json_bytes[0..@min(json_bytes.len, 4096)];
        const has_model = std.mem.indexOf(u8, head, "\"model\"") != null;
        const has_tekken_marker = std.mem.indexOf(u8, head, "\"token_bytes\"") != null or
            std.mem.indexOf(u8, head, "\"default_num_special_tokens\"") != null or
            std.mem.indexOf(u8, head, "\"num_vocab_tokens\"") != null;
        return !has_model and has_tekken_marker;
    }

    const TekkenConfigJson = struct {
        pattern: ?[]const u8 = null,
        num_vocab_tokens: ?u32 = null,
        default_vocab_size: ?u32 = null,
        default_num_special_tokens: ?u32 = null,
        version: ?[]const u8 = null,
    };

    const TekkenVocabEntryJson = struct {
        rank: u32,
        token_bytes: []const u8,
        token_str: ?[]const u8 = null,
    };

    const TekkenSpecialTokenJson = struct {
        rank: u32,
        token_str: []const u8,
        is_control: bool = false,
    };

    const TekkenJson = struct {
        config: ?TekkenConfigJson = null,
        vocab: []const TekkenVocabEntryJson = &.{},
        special_tokens: []const TekkenSpecialTokenJson = &.{},
    };

    pub fn loadTekkenFromSlice(allocator: std.mem.Allocator, json_bytes: []const u8) !BpeTokenizer {
        var parse_arena = std.heap.ArenaAllocator.init(allocator);
        defer parse_arena.deinit();

        const parsed = std.json.parseFromSlice(TekkenJson, parse_arena.allocator(), json_bytes, .{
            .ignore_unknown_fields = true,
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidTokenizerJson,
        };
        const root = parsed.value;
        if (root.vocab.len == 0) return error.InvalidTokenizerJson;

        const cfg = root.config orelse TekkenConfigJson{};
        const num_special: u32 = cfg.default_num_special_tokens orelse 1000;
        const target_vocab_size: usize = if (cfg.default_vocab_size) |v|
            v
        else if (cfg.num_vocab_tokens) |v|
            v
        else
            @as(usize, num_special) + root.vocab.len;
        const inner_vocab_limit: usize = if (target_vocab_size > num_special)
            @min(root.vocab.len, target_vocab_size - num_special)
        else
            root.vocab.len;

        var max_id: u32 = if (target_vocab_size > 0) @intCast(target_vocab_size - 1) else 0;
        for (root.special_tokens) |st| {
            if (st.rank > max_id) max_id = st.rank;
        }
        for (root.vocab[0..inner_vocab_limit]) |entry| {
            const id = std.math.add(u32, num_special, entry.rank) catch return error.InvalidTokenizerJson;
            if (id > max_id) max_id = id;
        }
        const total_ids: usize = @as(usize, max_id) + 1;

        var self = BpeTokenizer{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
            .vocab = std.StringHashMap(u32).init(allocator),
            .tekken_bytes_vocab = std.StringHashMap(u32).init(allocator),
            .is_tekken = true,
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

        self.id_to_token = try aa.alloc([]const u8, total_ids);
        @memset(self.id_to_token, "");
        self.id_to_bytes = try aa.alloc([]const u8, total_ids);
        @memset(self.id_to_bytes, "");
        self.id_is_special = try aa.alloc(bool, total_ids);
        @memset(self.id_is_special, false);

        try self.vocab.ensureTotalCapacity(@intCast(inner_vocab_limit + root.special_tokens.len + 64));
        try self.tekken_bytes_vocab.ensureTotalCapacity(@intCast(inner_vocab_limit + 64));

        // 1. Register special tokens (IDs 0 .. num_special - 1).
        for (root.special_tokens) |st| {
            const id_u = st.rank;
            if (id_u >= total_ids) return error.InvalidTokenizerJson;
            const s_dup = try aa.dupe(u8, st.token_str);
            self.id_to_token[id_u] = s_dup;
            self.id_to_bytes[id_u] = s_dup;
            self.id_is_special[id_u] = true;
            if (s_dup.len > 0) {
                try self.vocab.put(s_dup, id_u);
                try self.added_buckets[s_dup[0]].append(self.allocator, .{
                    .id = id_u,
                    .content = s_dup,
                    .special = true,
                });
                if (std.mem.eql(u8, s_dup, "<s>") or std.mem.eql(u8, s_dup, "<|begin_of_text|>")) {
                    if (self.bos_id == null) self.bos_id = id_u;
                }
                if (std.mem.eql(u8, s_dup, "</s>") or
                    std.mem.eql(u8, s_dup, "<|end_of_text|>") or
                    std.mem.eql(u8, s_dup, "<|endoftext|>"))
                {
                    self.addEosId(id_u);
                }
                if (std.mem.eql(u8, s_dup, "[IMG]") or
                    std.mem.eql(u8, s_dup, "<image>") or
                    std.mem.eql(u8, s_dup, "<|image_pad|>"))
                {
                    if (self.image_token_id == null) self.image_token_id = id_u;
                }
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

        // 2. Register regular Tekken vocab tokens (base64 token_bytes -> ID = num_special + rank).
        const decoder = std.base64.standard.Decoder;
        for (root.vocab[0..inner_vocab_limit]) |entry| {
            if (entry.rank >= inner_vocab_limit) continue;
            const id_u = num_special + entry.rank;
            const dec_len = decoder.calcSizeForSlice(entry.token_bytes) catch return error.InvalidTokenizerJson;
            const raw = try aa.alloc(u8, dec_len);
            decoder.decode(raw, entry.token_bytes) catch return error.InvalidTokenizerJson;
            self.id_to_bytes[id_u] = raw;
            self.id_to_token[id_u] = if (entry.token_str) |ts| try aa.dupe(u8, ts) else raw;
            self.id_is_special[id_u] = false;
            try self.tekken_bytes_vocab.put(raw, id_u);
            if (!self.vocab.contains(raw)) {
                try self.vocab.put(raw, id_u);
            }
            if (raw.len == 1) {
                self.byte_to_id[raw[0]] = id_u;
            }
        }

        return self;
    }

    pub fn loadFromSlice(allocator: std.mem.Allocator, json_bytes: []const u8) !BpeTokenizer {
        if (looksLikeTekkenJson(json_bytes)) {
            return loadTekkenFromSlice(allocator, json_bytes);
        }
        var self = BpeTokenizer{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
            .vocab = undefined,
            .tekken_bytes_vocab = std.StringHashMap(u32).init(allocator),
            .is_tekken = false,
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
        self.tekken_bytes_vocab.deinit();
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
        if (self.is_tekken) {
            return self.pretokTekken(allocator, span, out);
        }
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
        if (self.is_tekken) {
            return self.bpeChunkTekken(allocator, chunk, out);
        }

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

    /// Tekken v15 regex pretokenizer:
    /// `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    fn pretokTekken(self: *const BpeTokenizer, allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        while (i < text.len) {
            const start = i;
            const c0 = text[i];
            const cp0_len = utf8SeqLen(text[i..]);
            const cp0 = decodeUtf8Safe(text[i..][0..cp0_len]);

            // Branches 1 & 2 (starting directly on \p{L}|\p{M}, or 1-char prefix [^\r\n\p{L}\p{N}] followed by \p{L}|\p{M}).
            if (isTekkenLetterOrMark(cp0)) {
                const end_pos = matchTekkenLetterRun(text, i);
                i = end_pos;
                try self.bpeChunkTekken(allocator, text[start..i], out);
                continue;
            }
            if (c0 != '\r' and c0 != '\n' and !isTekkenNumber(cp0)) {
                if (i + cp0_len < text.len) {
                    const l1 = utf8SeqLen(text[i + cp0_len ..]);
                    const cp1 = decodeUtf8Safe(text[i + cp0_len ..][0..l1]);
                    if (isTekkenLetterOrMark(cp1)) {
                        i = matchTekkenLetterRun(text, i + cp0_len);
                        try self.bpeChunkTekken(allocator, text[start..i], out);
                        continue;
                    }
                }
            }

            // Branches 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
            if (isTekkenNumber(cp0)) {
                var num_cps: usize = 0;
                var j = i;
                while (j < text.len) {
                    const l = utf8SeqLen(text[j..]);
                    const cp = decodeUtf8Safe(text[j..][0..l]);
                    if (!isTekkenNumber(cp)) break;
                    j += l;
                    num_cps += 1;
                }
                const rem = num_cps % 3;
                const take = if (rem == 0) 3 else rem;
                var taken: usize = 0;
                while (taken < take and i < text.len) : (taken += 1) {
                    i += utf8SeqLen(text[i..]);
                }
                try self.bpeChunkTekken(allocator, text[start..i], out);
                continue;
            }

            // Branch 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
            if (!isTekkenWhitespace(cp0) and !isTekkenLetterOrMark(cp0) and !isTekkenNumber(cp0)) {
                i += cp0_len;
                while (i < text.len) {
                    const l = utf8SeqLen(text[i..]);
                    const cp = decodeUtf8Safe(text[i..][0..l]);
                    if (isTekkenWhitespace(cp) or isTekkenLetterOrMark(cp) or isTekkenNumber(cp)) break;
                    i += l;
                }
                while (i < text.len and (text[i] == '\r' or text[i] == '\n' or text[i] == '/')) i += 1;
                try self.bpeChunkTekken(allocator, text[start..i], out);
                continue;
            }
            if (c0 == ' ' and i + 1 < text.len) {
                const l1 = utf8SeqLen(text[i + 1 ..]);
                const cp1 = decodeUtf8Safe(text[i + 1 ..][0..l1]);
                if (!isTekkenWhitespace(cp1) and !isTekkenLetterOrMark(cp1) and !isTekkenNumber(cp1)) {
                    i += 1 + l1;
                    while (i < text.len) {
                        const l = utf8SeqLen(text[i..]);
                        const cp = decodeUtf8Safe(text[i..][0..l]);
                        if (isTekkenWhitespace(cp) or isTekkenLetterOrMark(cp) or isTekkenNumber(cp)) break;
                        i += l;
                    }
                    while (i < text.len and (text[i] == '\r' or text[i] == '\n' or text[i] == '/')) i += 1;
                    try self.bpeChunkTekken(allocator, text[start..i], out);
                    continue;
                }
            }

            // Branches 6, 7, 8: \s*[\r\n]+|\s+(?!\S)|\s+
            if (isTekkenWhitespace(cp0)) {
                var j = i + cp0_len;
                var last_nl_end: ?usize = if (c0 == '\r' or c0 == '\n') j else null;
                while (j < text.len) {
                    const l = utf8SeqLen(text[j..]);
                    const cp = decodeUtf8Safe(text[j..][0..l]);
                    if (!isTekkenWhitespace(cp)) break;
                    j += l;
                    if (cp == '\r' or cp == '\n') last_nl_end = j;
                }
                if (last_nl_end) |nl_end| {
                    i = nl_end;
                    try self.bpeChunkTekken(allocator, text[start..i], out);
                    continue;
                }
                if (j < text.len and j > start + cp0_len) {
                    i = prevUtf8Start(text, j);
                    try self.bpeChunkTekken(allocator, text[start..i], out);
                    continue;
                }
                i = j;
                try self.bpeChunkTekken(allocator, text[start..i], out);
                continue;
            }

            i += cp0_len;
            try self.bpeChunkTekken(allocator, text[start..i], out);
        }
    }

    fn tekkenPairLookup(self: *const BpeTokenizer, id_a: u32, id_b: u32, scratch: *std.ArrayList(u8)) !u32 {
        const ba = self.id_to_bytes[id_a];
        const bb = self.id_to_bytes[id_b];
        const total = ba.len + bb.len;
        if (total <= 256) {
            var stack_buf: [256]u8 = undefined;
            @memcpy(stack_buf[0..ba.len], ba);
            @memcpy(stack_buf[ba.len..total], bb);
            return self.tekken_bytes_vocab.get(stack_buf[0..total]) orelse std.math.maxInt(u32);
        }
        scratch.clearRetainingCapacity();
        try scratch.appendSlice(self.allocator, ba);
        try scratch.appendSlice(self.allocator, bb);
        return self.tekken_bytes_vocab.get(scratch.items) orelse std.math.maxInt(u32);
    }

    fn bpeChunkTekken(self: *const BpeTokenizer, allocator: std.mem.Allocator, chunk: []const u8, out: *std.ArrayList(u32)) !void {
        if (chunk.len == 0) return;
        if (self.tekken_bytes_vocab.get(chunk)) |direct_id| {
            try out.append(allocator, direct_id);
            return;
        }

        const n = chunk.len;
        if (n == 1) {
            const bid = self.byte_to_id[chunk[0]] orelse return error.MissingByteToken;
            try out.append(allocator, bid);
            return;
        }

        const STACK_CAP: usize = 64;
        var stack_toks: [STACK_CAP]u32 = undefined;
        var stack_prev: [STACK_CAP]i32 = undefined;
        var stack_next: [STACK_CAP]i32 = undefined;
        var stack_pair: [STACK_CAP]u32 = undefined;

        const heap_toks: ?[]u32 = if (n > STACK_CAP) try allocator.alloc(u32, n) else null;
        defer if (heap_toks) |ht| allocator.free(ht);
        const heap_prev: ?[]i32 = if (n > STACK_CAP) try allocator.alloc(i32, n) else null;
        defer if (heap_prev) |hp| allocator.free(hp);
        const heap_next: ?[]i32 = if (n > STACK_CAP) try allocator.alloc(i32, n) else null;
        defer if (heap_next) |hn| allocator.free(hn);
        const heap_pair: ?[]u32 = if (n > STACK_CAP) try allocator.alloc(u32, n) else null;
        defer if (heap_pair) |hp| allocator.free(hp);

        const toks = if (heap_toks) |ht| ht else stack_toks[0..n];
        const prev = if (heap_prev) |hp| hp else stack_prev[0..n];
        const next = if (heap_next) |hn| hn else stack_next[0..n];
        const pair_id = if (heap_pair) |hp| hp else stack_pair[0..n];

        for (chunk, 0..) |b, idx| {
            toks[idx] = self.byte_to_id[b] orelse return error.MissingByteToken;
        }

        var concat_scratch = std.ArrayList(u8).empty;
        defer concat_scratch.deinit(self.allocator);

        for (0..n) |i| {
            prev[i] = @as(i32, @intCast(i)) - 1;
            next[i] = if (i + 1 < n) @as(i32, @intCast(i + 1)) else -1;
            pair_id[i] = if (i + 1 < n)
                try self.tekkenPairLookup(toks[i], toks[i + 1], &concat_scratch)
            else
                std.math.maxInt(u32);
        }

        const head: i32 = 0;
        var live: usize = n;
        while (live >= 2) {
            var best_id: u32 = std.math.maxInt(u32);
            var best_pos: i32 = -1;
            var cur: i32 = head;
            while (cur >= 0) {
                const c: usize = @intCast(cur);
                const pid = pair_id[c];
                if (pid < best_id) {
                    best_id = pid;
                    best_pos = cur;
                }
                cur = next[c];
            }
            if (best_id == std.math.maxInt(u32) or best_pos < 0) break;

            const c: usize = @intCast(best_pos);
            const nx = next[c];
            if (nx < 0) break;
            const nxu: usize = @intCast(nx);
            const nnx = next[nxu];

            toks[c] = best_id;
            next[c] = nnx;
            if (nnx >= 0) prev[@intCast(nnx)] = best_pos;
            live -= 1;

            pair_id[c] = if (nnx >= 0)
                try self.tekkenPairLookup(toks[c], toks[@intCast(nnx)], &concat_scratch)
            else
                std.math.maxInt(u32);
            if (prev[c] >= 0) {
                const pc: usize = @intCast(prev[c]);
                pair_id[pc] = try self.tekkenPairLookup(toks[pc], toks[c], &concat_scratch);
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

const tekken_unicode = @import("tekken_unicode.zig");

fn isTekkenUpper(cp: u21) bool {
    if (cp >= 'A' and cp <= 'Z') return true;
    if (cp < 0x80) return false;
    return tekken_unicode.inRanges(&tekken_unicode.UPPER_OR_TITLE_RANGES, cp);
}

fn isTekkenLower(cp: u21) bool {
    if (cp >= 'a' and cp <= 'z') return true;
    if (cp < 0x80) return false;
    return tekken_unicode.inRanges(&tekken_unicode.LOWER_RANGES, cp);
}

fn isTekkenOtherLetterOrMark(cp: u21) bool {
    if (cp < 0x80) return false;
    return tekken_unicode.inRanges(&tekken_unicode.OTHER_LETTER_OR_MARK_RANGES, cp);
}

fn isTekkenLetterOrMark(cp: u21) bool {
    return isTekkenUpper(cp) or isTekkenLower(cp) or isTekkenOtherLetterOrMark(cp);
}

fn isTekkenNumber(cp: u21) bool {
    if (cp >= '0' and cp <= '9') return true;
    if (cp < 0x80) return false;
    return tekken_unicode.inRanges(&tekken_unicode.NUMBER_RANGES, cp);
}

fn isTekkenWhitespace(cp: u21) bool {
    return isWhitespace(cp) or (cp >= 0x2000 and cp <= 0x200A) or cp == 0x3000;
}

/// Match Branches 1 & 2 of Tekken's regex starting at the first letter/mark in a run:
/// Branch 1: `[Lu|Lt|Lm|Lo|M]*[Ll|Lm|Lo|M]+`
/// Branch 2: `[Lu|Lt|Lm|Lo|M]+[Ll|Lm|Lo|M]*`
fn matchTekkenLetterRun(text: []const u8, start: usize) usize {
    var run_end = start;
    var first_ll: ?usize = null;
    var last_lo_or_m: ?usize = null;
    while (run_end < text.len) {
        const l = utf8SeqLen(text[run_end..]);
        const cp = decodeUtf8Safe(text[run_end..][0..l]);
        if (!isTekkenLetterOrMark(cp)) break;
        if (isTekkenLower(cp) and first_ll == null) {
            first_ll = run_end;
        }
        if (isTekkenOtherLetterOrMark(cp)) {
            last_lo_or_m = run_end + l;
        }
        run_end += l;
    }
    if (first_ll) |ll_pos| {
        var end1 = ll_pos;
        while (end1 < run_end) {
            const l = utf8SeqLen(text[end1..]);
            const cp = decodeUtf8Safe(text[end1..][0..l]);
            if (isTekkenUpper(cp)) break;
            end1 += l;
        }
        return end1;
    }
    if (last_lo_or_m) |lo_end| {
        return lo_end;
    }
    return run_end;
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

test "BpeTokenizer loads Tekken v15 JSON, merges by lowest rank, handles specials and byte tokens" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const enc = std.base64.standard.Encoder;

    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    try buf.appendSlice(allocator,
        \\{
        \\  "config": {
        \\    "pattern": "tekken",
        \\    "num_vocab_tokens": 1265,
        \\    "default_vocab_size": 1265,
        \\    "default_num_special_tokens": 1000,
        \\    "version": "v15"
        \\  },
        \\  "special_tokens": [
        \\    {"rank": 0, "token_str": "<unk>", "is_control": true},
        \\    {"rank": 1, "token_str": "<s>", "is_control": true},
        \\    {"rank": 2, "token_str": "</s>", "is_control": true},
        \\    {"rank": 3, "token_str": "[INST]", "is_control": true},
        \\    {"rank": 4, "token_str": "[/INST]", "is_control": true},
        \\    {"rank": 10, "token_str": "[IMG]", "is_control": true}
        \\  ],
        \\  "vocab": [
    );

    // Ranks 0..255 = single raw bytes 0..255 (IDs 1000..1255).
    for (0..256) |b| {
        const raw = [_]u8{@intCast(b)};
        var b64: [8]u8 = undefined;
        const encoded = enc.encode(&b64, &raw);
        if (b > 0) try buf.append(allocator, ',');
        const item = try std.fmt.allocPrint(
            allocator,
            "{{\"rank\":{d},\"token_bytes\":\"{s}\",\"token_str\":null}}",
            .{ b, encoded },
        );
        defer allocator.free(item);
        try buf.appendSlice(allocator, item);
    }

    // Extra multi-byte merges with explicit rank ordering:
    // rank 256 (ID 1256): "ab"
    // rank 257 (ID 1257): "bc"
    // rank 258 (ID 1258): "abc"
    // rank 259 (ID 1259): "12"
    // rank 260 (ID 1260): "234"
    // rank 261 (ID 1261): "aaaa"
    // rank 262 (ID 1262): "aa"
    // rank 263 (ID 1263): "aaa"
    // rank 264 (ID 1264): " hi"
    const extras = [_]struct { rank: u32, bytes: []const u8 }{
        .{ .rank = 256, .bytes = "ab" },
        .{ .rank = 257, .bytes = "bc" },
        .{ .rank = 258, .bytes = "abc" },
        .{ .rank = 259, .bytes = "12" },
        .{ .rank = 260, .bytes = "234" },
        .{ .rank = 261, .bytes = "aaaa" },
        .{ .rank = 262, .bytes = "aa" },
        .{ .rank = 263, .bytes = "aaa" },
        .{ .rank = 264, .bytes = " hi" },
    };
    for (extras) |ex| {
        var b64: [32]u8 = undefined;
        const encoded = enc.encode(&b64, ex.bytes);
        const item = try std.fmt.allocPrint(
            allocator,
            ",{{\"rank\":{d},\"token_bytes\":\"{s}\",\"token_str\":null}}",
            .{ ex.rank, encoded },
        );
        defer allocator.free(item);
        try buf.appendSlice(allocator, item);
    }
    try buf.appendSlice(allocator, "]}");

    var tok = try BpeTokenizer.loadTekkenFromSlice(allocator, buf.items);
    defer tok.deinit();

    try std.testing.expect(tok.is_tekken);
    try std.testing.expectEqual(@as(?u32, 1), tok.bos_id);
    try std.testing.expect(tok.isEos(2));
    try std.testing.expectEqual(@as(?u32, 10), tok.image_token_id);
    try std.testing.expect(tok.id_is_special[0]);
    try std.testing.expect(tok.id_is_special[3]);
    try std.testing.expect(!tok.id_is_special[1000 + 'a']);
    try std.testing.expectEqual(@as(?u32, 1000 + 'a'), tok.byte_to_id['a']);

    // Special token + Tekken pretokenization + BPE merge by lowest rank + raw roundtrip.
    const prompt = "[INST]abc hi 1234[/INST]";
    const ids = try tok.encode(allocator, prompt, true);
    defer allocator.free(ids);
    // Expected:
    // <s>=1, [INST]=3, "abc"=1258, " hi"=1264, " "=1032, "1"=1049, "234"=1260, [/INST]=4
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 1258, 1264, 1032, 1049, 1260, 4 }, ids);

    const dec_full = try tok.decode(allocator, ids, false);
    defer allocator.free(dec_full);
    try std.testing.expectEqualStrings("<s>[INST]abc hi 1234[/INST]", dec_full);

    const dec_nospec = try tok.decode(allocator, ids, true);
    defer allocator.free(dec_nospec);
    try std.testing.expectEqualStrings("abc hi 1234", dec_nospec);

    // Check raw non-ASCII UTF-8 byte roundtrip without GPT-2 unicode remapping.
    const utf8_sample = "你好";
    const utf8_ids = try tok.encode(allocator, utf8_sample, false);
    defer allocator.free(utf8_ids);
    try std.testing.expectEqual(@as(usize, utf8_sample.len), utf8_ids.len);
    for (utf8_sample, 0..) |byte, idx| {
        try std.testing.expectEqual(@as(u32, 1000 + @as(u32, byte)), utf8_ids[idx]);
    }
    const utf8_dec = try tok.decode(allocator, utf8_ids, false);
    defer allocator.free(utf8_dec);
    try std.testing.expectEqualStrings(utf8_sample, utf8_dec);

    // Check loadAutoFromDir with tekken.json on disk.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir_path);
    const tekken_path = try std.fs.path.join(allocator, &.{ dir_path, "tekken.json" });
    defer allocator.free(tekken_path);
    try tmp.dir.writeFile(io, .{ .sub_path = "tekken.json", .data = buf.items });

    var tok_auto = try BpeTokenizer.loadAutoFromDir(allocator, dir_path);
    defer tok_auto.deinit();
    const auto_ids = try tok_auto.encode(allocator, "aaaaaaa", false);
    defer allocator.free(auto_ids);
    // "aa" (1262) merges before "aaa" (1263), then "aaaa" (1261) + "aaa" (1263)
    try std.testing.expectEqualSlices(u32, &.{ 1261, 1263 }, auto_ids);
}

test "tekken pretokenizer splits Arabic punctuation using exact Unicode categories" {
    // Arabic word + U+060C (Arabic comma, Po) + Arabic word must split at U+060C
    // instead of merging across punctuation.
    try std.testing.expect(!isTekkenLetterOrMark(0x060C));
    try std.testing.expect(isTekkenLetterOrMark(0x0627)); // ARABIC LETTER ALEF
    const w1 = "مرحبا";
    const text = w1 ++ "\u{060C}بك";
    try std.testing.expectEqual(w1.len, matchTekkenLetterRun(text, 0));
}
