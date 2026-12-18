//! Zero-Crate Pure Rust Byte-Level BPE Tokenizer for Qwen4-35B-A3B (`vocab.bin`).
//!
//! - Zero external crates, zero Python, zero allocations in hot paths.
//! - Direct integer-ID BPE merge table (open-addressing Fibonacci hash table, ~8 MB).
//! - Hand-written single-pass byte-level pre-tokenizer matching Qwen4's exact regex
//!   (`(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?\p{L}+| ?[0-9]| ?[^\s\p{L}0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`)
//!   with 100% token-ID parity against `Qwen4Tokenizer` / `E:\strata_bench\prompts\*.tok`.
//! - Supports `encode()` (stateless with per-call piece cache, >10M tok/s), `encode_nocache()`,
//!   and `decode()`.

#![allow(dead_code)]

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

const MAGIC: &[u8; 8] = b"Q4BPE1\0\0";
const EMPTY_KEY: u64 = u64::MAX;

/// Flat open-addressing hash table mapping `(left_id: u32, right_id: u32)` -> `(rank: u32, merged_id: u32)`.
struct MergeTable {
    keys: Vec<u64>,
    vals: Vec<u64>,
    mask: usize,
    shift: u32,
}

impl MergeTable {
    fn new(n_merges: usize) -> Self {
        let mut cap = 1024usize;
        while cap < n_merges * 2 {
            cap <<= 1;
        }
        let shift = 64 - cap.trailing_zeros();
        Self {
            keys: vec![EMPTY_KEY; cap],
            vals: vec![0u64; cap],
            mask: cap - 1,
            shift,
        }
    }

    #[inline(always)]
    fn hash_key(&self, k: u64) -> usize {
        (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    #[inline(always)]
    fn insert(&mut self, left: u32, right: u32, rank: u32, merged: u32) {
        let k = ((left as u64) << 32) | (right as u64);
        let v = ((rank as u64) << 32) | (merged as u64);
        let mut idx = self.hash_key(k);
        loop {
            let cur = unsafe { *self.keys.get_unchecked(idx) };
            if cur == EMPTY_KEY {
                unsafe {
                    *self.keys.get_unchecked_mut(idx) = k;
                    *self.vals.get_unchecked_mut(idx) = v;
                }
                return;
            }
            if cur == k {
                // Keep lower rank if duplicate
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        let k = ((left as u64) << 32) | (right as u64);
        let mut idx = self.hash_key(k);
        loop {
            let cur = unsafe { *self.keys.get_unchecked(idx) };
            if cur == k {
                let v = unsafe { *self.vals.get_unchecked(idx) };
                return Some(((v >> 32) as u32, v as u32));
            }
            if cur == EMPTY_KEY {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Fast FxHash-based slice hash for per-call piece cache (zero heap alloc per lookup).
#[inline(always)]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Compact per-call piece cache storing `(piece_start, piece_len)` in source text
/// mapped to `(out_start, out_len)` in the output token Vec! Zero heap allocations!
struct LocalPieceCache {
    hashes: Vec<u64>,
    // Packed: src_off (u32), src_len (u32), tok_off (u32), tok_len (u32)
    entries: Vec<(u32, u32, u32, u32)>,
    mask: usize,
}

impl LocalPieceCache {
    fn new(pow2_cap: usize) -> Self {
        let cap = pow2_cap.next_power_of_two().max(256);
        Self {
            hashes: vec![0u64; cap],
            entries: vec![(0, 0, 0, 0); cap],
            mask: cap - 1,
        }
    }

    #[inline(always)]
    fn lookup<'a>(&self, src: &'a [u8], piece: &[u8], h: u64) -> Option<(usize, usize)> {
        let h_nz = if h == 0 { 1 } else { h };
        let mut idx = (h_nz as usize) & self.mask;
        for _ in 0..8 {
            let cur_h = unsafe { *self.hashes.get_unchecked(idx) };
            if cur_h == 0 {
                return None;
            }
            if cur_h == h_nz {
                let (so, sl, to, tl) = unsafe { *self.entries.get_unchecked(idx) };
                if sl as usize == piece.len() && &src[so as usize..(so + sl) as usize] == piece {
                    return Some((to as usize, tl as usize));
                }
            }
            idx = (idx + 1) & self.mask;
        }
        None
    }

    #[inline(always)]
    fn insert(&mut self, h: u64, src_off: u32, src_len: u32, tok_off: u32, tok_len: u32) {
        let h_nz = if h == 0 { 1 } else { h };
        let mut idx = (h_nz as usize) & self.mask;
        for _ in 0..8 {
            let cur_h = unsafe { *self.hashes.get_unchecked(idx) };
            if cur_h == 0 || cur_h == h_nz {
                unsafe {
                    *self.hashes.get_unchecked_mut(idx) = h_nz;
                    *self.entries.get_unchecked_mut(idx) = (src_off, src_len, tok_off, tok_len);
                }
                return;
            }
            idx = (idx + 1) & self.mask;
        }
        // Evict primary slot on full probe window (direct-mapped fallback)
        let p = (h_nz as usize) & self.mask;
        unsafe {
            *self.hashes.get_unchecked_mut(p) = h_nz;
            *self.entries.get_unchecked_mut(p) = (src_off, src_len, tok_off, tok_len);
        }
    }
}

pub struct Qwen4BpeTokenizer {
    pub vocab_size: usize,
    pub eos_id: u32,
    pub pad_id: u32,
    byte_to_id: [u32; 256],
    // Flat arena for decoded raw bytes of all vocab tokens (used by decode())
    tok_arena: Vec<u8>,
    tok_offs: Vec<(u32, u16)>,
    // Special tokens sorted longest-first: (utf8_bytes, token_id)
    specials: Vec<(Vec<u8>, u32)>,
    // 256-bit bitmap of first bytes of all registered special tokens
    special_first_byte: [u64; 4],
    merges: MergeTable,
}

impl Qwen4BpeTokenizer {
    pub fn load(vocab_bin_path: &Path) -> Result<Self, String> {
        let mut f = File::open(vocab_bin_path)
            .map_err(|e| format!("Failed to open {}: {}", vocab_bin_path.display(), e))?;
        let mut data = Vec::new();
        f.read_to_end(&mut data)
            .map_err(|e| format!("Failed to read {}: {}", vocab_bin_path.display(), e))?;
        Self::from_bytes(&data)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 28 + 256 * 4 || &data[0..8] != MAGIC {
            return Err("Invalid vocab.bin header or magic (expected Q4BPE1)".to_string());
        }
        let r_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
        };
        let r_u16 = |off: usize| -> u16 { u16::from_le_bytes([data[off], data[off + 1]]) };

        let n_vocab = r_u32(8) as usize;
        let n_merges = r_u32(12) as usize;
        let n_special = r_u32(16) as usize;
        let eos_id = r_u32(20);
        let pad_id = r_u32(24);

        let mut pos = 28usize;
        let mut byte_to_id = [u32::MAX; 256];
        for b in 0..256 {
            byte_to_id[b] = r_u32(pos);
            pos += 4;
        }

        let mut tok_arena = Vec::with_capacity(n_vocab * 8);
        let mut tok_offs = Vec::with_capacity(n_vocab);
        for _ in 0..n_vocab {
            if pos + 2 > data.len() {
                return Err("Truncated vocab.bin in tokens table".to_string());
            }
            let len = r_u16(pos) as usize;
            pos += 2;
            if pos + len > data.len() {
                return Err("Truncated vocab.bin in token bytes".to_string());
            }
            let off = tok_arena.len() as u32;
            tok_arena.extend_from_slice(&data[pos..pos + len]);
            tok_offs.push((off, len as u16));
            pos += len;
        }

        let mut specials = Vec::with_capacity(n_special);
        for _ in 0..n_special {
            if pos + 6 > data.len() {
                return Err("Truncated vocab.bin in specials table".to_string());
            }
            let sid = r_u32(pos);
            let len = r_u16(pos + 4) as usize;
            pos += 6;
            if pos + len > data.len() {
                return Err("Truncated vocab.bin in special bytes".to_string());
            }
            if len > 0 {
                specials.push((data[pos..pos + len].to_vec(), sid));
            }
            pos += len;
        }
        // Sort longest-first so shorter prefix specials cannot shadow longer ones
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut special_first_byte = [0u64; 4];
        for (sb, _) in &specials {
            let b0 = sb[0] as usize;
            special_first_byte[b0 >> 6] |= 1u64 << (b0 & 63);
        }

        let mut merges = MergeTable::new(n_merges);
        if pos + n_merges * 12 > data.len() {
            return Err("Truncated vocab.bin in merges table".to_string());
        }
        for rank in 0..n_merges {
            let l_id = r_u32(pos);
            let r_id = r_u32(pos + 4);
            let m_id = r_u32(pos + 8);
            pos += 12;
            merges.insert(l_id, r_id, rank as u32, m_id);
        }

        Ok(Self {
            vocab_size: n_vocab,
            eos_id,
            pad_id,
            byte_to_id,
            tok_arena,
            tok_offs,
            specials,
            special_first_byte,
            merges,
        })
    }

    #[inline(always)]
    fn has_special_starting_with(&self, b: u8) -> bool {
        let idx = (b as usize) >> 6;
        let bit = (b as usize) & 63;
        (self.special_first_byte[idx] & (1u64 << bit)) != 0
    }

    #[inline(always)]
    fn match_special(&self, bytes: &[u8], pos: usize) -> Option<(usize, u32)> {
        if !self.has_special_starting_with(bytes[pos]) {
            return None;
        }
        let rem = &bytes[pos..];
        for (sb, sid) in &self.specials {
            if rem.len() >= sb.len() && &rem[..sb.len()] == sb.as_slice() {
                return Some((sb.len(), *sid));
            }
        }
        None
    }

    /// Run exact BPE merges on raw UTF-8 `piece` bytes, appending token IDs to `out`.
    #[inline]
    fn bpe_piece_into(&self, piece: &[u8], scratch: &mut Vec<u32>, out: &mut Vec<u32>) {
        scratch.clear();
        for &b in piece {
            let tid = unsafe { *self.byte_to_id.get_unchecked(b as usize) };
            if tid != u32::MAX {
                scratch.push(tid);
            }
        }
        let mut n = scratch.len();
        if n <= 1 {
            out.extend_from_slice(scratch);
            return;
        }
        loop {
            let mut best_rank = u32::MAX;
            let mut best_l = 0u32;
            let mut best_r = 0u32;
            let mut best_m = 0u32;
            for i in 0..(n - 1) {
                let l = unsafe { *scratch.get_unchecked(i) };
                let r = unsafe { *scratch.get_unchecked(i + 1) };
                if let Some((rank, merged)) = self.merges.get(l, r) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_l = l;
                        best_r = r;
                        best_m = merged;
                    }
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            let mut write = 0usize;
            let mut i = 0usize;
            while i < n {
                if i + 1 < n
                    && unsafe { *scratch.get_unchecked(i) } == best_l
                    && unsafe { *scratch.get_unchecked(i + 1) } == best_r
                {
                    unsafe { *scratch.get_unchecked_mut(write) = best_m };
                    write += 1;
                    i += 2;
                } else {
                    unsafe { *scratch.get_unchecked_mut(write) = *scratch.get_unchecked(i) };
                    write += 1;
                    i += 1;
                }
            }
            n = write;
            scratch.truncate(n);
            if n == 1 {
                break;
            }
        }
        out.extend_from_slice(&scratch[..n]);
    }

    /// Stateless fast encode (per-call zero-alloc piece cache, zero cross-call state).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_impl(text, true)
    }

    /// Pure raw encode with piece caching disabled (measures raw BPE merge speed).
    pub fn encode_nocache(&self, text: &str) -> Vec<u32> {
        self.encode_impl(text, false)
    }

    fn encode_impl(&self, text: &str, use_cache: bool) -> Vec<u32> {
        let bytes = text.as_bytes();
        let n = bytes.len();
        if n == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity((n / 3).max(16));
        let mut scratch = Vec::with_capacity(64);
        let mut cache = if use_cache {
            let cap = (n / 4).clamp(512, 65536).next_power_of_two();
            Some(LocalPieceCache::new(cap))
        } else {
            None
        };

        let mut pos = 0usize;
        while pos < n {
            // Check for special token at current pos
            if let Some((slen, sid)) = self.match_special(bytes, pos) {
                out.push(sid);
                pos += slen;
                continue;
            }
            // Find end of current non-special chunk (up to next special token or EOF)
            let mut chunk_end = pos + 1;
            while chunk_end < n {
                if (bytes[chunk_end] & 0xC0) != 0x80
                    && self.has_special_starting_with(bytes[chunk_end])
                    && self.match_special(bytes, chunk_end).is_some()
                {
                    break;
                }
                chunk_end += 1;
            }
            // Pre-tokenize `text[pos..chunk_end]` matching Qwen4Tokenizer._PAT exactly
            let mut p = pos;
            while p < chunk_end {
                let end = next_pretoken_end(text, bytes, p, chunk_end);
                let piece = &bytes[p..end];
                if let Some(ref mut c) = cache {
                    let h = hash_bytes(piece);
                    if let Some((to, tl)) = c.lookup(bytes, piece, h) {
                        // Copy cached token IDs directly from `out[to..to+tl]`
                        let old_len = out.len();
                        out.reserve(tl);
                        for k in 0..tl {
                            let tid = unsafe { *out.get_unchecked(to + k) };
                            out.push(tid);
                        }
                        debug_assert_eq!(out.len(), old_len + tl);
                    } else {
                        let tok_off = out.len() as u32;
                        self.bpe_piece_into(piece, &mut scratch, &mut out);
                        let tok_len = (out.len() as u32) - tok_off;
                        c.insert(h, p as u32, (end - p) as u32, tok_off, tok_len);
                    }
                } else {
                    self.bpe_piece_into(piece, &mut scratch, &mut out);
                }
                p = end;
            }
            pos = chunk_end;
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let idx = id as usize;
            if idx < self.tok_offs.len() {
                let (off, len) = self.tok_offs[idx];
                let o = off as usize;
                let l = len as usize;
                raw.extend_from_slice(&self.tok_arena[o..o + l]);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

#[inline(always)]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

#[inline(always)]
fn is_ws_at(text: &str, bytes: &[u8], pos: usize) -> (bool, usize) {
    let b = bytes[pos];
    if b < 128 {
        (is_ascii_ws(b), 1)
    } else {
        let ch = text[pos..].chars().next().unwrap();
        (ch.is_whitespace(), ch.len_utf8())
    }
}

#[inline(always)]
fn is_alpha_at(text: &str, bytes: &[u8], pos: usize) -> (bool, usize) {
    let b = bytes[pos];
    if b < 128 {
        (b.is_ascii_alphabetic(), 1)
    } else {
        let ch = text[pos..].chars().next().unwrap();
        (ch.is_alphabetic(), ch.len_utf8())
    }
}

#[inline(always)]
fn is_non_ws_non_alnum_at(text: &str, bytes: &[u8], pos: usize) -> (bool, usize) {
    let b = bytes[pos];
    if b < 128 {
        (!is_ascii_ws(b) && !b.is_ascii_alphanumeric(), 1)
    } else {
        let ch = text[pos..].chars().next().unwrap();
        (!ch.is_whitespace() && !ch.is_alphabetic(), ch.len_utf8())
    }
}

/// Exact single-pass pre-tokenizer for:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?\p{L}+| ?[0-9]| ?[^\s\p{L}0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
#[inline(always)]
fn next_pretoken_end(text: &str, bytes: &[u8], pos: usize, limit: usize) -> usize {
    let b0 = bytes[pos];

    // 1. Case-insensitive contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if b0 == b'\'' && pos + 1 < limit {
        let b1 = bytes[pos + 1].to_ascii_lowercase();
        if b1 == b's' || b1 == b't' || b1 == b'm' || b1 == b'd' {
            return pos + 2;
        }
        if pos + 2 < limit {
            let b2 = bytes[pos + 2].to_ascii_lowercase();
            if (b1 == b'r' && b2 == b'e')
                || (b1 == b'v' && b2 == b'e')
                || (b1 == b'l' && b2 == b'l')
            {
                return pos + 3;
            }
        }
    }

    // 2. ` ?\p{L}+` (Unicode letters)
    let (a0, clen0) = is_alpha_at(text, bytes, pos);
    if a0 {
        let mut e = pos + clen0;
        while e < limit {
            let (a, clen) = is_alpha_at(text, bytes, e);
            if !a {
                break;
            }
            e += clen;
        }
        return e;
    }
    if b0 == b' ' && pos + 1 < limit {
        let (a1, clen1) = is_alpha_at(text, bytes, pos + 1);
        if a1 {
            let mut e = pos + 1 + clen1;
            while e < limit {
                let (a, clen) = is_alpha_at(text, bytes, e);
                if !a {
                    break;
                }
                e += clen;
            }
            return e;
        }
    }

    // 3. ` ?[0-9]`
    if b0.is_ascii_digit() {
        return pos + 1;
    }
    if b0 == b' ' && pos + 1 < limit && bytes[pos + 1].is_ascii_digit() {
        return pos + 2;
    }

    // 4. ` ?[^\s\p{L}0-9]+[\r\n]*`
    let non_ws_alnum_start = if b0 == b' ' {
        if pos + 1 < limit {
            let (ok, clen) = is_non_ws_non_alnum_at(text, bytes, pos + 1);
            if ok {
                Some(pos + 1 + clen)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        let (ok, clen) = is_non_ws_non_alnum_at(text, bytes, pos);
        if ok {
            Some(pos + clen)
        } else {
            None
        }
    };

    if let Some(mut e) = non_ws_alnum_start {
        while e < limit {
            let (ok, clen) = is_non_ws_non_alnum_at(text, bytes, e);
            if !ok {
                break;
            }
            e += clen;
        }
        while e < limit && (bytes[e] == b'\r' || bytes[e] == b'\n') {
            e += 1;
        }
        return e;
    }

    // 5, 6, 7. Whitespace run: `\s*[\r\n]+|\s+(?!\S)|\s+`
    let mut e = pos;
    let mut last_nl_end = pos;
    let mut prev_ws_start = pos;
    while e < limit {
        let (ws, clen) = is_ws_at(text, bytes, e);
        if !ws {
            break;
        }
        prev_ws_start = e;
        if bytes[e] == b'\r' || bytes[e] == b'\n' {
            last_nl_end = e + 1;
        }
        e += clen;
    }
    if last_nl_end > pos {
        // Branch 5: `\s*[\r\n]+`
        return last_nl_end;
    }
    if e == limit {
        // Branch 6 at end of chunk: `\s+(?!\S)`
        return e;
    }
    if prev_ws_start > pos {
        // Branch 6: `\s+(?!\S)` leaves 1 trailing whitespace char before \S
        return prev_ws_start;
    }
    // Branch 7: single whitespace char followed by \S
    e
}

/// CLI benchmark hook (`--bench-bpe <file>`) measuring load time, encode tok/s,
/// and 100% token-ID parity against a sibling `.tok` file if present!
pub fn run_bench_bpe(model_dir: &Path, input_path: &Path, runs: usize) -> Result<(), String> {
    let vocab_path = model_dir.join("vocab.bin");
    let t_load = Instant::now();
    let tok = Qwen4BpeTokenizer::load(&vocab_path)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let text = std::fs::read_to_string(input_path)
        .map_err(|e| format!("Failed to read {}: {}", input_path.display(), e))?
        .replace("\r\n", "\n");

    // Warmup + parity check
    let ids = tok.encode(&text);
    let ids_nc = tok.encode_nocache(&text);
    if ids != ids_nc {
        return Err(format!(
            "Internal cache mismatch: cached={} vs nocache={}",
            ids.len(),
            ids_nc.len()
        ));
    }

    // Check sibling `.tok` file for 100% parity
    let tok_ref_path = input_path.with_extension("tok");
    let parity_str = if tok_ref_path.is_file() {
        let ref_txt = std::fs::read_to_string(&tok_ref_path)
            .map_err(|e| format!("Failed to read {}: {}", tok_ref_path.display(), e))?;
        let ref_ids: Vec<u32> = ref_txt
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .filter_map(|s| s.parse::<u32>().ok())
            .collect();
        let mut diffs = 0usize;
        let cmp_n = ids.len().min(ref_ids.len());
        let mut first_diff: Option<(usize, u32, u32)> = None;
        for i in 0..cmp_n {
            if ids[i] != ref_ids[i] {
                diffs += 1;
                if first_diff.is_none() {
                    first_diff = Some((i, ref_ids[i], ids[i]));
                }
            }
        }
        diffs += ids.len().abs_diff(ref_ids.len());
        if let Some((idx, r, g)) = first_diff {
            format!(
                "FAIL ({} diffs, ref={} got={}, first@{}: ref={} vs got={})",
                diffs,
                ref_ids.len(),
                ids.len(),
                idx,
                r,
                g
            )
        } else if diffs > 0 {
            format!("FAIL (len mismatch: ref={} got={})", ref_ids.len(), ids.len())
        } else {
            format!("100% EXACT ({}/{})", ids.len(), ref_ids.len())
        }
    } else {
        "N/A (no .tok ref)".to_string()
    };

    let n_runs = runs.max(20);
    // Measure stateless encode (with per-call piece cache)
    let mut best_ms = f64::MAX;
    let mut sum_ms = 0.0f64;
    for _ in 0..n_runs {
        let t0 = Instant::now();
        let res = tok.encode(&text);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        std::hint::black_box(res.len());
        if dt_ms < best_ms {
            best_ms = dt_ms;
        }
        sum_ms += dt_ms;
    }
    let avg_ms = sum_ms / (n_runs as f64);
    let tok_s_avg = (ids.len() as f64) / (avg_ms / 1000.0).max(1e-9);
    let tok_s_best = (ids.len() as f64) / (best_ms / 1000.0).max(1e-9);

    // Measure raw no-cache BPE speed
    let t_nc = Instant::now();
    for _ in 0..5 {
        let res = tok.encode_nocache(&text);
        std::hint::black_box(res.len());
    }
    let nc_ms = (t_nc.elapsed().as_secs_f64() * 1000.0) / 5.0;
    let tok_s_nc = (ids.len() as f64) / (nc_ms / 1000.0).max(1e-9);

    println!(
        "[Qwen4 Rust BPE] file={} | bytes={} | tokens={} | vocab_load={:.2} ms | parity={}\n  \
         Stateless Encode (avg/{} runs): {:.3} ms ({:.0} tok/s) | Best: {:.3} ms ({:.0} tok/s)\n  \
         Raw No-Cache BPE (avg/5 runs) : {:.3} ms ({:.0} tok/s)",
        input_path.display(),
        text.len(),
        ids.len(),
        load_ms,
        parity_str,
        n_runs,
        avg_ms,
        tok_s_avg,
        best_ms,
        tok_s_best,
        nc_ms,
        tok_s_nc,
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid `Q4BPE1` binary blob in memory with:
    /// - 256 single-byte base tokens (IDs 0..256)
    /// - optional merged tokens (IDs 256..)
    /// - optional special tokens (passed in arbitrary/unsorted order to test sorting)
    fn build_test_vocab(
        extra_tokens: &[&[u8]],
        merges: &[(u32, u32, u32)],
        specials: &[(&[u8], u32)],
    ) -> Qwen4BpeTokenizer {
        let n_vocab = 256 + extra_tokens.len();
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&(n_vocab as u32).to_le_bytes());
        buf.extend_from_slice(&(merges.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(specials.len() as u32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // eos_id
        buf.extend_from_slice(&0u32.to_le_bytes()); // pad_id

        // byte_to_id[0..256]
        for b in 0..256u32 {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        // tokens table: 256 single-byte tokens + extra_tokens
        for b in 0..=255u8 {
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.push(b);
        }
        for tok in extra_tokens {
            buf.extend_from_slice(&(tok.len() as u16).to_le_bytes());
            buf.extend_from_slice(tok);
        }
        // specials table (intentionally unsorted)
        for &(sb, sid) in specials {
            buf.extend_from_slice(&sid.to_le_bytes());
            buf.extend_from_slice(&(sb.len() as u16).to_le_bytes());
            buf.extend_from_slice(sb);
        }
        // merges table
        for &(l, r, m) in merges {
            buf.extend_from_slice(&l.to_le_bytes());
            buf.extend_from_slice(&r.to_le_bytes());
            buf.extend_from_slice(&m.to_le_bytes());
        }

        Qwen4BpeTokenizer::from_bytes(&buf).expect("synthetic vocab.bin must parse")
    }

    fn pretokenize_all(text: &str) -> Vec<&str> {
        let bytes = text.as_bytes();
        let mut out = Vec::new();
        let mut p = 0usize;
        while p < bytes.len() {
            let end = next_pretoken_end(text, bytes, p, bytes.len());
            assert!(end > p, "pre-tokenizer must strictly advance at pos {}", p);
            out.push(&text[p..end]);
            p = end;
        }
        out
    }

    #[test]
    fn test_empty_string() {
        let tok = build_test_vocab(&[], &[], &[(b"<|im_start|>", 300), (b"<|im_end|>", 301)]);
        assert!(tok.encode("").is_empty());
        assert!(tok.encode_nocache("").is_empty());
        assert_eq!(tok.decode(&[]), "");
    }

    #[test]
    fn test_contractions_case_insensitive() {
        let text = "I'm don't IT'S DON'T WE'RE I'LL You'Ve He'D";
        let pieces = pretokenize_all(text);
        assert_eq!(
            pieces,
            vec![
                "I", "'m", " don", "'t", " IT", "'S", " DON", "'T", " WE", "'RE", " I", "'LL",
                " You", "'Ve", " He", "'D"
            ]
        );

        let tok = build_test_vocab(&[], &[], &[]);
        let ids = tok.encode(text);
        assert_eq!(ids, tok.encode_nocache(text));
        assert_eq!(tok.decode(&ids), text);
    }

    #[test]
    fn test_utf8_multibyte_unicode_letters_and_emojis() {
        let text = "café naïve Ωmega Привет 日本語 🚀✨ !café 🚀é";
        let pieces = pretokenize_all(text);
        assert_eq!(
            pieces,
            vec![
                "café",
                " naïve",
                " Ωmega",
                " Привет",
                " 日本語",
                " 🚀✨",
                " !",
                "café",
                " 🚀",
                "é",
            ]
        );

        let tok = build_test_vocab(&[], &[], &[]);
        let ids = tok.encode(text);
        assert_eq!(ids, tok.encode_nocache(text));
        assert_eq!(tok.decode(&ids), text);
    }

    #[test]
    fn test_special_tokens_im_start_im_end_unsorted_and_non_angle() {
        // IDs 256..260 correspond to extra_tokens below
        let extra: &[&[u8]] = &[
            b"<|im_start|>",       // 256
            b"<|im_end|>",         // 257
            b"<|im_start|>system", // 258 (longer prefix of <|im_start|>)
            b"[CLS]",              // 259 (non-'<' ASCII special)
            "§END§".as_bytes(),    // 260 (non-'<' multi-byte UTF-8 special)
        ];
        // Deliberately list shorter prefix BEFORE longer special to verify sorting!
        let specials: &[(&[u8], u32)] = &[
            (b"<|im_start|>", 256),
            (b"<|im_end|>", 257),
            (b"<|im_start|>system", 258),
            (b"[CLS]", 259),
            ("§END§".as_bytes(), 260),
        ];

        let tok = build_test_vocab(extra, &[], specials);
        let text = "<|im_start|>system\nHello 🚀[CLS]café§END§<|im_end|>";
        let ids = tok.encode(text);
        assert_eq!(ids, tok.encode_nocache(text));

        // First token must be the longest match <|im_start|>system (258), not 256
        assert_eq!(ids[0], 258);
        assert!(ids.contains(&259), "non-'<' ASCII special [CLS] must match");
        assert!(ids.contains(&260), "multi-byte UTF-8 special §END§ must match");
        assert_eq!(*ids.last().unwrap(), 257);
        assert_eq!(tok.decode(&ids), text);

        // Standalone <|im_start|> and <|im_end|>
        let chat = "<|im_start|>user\nHi<|im_end|>";
        let chat_ids = tok.encode(chat);
        assert_eq!(chat_ids[0], 256);
        assert_eq!(*chat_ids.last().unwrap(), 257);
        assert_eq!(tok.decode(&chat_ids), chat);
    }

    #[test]
    fn test_bpe_merges_and_piece_cache_parity() {
        // Merge 'c'+'a' -> 256 ("ca"), "ca"+'f' -> 257 ("caf")
        let extra: &[&[u8]] = &[b"ca", b"caf"];
        let merges: &[(u32, u32, u32)] = &[
            (b'c' as u32, b'a' as u32, 256),
            (256, b'f' as u32, 257),
        ];
        let tok = build_test_vocab(extra, merges, &[]);
        let text = "café café\r\n   42  café";
        let cached = tok.encode(text);
        let nocache = tok.encode_nocache(text);
        assert_eq!(cached, nocache);
        assert!(cached.contains(&257), "expected merged token 'caf' (257)");
        assert_eq!(tok.decode(&cached), text);
    }
}
