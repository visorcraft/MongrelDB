//! Succinct FM-index over a text column — arbitrary substring search in
//! `O(m log σ)` with a representation ~the size of the text.
//!
//! Built from the concatenated documents (each followed by a reserved separator
//! byte, with a unique terminator), via: linear-time SA-IS suffix array → BWT →
//! `C` array → a **wavelet tree** over the BWT for `Occ(c, i) = rank`. Count
//! uses backward search; locate walks `LF` links to sampled suffix-array
//! positions. An agent composes `fm_contains(s) ∩ semsearch(e, k)` then
//! re-ranks.

use crate::rowid::RowId;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::Arc;

const SA_SAMPLE_RATE: usize = 4;
/// Bits per rank block — the within-block scan is `O(BITS/64) = O(1)` words, so
/// `rank` is `O(1)` (was `O(i/64)`). 512 is the standard wavelet-tree block.
const RANK_BLOCK_BITS: usize = 512;
const RANK_BLOCK_WORDS: usize = RANK_BLOCK_BITS / 64;
const MAX_BWT_PREALLOC_BYTES: usize = 16 * 1024 * 1024;

fn serialize_bytes_bulk<S>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.serialize_bytes(bytes)
}

fn deserialize_bytes_bulk<'de, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct Visitor;

    impl<'de> serde::de::Visitor<'de> for Visitor {
        type Value = Vec<u8>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a byte buffer")
        }

        fn visit_borrowed_bytes<E>(self, v: &'de [u8]) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            let mut out = Vec::new();
            out.try_reserve_exact(v.len())
                .map_err(|_| E::custom("FM byte buffer allocation limit exceeded"))?;
            out.extend_from_slice(v);
            Ok(out)
        }

        fn visit_bytes<E>(self, v: &[u8]) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            let mut out = Vec::new();
            out.try_reserve_exact(v.len())
                .map_err(|_| E::custom("FM byte buffer allocation limit exceeded"))?;
            out.extend_from_slice(v);
            Ok(out)
        }

        fn visit_byte_buf<E>(self, v: Vec<u8>) -> Result<Self::Value, E> {
            Ok(v)
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let cap = seq.size_hint().unwrap_or(0).min(MAX_BWT_PREALLOC_BYTES);
            let mut out = Vec::new();
            out.try_reserve_exact(cap)
                .map_err(|_| serde::de::Error::custom("FM byte seq allocation limit exceeded"))?;
            while let Some(b) = seq.next_element()? {
                out.try_reserve(1).map_err(|_| {
                    serde::de::Error::custom("FM byte seq growth allocation limit exceeded")
                })?;
                out.push(b);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_bytes(Visitor)
}

/// Fallibly preallocate an empty `Vec<T>` with exact capacity `len`,
/// converting allocation failure into `ResourceLimitExceeded` instead of aborting.
fn try_alloc_vec<T>(len: usize, resource: &'static str) -> crate::Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| crate::MongrelError::ResourceLimitExceeded {
            resource,
            requested: len.saturating_mul(std::mem::size_of::<T>()),
            limit: FM_MAX_COMBINED_TEXT_LEN,
        })?;
    Ok(v)
}

/// Fallibly allocate a `Vec<T>` filled with `len` copies of `val`.
fn try_alloc_filled<T: Clone>(val: T, len: usize, resource: &'static str) -> crate::Result<Vec<T>> {
    let mut v = try_alloc_vec(len, resource)?;
    v.resize(len, val);
    Ok(v)
}

/// Fallibly clone a slice into a freshly `try_reserve_exact`-backed `Vec<T>`.
fn try_clone_slice<T: Clone>(src: &[T], resource: &'static str) -> crate::Result<Vec<T>> {
    let mut v = try_alloc_vec(src.len(), resource)?;
    v.extend_from_slice(src);
    Ok(v)
}

/// Fallibly clone a slice of FM `(text, RowId)` documents.
fn try_clone_docs(docs: &[(Vec<u8>, RowId)]) -> crate::Result<RecoveredFmDocs> {
    let mut out = try_alloc_vec(docs.len(), "FM document table")?;
    for (text, rid) in docs {
        let copy = try_clone_slice(text, "FM document payload")?;
        out.push((copy, *rid));
    }
    Ok(out)
}

/// Fallibly append `src` documents into `dst` without infallible reallocation.
fn try_extend_docs(dst: &mut RecoveredFmDocs, src: RecoveredFmDocs) -> crate::Result<()> {
    dst.try_reserve(src.len())
        .map_err(|_| crate::MongrelError::ResourceLimitExceeded {
            resource: "FM document table",
            requested: dst
                .len()
                .saturating_add(src.len())
                .saturating_mul(std::mem::size_of::<(Vec<u8>, RowId)>()),
            limit: FM_MAX_COMBINED_TEXT_LEN,
        })?;
    dst.extend(src);
    Ok(())
}

/// Linear-time O(N) suffix array construction via SA-IS (Nong-Zhang-Chan 2009)
/// in pure safe Rust, using fallible `try_reserve_exact` allocations.
///
/// Appends a unique virtual smallest sentinel (`0`, with input bytes shifted to
/// `1..=256`) so the returned suffix ordering matches `text[a..].cmp(&text[b..])`
/// identically for every possible byte slice (including slices containing `0u8`
/// or all 256 byte values).
fn try_sais_bytes(text: &[u8]) -> crate::Result<Vec<u32>> {
    let n = text.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return try_alloc_filled(0u32, 1, "FM SA-IS output");
    }
    if n >= u32::MAX as usize {
        return Err(crate::MongrelError::Full(format!(
            "FM-index segment length {n} exceeds u32 capacity"
        )));
    }
    let mut s = try_alloc_vec(n + 1, "FM SA-IS input")?;
    for &b in text {
        s.push(u32::from(b) + 1);
    }
    s.push(0); // unique smallest virtual sentinel
    let sa = try_sais_rec(&s, 257)?;
    debug_assert_eq!(sa[0] as usize, n);
    try_clone_slice(&sa[1..], "FM SA-IS output")
}

#[cfg(test)]
fn sais_bytes(text: &[u8]) -> Vec<u32> {
    try_sais_bytes(text).expect("SA-IS allocation failed in test")
}

/// Recursive SA-IS over an integer string `s` of length `m >= 1` whose last
/// symbol `s[m - 1] == 0` is strictly smaller than every symbol in `s[..m - 1]`,
/// with all symbols in `0..alphabet_size`.
fn try_sais_rec(s: &[u32], alphabet_size: usize) -> crate::Result<Vec<u32>> {
    const EMPTY: u32 = u32::MAX;
    let m = s.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    if m == 1 {
        return try_alloc_filled(0u32, 1, "FM SA-IS base");
    }
    if m == 2 {
        let mut out = try_alloc_vec(2, "FM SA-IS base")?;
        out.push(1);
        out.push(0);
        return Ok(out);
    }

    // 1. Classify every position as S-type (true) or L-type (false).
    let mut is_s = try_alloc_filled(false, m, "FM SA-IS type array")?;
    is_s[m - 1] = true;
    for i in (0..m - 1).rev() {
        is_s[i] = if s[i] < s[i + 1] {
            true
        } else if s[i] > s[i + 1] {
            false
        } else {
            is_s[i + 1]
        };
    }

    #[inline]
    fn is_lms(is_s: &[bool], i: usize) -> bool {
        i > 0 && is_s[i] && !is_s[i - 1]
    }

    // 2. Bucket sizes.
    let mut counts = try_alloc_filled(0usize, alphabet_size, "FM SA-IS buckets")?;
    for &c in s {
        counts[c as usize] += 1;
    }

    let bucket_heads = |counts: &[usize]| -> crate::Result<Vec<usize>> {
        let mut heads = try_alloc_vec(counts.len(), "FM SA-IS bucket heads")?;
        let mut acc = 0usize;
        for &cnt in counts {
            heads.push(acc);
            acc += cnt;
        }
        Ok(heads)
    };
    let bucket_tails = |counts: &[usize]| -> crate::Result<Vec<usize>> {
        let mut tails = try_alloc_vec(counts.len(), "FM SA-IS bucket tails")?;
        let mut acc = 0usize;
        for &cnt in counts {
            acc += cnt;
            tails.push(acc);
        }
        Ok(tails)
    };

    let induce_sort = |sa: &mut [u32]| -> crate::Result<()> {
        // Left-to-right pass: induce L-type suffixes into bucket heads.
        let mut heads = bucket_heads(&counts)?;
        for i in 0..m {
            let p = sa[i];
            if p != EMPTY && p > 0 {
                let j = (p - 1) as usize;
                if !is_s[j] {
                    let c = s[j] as usize;
                    sa[heads[c]] = j as u32;
                    heads[c] += 1;
                }
            }
        }
        // Right-to-left pass: induce S-type suffixes into bucket tails.
        let mut tails = bucket_tails(&counts)?;
        for i in (0..m).rev() {
            let p = sa[i];
            if p != EMPTY && p > 0 {
                let j = (p - 1) as usize;
                if is_s[j] {
                    let c = s[j] as usize;
                    tails[c] -= 1;
                    sa[tails[c]] = j as u32;
                }
            }
        }
        Ok(())
    };

    // 3. Initial placement of all LMS positions at bucket tails, then induced sort.
    let mut sa = try_alloc_filled(EMPTY, m, "FM SA-IS suffix array")?;
    let mut lms_total = 0usize;
    {
        let mut tails = bucket_tails(&counts)?;
        for (i, &sym) in s.iter().enumerate().skip(1) {
            if is_lms(&is_s, i) {
                lms_total += 1;
                let c = sym as usize;
                tails[c] -= 1;
                sa[tails[c]] = i as u32;
            }
        }
    }
    induce_sort(&mut sa)?;

    // 4. Compact sorted LMS positions and assign lexicographic names to LMS substrings.
    let mut sorted_lms = try_alloc_vec(lms_total, "FM SA-IS sorted LMS")?;
    for &p in &sa {
        let pos = p as usize;
        if is_lms(&is_s, pos) {
            sorted_lms.push(pos);
        }
    }

    let mut names = try_alloc_filled(EMPTY, m, "FM SA-IS LMS names")?;
    let mut cur_name = 0u32;
    let mut prev = sorted_lms[0];
    names[prev] = 0;

    for &pos in &sorted_lms[1..] {
        let mut diff = false;
        let mut d = 0usize;
        loop {
            let p1 = prev + d;
            let p2 = pos + d;
            if s[p1] != s[p2] || is_s[p1] != is_s[p2] {
                diff = true;
                break;
            }
            if d > 0 && (is_lms(&is_s, p1) || is_lms(&is_s, p2)) {
                if is_lms(&is_s, p1) != is_lms(&is_s, p2) {
                    diff = true;
                }
                break;
            }
            d += 1;
        }
        if diff {
            cur_name += 1;
            prev = pos;
        }
        names[pos] = cur_name;
    }

    let lms_count = sorted_lms.len();
    let mut lms_positions = try_alloc_vec(lms_count, "FM SA-IS LMS positions")?;
    let mut s1 = try_alloc_vec(lms_count, "FM SA-IS reduced string")?;
    for (i, &name) in names.iter().enumerate() {
        if name != EMPTY {
            lms_positions.push(i as u32);
            s1.push(name);
        }
    }
    let num_names = cur_name as usize + 1;

    // 5. Solve reduced problem (direct inverse if all names are unique, else recurse).
    let sa1 = if num_names == lms_count {
        let mut inv = try_alloc_filled(0u32, lms_count, "FM SA-IS reduced inverse")?;
        for (i, &name) in s1.iter().enumerate() {
            inv[name as usize] = i as u32;
        }
        inv
    } else {
        try_sais_rec(&s1, num_names)?
    };

    // 6. Final induced sort placing LMS suffixes in exact sorted order.
    sa.fill(EMPTY);
    {
        let mut tails = bucket_tails(&counts)?;
        for &lms_idx in sa1.iter().rev() {
            let pos = lms_positions[lms_idx as usize] as usize;
            let c = s[pos] as usize;
            tails[c] -= 1;
            sa[tails[c]] = pos as u32;
        }
    }
    induce_sort(&mut sa)?;
    Ok(sa)
}

const WT_LEAF: u16 = u16::MAX;
const MAX_WT_NODES: usize = 255;

/// Flat, non-recursive wavelet tree over byte symbols with O(1) blocked `rank`.
///
/// Stored as a flat pre-order arena (`nodes.len() <= 255`, depth `<= 8`) so
/// deserializing untrusted checkpoint bytes performs zero stack recursion.
#[derive(Clone, Serialize, Deserialize)]
struct WaveletTree {
    nodes: Vec<WtNode>,
}

#[derive(Clone, Serialize, Deserialize)]
struct WtNode {
    lo: u16,
    hi: u16,
    len: u32,
    bits: Vec<u64>,
    /// Cumulative one-count at each `RANK_BLOCK_BITS` boundary: `rank1(i)`
    /// = `rank_prefix[i / RANK_BLOCK_BITS]` + popcount of the ≤8 words inside
    /// the block up to `i`. Makes `rank` O(1) instead of O(i/64).
    rank_prefix: Vec<u32>,
    /// Child indices into `WaveletTree::nodes`, or `WT_LEAF` for a leaf.
    left: u16,
    right: u16,
}

impl WtNode {
    fn try_clone(&self) -> crate::Result<Self> {
        Ok(Self {
            lo: self.lo,
            hi: self.hi,
            len: self.len,
            bits: try_clone_slice(&self.bits, "FM wavelet bits")?,
            rank_prefix: try_clone_slice(&self.rank_prefix, "FM wavelet rank_prefix")?,
            left: self.left,
            right: self.right,
        })
    }
}

impl WaveletTree {
    fn try_build(symbols: &[u8]) -> crate::Result<Self> {
        let mut nodes = Vec::new();
        try_build_flat_node(&mut nodes, symbols, 0, 256)?;
        Ok(Self { nodes })
    }

    fn try_clone(&self) -> crate::Result<Self> {
        let mut nodes = try_alloc_vec(self.nodes.len(), "FM wavelet nodes")?;
        for node in &self.nodes {
            nodes.push(node.try_clone()?);
        }
        Ok(Self { nodes })
    }

    #[cfg(test)]
    fn build(symbols: &[u8]) -> Self {
        Self::try_build(symbols).expect("wavelet tree allocation failed in test")
    }

    /// Count of symbol `c` in `[0, i)`.
    fn rank(&self, c: u8, mut i: usize) -> usize {
        if self.nodes.is_empty() {
            return i;
        }
        let sym = u16::from(c);
        let mut idx = 0usize;
        loop {
            let node = &self.nodes[idx];
            let mid = (node.lo + node.hi) / 2;
            let ones = rank1(&node.bits, node.len as usize, &node.rank_prefix, i);
            let next = if sym < mid {
                i = i.saturating_sub(ones);
                node.left
            } else {
                i = ones;
                node.right
            };
            if next == WT_LEAF {
                return i;
            }
            idx = next as usize;
        }
    }

    fn validate(&self, expected_len: usize) -> bool {
        if self.nodes.len() > MAX_WT_NODES {
            return false;
        }
        if self.nodes.is_empty() {
            return expected_len == 0;
        }
        // Wave 2 v4 P0-02: zero-allocation stack-fixed `visited` array.
        let mut visited = [false; MAX_WT_NODES];
        if !validate_flat_wt_node(
            &self.nodes,
            &mut visited[..self.nodes.len()],
            0,
            expected_len,
            0,
            256,
            0,
        ) {
            return false;
        }
        visited[..self.nodes.len()].iter().all(|&v| v)
    }

    /// Sequentially verify that every bit of every wavelet node matches `bwt`
    /// (in addition to `self.validate(bwt.len())` verifying node bounds,
    /// trailing zero bits, and every `rank_prefix` popcount table) with zero
    /// heap allocations (Wave 2 v4 P0-02).
    fn validate_against_bwt(&self, bwt: &[u8]) -> bool {
        if !self.validate(bwt.len()) {
            return false;
        }
        if self.nodes.is_empty() {
            return bwt.is_empty();
        }
        let mut cursors = [0usize; MAX_WT_NODES];
        for &ch in bwt {
            let sym = u16::from(ch);
            let mut idx = 0usize;
            loop {
                let node = &self.nodes[idx];
                let bit_pos = cursors[idx];
                if bit_pos >= node.len as usize {
                    return false;
                }
                cursors[idx] = bit_pos + 1;
                let actual_bit = ((node.bits[bit_pos >> 6] >> (bit_pos & 63)) & 1) != 0;
                let mid = (node.lo + node.hi) / 2;
                let expected_bit = sym >= mid;
                if actual_bit != expected_bit {
                    return false;
                }
                let next = if expected_bit { node.right } else { node.left };
                if next == WT_LEAF {
                    break;
                }
                idx = next as usize;
            }
        }
        cursors[..self.nodes.len()]
            .iter()
            .zip(self.nodes.iter())
            .all(|(&c, node)| c == node.len as usize)
    }
}

fn validate_flat_wt_node(
    nodes: &[WtNode],
    visited: &mut [bool],
    idx: usize,
    expected_len: usize,
    expected_lo: u16,
    expected_hi: u16,
    depth: u8,
) -> bool {
    if depth >= 8 || idx >= nodes.len() || visited[idx] {
        return false;
    }
    visited[idx] = true;
    let node = &nodes[idx];
    if node.lo != expected_lo || node.hi != expected_hi || node.lo + 1 >= node.hi {
        return false;
    }
    if expected_len == 0 || node.len as usize != expected_len {
        return false;
    }
    if node.bits.len() != expected_len.div_ceil(64) {
        return false;
    }
    // Unused trailing bits in the last word must be zero so popcount is exact.
    let rem_bits = expected_len % 64;
    if rem_bits != 0 {
        let mask = !((1u64 << rem_bits) - 1);
        if node.bits.last().is_some_and(|&w| (w & mask) != 0) {
            return false;
        }
    }
    // Wave 2 v4 P0-02: verify `rank_prefix` streaming in O(1) stack space with
    // zero heap allocation (eliminating panicking `build_rank_prefix`).
    let total_blocks = expected_len.div_ceil(RANK_BLOCK_BITS);
    if node.rank_prefix.len() != total_blocks + 1 || node.rank_prefix[0] != 0 {
        return false;
    }
    let mut acc = 0u32;
    let n_words = node.bits.len();
    for b in 0..total_blocks {
        let w_start = b * RANK_BLOCK_WORDS;
        let w_end = (w_start + RANK_BLOCK_WORDS).min(n_words);
        for w in &node.bits[w_start..w_end] {
            acc = match acc.checked_add(w.count_ones()) {
                Some(next) => next,
                None => return false,
            };
        }
        if node.rank_prefix[b + 1] != acc {
            return false;
        }
    }
    let total_ones = acc as usize;
    if total_ones > expected_len {
        return false;
    }
    let left_len = expected_len - total_ones;
    let right_len = total_ones;
    let mid = (node.lo + node.hi) / 2;

    let left_ok = if node.left == WT_LEAF {
        node.lo + 1 == mid || left_len == 0
    } else {
        validate_flat_wt_node(
            nodes,
            visited,
            node.left as usize,
            left_len,
            node.lo,
            mid,
            depth + 1,
        )
    };
    if !left_ok {
        return false;
    }
    if node.right == WT_LEAF {
        mid + 1 == node.hi || right_len == 0
    } else {
        validate_flat_wt_node(
            nodes,
            visited,
            node.right as usize,
            right_len,
            mid,
            node.hi,
            depth + 1,
        )
    }
}

fn try_build_flat_node(
    nodes: &mut Vec<WtNode>,
    symbols: &[u8],
    lo: u16,
    hi: u16,
) -> crate::Result<u16> {
    if lo + 1 == hi || symbols.is_empty() {
        return Ok(WT_LEAF); // single-symbol or empty range
    }
    let mid = (lo + hi) / 2;
    let mut left_count = 0usize;
    for &s in symbols {
        if u16::from(s) < mid {
            left_count += 1;
        }
    }
    let right_count = symbols.len() - left_count;
    let mut bits = try_alloc_filled(0u64, symbols.len().div_ceil(64), "FM wavelet bits")?;
    let mut left_syms = try_alloc_vec(left_count, "FM wavelet left split")?;
    let mut right_syms = try_alloc_vec(right_count, "FM wavelet right split")?;
    for (i, &s) in symbols.iter().enumerate() {
        if u16::from(s) < mid {
            left_syms.push(s);
        } else {
            right_syms.push(s);
            bits[i / 64] |= 1u64 << (i % 64);
        }
    }
    let rank_prefix = try_build_rank_prefix(&bits, symbols.len())?;
    nodes
        .try_reserve(1)
        .map_err(|_| crate::MongrelError::ResourceLimitExceeded {
            resource: "FM wavelet nodes",
            requested: nodes
                .len()
                .saturating_add(1)
                .saturating_mul(std::mem::size_of::<WtNode>()),
            limit: FM_MAX_COMBINED_TEXT_LEN,
        })?;
    let idx = nodes.len() as u16;
    nodes.push(WtNode {
        lo,
        hi,
        len: symbols.len() as u32,
        bits,
        rank_prefix,
        left: WT_LEAF,
        right: WT_LEAF,
    });
    let left = try_build_flat_node(nodes, &left_syms, lo, mid)?;
    let right = try_build_flat_node(nodes, &right_syms, mid, hi)?;
    nodes[idx as usize].left = left;
    nodes[idx as usize].right = right;
    Ok(idx)
}

/// Prefix popcount at every `RANK_BLOCK_BITS` boundary, for O(1) `rank1`.
fn try_build_rank_prefix(bits: &[u64], len: usize) -> crate::Result<Vec<u32>> {
    let n_blocks = len.div_ceil(RANK_BLOCK_BITS) + 1;
    let mut prefix = try_alloc_vec(n_blocks, "FM wavelet rank_prefix")?;
    prefix.push(0);
    let mut acc = 0u32;
    let n_words = bits.len();
    let total_blocks = len.div_ceil(RANK_BLOCK_BITS);
    for b in 0..total_blocks {
        let w_start = b * RANK_BLOCK_WORDS;
        let w_end = (w_start + RANK_BLOCK_WORDS).min(n_words);
        for w in &bits[w_start..w_end] {
            acc += w.count_ones();
        }
        prefix.push(acc);
    }
    Ok(prefix)
}

/// `rank1` in `O(1)`: block prefix + popcount of the ≤`RANK_BLOCK_WORDS` words
/// inside the block up to `i`.
#[inline]
fn rank1(bits: &[u64], len: usize, rank_prefix: &[u32], i: usize) -> usize {
    let i = i.min(len);
    let block = i / RANK_BLOCK_BITS;
    let base = rank_prefix[block] as usize;
    let w_start = block * RANK_BLOCK_WORDS;
    let full = i / 64;
    let mut ones = base;
    for w in &bits[w_start..full.min(w_start + RANK_BLOCK_WORDS)] {
        ones += w.count_ones() as usize;
    }
    if !i.is_multiple_of(64)
        && full < bits.len()
        && (full >= w_start && full < w_start + RANK_BLOCK_WORDS)
    {
        ones += (bits[full] & ((1u64 << (i % 64)) - 1)).count_ones() as usize;
    }
    ones
}

/// The derived (query-ready) FM-index structures. Persisted directly inside
/// `_idx/global.idx` so reopening requires zero suffix-array or wavelet-tree
/// reconstruction on the first query.
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Built {
    doc_start: Vec<u32>,
    doc_rids: Vec<RowId>,
    #[serde(
        serialize_with = "serialize_bytes_bulk",
        deserialize_with = "deserialize_bytes_bulk"
    )]
    bwt: Vec<u8>,
    c: Vec<u32>, // always length 256
    wave: WaveletTree,
    /// Compact sampled SA storing only positions `sa[0], sa[stride], ...`.
    sa_sample: Vec<u32>,
    n: u32,
    /// BWT row where `sa[primary_row] == 0` (enables exact inverse-BWT recovery).
    primary_row: u32,
    term: u8,
    sep: u8,
    sentinels_unique: bool,
}

type RecoveredFmDocs = Vec<(Vec<u8>, RowId)>;

enum FmValidateError {
    Corrupt,
    AllocationLimit {
        resource: &'static str,
        requested: usize,
        limit: usize,
    },
}

impl FmValidateError {
    fn into_mongrel_error(self) -> crate::MongrelError {
        match self {
            Self::Corrupt => crate::MongrelError::InvalidArgument(
                "persisted FM segment failed structural/inverse-LF validation".into(),
            ),
            Self::AllocationLimit {
                resource,
                requested,
                limit,
            } => crate::MongrelError::ResourceLimitExceeded {
                resource,
                requested,
                limit,
            },
        }
    }
}

impl Built {
    fn try_clone(&self) -> crate::Result<Self> {
        Ok(Self {
            doc_start: try_clone_slice(&self.doc_start, "FM built doc_start")?,
            doc_rids: try_clone_slice(&self.doc_rids, "FM built doc_rids")?,
            bwt: try_clone_slice(&self.bwt, "FM built bwt")?,
            c: try_clone_slice(&self.c, "FM built C table")?,
            wave: self.wave.try_clone()?,
            sa_sample: try_clone_slice(&self.sa_sample, "FM built sa_sample")?,
            n: self.n,
            primary_row: self.primary_row,
            term: self.term,
            sep: self.sep,
            sentinels_unique: self.sentinels_unique,
        })
    }

    fn validate(&self) -> bool {
        self.validate_inner(false).is_ok()
    }

    /// Validate structural + full inverse-LF invariants and recover raw
    /// `(doc_bytes, RowId)` documents in ONE linear O(N) pass (Wave 2 P1.6),
    /// with fallible `try_reserve_exact` allocations, zero wavelet-tree
    /// `rank()` calls, and zero doc retention on normal `locate()` reads.
    fn try_validate_and_recover_docs(&self) -> crate::Result<RecoveredFmDocs> {
        self.validate_inner(true)
            .map_err(FmValidateError::into_mongrel_error)?
            .ok_or_else(|| {
                crate::MongrelError::InvalidArgument(
                    "persisted FM segment failed structural/inverse-LF validation".into(),
                )
            })
    }

    #[cfg(test)]
    fn validate_and_recover_docs(&self) -> Option<RecoveredFmDocs> {
        self.try_validate_and_recover_docs().ok()
    }

    fn validate_inner(
        &self,
        recover_docs: bool,
    ) -> std::result::Result<Option<RecoveredFmDocs>, FmValidateError> {
        let profiling = crate::trace::OpenProfile::capturing();
        let t_struct = profiling.then(std::time::Instant::now);
        if !self.sentinels_unique {
            return Err(FmValidateError::Corrupt);
        }
        let n = self.n as usize;
        if !(2..=FM_MAX_COMBINED_TEXT_LEN).contains(&n)
            || self.c.len() != 256
            || self.bwt.len() != n
        {
            return Err(FmValidateError::Corrupt);
        }
        if self.doc_start.is_empty() || self.doc_start.len() != self.doc_rids.len() {
            return Err(FmValidateError::Corrupt);
        }
        if self.doc_start[0] != 0
            || !self.doc_start.windows(2).all(|w| w[0] < w[1])
            || (*self.doc_start.last().unwrap() as usize) >= n - 1
        {
            return Err(FmValidateError::Corrupt);
        }
        if self.sa_sample.len() != n.div_ceil(SA_SAMPLE_RATE) {
            return Err(FmValidateError::Corrupt);
        }
        if self.sa_sample.iter().any(|&pos| (pos as usize) >= n) {
            return Err(FmValidateError::Corrupt);
        }
        if (self.primary_row as usize) >= n {
            return Err(FmValidateError::Corrupt);
        }
        // Recompute exact symbol frequencies and cumulative table `c` from `bwt`.
        let mut freq = [0u32; 256];
        for &b in &self.bwt {
            freq[b as usize] = freq[b as usize]
                .checked_add(1)
                .ok_or(FmValidateError::Corrupt)?;
        }
        let mut acc = 0u32;
        for (s, &count) in freq.iter().enumerate() {
            if self.c[s] != acc {
                return Err(FmValidateError::Corrupt);
            }
            acc = acc.checked_add(count).ok_or(FmValidateError::Corrupt)?;
        }
        if acc as usize != n {
            return Err(FmValidateError::Corrupt);
        }
        if self.sentinels_unique
            && (self.term == self.sep
                || freq[self.term as usize] != 1
                || freq[self.sep as usize] as usize != self.doc_start.len())
        {
            return Err(FmValidateError::Corrupt);
        }
        if !self.wave.validate_against_bwt(&self.bwt) {
            return Err(FmValidateError::Corrupt);
        }
        if let Some(t) = t_struct {
            crate::trace::OpenProfile::record(|p| {
                p.fm_structural_validation_ns = p
                    .fm_structural_validation_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            });
        }
        let t_invlf = profiling.then(std::time::Instant::now);
        // Because `self.wave` is now proven bit-for-bit identical to the
        // wavelet tree of `self.bwt` (with verified `rank_prefix` tables),
        // `c[bwt[r]] + wave.rank(bwt[r], r)` equals the linear-pass LF array.
        let mut lf = Vec::new();
        lf.try_reserve_exact(n)
            .map_err(|_| FmValidateError::AllocationLimit {
                resource: "FM inverse-LF table",
                requested: n.saturating_mul(std::mem::size_of::<u32>()),
                limit: FM_MAX_COMBINED_TEXT_LEN,
            })?;
        let mut next_pos = [0u32; 256];
        next_pos.copy_from_slice(&self.c);
        for &ch in &self.bwt {
            let p = &mut next_pos[ch as usize];
            lf.push(*p);
            *p += 1;
        }
        let visited_bytes = n.div_ceil(8);
        let mut visited = Vec::new();
        visited
            .try_reserve_exact(visited_bytes)
            .map_err(|_| FmValidateError::AllocationLimit {
                resource: "FM inverse-LF visited bitmap",
                requested: visited_bytes,
                limit: FM_MAX_COMBINED_TEXT_LEN,
            })?;
        visited.resize(visited_bytes, 0u8);
        let mut text = if recover_docs {
            let mut buf = Vec::new();
            buf.try_reserve_exact(n)
                .map_err(|_| FmValidateError::AllocationLimit {
                    resource: "FM recovery text buffer",
                    requested: n,
                    limit: FM_MAX_COMBINED_TEXT_LEN,
                })?;
            buf.resize(n, 0u8);
            Some(buf)
        } else {
            None
        };
        // Verify full inverse-LF Hamiltonian cycle, every LF transition bound,
        // every sampled SA position, and exact document sentinel boundaries.
        // When `recover_docs == true`, reconstruct `text` in the same linear pass.
        let mut r = self.primary_row as usize;
        let mut sep_idx = self.doc_start.len();
        let mut expected_sep_pos: Option<usize> = Some(n - 2);
        for pos in (0..n).rev() {
            if r >= n {
                return Err(FmValidateError::Corrupt);
            }
            let byte = &mut visited[r / 8];
            let bit = 1u8 << (r % 8);
            if (*byte & bit) != 0 {
                return Err(FmValidateError::Corrupt);
            }
            *byte |= bit;

            let expected_sa = (pos + 1) % n;
            if r.is_multiple_of(SA_SAMPLE_RATE)
                && self.sa_sample[r / SA_SAMPLE_RATE] as usize != expected_sa
            {
                return Err(FmValidateError::Corrupt);
            }

            let ch = self.bwt[r];
            if self.sentinels_unique {
                if pos == n - 1 {
                    if ch != self.term {
                        return Err(FmValidateError::Corrupt);
                    }
                } else {
                    if ch == self.term {
                        return Err(FmValidateError::Corrupt);
                    }
                    if expected_sep_pos == Some(pos) {
                        if ch != self.sep {
                            return Err(FmValidateError::Corrupt);
                        }
                        sep_idx -= 1;
                        expected_sep_pos = if sep_idx > 0 {
                            Some(self.doc_start[sep_idx] as usize - 1)
                        } else {
                            None
                        };
                    } else if ch == self.sep {
                        return Err(FmValidateError::Corrupt);
                    }
                }
            }
            if let Some(buf) = text.as_mut() {
                buf[pos] = ch;
            }

            let next_r = lf[r] as usize;
            if next_r >= n {
                return Err(FmValidateError::Corrupt);
            }
            r = next_r;
        }
        if r != self.primary_row as usize {
            return Err(FmValidateError::Corrupt);
        }
        if self.sentinels_unique && sep_idx != 0 {
            return Err(FmValidateError::Corrupt);
        }
        if let Some(t) = t_invlf {
            crate::trace::OpenProfile::record(|p| {
                p.fm_inverse_lf_validation_ns = p
                    .fm_inverse_lf_validation_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            });
        }
        drop(visited);
        drop(lf);
        match text {
            Some(buf) => self
                .try_recover_docs_from_text(&buf)
                .map(Some)
                .map_err(|err| match err {
                    crate::MongrelError::ResourceLimitExceeded {
                        resource,
                        requested,
                        limit,
                    } => FmValidateError::AllocationLimit {
                        resource,
                        requested,
                        limit,
                    },
                    _ => FmValidateError::Corrupt,
                }),
            None => Ok(None),
        }
    }

    fn try_recover_docs_from_text(&self, text: &[u8]) -> crate::Result<RecoveredFmDocs> {
        let n = self.n as usize;
        let doc_count = self.doc_rids.len();
        if doc_count > n {
            return Err(crate::MongrelError::InvalidArgument(
                "FM segment doc_count exceeds text length".into(),
            ));
        }
        let mut docs: RecoveredFmDocs = Vec::new();
        docs.try_reserve_exact(doc_count).map_err(|_| {
            crate::MongrelError::ResourceLimitExceeded {
                resource: "FM recovered document table",
                requested: doc_count.saturating_mul(std::mem::size_of::<(Vec<u8>, RowId)>()),
                limit: FM_MAX_COMBINED_TEXT_LEN,
            }
        })?;
        for i in 0..doc_count {
            let start = self.doc_start[i] as usize;
            let end_with_sep = if i + 1 < doc_count {
                self.doc_start[i + 1] as usize
            } else {
                n.saturating_sub(1)
            };
            let end = end_with_sep.saturating_sub(1).max(start).min(n);
            let slice = &text[start..end];
            let mut doc_bytes = Vec::new();
            doc_bytes.try_reserve_exact(slice.len()).map_err(|_| {
                crate::MongrelError::ResourceLimitExceeded {
                    resource: "FM recovered document payload",
                    requested: slice.len(),
                    limit: FM_MAX_COMBINED_TEXT_LEN,
                }
            })?;
            doc_bytes.extend_from_slice(slice);
            docs.push((doc_bytes, self.doc_rids[i]));
        }
        Ok(docs)
    }

    /// Reconstruct `(doc_bytes, RowId)` from an already-validated BWT via a
    /// fallible linear O(N) LF-table pass (`try_reserve_exact` everywhere, zero
    /// per-byte wavelet-tree `rank()` calls).
    fn try_recover_docs(&self) -> crate::Result<RecoveredFmDocs> {
        let n = self.n as usize;
        let doc_count = self.doc_rids.len();
        if doc_count == 0 || n == 0 || self.bwt.len() != n || self.c.len() != 256 {
            return Ok(Vec::new());
        }
        if n > FM_MAX_COMBINED_TEXT_LEN || (self.primary_row as usize) >= n {
            return Err(crate::MongrelError::InvalidArgument(
                "FM segment bounds invalid during document recovery".into(),
            ));
        }
        let mut next_pos = [0u32; 256];
        next_pos.copy_from_slice(&self.c);
        let mut lf = Vec::new();
        lf.try_reserve_exact(n)
            .map_err(|_| crate::MongrelError::ResourceLimitExceeded {
                resource: "FM recovery LF table",
                requested: n.saturating_mul(std::mem::size_of::<u32>()),
                limit: FM_MAX_COMBINED_TEXT_LEN,
            })?;
        for &ch in &self.bwt {
            let p = &mut next_pos[ch as usize];
            lf.push(*p);
            *p += 1;
        }
        let mut text = Vec::new();
        text.try_reserve_exact(n)
            .map_err(|_| crate::MongrelError::ResourceLimitExceeded {
                resource: "FM recovery text buffer",
                requested: n,
                limit: FM_MAX_COMBINED_TEXT_LEN,
            })?;
        text.resize(n, 0u8);
        let mut r = self.primary_row as usize;
        for pos in (0..n).rev() {
            if r >= n {
                return Err(crate::MongrelError::InvalidArgument(
                    "FM inverse-LF pointer out of bounds during recovery".into(),
                ));
            }
            let ch = self.bwt[r];
            text[pos] = ch;
            r = lf[r] as usize;
        }
        drop(lf);
        self.try_recover_docs_from_text(&text)
    }

    fn recover_docs(&self) -> RecoveredFmDocs {
        self.try_recover_docs()
            .unwrap_or_else(|e| panic!("FM document recovery failed: {e}"))
    }
}

/// Serializable query-ready snapshot for one `FmSegment`.
#[derive(Clone, Serialize, Deserialize)]
pub(crate) enum FmSegmentSnapshot {
    /// Query-ready BWT + WaveletTree + sampled SA for segments that have two
    /// unused byte values for unique `sep` and `term` sentinels.
    Built(Built),
    /// Document-only fallback for binary segments using ≥255 distinct byte
    /// values where unique sentinels do not exist.
    DocsOnly { docs: Vec<(Vec<u8>, RowId)> },
}

/// Lightweight per-segment metadata stored in the v8 `FM_MANIFEST` section so
/// `open()` can validate dimensions and construct lazy handles without reading
/// the full BWT/Wavelet/SA payload or running eager inverse-LF validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FmSegmentMeta {
    pub segment_ordinal: u32,
    pub is_built: bool,
    pub doc_count: u64,
    pub n: u32,
    pub primary_row: u32,
    pub term: u8,
    pub sep: u8,
}

impl FmSegmentMeta {
    pub(crate) const ENCODED_LEN: usize = 32;

    pub(crate) fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.segment_ordinal.to_le_bytes());
        out.extend_from_slice(&(u32::from(self.is_built)).to_le_bytes());
        out.extend_from_slice(&self.doc_count.to_le_bytes());
        out.extend_from_slice(&self.n.to_le_bytes());
        out.extend_from_slice(&self.primary_row.to_le_bytes());
        out.push(self.term);
        out.push(self.sep);
        out.extend_from_slice(&[0u8; 6]);
    }

    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::ENCODED_LEN {
            return None;
        }
        let flags = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
        if flags > 1 || bytes[26..32].iter().any(|&b| b != 0) {
            return None;
        }
        let is_built = flags == 1;
        let doc_count = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
        let n = u32::from_le_bytes(bytes[16..20].try_into().ok()?);
        let primary_row = u32::from_le_bytes(bytes[20..24].try_into().ok()?);
        let term = bytes[24];
        let sep = bytes[25];
        if doc_count == 0 {
            return None;
        }
        if is_built {
            if n < 2 || doc_count >= u64::from(n) || primary_row >= n || term == sep {
                return None;
            }
        } else if n != 0 || primary_row != 0 || term != 0 || sep != 0 {
            return None;
        }
        Some(Self {
            segment_ordinal: u32::from_le_bytes(bytes[0..4].try_into().ok()?),
            is_built,
            doc_count,
            n,
            primary_row,
            term,
            sep,
        })
    }
}

impl FmSegmentSnapshot {
    pub(crate) fn meta(&self, segment_ordinal: u32) -> FmSegmentMeta {
        match self {
            Self::Built(b) => FmSegmentMeta {
                segment_ordinal,
                is_built: true,
                doc_count: b.doc_rids.len() as u64,
                n: b.n,
                primary_row: b.primary_row,
                term: b.term,
                sep: b.sep,
            },
            Self::DocsOnly { docs } => FmSegmentMeta {
                segment_ordinal,
                is_built: false,
                doc_count: docs.len() as u64,
                n: 0,
                primary_row: 0,
                term: 0,
                sep: 0,
            },
        }
    }
}

/// Lazy disk-backed frozen FM segment persisted in a v8 checkpoint section.
/// Defers payload read, bounded decode, and full `Built::validate()` (including
/// inverse-LF verification) until first use or explicit `verify_persisted()`.
pub(crate) struct PersistedFmSegment {
    section_file: Arc<crate::global_idx::section::SectionFile>,
    section_desc: crate::global_idx::section::SectionDesc,
    meta: FmSegmentMeta,
    loaded: std::sync::OnceLock<Arc<FmSegment>>,
    init_lock: parking_lot::Mutex<()>,
    #[cfg(test)]
    init_invocations: std::sync::atomic::AtomicUsize,
}

/// Fallible wire-compatible decoder for persisted `FmSegmentSnapshot` payloads
/// encoded by `bincode::serialize` (little-endian fixint, trailing bytes
/// rejected). Every vector allocation checks remaining input bounds FIRST and
/// uses `try_reserve_exact` (`ResourceLimitExceeded`) so persisted FM recovery
/// and checkpoint collapse never abort on OOM (Wave 2 v4 P0-03).
fn decode_fm_segment_snapshot_fallible(bytes: &[u8]) -> crate::Result<FmSegmentSnapshot> {
    struct Cursor<'a> {
        buf: &'a [u8],
    }

    impl<'a> Cursor<'a> {
        fn corrupt() -> crate::MongrelError {
            crate::MongrelError::InvalidArgument(
                "persisted FM segment payload failed bounded decode".into(),
            )
        }

        fn take(&mut self, n: usize) -> crate::Result<&'a [u8]> {
            if self.buf.len() < n {
                return Err(Self::corrupt());
            }
            let (head, tail) = self.buf.split_at(n);
            self.buf = tail;
            Ok(head)
        }

        fn read_u8(&mut self) -> crate::Result<u8> {
            Ok(self.take(1)?[0])
        }

        fn read_bool(&mut self) -> crate::Result<bool> {
            match self.read_u8()? {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(Self::corrupt()),
            }
        }

        fn read_u16(&mut self) -> crate::Result<u16> {
            let b = self.take(2)?;
            Ok(u16::from_le_bytes([b[0], b[1]]))
        }

        fn read_u32(&mut self) -> crate::Result<u32> {
            let b = self.take(4)?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }

        fn read_u64(&mut self) -> crate::Result<u64> {
            let b = self.take(8)?;
            Ok(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        }

        fn read_checked_len(&mut self, min_elem_bytes: usize) -> crate::Result<usize> {
            let raw = self.read_u64()?;
            let len = usize::try_from(raw).map_err(|_| Self::corrupt())?;
            let min_total = len.checked_mul(min_elem_bytes).ok_or_else(Self::corrupt)?;
            if min_total > self.buf.len() {
                return Err(Self::corrupt());
            }
            Ok(len)
        }

        fn read_bytes(&mut self, resource: &'static str) -> crate::Result<Vec<u8>> {
            let len = self.read_checked_len(1)?;
            let slice = self.take(len)?;
            try_clone_slice(slice, resource)
        }

        fn read_u32_vec(&mut self, resource: &'static str) -> crate::Result<Vec<u32>> {
            let len = self.read_checked_len(4)?;
            let slice = self.take(len * 4)?;
            let mut out = try_alloc_vec(len, resource)?;
            for &chunk in slice.as_chunks::<4>().0 {
                out.push(u32::from_le_bytes(chunk));
            }
            Ok(out)
        }

        fn read_u64_vec(&mut self, resource: &'static str) -> crate::Result<Vec<u64>> {
            let len = self.read_checked_len(8)?;
            let slice = self.take(len * 8)?;
            let mut out = try_alloc_vec(len, resource)?;
            for &chunk in slice.as_chunks::<8>().0 {
                out.push(u64::from_le_bytes(chunk));
            }
            Ok(out)
        }

        fn read_row_id_vec(&mut self, resource: &'static str) -> crate::Result<Vec<RowId>> {
            let len = self.read_checked_len(8)?;
            let slice = self.take(len * 8)?;
            let mut out = try_alloc_vec(len, resource)?;
            for &chunk in slice.as_chunks::<8>().0 {
                out.push(RowId(u64::from_le_bytes(chunk)));
            }
            Ok(out)
        }
    }

    let mut c = Cursor { buf: bytes };
    let variant = c.read_u32()?;
    let snap = match variant {
        0 => {
            let doc_start = c.read_u32_vec("FM persisted doc_start")?;
            let doc_rids = c.read_row_id_vec("FM persisted doc_rids")?;
            let bwt = c.read_bytes("FM persisted bwt")?;
            let c_table = c.read_u32_vec("FM persisted C table")?;
            // WaveletTree { nodes: Vec<WtNode> }
            let node_count = c.read_checked_len(28)?;
            if node_count > MAX_WT_NODES {
                return Err(Cursor::corrupt());
            }
            let mut nodes = try_alloc_vec(node_count, "FM persisted wavelet nodes")?;
            for _ in 0..node_count {
                let lo = c.read_u16()?;
                let hi = c.read_u16()?;
                let len = c.read_u32()?;
                let bits = c.read_u64_vec("FM persisted wavelet bits")?;
                let rank_prefix = c.read_u32_vec("FM persisted wavelet rank_prefix")?;
                let left = c.read_u16()?;
                let right = c.read_u16()?;
                nodes.push(WtNode {
                    lo,
                    hi,
                    len,
                    bits,
                    rank_prefix,
                    left,
                    right,
                });
            }
            let sa_sample = c.read_u32_vec("FM persisted sa_sample")?;
            let n = c.read_u32()?;
            let primary_row = c.read_u32()?;
            let term = c.read_u8()?;
            let sep = c.read_u8()?;
            let sentinels_unique = c.read_bool()?;
            FmSegmentSnapshot::Built(Built {
                doc_start,
                doc_rids,
                bwt,
                c: c_table,
                wave: WaveletTree { nodes },
                sa_sample,
                n,
                primary_row,
                term,
                sep,
                sentinels_unique,
            })
        }
        1 => {
            // Each `(Vec<u8>, RowId)` occupies at least 8 (len) + 8 (RowId) = 16 bytes.
            let doc_count = c.read_checked_len(16)?;
            let mut docs = try_alloc_vec(doc_count, "FM persisted DocsOnly table")?;
            for _ in 0..doc_count {
                let text = c.read_bytes("FM persisted DocsOnly payload")?;
                let rid = RowId(c.read_u64()?);
                docs.push((text, rid));
            }
            FmSegmentSnapshot::DocsOnly { docs }
        }
        _ => return Err(Cursor::corrupt()),
    };
    if !c.buf.is_empty() {
        return Err(Cursor::corrupt());
    }
    Ok(snap)
}

impl PersistedFmSegment {
    pub(crate) fn new(
        section_file: Arc<crate::global_idx::section::SectionFile>,
        section_desc: crate::global_idx::section::SectionDesc,
        meta: FmSegmentMeta,
    ) -> Self {
        Self {
            section_file,
            section_desc,
            meta,
            loaded: std::sync::OnceLock::new(),
            init_lock: parking_lot::Mutex::new(()),
            #[cfg(test)]
            init_invocations: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub(crate) fn doc_count(&self) -> usize {
        self.meta.doc_count as usize
    }

    #[cfg(test)]
    pub(crate) fn init_invocations(&self) -> usize {
        self.init_invocations
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    fn load(&self) -> crate::Result<Arc<FmSegment>> {
        if let Some(seg) = self.loaded.get() {
            return Ok(Arc::clone(seg));
        }
        // Serialize first-time read, decode, and full inverse-LF validation so
        // concurrent cold queries validate and allocate each segment at most once.
        let _init_guard = self.init_lock.lock();
        if let Some(seg) = self.loaded.get() {
            return Ok(Arc::clone(seg));
        }
        #[cfg(test)]
        self.init_invocations
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let arc = self.decode_segment()?;
        let _ = self.loaded.set(Arc::clone(&arc));
        Ok(arc)
    }

    /// Decode and verify a persisted segment into its snapshot without cloning
    /// or publishing into `loaded` (used for checkpoint rewrites). Uses the
    /// fallible wire decoder (`try_reserve_exact` everywhere, Wave 2 v4 P0-03).
    fn decode_verified_snapshot(&self) -> crate::Result<FmSegmentSnapshot> {
        let raw = self.section_file.read_section(&self.section_desc)?;
        let snap = decode_fm_segment_snapshot_fallible(&raw)?;
        let actual_meta = snap.meta(self.meta.segment_ordinal);
        if actual_meta != self.meta {
            return Err(crate::MongrelError::InvalidArgument(
                "persisted FM segment payload metadata disagrees with manifest".into(),
            ));
        }
        match &snap {
            FmSegmentSnapshot::Built(built) => {
                if !built.sentinels_unique {
                    return Err(crate::MongrelError::InvalidArgument(
                        "persisted FM segment failed structural/inverse-LF validation".into(),
                    ));
                }
                built
                    .validate_inner(false)
                    .map_err(FmValidateError::into_mongrel_error)?;
            }
            FmSegmentSnapshot::DocsOnly { docs } => {
                if docs.is_empty()
                    || docs.iter().any(|(_, rid)| rid.0 >= u64::MAX - 1)
                    || has_two_unused_bytes(docs)
                {
                    return Err(crate::MongrelError::InvalidArgument(
                        "persisted FM segment failed structural/inverse-LF validation".into(),
                    ));
                }
            }
        }
        Ok(snap)
    }

    /// Decode for a checkpoint rewrite or lazy load. Does not publish into
    /// `loaded`, so a pinned reader of this same segment still pays lazy validation.
    fn decode_segment(&self) -> crate::Result<Arc<FmSegment>> {
        let snap = self.decode_verified_snapshot()?;
        let seg = match snap {
            FmSegmentSnapshot::Built(built) => {
                let approx_text_bytes = built.n.saturating_sub(1) as usize;
                FmSegment {
                    docs: None,
                    approx_text_bytes,
                    built: parking_lot::Mutex::new(Some(built)),
                }
            }
            FmSegmentSnapshot::DocsOnly { docs } => FmSegment::from_docs(docs),
        };
        Ok(Arc::new(seg))
    }

    /// Read, verify on-disk section integrity, and recover raw documents in a
    /// single linear inverse-LF pass (Wave 2 P1.6) without caching raw docs or
    /// warming `loaded`. Always reads and validates the persisted section from
    /// disk even if `loaded` was previously warmed by `locate()` (Wave 2 P1-05),
    /// using fallible `try_reserve_exact` decoding throughout (Wave 2 v4 P0-03).
    fn decode_and_recover_docs(&self) -> crate::Result<Vec<(Vec<u8>, RowId)>> {
        let raw = self.section_file.read_section(&self.section_desc)?;
        let snap = decode_fm_segment_snapshot_fallible(&raw)?;
        let actual_meta = snap.meta(self.meta.segment_ordinal);
        if actual_meta != self.meta {
            return Err(crate::MongrelError::InvalidArgument(
                "persisted FM segment payload metadata disagrees with manifest".into(),
            ));
        }
        match snap {
            FmSegmentSnapshot::Built(built) => built.try_validate_and_recover_docs(),
            FmSegmentSnapshot::DocsOnly { docs } => {
                if docs.is_empty()
                    || docs.iter().any(|(_, rid)| rid.0 >= u64::MAX - 1)
                    || has_two_unused_bytes(&docs)
                {
                    return Err(crate::MongrelError::InvalidArgument(
                        "persisted FM segment failed structural/inverse-LF validation".into(),
                    ));
                }
                Ok(docs)
            }
        }
    }
}

/// Maximum combined input bytes merged in a single foreground FM delta
/// consolidation under the writer lock.
const MAX_FOREGROUND_DELTA_MERGE_BYTES: usize = 1024 * 1024;
/// Geometric size-tier ratio for owned delta suffix merging: an older owned
/// delta is absorbed into the newer suffix only when its byte size is at most
/// `DELTA_TIER_MERGE_RATIO * suffix_bytes`. This bounds cumulative copy
/// amplification to `O(N log N)` across repeated tiny seals even when all
/// `MAX_READ_GENERATION_LAYERS` persisted base slots are occupied.
const DELTA_TIER_MERGE_RATIO: usize = 2;
/// Minimum owned deltas before foreground consolidation runs when persisted
/// base segments already fill `MAX_READ_GENERATION_LAYERS`.
const MIN_OWNED_DELTAS_WITH_PERSISTED: usize = 4;
/// Strict upper bound on combined FM segment text length matching
/// `sais_bytes`'s `n < u32::MAX as usize` invariant.
const FM_MAX_COMBINED_TEXT_LEN: usize = (u32::MAX as usize) - 1;

/// Select a contiguous `[start, end)` range inside the owned-delta slice
/// (`sizes = frozen[delta_start..]`) to merge in the foreground, or `None` if
/// no bounded merge is eligible.
///
/// Foreground `seal()` NEVER merges beyond `MAX_FOREGROUND_DELTA_MERGE_BYTES`:
/// small deltas geometrically tier in `O(N log N)` cumulative copies, while
/// oversized (`> 1 MiB`) deltas remain independent immutable `Arc`-shared
/// layers until off-hot-path consolidation (checkpoint / background compaction).
fn select_owned_delta_merge_range(sizes: &[usize], delta_start: usize) -> Option<(usize, usize)> {
    let owned_count = sizes.len();
    let owned_budget = crate::MAX_READ_GENERATION_LAYERS
        .saturating_sub(delta_start)
        .max(MIN_OWNED_DELTAS_WITH_PERSISTED);
    if owned_count < owned_budget {
        return None;
    }
    let end = owned_count;
    let mut start = end - 1;
    let mut suffix_bytes = sizes[start];
    if suffix_bytes > MAX_FOREGROUND_DELTA_MERGE_BYTES {
        return None;
    }
    while start > 0 {
        let prev = sizes[start - 1];
        let next_total = suffix_bytes.saturating_add(prev);
        if next_total > MAX_FOREGROUND_DELTA_MERGE_BYTES {
            break;
        }
        if prev > suffix_bytes.max(1).saturating_mul(DELTA_TIER_MERGE_RATIO) {
            break;
        }
        start -= 1;
        suffix_bytes = next_total;
    }
    (end - start >= 2).then_some((start, end))
}

/// Checked aggregate text length guard enforcing a strict maximum combined
/// length (`n <= max_combined_text_len`, where `FM_MAX_COMBINED_TEXT_LEN =
/// u32::MAX - 1` matches `sais_bytes`'s `n < u32::MAX` invariant) without
/// allocating the concatenated buffer.
fn checked_fm_combined_text_len_for_doc_lens_with_limit(
    doc_lens: impl IntoIterator<Item = usize>,
    max_combined_text_len: usize,
) -> crate::Result<usize> {
    let mut total: usize = 1; // terminator byte
    for doc_len in doc_lens {
        let doc_bytes = doc_len.checked_add(1).ok_or_else(|| {
            crate::MongrelError::Full("FM segment combined text length exceeds u32::MAX - 1".into())
        })?;
        total = total.checked_add(doc_bytes).ok_or_else(|| {
            crate::MongrelError::Full("FM segment combined text length exceeds u32::MAX - 1".into())
        })?;
        if total > max_combined_text_len {
            return Err(crate::MongrelError::Full(
                "FM segment combined text length exceeds u32::MAX - 1".into(),
            ));
        }
    }
    Ok(total)
}

/// Checked aggregate text length guard enforcing `sais_bytes`'s strict
/// `n < u32::MAX` invariant from document lengths without requiring allocation.
fn checked_fm_combined_text_len_for_doc_lens(
    doc_lens: impl IntoIterator<Item = usize>,
) -> crate::Result<usize> {
    checked_fm_combined_text_len_for_doc_lens_with_limit(doc_lens, FM_MAX_COMBINED_TEXT_LEN)
}

/// True when appending a document of length `next_doc_len` to an active
/// segment holding `current_approx_text_bytes` would exceed `max_combined_len`.
fn fm_active_would_overflow(
    current_approx_text_bytes: usize,
    next_doc_len: usize,
    max_combined_len: usize,
) -> bool {
    let Some(doc_bytes) = next_doc_len.checked_add(1) else {
        return true;
    };
    let Some(total) = 1usize
        .checked_add(current_approx_text_bytes)
        .and_then(|v| v.checked_add(doc_bytes))
    else {
        return true;
    };
    total > max_combined_len
}

/// Checked aggregate text length guard before constructing a combined
/// `FmSegment`, preventing `sais_bytes` from reaching `u32::MAX`.
fn checked_fm_combined_text_len(docs: &[(Vec<u8>, RowId)]) -> crate::Result<usize> {
    checked_fm_combined_text_len_for_doc_lens(docs.iter().map(|(text, _)| text.len()))
}

/// Pre-decode aggregate text-byte estimator for a persisted FM segment.
///
/// - For `Built` segments, `meta.n` is `1 + sum(doc.len() + 1)`, so `n - 1` is exact.
/// - For `DocsOnly` segments, bincode serializes `DocsOnly { docs: Vec<(Vec<u8>, RowId)> }`
///   as `4 (variant) + 8 (vec len) + sum(8 + doc.len() + 8)`, so
///   `decoded_length - (12 + 15 * doc_count) == sum(doc.len() + 1)`.
fn persisted_segment_estimated_text_bytes(meta: &FmSegmentMeta, decoded_length: u64) -> usize {
    if meta.is_built {
        meta.n.saturating_sub(1) as usize
    } else {
        let overhead = 12u64.saturating_add(15u64.saturating_mul(meta.doc_count));
        decoded_length.saturating_sub(overhead).max(meta.doc_count) as usize
    }
}

/// Checked aggregate text length guard over pre-computed segment byte
/// contributions (`sum(doc.len() + 1)` per segment), rejecting `>= u32::MAX`
/// before decoding persisted payloads.
fn checked_fm_estimated_segments_len(
    segment_text_bytes: impl IntoIterator<Item = usize>,
) -> crate::Result<usize> {
    let mut total: usize = 1; // terminator byte
    for seg_bytes in segment_text_bytes {
        total = total.checked_add(seg_bytes).ok_or_else(|| {
            crate::MongrelError::Full("FM segment combined text length exceeds u32::MAX - 1".into())
        })?;
        if total > FM_MAX_COMBINED_TEXT_LEN {
            return Err(crate::MongrelError::Full(
                "FM segment combined text length exceeds u32::MAX - 1".into(),
            ));
        }
    }
    Ok(total)
}

#[derive(Clone)]
pub(crate) enum FrozenFmSegment {
    Owned(Arc<FmSegment>),
    Persisted(Arc<PersistedFmSegment>),
}

impl FrozenFmSegment {
    pub(crate) fn is_persisted(&self) -> bool {
        matches!(self, Self::Persisted(_))
    }

    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Owned(a), Self::Owned(b)) => Arc::ptr_eq(a, b),
            (Self::Persisted(a), Self::Persisted(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    fn doc_count(&self) -> usize {
        match self {
            Self::Owned(seg) => seg.doc_count(),
            Self::Persisted(p) => p.doc_count(),
        }
    }

    fn approx_text_bytes(&self) -> usize {
        match self {
            Self::Owned(seg) => seg.approx_text_bytes(),
            Self::Persisted(p) => {
                persisted_segment_estimated_text_bytes(&p.meta, p.section_desc.decoded_length)
            }
        }
    }

    fn try_locate(&self, pattern: &[u8]) -> crate::Result<Vec<RowId>> {
        match self {
            Self::Owned(seg) => seg.try_locate(pattern),
            Self::Persisted(p) => p.load()?.try_locate(pattern),
        }
    }

    fn try_docs(&self) -> crate::Result<Vec<(Vec<u8>, RowId)>> {
        match self {
            Self::Owned(seg) => seg.try_docs(),
            Self::Persisted(p) => p.decode_and_recover_docs(),
        }
    }

    pub(crate) fn try_to_snapshot(&self) -> crate::Result<Option<FmSegmentSnapshot>> {
        match self {
            Self::Owned(seg) => seg.try_to_snapshot(),
            Self::Persisted(p) => p.decode_verified_snapshot().map(Some),
        }
    }

    fn flush_build(&self) {
        if let Self::Owned(seg) = self {
            seg.flush_build();
        }
    }
}

fn has_two_unused_bytes(docs: &[(Vec<u8>, RowId)]) -> bool {
    let mut used = [false; 256];
    let mut distinct = 0usize;
    for (text, _) in docs {
        for &b in text {
            if !used[b as usize] {
                used[b as usize] = true;
                distinct += 1;
                if distinct >= 255 {
                    return false;
                }
            }
        }
    }
    true
}

/// Query-ready checkpoint snapshot for an [`FmIndex`], persisted in `_idx/global.idx`.
#[derive(Clone, Serialize, Deserialize)]
pub struct FmIndexSnapshot {
    segments: Vec<FmSegmentSnapshot>,
}

pub(crate) struct FmSegment {
    /// Original documents when populated in memory (active writes or binary
    /// fallback). `None` on frozen segments loaded from a query-ready
    /// checkpoint; `docs()` recovers them on demand via inverse BWT.
    docs: Option<Vec<(Vec<u8>, RowId)>>,
    /// Approximate concatenated text bytes (`sum(doc.len() + 1)`), maintained
    /// in O(1) so foreground delta tiering can enforce byte budgets without
    /// scanning documents or decoding BWTs.
    approx_text_bytes: usize,
    /// `None` (dirty) when inserts have landed since the last build; rebuilt
    /// lazily by [`Self::ensure_built`]. Uses `Mutex` so `FmIndex` is `Sync`.
    built: parking_lot::Mutex<Option<Built>>,
}

impl Clone for FmSegment {
    fn clone(&self) -> Self {
        Self {
            docs: self.docs.clone(),
            approx_text_bytes: self.approx_text_bytes,
            built: parking_lot::Mutex::new(self.built.lock().clone()),
        }
    }
}

impl FmSegment {
    pub fn new() -> Self {
        Self {
            docs: Some(Vec::new()),
            approx_text_bytes: 0,
            built: parking_lot::Mutex::new(None),
        }
    }

    fn from_snapshot(snap: FmSegmentSnapshot) -> Option<Self> {
        match snap {
            FmSegmentSnapshot::Built(built) => {
                if !built.sentinels_unique || !built.validate() {
                    return None;
                }
                let approx_text_bytes = built.n.saturating_sub(1) as usize;
                Some(Self {
                    docs: None,
                    approx_text_bytes,
                    built: parking_lot::Mutex::new(Some(built)),
                })
            }
            FmSegmentSnapshot::DocsOnly { docs } => {
                if docs.is_empty()
                    || docs.iter().any(|(_, rid)| rid.0 >= u64::MAX - 1)
                    || has_two_unused_bytes(&docs)
                {
                    return None;
                }
                Some(Self::from_docs(docs))
            }
        }
    }

    /// Insert a document. **Does not rebuild** — the index is marked dirty and
    /// rebuilt once on the next query, so a batch of inserts pays a single
    /// linear-time SA-IS build instead of one per row.
    pub fn insert(&mut self, text: Vec<u8>, row_id: RowId) {
        if self.docs.is_none() {
            let recovered = self
                .built
                .lock()
                .as_ref()
                .map(Built::recover_docs)
                .unwrap_or_default();
            self.docs = Some(recovered);
        }
        self.approx_text_bytes = self
            .approx_text_bytes
            .saturating_add(text.len().saturating_add(1));
        self.docs
            .as_mut()
            .expect("docs present")
            .push((text, row_id));
        *self.built.lock() = None;
    }

    pub fn doc_count(&self) -> usize {
        if let Some(docs) = &self.docs {
            docs.len()
        } else {
            self.built
                .lock()
                .as_ref()
                .map_or(0, |built| built.doc_rids.len())
        }
    }

    fn approx_text_bytes(&self) -> usize {
        self.approx_text_bytes
    }

    /// Fallibly snapshot the source `(text, row_id)` documents, recovering
    /// them from the BWT with fallible `try_reserve_exact` allocations if this
    /// segment was loaded query-ready from a checkpoint.
    pub(crate) fn try_docs(&self) -> crate::Result<Vec<(Vec<u8>, RowId)>> {
        if let Some(docs) = &self.docs {
            return try_clone_docs(docs);
        }
        match self.built.lock().as_ref() {
            Some(built) => built.try_recover_docs(),
            None => Ok(Vec::new()),
        }
    }

    /// Snapshot the source `(text, row_id)` documents (recovering them from
    /// the BWT if this segment was loaded query-ready from a checkpoint).
    pub fn docs(&self) -> Vec<(Vec<u8>, RowId)> {
        self.try_docs()
            .unwrap_or_else(|e| panic!("FM document recovery failed: {e}"))
    }

    /// Rebuild from a document list. The build is deferred to the first query.
    pub fn from_docs(docs: Vec<(Vec<u8>, RowId)>) -> Self {
        let approx_text_bytes = docs.iter().fold(0usize, |acc, (t, _)| {
            acc.saturating_add(t.len().saturating_add(1))
        });
        Self {
            docs: Some(docs),
            approx_text_bytes,
            built: parking_lot::Mutex::new(None),
        }
    }

    pub(crate) fn try_to_snapshot(&self) -> crate::Result<Option<FmSegmentSnapshot>> {
        if self.doc_count() == 0 {
            return Ok(None);
        }
        if let Some(docs) = &self.docs {
            checked_fm_combined_text_len(docs)?;
            if !has_two_unused_bytes(docs) {
                return Ok(Some(FmSegmentSnapshot::DocsOnly {
                    docs: try_clone_docs(docs)?,
                }));
            }
        }
        self.try_ensure_built()?;
        let built_guard = self.built.lock();
        let Some(built) = built_guard.as_ref() else {
            return Ok(None);
        };
        if built.sentinels_unique {
            Ok(Some(FmSegmentSnapshot::Built(built.try_clone()?)))
        } else {
            drop(built_guard);
            Ok(Some(FmSegmentSnapshot::DocsOnly {
                docs: self.try_docs()?,
            }))
        }
    }

    /// Rebuild the derived structures now if inserts have dirtied the index,
    /// failing closed with `MongrelError::Full` instead of panicking in
    /// `sais_bytes` if the concatenated segment exceeds `FM_MAX_COMBINED_TEXT_LEN`.
    fn try_ensure_built(&self) -> crate::Result<()> {
        if self.built.lock().is_some() {
            return Ok(());
        }
        let b = self.try_build_inner_with_limit(FM_MAX_COMBINED_TEXT_LEN)?;
        *self.built.lock() = Some(b);
        Ok(())
    }

    /// Rebuild the derived structures now if inserts have dirtied the index.
    fn ensure_built(&self) {
        self.try_ensure_built()
            .unwrap_or_else(|e| panic!("FM segment build failed: {e}"));
    }

    /// Force a rebuild now (e.g. before serializing). No-op when already built.
    pub fn flush_build(&self) {
        self.ensure_built();
    }

    fn try_build_inner_with_limit(&self, max_combined_text_len: usize) -> crate::Result<Built> {
        crate::trace::OpenProfile::record(|p| {
            p.fm_build_inner_calls = p.fm_build_inner_calls.saturating_add(1);
        });
        let docs = self
            .docs
            .as_deref()
            .expect("dirty FmSegment must retain source docs");
        let total_bytes = checked_fm_combined_text_len_for_doc_lens_with_limit(
            docs.iter().map(|(t, _)| t.len()),
            max_combined_text_len,
        )?;
        // Reserve two byte values not present in any document as separator and
        // terminator (terminator must be < separator and < all real symbols
        // whenever possible).
        let mut used = [false; 256];
        for (t, _) in docs {
            for &b in t {
                used[b as usize] = true;
            }
        }
        let mut reserved = (0u16..256).filter(|&b| !used[b as usize]);
        let opt_term = reserved.next();
        let opt_sep = reserved.next();
        let sentinels_unique = opt_term.is_some() && opt_sep.is_some();
        let term = opt_term.unwrap_or(0) as u8;
        let sep = opt_sep.unwrap_or(1) as u8;

        let mut text = try_alloc_vec(total_bytes, "FM build text")?;
        let mut doc_start = try_alloc_vec(docs.len(), "FM build doc_start")?;
        let mut doc_rids = try_alloc_vec(docs.len(), "FM build doc_rids")?;
        for (t, rid) in docs {
            doc_start.push(text.len() as u32);
            doc_rids.push(*rid);
            text.extend_from_slice(t);
            text.push(sep);
        }
        text.push(term);
        let n = text.len();

        // Linear-time O(N) SA-IS suffix array.
        let sa = try_sais_bytes(&text)?;

        // BWT: char preceding each suffix; terminator position → terminator.
        let mut bwt = try_alloc_vec(n, "FM build bwt")?;
        let mut primary_row = 0u32;
        for (row, &suff_u32) in sa.iter().enumerate() {
            let suff = suff_u32 as usize;
            if suff == 0 {
                primary_row = row as u32;
                bwt.push(term);
            } else {
                bwt.push(text[suff - 1]);
            }
        }

        // C[c] = number of symbols strictly less than c in text.
        let mut freq = [0u32; 256];
        for &b in &text {
            freq[b as usize] += 1;
        }
        let mut c = try_alloc_filled(0u32, 256, "FM build C table")?;
        let mut acc = 0u32;
        for (slot, &count) in c.iter_mut().zip(freq.iter()) {
            *slot = acc;
            acc += count;
        }

        // Wavelet tree over BWT, and compact sampled SA at stride SA_SAMPLE_RATE.
        let wave = WaveletTree::try_build(&bwt)?;
        let mut sa_sample = try_alloc_vec(n.div_ceil(SA_SAMPLE_RATE), "FM build sa_sample")?;
        for i in (0..n).step_by(SA_SAMPLE_RATE) {
            sa_sample.push(sa[i]);
        }

        Ok(Built {
            doc_start,
            doc_rids,
            bwt,
            c,
            wave,
            sa_sample,
            n: n as u32,
            primary_row,
            term,
            sep,
            sentinels_unique,
        })
    }

    /// Backward search on an already-locked `Built` structure; returns `(lo, hi)`.
    fn backward_built(b: &Built, pattern: &[u8]) -> (usize, usize) {
        let mut lo = 0usize;
        let mut hi = b.n as usize;
        for &c in pattern.iter().rev() {
            let occ_lo = b.wave.rank(c, lo);
            let occ_hi = b.wave.rank(c, hi);
            let base = b.c[c as usize] as usize;
            lo = base + occ_lo;
            hi = base + occ_hi;
            if lo >= hi {
                return (lo, lo);
            }
        }
        (lo, hi)
    }

    fn locate_range_built(b: &Built, lo: usize, hi: usize) -> Vec<RowId> {
        let mut hits: HashSet<u64> = HashSet::new();
        let mut out = Vec::new();
        for row in lo..hi {
            let tpos = Self::locate_row(b, row) as u32;
            // Map text position → document.
            let d = match b.doc_start.partition_point(|&o| o <= tpos) {
                0 => 0,
                k => k - 1,
            };
            if let Some(&rid) = b.doc_rids.get(d) {
                if hits.insert(rid.0) {
                    out.push(rid);
                }
            }
        }
        out
    }

    /// Walk sampled `LF` links from `row` to a sampled suffix-array position.
    fn locate_row(b: &Built, row: usize) -> usize {
        let n = b.n as usize;
        let mut r = row;
        let mut steps = 0usize;
        loop {
            if r >= n {
                return n;
            }
            if r.is_multiple_of(SA_SAMPLE_RATE) {
                if let Some(&pos) = b.sa_sample.get(r / SA_SAMPLE_RATE) {
                    return (pos as usize + steps) % n;
                }
            }
            let c = b.bwt[r];
            r = b.c[c as usize] as usize + b.wave.rank(c, r);
            steps += 1;
            if steps > n {
                return n; // safety; should not happen
            }
        }
    }

    fn locate_in_docs(docs: &[(Vec<u8>, RowId)], pattern: &[u8]) -> Vec<RowId> {
        let mut hits: HashSet<u64> = HashSet::new();
        let mut out = Vec::new();
        for (text, rid) in docs {
            if text.len() >= pattern.len()
                && text.windows(pattern.len()).any(|window| window == pattern)
                && hits.insert(rid.0)
            {
                out.push(*rid);
            }
        }
        out
    }

    /// Fallible row ids of documents containing `pattern` (deduplicated).
    pub fn try_locate(&self, pattern: &[u8]) -> crate::Result<Vec<RowId>> {
        if self.doc_count() == 0 {
            return Ok(Vec::new());
        }
        if pattern.is_empty() {
            if let Some(docs) = &self.docs {
                return Ok(docs.iter().map(|(_, r)| *r).collect());
            }
            return Ok(self
                .built
                .lock()
                .as_ref()
                .map(|b| b.doc_rids.clone())
                .unwrap_or_default());
        }
        if let Some(docs) = &self.docs {
            if self.built.lock().is_none() && !has_two_unused_bytes(docs) {
                return Ok(Self::locate_in_docs(docs, pattern));
            }
        }
        self.try_ensure_built()?;
        let guard = self.built.lock();
        let b = guard.as_ref().expect("fm built");
        if !b.sentinels_unique {
            // Segment uses ≥255 distinct byte values so synthetic sentinels
            // collide with document bytes; scan retained source docs directly
            // to avoid false separator/cross-document hits.
            drop(guard);
            let docs = self.docs.as_deref().unwrap_or(&[]);
            return Ok(Self::locate_in_docs(docs, pattern));
        }
        // Neither unique sentinel byte appears in any document; reject early so
        // queries never match synthetic terminators or cross document boundaries.
        if pattern.iter().any(|&byte| byte == b.term || byte == b.sep) {
            return Ok(Vec::new());
        }
        let (lo, hi) = Self::backward_built(b, pattern);
        if lo >= hi {
            return Ok(Vec::new());
        }
        Ok(Self::locate_range_built(b, lo, hi))
    }
}

/// Immutable FM generations plus one append-only write delta.
#[derive(Clone)]
pub struct FmIndex {
    frozen: Arc<Vec<FrozenFmSegment>>,
    active: FmSegment,
    #[cfg(test)]
    foreground_delta_docs_copied: usize,
    #[cfg(test)]
    max_single_foreground_merge_bytes: usize,
}

impl Default for FmIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl FmIndex {
    pub fn new() -> Self {
        Self {
            frozen: Arc::new(Vec::new()),
            active: FmSegment::new(),
            #[cfg(test)]
            foreground_delta_docs_copied: 0,
            #[cfg(test)]
            max_single_foreground_merge_bytes: 0,
        }
    }

    pub fn insert(&mut self, text: Vec<u8>, row_id: RowId) {
        if self.active.doc_count() > 0
            && fm_active_would_overflow(
                self.active.approx_text_bytes(),
                text.len(),
                FM_MAX_COMBINED_TEXT_LEN,
            )
        {
            // Keep the active segment strictly below `FM_MAX_COMBINED_TEXT_LEN`
            // (`u32::MAX - 1`) so `sais_bytes` never overflows on build.
            self.seal();
        }
        self.active.insert(text, row_id);
    }

    pub fn doc_count(&self) -> usize {
        self.active.doc_count()
            + self
                .frozen
                .iter()
                .map(FrozenFmSegment::doc_count)
                .sum::<usize>()
    }

    /// Fallible document dump propagating I/O, checksum, AEAD, allocation, or
    /// validation errors cleanly across frozen and active segments.
    pub fn try_docs(&self) -> crate::Result<Vec<(Vec<u8>, RowId)>> {
        let mut out = Vec::new();
        for segment in self.frozen.iter() {
            try_extend_docs(&mut out, segment.try_docs()?)?;
        }
        try_extend_docs(&mut out, self.active.try_docs()?)?;
        Ok(out)
    }

    /// Document dump. For persisted v8 indexes, prefer [`Self::try_docs`].
    pub fn docs(&self) -> Vec<(Vec<u8>, RowId)> {
        self.try_docs().unwrap_or_else(|e| {
            panic!("persisted FmIndex integrity/I/O error (use FmIndex::try_docs): {e}")
        })
    }

    #[cfg(test)]
    pub(crate) fn persisted_init_invocations(&self) -> usize {
        self.frozen
            .iter()
            .map(|seg| match seg {
                FrozenFmSegment::Owned(_) => 0,
                FrozenFmSegment::Persisted(p) => p.init_invocations(),
            })
            .sum()
    }

    pub fn from_docs(docs: Vec<(Vec<u8>, RowId)>) -> Self {
        Self {
            frozen: Arc::new(Vec::new()),
            active: FmSegment::from_docs(docs),
            #[cfg(test)]
            foreground_delta_docs_copied: 0,
            #[cfg(test)]
            max_single_foreground_merge_bytes: 0,
        }
    }

    /// Construct a lazy disk-backed [`FmIndex`] from v8 persisted segment handles.
    pub(crate) fn from_persisted(segments: Vec<Arc<PersistedFmSegment>>) -> Self {
        Self {
            frozen: Arc::new(
                segments
                    .into_iter()
                    .map(FrozenFmSegment::Persisted)
                    .collect(),
            ),
            active: FmSegment::new(),
            #[cfg(test)]
            foreground_delta_docs_copied: 0,
            #[cfg(test)]
            max_single_foreground_merge_bytes: 0,
        }
    }

    /// Exhaustively load and validate every persisted segment (including full
    /// `Built::validate()` inverse-LF verification) for offline `check()`.
    pub(crate) fn verify_persisted(&self) -> crate::Result<()> {
        for seg in self.frozen.iter() {
            if let FrozenFmSegment::Persisted(p) = seg {
                let _ = p.load()?;
            }
        }
        Ok(())
    }

    /// Fallible snapshot of every non-empty segment for checkpoint publication.
    ///
    /// Preserves the v8 / [`FmIndex::from_snapshot`] invariant that at most
    /// [`crate::MAX_READ_GENERATION_LAYERS`] segments are emitted: if persisted
    /// bases plus owned/active deltas would exceed that cap, owned+active deltas
    /// are combined into a single segment first; only when persisted bases
    /// themselves already fill the cap do we consolidate everything via
    /// [`PersistedFmSegment::decode_segment`] (which never warms `loaded` for
    /// pinned old-generation readers).
    pub(crate) fn try_segment_snapshots(&self) -> crate::Result<Vec<FmSegmentSnapshot>> {
        let persisted_count = self
            .frozen
            .iter()
            .filter(|layer| layer.is_persisted() && layer.doc_count() > 0)
            .count();
        let owned_nonempty = self
            .frozen
            .iter()
            .filter(|layer| !layer.is_persisted() && layer.doc_count() > 0)
            .count();
        let active_nonempty = usize::from(self.active.doc_count() > 0);
        let total = persisted_count + owned_nonempty + active_nonempty;

        if total <= crate::MAX_READ_GENERATION_LAYERS {
            let mut segments = try_alloc_vec(total, "FM snapshots")?;
            for layer in self.frozen.iter() {
                if let Some(seg) = layer.try_to_snapshot()? {
                    segments.push(seg);
                }
            }
            if let Some(seg) = self.active.try_to_snapshot()? {
                segments.push(seg);
            }
            return Ok(segments);
        }

        if persisted_count < crate::MAX_READ_GENERATION_LAYERS {
            let mut segments = try_alloc_vec(persisted_count + 1, "FM snapshots")?;
            let mut delta_docs = Vec::new();
            for layer in self.frozen.iter() {
                match layer {
                    FrozenFmSegment::Persisted(_) => {
                        if let Some(seg) = layer.try_to_snapshot()? {
                            segments.push(seg);
                        }
                    }
                    FrozenFmSegment::Owned(seg) => {
                        try_extend_docs(&mut delta_docs, seg.try_docs()?)?;
                    }
                }
            }
            if self.active.doc_count() > 0 {
                try_extend_docs(&mut delta_docs, self.active.try_docs()?)?;
            }
            if !delta_docs.is_empty() {
                checked_fm_combined_text_len(&delta_docs)?;
                if let Some(seg) = FmSegment::from_docs(delta_docs).try_to_snapshot()? {
                    segments.push(seg);
                }
            }
            return Ok(segments);
        }

        // Persisted base already occupies MAX_READ_GENERATION_LAYERS and extra
        // deltas exist: pre-check combined byte size (including `DocsOnly`
        // persisted segments!) before decoding any persisted payload (without
        // warming `loaded`), then emit one consolidated segment so the
        // checkpoint stays loadable.
        checked_fm_estimated_segments_len(
            self.frozen
                .iter()
                .map(FrozenFmSegment::approx_text_bytes)
                .chain(std::iter::once(self.active.approx_text_bytes())),
        )?;
        let mut all_docs = Vec::new();
        let mut running_total: usize = 1;
        for layer in self.frozen.iter() {
            let layer_docs = match layer {
                FrozenFmSegment::Persisted(p) => p.decode_and_recover_docs()?,
                FrozenFmSegment::Owned(seg) => seg.try_docs()?,
            };
            for (text, _) in &layer_docs {
                let doc_bytes = text.len().checked_add(1).ok_or_else(|| {
                    crate::MongrelError::Full(
                        "FM segment combined text length exceeds u32::MAX - 1".into(),
                    )
                })?;
                running_total = running_total.checked_add(doc_bytes).ok_or_else(|| {
                    crate::MongrelError::Full(
                        "FM segment combined text length exceeds u32::MAX - 1".into(),
                    )
                })?;
                if running_total > FM_MAX_COMBINED_TEXT_LEN {
                    return Err(crate::MongrelError::Full(
                        "FM segment combined text length exceeds u32::MAX - 1".into(),
                    ));
                }
            }
            try_extend_docs(&mut all_docs, layer_docs)?;
        }
        if self.active.doc_count() > 0 {
            try_extend_docs(&mut all_docs, self.active.try_docs()?)?;
        }
        crate::catalog::inject_hook("fm.checkpoint_collapse.after_decode")?;
        let mut segments = try_alloc_vec(1, "FM snapshots")?;
        if !all_docs.is_empty() {
            checked_fm_combined_text_len(&all_docs)?;
            if let Some(seg) = FmSegment::from_docs(all_docs).try_to_snapshot()? {
                segments.push(seg);
            }
        }
        Ok(segments)
    }

    /// Fallible query-ready checkpoint snapshot propagating persisted-segment
    /// integrity errors cleanly.
    pub fn try_snapshot(&self) -> crate::Result<FmIndexSnapshot> {
        Ok(FmIndexSnapshot {
            segments: self.try_segment_snapshots()?,
        })
    }

    /// Produce a query-ready checkpoint snapshot containing prebuilt BWT,
    /// wavelet tree, cumulative table, compact SA samples, and document offsets.
    /// For persisted v8 indexes, prefer [`Self::try_snapshot`].
    pub fn snapshot(&self) -> FmIndexSnapshot {
        self.try_snapshot().unwrap_or_else(|e| {
            panic!("persisted FmIndex integrity/I/O error (use FmIndex::try_snapshot): {e}")
        })
    }

    /// Restore a query-ready [`FmIndex`] from a persisted snapshot with zero
    /// suffix-array or wavelet-tree reconstruction. Returns `None` if the
    /// snapshot fails structural validation.
    pub fn from_snapshot(snapshot: FmIndexSnapshot) -> Option<Self> {
        if snapshot.segments.len() > crate::MAX_READ_GENERATION_LAYERS {
            return None;
        }
        let mut frozen = Vec::with_capacity(snapshot.segments.len());
        for seg in snapshot.segments {
            frozen.push(FrozenFmSegment::Owned(Arc::new(FmSegment::from_snapshot(
                seg,
            )?)));
        }
        Some(Self {
            frozen: Arc::new(frozen),
            active: FmSegment::new(),
            #[cfg(test)]
            foreground_delta_docs_copied: 0,
            #[cfg(test)]
            max_single_foreground_merge_bytes: 0,
        })
    }

    pub fn flush_build(&self) {
        for segment in self.frozen.iter() {
            segment.flush_build();
        }
        self.active.flush_build();
    }

    /// Fallible substring count propagating integrity errors on persisted
    /// segments cleanly.
    pub fn try_count(&self, pattern: &[u8]) -> crate::Result<usize> {
        Ok(self.try_locate(pattern)?.len())
    }

    /// Substring count. For persisted v8 indexes, prefer [`Self::try_count`].
    pub fn count(&self, pattern: &[u8]) -> usize {
        self.try_count(pattern).unwrap_or_else(|e| {
            panic!("persisted FmIndex integrity/I/O error (use FmIndex::try_count): {e}")
        })
    }

    /// Fallible substring lookup propagating I/O, checksum, AEAD, or deferred
    /// structural/inverse-LF validation errors on persisted segments cleanly.
    pub fn try_locate(&self, pattern: &[u8]) -> crate::Result<Vec<RowId>> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        // Iterate the active segment FIRST so the newest version of any row
        // id wins the dedup.
        for row_id in self.active.try_locate(pattern)? {
            if seen.insert(row_id) {
                out.push(row_id);
            }
        }
        for segment in self.frozen.iter() {
            for row_id in segment.try_locate(pattern)? {
                if seen.insert(row_id) {
                    out.push(row_id);
                }
            }
        }
        Ok(out)
    }

    /// Substring lookup. For persisted v8 indexes, prefer [`Self::try_locate`].
    pub fn locate(&self, pattern: &[u8]) -> Vec<RowId> {
        self.try_locate(pattern).unwrap_or_else(|e| {
            panic!("persisted FmIndex integrity/I/O error (use FmIndex::try_locate): {e}")
        })
    }

    pub(crate) fn seal(&mut self) {
        if self.active.doc_count() == 0 {
            return;
        }
        let sealed_bytes = self.active.approx_text_bytes();
        let active = std::mem::replace(&mut self.active, FmSegment::new());
        Arc::make_mut(&mut self.frozen).push(FrozenFmSegment::Owned(Arc::new(active)));
        // O(1) fast exit when the newly sealed delta exceeds the foreground
        // merge cap: never scan `self.frozen` on sustained oversized seals.
        if sealed_bytes > MAX_FOREGROUND_DELTA_MERGE_BYTES {
            return;
        }
        let delta_start = self
            .frozen
            .iter()
            .rposition(FrozenFmSegment::is_persisted)
            .map_or(0, |idx| idx + 1);
        let owned_sizes: Vec<usize> = self.frozen[delta_start..]
            .iter()
            .map(FrozenFmSegment::approx_text_bytes)
            .collect();
        // Keep persisted base segments pinned and shared out of foreground
        // consolidation, and apply byte-aware geometric size-tiered merging
        // over the owned delta suffix so foreground seal work stays bounded
        // in bytes and `O(N log N)` cumulatively even with 8 persisted bases.
        if let Some((rel_start, rel_end)) =
            select_owned_delta_merge_range(&owned_sizes, delta_start)
        {
            self.merge_owned_delta_range(delta_start + rel_start, delta_start + rel_end);
        }
    }

    fn merge_owned_delta_range(&mut self, start: usize, end: usize) {
        debug_assert!(start < end && end <= self.frozen.len());
        let mut combined_bytes: usize = 1;
        for segment in &self.frozen[start..end] {
            let FrozenFmSegment::Owned(seg) = segment else {
                debug_assert!(
                    false,
                    "owned delta merge range cannot contain persisted layers"
                );
                return;
            };
            let Some(next) = combined_bytes.checked_add(seg.approx_text_bytes()) else {
                return;
            };
            if next > FM_MAX_COMBINED_TEXT_LEN {
                return;
            }
            combined_bytes = next;
        }
        let mut delta_docs = Vec::new();
        for segment in &self.frozen[start..end] {
            if let FrozenFmSegment::Owned(seg) = segment {
                delta_docs.extend(seg.docs());
            }
        }
        if checked_fm_combined_text_len(&delta_docs).is_err() {
            return;
        }
        #[cfg(test)]
        {
            self.foreground_delta_docs_copied = self
                .foreground_delta_docs_copied
                .saturating_add(delta_docs.len());
            self.max_single_foreground_merge_bytes = self
                .max_single_foreground_merge_bytes
                .max(combined_bytes.saturating_sub(1));
        }
        let merged = FrozenFmSegment::Owned(Arc::new(FmSegment::from_docs(delta_docs)));
        let mut next = Vec::with_capacity(self.frozen.len() - (end - start) + 1);
        next.extend_from_slice(&self.frozen[..start]);
        next.push(merged);
        next.extend_from_slice(&self.frozen[end..]);
        self.frozen = Arc::new(next);
    }

    /// Wave 3 P2.2: capture frozen FM layers for lock-free background
    /// compaction when >= 2 frozen segments exist.
    pub(crate) fn snapshot_frozen_layers(&self) -> Option<Arc<Vec<FrozenFmSegment>>> {
        if self.frozen.len() < 2 {
            return None;
        }
        Some(Arc::clone(&self.frozen))
    }

    pub(crate) fn has_persisted_layers(layers: &[FrozenFmSegment]) -> bool {
        layers.iter().any(FrozenFmSegment::is_persisted)
    }

    /// Wave 3 P2.2: recover & merge all documents from `layers` and build a
    /// query-ready `FmSegment` completely outside any table lock (honoring
    /// cooperative cancellation and FM size bounds).
    pub(crate) fn compact_frozen_snapshot_to_segment_outside_lock(
        layers: &[FrozenFmSegment],
        control: Option<&crate::ExecutionControl>,
    ) -> crate::Result<Option<FmSegment>> {
        if let Some(ctrl) = control {
            ctrl.checkpoint()?;
        }
        let mut docs: Vec<(Vec<u8>, RowId)> = Vec::new();
        for seg in layers {
            if let Some(ctrl) = control {
                ctrl.checkpoint()?;
            }
            docs.extend(seg.try_docs()?);
        }
        if docs.is_empty() {
            return Ok(None);
        }
        checked_fm_combined_text_len(&docs)?;
        if let Some(ctrl) = control {
            ctrl.checkpoint()?;
        }
        let merged = FmSegment::from_docs(docs);
        // Pre-build BWT/Wavelet/SA outside the table lock so foreground readers
        // never pay lazy-build latency on first query.
        if has_two_unused_bytes(merged.docs.as_deref().unwrap_or(&[])) {
            merged.try_ensure_built()?;
        }
        Ok(Some(merged))
    }

    /// Wave 3 P2.2: splice a compacted replacement segment in place of
    /// `captured` iff the current prefix still matches via `Arc::ptr_eq`.
    pub(crate) fn try_splice_compacted_prefix(
        &mut self,
        captured: &[FrozenFmSegment],
        replacement: Option<FrozenFmSegment>,
    ) -> bool {
        if captured.len() < 2 || self.frozen.len() < captured.len() {
            return false;
        }
        for (cur, cap) in self.frozen.iter().zip(captured.iter()) {
            if !cur.ptr_eq(cap) {
                return false;
            }
        }
        let suffix = &self.frozen[captured.len()..];
        let mut next = Vec::with_capacity(suffix.len() + usize::from(replacement.is_some()));
        if let Some(seg) = replacement {
            next.push(seg);
        }
        next.extend(suffix.iter().cloned());
        self.frozen = Arc::new(next);
        true
    }

    pub(crate) fn references_section_file(
        &self,
        weak: &std::sync::Weak<crate::global_idx::section::SectionFile>,
    ) -> bool {
        let target = weak.as_ptr();
        self.frozen.iter().any(|seg| {
            matches!(
                seg,
                FrozenFmSegment::Persisted(p) if Arc::as_ptr(&p.section_file) == target
            )
        })
    }

    #[cfg(test)]
    pub(crate) fn frozen_layer_count(&self) -> usize {
        self.frozen.len()
    }

    #[doc(hidden)]
    pub fn persisted_layer_count(&self) -> usize {
        self.frozen.iter().filter(|s| s.is_persisted()).count()
    }

    /// Number of persisted v8 FM segments whose lazy `loaded` cache has been
    /// initialized in memory (0 while segments remain lazily un-materialized).
    pub fn persisted_loaded_count(&self) -> usize {
        self.frozen
            .iter()
            .filter(|s| matches!(s, FrozenFmSegment::Persisted(p) if p.loaded.get().is_some()))
            .count()
    }

    #[cfg(test)]
    pub(crate) fn foreground_delta_docs_copied(&self) -> usize {
        self.foreground_delta_docs_copied
    }

    #[cfg(test)]
    pub(crate) fn max_single_foreground_merge_bytes(&self) -> usize {
        self.max_single_foreground_merge_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_sa(text: &[u8]) -> Vec<u32> {
        let mut sa: Vec<u32> = (0..text.len() as u32).collect();
        sa.sort_by(|&a, &b| text[a as usize..].cmp(&text[b as usize..]));
        sa
    }

    #[test]
    fn sais_matches_brute_force_across_edge_and_random_inputs() {
        // Empty, 1-byte, 2-byte, repetitive, Fibonacci-like, zero-byte, full-256, and random.
        let mut cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![b'a'],
            vec![0],
            vec![b'a', b'a'],
            vec![b'b', b'a'],
            vec![b'a', b'b'],
            vec![b'a'; 64],
            b"banana$".to_vec(),
            b"mississippi$".to_vec(),
            b"abracadabra".to_vec(),
            b"mmiissiissiippii".to_vec(),
            vec![0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0],
            (0u8..=255).collect(),
            (0u8..=255).rev().collect(),
        ];
        // Multi-doc concatenation with separators and terminators.
        let mut multi = Vec::new();
        for i in 0..40 {
            multi.extend_from_slice(format!("doc-{i:02}-alpha-beta-doc-{i:02}").as_bytes());
            multi.push(1);
        }
        multi.push(0);
        cases.push(multi);

        // Pseudo-random inputs over small and full alphabets.
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        for &(len, modulo) in &[(17, 2u8), (128, 3), (512, 4), (1024, 16), (2048, 255)] {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                v.push(((seed >> 33) as u8) % modulo);
            }
            cases.push(v);
        }

        for (idx, text) in cases.iter().enumerate() {
            let got = sais_bytes(text);
            let expected = brute_sa(text);
            assert_eq!(
                got,
                expected,
                "SA-IS mismatch on case #{idx} (len={})",
                text.len()
            );
        }
    }

    #[test]
    fn sais_builds_20k_docs_accurately() {
        let mut idx = FmIndex::new();
        for i in 0..20_000u64 {
            idx.insert(
                format!(
                    "chunk_{i:05} alpha beta gamma delta epsilon zeta token_{} payload_data_here",
                    i % 389
                )
                .into_bytes(),
                RowId(i),
            );
        }
        idx.flush_build();
        assert_eq!(idx.doc_count(), 20_000);
        assert_eq!(idx.locate(b"chunk_19999"), vec![RowId(19_999)]);
        assert_eq!(idx.locate(b"chunk_00000"), vec![RowId(0)]);
        assert_eq!(idx.count(b"payload_data_here"), 20_000);
        assert!(idx.locate(b"nonexistent_needle").is_empty());
    }

    #[test]
    fn snapshot_roundtrip_is_query_ready_and_recovers_docs_for_consolidate() {
        let mut idx = FmIndex::new();
        idx.insert(b"the quick brown fox".to_vec(), RowId(1));
        idx.insert(b"".to_vec(), RowId(2));
        idx.insert(b"fox in socks".to_vec(), RowId(3));
        idx.seal();
        idx.insert(b"box of frogs".to_vec(), RowId(4));
        // Binary doc containing NUL byte verifies non-zero sentinel recovery.
        idx.insert(b"\x00binary\x00fox".to_vec(), RowId(5));

        let snap = idx.snapshot();
        let bytes = bincode::serialize(&snap).unwrap();
        let decoded: FmIndexSnapshot = bincode::deserialize(&bytes).unwrap();
        let mut restored = FmIndex::from_snapshot(decoded).expect("valid snapshot");

        // All frozen segments must already be built (zero rebuild on first query).
        assert_eq!(restored.doc_count(), 5);
        for seg in restored.frozen.iter() {
            let FrozenFmSegment::Owned(seg) = seg else {
                panic!("snapshot restore should yield owned prebuilt segments");
            };
            assert!(
                seg.built.lock().is_some(),
                "frozen segment must be prebuilt"
            );
            assert!(
                seg.docs.is_none(),
                "text segment should not duplicate raw docs"
            );
        }

        let mut fox = restored.locate(b"fox");
        fox.sort_by_key(|r| r.0);
        assert_eq!(fox, vec![RowId(1), RowId(3), RowId(5)]);
        assert_eq!(restored.count(b""), 5);
        assert_eq!(restored.docs(), idx.docs());

        // Subsequent inserts + seals + consolidation must work seamlessly.
        for i in 10..(10 + crate::MAX_READ_GENERATION_LAYERS as u64 + 2) {
            restored.insert(format!("extra fox {i}").into_bytes(), RowId(i));
            restored.seal();
        }
        assert!(restored.frozen_layer_count() < crate::MAX_READ_GENERATION_LAYERS);
        let hits = restored.locate(b"fox");
        assert!(hits.contains(&RowId(1)));
        assert!(hits.contains(&RowId(3)));
        assert!(hits.contains(&RowId(5)));
        assert!(hits.contains(&RowId(10)));
    }

    #[test]
    fn snapshot_rejects_corrupt_metadata() {
        let mut idx = FmIndex::new();
        idx.insert(b"hello world".to_vec(), RowId(1));
        idx.insert(b"second doc".to_vec(), RowId(2));
        let valid_snap = idx.snapshot();

        let mutate_built = |snap: &FmIndexSnapshot, f: &dyn Fn(&mut Built)| -> FmIndexSnapshot {
            let mut s = snap.clone();
            let FmSegmentSnapshot::Built(ref mut built) = s.segments[0] else {
                panic!("expected Built snapshot variant");
            };
            f(built);
            s
        };

        // 1. Truncated cumulative count table `c`.
        let s = mutate_built(&valid_snap, &|b| {
            b.c.pop();
        });
        assert!(FmIndex::from_snapshot(s).is_none());

        // 2. Monotonic but inconsistent `c` (does not match BWT frequencies).
        let s = mutate_built(&valid_snap, &|b| {
            let orig = b.c[b'a' as usize];
            b.c[b'a' as usize] = b.c[b'b' as usize].saturating_add(1);
            if b.c[b'a' as usize] == orig {
                b.c[b'a' as usize] = orig.wrapping_add(1);
            }
        });
        assert!(FmIndex::from_snapshot(s).is_none());

        // 3. Corrupted wavelet rank_prefix popcount.
        let s = mutate_built(&valid_snap, &|b| {
            if let Some(last) = b.wave.nodes[0].rank_prefix.last_mut() {
                *last = last.saturating_add(1);
            }
        });
        assert!(FmIndex::from_snapshot(s).is_none());

        // 4. Corrupted sampled SA position.
        let s = mutate_built(&valid_snap, &|b| {
            b.sa_sample[0] = (b.sa_sample[0] + 1) % b.n;
        });
        assert!(FmIndex::from_snapshot(s).is_none());

        // 5. Out-of-bounds or cyclic wavelet tree child index.
        let s = mutate_built(&valid_snap, &|b| {
            b.wave.nodes[0].left = 0; // self-cycle
        });
        assert!(FmIndex::from_snapshot(s).is_none());

        // 6. Excess wavelet node count (> 255).
        let s = mutate_built(&valid_snap, &|b| {
            let template = b.wave.nodes[0].clone();
            b.wave.nodes = vec![template; MAX_WT_NODES + 1];
        });
        assert!(FmIndex::from_snapshot(s).is_none());

        // 7. Wrong document boundary (`doc_start` shifted).
        let s = mutate_built(&valid_snap, &|b| {
            b.doc_start[1] += 1;
        });
        assert!(FmIndex::from_snapshot(s).is_none());

        // 8. Built variant with sentinels_unique = false must be rejected.
        let s = mutate_built(&valid_snap, &|b| {
            b.sentinels_unique = false;
        });
        assert!(FmIndex::from_snapshot(s).is_none());

        // 9. DocsOnly variant rejects empty docs, invalid RowIds, and non-colliding text.
        assert!(FmIndex::from_snapshot(FmIndexSnapshot {
            segments: vec![FmSegmentSnapshot::DocsOnly { docs: Vec::new() }],
        })
        .is_none());
        assert!(FmIndex::from_snapshot(FmIndexSnapshot {
            segments: vec![FmSegmentSnapshot::DocsOnly {
                docs: vec![(b"plain ascii".to_vec(), RowId(1))],
            }],
        })
        .is_none());
        assert!(FmIndex::from_snapshot(FmIndexSnapshot {
            segments: vec![FmSegmentSnapshot::DocsOnly {
                docs: vec![((0u8..=255).collect(), RowId(u64::MAX))],
            }],
        })
        .is_none());
    }

    #[test]
    fn sentinel_patterns_never_match_separators_or_cross_documents() {
        let mut idx = FmIndex::new();
        idx.insert(b"a".to_vec(), RowId(1));
        idx.insert(b"b".to_vec(), RowId(2));

        // Verify live FM index never matches synthetic sentinels or crosses docs.
        assert!(idx.locate(&[0x00]).is_empty());
        assert!(idx.locate(&[0x01]).is_empty());
        assert!(idx.locate(&[0x61, 0x01, 0x62]).is_empty());
        assert_eq!(idx.locate(b"a"), vec![RowId(1)]);
        assert_eq!(idx.locate(b"b"), vec![RowId(2)]);

        // Same invariant must hold after snapshot round-trip.
        let snap = idx.snapshot();
        let restored = FmIndex::from_snapshot(snap).expect("valid snapshot");
        assert!(restored.locate(&[0x00]).is_empty());
        assert!(restored.locate(&[0x01]).is_empty());
        assert!(restored.locate(&[0x61, 0x01, 0x62]).is_empty());
        assert_eq!(restored.locate(b"a"), vec![RowId(1)]);
        assert_eq!(restored.locate(b"b"), vec![RowId(2)]);

        // Binary corpus using all 256 distinct byte values (colliding sentinels):
        // locate must consult fallback docs directly and never cross doc boundaries.
        let all_256: Vec<u8> = (0u8..=255).collect();
        let mut bin_idx = FmIndex::new();
        bin_idx.insert(all_256, RowId(10));
        bin_idx.insert(b"tail_doc".to_vec(), RowId(20));

        assert_eq!(bin_idx.locate(&[0x00]), vec![RowId(10)]);
        assert_eq!(bin_idx.locate(&[0x01]), vec![RowId(10)]);
        // Pattern spanning doc1's last byte (0xff) + separator (0x01) + doc2's 't'
        assert!(bin_idx.locate(&[0xff, 0x01, b't']).is_empty());
        assert_eq!(bin_idx.locate(b"tail_doc"), vec![RowId(20)]);

        let bin_restored = FmIndex::from_snapshot(bin_idx.snapshot()).expect("valid binary snap");
        assert_eq!(bin_restored.locate(&[0x00]), vec![RowId(10)]);
        assert!(bin_restored.locate(&[0xff, 0x01, b't']).is_empty());
        assert_eq!(bin_restored.locate(b"tail_doc"), vec![RowId(20)]);

        // Single document containing all 256 bytes in descending order (255..=0):
        // emits DocsOnly snapshot, round-trips cleanly via bincode, and locates accurately.
        let desc_256: Vec<u8> = (0u8..=255u8).rev().collect();
        let mut desc_idx = FmIndex::new();
        desc_idx.insert(desc_256.clone(), RowId(42));
        let desc_snap = desc_idx.snapshot();
        assert!(matches!(
            desc_snap.segments.as_slice(),
            [FmSegmentSnapshot::DocsOnly { .. }]
        ));
        let desc_bytes = bincode::serialize(&desc_snap).unwrap();
        let desc_decoded: FmIndexSnapshot = bincode::deserialize(&desc_bytes).unwrap();
        let desc_restored =
            FmIndex::from_snapshot(desc_decoded).expect("descending 256-byte snapshot must load");
        assert_eq!(desc_restored.doc_count(), 1);
        assert_eq!(desc_restored.docs(), vec![(desc_256, RowId(42))]);
        assert_eq!(desc_restored.locate(&[0x00]), vec![RowId(42)]);
        assert_eq!(desc_restored.locate(&[0xff, 0xfe, 0xfd]), vec![RowId(42)]);
        assert_eq!(desc_restored.locate(&[0x01, 0x00]), vec![RowId(42)]);
        assert!(desc_restored.locate(&[0x00, 0x01]).is_empty());
    }

    #[test]
    fn substring_count_and_locate() {
        let mut idx = FmIndex::new();
        idx.insert(b"the quick brown fox".to_vec(), RowId(1));
        idx.insert(b"the lazy dog".to_vec(), RowId(2));
        idx.insert(b"fox in socks".to_vec(), RowId(3));
        idx.insert(b"box of frogs".to_vec(), RowId(4));

        let mut fox = idx.locate(b"fox");
        fox.sort_by_key(|r| r.0);
        assert_eq!(fox, vec![RowId(1), RowId(3)]);
        assert_eq!(idx.count(b"the"), 2);
        // "ox" appears in fox, fox, box (socks has no "ox") → 3 docs.
        assert_eq!(idx.count(b"ox"), 3);
        assert_eq!(idx.count(b""), 4);
        assert_eq!(idx.count(b"missing"), 0);
    }

    #[test]
    fn sealed_generations_merge_documents_and_consolidate() {
        let mut writer = FmIndex::new();
        for id in 0..crate::MAX_READ_GENERATION_LAYERS as u64 + 2 {
            writer.insert(format!("doc {id}").into_bytes(), RowId(id));
            writer.seal();
        }
        assert!(writer.frozen_layer_count() < crate::MAX_READ_GENERATION_LAYERS);
        let generation = writer.clone();
        writer.insert(b"new needle".to_vec(), RowId(99));
        assert!(generation.locate(b"needle").is_empty());
        assert_eq!(writer.locate(b"needle"), vec![RowId(99)]);
    }

    #[test]
    fn matches_overlap_and_repeats() {
        let mut idx = FmIndex::new();
        idx.insert(b"aaaa".to_vec(), RowId(9)); // three "aa" occurrences, one doc
        assert_eq!(idx.count(b"aa"), 1);
        assert_eq!(idx.locate(b"aa"), vec![RowId(9)]);
    }

    #[test]
    fn lazy_inserts_rebuild_once_per_query_batch() {
        // A batch of inserts must NOT rebuild per row; the first query rebuilds
        // once and subsequent queries reuse the cached build until the next
        // insert. This is the Phase 11.3 amortized incremental update.
        let mut idx = FmIndex::new();
        for i in 0..200u64 {
            // No panic, no per-insert rebuild cost observable here — correctness
            // is that all 200 docs are queryable after the batch.
            idx.insert(format!("doc number {i}").into_bytes(), RowId(i));
        }
        assert_eq!(idx.doc_count(), 200);
        // First query triggers exactly one build.
        assert_eq!(idx.count(b"doc number"), 200);
        // Cross-check the substring "1" against a brute-force scan of the docs.
        let expected_ones = idx
            .docs()
            .iter()
            .filter(|(t, _)| t.windows(1).any(|w| w == b"1"))
            .count();
        let mut hits = idx.locate(b"1");
        hits.sort_by_key(|r| r.0);
        assert_eq!(hits.len(), expected_ones);
        // An empty pattern matches every document.
        assert_eq!(idx.count(b""), 200);
    }

    #[test]
    fn rank_is_correct_on_a_large_symbol_set() {
        // Exercises the O(1) blocked rank over many symbols: build the wavelet
        // tree directly over a long pseudo-random byte sequence and check rank
        // against a brute-force reference at several offsets.
        let n = 20_000usize;
        let symbols: Vec<u8> = (0..n as u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 16) as u8)
            .collect();
        let wave = WaveletTree::build(&symbols);
        assert!(wave.validate(n));
        for &c in &[0u8, 1, 17, 64, 128, 200, 255] {
            let mut brute = 0usize;
            for (i, &s) in symbols.iter().enumerate() {
                assert_eq!(
                    wave.rank(c, i),
                    brute,
                    "rank({c}, {i}) mismatch at brute={brute}"
                );
                if s == c {
                    brute += 1;
                }
            }
            assert_eq!(wave.rank(c, n), brute, "rank at tail");
        }
    }

    #[test]
    fn locate_after_seal_with_unrelated_deletes_preserves_live_hits() {
        // Regression for `churn_oracle_fmindex` step 9: after a sequence of
        // insert + insert (tombstoned) + seal + insert + seal, `locate`
        // must still return every live row whose text contains the pattern.
        // The engine mirrors the delete by leaving the FM entry in place
        // (MVCC filters one layer up); the layered `FmIndex::locate` walks
        // every frozen segment plus the active segment and dedupes by rid.
        let mut idx = FmIndex::new();

        // 1. Insert "hello world" + flush (seal moves active -> frozen).
        idx.insert(b"hello world".to_vec(), RowId(1));
        idx.seal();

        // 2. Insert a different row + flush. The engine tombstones this rid
        //    on a subsequent delete; the FM index intentionally retains the
        //    stale `(text, rid)` entry.
        idx.insert(b"foo bar".to_vec(), RowId(2));
        idx.seal();

        // 3. Insert another row whose text contains the pattern. This goes
        //    into the active segment.
        idx.insert(b"hello there".to_vec(), RowId(3));

        // 4. Search "hello" -> expect 2 hits (RowId 1 + RowId 3).
        let mut hits = idx.locate(b"hello");
        hits.sort_by_key(|r| r.0);
        assert_eq!(hits, vec![RowId(1), RowId(3)]);
    }

    #[test]
    fn persisted_fm_concurrent_cold_queries_initialize_once() {
        use crate::global_idx::{self, IndexSnapshot};
        use crate::index::HotIndex;
        use crate::schema::{
            ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema, TypeId,
        };
        use std::collections::HashMap;
        use std::sync::{Arc, Barrier};

        let dir = tempfile::tempdir().unwrap();
        let schema = Schema {
            schema_id: 7,
            columns: vec![
                ColumnDef {
                    id: 1,
                    name: "id".into(),
                    ty: TypeId::Int64,
                    flags: ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 2,
                    name: "body".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: vec![IndexDef {
                name: "fm_body".into(),
                column_id: 2,
                kind: IndexKind::FmIndex,
                predicate: None,
                options: IndexOptions::default(),
            }],
            colocation: Vec::new(),
            constraints: Default::default(),
            clustered: false,
        };

        let mut fm = FmIndex::new();
        for i in 1..=200u64 {
            fm.insert(
                format!("document_{i:04}_needle_shared_token_tail").into_bytes(),
                RowId(i),
            );
        }
        fm.seal();

        let hot = HotIndex::new();
        let bitmap = HashMap::new();
        let ann = HashMap::new();
        let mut fm_map = HashMap::new();
        fm_map.insert(2u16, fm);
        let sparse = HashMap::new();
        let minhash = HashMap::new();
        let learned_range = HashMap::new();

        global_idx::write_atomic_with_schema(
            dir.path(),
            11,
            schema.schema_id,
            1,
            IndexSnapshot {
                hot: &hot,
                bitmap: &bitmap,
                ann: &ann,
                fm: &fm_map,
                sparse: &sparse,
                minhash: &minhash,
                learned_range: &learned_range,
            },
            None,
        )
        .unwrap();

        let loaded = global_idx::read(dir.path(), 11, &schema, None)
            .unwrap()
            .expect("v8 checkpoint must load");
        let persisted_fm = Arc::new(loaded.fm.get(&2).expect("fm column 2 present").clone());
        assert_eq!(persisted_fm.persisted_init_invocations(), 0);

        let threads = 8usize;
        let barrier = Arc::new(Barrier::new(threads));
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let fm_ref = persisted_fm.clone();
            let b = barrier.clone();
            handles.push(std::thread::spawn(move || {
                b.wait();
                let mut hits = fm_ref.try_locate(b"needle_shared_token").unwrap();
                hits.sort_by_key(|r| r.0);
                hits
            }));
        }
        let expected: Vec<RowId> = (1..=200).map(RowId).collect();
        for handle in handles {
            assert_eq!(handle.join().unwrap(), expected);
        }
        assert_eq!(
            persisted_fm.persisted_init_invocations(),
            1,
            "concurrent cold FM queries must decode & validate each persisted segment at most once"
        );
    }

    #[test]
    fn persisted_fm_tiered_delta_consolidation_never_depersists_base() {
        use crate::global_idx::{self, IndexSnapshot};
        use crate::index::HotIndex;
        use crate::schema::{
            ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema, TypeId,
        };
        use std::collections::HashMap;

        let dir = tempfile::tempdir().unwrap();
        let schema = Schema {
            schema_id: 9,
            columns: vec![
                ColumnDef {
                    id: 1,
                    name: "id".into(),
                    ty: TypeId::Int64,
                    flags: ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 2,
                    name: "body".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: vec![IndexDef {
                name: "fm_body".into(),
                column_id: 2,
                kind: IndexKind::FmIndex,
                predicate: None,
                options: IndexOptions::default(),
            }],
            colocation: Vec::new(),
            constraints: Default::default(),
            clustered: false,
        };

        // Write a checkpoint with 3 persisted FM segments to exercise multi-base
        // preservation as well as single-base preservation.
        let mut fm = FmIndex::new();
        for seg in 0..3u64 {
            for i in 0..20u64 {
                let rid = seg * 100 + i + 1;
                fm.insert(
                    format!("base_seg{seg}_doc_{rid:04}_marker").into_bytes(),
                    RowId(rid),
                );
            }
            fm.seal();
        }
        assert_eq!(fm.frozen_layer_count(), 3);

        let hot = HotIndex::new();
        let bitmap = HashMap::new();
        let ann = HashMap::new();
        let mut fm_map = HashMap::new();
        fm_map.insert(2u16, fm);
        let sparse = HashMap::new();
        let minhash = HashMap::new();
        let learned_range = HashMap::new();

        global_idx::write_atomic_with_schema(
            dir.path(),
            17,
            schema.schema_id,
            1,
            IndexSnapshot {
                hot: &hot,
                bitmap: &bitmap,
                ann: &ann,
                fm: &fm_map,
                sparse: &sparse,
                minhash: &minhash,
                learned_range: &learned_range,
            },
            None,
        )
        .unwrap();

        let loaded = global_idx::read(dir.path(), 17, &schema, None)
            .unwrap()
            .expect("v8 checkpoint must load");
        let mut persisted_fm = loaded.fm.get(&2).expect("fm column 2 present").clone();
        assert_eq!(persisted_fm.persisted_layer_count(), 3);
        assert_eq!(persisted_fm.persisted_init_invocations(), 0);

        // 1,000 tiny 1-row insert + seal loops must consolidate ONLY the owned
        // delta tier, keeping all 3 persisted bases untouched and unloaded.
        for i in 1..=1000u64 {
            persisted_fm.insert(
                format!("delta_doc_{i:04}_marker").into_bytes(),
                RowId(10_000 + i),
            );
            persisted_fm.seal();
            assert_eq!(
                persisted_fm.persisted_layer_count(),
                3,
                "persisted base segments must stay pinned at iteration {i}"
            );
            assert_eq!(
                persisted_fm.persisted_init_invocations(),
                0,
                "sealing/consolidating deltas must never decode persisted FM bases (iter {i})"
            );
            assert!(
                persisted_fm.frozen_layer_count() <= 3 + 2 * crate::MAX_READ_GENERATION_LAYERS,
                "layer count must stay bounded during tiny-delta seals (iter {i})"
            );
        }
        // Sub-quadratic O(N log N) copy bound across 1,000 tiny seals and
        // strict foreground merge byte bound (P1-03).
        assert!(
            persisted_fm.foreground_delta_docs_copied() < 12 * 1000,
            "expected O(N log N) delta doc copies, got {}",
            persisted_fm.foreground_delta_docs_copied()
        );
        assert!(
            persisted_fm.max_single_foreground_merge_bytes() <= MAX_FOREGROUND_DELTA_MERGE_BYTES,
            "single foreground merge exceeded byte cap: {}",
            persisted_fm.max_single_foreground_merge_bytes()
        );

        // Verify full query completeness across all 3 persisted bases + 1,000 deltas.
        let mut all_hits = persisted_fm.try_locate(b"_marker").unwrap();
        all_hits.sort_by_key(|r| r.0);
        assert_eq!(all_hits.len(), 60 + 1000);
        assert_eq!(
            persisted_fm.try_locate(b"base_seg2_doc_0219").unwrap(),
            vec![RowId(219)]
        );
        assert_eq!(
            persisted_fm.try_locate(b"delta_doc_1000").unwrap(),
            vec![RowId(11_000)]
        );

        // Verify checkpointing produces <= MAX_READ_GENERATION_LAYERS segments
        // and round-trips cleanly through v8 read.
        let seg_snaps = persisted_fm.try_segment_snapshots().unwrap();
        assert!(seg_snaps.len() <= crate::MAX_READ_GENERATION_LAYERS);
        let dir2 = tempfile::tempdir().unwrap();
        let mut fm_map2 = HashMap::new();
        fm_map2.insert(2u16, persisted_fm);
        global_idx::write_atomic_with_schema(
            dir2.path(),
            17,
            schema.schema_id,
            2,
            IndexSnapshot {
                hot: &hot,
                bitmap: &bitmap,
                ann: &ann,
                fm: &fm_map2,
                sparse: &sparse,
                minhash: &minhash,
                learned_range: &learned_range,
            },
            None,
        )
        .unwrap();
        let reloaded = global_idx::read(dir2.path(), 17, &schema, None)
            .unwrap()
            .expect("re-checkpointed v8 must load");
        let reloaded_fm = reloaded.fm.get(&2).unwrap();
        assert_eq!(reloaded_fm.try_locate(b"_marker").unwrap().len(), 1060);
    }

    #[test]
    fn persisted_fm_full_layer_base_keeps_persisted_and_checkpoints_validly() {
        use crate::global_idx::{self, IndexSnapshot};
        use crate::index::HotIndex;
        use crate::schema::{
            ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema, TypeId,
        };
        use std::collections::HashMap;

        // Build a v8 checkpoint with MAX_READ_GENERATION_LAYERS (8) persisted
        // segments directly by sealing 7 + leaving 1 active before write.
        let dir = tempfile::tempdir().unwrap();
        let schema = Schema {
            schema_id: 10,
            columns: vec![
                ColumnDef {
                    id: 1,
                    name: "id".into(),
                    ty: TypeId::Int64,
                    flags: ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 2,
                    name: "body".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: vec![IndexDef {
                name: "fm_body".into(),
                column_id: 2,
                kind: IndexKind::FmIndex,
                predicate: None,
                options: IndexOptions::default(),
            }],
            colocation: Vec::new(),
            constraints: Default::default(),
            clustered: false,
        };

        let mut fm = FmIndex::new();
        for seg in 0..(crate::MAX_READ_GENERATION_LAYERS as u64 - 1) {
            fm.insert(format!("seg_{seg}_tok").into_bytes(), RowId(seg + 1));
            fm.seal();
        }
        fm.insert(b"seg_7_tok".to_vec(), RowId(8));
        assert_eq!(
            fm.try_segment_snapshots().unwrap().len(),
            crate::MAX_READ_GENERATION_LAYERS
        );

        let hot = HotIndex::new();
        let bitmap = HashMap::new();
        let ann = HashMap::new();
        let mut fm_map = HashMap::new();
        fm_map.insert(2u16, fm);
        let sparse = HashMap::new();
        let minhash = HashMap::new();
        let learned_range = HashMap::new();

        global_idx::write_atomic_with_schema(
            dir.path(),
            19,
            schema.schema_id,
            1,
            IndexSnapshot {
                hot: &hot,
                bitmap: &bitmap,
                ann: &ann,
                fm: &fm_map,
                sparse: &sparse,
                minhash: &minhash,
                learned_range: &learned_range,
            },
            None,
        )
        .unwrap();

        let loaded = global_idx::read(dir.path(), 19, &schema, None)
            .unwrap()
            .expect("8-segment v8 checkpoint must load");
        let mut persisted_fm = loaded.fm.get(&2).unwrap().clone();
        assert_eq!(
            persisted_fm.persisted_layer_count(),
            crate::MAX_READ_GENERATION_LAYERS
        );

        for i in 1..=200u64 {
            persisted_fm.insert(format!("extra_{i:04}_tok").into_bytes(), RowId(100 + i));
            persisted_fm.seal();
            assert_eq!(
                persisted_fm.persisted_layer_count(),
                crate::MAX_READ_GENERATION_LAYERS
            );
            assert_eq!(persisted_fm.persisted_init_invocations(), 0);
            assert!(
                persisted_fm.frozen_layer_count()
                    <= crate::MAX_READ_GENERATION_LAYERS + 2 * crate::MAX_READ_GENERATION_LAYERS
            );
        }
        // P1-03 regression: 200 tiny seals on top of 8 persisted FM bases must
        // stay sub-quadratic (previous O(N^2) copied 200*201/2 = 20,100 docs).
        assert!(
            persisted_fm.foreground_delta_docs_copied() < 12 * 200,
            "8-persisted-base tiny seals must not copy quadratically (copied {})",
            persisted_fm.foreground_delta_docs_copied()
        );
        assert!(
            persisted_fm.max_single_foreground_merge_bytes() <= MAX_FOREGROUND_DELTA_MERGE_BYTES,
            "single foreground merge exceeded byte cap: {}",
            persisted_fm.max_single_foreground_merge_bytes()
        );

        // Checkpoint must still emit <= MAX_READ_GENERATION_LAYERS segments
        // and NOT warm `loaded` on persisted segments.
        let snaps = persisted_fm.try_segment_snapshots().unwrap();
        assert!(snaps.len() <= crate::MAX_READ_GENERATION_LAYERS);
        assert_eq!(
            persisted_fm.persisted_init_invocations(),
            0,
            "checkpoint snapshot decode must not warm loaded on pinned persisted segments"
        );
        let restored = FmIndex::from_snapshot(FmIndexSnapshot { segments: snaps })
            .expect("re-checkpointed snapshot must validate");
        assert_eq!(restored.try_locate(b"_tok").unwrap().len(), 8 + 200);
    }

    #[test]
    fn fm_foreground_delta_byte_cap_avoids_copying_large_owned_tier() {
        let mut fm = FmIndex::new();
        // Seed a >1 MiB owned delta so any foreground suffix merge must leave
        // it untouched rather than copying megabytes under the writer lock.
        fm.insert(vec![b'a'; 600 * 1024], RowId(1));
        fm.insert(vec![b'b'; 600 * 1024], RowId(2));
        fm.seal();
        assert_eq!(fm.frozen_layer_count(), 1);
        for i in 0..40u64 {
            fm.insert(format!("small_delta_{i:02}").into_bytes(), RowId(100 + i));
            fm.seal();
        }
        // The 1.2 MiB first owned layer must never be pulled into a foreground
        // suffix merge.
        assert!(
            fm.max_single_foreground_merge_bytes() <= MAX_FOREGROUND_DELTA_MERGE_BYTES,
            "foreground merge copied {} bytes (> {} cap)",
            fm.max_single_foreground_merge_bytes(),
            MAX_FOREGROUND_DELTA_MERGE_BYTES
        );
        assert_eq!(fm.locate(b"small_delta_39"), vec![RowId(139)]);
        assert_eq!(fm.locate(b"aaaa"), vec![RowId(1)]);
    }

    #[test]
    fn checked_fm_combined_text_len_enforces_strict_sais_boundary_and_docs_only_estimate() {
        // Exact small length check.
        assert_eq!(
            checked_fm_combined_text_len(&[(vec![b'x'; 10], RowId(1)), (vec![b'y'; 20], RowId(2))])
                .unwrap(),
            1 + 11 + 21
        );

        // Strict `n < u32::MAX` boundary: `u32::MAX - 1` succeeds, `u32::MAX`
        // and `u32::MAX + 1` fail with `MongrelError::Full`.
        let max_len = (u32::MAX as usize) - 1;
        // total = 1 (terminator) + (doc0 + 1) + (doc1 + 1) = max_len
        let doc0 = 1_000_000usize;
        let doc1_exact = max_len - 1 - (doc0 + 1) - 1;
        assert_eq!(
            checked_fm_combined_text_len_for_doc_lens([doc0, doc1_exact]).unwrap(),
            max_len
        );
        let at_u32_max = checked_fm_combined_text_len_for_doc_lens([doc0, doc1_exact + 1]);
        assert!(
            matches!(at_u32_max, Err(crate::MongrelError::Full(_))),
            "total == u32::MAX must fail closed before sais_bytes panic, got {at_u32_max:?}"
        );
        let above_u32_max = checked_fm_combined_text_len_for_doc_lens([doc0, doc1_exact + 2]);
        assert!(matches!(above_u32_max, Err(crate::MongrelError::Full(_))));

        // DocsOnly persisted segment estimation matches exact bincode layout
        // and rejects overflow pre-decode.
        let docs_only = FmSegmentSnapshot::DocsOnly {
            docs: vec![(vec![b'a'; 17], RowId(1)), (vec![b'b'; 29], RowId(2))],
        };
        let encoded = bincode::serialize(&docs_only).unwrap();
        let meta = docs_only.meta(0);
        assert!(!meta.is_built);
        assert_eq!(meta.n, 0);
        assert_eq!(
            persisted_segment_estimated_text_bytes(&meta, encoded.len() as u64),
            (17 + 1) + (29 + 1)
        );
        // Synthetic DocsOnly segment whose decoded_length alone hits u32::MAX:
        let huge_meta = FmSegmentMeta {
            segment_ordinal: 0,
            is_built: false,
            doc_count: 1,
            n: 0,
            primary_row: 0,
            term: 0,
            sep: 0,
        };
        let huge_bytes =
            persisted_segment_estimated_text_bytes(&huge_meta, (u32::MAX as u64) + 12 + 15);
        assert!(matches!(
            checked_fm_estimated_segments_len([huge_bytes]),
            Err(crate::MongrelError::Full(_))
        ));

        // Active segment `try_build_inner_with_limit` fails closed with
        // `MongrelError::Full` instead of panicking in `sais_bytes`, and
        // `fm_active_would_overflow` accurately detects exact `u32::MAX - 1`
        // vs `u32::MAX` transitions for auto-sealing on `FmIndex::insert`.
        let seg =
            FmSegment::from_docs(vec![(vec![b'a'; 10], RowId(1)), (vec![b'b'; 10], RowId(2))]);
        // Combined length = 1 + 11 + 11 = 23.
        assert!(seg.try_build_inner_with_limit(23).is_ok());
        assert!(matches!(
            seg.try_build_inner_with_limit(22),
            Err(crate::MongrelError::Full(_))
        ));
        assert!(!fm_active_would_overflow(11, 10, 23)); // 1 + 11 + 11 == 23 <= 23
        assert!(fm_active_would_overflow(11, 11, 23)); // 1 + 11 + 12 == 24 > 23
        assert!(!fm_active_would_overflow(
            FM_MAX_COMBINED_TEXT_LEN - 12,
            10,
            FM_MAX_COMBINED_TEXT_LEN
        ));
        assert!(fm_active_would_overflow(
            FM_MAX_COMBINED_TEXT_LEN - 12,
            11,
            FM_MAX_COMBINED_TEXT_LEN
        ));
    }

    #[test]
    fn fm_sustained_oversized_deltas_never_exceed_foreground_byte_bound() {
        // Pure selector simulation: 1,000 sustained 2 MiB deltas MUST produce
        // zero foreground merges (no quadratic O(N^2) forced pair merging).
        let mut sizes = Vec::new();
        let mut total_copied_bytes = 0usize;
        for _ in 0..1_000 {
            sizes.push(2 * 1024 * 1024);
            if let Some((start, end)) = select_owned_delta_merge_range(&sizes, 0) {
                let merged: usize = sizes[start..end].iter().sum();
                total_copied_bytes += merged;
                sizes.splice(start..end, std::iter::once(merged));
            }
        }
        assert_eq!(
            total_copied_bytes, 0,
            "sustained >1 MiB deltas must never trigger unbounded foreground copies"
        );
        assert_eq!(sizes.len(), 1_000);

        // Live FmIndex check: 20 sustained 1.1 MiB seals copy ZERO bytes in
        // foreground `seal()` while keeping every doc searchable.
        let mut fm = FmIndex::new();
        for i in 0..20u64 {
            let mut payload = vec![b'z'; 1_100_000];
            let tag = format!("huge_fm_{i:02}");
            payload[..tag.len()].copy_from_slice(tag.as_bytes());
            fm.insert(payload, RowId(1000 + i));
            fm.seal();
        }
        assert_eq!(
            fm.max_single_foreground_merge_bytes(),
            0,
            "oversized FM deltas must not be foreground-merged"
        );
        assert_eq!(fm.foreground_delta_docs_copied(), 0);
        assert_eq!(fm.locate(b"huge_fm_00"), vec![RowId(1000)]);
        assert_eq!(fm.locate(b"huge_fm_19"), vec![RowId(1019)]);
    }

    #[test]
    fn validate_and_recover_docs_single_pass_parity_and_corruption_rejection() {
        let cases: Vec<Vec<(Vec<u8>, RowId)>> = vec![
            vec![(b"single document".to_vec(), RowId(1))],
            vec![(b"".to_vec(), RowId(7))],
            vec![
                (b"alpha".to_vec(), RowId(10)),
                (b"".to_vec(), RowId(11)),
                (b"banana bandana".to_vec(), RowId(12)),
                (b"".to_vec(), RowId(13)),
                (vec![1u8, 2, 3, 2, 1, 250, 251], RowId(14)),
            ],
        ];
        for docs in cases {
            let seg = FmSegment::from_docs(docs.clone());
            let FmSegmentSnapshot::Built(built) =
                seg.try_to_snapshot().unwrap().expect("non-empty")
            else {
                panic!("expected Built snapshot");
            };
            assert!(built.validate());
            let recovered = built
                .validate_and_recover_docs()
                .expect("single-pass validate + recover succeeds");
            assert_eq!(recovered, docs);
            assert_eq!(built.recover_docs(), docs);

            // Normal `from_snapshot` retains ZERO raw docs (`docs.is_none()`).
            let loaded_seg =
                FmSegment::from_snapshot(FmSegmentSnapshot::Built(built.clone())).unwrap();
            assert!(
                loaded_seg.docs.is_none(),
                "normal load must not retain raw docs"
            );
            assert_eq!(loaded_seg.docs(), docs);

            // Corruption rejections in `validate_and_recover_docs`:
            // 1. Wrong SA sample
            let mut bad_sa = built.clone();
            bad_sa.sa_sample[0] = (bad_sa.sa_sample[0] + 1) % bad_sa.n;
            assert!(bad_sa.validate_and_recover_docs().is_none());

            // 2. Wrong terminator sentinel
            let mut bad_term = built.clone();
            bad_term.term = bad_term.term.wrapping_add(1);
            assert!(bad_term.validate_and_recover_docs().is_none());

            // 3. Corrupted BWT byte
            let mut bad_bwt = built.clone();
            bad_bwt.bwt[0] = bad_bwt.bwt[0].wrapping_add(1);
            assert!(bad_bwt.validate_and_recover_docs().is_none());

            // 4. Fallible `try_recover_docs` rejects invalid bounds cleanly with Err
            //    instead of panicking/aborting (Wave 2 P0-03).
            let mut bad_primary = built.clone();
            bad_primary.primary_row = bad_primary.n;
            assert!(bad_primary.try_recover_docs().is_err());
        }
    }

    #[test]
    fn persisted_fm_warm_locate_still_verifies_disk_on_checkpoint_collapse() {
        // Wave 2 P1-05: warming `PersistedFmSegment::loaded` via `locate()`
        // MUST NOT bypass persisted-section disk/checksum/structural
        // verification when `try_docs()` or checkpoint collapse runs.
        use crate::global_idx::{self, IndexSnapshot};
        use crate::index::HotIndex;
        use crate::schema::{
            ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema, TypeId,
        };
        use std::collections::HashMap;

        let dir = tempfile::tempdir().unwrap();
        let schema = Schema {
            schema_id: 9,
            columns: vec![
                ColumnDef {
                    id: 1,
                    name: "id".into(),
                    ty: TypeId::Int64,
                    flags: ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 2,
                    name: "body".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: vec![IndexDef {
                name: "fm_body".into(),
                column_id: 2,
                kind: IndexKind::FmIndex,
                predicate: None,
                options: IndexOptions::default(),
            }],
            colocation: Vec::new(),
            constraints: Default::default(),
            clustered: false,
        };

        let mut base = FmIndex::new();
        base.insert(b"hello warm persisted fm world".to_vec(), RowId(1));
        let mut fm_map = HashMap::new();
        fm_map.insert(2u16, base);
        let hot = HotIndex::new();
        let bitmap = HashMap::new();
        let ann = HashMap::new();
        let sparse = HashMap::new();
        let minhash = HashMap::new();
        let learned_range = HashMap::new();
        global_idx::write_atomic_with_schema(
            dir.path(),
            11,
            schema.schema_id,
            1,
            IndexSnapshot {
                hot: &hot,
                bitmap: &bitmap,
                ann: &ann,
                fm: &fm_map,
                sparse: &sparse,
                minhash: &minhash,
                learned_range: &learned_range,
            },
            None,
        )
        .unwrap();

        let loaded = global_idx::read(dir.path(), 11, &schema, None)
            .unwrap()
            .expect("v8 checkpoint must load");
        let fm = loaded.fm.get(&2).expect("fm column 2 present");

        // Warm `loaded` via `try_locate()`.
        assert_eq!(fm.try_locate(b"persisted").unwrap(), vec![RowId(1)]);
        assert_eq!(fm.persisted_loaded_count(), 1);
        assert_eq!(fm.persisted_init_invocations(), 1);

        // Corrupt the on-disk global.idx section bytes AFTER warming `loaded`.
        let idx_path = dir.path().join("_idx").join("global.idx");
        let mut bytes = std::fs::read(&idx_path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(&idx_path, bytes).unwrap();

        // `try_docs()` MUST fail closed on the corrupted persisted section!
        assert!(
            fm.try_docs().is_err(),
            "warm loaded segment must NOT bypass on-disk section integrity check on recovery"
        );
    }

    #[test]
    fn fallible_fm_snapshot_decoder_matches_bincode_and_rejects_malformed_inputs() {
        // Wave 2 v4 P0-03: verify wire-exact parity between `bincode::serialize`
        // and `decode_fm_segment_snapshot_fallible` on both `Built` and
        // `DocsOnly` variants, plus fail-closed rejection on corruption.
        let mut built_idx = FmIndex::new();
        built_idx.insert(b"alpha beta gamma".to_vec(), RowId(11));
        built_idx.insert(b"delta epsilon zeta".to_vec(), RowId(22));
        let built_snaps = built_idx.try_segment_snapshots().unwrap();
        assert_eq!(built_snaps.len(), 1);
        let built_bytes = bincode::serialize(&built_snaps[0]).unwrap();
        let decoded_built = decode_fm_segment_snapshot_fallible(&built_bytes).unwrap();
        assert_eq!(
            bincode::serialize(&decoded_built).unwrap(),
            built_bytes,
            "Built fallible decode must round-trip byte-for-byte"
        );
        let FmSegmentSnapshot::Built(ref b) = decoded_built else {
            panic!("expected Built variant");
        };
        assert!(b.validate());

        // DocsOnly (uses all 256 distinct bytes).
        let all_bytes: Vec<u8> = (0u8..=255).collect();
        let docs_only_snap = FmSegmentSnapshot::DocsOnly {
            docs: vec![(all_bytes.clone(), RowId(99))],
        };
        let docs_only_bytes = bincode::serialize(&docs_only_snap).unwrap();
        let decoded_docs = decode_fm_segment_snapshot_fallible(&docs_only_bytes).unwrap();
        assert_eq!(
            bincode::serialize(&decoded_docs).unwrap(),
            docs_only_bytes,
            "DocsOnly fallible decode must round-trip byte-for-byte"
        );

        // Trailing byte rejected.
        let mut with_trailing = built_bytes.clone();
        with_trailing.push(0xAA);
        assert!(decode_fm_segment_snapshot_fallible(&with_trailing).is_err());

        // Truncated payload rejected.
        assert!(
            decode_fm_segment_snapshot_fallible(&built_bytes[..built_bytes.len() - 1]).is_err()
        );

        // Bogus variant discriminant rejected.
        assert!(decode_fm_segment_snapshot_fallible(&99u32.to_le_bytes()).is_err());

        // Bogus huge length prefix (`u64::MAX`) rejected without attempting allocation!
        let mut bogus_len = Vec::new();
        bogus_len.extend_from_slice(&1u32.to_le_bytes()); // DocsOnly
        bogus_len.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(decode_fm_segment_snapshot_fallible(&bogus_len).is_err());

        // Invalid bool byte (`2u8`) at end of `Built` rejected.
        let mut bad_bool = built_bytes;
        *bad_bool.last_mut().unwrap() = 2u8;
        assert!(decode_fm_segment_snapshot_fallible(&bad_bool).is_err());
    }
}
