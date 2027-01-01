//! MVCC-tagged, content-addressed page cache.
//!
//! Correctness by construction: every entry carries the [`Epoch`] at which its
//! page was committed, and the key is the page's content/identity hash. A query
//! at [`Snapshot`] only reads entries with
//! `committed_epoch <= snapshot.epoch`; a rewritten page gets a new hash and the
//! old entry ages out by capacity — so **no invalidation sweep ever runs**.
//!
//! Eviction is a frequency-aware CLOCK (a.k.a. second-chance): each entry has a
//! small access counter; the clock hand sweeps and either evicts a cold
//! (counter == 0) entry or decrements a hot one (giving it a second chance).
//! This blends recency (the hand sweep) with frequency (the counter) — an
//! LRU/LFU hybrid — in O(1) amortized with no linked-list moves.
//!
//! An optional persistent cache under `_cache/` (raw on-disk bytes — ciphertext
//! when the table is encrypted, so no plaintext ever persists) survives restart.
//!
//! Stage 1E (S1E-003): both caches can report their live bytes to a
//! [`crate::memory::MemoryGovernor`] ([`PageCache::with_governor`],
//! [`DecodedPageCache::with_governor`]) and expose an
//! `evict_reclaimable(budget)` entry point the governor drives under pressure
//! escalation step 2. All governor behavior is additive: without an attached
//! governor the caches are exactly as before.

use crate::epoch::{Epoch, Snapshot};
use crate::page::CachedPage;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Cumulative page-cache access counters (Priority 14: hit visibility). A *hit*
/// is a lookup that returned a page visible to the snapshot; a *miss* is a
/// lookup that found nothing or an entry too new for the snapshot (the caller
/// then reads from disk).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    /// Lookups skipped because the cache shard's lock was contended
    /// (`try_lock` returned `None`). Non-zero values signal contention that
    /// sharding or a larger shard count could relieve. (§5.8)
    pub try_lock_misses: u64,
}

impl CacheStats {
    /// Fraction of lookups served from cache in `[0, 1]` (`0` when never used).
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Bounded, MVCC-safe page cache with frequency-aware CLOCK eviction and an
/// optional persistent backing directory.
///
/// When a [`crate::memory::MemoryGovernor`] is attached
/// ([`with_governor`](Self::with_governor)) the cache reports its live bytes
/// to the governor (S1E-003): every insert/eviction resizes one per-cache
/// [`crate::memory::Reservation`], the governor's denial of growth sheds the
/// coldest entries, and [`evict_reclaimable`](Self::evict_reclaimable) is the
/// entry point the governor drives under escalation step 2. Without a
/// governor the cache behaves exactly as before.
pub struct PageCache {
    map: HashMap<[u8; 32], Entry>,
    /// Clock hand indexes into `ring`; `ring` holds every live key once.
    ring: Vec<[u8; 32]>,
    hand: usize,
    capacity_bytes: u64,
    used_bytes: u64,
    /// Backing directory for the persistent cache (`_cache/`). Entries are
    /// spilled/loaded as `<hex(key)>` files (raw on-disk bytes).
    dir: Option<PathBuf>,
    persistent: bool,
    /// Governor reservation tracking `used_bytes` when a governor is
    /// attached; `None` keeps the cache self-bounded only.
    grant: Option<crate::memory::Reservation>,
    /// Lookups served from cache (visible to the snapshot).
    hits: AtomicU64,
    /// Lookups that found nothing visible (caller falls through to disk).
    misses: AtomicU64,
}

struct Entry {
    bytes: bytes::Bytes,
    epoch: Epoch,
    freq: u8,
}

const FREQ_MAX: u8 = 3;

impl PageCache {
    pub fn new(capacity_bytes: u64) -> Self {
        Self {
            map: HashMap::new(),
            ring: Vec::new(),
            hand: 0,
            capacity_bytes,
            used_bytes: 0,
            dir: None,
            persistent: false,
            grant: None,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Attach a [`crate::memory::MemoryGovernor`] (S1E-003): the cache keeps
    /// one reservation sized to its live bytes, so the governor's per-class
    /// accounting always reflects this cache, and growth the governor denies
    /// sheds the coldest entries. Any already-cached bytes (e.g. loaded by
    /// [`with_persistence`](Self::with_persistence)) are accounted — and
    /// evicted down if the governor cannot grant them — immediately.
    pub fn with_governor(
        mut self,
        governor: crate::memory::MemoryGovernor,
        class: crate::memory::MemoryClass,
    ) -> Self {
        self.grant = Some(
            governor
                .try_reserve(0, class)
                .expect("zero-byte reservation always succeeds"),
        );
        self.sync_governor();
        self
    }

    /// Cumulative hit/miss counts since construction (or the last
    /// [`reset_stats`](Self::reset_stats)). Cheap (`Relaxed` atomic loads).
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            try_lock_misses: 0,
        }
    }

    /// Zero the hit/miss counters (e.g. to measure a single query's locality).
    pub fn reset_stats(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
    }

    /// Enable persistence: load any cached pages from `<dir>` and spill future
    /// evictions/inserts there. Files are raw page bytes (ciphertext when the
    /// table is encrypted).
    pub fn with_persistence(mut self, dir: PathBuf) -> Self {
        self.persistent = true;
        self.dir = Some(dir.clone());
        self.load_from_disk();
        // When a governor is already attached, account for the loaded bytes
        // (shedding the coldest if the governor cannot grant them).
        self.sync_governor();
        self
    }

    /// Insert a page (replaces any entry with the same key). Spills to the
    /// persistent backing directory when enabled. Entries larger than this
    /// cache's capacity are rejected before mutation so an oversized page
    /// never evicts resident hot entries only to evict itself.
    pub fn insert(&mut self, page: CachedPage) {
        let size = page.bytes.len() as u64;
        if size > self.capacity_bytes {
            return;
        }
        let key = page.content_hash;
        let epoch = page.committed_epoch;
        let was_new = !self.map.contains_key(&key);
        if let Some(old) = self.map.insert(
            key,
            Entry {
                bytes: page.bytes.clone(),
                epoch,
                freq: 1,
            },
        ) {
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes.len() as u64);
        } else if was_new {
            self.ring.push(key);
        }
        self.used_bytes += size;
        self.evict_if_needed();
        self.sync_governor();
    }

    /// Side-effect-free memory probe used by single-flight double-checks: does
    /// not update hit/miss counters, promote frequency, or read from disk.
    pub(crate) fn peek(&self, content_hash: &[u8; 32], snapshot: Snapshot) -> Option<bytes::Bytes> {
        self.map
            .get(content_hash)
            .filter(|e| e.epoch <= snapshot.epoch)
            .map(|entry| entry.bytes.clone())
    }

    /// Maximum byte budget for this cache (or shard). Callers may check this
    /// before copying raw page slices into [`bytes::Bytes`].
    #[inline]
    pub fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    /// Fetch the page visible to `snapshot` (the entry's committed epoch must be
    /// `<= snapshot.epoch`), promoting its frequency. O(1).
    pub fn get(&mut self, content_hash: &[u8; 32], snapshot: Snapshot) -> Option<bytes::Bytes> {
        let hit = self
            .map
            .get_mut(content_hash)
            .filter(|e| e.epoch <= snapshot.epoch)
            .map(|entry| {
                if entry.freq < FREQ_MAX {
                    entry.freq += 1;
                }
                entry.bytes.clone()
            });
        let counter = if hit.is_some() {
            &self.hits
        } else {
            &self.misses
        };
        counter.fetch_add(1, Ordering::Relaxed);
        hit
    }

    /// Non-blocking probe used by the parallel (rayon) read path: returns a hit
    /// without contending on a write lock when one is held. `Some` on hit;
    /// `None` on miss (or if the value is not visible to `snapshot`). The
    /// caller treats any `None` as "fall through to disk".
    pub fn try_get(&self, content_hash: &[u8; 32], snapshot: Snapshot) -> Option<bytes::Bytes> {
        let hit = self.map.get(content_hash).and_then(|e| {
            if e.epoch <= snapshot.epoch {
                Some(e.bytes.clone())
            } else {
                None
            }
        });
        let counter = if hit.is_some() {
            &self.hits
        } else {
            &self.misses
        };
        counter.fetch_add(1, Ordering::Relaxed);
        hit
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Flush all live entries to the persistent backing dir (best-effort).
    pub fn flush_to_disk(&self) {
        if !self.persistent {
            return;
        }
        for (key, entry) in &self.map {
            self.spill(key, entry.epoch, &entry.bytes);
        }
    }

    fn spill(&self, key: &[u8; 32], epoch: Epoch, bytes: &[u8]) {
        if !self.persistent {
            return;
        }
        let Some(dir) = &self.dir else { return };
        let _ = std::fs::create_dir_all(dir);
        let hex = hex_key(key);
        // Embed the committed epoch in the filename (`<hex>.<epoch>`) so it can
        // be restored on reload instead of defaulting to a maximal epoch —
        // otherwise reloaded pages are invisible to ordinary snapshots and the
        // persistent tier is effectively dead after reopen. The page bytes stay
        // raw (ciphertext when the table is encrypted).
        let path = dir.join(format!("{hex}.{}", epoch.0));
        let tmp = dir.join(format!("{hex}.{}.tmp", epoch.0));
        if std::fs::write(&tmp, bytes).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }

    fn load_from_disk(&mut self) {
        let Some(dir) = &self.dir else { return };
        let entries = match std::fs::read_dir(dir) {
            Ok(e) => e,
            Err(_) => return,
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(s) = name.to_str() else { continue };
            // Skip in-progress temp files.
            if s.ends_with(".tmp") {
                continue;
            }
            // New format: "<64hex>.<epoch>". Legacy raw files ("<64hex>" with
            // no dot) stay visible to every snapshot.
            let (key, epoch) = match s.rsplit_once('.') {
                Some((hex, suffix)) => {
                    let key = match decode_hex_key(hex) {
                        Some(k) => k,
                        None => continue,
                    };
                    let epoch = match suffix.parse::<u64>() {
                        Ok(e) => Epoch(e),
                        Err(_) => continue,
                    };
                    (key, epoch)
                }
                None => {
                    let key = match decode_hex_key(s) {
                        Some(k) => k,
                        None => continue,
                    };
                    (key, Epoch(u64::MAX))
                }
            };
            if self.map.contains_key(&key) {
                continue;
            }
            let Ok(bytes) = std::fs::read(entry.path()) else {
                continue;
            };
            let size = bytes.len() as u64;
            if size > self.capacity_bytes {
                continue;
            }
            if self.used_bytes.saturating_add(size) > self.capacity_bytes {
                break; // don't exceed capacity on load
            }
            self.map.insert(
                key,
                Entry {
                    bytes: bytes::Bytes::from(bytes),
                    epoch,
                    freq: 0,
                },
            );
            self.ring.push(key);
            self.used_bytes += size;
        }
    }

    /// Frequency-aware CLOCK eviction: advance the hand, evicting the first cold
    /// (freq == 0) entry; decrement hot entries as they're passed (second chance).
    fn evict_if_needed(&mut self) {
        while self.used_bytes > self.capacity_bytes && self.clock_step() {}
    }

    /// One CLOCK step: removes exactly one ring slot — evicting its cold entry,
    /// reclaiming a stale slot, or (when everything is hot) force-evicting the
    /// inspected slot — and returns `false` only when the ring is empty.
    fn clock_step(&mut self) -> bool {
        if self.ring.is_empty() {
            return false;
        }
        // Find a cold slot. Bounded by ~2× live entries per eviction storm.
        let mut scanned = 0;
        let len = self.ring.len();
        loop {
            let key = self.ring[self.hand];
            let Some(entry) = self.map.get_mut(&key) else {
                // Stale ring slot (key removed); reclaim it.
                self.ring.swap_remove(self.hand);
                if self.hand >= self.ring.len() && !self.ring.is_empty() {
                    self.hand %= self.ring.len();
                }
                break;
            };
            if entry.freq == 0 {
                // Evict this cold entry.
                let removed = self.map.remove(&key).expect("entry present");
                self.spill(&key, removed.epoch, &removed.bytes);
                self.used_bytes = self.used_bytes.saturating_sub(removed.bytes.len() as u64);
                self.ring.swap_remove(self.hand);
                if !self.ring.is_empty() {
                    self.hand %= self.ring.len();
                }
                break;
            } else {
                entry.freq -= 1;
                scanned += 1;
                if scanned > len * 2 {
                    // Everything is hot; evict the current slot outright. The
                    // hand has NOT been advanced yet, so this removes the slot
                    // we just inspected (not an innocent neighbor).
                    let removed = self.map.remove(&key).expect("entry present");
                    self.spill(&key, removed.epoch, &removed.bytes);
                    self.used_bytes = self.used_bytes.saturating_sub(removed.bytes.len() as u64);
                    self.ring.swap_remove(self.hand);
                    if !self.ring.is_empty() {
                        self.hand %= self.ring.len();
                    }
                    break;
                }
                self.hand = (self.hand + 1) % len;
            }
        }
        true
    }

    /// Keep the governor reservation (when attached) sized to `used_bytes`.
    /// Growth the governor denies is answered by shedding the coldest entries
    /// until the accounting fits the grant — the cache stays within the
    /// governor's budget even when other subsystems hold the node under
    /// pressure. Terminates: each step removes one ring slot, and an empty
    /// cache (0 bytes) always fits.
    fn sync_governor(&mut self) {
        if self.grant.is_none() {
            return;
        }
        loop {
            let denied = {
                let used = self.used_bytes;
                let grant = self.grant.as_mut().expect("checked above");
                grant.resize(used).is_err()
            };
            if !denied || !self.clock_step() {
                break;
            }
        }
    }

    /// Governor entry point (S1E-003 step 2): evict at least `budget` bytes of
    /// reclaimable entries (coldest first), returning the bytes actually
    /// freed. Without an attached governor the cache is self-bounded and this
    /// is a plain manual trim.
    pub fn evict_reclaimable(&mut self, budget: u64) -> u64 {
        let before = self.used_bytes;
        while before - self.used_bytes < budget && self.clock_step() {}
        self.sync_governor();
        before - self.used_bytes
    }
}

fn hex_key(key: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in key {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn decode_hex_key(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

/// Bounded LRU/CLOCK cache of **decoded** columnar pages (Phase 15.4). The
/// [`PageCache`] above holds raw (ciphertext) page bytes; this second layer
/// caches the post-decompress, post-decrypt typed page so a repeat scan skips
/// decode entirely. Pages are immutable per `(run_id, column_id, page_seq)`
/// identity (keyed via [`crate::sorted_run::page_cache_key_with_identity`]), so there is no
/// MVCC/invalidation concern — runs never change, and a rewritten page lives in
/// a different run (different id) and simply misses here.
///
struct DecodedEntry {
    col: std::sync::Arc<crate::columnar::NativeColumn>,
    size: u64,
    protected: bool,
    ref_bit: AtomicBool,
}

/// Bounded frequency-aware CLOCK cache of **decoded** columnar pages (Phase
/// 15.4 + Wave 2 P1.4). The [`PageCache`] above holds raw (ciphertext) page
/// bytes; this second layer caches the post-decompress, post-decrypt typed
/// page so repeat lookups and scans skip decode entirely.
///
/// Pages are immutable per `(table_id, run_id, column_id, page_seq)` identity
/// (keyed via [`crate::sorted_run::page_cache_key_with_identity`]), so there is no
/// MVCC/invalidation concern — runs never change, and rewritten pages live in
/// different runs and simply miss here.
///
/// Wave 2 P1.4 splits eviction into two CLOCK rings:
/// - **Protected (`SYS_*` visibility metadata)** entries are shielded from
///   eviction by ordinary large payload pages (`CONTENT`, `SPARSE_TERMS`, etc.)
///   up to [`Self::protected_budget_bytes`] (`min(capacity / 4, 16 MiB)`).
/// - **Ordinary** entries are evicted first under both capacity pressure and
///   [`crate::memory::MemoryGovernor`] reclamation; protected entries remain
///   fully reclaimable by the governor when ordinary entries are exhausted.
pub struct DecodedPageCache {
    map: HashMap<[u8; 32], DecodedEntry>,
    ordinary_ring: Vec<[u8; 32]>,
    ordinary_hand: usize,
    ordinary_bytes: u64,
    protected_ring: Vec<[u8; 32]>,
    protected_hand: usize,
    protected_bytes: u64,
    capacity_bytes: u64,
    used_bytes: u64,
    /// Governor reservation tracking `used_bytes` when a governor is
    /// attached; `None` keeps the cache self-bounded only.
    grant: Option<crate::memory::Reservation>,
    /// Lookups served from the decoded cache (skipped decode).
    hits: AtomicU64,
    /// Lookups that missed (caller decoded the page).
    misses: AtomicU64,
}

impl DecodedPageCache {
    pub fn new(capacity_bytes: u64) -> Self {
        Self {
            map: HashMap::new(),
            ordinary_ring: Vec::new(),
            ordinary_hand: 0,
            ordinary_bytes: 0,
            protected_ring: Vec::new(),
            protected_hand: 0,
            protected_bytes: 0,
            capacity_bytes,
            used_bytes: 0,
            grant: None,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Attach a [`crate::memory::MemoryGovernor`] (S1E-003): the cache keeps
    /// one reservation sized to its live bytes and sheds entries when the
    /// governor denies growth. See [`PageCache::with_governor`].
    pub fn with_governor(
        mut self,
        governor: crate::memory::MemoryGovernor,
        class: crate::memory::MemoryClass,
    ) -> Self {
        self.grant = Some(
            governor
                .try_reserve(0, class)
                .expect("zero-byte reservation always succeeds"),
        );
        self.sync_governor();
        self
    }

    /// Cumulative hit/miss counts since construction (or the last
    /// [`reset_stats`](Self::reset_stats)).
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            try_lock_misses: 0,
        }
    }

    /// Zero the hit/miss counters.
    pub fn reset_stats(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
    }

    /// Reserved minimum budget for protected visibility-metadata pages
    /// (`SYS_ROW_ID`, `SYS_EPOCH`, `SYS_DELETED`, `SYS_COMMIT_TS`) that
    /// ordinary large payload pages cannot evict.
    #[inline]
    pub fn protected_budget_bytes(&self) -> u64 {
        (self.capacity_bytes / 4).min(16 * 1024 * 1024)
    }

    /// Live bytes currently occupied by protected visibility-metadata entries.
    #[inline]
    pub fn protected_used_bytes(&self) -> u64 {
        self.protected_bytes
    }

    /// Non-blocking probe used by both scan and point-lookup paths (`&self`, no
    /// `&mut` borrow required) — marks the CLOCK reference bit on hit and
    /// returns the cached decoded page, or `None` on miss.
    pub fn try_get(&self, key: &[u8; 32]) -> Option<std::sync::Arc<crate::columnar::NativeColumn>> {
        match self.map.get(key) {
            Some(entry) => {
                entry.ref_bit.store(true, Ordering::Relaxed);
                self.hits.fetch_add(1, Ordering::Relaxed);
                Some(std::sync::Arc::clone(&entry.col))
            }
            None => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Side-effect-free probe used by single-flight double-checks: does not
    /// increment hit/miss counters.
    pub(crate) fn peek(
        &self,
        key: &[u8; 32],
    ) -> Option<std::sync::Arc<crate::columnar::NativeColumn>> {
        self.map.get(key).map(|entry| {
            entry.ref_bit.store(true, Ordering::Relaxed);
            std::sync::Arc::clone(&entry.col)
        })
    }

    /// Insert an ordinary decoded page (replaces any entry with the same key).
    /// Evicts cold ordinary entries (frequency-aware CLOCK) when over capacity
    /// while preserving protected `SYS_*` metadata up to
    /// [`Self::protected_budget_bytes`].
    pub fn insert(&mut self, key: [u8; 32], col: std::sync::Arc<crate::columnar::NativeColumn>) {
        self.insert_with_priority(key, col, false);
    }

    /// Insert a decoded page with explicit metadata-protection priority.
    pub fn insert_with_priority(
        &mut self,
        key: [u8; 32],
        col: std::sync::Arc<crate::columnar::NativeColumn>,
        protected: bool,
    ) {
        let size = col.approx_bytes();
        if size > self.capacity_bytes {
            return;
        }
        let existing_meta = self.map.get(&key).map(|e| (e.size, e.protected));
        let protected_budget = self.protected_budget_bytes();
        if !protected {
            let protected_after_replace = match existing_meta {
                Some((old_size, true)) => self.protected_bytes.saturating_sub(old_size),
                _ => self.protected_bytes,
            };
            // Compute the minimum protected byte floor that MUST remain intact
            // after trimming any excess protected entries above
            // `protected_budget` (Wave 2 P2-01: never allow a whole-page
            // eviction to wipe a sole oversized SYS_* metadata page to 0).
            let mut min_kept_protected = protected_after_replace;
            if min_kept_protected > protected_budget {
                let mut rem = min_kept_protected;
                for pk in &self.protected_ring {
                    if pk == &key {
                        continue;
                    }
                    if let Some(entry) = self.map.get(pk) {
                        if rem.saturating_sub(entry.size) >= protected_budget {
                            rem = rem.saturating_sub(entry.size);
                        }
                    }
                }
                min_kept_protected = rem;
            }
            let max_ordinary = self.capacity_bytes.saturating_sub(min_kept_protected);
            if size > max_ordinary {
                return;
            }
        }
        let old_entry = self.map.remove(&key);
        if let Some(old) = &old_entry {
            self.used_bytes = self.used_bytes.saturating_sub(old.size);
            if old.protected {
                self.protected_bytes = self.protected_bytes.saturating_sub(old.size);
                Self::remove_key_from_ring(
                    &mut self.protected_ring,
                    &mut self.protected_hand,
                    &key,
                );
            } else {
                self.ordinary_bytes = self.ordinary_bytes.saturating_sub(old.size);
                Self::remove_key_from_ring(&mut self.ordinary_ring, &mut self.ordinary_hand, &key);
            }
        }
        while self.used_bytes.saturating_add(size) > self.capacity_bytes {
            if self.clock_step_ordinary() {
                continue;
            }
            if protected {
                if !self.clock_step_protected() {
                    break;
                }
            } else if !self.clock_step_protected_above_floor(protected_budget) {
                break;
            }
        }
        // Wave 2 v3 P1-01: enforce strict shard capacity after protected-floor
        // CLOCK stops. If the new entry still cannot fit without violating the
        // protected reservation floor, refuse admission and restore any prior
        // entry displaced at `key`.
        if self.used_bytes.saturating_add(size) > self.capacity_bytes {
            if let Some(old) = old_entry {
                if self.used_bytes.saturating_add(old.size) <= self.capacity_bytes {
                    let old_size = old.size;
                    let old_protected = old.protected;
                    self.map.insert(key, old);
                    if old_protected {
                        self.protected_ring.push(key);
                        self.protected_bytes = self.protected_bytes.saturating_add(old_size);
                    } else {
                        self.ordinary_ring.push(key);
                        self.ordinary_bytes = self.ordinary_bytes.saturating_add(old_size);
                    }
                    self.used_bytes = self.used_bytes.saturating_add(old_size);
                }
            }
            self.sync_governor();
            return;
        }
        self.map.insert(
            key,
            DecodedEntry {
                col,
                size,
                protected,
                ref_bit: AtomicBool::new(false),
            },
        );
        if protected {
            self.protected_ring.push(key);
            self.protected_bytes = self.protected_bytes.saturating_add(size);
        } else {
            self.ordinary_ring.push(key);
            self.ordinary_bytes = self.ordinary_bytes.saturating_add(size);
        }
        self.used_bytes = self.used_bytes.saturating_add(size);
        self.sync_governor();
    }

    fn remove_key_from_ring(ring: &mut Vec<[u8; 32]>, hand: &mut usize, key: &[u8; 32]) {
        if let Some(pos) = ring.iter().position(|k| k == key) {
            ring.swap_remove(pos);
            if ring.is_empty() {
                *hand = 0;
            } else {
                *hand %= ring.len();
            }
        }
    }

    fn clock_step_ring(
        map: &mut HashMap<[u8; 32], DecodedEntry>,
        ring: &mut Vec<[u8; 32]>,
        hand: &mut usize,
        ring_bytes: &mut u64,
        used_bytes: &mut u64,
    ) -> bool {
        if ring.is_empty() {
            return false;
        }
        let max_scan = ring.len().saturating_add(1);
        for _ in 0..max_scan {
            let idx = *hand % ring.len();
            let key = ring[idx];
            let was_hot = map
                .get(&key)
                .is_some_and(|entry| entry.ref_bit.swap(false, Ordering::Relaxed));
            if was_hot {
                *hand = (idx + 1) % ring.len();
                continue;
            }
            ring.swap_remove(idx);
            if let Some(removed) = map.remove(&key) {
                *ring_bytes = ring_bytes.saturating_sub(removed.size);
                *used_bytes = used_bytes.saturating_sub(removed.size);
            }
            *hand = if ring.is_empty() { 0 } else { idx % ring.len() };
            return true;
        }
        let idx = *hand % ring.len();
        let key = ring.swap_remove(idx);
        if let Some(removed) = map.remove(&key) {
            *ring_bytes = ring_bytes.saturating_sub(removed.size);
            *used_bytes = used_bytes.saturating_sub(removed.size);
        }
        *hand = if ring.is_empty() { 0 } else { idx % ring.len() };
        true
    }

    fn clock_step_ordinary(&mut self) -> bool {
        Self::clock_step_ring(
            &mut self.map,
            &mut self.ordinary_ring,
            &mut self.ordinary_hand,
            &mut self.ordinary_bytes,
            &mut self.used_bytes,
        )
    }

    fn clock_step_protected(&mut self) -> bool {
        Self::clock_step_ring(
            &mut self.map,
            &mut self.protected_ring,
            &mut self.protected_hand,
            &mut self.protected_bytes,
            &mut self.used_bytes,
        )
    }

    /// Evict one protected entry ONLY when doing so keeps `protected_bytes >=
    /// floor_bytes` (so ordinary payload pages can never wipe a sole oversized
    /// `SYS_*` visibility page down to 0 bytes).
    fn clock_step_protected_above_floor(&mut self, floor_bytes: u64) -> bool {
        if self.protected_ring.is_empty() || self.protected_bytes <= floor_bytes {
            return false;
        }
        let len = self.protected_ring.len();
        let mut fallback_idx: Option<usize> = None;
        for _ in 0..len.saturating_mul(2) {
            let idx = self.protected_hand % self.protected_ring.len();
            let key = self.protected_ring[idx];
            let Some(entry) = self.map.get(&key) else {
                self.protected_ring.swap_remove(idx);
                self.protected_hand = if self.protected_ring.is_empty() {
                    0
                } else {
                    idx % self.protected_ring.len()
                };
                return true;
            };
            if self.protected_bytes.saturating_sub(entry.size) < floor_bytes {
                self.protected_hand = (idx + 1) % self.protected_ring.len();
                continue;
            }
            if entry.ref_bit.swap(false, Ordering::Relaxed) {
                fallback_idx.get_or_insert(idx);
                self.protected_hand = (idx + 1) % self.protected_ring.len();
                continue;
            }
            let key = self.protected_ring.swap_remove(idx);
            if let Some(removed) = self.map.remove(&key) {
                self.protected_bytes = self.protected_bytes.saturating_sub(removed.size);
                self.used_bytes = self.used_bytes.saturating_sub(removed.size);
            }
            self.protected_hand = if self.protected_ring.is_empty() {
                0
            } else {
                idx % self.protected_ring.len()
            };
            return true;
        }
        if let Some(idx) = fallback_idx {
            let idx = idx % self.protected_ring.len();
            let key = self.protected_ring.swap_remove(idx);
            if let Some(removed) = self.map.remove(&key) {
                self.protected_bytes = self.protected_bytes.saturating_sub(removed.size);
                self.used_bytes = self.used_bytes.saturating_sub(removed.size);
            }
            self.protected_hand = if self.protected_ring.is_empty() {
                0
            } else {
                idx % self.protected_ring.len()
            };
            return true;
        }
        false
    }

    /// Reclaim one entry for governor pressure: ordinary payload entries are
    /// shed first, falling back to protected metadata only when ordinary is
    /// empty so governor caps remain strictly enforceable.
    fn clock_step_reclaim(&mut self) -> bool {
        self.clock_step_ordinary() || self.clock_step_protected()
    }

    /// Keep the governor reservation (when attached) sized to `used_bytes`;
    /// see [`PageCache::sync_governor`].
    fn sync_governor(&mut self) {
        if self.grant.is_none() {
            return;
        }
        loop {
            let denied = {
                let used = self.used_bytes;
                let grant = self.grant.as_mut().expect("checked above");
                grant.resize(used).is_err()
            };
            if !denied || !self.clock_step_reclaim() {
                break;
            }
        }
    }

    /// Governor entry point (S1E-003 step 2): evict at least `budget` bytes of
    /// reclaimable entries (ordinary payload first, protected metadata last),
    /// returning the bytes actually freed.
    pub fn evict_reclaimable(&mut self, budget: u64) -> u64 {
        let before = self.used_bytes;
        while before - self.used_bytes < budget && self.clock_step_reclaim() {}
        self.sync_governor();
        before - self.used_bytes
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }
}

#[derive(Clone)]
enum FlightState<V> {
    InProgress,
    Completed(V),
    Skipped,
    Failed,
}

struct FlightSlot<V> {
    state: parking_lot::Mutex<FlightState<V>>,
    cvar: parking_lot::Condvar,
}

type FlightShard<V> = parking_lot::Mutex<HashMap<[u8; 32], std::sync::Arc<FlightSlot<V>>>>;

struct LeaderGuard<'a, V: Clone> {
    shard: &'a FlightShard<V>,
    key: [u8; 32],
    slot: std::sync::Arc<FlightSlot<V>>,
    completed: bool,
}

impl<V: Clone> LeaderGuard<'_, V> {
    fn finish(mut self, outcome: FlightState<V>) {
        self.completed = true;
        {
            let mut map = self.shard.lock();
            if map
                .get(&self.key)
                .is_some_and(|cur| std::sync::Arc::ptr_eq(cur, &self.slot))
            {
                map.remove(&self.key);
            }
        }
        let mut state = self.slot.state.lock();
        *state = outcome;
        self.slot.cvar.notify_all();
    }
}

impl<V: Clone> Drop for LeaderGuard<'_, V> {
    fn drop(&mut self) {
        if !self.completed {
            {
                let mut map = self.shard.lock();
                if map
                    .get(&self.key)
                    .is_some_and(|cur| std::sync::Arc::ptr_eq(cur, &self.slot))
                {
                    map.remove(&self.key);
                }
            }
            let mut state = self.slot.state.lock();
            *state = FlightState::Failed;
            self.slot.cvar.notify_all();
        }
    }
}

/// Sharded, panic-safe, cancellation-aware single-flight coalescer for
/// immutable cold page decodes (Wave 2 P1.4).
///
/// Only one leader thread runs `compute` per in-flight key; concurrent cold
/// misses wait on a `Condvar` (polling caller cancellation/deadlines every
/// 5 ms) and receive a clone of the leader's decoded value (`coalesced = true`).
/// If the leader returns `Err` or unwinds on panic, every waiter wakes
/// immediately and runs one independent fallback so errors are never swallowed
/// and threads never deadlock.
pub struct SingleFlight<V: Clone> {
    shards: Vec<FlightShard<V>>,
    waiters_joined: std::sync::atomic::AtomicUsize,
}

impl<V: Clone> SingleFlight<V> {
    pub fn new(n_shards: usize) -> Self {
        let count = n_shards.max(1);
        let shards = (0..count)
            .map(|_| parking_lot::Mutex::new(HashMap::new()))
            .collect();
        Self {
            shards,
            waiters_joined: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn idx(&self, key: &[u8; 32]) -> usize {
        let h = u32::from_le_bytes([key[0], key[1], key[2], key[3]]);
        (h as usize) % self.shards.len()
    }

    /// Return `(value, coalesced)` where `coalesced == true` iff this caller
    /// waited on another thread's in-flight decode and reused its output.
    ///
    /// Waiters honor both an explicit `control` and any thread-local active
    /// [`crate::ExecutionControl`] scope, exiting within `<= 5 ms` on
    /// cancellation or deadline expiration without disturbing the leader.
    pub fn get_or_try_init<E: From<crate::MongrelError>>(
        &self,
        key: [u8; 32],
        control: Option<&crate::ExecutionControl>,
        mut try_cache_get: impl FnMut() -> Option<V>,
        mut peek_cache: impl FnMut() -> Option<V>,
        mut compute: impl FnMut() -> Result<Option<V>, E>,
    ) -> Result<(Option<V>, bool), E> {
        // Wave 2 v4 P1-04: honor BOTH an explicit `control` AND any active
        // thread-local `ExecutionControl` scope (so an explicit control can
        // never mask a cancelled or earlier-deadline TLS scope).
        let check_control = || -> Result<(), E> {
            if let Some(c) = control {
                c.checkpoint().map_err(E::from)?;
            }
            crate::ExecutionControl::current_checkpoint().map_err(E::from)
        };
        check_control()?;
        if let Some(val) = try_cache_get() {
            return Ok((Some(val), false));
        }
        let shard = &self.shards[self.idx(&key)];
        enum Role<V> {
            Leader(std::sync::Arc<FlightSlot<V>>),
            Waiter(std::sync::Arc<FlightSlot<V>>),
        }
        let role = {
            let mut map = shard.lock();
            if let Some(existing) = map.get(&key) {
                self.waiters_joined.fetch_add(1, Ordering::AcqRel);
                Role::Waiter(std::sync::Arc::clone(existing))
            } else {
                let slot = std::sync::Arc::new(FlightSlot {
                    state: parking_lot::Mutex::new(FlightState::InProgress),
                    cvar: parking_lot::Condvar::new(),
                });
                map.insert(key, std::sync::Arc::clone(&slot));
                Role::Leader(slot)
            }
        };
        match role {
            Role::Leader(slot) => {
                let guard = LeaderGuard {
                    shard,
                    key,
                    slot,
                    completed: false,
                };
                if let Some(val) = peek_cache() {
                    guard.finish(FlightState::Completed(val.clone()));
                    check_control()?;
                    return Ok((Some(val), false));
                }
                match compute() {
                    Ok(Some(val)) => {
                        guard.finish(FlightState::Completed(val.clone()));
                        check_control()?;
                        Ok((Some(val), false))
                    }
                    Ok(None) => {
                        guard.finish(FlightState::Skipped);
                        check_control()?;
                        Ok((None, false))
                    }
                    Err(err) => {
                        guard.finish(FlightState::Failed);
                        Err(err)
                    }
                }
            }
            Role::Waiter(slot) => {
                let outcome = {
                    let mut state = slot.state.lock();
                    while matches!(*state, FlightState::InProgress) {
                        check_control()?;
                        let wait = [
                            control.and_then(crate::ExecutionControl::remaining_duration),
                            crate::ExecutionControl::current_remaining_duration(),
                        ]
                        .into_iter()
                        .flatten()
                        .min()
                        .unwrap_or(std::time::Duration::from_millis(5))
                        .min(std::time::Duration::from_millis(5));
                        if wait.is_zero() {
                            check_control()?;
                        }
                        slot.cvar.wait_for(&mut state, wait);
                    }
                    state.clone()
                };
                match outcome {
                    FlightState::Completed(val) => {
                        check_control()?;
                        Ok((Some(val), true))
                    }
                    FlightState::Skipped => {
                        check_control()?;
                        Ok((None, false))
                    }
                    FlightState::Failed => {
                        check_control()?;
                        if let Some(val) = peek_cache() {
                            check_control()?;
                            return Ok((Some(val), false));
                        }
                        let val = compute()?;
                        check_control()?;
                        Ok((val, false))
                    }
                    FlightState::InProgress => unreachable!("condvar exited while InProgress"),
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn inflight_len(&self) -> usize {
        self.shards.iter().map(|s| s.lock().len()).sum()
    }

    /// Total number of callers that have joined an existing in-flight slot as
    /// waiters (used by deterministic concurrency diagnostics/tests).
    pub fn waiters_joined(&self) -> usize {
        self.waiters_joined.load(Ordering::Acquire)
    }
}

/// A sharded mutex wrapper for the page caches. Each key routes to one of `N`
/// independent shards (each with its own lock), so concurrent rayon workers
/// probing different keys rarely contend on the same lock. A `try_lock` that
/// fails under contention is counted as a try-lock-miss. (§5.8)
pub struct Sharded<T> {
    shards: Vec<parking_lot::Mutex<T>>,
    try_lock_misses: AtomicU64,
}

/// Default shard count — balances contention reduction against per-shard
/// overhead. Each shard gets `total_capacity / SHARDS` of the budget.
pub const CACHE_SHARDS: usize = 16;

impl<T> Sharded<T> {
    pub fn new(n_shards: usize, make: impl FnMut() -> T) -> Self {
        let mut make = make;
        let shards = (0..n_shards)
            .map(|_| parking_lot::Mutex::new(make()))
            .collect();
        Self {
            shards,
            try_lock_misses: AtomicU64::new(0),
        }
    }

    fn idx(&self, key: &[u8; 32]) -> usize {
        let h = u32::from_le_bytes([key[0], key[1], key[2], key[3]]);
        (h as usize) % self.shards.len()
    }

    pub fn try_lock(&self, key: &[u8; 32]) -> Option<parking_lot::MutexGuard<'_, T>> {
        match self.shards[self.idx(key)].try_lock() {
            Some(g) => Some(g),
            None => {
                self.try_lock_misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    pub fn lock(&self, key: &[u8; 32]) -> parking_lot::MutexGuard<'_, T> {
        self.shards[self.idx(key)].lock()
    }

    pub fn try_lock_misses(&self) -> u64 {
        self.try_lock_misses.load(Ordering::Relaxed)
    }
}

impl Sharded<PageCache> {
    pub fn stats(&self) -> CacheStats {
        let mut total = CacheStats::default();
        for s in &self.shards {
            let st = s.lock().stats();
            total.hits += st.hits;
            total.misses += st.misses;
        }
        total.try_lock_misses = self.try_lock_misses();
        total
    }

    pub fn reset_stats(&self) {
        for s in &self.shards {
            s.lock().reset_stats();
        }
        self.try_lock_misses.store(0, Ordering::Relaxed);
    }

    pub fn flush_to_disk(&self) {
        for s in &self.shards {
            s.lock().flush_to_disk();
        }
    }

    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.lock().len()).sum()
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Live bytes across all shards.
    pub fn used_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.lock().used_bytes()).sum()
    }

    /// Governor entry point (S1E-003 step 2): evict at least `budget` bytes
    /// across the shards (spread evenly over the remaining shards), returning
    /// the bytes actually freed.
    pub fn evict_reclaimable(&self, budget: u64) -> u64 {
        let n = self.shards.len() as u64;
        let mut freed = 0u64;
        for (i, shard) in self.shards.iter().enumerate() {
            if freed >= budget {
                break;
            }
            // Ceiling division: small budgets still reach the first shards.
            let left = n - i as u64;
            let target = (budget - freed).div_ceil(left);
            freed += shard.lock().evict_reclaimable(target);
        }
        freed
    }
}

impl crate::memory::Reclaimable for Sharded<PageCache> {
    fn evict_reclaimable(&self, budget: u64) -> u64 {
        <Sharded<PageCache>>::evict_reclaimable(self, budget)
    }

    fn reclaimable_bytes(&self) -> u64 {
        self.used_bytes()
    }
}

impl Sharded<DecodedPageCache> {
    pub fn stats(&self) -> CacheStats {
        let mut total = CacheStats::default();
        for s in &self.shards {
            let st = s.lock().stats();
            total.hits += st.hits;
            total.misses += st.misses;
        }
        total.try_lock_misses = self.try_lock_misses();
        total
    }

    pub fn reset_stats(&self) {
        for s in &self.shards {
            s.lock().reset_stats();
        }
        self.try_lock_misses.store(0, Ordering::Relaxed);
    }

    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.lock().len()).sum()
    }

    /// Live bytes across all shards.
    pub fn used_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.lock().used_bytes()).sum()
    }

    /// Governor entry point (S1E-003 step 2): evict at least `budget` bytes
    /// across the shards, returning the bytes actually freed.
    pub fn evict_reclaimable(&self, budget: u64) -> u64 {
        let n = self.shards.len() as u64;
        let mut freed = 0u64;
        for (i, shard) in self.shards.iter().enumerate() {
            if freed >= budget {
                break;
            }
            let left = n - i as u64;
            let target = (budget - freed).div_ceil(left);
            freed += shard.lock().evict_reclaimable(target);
        }
        freed
    }
}

impl crate::memory::Reclaimable for Sharded<DecodedPageCache> {
    fn evict_reclaimable(&self, budget: u64) -> u64 {
        <Sharded<DecodedPageCache>>::evict_reclaimable(self, budget)
    }

    fn reclaimable_bytes(&self) -> u64 {
        self.used_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn page(hash: [u8; 32], epoch: u64, data: &[u8]) -> CachedPage {
        CachedPage {
            committed_epoch: Epoch(epoch),
            content_hash: hash,
            bytes: bytes::Bytes::copy_from_slice(data),
        }
    }

    #[test]
    fn mvcc_visibility() {
        let mut cache = PageCache::new(1 << 20);
        let hash = [1u8; 32];
        cache.insert(page(hash, 3, b"v3"));
        // A snapshot at epoch 2 must not see the epoch-3 page.
        assert!(cache.get(&hash, Snapshot::at(Epoch(2))).is_none());
        // A snapshot at epoch 3 does.
        assert_eq!(
            cache.get(&hash, Snapshot::at(Epoch(3))),
            Some(bytes::Bytes::copy_from_slice(b"v3"))
        );
    }

    #[test]
    fn hit_miss_counters_track_lookups() {
        let mut cache = PageCache::new(1 << 20);
        let hash = [7u8; 32];
        cache.insert(page(hash, 1, b"v"));
        assert_eq!(
            cache.stats(),
            CacheStats {
                hits: 0,
                misses: 0,
                try_lock_misses: 0
            }
        );

        // Visible hit (get + try_get).
        assert!(cache.get(&hash, Snapshot::at(Epoch(1))).is_some());
        assert!(cache.try_get(&hash, Snapshot::at(Epoch(1))).is_some());
        // Absent key ⇒ miss; present-but-too-new entry ⇒ miss.
        assert!(cache.get(&[9u8; 32], Snapshot::at(Epoch(1))).is_none());
        assert!(cache.get(&hash, Snapshot::at(Epoch(0))).is_none());

        let s = cache.stats();
        assert_eq!(
            s,
            CacheStats {
                hits: 2,
                misses: 2,
                try_lock_misses: 0
            }
        );
        assert!((s.hit_rate() - 0.5).abs() < 1e-9);

        cache.reset_stats();
        assert_eq!(
            cache.stats(),
            CacheStats {
                hits: 0,
                misses: 0,
                try_lock_misses: 0
            }
        );
        assert_eq!(cache.stats().hit_rate(), 0.0);
    }

    #[test]
    fn content_addressed_replacement_ages_out_old() {
        let mut cache = PageCache::new(1 << 20);
        let hash_a = [1u8; 32];
        let hash_b = [2u8; 32];
        cache.insert(page(hash_a, 1, b"old"));
        cache.insert(page(hash_b, 1, b"new"));
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&hash_a, Snapshot::at(Epoch(1))).is_some());
    }

    #[test]
    fn capacity_eviction_removes_cold_first() {
        let mut cache = PageCache::new(10);
        cache.insert(page([1u8; 32], 1, b"0123456789")); // exactly 10 bytes
        assert_eq!(cache.used_bytes(), 10);
        cache.insert(page([2u8; 32], 1, b"x")); // over → evicts the cold first page
        assert_eq!(cache.used_bytes(), 1);
        assert!(cache.get(&[1u8; 32], Snapshot::at(Epoch(1))).is_none());
        assert!(cache.get(&[2u8; 32], Snapshot::at(Epoch(1))).is_some());
    }

    #[test]
    fn frequency_keeps_hot_pages_alive() {
        // Capacity for ~2 entries. Access A repeatedly; it should survive the
        // insertion of B and C while the cold ones are evicted.
        let mut cache = PageCache::new(2);
        let a = [10u8; 32];
        cache.insert(page(a, 1, b"A"));
        // Bump A's frequency so the clock hand gives it second chances.
        for _ in 0..5 {
            let _ = cache.get(&a, Snapshot::at(Epoch(1)));
        }
        cache.insert(page([20u8; 32], 1, b"B"));
        cache.insert(page([30u8; 32], 1, b"C"));
        // A is hot → should still be resident.
        assert!(
            cache.get(&a, Snapshot::at(Epoch(1))).is_some(),
            "hot page should survive eviction"
        );
    }

    #[test]
    fn persistent_cache_survives_restart() {
        let dir = tempdir().unwrap();
        let data = b"page-payload-1234";
        let hash = [42u8; 32];

        // First cache: insert + spill.
        {
            let mut cache = PageCache::new(1 << 20).with_persistence(dir.path().to_path_buf());
            cache.insert(page(hash, 5, data));
            cache.flush_to_disk();
        }
        // The backing file exists (named `<hex>.<epoch>`).
        let backing = dir.path().join(format!("{}.{}", hex_key(&hash), 5));
        assert!(backing.exists(), "cache file should be spilled");

        // Second cache (simulating reopen): loads the spilled page.
        let mut cache = PageCache::new(1 << 20).with_persistence(dir.path().to_path_buf());
        let got = cache.get(&hash, Snapshot::at(Epoch(u64::MAX)));
        assert_eq!(got, Some(bytes::Bytes::copy_from_slice(data)));
    }

    #[test]
    fn try_get_does_not_block() {
        let mut cache = PageCache::new(1 << 20);
        let hash = [7u8; 32];
        cache.insert(page(hash, 1, b"hi"));
        let got = cache.try_get(&hash, Snapshot::at(Epoch(1)));
        assert!(got.is_some());
        let miss = cache.try_get(&[8u8; 32], Snapshot::at(Epoch(1)));
        assert!(miss.is_none());
    }

    #[test]
    fn hot_eviction_storm_does_not_orphan_entries() {
        // Regression: when every entry is hot, the CLOCK fallback must evict the
        // slot it actually inspected (not an innocent neighbor), otherwise orphaned
        // entries accumulate and used_bytes drifts permanently above capacity.
        let mut cache = PageCache::new(6); // room for ~3 two-byte pages
        let mut next = 1u8;
        for _ in 0..200 {
            let key = [next; 32];
            cache.insert(page(key, 1, b"aa")); // 2 bytes each
                                               // Access the page repeatedly so it becomes hot (forces the fallback
                                               // path as the clock hand sweeps only-hot entries on later evictions).
            for _ in 0..4 {
                let _ = cache.get(&key, Snapshot::at(Epoch(1)));
            }
            next = next.wrapping_add(1);
        }
        // After many hot evictions, used_bytes must respect capacity (no orphan
        // drift) and every live ring slot must resolve to a map entry.
        assert!(
            cache.used_bytes() <= cache.capacity_bytes + 2, // +one page in flight
            "used_bytes {} leaked past capacity {}",
            cache.used_bytes(),
            cache.capacity_bytes
        );
        // Consistency: ring and map agree (no orphans either way).
        let mut ok = true;
        for k in &cache.ring {
            if !cache.map.contains_key(k) {
                ok = false;
            }
        }
        assert!(
            ok,
            "ring references a key absent from the map (orphan slot)"
        );
        assert_eq!(
            cache.ring.len(),
            cache.map.len(),
            "ring/map size mismatch (orphaned entries or slots)"
        );
    }

    #[test]
    fn decoded_cache_hit_miss_counters() {
        // Priority 14: the decoded-page cache reports hit/miss counts so a
        // repeat scan's decode-skip rate is observable.
        use crate::columnar::NativeColumn;
        let mut cache = DecodedPageCache::new(1 << 20);
        let key = [9u8; 32];
        cache.insert(
            key,
            std::sync::Arc::new(NativeColumn::Int64 {
                data: vec![1, 2, 3],
                validity: vec![],
            }),
        );
        // Two hits, one miss.
        assert!(cache.try_get(&key).is_some());
        assert!(cache.try_get(&key).is_some());
        assert!(cache.try_get(&[0u8; 32]).is_none());
        let s = cache.stats();
        assert_eq!(s.hits, 2);
        assert_eq!(s.misses, 1);
        assert!(s.hit_rate() > 0.66 && s.hit_rate() < 0.67);
        cache.reset_stats();
        assert_eq!(cache.stats(), CacheStats::default());
    }

    #[test]
    fn governor_attached_cache_reports_live_bytes() {
        use crate::memory::{GovernorConfig, MemoryClass, MemoryGovernor};
        let governor =
            MemoryGovernor::new(GovernorConfig::new(1 << 20).with_reserved_floor(0)).unwrap();
        let mut cache =
            PageCache::new(1 << 20).with_governor(governor.clone(), MemoryClass::PageCache);
        cache.insert(page([1u8; 32], 1, b"0123456789"));
        cache.insert(page([2u8; 32], 1, b"abcde"));
        // The governor's per-class accounting tracks the cache's live bytes.
        assert_eq!(governor.usage(MemoryClass::PageCache), 15);
        assert_eq!(cache.used_bytes(), 15);
        // Capacity eviction shrinks the grant too.
        let mut cache = PageCache::new(10).with_governor(governor.clone(), MemoryClass::PageCache);
        cache.insert(page([3u8; 32], 1, b"0123456789"));
        cache.insert(page([4u8; 32], 1, b"x"));
        assert_eq!(cache.used_bytes(), 1);
        assert_eq!(governor.usage(MemoryClass::PageCache), 16);
        // Dropping the cache releases its reservation.
        drop(cache);
        assert_eq!(governor.usage(MemoryClass::PageCache), 15);
    }

    #[test]
    fn governor_denial_sheds_coldest_entries() {
        use crate::memory::{GovernorConfig, MemoryClass, MemoryGovernor};
        // The governor is the binding constraint: 24 bytes node-wide, no
        // floor, while the cache's own capacity is huge.
        let governor = MemoryGovernor::new(GovernorConfig::new(24).with_reserved_floor(0)).unwrap();
        let mut cache =
            PageCache::new(1 << 20).with_governor(governor.clone(), MemoryClass::PageCache);
        for i in 0..8u8 {
            cache.insert(page([i; 32], 1, b"01234567")); // 8 bytes each
        }
        // The cache never exceeds what the governor granted (no OOM growth),
        // and the accounting is exact.
        assert!(cache.used_bytes() <= 24);
        assert_eq!(governor.usage(MemoryClass::PageCache), cache.used_bytes());
        // The coldest (first-inserted) pages were shed; recent ones survive.
        assert!(cache.get(&[7u8; 32], Snapshot::at(Epoch(1))).is_some());
    }

    #[test]
    fn evict_reclaimable_frees_budget_and_keeps_accounting() {
        use crate::memory::{GovernorConfig, MemoryClass, MemoryGovernor};
        let governor =
            MemoryGovernor::new(GovernorConfig::new(1 << 20).with_reserved_floor(0)).unwrap();
        let mut cache =
            PageCache::new(1 << 20).with_governor(governor.clone(), MemoryClass::PageCache);
        for i in 0..4u8 {
            cache.insert(page([i; 32], 1, b"0123456789")); // 10 bytes each
        }
        assert_eq!(governor.usage(MemoryClass::PageCache), 40);
        let freed = cache.evict_reclaimable(25);
        assert!(freed >= 25, "freed {freed}");
        assert_eq!(cache.used_bytes(), 40 - freed);
        assert_eq!(governor.usage(MemoryClass::PageCache), cache.used_bytes());
        // Evicting more than held frees everything and stays consistent.
        let remaining = cache.used_bytes();
        let freed = cache.evict_reclaimable(1 << 20);
        assert_eq!(freed, remaining);
        assert_eq!(cache.used_bytes(), 0);
        assert_eq!(governor.usage(MemoryClass::PageCache), 0);
    }

    #[test]
    fn decoded_cache_governor_reporting() {
        use crate::columnar::NativeColumn;
        use crate::memory::{GovernorConfig, MemoryClass, MemoryGovernor};
        let governor =
            MemoryGovernor::new(GovernorConfig::new(1 << 20).with_reserved_floor(0)).unwrap();
        let mut cache = DecodedPageCache::new(1 << 20)
            .with_governor(governor.clone(), MemoryClass::DecodedCache);
        cache.insert(
            [9u8; 32],
            std::sync::Arc::new(NativeColumn::Int64 {
                data: vec![1, 2, 3],
                validity: vec![],
            }),
        );
        assert_eq!(
            governor.usage(MemoryClass::DecodedCache),
            cache.used_bytes()
        );
        assert!(cache.used_bytes() > 0);
        let held = cache.used_bytes();
        let freed = cache.evict_reclaimable(u64::MAX);
        assert_eq!(freed, held);
        assert_eq!(cache.used_bytes(), 0);
        assert_eq!(governor.usage(MemoryClass::DecodedCache), 0);
    }

    #[test]
    fn oversized_entry_rejected_without_evicting_hot_entries() {
        use crate::memory::{GovernorConfig, MemoryClass, MemoryGovernor};

        let governor =
            MemoryGovernor::new(GovernorConfig::new(1 << 20).with_reserved_floor(0)).unwrap();
        let mut cache =
            PageCache::new(1024).with_governor(governor.clone(), MemoryClass::PageCache);

        let hot_a = [1u8; 32];
        let hot_b = [2u8; 32];
        cache.insert(page(hot_a, 1, &[0xAA; 400]));
        cache.insert(page(hot_b, 1, &[0xBB; 400]));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.used_bytes(), 800);
        assert_eq!(governor.usage(MemoryClass::PageCache), 800);
        assert_eq!(cache.capacity_bytes(), 1024);

        // Insert a 2048-byte entry (> capacity 1024): must be rejected without
        // evicting either hot entry or leaking governor bytes.
        let huge = [3u8; 32];
        cache.insert(page(huge, 1, &[0xCC; 2048]));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.used_bytes(), 800);
        assert_eq!(governor.usage(MemoryClass::PageCache), 800);
        assert!(cache.get(&huge, Snapshot::at(Epoch(1))).is_none());
        assert_eq!(
            cache.get(&hot_a, Snapshot::at(Epoch(1))).as_deref(),
            Some(&[0xAA; 400][..])
        );
        assert_eq!(
            cache.get(&hot_b, Snapshot::at(Epoch(1))).as_deref(),
            Some(&[0xBB; 400][..])
        );
    }

    #[test]
    fn page_cache_capacity_boundaries_exact_zero_and_oversized_replacement() {
        use crate::memory::{GovernorConfig, MemoryClass, MemoryGovernor};

        // 1. Exact-capacity admission succeeds cleanly.
        let governor =
            MemoryGovernor::new(GovernorConfig::new(1 << 20).with_reserved_floor(0)).unwrap();
        let mut cache = PageCache::new(512).with_governor(governor.clone(), MemoryClass::PageCache);
        let exact_key = [10u8; 32];
        cache.insert(page(exact_key, 1, &[0x11; 512]));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.used_bytes(), 512);
        assert_eq!(governor.usage(MemoryClass::PageCache), 512);
        assert_eq!(
            cache.get(&exact_key, Snapshot::at(Epoch(1))).as_deref(),
            Some(&[0x11; 512][..])
        );

        // 2. Oversized replacement of an EXISTING key preserves the existing
        //    resident entry and leaves byte/governor accounting untouched.
        cache.insert(page(exact_key, 2, &[0x22; 513]));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.used_bytes(), 512);
        assert_eq!(governor.usage(MemoryClass::PageCache), 512);
        assert_eq!(
            cache.get(&exact_key, Snapshot::at(Epoch(2))).as_deref(),
            Some(&[0x11; 512][..])
        );

        // 3. Zero-capacity cache rejects any non-empty page without corrupting
        //    accounting and admits zero-byte pages cleanly.
        let mut zero_cache = PageCache::new(0);
        let non_empty_key = [20u8; 32];
        zero_cache.insert(page(non_empty_key, 1, &[0x33; 1]));
        assert!(zero_cache.is_empty());
        assert_eq!(zero_cache.used_bytes(), 0);
        assert!(zero_cache
            .get(&non_empty_key, Snapshot::at(Epoch(1)))
            .is_none());

        let empty_key = [21u8; 32];
        zero_cache.insert(page(empty_key, 1, &[]));
        assert_eq!(zero_cache.len(), 1);
        assert_eq!(zero_cache.used_bytes(), 0);
        assert_eq!(
            zero_cache
                .get(&empty_key, Snapshot::at(Epoch(1)))
                .as_deref(),
            Some(&[][..])
        );
    }

    #[test]
    fn decoded_cache_protects_sys_metadata_from_large_ordinary_churn_and_respects_governor() {
        use crate::columnar::NativeColumn;
        use crate::memory::{GovernorConfig, MemoryClass, MemoryGovernor};

        let make_col = |bytes_len: usize| {
            std::sync::Arc::new(NativeColumn::Bytes {
                values: vec![0x5Au8; bytes_len],
                offsets: vec![0, bytes_len as u32],
                validity: vec![],
            })
        };

        let cap = 4096u64; // protected_budget = 1024 B
        let governor =
            MemoryGovernor::new(GovernorConfig::new(cap).with_reserved_floor(0)).unwrap();
        let mut cache =
            DecodedPageCache::new(cap).with_governor(governor.clone(), MemoryClass::DecodedCache);
        assert_eq!(cache.protected_budget_bytes(), 1024);

        // Insert 2 protected SYS_* pages (~300 B each, within 1024 B reserve).
        let sys_a = [0xA1u8; 32];
        let sys_b = [0xA2u8; 32];
        cache.insert_with_priority(sys_a, make_col(256), true);
        cache.insert_with_priority(sys_b, make_col(256), true);
        let protected_bytes = cache.protected_used_bytes();
        assert!(protected_bytes > 0 && protected_bytes <= cache.protected_budget_bytes());

        // Hammer cache with 30 large ordinary payload pages (1500 B each + one
        // 3900 B oversized-relative-to-ordinary-budget page): neither protected
        // SYS_* page may be evicted!
        for i in 0..30u8 {
            cache.insert_with_priority([i + 1; 32], make_col(1500), false);
        }
        cache.insert_with_priority([0xFE; 32], make_col(3900), false);

        assert!(
            cache.try_get(&sys_a).is_some(),
            "protected sys_a survived churn"
        );
        assert!(
            cache.try_get(&sys_b).is_some(),
            "protected sys_b survived churn"
        );
        assert!(cache.used_bytes() <= cap);
        assert_eq!(
            governor.usage(MemoryClass::DecodedCache),
            cache.used_bytes()
        );
        assert_eq!(
            cache.ordinary_ring.len() + cache.protected_ring.len(),
            cache.map.len()
        );

        // CLOCK ref_bit keeps a hot ordinary page alive over a cold ordinary page.
        let hot_ord = [0xB1u8; 32];
        let cold_ord = [0xB2u8; 32];
        let newcomer = [0xB3u8; 32];
        cache.evict_reclaimable(cache.ordinary_bytes);
        cache.insert_with_priority(hot_ord, make_col(1200), false);
        cache.insert_with_priority(cold_ord, make_col(1200), false);
        assert!(cache.try_get(&hot_ord).is_some(), "mark hot_ord referenced");
        cache.insert_with_priority(newcomer, make_col(1500), false);
        assert!(
            cache.try_get(&hot_ord).is_some(),
            "hot ordinary page got second chance"
        );
        assert!(cache.try_get(&sys_a).is_some());
        assert!(cache.try_get(&sys_b).is_some());

        // Sole oversized protected entry (> protected_budget) MUST NOT be
        // evicted down to 0 bytes by an ordinary payload insert (Wave 2 P2-01).
        let mut sole_cache = DecodedPageCache::new(cap); // protected_budget = 1024
        let sole_sys = [0xD1u8; 32];
        sole_cache.insert_with_priority(sole_sys, make_col(1600), true);
        assert!(sole_cache.protected_used_bytes() > sole_cache.protected_budget_bytes());
        // Ordinary 3000 B fits `cap - protected_budget` (3072) but would wipe
        // `sole_sys` to 0 bytes; must be rejected!
        sole_cache.insert_with_priority([0xD2u8; 32], make_col(3000), false);
        assert!(
            sole_cache.try_get(&sole_sys).is_some(),
            "sole oversized protected SYS_* page must never be wiped to 0 by ordinary churn"
        );
        // With a second protected entry (total ~2800 B), ordinary 2000 B trims
        // only one protected entry and keeps protected_used_bytes >= budget.
        let second_sys = [0xD3u8; 32];
        sole_cache.insert_with_priority(second_sys, make_col(1200), true);
        sole_cache.insert_with_priority([0xD4u8; 32], make_col(2000), false);
        assert!(
            sole_cache.protected_used_bytes() >= sole_cache.protected_budget_bytes(),
            "protected reservation floor must stay intact: {}",
            sole_cache.protected_used_bytes()
        );
        assert!(sole_cache.used_bytes() <= cap);

        // Wave 2 v3 P1-01: CLOCK second-chance on hot protected entry A (1600 B)
        // + cold protected entry B (1200 B) with cap = 4096, floor = 1024.
        // Evicting B leaves A (1600 B), so an ordinary 2800 B entry (1600+2800
        // = 4400 > 4096) MUST NOT overrun `capacity_bytes`, and replacing an
        // existing ordinary entry with an un-admittable 2800 B entry MUST
        // preserve the old entry rather than silently dropping it!
        let mut cap_cache = DecodedPageCache::new(cap);
        let prot_a = [0xE1u8; 32];
        let prot_b = [0xE2u8; 32];
        let ord_keep = [0xE3u8; 32];
        cap_cache.insert_with_priority(prot_a, make_col(1600), true);
        cap_cache.insert_with_priority(prot_b, make_col(1200), true);
        cap_cache.insert_with_priority(ord_keep, make_col(400), false);
        assert!(
            cap_cache.try_get(&prot_a).is_some(),
            "mark prot_a hot for CLOCK"
        );
        cap_cache.insert_with_priority([0xE4u8; 32], make_col(2800), false);
        assert!(
            cap_cache.used_bytes() <= cap,
            "cache used_bytes {} must NEVER exceed capacity {}",
            cap_cache.used_bytes(),
            cap
        );
        assert!(
            cap_cache.protected_used_bytes() >= cap_cache.protected_budget_bytes(),
            "protected floor {} must remain >= {}",
            cap_cache.protected_used_bytes(),
            cap_cache.protected_budget_bytes()
        );
        // Repeat replacement on an existing key `ord_keep` (500 B -> 2800 B):
        // old entry MUST be restored when replacement cannot fit within cap.
        let mut repl_cache = DecodedPageCache::new(cap);
        repl_cache.insert_with_priority(prot_a, make_col(1600), true);
        repl_cache.insert_with_priority(prot_b, make_col(1200), true);
        repl_cache.insert_with_priority(ord_keep, make_col(500), false);
        assert!(repl_cache.try_get(&prot_a).is_some());
        repl_cache.insert_with_priority(ord_keep, make_col(2800), false);
        assert!(repl_cache.used_bytes() <= cap);
        assert!(
            repl_cache.try_get(&ord_keep).is_some(),
            "displaced existing key must be restored when replacement does not fit"
        );

        // Governor reclamation evicts ordinary first, then protected when forced down to 0.
        let ord_before = cache.ordinary_bytes;
        assert!(ord_before > 0);
        let freed_ord = cache.evict_reclaimable(ord_before);
        assert!(freed_ord >= ord_before);
        assert!(
            cache.try_get(&sys_a).is_some(),
            "protected still resident after ordinary trim"
        );
        let remaining = cache.used_bytes();
        let freed_all = cache.evict_reclaimable(u64::MAX);
        assert_eq!(freed_all, remaining);
        assert_eq!(cache.used_bytes(), 0);
        assert_eq!(cache.protected_used_bytes(), 0);
        assert_eq!(governor.usage(MemoryClass::DecodedCache), 0);
    }

    #[test]
    fn sharded_wrapper_accepts_arbitrary_unbounded_types() {
        // Wave 2 P1-06: `pub struct Sharded<T>` must stay completely unbounded.
        let sharded: Sharded<HashMap<u32, u32>> = Sharded::new(4, HashMap::new);
        let key = [0x11u8; 32];
        sharded.lock(&key).insert(7, 42);
        assert_eq!(sharded.lock(&key).get(&7), Some(&42));
    }

    #[test]
    fn single_flight_coalesces_deterministically_and_honors_cancel_error_and_panic() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::{Arc, Condvar, Mutex};
        use std::time::Duration;

        struct SignalOnDrop(Arc<(Mutex<bool>, Condvar)>);
        impl SignalOnDrop {
            fn new(flag: Arc<(Mutex<bool>, Condvar)>) -> Self {
                Self(flag)
            }
            fn signal(&self) {
                let (l, cv) = &*self.0;
                *l.lock().unwrap_or_else(|e| e.into_inner()) = true;
                cv.notify_all();
            }
        }
        impl Drop for SignalOnDrop {
            fn drop(&mut self) {
                self.signal();
            }
        }

        let wait_flag = |flag: &Arc<(Mutex<bool>, Condvar)>, label: &str| {
            let (l, cv) = &**flag;
            let guard = l.lock().unwrap_or_else(|e| e.into_inner());
            let (guard, timeout) = cv
                .wait_timeout_while(guard, Duration::from_secs(10), |done| !*done)
                .unwrap_or_else(|e| e.into_inner());
            assert!(
                *guard && !timeout.timed_out(),
                "timed out after 10s waiting for {label}"
            );
        };

        let wait_until_waiters = |sf: &SingleFlight<Arc<Vec<u8>>>, target: usize| {
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while sf.waiters_joined() < target {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for {target} single-flight waiters (got {})",
                    sf.waiters_joined()
                );
                std::thread::yield_now();
            }
        };

        // 1. Deterministic 24-thread coalesce: leader holds on a bounded condvar
        //    until all 23 waiters are confirmed registered -> compute runs ONCE.
        let sf = Arc::new(SingleFlight::<Arc<Vec<u8>>>::new(CACHE_SHARDS));
        let compute_calls = Arc::new(AtomicUsize::new(0));
        let coalesced_count = Arc::new(AtomicUsize::new(0));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let release_guard = SignalOnDrop::new(Arc::clone(&release));
        let key = [0x42u8; 32];
        let handles: Vec<_> = (0..24)
            .map(|_| {
                let sf = Arc::clone(&sf);
                let compute_calls = Arc::clone(&compute_calls);
                let coalesced_count = Arc::clone(&coalesced_count);
                let release = Arc::clone(&release);
                std::thread::spawn(move || {
                    let (val, coalesced) = sf
                        .get_or_try_init::<crate::MongrelError>(
                            key,
                            None,
                            || None,
                            || None,
                            || {
                                compute_calls.fetch_add(1, Ordering::SeqCst);
                                let (lock, cvar) = &*release;
                                let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                                let (guard, timeout) = cvar
                                    .wait_timeout_while(guard, Duration::from_secs(10), |go| !*go)
                                    .unwrap_or_else(|e| e.into_inner());
                                assert!(*guard && !timeout.timed_out(), "leader release timed out");
                                Ok(Some(Arc::new(vec![7u8; 64])))
                            },
                        )
                        .expect("single-flight compute succeeds");
                    if coalesced {
                        coalesced_count.fetch_add(1, Ordering::SeqCst);
                    }
                    val.expect("value present")
                })
            })
            .collect();
        wait_until_waiters(&sf, 23);
        drop(release_guard);
        for h in handles {
            assert_eq!(h.join().unwrap().as_slice(), &[7u8; 64]);
        }
        assert_eq!(compute_calls.load(Ordering::SeqCst), 1);
        assert_eq!(coalesced_count.load(Ordering::SeqCst), 23);
        assert_eq!(sf.inflight_len(), 0);

        // 2. Waiter cancellation + deadline (both explicit & thread-local scope)
        //    wake cleanly WITHOUT cancelling the leader or healthy waiters (P1-04).
        let sf_cancel = Arc::new(SingleFlight::<Arc<Vec<u8>>>::new(CACHE_SHARDS));
        let cancel_key = [0x43u8; 32];
        let leader_entered = Arc::new((Mutex::new(false), Condvar::new()));
        let leader_release = Arc::new((Mutex::new(false), Condvar::new()));
        let leader_release_guard = SignalOnDrop::new(Arc::clone(&leader_release));
        let leader_in_compute = Arc::new(AtomicBool::new(false));
        let leader_handle = {
            let sf = Arc::clone(&sf_cancel);
            let entered = Arc::clone(&leader_entered);
            let rel = Arc::clone(&leader_release);
            let in_compute = Arc::clone(&leader_in_compute);
            std::thread::spawn(move || {
                // Signals `entered` even if leader fails/panics before compute.
                let _exit_signal = SignalOnDrop::new(Arc::clone(&entered));
                sf.get_or_try_init::<crate::MongrelError>(
                    cancel_key,
                    None,
                    || None,
                    || None,
                    || {
                        in_compute.store(true, Ordering::SeqCst);
                        {
                            let (l, cv) = &*entered;
                            *l.lock().unwrap_or_else(|e| e.into_inner()) = true;
                            cv.notify_all();
                        }
                        let (l, cv) = &*rel;
                        let guard = l.lock().unwrap_or_else(|e| e.into_inner());
                        let (guard, timeout) = cv
                            .wait_timeout_while(guard, Duration::from_secs(10), |go| !*go)
                            .unwrap_or_else(|e| e.into_inner());
                        assert!(
                            *guard && !timeout.timed_out(),
                            "cancel leader release timeout"
                        );
                        Ok(Some(Arc::new(vec![5u8; 32])))
                    },
                )
            })
        };
        wait_flag(&leader_entered, "sf_cancel leader entry");
        assert!(
            leader_in_compute.load(Ordering::SeqCst),
            "leader exited before entering single-flight compute"
        );
        let (explicit_tx, explicit_rx) = std::sync::mpsc::channel();
        let explicit_ctrl = crate::ExecutionControl::new(None);
        let explicit_waiter = {
            let sf = Arc::clone(&sf_cancel);
            let ctrl = explicit_ctrl.clone();
            std::thread::spawn(move || {
                let res = sf.get_or_try_init::<crate::MongrelError>(
                    cancel_key,
                    Some(&ctrl),
                    || None,
                    || None,
                    || unreachable!("waiter should not become leader"),
                );
                let _ = explicit_tx.send(res);
            })
        };
        let (tls_tx, tls_rx) = std::sync::mpsc::channel();
        let tls_ctrl = crate::ExecutionControl::new(None);
        let tls_waiter = {
            let sf = Arc::clone(&sf_cancel);
            let ctrl = tls_ctrl.clone();
            std::thread::spawn(move || {
                let _scope = crate::ExecutionControl::enter_opt(Some(&ctrl));
                let res = sf.get_or_try_init::<crate::MongrelError>(
                    cancel_key,
                    None,
                    || None,
                    || None,
                    || unreachable!("waiter should not become leader"),
                );
                let _ = tls_tx.send(res);
            })
        };
        // Wave 2 v4 P1-04: explicit non-cancelled control MUST NOT mask an
        // active cancelled TLS scope OR an earlier TLS deadline!
        let (both_cancel_tx, both_cancel_rx) = std::sync::mpsc::channel();
        let both_explicit_ctrl = crate::ExecutionControl::with_timeout(Duration::from_secs(60));
        let both_tls_ctrl = crate::ExecutionControl::new(None);
        let both_cancel_waiter = {
            let sf = Arc::clone(&sf_cancel);
            let e_ctrl = both_explicit_ctrl.clone();
            let t_ctrl = both_tls_ctrl.clone();
            std::thread::spawn(move || {
                let _scope = crate::ExecutionControl::enter_opt(Some(&t_ctrl));
                let res = sf.get_or_try_init::<crate::MongrelError>(
                    cancel_key,
                    Some(&e_ctrl),
                    || None,
                    || None,
                    || unreachable!("combined waiter should not become leader"),
                );
                let _ = both_cancel_tx.send(res);
            })
        };
        let healthy_waiter = {
            let sf = Arc::clone(&sf_cancel);
            std::thread::spawn(move || {
                sf.get_or_try_init::<crate::MongrelError>(
                    cancel_key,
                    None,
                    || None,
                    || None,
                    || unreachable!("healthy waiter should coalesce"),
                )
            })
        };
        // Wave 2 v4 P2-02: register all 4 non-deadline waiters deterministically
        // first, then test deadline waiters using bounded channel waits without
        // racing a short timeout against `wait_until_waiters` (and always
        // release `leader_release_guard` before calling `.join()`!).
        wait_until_waiters(&sf_cancel, 4);
        let (dl_tx, dl_rx) = std::sync::mpsc::channel();
        let deadline_waiter = {
            let sf = Arc::clone(&sf_cancel);
            std::thread::spawn(move || {
                let deadline_ctrl =
                    crate::ExecutionControl::with_timeout(Duration::from_millis(30));
                let res = sf.get_or_try_init::<crate::MongrelError>(
                    cancel_key,
                    Some(&deadline_ctrl),
                    || None,
                    || None,
                    || unreachable!("waiter should not become leader"),
                );
                let _ = dl_tx.send(res);
            })
        };
        let (both_dl_tx, both_dl_rx) = std::sync::mpsc::channel();
        let both_deadline_waiter = {
            let sf = Arc::clone(&sf_cancel);
            std::thread::spawn(move || {
                let long_explicit = crate::ExecutionControl::with_timeout(Duration::from_secs(60));
                let short_tls = crate::ExecutionControl::with_timeout(Duration::from_millis(30));
                let _scope = crate::ExecutionControl::enter_opt(Some(&short_tls));
                let res = sf.get_or_try_init::<crate::MongrelError>(
                    cancel_key,
                    Some(&long_explicit),
                    || None,
                    || None,
                    || unreachable!("combined deadline waiter should not become leader"),
                );
                let _ = both_dl_tx.send(res);
            })
        };
        explicit_ctrl.cancel(crate::CancellationReason::ClientRequest);
        tls_ctrl.cancel(crate::CancellationReason::ClientRequest);
        both_tls_ctrl.cancel(crate::CancellationReason::ClientRequest);

        let explicit_res = explicit_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("explicit waiter timed out while leader held");
        let tls_res = tls_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("tls waiter timed out while leader held");
        let both_cancel_res = both_cancel_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("explicit+tls waiter timed out while leader held");
        let dl_res = dl_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("deadline waiter timed out while leader held");
        let both_dl_res = both_dl_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("explicit(60s)+tls(30ms) waiter timed out while leader held");

        // Release the leader BEFORE joining any threads so no thread can hang.
        drop(leader_release_guard);
        explicit_waiter.join().unwrap();
        tls_waiter.join().unwrap();
        both_cancel_waiter.join().unwrap();
        deadline_waiter.join().unwrap();
        both_deadline_waiter.join().unwrap();
        assert!(matches!(explicit_res, Err(crate::MongrelError::Cancelled)));
        assert!(matches!(tls_res, Err(crate::MongrelError::Cancelled)));
        assert!(matches!(
            both_cancel_res,
            Err(crate::MongrelError::Cancelled)
        ));
        assert!(matches!(dl_res, Err(crate::MongrelError::DeadlineExceeded)));
        assert!(matches!(
            both_dl_res,
            Err(crate::MongrelError::DeadlineExceeded)
        ));
        assert_eq!(
            leader_handle.join().unwrap().unwrap().0.unwrap().as_slice(),
            &[5u8; 32]
        );
        let (h_val, h_coalesced) = healthy_waiter.join().unwrap().unwrap();
        assert!(h_coalesced);
        assert_eq!(h_val.unwrap().as_slice(), &[5u8; 32]);
        assert_eq!(sf_cancel.inflight_len(), 0);

        // 3. Deterministic leader error: 7 waiters register before leader fails.
        let sf_err = Arc::new(SingleFlight::<Arc<Vec<u8>>>::new(CACHE_SHARDS));
        let err_release = Arc::new((Mutex::new(false), Condvar::new()));
        let err_release_guard = SignalOnDrop::new(Arc::clone(&err_release));
        let err_key = [0x99u8; 32];
        let err_handles: Vec<_> = (0..8)
            .map(|_| {
                let sf = Arc::clone(&sf_err);
                let rel = Arc::clone(&err_release);
                std::thread::spawn(move || {
                    sf.get_or_try_init::<crate::MongrelError>(
                        err_key,
                        None,
                        || None,
                        || None,
                        || {
                            let (l, cv) = &*rel;
                            let guard = l.lock().unwrap_or_else(|e| e.into_inner());
                            let (guard, timeout) = cv
                                .wait_timeout_while(guard, Duration::from_secs(10), |go| !*go)
                                .unwrap_or_else(|e| e.into_inner());
                            assert!(*guard && !timeout.timed_out(), "err leader release timeout");
                            Err(crate::MongrelError::InvalidArgument("corrupt page".into()))
                        },
                    )
                })
            })
            .collect();
        wait_until_waiters(&sf_err, 7);
        drop(err_release_guard);
        for h in err_handles {
            assert!(matches!(
                h.join().unwrap(),
                Err(crate::MongrelError::InvalidArgument(_))
            ));
        }
        assert_eq!(sf_err.inflight_len(), 0);

        // 4. Deterministic leader panic: waiter joins before leader unwinds,
        //    wakes cleanly without deadlock, and recovers via fallback.
        let sf_panic = Arc::new(SingleFlight::<Arc<Vec<u8>>>::new(CACHE_SHARDS));
        let panic_key = [0x77u8; 32];
        let panic_entered = Arc::new((Mutex::new(false), Condvar::new()));
        let panic_release = Arc::new((Mutex::new(false), Condvar::new()));
        let panic_release_guard = SignalOnDrop::new(Arc::clone(&panic_release));
        let panic_in_compute = Arc::new(AtomicBool::new(false));
        let leader = {
            let sf = Arc::clone(&sf_panic);
            let entered = Arc::clone(&panic_entered);
            let rel = Arc::clone(&panic_release);
            let in_compute = Arc::clone(&panic_in_compute);
            std::thread::spawn(move || {
                let _exit_signal = SignalOnDrop::new(Arc::clone(&entered));
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = sf.get_or_try_init::<crate::MongrelError>(
                        panic_key,
                        None,
                        || None,
                        || None,
                        || {
                            in_compute.store(true, Ordering::SeqCst);
                            {
                                let (l, cv) = &*entered;
                                *l.lock().unwrap_or_else(|e| e.into_inner()) = true;
                                cv.notify_all();
                            }
                            let (l, cv) = &*rel;
                            let guard = l.lock().unwrap_or_else(|e| e.into_inner());
                            let (guard, timeout) = cv
                                .wait_timeout_while(guard, Duration::from_secs(10), |go| !*go)
                                .unwrap_or_else(|e| e.into_inner());
                            assert!(
                                *guard && !timeout.timed_out(),
                                "panic leader release timeout"
                            );
                            panic!("simulated leader panic");
                        },
                    );
                }))
            })
        };
        wait_flag(&panic_entered, "sf_panic leader entry");
        assert!(
            panic_in_compute.load(Ordering::SeqCst),
            "panic leader exited before entering compute"
        );
        let waiter = {
            let sf = Arc::clone(&sf_panic);
            std::thread::spawn(move || {
                sf.get_or_try_init::<crate::MongrelError>(
                    panic_key,
                    None,
                    || None,
                    || None,
                    || Ok(Some(Arc::new(vec![9u8; 16]))),
                )
            })
        };
        wait_until_waiters(&sf_panic, 1);
        drop(panic_release_guard);
        let waiter_res = waiter.join().unwrap().expect("waiter recovers after panic");
        assert_eq!(waiter_res.0.unwrap().as_slice(), &[9u8; 16]);
        assert!(leader.join().unwrap().is_err(), "leader panic observed");
        assert_eq!(sf_panic.inflight_len(), 0);

        // 5. Deterministic bypass (`Ok(None)`) wakes waiters with `(None, false)`.
        let sf_skip = Arc::new(SingleFlight::<Arc<Vec<u8>>>::new(CACHE_SHARDS));
        let skip_key = [0x55u8; 32];
        let skip_release = Arc::new((Mutex::new(false), Condvar::new()));
        let skip_release_guard = SignalOnDrop::new(Arc::clone(&skip_release));
        let skip_handles: Vec<_> = (0..4)
            .map(|_| {
                let sf = Arc::clone(&sf_skip);
                let rel = Arc::clone(&skip_release);
                std::thread::spawn(move || {
                    sf.get_or_try_init::<crate::MongrelError>(
                        skip_key,
                        None,
                        || None,
                        || None,
                        || {
                            let (l, cv) = &*rel;
                            let guard = l.lock().unwrap_or_else(|e| e.into_inner());
                            let (guard, timeout) = cv
                                .wait_timeout_while(guard, Duration::from_secs(10), |go| !*go)
                                .unwrap_or_else(|e| e.into_inner());
                            assert!(
                                *guard && !timeout.timed_out(),
                                "skip leader release timeout"
                            );
                            Ok(None)
                        },
                    )
                })
            })
            .collect();
        wait_until_waiters(&sf_skip, 3);
        drop(skip_release_guard);
        for h in skip_handles {
            assert!(matches!(h.join().unwrap(), Ok((None, false))));
        }
        assert_eq!(sf_skip.inflight_len(), 0);

        // 6. Wave 2 v3 P1-04: cancelled ExecutionControl MUST return
        //    `Err(Cancelled)` even on an immediate warm cache hit OR when
        //    cancelled concurrently with `Completed` / `Skipped` wake.
        let sf_cancelled = Arc::new(SingleFlight::<Arc<Vec<u8>>>::new(CACHE_SHARDS));
        let pre_ctrl = crate::ExecutionControl::new(None);
        pre_ctrl.cancel(crate::CancellationReason::ClientRequest);
        let warm_hit_explicit = sf_cancelled.get_or_try_init::<crate::MongrelError>(
            [0x61u8; 32],
            Some(&pre_ctrl),
            || Some(Arc::new(vec![1u8; 8])),
            || None,
            || unreachable!("pre-cancelled hit must not compute"),
        );
        assert!(matches!(
            warm_hit_explicit,
            Err(crate::MongrelError::Cancelled)
        ));
        {
            let _scope = crate::ExecutionControl::enter_opt(Some(&pre_ctrl));
            let warm_hit_tls = sf_cancelled.get_or_try_init::<crate::MongrelError>(
                [0x62u8; 32],
                None,
                || Some(Arc::new(vec![2u8; 8])),
                || None,
                || unreachable!("pre-cancelled TLS hit must not compute"),
            );
            assert!(matches!(warm_hit_tls, Err(crate::MongrelError::Cancelled)));
            // Explicit non-cancelled control MUST NOT mask cancelled TLS on cache hit either.
            let active_explicit = crate::ExecutionControl::new(None);
            let warm_hit_both = sf_cancelled.get_or_try_init::<crate::MongrelError>(
                [0x65u8; 32],
                Some(&active_explicit),
                || Some(Arc::new(vec![3u8; 8])),
                || None,
                || unreachable!("explicit+cancelled TLS hit must not compute"),
            );
            assert!(matches!(warm_hit_both, Err(crate::MongrelError::Cancelled)));
        }
        // Cancel waiter right before leader finishes with `Completed` and `Skipped`.
        for (tag, return_some) in [(0x63u8, true), (0x64u8, false)] {
            let sf_race = Arc::new(SingleFlight::<Arc<Vec<u8>>>::new(CACHE_SHARDS));
            let race_key = [tag; 32];
            let entered = Arc::new((Mutex::new(false), Condvar::new()));
            let rel = Arc::new((Mutex::new(false), Condvar::new()));
            let rel_guard = SignalOnDrop::new(Arc::clone(&rel));
            let leader = {
                let sf = Arc::clone(&sf_race);
                let entered = Arc::clone(&entered);
                let rel = Arc::clone(&rel);
                std::thread::spawn(move || {
                    let _exit = SignalOnDrop::new(Arc::clone(&entered));
                    sf.get_or_try_init::<crate::MongrelError>(
                        race_key,
                        None,
                        || None,
                        || None,
                        || {
                            {
                                let (l, cv) = &*entered;
                                *l.lock().unwrap_or_else(|e| e.into_inner()) = true;
                                cv.notify_all();
                            }
                            let (l, cv) = &*rel;
                            let guard = l.lock().unwrap_or_else(|e| e.into_inner());
                            let (guard, timeout) = cv
                                .wait_timeout_while(guard, Duration::from_secs(10), |go| !*go)
                                .unwrap_or_else(|e| e.into_inner());
                            assert!(*guard && !timeout.timed_out());
                            Ok(return_some.then(|| Arc::new(vec![tag; 8])))
                        },
                    )
                })
            };
            wait_flag(&entered, "p1-04 race leader");
            let w_ctrl = crate::ExecutionControl::new(None);
            let waiter = {
                let sf = Arc::clone(&sf_race);
                let ctrl = w_ctrl.clone();
                std::thread::spawn(move || {
                    sf.get_or_try_init::<crate::MongrelError>(
                        race_key,
                        Some(&ctrl),
                        || None,
                        || None,
                        || unreachable!("waiter should not compute"),
                    )
                })
            };
            wait_until_waiters(&sf_race, 1);
            // Cancel and immediately complete the leader so even if the waiter
            // wakes on `Completed`/`Skipped` instead of the 5ms poll, it MUST
            // observe `Err(Cancelled)` rather than returning `Ok`.
            w_ctrl.cancel(crate::CancellationReason::ClientRequest);
            drop(rel_guard);
            assert!(matches!(
                waiter.join().unwrap(),
                Err(crate::MongrelError::Cancelled)
            ));
            let _ = leader.join().unwrap().unwrap();
        }

        // Wave 2 v5 P2-01: leader cancelled mid-compute STILL publishes
        // `Completed` for healthy coalesced waiters, then returns `Err(Cancelled)`
        // to the cancelled leader itself.
        {
            let sf_lcancel = Arc::new(SingleFlight::<Arc<Vec<u8>>>::new(CACHE_SHARDS));
            let lkey = [0x66u8; 32];
            let l_ctrl = crate::ExecutionControl::new(None);
            let entered = Arc::new((Mutex::new(false), Condvar::new()));
            let rel = Arc::new((Mutex::new(false), Condvar::new()));
            let rel_guard = SignalOnDrop::new(Arc::clone(&rel));
            let leader = {
                let sf = Arc::clone(&sf_lcancel);
                let ctrl = l_ctrl.clone();
                let entered = Arc::clone(&entered);
                let rel = Arc::clone(&rel);
                std::thread::spawn(move || {
                    let _exit = SignalOnDrop::new(Arc::clone(&entered));
                    sf.get_or_try_init::<crate::MongrelError>(
                        lkey,
                        Some(&ctrl),
                        || None,
                        || None,
                        || {
                            {
                                let (l, cv) = &*entered;
                                *l.lock().unwrap_or_else(|e| e.into_inner()) = true;
                                cv.notify_all();
                            }
                            let (l, cv) = &*rel;
                            let guard = l.lock().unwrap_or_else(|e| e.into_inner());
                            let (guard, timeout) = cv
                                .wait_timeout_while(guard, Duration::from_secs(10), |go| !*go)
                                .unwrap_or_else(|e| e.into_inner());
                            assert!(*guard && !timeout.timed_out());
                            Ok(Some(Arc::new(vec![0xABu8; 16])))
                        },
                    )
                })
            };
            wait_flag(&entered, "p2-01 leader cancel mid-compute");
            let healthy = {
                let sf = Arc::clone(&sf_lcancel);
                std::thread::spawn(move || {
                    sf.get_or_try_init::<crate::MongrelError>(
                        lkey,
                        None,
                        || None,
                        || None,
                        || unreachable!("healthy waiter should coalesce"),
                    )
                })
            };
            wait_until_waiters(&sf_lcancel, 1);
            l_ctrl.cancel(crate::CancellationReason::ClientRequest);
            drop(rel_guard);
            assert!(matches!(
                leader.join().unwrap(),
                Err(crate::MongrelError::Cancelled)
            ));
            let (h_val, h_coalesced) = healthy.join().unwrap().unwrap();
            assert!(h_coalesced);
            assert_eq!(h_val.unwrap().as_slice(), &[0xABu8; 16]);
            assert_eq!(sf_lcancel.inflight_len(), 0);
        }
    }
}
