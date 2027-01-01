//! Incremental BM25 over retained document versions.

use crate::epoch::{Epoch, Snapshot, VersionStamp};
use crate::index::analyzer::{analyze_text, AnalyzerConfig};
use crate::rowid::RowId;
use mongreldb_types::hlc::HlcTimestamp;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// BM25 scoring and analyzer options.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bm25Options {
    #[serde(default = "default_k1")]
    pub k1: f32,
    #[serde(default = "default_b")]
    pub b: f32,
    #[serde(default)]
    pub analyzer: AnalyzerConfig,
}

fn default_k1() -> f32 {
    1.2
}

fn default_b() -> f32 {
    0.75
}

impl Default for Bm25Options {
    fn default() -> Self {
        Self {
            k1: default_k1(),
            b: default_b(),
            analyzer: AnalyzerConfig::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct PersistedBm25Doc {
    serial: usize,
    row_id: u64,
    epoch: u64,
    commit_ts: Option<HlcTimestamp>,
    len: u32,
}

impl From<Document> for PersistedBm25Doc {
    fn from(doc: Document) -> Self {
        Self {
            serial: doc.serial,
            row_id: doc.row_id.0,
            epoch: doc.stamp.epoch.0,
            commit_ts: doc.stamp.commit_ts,
            len: doc.len,
        }
    }
}

impl From<PersistedBm25Doc> for Document {
    fn from(doc: PersistedBm25Doc) -> Self {
        Self {
            serial: doc.serial,
            row_id: RowId(doc.row_id),
            stamp: VersionStamp {
                epoch: Epoch(doc.epoch),
                commit_ts: doc.commit_ts,
            },
            len: doc.len,
        }
    }
}

type PersistedBm25Posting = (String, i64, Vec<(u32, u32)>);

/// Serializable checkpoint snapshot of a [`Bm25Index`] preserving exact corpus
/// totals, posting lists, and versioned history across restarts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bm25Snapshot {
    options: Bm25Options,
    documents: Vec<PersistedBm25Doc>,
    postings: Vec<PersistedBm25Posting>,
    latest: Vec<(u64, PersistedBm25Doc, Vec<u32>)>,
    revisions: Vec<(u64, PersistedBm25Doc, Vec<PersistedBm25Doc>)>,
    totals: Vec<(u64, Option<HlcTimestamp>, usize, u64)>,
    live: (usize, u64),
    next_serial: usize,
}

#[derive(Clone, Copy)]
struct Document {
    serial: usize,
    row_id: RowId,
    stamp: VersionStamp,
    len: u32,
}

#[derive(Clone, Default)]
struct Postings {
    df_delta: i64,
    entries: Vec<(usize, u32)>,
}

#[derive(Clone)]
struct History {
    head: Document,
    versions: Vec<Document>,
}

/// Snapshot identity used to accumulate BM25 corpus totals.
type Bm25SnapshotKey = (Epoch, Option<HlcTimestamp>);
/// Live document count and summed token length for one snapshot.
type Bm25CorpusStats = (usize, u64);
type Bm25Totals = Arc<HashMap<Bm25SnapshotKey, Bm25CorpusStats>>;

#[derive(Clone, Default)]
pub(crate) struct Bm25Layer {
    postings: HashMap<Arc<str>, Postings>,
    documents: Vec<Document>,
    latest: HashMap<RowId, (Document, Vec<Arc<str>>)>,
}

/// Sealed layers share immutable postings. Only rows with multiple versions
/// need a winner lookup; a bulk insert contributes one corpus delta.
#[derive(Clone)]
pub struct Bm25Index {
    options: Bm25Options,
    frozen: Vec<Arc<Bm25Layer>>,
    active: Bm25Layer,
    revisions: Arc<HashMap<RowId, History>>,
    totals: Bm25Totals,
    live: Bm25CorpusStats,
    next_serial: usize,
}

impl Bm25Index {
    pub fn new() -> Self {
        Self::with_options(Bm25Options::default())
    }

    pub fn with_options(options: Bm25Options) -> Self {
        Self {
            options,
            frozen: Vec::new(),
            active: Bm25Layer::default(),
            revisions: Arc::default(),
            totals: Arc::default(),
            live: (0, 0),
            next_serial: 0,
        }
    }

    pub fn options(&self) -> &Bm25Options {
        &self.options
    }

    pub fn is_empty(&self) -> bool {
        self.next_serial == 0
    }

    /// Capture a compact, self-contained checkpoint snapshot of this BM25 index.
    pub fn snapshot(&self) -> Bm25Snapshot {
        let mut documents: Vec<PersistedBm25Doc> = Vec::new();
        let mut latest_map: HashMap<RowId, (Document, Vec<Arc<str>>)> = HashMap::new();
        let mut postings_map: HashMap<Arc<str>, Postings> = HashMap::new();
        for layer in self.layers() {
            let base = documents.len();
            documents.extend(layer.documents.iter().copied().map(PersistedBm25Doc::from));
            for (&rid, entry) in &layer.latest {
                latest_map.insert(rid, entry.clone());
            }
            for (term, list) in &layer.postings {
                let dest = postings_map.entry(term.clone()).or_default();
                dest.df_delta += list.df_delta;
                dest.entries
                    .extend(list.entries.iter().map(|&(slot, tf)| (base + slot, tf)));
            }
        }
        let mut term_list: Vec<(Arc<str>, Postings)> = postings_map.into_iter().collect();
        term_list.sort_unstable_by(|a, b| a.0.as_ref().cmp(b.0.as_ref()));
        let mut term_to_id: HashMap<Arc<str>, u32> = HashMap::with_capacity(term_list.len());
        let mut postings = Vec::with_capacity(term_list.len());
        for (idx, (term, list)) in term_list.into_iter().enumerate() {
            term_to_id.insert(term.clone(), idx as u32);
            let entries: Vec<(u32, u32)> = list
                .entries
                .into_iter()
                .map(|(slot, tf)| (slot as u32, tf))
                .collect();
            postings.push((term.to_string(), list.df_delta, entries));
        }
        let mut latest = Vec::with_capacity(latest_map.len());
        for (rid, (doc, keys)) in latest_map {
            let key_ids: Vec<u32> = keys
                .iter()
                .filter_map(|k| term_to_id.get(k).copied())
                .collect();
            latest.push((rid.0, PersistedBm25Doc::from(doc), key_ids));
        }
        let revisions: Vec<(u64, PersistedBm25Doc, Vec<PersistedBm25Doc>)> = self
            .revisions
            .iter()
            .map(|(rid, hist)| {
                (
                    rid.0,
                    PersistedBm25Doc::from(hist.head),
                    hist.versions
                        .iter()
                        .copied()
                        .map(PersistedBm25Doc::from)
                        .collect(),
                )
            })
            .collect();
        let totals: Vec<(u64, Option<HlcTimestamp>, usize, u64)> = self
            .totals
            .iter()
            .map(|(&(epoch, ts), &(count, len))| (epoch.0, ts, count, len))
            .collect();
        Bm25Snapshot {
            options: self.options.clone(),
            documents,
            postings,
            latest,
            revisions,
            totals,
            live: self.live,
            next_serial: self.next_serial,
        }
    }

    /// Reconstruct a [`Bm25Index`] from a persisted [`Bm25Snapshot`], validating
    /// options compatibility and all internal document, posting, revision,
    /// live-counter, and corpus-total invariants fail-closed.
    pub fn try_from_snapshot(
        snap: Bm25Snapshot,
        expected: Option<&Bm25Options>,
    ) -> crate::Result<Self> {
        use std::collections::HashSet;
        if let Some(exp) = expected {
            if &snap.options != exp {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint options mismatch".into(),
                ));
            }
        }
        let doc_len = snap.documents.len();
        let documents: Vec<Document> = snap.documents.into_iter().map(Document::from).collect();

        // 1. Validate document serials, compute canonical per-RowId winner/history
        //    and expected corpus totals from the canonical `documents` list.
        let mut seen_serials: HashSet<usize> = HashSet::with_capacity(doc_len);
        let mut max_serial = 0usize;
        let mut docs_by_rid: HashMap<RowId, Vec<(usize, Document)>> = HashMap::new();
        let mut expected_totals: HashMap<Bm25SnapshotKey, Bm25CorpusStats> = HashMap::new();
        for (slot, &doc) in documents.iter().enumerate() {
            if doc.serial == 0 || doc.serial > snap.next_serial || !seen_serials.insert(doc.serial)
            {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint document serial invalid or duplicate".into(),
                ));
            }
            max_serial = max_serial.max(doc.serial);
            docs_by_rid.entry(doc.row_id).or_default().push((slot, doc));
            if doc.len != 0 {
                let entry = expected_totals
                    .entry((doc.stamp.epoch, doc.stamp.commit_ts))
                    .or_default();
                entry.0 += 1;
                entry.1 += u64::from(doc.len);
            }
        }
        if doc_len == 0 && snap.next_serial != 0 {
            return Err(crate::MongrelError::InvalidArgument(
                "bm25 checkpoint empty documents with non-zero next_serial".into(),
            ));
        }
        if max_serial > snap.next_serial {
            return Err(crate::MongrelError::InvalidArgument(
                "bm25 checkpoint next_serial smaller than max document serial".into(),
            ));
        }

        // Determine canonical winning (slot, Document) per RowId following `insert_version`.
        let mut expected_head_by_rid: HashMap<RowId, (usize, Document)> =
            HashMap::with_capacity(docs_by_rid.len());
        let mut head_slots: HashSet<usize> = HashSet::with_capacity(docs_by_rid.len());
        for (&rid, list) in &docs_by_rid {
            let mut ordered: Vec<(usize, Document)> = list.clone();
            ordered.sort_unstable_by_key(|(_, d)| d.serial);
            let mut winner = ordered[0];
            for &(slot, doc) in &ordered[1..] {
                if !winner.1.stamp.is_newer_than(doc.stamp) {
                    winner = (slot, doc);
                }
            }
            head_slots.insert(winner.0);
            expected_head_by_rid.insert(rid, winner);
        }

        // 2. Validate postings: unique terms, positive tf, unique in-bounds slots,
        //    exact live df_delta, and per-slot term-id membership.
        let term_count = snap.postings.len();
        let mut id_to_term: Vec<Arc<str>> = Vec::with_capacity(term_count);
        let mut postings: HashMap<Arc<str>, Postings> = HashMap::with_capacity(term_count);
        let mut slot_term_ids: Vec<Vec<u32>> = vec![Vec::new(); doc_len];
        for (tid_idx, (term_s, df_delta, raw_entries)) in snap.postings.into_iter().enumerate() {
            let tid = u32::try_from(tid_idx).map_err(|_| {
                crate::MongrelError::InvalidArgument("bm25 checkpoint term count overflow".into())
            })?;
            let term: Arc<str> = Arc::from(term_s);
            if postings.contains_key(&term) {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint contains duplicate posting term".into(),
                ));
            }
            let mut entries = Vec::with_capacity(raw_entries.len());
            let mut seen_slots: HashSet<usize> = HashSet::with_capacity(raw_entries.len());
            let mut expected_df = 0i64;
            for (slot, tf) in raw_entries {
                let slot_usize = slot as usize;
                if slot_usize >= doc_len || tf == 0 || !seen_slots.insert(slot_usize) {
                    return Err(crate::MongrelError::InvalidArgument(
                        "bm25 checkpoint posting slot or tf invalid".into(),
                    ));
                }
                if head_slots.contains(&slot_usize) {
                    expected_df += 1;
                }
                slot_term_ids[slot_usize].push(tid);
                entries.push((slot_usize, tf));
            }
            if df_delta != expected_df {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint posting df_delta mismatch".into(),
                ));
            }
            id_to_term.push(term.clone());
            postings.insert(term, Postings { df_delta, entries });
        }

        // 3. Validate `latest` against canonical winners, live totals, and posted terms.
        if snap.latest.len() != expected_head_by_rid.len() {
            return Err(crate::MongrelError::InvalidArgument(
                "bm25 checkpoint latest map cardinality mismatch".into(),
            ));
        }
        let mut latest: HashMap<RowId, (Document, Vec<Arc<str>>)> =
            HashMap::with_capacity(snap.latest.len());
        let mut expected_live = (0usize, 0u64);
        for (rid_u64, pdoc, key_ids) in snap.latest {
            let rid = RowId(rid_u64);
            let doc = Document::from(pdoc);
            let Some(&(head_slot, expected_head)) = expected_head_by_rid.get(&rid) else {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint latest references unknown RowId".into(),
                ));
            };
            if doc.row_id != rid
                || doc.serial != expected_head.serial
                || doc.stamp != expected_head.stamp
                || doc.len != expected_head.len
            {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint latest document disagrees with canonical winner".into(),
                ));
            }
            let mut sorted_keys = key_ids.clone();
            sorted_keys.sort_unstable();
            let orig_len = sorted_keys.len();
            sorted_keys.dedup();
            if sorted_keys.len() != orig_len {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint latest contains duplicate term ids".into(),
                ));
            }
            let mut expected_keys = slot_term_ids[head_slot].clone();
            expected_keys.sort_unstable();
            if sorted_keys != expected_keys {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint latest term ids disagree with postings".into(),
                ));
            }
            let mut keys = Vec::with_capacity(key_ids.len());
            for tid in key_ids {
                let Some(term) = id_to_term.get(tid as usize) else {
                    return Err(crate::MongrelError::InvalidArgument(
                        "bm25 checkpoint latest term id out of bounds".into(),
                    ));
                };
                keys.push(term.clone());
            }
            if latest.insert(rid, (doc, keys)).is_some() {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint contains duplicate latest RowId".into(),
                ));
            }
            expected_live.0 += usize::from(doc.len != 0);
            expected_live.1 += u64::from(doc.len);
        }
        if snap.live != expected_live {
            return Err(crate::MongrelError::InvalidArgument(
                "bm25 checkpoint live document totals mismatch".into(),
            ));
        }

        // 4. Validate `revisions` against multi-version documents.
        let mut revisions: HashMap<RowId, History> = HashMap::with_capacity(snap.revisions.len());
        for (rid_u64, phead, pversions) in snap.revisions {
            let rid = RowId(rid_u64);
            let head = Document::from(phead);
            let versions: Vec<Document> = pversions.into_iter().map(Document::from).collect();
            let Some(&(_, expected_head)) = expected_head_by_rid.get(&rid) else {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint revision references unknown RowId".into(),
                ));
            };
            if head.row_id != rid
                || head.serial != expected_head.serial
                || head.stamp != expected_head.stamp
                || head.len != expected_head.len
            {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint revision head disagrees with canonical winner".into(),
                ));
            }
            let expected_docs = &docs_by_rid[&rid];
            if versions.len() != expected_docs.len() {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint revision version count mismatch".into(),
                ));
            }
            let mut got_serials: Vec<(usize, RowId, VersionStamp, u32)> = versions
                .iter()
                .map(|d| (d.serial, d.row_id, d.stamp, d.len))
                .collect();
            got_serials.sort_unstable_by_key(|x| x.0);
            let mut exp_serials: Vec<(usize, RowId, VersionStamp, u32)> = expected_docs
                .iter()
                .map(|(_, d)| (d.serial, d.row_id, d.stamp, d.len))
                .collect();
            exp_serials.sort_unstable_by_key(|x| x.0);
            if got_serials != exp_serials {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint revision versions disagree with documents".into(),
                ));
            }
            if revisions.insert(rid, History { head, versions }).is_some() {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint contains duplicate revision RowId".into(),
                ));
            }
        }
        for (&rid, list) in &docs_by_rid {
            if list.len() > 1 && !revisions.contains_key(&rid) {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint missing revision history for multi-version RowId".into(),
                ));
            }
        }

        // 5. Validate `totals` against canonical document totals.
        let mut totals: HashMap<Bm25SnapshotKey, Bm25CorpusStats> =
            HashMap::with_capacity(snap.totals.len());
        for (epoch, ts, count, len) in snap.totals {
            if totals.insert((Epoch(epoch), ts), (count, len)).is_some() {
                return Err(crate::MongrelError::InvalidArgument(
                    "bm25 checkpoint contains duplicate totals key".into(),
                ));
            }
        }
        if totals != expected_totals {
            return Err(crate::MongrelError::InvalidArgument(
                "bm25 checkpoint corpus totals disagree with documents".into(),
            ));
        }

        let layer = Bm25Layer {
            postings,
            documents,
            latest,
        };
        let frozen = if layer.documents.is_empty() {
            Vec::new()
        } else {
            vec![Arc::new(layer)]
        };
        Ok(Self {
            options: snap.options,
            frozen,
            active: Bm25Layer::default(),
            revisions: Arc::new(revisions),
            totals: Arc::new(totals),
            live: snap.live,
            next_serial: snap.next_serial,
        })
    }

    pub fn insert_text(&mut self, text: &str, row_id: RowId) {
        self.insert_bytes(text.as_bytes(), row_id);
    }

    pub fn insert_bytes(&mut self, bytes: &[u8], row_id: RowId) {
        self.insert_version(
            row_id,
            VersionStamp {
                epoch: Epoch::ZERO,
                commit_ts: None,
            },
            Some(bytes),
        );
    }

    fn layers(&self) -> impl DoubleEndedIterator<Item = &Bm25Layer> {
        self.frozen
            .iter()
            .map(Arc::as_ref)
            .chain(std::iter::once(&self.active))
    }

    pub(crate) fn insert_version(
        &mut self,
        row_id: RowId,
        stamp: VersionStamp,
        bytes: Option<&[u8]>,
    ) {
        let terms = bytes
            .map(|b| analyze_text(&String::from_utf8_lossy(b), &self.options.analyzer))
            .unwrap_or_default();
        self.next_serial += 1;
        let doc = Document {
            serial: self.next_serial,
            row_id,
            stamp,
            len: terms.len() as u32,
        };
        let previous = self
            .layers()
            .rev()
            .find_map(|layer| layer.latest.get(&row_id))
            .cloned();
        let mut current = true;
        if let Some((old, terms)) = previous {
            current = !old.stamp.is_newer_than(stamp);
            let history = Arc::make_mut(&mut self.revisions)
                .entry(row_id)
                .or_insert_with(|| History {
                    head: old,
                    versions: vec![old],
                });
            history.versions.push(doc);
            if current {
                history.head = doc;
                self.live.0 -= usize::from(old.len != 0);
                self.live.1 -= u64::from(old.len);
                for term in terms {
                    self.active.postings.entry(term).or_default().df_delta -= 1;
                }
            }
        }
        let slot = self.active.documents.len();
        self.active.documents.push(doc);
        let mut tf = HashMap::new();
        for term in terms {
            *tf.entry(term).or_insert(0) += 1;
        }
        let mut keys = Vec::with_capacity(tf.len());
        for (term, freq) in tf {
            let key = self
                .active
                .postings
                .get_key_value(term.as_str())
                .map(|(key, _)| key.clone())
                .unwrap_or_else(|| Arc::from(term));
            let list = self.active.postings.entry(key.clone()).or_default();
            list.entries.push((slot, freq));
            if current {
                list.df_delta += 1;
                keys.push(key);
            }
        }
        if current {
            self.active.latest.insert(row_id, (doc, keys));
            self.live.0 += usize::from(doc.len != 0);
            self.live.1 += u64::from(doc.len);
        }
        if doc.len != 0 {
            let totals = Arc::make_mut(&mut self.totals)
                .entry((stamp.epoch, stamp.commit_ts))
                .or_default();
            totals.0 += 1;
            totals.1 += u64::from(doc.len);
        }
    }

    pub(crate) fn seal(&mut self) {
        if self.active.documents.is_empty() {
            return;
        }
        self.frozen.push(Arc::new(std::mem::take(&mut self.active)));
        if self.frozen.len() >= crate::MAX_READ_GENERATION_LAYERS {
            let sizes: Vec<usize> = self
                .frozen
                .iter()
                .map(|layer| layer.documents.len())
                .collect();
            let Some((start, end)) = crate::select_tiered_suffix_merge_range(
                &sizes,
                crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES,
            ) else {
                return;
            };
            let mut merged = Bm25Layer::default();
            for layer in self.frozen.drain(start..end) {
                let layer = Arc::unwrap_or_clone(layer);
                let base = merged.documents.len();
                merged.documents.extend(layer.documents);
                merged.latest.extend(layer.latest);
                for (term, list) in layer.postings {
                    let dest = merged.postings.entry(term).or_default();
                    dest.df_delta += list.df_delta;
                    dest.entries
                        .extend(list.entries.iter().map(|&(slot, tf)| (base + slot, tf)));
                }
            }
            self.frozen.insert(start, Arc::new(merged));
        }
    }

    /// Wave 3 P2.2: capture frozen BM25 layers for lock-free background
    /// compaction when >= 2 frozen layers exist.
    pub(crate) fn snapshot_frozen_layers(&self) -> Option<Vec<Arc<Bm25Layer>>> {
        if self.frozen.len() < 2 {
            return None;
        }
        Some(self.frozen.clone())
    }

    pub(crate) fn compact_frozen_outside_lock(
        layers: &[Arc<Bm25Layer>],
        control: Option<&crate::ExecutionControl>,
    ) -> crate::Result<Arc<Bm25Layer>> {
        let mut merged = Bm25Layer::default();
        for (idx, layer) in layers.iter().enumerate() {
            if idx & 15 == 0 {
                if let Some(ctrl) = control {
                    ctrl.checkpoint()?;
                }
            }
            let base = merged.documents.len();
            merged.documents.extend(layer.documents.iter().copied());
            merged.latest.extend(
                layer
                    .latest
                    .iter()
                    .map(|(&rid, (doc, terms))| (rid, (*doc, terms.clone()))),
            );
            for (term, list) in &layer.postings {
                let dest = merged.postings.entry(term.clone()).or_default();
                dest.df_delta += list.df_delta;
                dest.entries
                    .extend(list.entries.iter().map(|&(slot, tf)| (base + slot, tf)));
            }
        }
        Ok(Arc::new(merged))
    }

    pub(crate) fn try_splice_compacted_prefix(
        &mut self,
        captured: &[Arc<Bm25Layer>],
        replacement: Arc<Bm25Layer>,
    ) -> bool {
        if captured.len() < 2
            || self.frozen.len() < captured.len()
            || !self
                .frozen
                .iter()
                .zip(captured.iter())
                .all(|(a, b)| Arc::ptr_eq(a, b))
        {
            return false;
        }
        let suffix = self.frozen.split_off(captured.len());
        self.frozen.clear();
        self.frozen.push(replacement);
        self.frozen.extend(suffix);
        true
    }

    #[cfg(test)]
    pub(crate) fn frozen_layer_count(&self) -> usize {
        self.frozen.len()
    }

    #[cfg(test)]
    pub(crate) fn frozen_layer_ptr(&self, idx: usize) -> Option<*const ()> {
        self.frozen
            .get(idx)
            .map(|layer| Arc::as_ptr(layer) as *const ())
    }

    pub fn search(&self, query: &str, k: usize) -> Vec<(RowId, f64)> {
        self.search_visible(query, k, None)
    }

    pub fn search_visible(
        &self,
        query: &str,
        k: usize,
        visible: Option<&HashSet<RowId>>,
    ) -> Vec<(RowId, f64)> {
        let mut hits = self
            .rank(query, Snapshot::unbounded(), visible, |_| true, None)
            .expect("unlimited BM25 search");
        hits.truncate(k);
        hits
    }

    pub(crate) fn rank(
        &self,
        query: &str,
        snapshot: Snapshot,
        visible: Option<&HashSet<RowId>>,
        keep: impl Fn(RowId) -> bool,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> crate::Result<Vec<(RowId, f64)>> {
        let current = snapshot == Snapshot::unbounded();
        if let Some(ctx) = context {
            if !current {
                ctx.consume(self.totals.len())?;
            }
            if visible.is_some() {
                ctx.consume(self.next_serial)?;
            }
        }
        let mut totals = self.live;
        if !current {
            totals = (0, 0);
            for (&(epoch, ts), &(count, len)) in self.totals.iter() {
                if snapshot.observes_version(epoch, ts) {
                    totals.0 += count;
                    totals.1 += len;
                }
            }
        }
        let mut winners = HashMap::new();
        if !current {
            for (&id, history) in self.revisions.iter() {
                let versions = &history.versions;
                if let Some(ctx) = context {
                    ctx.consume(versions.len())?;
                }
                let selected = winner(versions, snapshot);
                for doc in versions {
                    if snapshot.observes_version(doc.stamp.epoch, doc.stamp.commit_ts)
                        && !selected.is_some_and(|v| v.serial == doc.serial)
                    {
                        totals.0 -= usize::from(doc.len != 0);
                        totals.1 -= u64::from(doc.len);
                    }
                }
                winners.insert(id, selected.map(|v| v.serial));
            }
        }
        let included = |doc: &Document| {
            doc.len != 0
                && visible.is_none_or(|ids| ids.contains(&doc.row_id))
                && (current || snapshot.observes_version(doc.stamp.epoch, doc.stamp.commit_ts))
                && if current {
                    self.revisions
                        .get(&doc.row_id)
                        .is_none_or(|history| history.head.serial == doc.serial)
                } else {
                    winners
                        .get(&doc.row_id)
                        .is_none_or(|serial| *serial == Some(doc.serial))
                }
        };
        if visible.is_some() {
            totals = (0, 0);
            for doc in self
                .layers()
                .flat_map(|l| &l.documents)
                .filter(|d| included(d))
            {
                totals.0 += 1;
                totals.1 += u64::from(doc.len);
            }
        }
        if totals.0 == 0 {
            return Ok(Vec::new());
        }
        let n = totals.0 as f64;
        let avgdl = totals.1 as f64 / n;
        let mut scores = HashMap::new();
        let mut seen = HashSet::new();
        for term in analyze_text(query, &self.options.analyzer) {
            if !seen.insert(term.clone()) {
                continue;
            }
            let lists = || {
                self.layers()
                    .filter_map(|layer| layer.postings.get(term.as_str()).map(|list| (layer, list)))
            };
            if let Some(ctx) = context {
                ctx.consume(lists().map(|(_, list)| list.entries.len()).sum())?;
            }
            let df: i64 = lists()
                .map(|(layer, list)| {
                    if current && visible.is_none() {
                        list.df_delta
                    } else {
                        list.entries
                            .iter()
                            .filter(|(slot, _)| included(&layer.documents[*slot]))
                            .count() as i64
                    }
                })
                .sum();
            if df == 0 {
                continue;
            }
            let idf = bm25_idf(n, df as f64);
            for (layer, list) in lists() {
                for &(slot, tf) in &list.entries {
                    let doc = &layer.documents[slot];
                    if included(doc) && keep(doc.row_id) {
                        *scores.entry(doc.row_id).or_insert(0.0) += bm25_term_score(
                            tf as f64,
                            doc.len as f64,
                            avgdl,
                            idf,
                            self.options.k1 as f64,
                            self.options.b as f64,
                        );
                    }
                }
            }
        }
        let mut ranked: Vec<(RowId, f64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(ranked)
    }
}

fn winner(versions: &[Document], snapshot: Snapshot) -> Option<Document> {
    versions
        .iter()
        .copied()
        .filter(|doc| snapshot.observes_version(doc.stamp.epoch, doc.stamp.commit_ts))
        .reduce(|old, new| {
            if old.stamp.is_newer_than(new.stamp) {
                old
            } else {
                new
            }
        })
}

pub fn bm25_idf(n: f64, df: f64) -> f64 {
    ((n - df + 0.5) / (df + 0.5) + 1.0).ln()
}

pub fn bm25_term_score(tf: f64, dl: f64, avgdl: f64, idf: f64, k1: f64, b: f64) -> f64 {
    let denom = tf + k1 * (1.0 - b + b * dl / avgdl.max(1e-9));
    idf * (tf * (k1 + 1.0)) / denom.max(1e-9)
}

/// Score one document from analyzed terms against corpus stats.
pub fn score_document(
    query_terms: &[String],
    doc_terms: &[String],
    n: f64,
    avgdl: f64,
    df: &HashMap<String, f64>,
    k1: f64,
    b: f64,
) -> f64 {
    if query_terms.is_empty() || doc_terms.is_empty() || n == 0.0 {
        return 0.0;
    }
    let mut tf: HashMap<&str, u32> = HashMap::new();
    for term in doc_terms {
        *tf.entry(term.as_str()).or_insert(0) += 1;
    }
    let dl = doc_terms.len() as f64;
    let mut score = 0.0;
    let mut seen = HashSet::new();
    for term in query_terms {
        if !seen.insert(term.as_str()) {
            continue;
        }
        let Some(freq) = tf.get(term.as_str()) else {
            continue;
        };
        let doc_df = df.get(term).copied().unwrap_or(0.0);
        if doc_df == 0.0 {
            continue;
        }
        score += bm25_term_score(*freq as f64, dl, avgdl, bm25_idf(n, doc_df), k1, b);
    }
    score
}

impl Default for Bm25Index {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bm25_ranks_rare_term_above_common_term() {
        let mut index = Bm25Index::new();
        index.insert_text("alpha beta gamma", RowId(1));
        index.insert_text("alpha beta", RowId(2));
        index.insert_text("alpha only", RowId(3));
        index.insert_text("unrelated document text", RowId(4));
        let hits = index.search("gamma", 3);
        assert_eq!(hits[0].0, RowId(1));
        assert!(hits[0].1 > 0.0);
    }

    #[test]
    fn visible_filter_hides_tombstoned_rows() {
        let mut index = Bm25Index::new();
        index.insert_text("portfolio losses after earnings", RowId(1));
        index.insert_text("portfolio gains after earnings", RowId(2));
        let visible = HashSet::from([RowId(2)]);
        let hits = index.search_visible("portfolio losses", 2, Some(&visible));
        assert!(hits.iter().all(|(row_id, _)| *row_id == RowId(2)));
    }

    #[test]
    fn versioned_statistics_match_clean_rebuilds_across_seals() {
        let mut index = Bm25Index::new();
        let stamp = |n| VersionStamp {
            epoch: Epoch(n),
            commit_ts: None,
        };
        index.insert_version(RowId(1), stamp(1), Some(b"alpha alpha beta"));
        index.insert_version(RowId(2), stamp(1), Some(b"beta garden"));
        let query = "alpha beta alpha";
        let first = index.search(query, 10);
        for epoch in 2..=12 {
            index.seal();
            let text = if epoch % 2 == 0 {
                "garden"
            } else {
                "alpha beta beta"
            };
            index.insert_version(RowId(1), stamp(epoch), Some(text.as_bytes()));
            let mut clean = Bm25Index::new();
            clean.insert_text(text, RowId(1));
            clean.insert_text("beta garden", RowId(2));
            assert_eq!(index.search(query, 10), clean.search(query, 10));
        }
        index.insert_version(RowId(1), stamp(12), None);
        let mut clean = Bm25Index::new();
        clean.insert_text("beta garden", RowId(2));
        assert_eq!(index.search(query, 10), clean.search(query, 10));
        assert_eq!(
            index
                .rank(query, Snapshot::at(Epoch(1)), None, |_| true, None)
                .unwrap(),
            first
        );
    }

    #[test]
    fn bm25_preserves_case_when_lowercasing_disabled_and_stemming_enabled() {
        let mut index = Bm25Index::with_options(Bm25Options {
            k1: 1.2,
            b: 0.75,
            analyzer: AnalyzerConfig {
                lowercase: false,
                stopwords: true,
                stemming: true,
            },
        });
        index.insert_text("Running engines cleanly", RowId(1));
        index.insert_text("running engines cleanly", RowId(2));
        let upper = index.search("Run", 5);
        assert_eq!(upper.len(), 1);
        assert_eq!(upper[0].0, RowId(1));
        let lower = index.search("run", 5);
        assert_eq!(lower.len(), 1);
        assert_eq!(lower[0].0, RowId(2));
    }

    #[test]
    fn tiered_delta_consolidation_keeps_large_bm25_base_shared() {
        let mut index = Bm25Index::new();
        let stamp = |n| VersionStamp {
            epoch: Epoch(n),
            commit_ts: None,
        };
        let base_count = crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES + 64;
        for i in 0..base_count as u64 {
            index.insert_version(RowId(i + 1), stamp(1), Some(b"common base"));
        }
        index.seal();
        let base_ptr = index.frozen_layer_ptr(0).expect("frozen base present");

        for step in 0..24u64 {
            index.insert_version(
                RowId(100_000 + step),
                stamp(step + 2),
                Some(b"rareneedle delta"),
            );
            index.seal();
            assert_eq!(
                index.frozen_layer_ptr(0),
                Some(base_ptr),
                "step {step}: large frozen[0] BM25 base must stay shared"
            );
        }
        assert!(index.frozen_layer_count() < crate::MAX_READ_GENERATION_LAYERS);
        let hits = index.search("rareneedle", 30);
        assert_eq!(hits.len(), 24);
        // Historical snapshot at Epoch(1) still excludes all 24 later deltas.
        let hist = index
            .rank("rareneedle", Snapshot::at(Epoch(1)), None, |_| true, None)
            .unwrap();
        assert!(hist.is_empty());
    }

    #[test]
    fn sustained_oversized_bm25_seals_stay_bounded_under_hard_cap() {
        let mut index = Bm25Index::new();
        let stamp = |n| VersionStamp {
            epoch: Epoch(n),
            commit_ts: None,
        };
        let huge_base = crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES * 2;
        for i in 0..huge_base as u64 {
            index.insert_version(RowId(i + 1), stamp(1), Some(b"base"));
        }
        index.seal();
        let base_ptr = index.frozen_layer_ptr(0).expect("huge base present");

        let chunk = (crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES / 2) + 64;
        let mut next_id = huge_base as u64 + 1;
        for step in 0..40u64 {
            for j in 0..chunk {
                let text = if j == 0 {
                    b"oversizedsentinel".as_slice()
                } else {
                    b"filler".as_slice()
                };
                index.insert_version(RowId(next_id), stamp(step + 2), Some(text));
                next_id += 1;
            }
            index.seal();
            assert!(index.frozen_layer_count() < crate::HARD_MAX_FROZEN_LAYERS);
            assert_eq!(index.frozen_layer_ptr(0), Some(base_ptr));
        }
        assert_eq!(index.search("oversizedsentinel", 50).len(), 40);
    }
}
