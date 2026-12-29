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
struct Bm25Layer {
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
            let mut merged = Bm25Layer::default();
            for layer in self.frozen.drain(..) {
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
            self.frozen.push(Arc::new(merged));
        }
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
}
