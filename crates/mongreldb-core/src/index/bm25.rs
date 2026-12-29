//! Incremental BM25 inverted index with MVCC-friendly postings.
//!
//! Documents are analyzed text. Each posting stores `(row_id, term frequency)`.
//! Search uses Robertson/Sparck Jones IDF, BM25 term-frequency saturation
//! (`k1`), and length normalization (`b`). Deleted or invisible rows stay in
//! the graph of postings and are filtered by the caller, matching the other
//! secondary indexes.

use crate::index::analyzer::{analyze_text, AnalyzerConfig};
use crate::rowid::RowId;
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

#[derive(Clone, Default)]
struct Bm25Layer {
    postings: HashMap<String, Vec<(RowId, u32)>>,
    doc_len: HashMap<RowId, u32>,
}

/// Base + frozen deltas + one active mutable delta, matching the other
/// secondary indexes.
#[derive(Clone)]
pub struct Bm25Index {
    options: Bm25Options,
    frozen: Arc<Vec<Arc<Bm25Layer>>>,
    active: Bm25Layer,
}

impl Bm25Index {
    pub fn new() -> Self {
        Self::with_options(Bm25Options::default())
    }

    pub fn with_options(options: Bm25Options) -> Self {
        Self {
            options,
            frozen: Arc::new(Vec::new()),
            active: Bm25Layer::default(),
        }
    }

    pub fn options(&self) -> &Bm25Options {
        &self.options
    }

    pub fn insert_text(&mut self, text: &str, row_id: RowId) {
        let terms = analyze_text(text, &self.options.analyzer);
        self.insert_terms(&terms, row_id);
    }

    pub fn insert_bytes(&mut self, bytes: &[u8], row_id: RowId) {
        let text = String::from_utf8_lossy(bytes);
        self.insert_text(&text, row_id);
    }

    fn insert_terms(&mut self, terms: &[String], row_id: RowId) {
        if terms.is_empty() {
            return;
        }
        let mut tf: HashMap<&str, u32> = HashMap::new();
        for term in terms {
            *tf.entry(term.as_str()).or_insert(0) += 1;
        }
        self.active.doc_len.insert(row_id, terms.len() as u32);
        for (term, freq) in tf {
            self.active
                .postings
                .entry(term.to_string())
                .or_default()
                .push((row_id, freq));
        }
    }

    pub(crate) fn seal(&mut self) {
        if self.active.postings.is_empty() && self.active.doc_len.is_empty() {
            return;
        }
        Arc::make_mut(&mut self.frozen).push(Arc::new(std::mem::take(&mut self.active)));
        if self.frozen.len() >= crate::MAX_READ_GENERATION_LAYERS {
            self.consolidate();
        }
    }

    fn consolidate(&mut self) {
        let mut merged = Bm25Layer::default();
        for layer in self.frozen.iter() {
            for (term, list) in &layer.postings {
                merged
                    .postings
                    .entry(term.clone())
                    .or_default()
                    .extend(list.iter().copied());
            }
            for (row_id, len) in &layer.doc_len {
                merged.doc_len.insert(*row_id, *len);
            }
        }
        self.frozen = Arc::new(vec![Arc::new(merged)]);
    }

    /// Score `query` against the latest posting for each row. Callers apply
    /// snapshot visibility and may rescore from visible document text.
    pub fn search(&self, query: &str, k: usize) -> Vec<(RowId, f64)> {
        self.search_visible(query, k, None)
    }

    pub fn search_visible(
        &self,
        query: &str,
        k: usize,
        visible: Option<&HashSet<RowId>>,
    ) -> Vec<(RowId, f64)> {
        if k == 0 {
            return Vec::new();
        }
        let terms = analyze_text(query, &self.options.analyzer);
        if terms.is_empty() {
            return Vec::new();
        }
        let snapshot = self.collect_visible_stats(visible);
        if snapshot.n == 0.0 || snapshot.avgdl == 0.0 {
            return Vec::new();
        }
        let mut scores: HashMap<RowId, f64> = HashMap::new();
        let mut seen_query = HashSet::new();
        for term in &terms {
            if !seen_query.insert(term.as_str()) {
                continue;
            }
            let Some(df) = snapshot.df.get(term.as_str()) else {
                continue;
            };
            let idf = bm25_idf(snapshot.n, *df);
            for (row_id, tf, dl) in snapshot.postings.get(term.as_str()).into_iter().flatten() {
                let score = bm25_term_score(
                    *tf as f64,
                    *dl as f64,
                    snapshot.avgdl,
                    idf,
                    self.options.k1 as f64,
                    self.options.b as f64,
                );
                *scores.entry(*row_id).or_insert(0.0) += score;
            }
        }
        let mut ranked: Vec<(RowId, f64)> = scores.into_iter().collect();
        ranked.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        ranked.truncate(k);
        ranked
    }

    fn collect_visible_stats(&self, visible: Option<&HashSet<RowId>>) -> VisibleStats {
        let mut latest_len: HashMap<RowId, u32> = HashMap::new();
        let mut latest_tf: HashMap<(RowId, String), u32> = HashMap::new();
        let mut ingest = |layer: &Bm25Layer| {
            for (row_id, len) in &layer.doc_len {
                if visible.is_none_or(|set| set.contains(row_id)) {
                    latest_len.insert(*row_id, *len);
                }
            }
            for (term, list) in &layer.postings {
                for (row_id, tf) in list {
                    if visible.is_none_or(|set| set.contains(row_id)) {
                        latest_tf.insert((*row_id, term.clone()), *tf);
                    }
                }
            }
        };
        for layer in self.frozen.iter() {
            ingest(layer);
        }
        ingest(&self.active);

        let n = latest_len.len() as f64;
        let avgdl = if n == 0.0 {
            0.0
        } else {
            latest_len.values().map(|len| *len as f64).sum::<f64>() / n
        };
        let mut df: HashMap<String, f64> = HashMap::new();
        let mut postings: HashMap<String, Vec<(RowId, u32, u32)>> = HashMap::new();
        for ((row_id, term), tf) in latest_tf {
            let Some(dl) = latest_len.get(&row_id).copied() else {
                continue;
            };
            *df.entry(term.clone()).or_insert(0.0) += 1.0;
            postings.entry(term).or_default().push((row_id, tf, dl));
        }
        VisibleStats {
            n,
            avgdl,
            df,
            postings,
        }
    }
}

struct VisibleStats {
    n: f64,
    avgdl: f64,
    df: HashMap<String, f64>,
    postings: HashMap<String, Vec<(RowId, u32, u32)>>,
}

pub fn bm25_idf(n: f64, df: f64) -> f64 {
    ((n - df + 0.5) / (df + 0.5) + 1.0).ln()
}

pub fn bm25_term_score(tf: f64, dl: f64, avgdl: f64, idf: f64, k1: f64, b: f64) -> f64 {
    let denom = tf + k1 * (1.0 - b + b * dl / avgdl.max(1e-9));
    idf * (tf * (k1 + 1.0)) / denom.max(1e-9)
}

/// Score one document from analyzed terms against corpus stats. Used when
/// historical reads rescore from the visible cell text.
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
        score += bm25_term_score(
            *freq as f64,
            dl,
            avgdl,
            bm25_idf(n, doc_df),
            k1,
            b,
        );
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
}
