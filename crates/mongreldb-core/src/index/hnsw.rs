//! Hierarchical Navigable Small World graph for binary-quantized vectors.
//!
//! Distance is Hamming over the quantized (1 bit/dim) vectors. The graph has a
//! hierarchy of layers; each node is assigned a top layer by a geometric
//! distribution, inserts greedily descend the upper layers and connect to the
//! `M` nearest on each visited layer, and search descends to layer 0 then runs
//! an `ef`-beam. This is the standard HNSW (Malkov & Yashunin); `recall@k` is
//! verified against brute force in the tests.

use crate::query::AiExecutionContext;
use crate::rowid::RowId;
use crate::Result;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

type Dist = u32;

/// Layer-0/upper-layer result beam. `latest` redirects a visited node to the
/// newest vector of its row; without it, the visited node is admitted as itself.
struct LayerBeam<'a> {
    results: BinaryHeap<(Dist, RowId, usize)>,
    admitted_rows: HashSet<RowId>,
    latest: Option<&'a [usize]>,
    ef: usize,
}
/// Hard bound for graph hierarchy depth. Besides matching practical HNSW
/// implementations, this makes graph-memory admission finite and prevents a
/// pathological RNG sample from requesting an enormous layer vector.
pub(crate) const MAX_HNSW_LEVEL: i32 = 32;

/// Hamming distance (popcount of XOR) over packed-bit vectors.
fn hamming(a: &[u8], b: &[u8]) -> Dist {
    let mut d = 0u32;
    let chunks = a.len() / 8;
    let (ah, at) = a.split_at(chunks * 8);
    let (bh, bt) = b.split_at(chunks * 8);
    for (x, y) in ah.as_chunks::<8>().0.iter().zip(bh.as_chunks::<8>().0) {
        let xw = u64::from_le_bytes(*x);
        let yw = u64::from_le_bytes(*y);
        d += (xw ^ yw).count_ones();
    }
    for (x, y) in at.iter().zip(bt.iter()) {
        d += (x ^ y).count_ones();
    }
    d
}

/// Reusable O(1)-reset visited set backed by generation stamps.
/// Cloning yields an empty scratch buffer so frozen clones carry no overhead.
#[derive(Default)]
struct VisitedSet {
    marks: Vec<u32>,
    gen: u32,
}

impl Clone for VisitedSet {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl VisitedSet {
    fn reset(&mut self, len: usize) {
        if self.marks.len() < len {
            self.marks.resize(len, 0);
        }
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.marks.fill(0);
            self.gen = 1;
        }
    }

    #[inline]
    fn insert(&mut self, node: usize) -> bool {
        if node >= self.marks.len() {
            self.marks.resize(node + 1, 0);
        }
        let slot = &mut self.marks[node];
        if *slot == self.gen {
            false
        } else {
            *slot = self.gen;
            true
        }
    }
}

#[derive(Default)]
struct BinaryInsertScratch {
    visited: VisitedSet,
    candidates: BinaryHeap<Reverse<(Dist, usize)>>,
    results: BinaryHeap<(Dist, RowId, usize)>,
    scored: Vec<(Dist, usize)>,
    evicted: Vec<usize>,
}

impl Clone for BinaryInsertScratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

fn validate_graph_and_compute_in_degree(
    graph: &[Vec<Vec<usize>>],
    n: usize,
    entry: Option<usize>,
    max_level: i32,
) -> std::result::Result<Vec<Vec<u32>>, String> {
    if !(0..=MAX_HNSW_LEVEL).contains(&max_level) {
        return Err(format!("HNSW max_level {max_level} out of bounds"));
    }
    if graph.len() != n {
        return Err("HNSW graph cardinality mismatch".into());
    }
    if n == 0 {
        if entry.is_some() || max_level != 0 {
            return Err("empty HNSW graph must have no entry and max_level == 0".into());
        }
        return Ok(Vec::new());
    }
    let Some(ep) = entry else {
        return Err("non-empty HNSW graph missing entry point".into());
    };
    if ep >= n {
        return Err("HNSW entry point out of range".into());
    }
    let max_layers = (max_level as usize) + 1;
    if graph[ep].len() != max_layers {
        return Err("HNSW entry node layer height does not match max_level".into());
    }
    for (node, layers) in graph.iter().enumerate() {
        if layers.is_empty() || layers.len() > max_layers {
            return Err(format!("HNSW node {node} has invalid layer count"));
        }
    }
    let mut in_degree: Vec<Vec<u32>> = graph
        .iter()
        .map(|layers| vec![0u32; layers.len()])
        .collect();
    for (src, layers) in graph.iter().enumerate() {
        for (layer, neighbors) in layers.iter().enumerate() {
            for &target in neighbors {
                if target >= n {
                    return Err(format!(
                        "HNSW node {src} layer {layer} references out-of-range neighbor {target}"
                    ));
                }
                if layer >= graph[target].len() {
                    return Err(format!(
                        "HNSW node {src} layer {layer} references neighbor {target} absent from layer"
                    ));
                }
                in_degree[target][layer] = in_degree[target][layer]
                    .checked_add(1)
                    .ok_or_else(|| "HNSW in_degree overflow".to_string())?;
            }
        }
    }
    Ok(in_degree)
}

#[derive(serde::Deserialize)]
struct HnswSerde {
    bytes_per_vec: usize,
    m: usize,
    ef_construction: usize,
    entry: Option<usize>,
    max_level: i32,
    vectors: Vec<Vec<u8>>,
    row_ids: Vec<RowId>,
    graph: Vec<Vec<Vec<usize>>>,
    rng_state: u64,
}

impl TryFrom<HnswSerde> for Hnsw {
    type Error = String;

    fn try_from(raw: HnswSerde) -> std::result::Result<Self, Self::Error> {
        if raw.bytes_per_vec == 0 || raw.m == 0 || raw.ef_construction == 0 {
            return Err("HNSW header parameters must be non-zero".into());
        }
        let n = raw.vectors.len();
        if raw.row_ids.len() != n {
            return Err("HNSW vectors/row_ids length mismatch".into());
        }
        for (i, v) in raw.vectors.iter().enumerate() {
            if v.len() != raw.bytes_per_vec {
                return Err(format!(
                    "HNSW vector {i} length {} != bytes_per_vec {}",
                    v.len(),
                    raw.bytes_per_vec
                ));
            }
        }
        let in_degree =
            validate_graph_and_compute_in_degree(&raw.graph, n, raw.entry, raw.max_level)?;
        let mut graph = Self {
            bytes_per_vec: raw.bytes_per_vec,
            m: raw.m,
            ef_construction: raw.ef_construction,
            entry: raw.entry,
            max_level: raw.max_level,
            vectors: raw.vectors,
            row_ids: raw.row_ids,
            graph: raw.graph,
            rng_state: raw.rng_state,
            in_degree,
            scratch: BinaryInsertScratch::default(),
            row_to_latest_node: HashMap::new(),
        };
        graph.rebuild_row_to_latest_node();
        Ok(graph)
    }
}

/// HNSW over Hamming distance on packed-bit vectors.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "HnswSerde")]
pub struct Hnsw {
    bytes_per_vec: usize,
    m: usize,
    ef_construction: usize,
    entry: Option<usize>,
    max_level: i32,
    vectors: Vec<Vec<u8>>,
    row_ids: Vec<RowId>,
    graph: Vec<Vec<Vec<usize>>>, // graph[node][layer] = neighbor ids
    rng_state: u64,
    #[serde(skip)]
    in_degree: Vec<Vec<u32>>, // in_degree[node][layer] = exact incoming edge count
    #[serde(skip)]
    scratch: BinaryInsertScratch,
    /// Latest node index for each `RowId`. Rebuilt after deserialize; updated
    /// on insert so subset scoring can fetch the current vector in O(1).
    #[serde(skip)]
    row_to_latest_node: HashMap<RowId, usize>,
}

impl Hnsw {
    pub fn new(bytes_per_vec: usize, m: usize, ef_construction: usize) -> Self {
        Self {
            bytes_per_vec,
            m,
            ef_construction,
            entry: None,
            max_level: 0,
            vectors: Vec::new(),
            row_ids: Vec::new(),
            graph: Vec::new(),
            rng_state: 0x9E37_79B9_7F4A_7C15, // fixed seed for reproducibility
            in_degree: Vec::new(),
            scratch: BinaryInsertScratch::default(),
            row_to_latest_node: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    pub(crate) fn options(&self) -> (usize, usize) {
        (self.m, self.ef_construction)
    }

    pub(crate) fn bytes_per_vec(&self) -> usize {
        self.bytes_per_vec
    }

    fn rebuild_row_to_latest_node(&mut self) {
        self.row_to_latest_node.clear();
        self.row_to_latest_node.reserve(self.row_ids.len());
        for (node, row_id) in self.row_ids.iter().copied().enumerate() {
            self.row_to_latest_node.insert(row_id, node);
        }
    }

    pub(crate) fn contains_row(&self, row_id: RowId) -> bool {
        self.row_to_latest_node.contains_key(&row_id)
    }

    /// True when the graph holds at least two nodes for the same `RowId`
    /// (e.g., an intra-layer update before seal on a clustered table). O(1).
    pub(crate) fn has_duplicate_rows(&self) -> bool {
        self.row_to_latest_node.len() < self.row_ids.len()
    }

    pub(crate) fn entries(&self) -> impl Iterator<Item = (Vec<u8>, RowId)> + '_ {
        self.vectors
            .iter()
            .cloned()
            .zip(self.row_ids.iter().copied())
    }

    fn next_uniform(&mut self) -> f64 {
        self.rng_state = self.rng_state.wrapping_add(0x6D2B_79F5);
        let mut z = self.rng_state;
        z = (z ^ (z >> 15)).wrapping_mul(z | 1);
        z ^= z.wrapping_add((z << 7) ^ (z >> 6)).wrapping_mul(z | 61);
        ((z ^ (z >> 14)) >> 8) as f64 / ((1u64 << 56) as f64)
    }

    fn random_level(&mut self) -> i32 {
        let u = self.next_uniform();
        let ml = 1.0 / (self.m.max(2) as f64).ln();
        ((-u.ln() * ml) as i32).clamp(0, MAX_HNSW_LEVEL)
    }

    /// Checked insertion of a quantized vector bound to `row_id`.
    pub fn try_insert(&mut self, bits: Vec<u8>, row_id: RowId) -> Result<()> {
        if bits.len() != self.bytes_per_vec {
            return Err(crate::MongrelError::InvalidArgument(format!(
                "quantized vector length {} does not match expected {}",
                bits.len(),
                self.bytes_per_vec
            )));
        }
        let node = self.vectors.len();
        let level = self.random_level();
        self.vectors.push(bits);
        self.row_ids.push(row_id);
        self.row_to_latest_node.insert(row_id, node);
        self.graph.push((0..=level).map(|_| Vec::new()).collect());
        self.in_degree.push(vec![0u32; (level + 1) as usize]);

        if self.entry.is_none() {
            self.entry = Some(node);
            self.max_level = level;
            return Ok(());
        }
        let entry = self.entry.unwrap();
        let mut ep: Vec<(Dist, usize)> =
            vec![(hamming(&self.vectors[node], &self.vectors[entry]), entry)];

        for lc in ((level + 1)..=self.max_level).rev() {
            ep = Self::search_layer_insert(
                &self.vectors,
                &self.row_ids,
                &self.graph,
                &mut self.scratch,
                node,
                &ep,
                1,
                lc as usize,
            );
        }
        for lc in (0..=level.min(self.max_level)).rev() {
            let layer = lc as usize;
            let candidates = Self::search_layer_insert(
                &self.vectors,
                &self.row_ids,
                &self.graph,
                &mut self.scratch,
                node,
                &ep,
                self.ef_construction,
                layer,
            );
            let m_layer = if lc == 0 { self.m * 2 } else { self.m };
            let mut chosen = candidates.clone();
            chosen.sort_by_key(|(d, _)| *d);
            chosen.truncate(m_layer);
            let neighbors: Vec<usize> = chosen.iter().map(|(_, n)| *n).collect();
            // Bridge owner = closest selected neighbor. If no old neighbor
            // keeps the new node after independent degree-bound pruning, the
            // bridge owner is forced to retain it (degree bound preserved by
            // replacing the farthest retained edge if needed). This keeps
            // every newly inserted node reachable from the entry point on
            // every layer, including the mandatory layer-0 search graph.
            let bridge = neighbors.first().copied();
            for &n in &neighbors {
                self.in_degree[n][layer] += 1;
            }
            self.graph[node][layer] = neighbors.clone();
            for &n in &neighbors {
                self.graph[n][layer].push(node);
                self.in_degree[node][layer] += 1;
                if self.graph[n][layer].len() > m_layer {
                    self.scratch.scored.clear();
                    {
                        let nv = &self.vectors[n];
                        for &x in &self.graph[n][layer] {
                            self.scratch.scored.push((hamming(nv, &self.vectors[x]), x));
                        }
                    }
                    self.scratch.scored.sort_by_key(|(d, _)| *d);
                    self.scratch.evicted.clear();
                    self.scratch
                        .evicted
                        .extend(self.scratch.scored.iter().skip(m_layer).map(|(_, x)| *x));
                    let adj = &mut self.graph[n][layer];
                    adj.clear();
                    adj.extend(self.scratch.scored.iter().take(m_layer).map(|(_, x)| *x));
                    for idx in 0..self.scratch.evicted.len() {
                        let e = self.scratch.evicted[idx];
                        debug_assert!(self.in_degree[e][layer] > 0);
                        self.in_degree[e][layer] -= 1;
                    }
                    // Cascading connectivity preservation (spec §7.4): if an
                    // evicted old node would lose its only incoming edge at
                    // this layer, re-establish a back-edge by adding it to
                    // the new node's adjacency.
                    for idx in 0..self.scratch.evicted.len() {
                        let e = self.scratch.evicted[idx];
                        if e == node {
                            continue;
                        }
                        if !self.has_incoming_edge(e, layer) {
                            self.preserve_into_new_node_adj(node, e, layer, m_layer);
                        }
                    }
                }
            }
            // Bridge-owner connectivity invariant (spec §7.4).
            if !self.has_incoming_edge(node, layer) {
                if let Some(bridge) = bridge {
                    let force_evicted =
                        self.force_bounded_edge_hamming(bridge, node, layer, m_layer);
                    if let Some(e) = force_evicted {
                        if e != node && !self.has_incoming_edge(e, layer) {
                            self.preserve_into_new_node_adj(node, e, layer, m_layer);
                        }
                    }
                }
            }
            ep = candidates;
        }
        if level > self.max_level {
            self.max_level = level;
            self.entry = Some(node);
        }
        Ok(())
    }

    /// Insert a quantized vector bound to `row_id`.
    /// Callers accepting untrusted dimensions should use [`Self::try_insert`].
    pub fn insert(&mut self, bits: Vec<u8>, row_id: RowId) {
        self.try_insert(bits, row_id)
            .expect("binary HNSW insert failed");
    }

    /// Force the bridge owner to retain `new_node` at `layer` while preserving
    /// the `degree_limit` cap. If the adjacency is full, replace the farthest
    /// retained edge (in Hamming distance) with `new_node` and return the
    /// evicted node. No-op returning `None` if already retained or spare capacity.
    fn force_bounded_edge_hamming(
        &mut self,
        owner: usize,
        new_node: usize,
        layer: usize,
        degree_limit: usize,
    ) -> Option<usize> {
        if self.graph[owner][layer].contains(&new_node) {
            return None;
        }
        if self.graph[owner][layer].len() < degree_limit {
            self.graph[owner][layer].push(new_node);
            self.in_degree[new_node][layer] += 1;
            return None;
        }
        let owner_vec = &self.vectors[owner];
        let mut worst_pos: usize = 0;
        let mut worst_d: Dist = 0;
        for (pos, &x) in self.graph[owner][layer].iter().enumerate() {
            let d = hamming(owner_vec, &self.vectors[x]);
            if d >= worst_d {
                worst_d = d;
                worst_pos = pos;
            }
        }
        let evicted = self.graph[owner][layer][worst_pos];
        self.graph[owner][layer][worst_pos] = new_node;
        debug_assert!(self.in_degree[evicted][layer] > 0);
        self.in_degree[evicted][layer] -= 1;
        self.in_degree[new_node][layer] += 1;
        Some(evicted)
    }

    /// Whether `node` has at least one incoming edge at `layer`. Maintained
    /// in exact O(1) via `in_degree[node][layer]`.
    #[inline]
    fn has_incoming_edge(&self, node: usize, layer: usize) -> bool {
        self.in_degree
            .get(node)
            .and_then(|layers| layers.get(layer))
            .is_some_and(|&deg| deg > 0)
    }

    /// Re-establish a back-edge from the new node to `evicted_node` by
    /// adding `evicted_node` to `new_node`'s adjacency at `layer`. The
    /// degree bound is enforced: if full, the farthest edge (in Hamming
    /// distance from `new_node`) is replaced — preserving the invariant
    /// that `evicted_node` remains reachable from the entry point.
    fn preserve_into_new_node_adj(
        &mut self,
        new_node: usize,
        evicted_node: usize,
        layer: usize,
        degree_limit: usize,
    ) {
        if self.graph[new_node][layer].contains(&evicted_node) {
            return;
        }
        if self.graph[new_node][layer].len() < degree_limit {
            self.graph[new_node][layer].push(evicted_node);
            self.in_degree[evicted_node][layer] += 1;
            return;
        }
        // Adjacency is full — replace the farthest retained edge.
        let nv = &self.vectors[new_node];
        let mut worst_pos: usize = 0;
        let mut worst_d: Dist = 0;
        for (pos, &x) in self.graph[new_node][layer].iter().enumerate() {
            let d = hamming(nv, &self.vectors[x]);
            if d >= worst_d {
                worst_d = d;
                worst_pos = pos;
            }
        }
        // Always replace — the connectivity invariant requires the evicted
        // node to remain reachable from the new node regardless of distance
        // (spec §7.4).
        let displaced = self.graph[new_node][layer][worst_pos];
        self.graph[new_node][layer][worst_pos] = evicted_node;
        debug_assert!(self.in_degree[displaced][layer] > 0);
        self.in_degree[displaced][layer] -= 1;
        self.in_degree[evicted_node][layer] += 1;
    }

    /// Checked k-nearest neighbors of `query_bits` (Hamming).
    pub fn try_search(&self, query_bits: &[u8], k: usize, ef: usize) -> Result<Vec<(RowId, Dist)>> {
        self.search_with_context(query_bits, k, ef, None)
    }

    /// k-nearest neighbors of `query_bits` (Hamming). `ef` controls the beam
    /// width (larger ⇒ higher recall).
    pub fn search(&self, query_bits: &[u8], k: usize, ef: usize) -> Vec<(RowId, Dist)> {
        self.try_search(query_bits, k, ef)
            .expect("context-free HNSW search cannot fail")
    }

    pub fn search_with_context(
        &self,
        query_bits: &[u8],
        k: usize,
        ef: usize,
        context: Option<&AiExecutionContext>,
    ) -> Result<Vec<(RowId, Dist)>> {
        if query_bits.len() != self.bytes_per_vec {
            return Err(crate::MongrelError::InvalidArgument(format!(
                "binary HNSW query length {} does not match index bytes_per_vec {}",
                query_bits.len(),
                self.bytes_per_vec
            )));
        }
        let Some(entry) = self.entry else {
            return Ok(Vec::new());
        };
        if let Some(context) = context {
            context.consume(crate::query::work_units(
                self.bytes_per_vec,
                crate::query::HAMMING_WORK_QUANTUM,
            ))?;
        }
        let ef = ef.max(k);
        // Re-inserts append a node; older nodes for that row id keep their
        // obsolete bits and still route the upper layers. Layer 0 scores the
        // latest vector of every visited row, so a stale distance-0 copy can
        // neither fill `ef` nor hide that row's current bits.
        let latest = self.latest_node_for_each_visit();
        let mut ep: Vec<(Dist, usize)> = vec![(hamming(query_bits, &self.vectors[entry]), entry)];
        for lc in (1..=self.max_level).rev() {
            ep = self.search_layer_with_context(query_bits, ep, 1, lc, context, None)?;
        }
        let mut results =
            self.search_layer_with_context(query_bits, ep, ef, 0, context, Some(&latest))?;
        results.sort_by_key(|(distance, node)| (*distance, self.row_ids[*node]));
        Ok(results
            .into_iter()
            .take(k)
            .map(|(d, n)| (self.row_ids[n], d))
            .collect())
    }

    /// Exact Hamming scores for `row_ids`, using each row's latest vector.
    pub fn score_subset_with_context(
        &self,
        query_bits: &[u8],
        row_ids: &[RowId],
        k: usize,
        context: Option<&AiExecutionContext>,
    ) -> Result<Vec<(RowId, Dist)>> {
        if query_bits.len() != self.bytes_per_vec {
            return Err(crate::MongrelError::InvalidArgument(format!(
                "binary HNSW query length {} does not match index bytes_per_vec {}",
                query_bits.len(),
                self.bytes_per_vec
            )));
        }
        if k == 0 || row_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut scored = Vec::with_capacity(row_ids.len());
        for &row_id in row_ids {
            let Some(&node) = self.row_to_latest_node.get(&row_id) else {
                continue;
            };
            if let Some(context) = context {
                context.consume(crate::query::work_units(
                    self.bytes_per_vec,
                    crate::query::HAMMING_WORK_QUANTUM,
                ))?;
            }
            scored.push((row_id, hamming(query_bits, &self.vectors[node])));
        }
        scored.sort_by_key(|(row_id, distance)| (*distance, *row_id));
        scored.truncate(k);
        Ok(scored)
    }

    /// Bounded-memory exact streaming top-`k` scan over latest vectors matching
    /// `accept`. Retains only a `k`-entry max-heap rather than materializing
    /// all rows in memory. Returns `(candidates, has_more)`.
    pub(crate) fn exact_scan_filtered_with_context(
        &self,
        query_bits: &[u8],
        k: usize,
        context: Option<&AiExecutionContext>,
        accept: &mut dyn FnMut(RowId) -> bool,
    ) -> Result<(Vec<(RowId, Dist)>, bool)> {
        if query_bits.len() != self.bytes_per_vec {
            return Err(crate::MongrelError::InvalidArgument(format!(
                "binary HNSW query length {} does not match index bytes_per_vec {}",
                query_bits.len(),
                self.bytes_per_vec
            )));
        }
        if k == 0 || self.vectors.is_empty() {
            return Ok((Vec::new(), false));
        }
        let mut heap: BinaryHeap<(Dist, RowId)> = BinaryHeap::with_capacity(k.min(4096) + 1);
        let mut has_more = false;
        let work = crate::query::work_units(self.bytes_per_vec, crate::query::HAMMING_WORK_QUANTUM);
        for (node, vector) in self.vectors.iter().enumerate() {
            if node & 255 == 0 {
                if let Some(context) = context {
                    context.checkpoint()?;
                }
            }
            let row_id = self.row_ids[node];
            if self.row_to_latest_node.get(&row_id) != Some(&node) {
                continue;
            }
            if !accept(row_id) {
                continue;
            }
            if let Some(context) = context {
                context.consume(work)?;
            }
            let entry = (hamming(query_bits, vector), row_id);
            if heap.len() < k {
                heap.push(entry);
            } else if let Some(&worst) = heap.peek() {
                has_more = true;
                if entry < worst {
                    heap.pop();
                    heap.push(entry);
                }
            }
        }
        let mut out: Vec<(RowId, Dist)> = heap
            .into_iter()
            .map(|(distance, row_id)| (row_id, distance))
            .collect();
        out.sort_unstable_by_key(|(row_id, distance)| (*distance, *row_id));
        Ok((out, has_more))
    }

    /// Put `node`'s row into `beam`.
    ///
    /// With `beam.latest`, the score is the row's newest vector, and each row
    /// is admitted once. Without it, the visited node is admitted as itself.
    fn admit_search_hit(
        &self,
        beam: &mut LayerBeam<'_>,
        query_bits: &[u8],
        node: usize,
        own_distance: Dist,
    ) {
        let (representative, distance) = if let Some(latest) = beam.latest {
            let representative = latest[node];
            let distance = if representative == node {
                own_distance
            } else {
                hamming(query_bits, &self.vectors[representative])
            };
            (representative, distance)
        } else {
            (node, own_distance)
        };
        let row_id = self.row_ids[representative];
        if beam.latest.is_some() && !beam.admitted_rows.insert(row_id) {
            return;
        }
        let worst_key = beam
            .results
            .peek()
            .map(|(distance, row_id, _)| (*distance, *row_id))
            .unwrap_or((Dist::MAX, RowId(u64::MAX)));
        let key = (distance, row_id);
        if key < worst_key || beam.results.len() < beam.ef {
            beam.results.push((distance, row_id, representative));
            if beam.results.len() > beam.ef {
                beam.results.pop();
            }
        }
    }

    /// For each node, the node index that holds the latest vector of its row.
    fn latest_node_for_each_visit(&self) -> Vec<usize> {
        let mut latest_of_row = std::collections::HashMap::with_capacity(self.row_ids.len());
        for (index, row_id) in self.row_ids.iter().enumerate() {
            latest_of_row.insert(*row_id, index);
        }
        self.row_ids
            .iter()
            .map(|row_id| latest_of_row[row_id])
            .collect()
    }

    /// Greedy/beam best-first search on a single layer during insertion using
    /// reusable scratch buffers (no per-insert HashSet or BinaryHeap churn).
    #[allow(clippy::too_many_arguments)]
    fn search_layer_insert(
        vectors: &[Vec<u8>],
        row_ids: &[RowId],
        graph: &[Vec<Vec<usize>>],
        scratch: &mut BinaryInsertScratch,
        query_node: usize,
        entry_points: &[(Dist, usize)],
        ef: usize,
        layer: usize,
    ) -> Vec<(Dist, usize)> {
        let query_bits = &vectors[query_node];
        scratch.visited.reset(vectors.len());
        scratch.candidates.clear();
        scratch.results.clear();
        for &(d, n) in entry_points {
            scratch.visited.insert(n);
            scratch.candidates.push(Reverse((d, n)));
            scratch.results.push((d, row_ids[n], n));
        }

        while let Some(Reverse((cd, c))) = scratch.candidates.pop() {
            let worst = scratch
                .results
                .peek()
                .map(|(d, _, _)| *d)
                .unwrap_or(Dist::MAX);
            if cd > worst && scratch.results.len() >= ef {
                break;
            }
            for &e in &graph[c][layer] {
                if scratch.visited.insert(e) {
                    let d = hamming(query_bits, &vectors[e]);
                    scratch.candidates.push(Reverse((d, e)));
                    let worst_key = scratch
                        .results
                        .peek()
                        .map(|(distance, row_id, _)| (*distance, *row_id))
                        .unwrap_or((Dist::MAX, RowId(u64::MAX)));
                    let key = (d, row_ids[e]);
                    if key < worst_key || scratch.results.len() < ef {
                        scratch.results.push((d, row_ids[e], e));
                        if scratch.results.len() > ef {
                            scratch.results.pop();
                        }
                    }
                }
            }
        }
        scratch
            .results
            .drain()
            .map(|(distance, _, node)| (distance, node))
            .collect()
    }

    fn search_layer_with_context(
        &self,
        query_bits: &[u8],
        entry_points: Vec<(Dist, usize)>,
        ef: usize,
        layer: i32,
        context: Option<&AiExecutionContext>,
        // `Some` maps every visited node to the latest node of its row (layer
        // 0). The beam stores that latest vector, once per row. `None` admits
        // the visited node itself, which upper layers need for routing.
        latest: Option<&[usize]>,
    ) -> Result<Vec<(Dist, usize)>> {
        let mut visited: HashSet<usize> = entry_points.iter().map(|(_, n)| *n).collect();
        // Candidate min-heap (by distance) drives exploration. Every unvisited
        // neighbor is pushed so the beam keeps walking the graph even when
        // its `W` set is full of nodes tied with the current candidate — a
        // late node with a strictly smaller distance can only be discovered
        // by walking through equal-distance intermediaries.
        let mut candidates: BinaryHeap<Reverse<(Dist, usize)>> = entry_points
            .iter()
            .map(|(d, n)| Reverse((*d, *n)))
            .collect();
        // Result max-heap (by distance, bounded to `ef`) collects the beam's
        // top hits. Ties break by `RowId` so the final sort is stable.
        let mut beam = LayerBeam {
            results: BinaryHeap::new(),
            admitted_rows: HashSet::new(),
            latest,
            ef,
        };
        for (distance, node) in &entry_points {
            self.admit_search_hit(&mut beam, query_bits, *node, *distance);
        }
        while let Some(Reverse((cd, c))) = candidates.pop() {
            if let Some(context) = context {
                context.checkpoint()?;
            }
            let worst = beam.results.peek().map(|(d, _, _)| *d).unwrap_or(Dist::MAX);
            if cd > worst && beam.results.len() >= ef {
                break;
            }
            for &e in &self.graph[c][layer as usize] {
                if visited.insert(e) {
                    if let Some(context) = context {
                        context.consume(crate::query::work_units(
                            self.bytes_per_vec,
                            crate::query::HAMMING_WORK_QUANTUM,
                        ))?;
                    }
                    let d = hamming(query_bits, &self.vectors[e]);
                    // Always queue the neighbor for further exploration —
                    // even when the result heap is full. The strict-key
                    // admission check below would otherwise stop the beam at
                    // row_ids larger than the worst in `W` and hide strictly
                    // closer nodes reachable through equal-distance hops.
                    // Stale nodes stay on that walk: their edges reach the
                    // latest vector, and layer 0 scores that vector instead
                    // of letting the stale copy occupy a beam slot.
                    candidates.push(Reverse((d, e)));
                    self.admit_search_hit(&mut beam, query_bits, e, d);
                }
            }
        }
        Ok(beam
            .results
            .into_vec()
            .into_iter()
            .map(|(distance, _, node)| (distance, node))
            .collect())
    }

    /// Degree limit for `layer` (M at upper layers, 2M at layer 0).
    /// Test-only structural invariant accessor.
    pub fn degree_limit_for_layer(&self, layer: usize) -> usize {
        if layer == 0 {
            self.m * 2
        } else {
            self.m
        }
    }

    /// Number of nodes reachable from the entry point at `layer` via a BFS
    /// over outgoing edges at that layer. Test-only connectivity probe (see
    /// the spec §7.3 structural invariant). Returns the row ids of every
    /// reachable node in BFS order.
    pub fn reachable_from_entry(&self, layer: usize) -> Vec<RowId> {
        let Some(entry) = self.entry else {
            return Vec::new();
        };
        if layer > self.max_level as usize {
            return Vec::new();
        }
        let mut visited: HashSet<usize> = HashSet::new();
        let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        visited.insert(entry);
        queue.push_back(entry);
        let mut order = Vec::new();
        while let Some(node) = queue.pop_front() {
            order.push(self.row_ids[node]);
            for &n in &self.graph[node][layer] {
                if visited.insert(n) {
                    queue.push_back(n);
                }
            }
        }
        order
    }

    /// Maximum degree observed at `layer` across every node. Test-only.
    pub fn max_adjacency_at(&self, layer: usize) -> usize {
        self.graph
            .iter()
            .filter(|adj| layer < adj.len())
            .map(|adj| adj[layer].len())
            .max()
            .unwrap_or(0)
    }

    /// Maximum top layer present in any node's graph. Test-only.
    pub fn top_layer(&self) -> i32 {
        self.max_level
    }

    /// Number of nodes in the graph. Test-only convenience.
    pub fn node_count(&self) -> usize {
        self.vectors.len()
    }

    #[cfg(test)]
    fn assert_in_degree_exact(&self) {
        let expected = validate_graph_and_compute_in_degree(
            &self.graph,
            self.vectors.len(),
            self.entry,
            self.max_level,
        )
        .expect("graph must be valid");
        assert_eq!(
            self.in_degree, expected,
            "binary HNSW in_degree diverged from actual graph adjacency"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_exact_match_at_distance_zero() {
        let mut h = Hnsw::new(2, 8, 32);
        h.insert(vec![0b1010_1010, 0b0000_1111], RowId(100));
        h.insert(vec![0b0101_0101, 0b1111_0000], RowId(2));
        h.insert(vec![0b1010_1010, 0b0000_1111], RowId(1));
        let top = h.search(&[0b1010_1010, 0b0000_1111], 1, 32);
        assert_eq!(top[0].1, 0); // identical ⇒ distance 0
        assert_eq!(top[0].0, RowId(1));
    }

    /// A row's latest bits must win even when older copies of other rows
    /// still sit in the graph at distance 0 and would otherwise fill `ef`.
    #[test]
    fn search_returns_latest_vector_not_a_stale_copy() {
        let mut h = Hnsw::new(2, 8, 32);
        let target = vec![0b1010_1010, 0b0101_0101];
        let far = vec![0b0101_0101, 0b1010_1010];
        // Decoy rows are first inserted ON the query, then moved far away.
        // Their stale nodes remain distance 0 and used to crowd the beam.
        for row in 0..80u64 {
            h.insert(target.clone(), RowId(row));
        }
        for row in 0..80u64 {
            h.insert(far.clone(), RowId(row));
        }
        h.insert(target.clone(), RowId(7));
        let top = h.search(&target, 1, 16);
        assert_eq!(top.len(), 1, "expected one hit, got {top:?}");
        assert_eq!(
            top[0].0,
            RowId(7),
            "stale distance-0 copies hid the latest vector: {top:?}"
        );
        assert_eq!(top[0].1, 0);
    }

    #[test]
    fn hamming_work_scales_with_vector_width() {
        let mut narrow = Hnsw::new(1, 8, 32);
        narrow.insert(vec![0], RowId(0));
        let narrow_context = AiExecutionContext::new(None, usize::MAX);
        narrow
            .search_with_context(&[0], 1, 32, Some(&narrow_context))
            .unwrap();

        let mut wide = Hnsw::new(128, 8, 32);
        wide.insert(vec![0; 128], RowId(0));
        let wide_context = AiExecutionContext::new(None, usize::MAX);
        wide.search_with_context(&[0; 128], 1, 32, Some(&wide_context))
            .unwrap();

        assert!(wide_context.consumed_work() > narrow_context.consumed_work());
    }

    #[test]
    fn recall_against_brute_force_on_random_data() {
        let n = 300;
        let bpv = 16;
        let mut data: Vec<(Vec<u8>, RowId)> = Vec::with_capacity(n);
        let mut seed = 12345u64;
        for i in 0..n {
            let mut v = vec![0u8; bpv];
            for b in v.iter_mut() {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (seed >> 33) as u8;
            }
            data.push((v, RowId(i as u64)));
        }
        let mut h = Hnsw::new(bpv, 16, 64);
        for (v, rid) in &data {
            h.insert(v.clone(), *rid);
        }

        let brute_topk = |q: &[u8], k: usize| -> std::collections::HashSet<u64> {
            let mut s: Vec<(u32, u64)> =
                data.iter().map(|(v, rid)| (hamming(q, v), rid.0)).collect();
            s.sort_by_key(|(d, _)| *d);
            s.into_iter().take(k).map(|(_, r)| r).collect()
        };

        let mut total_recall = 0.0;
        let queries = 20;
        for qi in 0..queries {
            let q = data[qi * 7 % n].0.clone();
            let truth = brute_topk(&q, 10);
            let got: std::collections::HashSet<u64> =
                h.search(&q, 10, 64).into_iter().map(|(r, _)| r.0).collect();
            let inter = truth.intersection(&got).count() as f64;
            total_recall += inter / 10.0;
        }
        let avg = total_recall / queries as f64;
        assert!(avg >= 0.90, "HNSW recall@10 too low: {avg:.2}");
    }
}

#[inline]
fn l2_norm(v: &[f32]) -> f64 {
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let (chunks, remainder) = v.as_chunks::<4>();
    for c in chunks {
        let x0 = f64::from(c[0]);
        let x1 = f64::from(c[1]);
        let x2 = f64::from(c[2]);
        let x3 = f64::from(c[3]);
        s0 += x0 * x0;
        s1 += x1 * x1;
        s2 += x2 * x2;
        s3 += x3 * x3;
    }
    let mut rem = 0.0f64;
    for &x in remainder {
        let xd = f64::from(x);
        rem += xd * xd;
    }
    ((s0 + s1) + (s2 + s3) + rem).sqrt()
}

#[inline]
fn dot_product(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "dot_product dimension mismatch");
    let mut d0 = 0.0f64;
    let mut d1 = 0.0f64;
    let mut d2 = 0.0f64;
    let mut d3 = 0.0f64;
    let (ac, a_rem) = a.as_chunks::<4>();
    let (bc, b_rem) = b.as_chunks::<4>();
    for (x, y) in ac.iter().zip(bc.iter()) {
        d0 += f64::from(x[0]) * f64::from(y[0]);
        d1 += f64::from(x[1]) * f64::from(y[1]);
        d2 += f64::from(x[2]) * f64::from(y[2]);
        d3 += f64::from(x[3]) * f64::from(y[3]);
    }
    let mut rem = 0.0f64;
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        rem += f64::from(x) * f64::from(y);
    }
    (d0 + d1) + (d2 + d3) + rem
}

#[inline]
fn cosine_distance_with_norms(a: &[f32], norm_a: f64, b: &[f32], norm_b: f64) -> f32 {
    assert_eq!(a.len(), b.len(), "cosine_distance dimension mismatch");
    if norm_a == 0.0 || norm_b == 0.0 {
        return 1.0;
    }
    let denom = norm_a * norm_b;
    if denom == 0.0 || !denom.is_finite() {
        return 1.0;
    }
    let cos = (dot_product(a, b) / denom).clamp(-1.0, 1.0);
    (1.0 - cos) as f32
}

/// Cosine distance `1 - cosine_similarity`. Either zero-norm side yields
/// similarity 0 and distance 1.
pub(crate) fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    cosine_distance_with_norms(a, l2_norm(a), b, l2_norm(b))
}

/// Total-order wrapper so `BinaryHeap` can rank cosine distances.
#[derive(Clone, Copy, Debug)]
struct DistF32(f32);

impl PartialEq for DistF32 {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == std::cmp::Ordering::Equal
    }
}
impl Eq for DistF32 {}
impl PartialOrd for DistF32 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for DistF32 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

#[derive(Default)]
struct DenseInsertScratch {
    visited: VisitedSet,
    candidates: BinaryHeap<Reverse<(DistF32, usize)>>,
    results: BinaryHeap<(DistF32, RowId, usize)>,
    scored: Vec<(f32, usize)>,
    selected: Vec<(f32, usize)>,
    discarded: Vec<(f32, usize)>,
    evicted: Vec<usize>,
}

impl Clone for DenseInsertScratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

#[derive(serde::Deserialize)]
struct DenseHnswSerde {
    dim: usize,
    m: usize,
    ef_construction: usize,
    entry: Option<usize>,
    max_level: i32,
    vectors: Vec<Vec<f32>>,
    row_ids: Vec<RowId>,
    graph: Vec<Vec<Vec<usize>>>,
    rng_state: u64,
}

impl TryFrom<DenseHnswSerde> for DenseHnsw {
    type Error = String;

    fn try_from(raw: DenseHnswSerde) -> std::result::Result<Self, Self::Error> {
        if raw.dim == 0 || raw.m == 0 || raw.ef_construction == 0 {
            return Err("DenseHnsw header parameters must be non-zero".into());
        }
        let n = raw.vectors.len();
        if raw.row_ids.len() != n {
            return Err("DenseHnsw vectors/row_ids length mismatch".into());
        }
        for (i, v) in raw.vectors.iter().enumerate() {
            if v.len() != raw.dim {
                return Err(format!(
                    "DenseHnsw vector {i} length {} != dim {}",
                    v.len(),
                    raw.dim
                ));
            }
            if !v.iter().all(|x| x.is_finite()) {
                return Err(format!("DenseHnsw vector {i} contains non-finite value"));
            }
        }
        let in_degree =
            validate_graph_and_compute_in_degree(&raw.graph, n, raw.entry, raw.max_level)?;
        let norms = raw.vectors.iter().map(|v| l2_norm(v)).collect();
        let mut graph = Self {
            dim: raw.dim,
            m: raw.m,
            ef_construction: raw.ef_construction,
            entry: raw.entry,
            max_level: raw.max_level,
            vectors: raw.vectors,
            row_ids: raw.row_ids,
            graph: raw.graph,
            rng_state: raw.rng_state,
            norms,
            in_degree,
            scratch: DenseInsertScratch::default(),
            row_to_latest_node: HashMap::new(),
        };
        graph.rebuild_row_to_latest_node();
        Ok(graph)
    }
}

/// HNSW over cosine distance on full-precision f32 vectors.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "DenseHnswSerde")]
pub struct DenseHnsw {
    dim: usize,
    m: usize,
    ef_construction: usize,
    entry: Option<usize>,
    max_level: i32,
    vectors: Vec<Vec<f32>>,
    row_ids: Vec<RowId>,
    graph: Vec<Vec<Vec<usize>>>, // graph[node][layer] = neighbor ids
    rng_state: u64,
    #[serde(skip)]
    norms: Vec<f64>,
    #[serde(skip)]
    in_degree: Vec<Vec<u32>>,
    #[serde(skip)]
    scratch: DenseInsertScratch,
    /// Latest node index for each `RowId`. Rebuilt after deserialize; updated
    /// on insert so subset scoring can fetch the current vector in O(1).
    #[serde(skip)]
    row_to_latest_node: HashMap<RowId, usize>,
}

impl DenseHnsw {
    pub fn new(dim: usize, m: usize, ef_construction: usize) -> Self {
        Self {
            dim,
            m,
            ef_construction,
            entry: None,
            max_level: 0,
            vectors: Vec::new(),
            row_ids: Vec::new(),
            graph: Vec::new(),
            rng_state: 0x9E37_79B9_7F4A_7C15, // fixed seed for reproducibility
            norms: Vec::new(),
            in_degree: Vec::new(),
            scratch: DenseInsertScratch::default(),
            row_to_latest_node: HashMap::new(),
        }
    }

    fn rebuild_row_to_latest_node(&mut self) {
        self.row_to_latest_node.clear();
        self.row_to_latest_node.reserve(self.row_ids.len());
        for (node, row_id) in self.row_ids.iter().copied().enumerate() {
            self.row_to_latest_node.insert(row_id, node);
        }
    }

    pub(crate) fn contains_row(&self, row_id: RowId) -> bool {
        self.row_to_latest_node.contains_key(&row_id)
    }

    /// True when the graph holds at least two nodes for the same `RowId`
    /// (e.g., an intra-layer update before seal on a clustered table). O(1).
    pub(crate) fn has_duplicate_rows(&self) -> bool {
        self.row_to_latest_node.len() < self.row_ids.len()
    }

    /// Borrow the latest full-precision f32 vector stored for `row_id` in O(1).
    #[inline]
    pub(crate) fn latest_vector(&self, row_id: RowId) -> Option<&[f32]> {
        self.row_to_latest_node
            .get(&row_id)
            .and_then(|&node| self.vectors.get(node))
            .map(Vec::as_slice)
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    pub(crate) fn options(&self) -> (usize, usize) {
        (self.m, self.ef_construction)
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    pub(crate) fn entries(&self) -> impl Iterator<Item = (Vec<f32>, RowId)> + '_ {
        self.vectors
            .iter()
            .cloned()
            .zip(self.row_ids.iter().copied())
    }

    fn next_uniform(&mut self) -> f64 {
        self.rng_state = self.rng_state.wrapping_add(0x6D2B_79F5);
        let mut z = self.rng_state;
        z = (z ^ (z >> 15)).wrapping_mul(z | 1);
        z ^= z.wrapping_add((z << 7) ^ (z >> 6)).wrapping_mul(z | 61);
        ((z ^ (z >> 14)) >> 8) as f64 / ((1u64 << 56) as f64)
    }

    fn random_level(&mut self) -> i32 {
        let u = self.next_uniform();
        let ml = 1.0 / (self.m.max(2) as f64).ln();
        ((-u.ln() * ml) as i32).clamp(0, MAX_HNSW_LEVEL)
    }

    /// Checked insertion of a full-precision vector bound to `row_id`.
    pub fn try_insert(&mut self, vec: Vec<f32>, row_id: RowId) -> Result<()> {
        self.insert_with_checkpoint(vec, row_id, || Ok(()))
    }

    /// Insert a full-precision vector bound to `row_id`.
    /// Callers accepting untrusted vectors should use [`Self::try_insert`].
    pub fn insert(&mut self, vec: Vec<f32>, row_id: RowId) {
        self.try_insert(vec, row_id)
            .expect("unlimited Dense HNSW insertion cannot fail");
    }

    /// Insert with cooperative checks inside graph traversal and rewiring.
    pub(crate) fn insert_with_checkpoint<F>(
        &mut self,
        vec: Vec<f32>,
        row_id: RowId,
        mut checkpoint: F,
    ) -> Result<()>
    where
        F: FnMut() -> Result<()>,
    {
        if vec.len() != self.dim {
            return Err(crate::MongrelError::InvalidArgument(format!(
                "dense vector length {} does not match index dim {}",
                vec.len(),
                self.dim
            )));
        }
        if !vec.iter().all(|x| x.is_finite()) {
            return Err(crate::MongrelError::InvalidArgument(
                "dense vector contains non-finite value".into(),
            ));
        }
        checkpoint()?;
        let node = self.vectors.len();
        let level = self.random_level();
        let norm = l2_norm(&vec);
        self.vectors.push(vec);
        self.norms.push(norm);
        self.row_ids.push(row_id);
        self.row_to_latest_node.insert(row_id, node);
        self.graph.push((0..=level).map(|_| Vec::new()).collect());
        self.in_degree.push(vec![0u32; (level + 1) as usize]);

        if self.entry.is_none() {
            self.entry = Some(node);
            self.max_level = level;
            return Ok(());
        }
        let entry = self.entry.unwrap();
        let mut ep: Vec<(f32, usize)> = vec![(
            cosine_distance_with_norms(
                &self.vectors[node],
                norm,
                &self.vectors[entry],
                self.norms[entry],
            ),
            entry,
        )];

        for lc in ((level + 1)..=self.max_level).rev() {
            ep = Self::search_layer_insert_with_checkpoint(
                &self.vectors,
                &self.norms,
                &self.row_ids,
                &self.graph,
                &mut self.scratch,
                node,
                &ep,
                1,
                lc as usize,
                &mut checkpoint,
            )?;
        }
        for lc in (0..=level.min(self.max_level)).rev() {
            let layer = lc as usize;
            let candidates = Self::search_layer_insert_with_checkpoint(
                &self.vectors,
                &self.norms,
                &self.row_ids,
                &self.graph,
                &mut self.scratch,
                node,
                &ep,
                self.ef_construction,
                layer,
                &mut checkpoint,
            )?;
            let m_layer = if lc == 0 { self.m * 2 } else { self.m };
            // Wave 3 P2.1: Malkov-Yashunin diversity selection (Algorithm 4 with
            // `keepPrunedConnections = true` and exact-duplicate collapse) so
            // tight duplicate/near-duplicate clusters cannot crowd out diverse
            // escape bridges at graph construction time.
            self.scratch.scored.clear();
            self.scratch.scored.extend_from_slice(&candidates);
            Self::select_neighbors_heuristic_dense(
                &self.vectors,
                &self.norms,
                node,
                m_layer,
                &mut self.scratch.scored,
                &mut self.scratch.selected,
                &mut self.scratch.discarded,
                &mut checkpoint,
            )?;
            let neighbors: Vec<usize> = self.scratch.selected.iter().map(|&(_, n)| n).collect();
            // Bridge-owner invariant (spec §7.4): closest selected neighbor is
            // the designated bridge. If every old neighbor prunes the
            // reciprocal edge, force the bridge to retain the new node while
            // preserving the degree bound.
            let bridge = neighbors.first().copied();
            for &n in &neighbors {
                self.in_degree[n][layer] += 1;
            }
            self.graph[node][layer] = neighbors.clone();
            for &n in &neighbors {
                checkpoint()?;
                if !self.graph[n][layer].contains(&node) {
                    self.graph[n][layer].push(node);
                    self.in_degree[node][layer] += 1;
                }
                if self.graph[n][layer].len() > m_layer {
                    self.scratch.scored.clear();
                    {
                        let nv = &self.vectors[n];
                        let nn = self.norms[n];
                        for &x in &self.graph[n][layer] {
                            self.scratch.scored.push((
                                cosine_distance_with_norms(nv, nn, &self.vectors[x], self.norms[x]),
                                x,
                            ));
                        }
                    }
                    Self::select_neighbors_heuristic_dense(
                        &self.vectors,
                        &self.norms,
                        n,
                        m_layer,
                        &mut self.scratch.scored,
                        &mut self.scratch.selected,
                        &mut self.scratch.discarded,
                        &mut checkpoint,
                    )?;
                    self.scratch.evicted.clear();
                    for &old_x in &self.graph[n][layer] {
                        if !self.scratch.selected.iter().any(|&(_, keep)| keep == old_x) {
                            self.scratch.evicted.push(old_x);
                        }
                    }
                    let adj = &mut self.graph[n][layer];
                    adj.clear();
                    adj.extend(self.scratch.selected.iter().map(|&(_, x)| x));
                    for idx in 0..self.scratch.evicted.len() {
                        let e = self.scratch.evicted[idx];
                        debug_assert!(self.in_degree[e][layer] > 0);
                        self.in_degree[e][layer] -= 1;
                    }
                    // Cascading connectivity preservation (spec §7.4) + Wave 3
                    // P2.1 directed outgoing-edge repair:
                    // 1. If an evicted node lost its only incoming edge, restore
                    //    `node -> e`.
                    // 2. If `n` kept `n -> node` and evicting `e` broke BOTH
                    //    1-hop and 2-hop directed reachability `n -> * -> e`,
                    //    restore a 2-hop directed bridge `n -> node -> e` by
                    //    displacing a redundant intra-cluster neighbor of `node`.
                    let n_kept_new = self.graph[n][layer].contains(&node);
                    for idx in 0..self.scratch.evicted.len() {
                        let e = self.scratch.evicted[idx];
                        if e == node {
                            continue;
                        }
                        if !self.has_incoming_edge(e, layer) {
                            self.preserve_into_new_node_adj_dense(node, e, layer, m_layer);
                        } else if n_kept_new && !self.has_two_hop_path_dense(n, e, layer) {
                            self.preserve_outgoing_bridge_dense(node, e, layer, m_layer);
                        }
                    }
                }
            }
            // Bridge-owner connectivity invariant (spec §7.4).
            if !self.has_incoming_edge(node, layer) {
                if let Some(bridge) = bridge {
                    let force_evicted =
                        self.force_bounded_edge_cosine(bridge, node, layer, m_layer);
                    if let Some(e) = force_evicted {
                        if e != node {
                            if !self.has_incoming_edge(e, layer) {
                                self.preserve_into_new_node_adj_dense(node, e, layer, m_layer);
                            } else if !self.has_two_hop_path_dense(bridge, e, layer) {
                                self.preserve_outgoing_bridge_dense(node, e, layer, m_layer);
                            }
                        }
                    }
                }
            }
            ep = candidates;
        }
        if level > self.max_level {
            self.max_level = level;
            self.entry = Some(node);
        }
        Ok(())
    }

    /// Malkov-Yashunin Algorithm 4 (`SELECT-NEIGHBORS-HEURISTIC` with
    /// `keepPrunedConnections = true`) plus exact-duplicate collapse so dense
    /// duplicate clusters retain diverse long-range escape edges.
    #[allow(clippy::too_many_arguments)]
    fn select_neighbors_heuristic_dense<F>(
        vectors: &[Vec<f32>],
        norms: &[f64],
        base: usize,
        m_layer: usize,
        scored: &mut Vec<(f32, usize)>,
        selected: &mut Vec<(f32, usize)>,
        discarded: &mut Vec<(f32, usize)>,
        checkpoint: &mut F,
    ) -> Result<()>
    where
        F: FnMut() -> Result<()>,
    {
        selected.clear();
        discarded.clear();
        if m_layer == 0 || scored.is_empty() {
            return Ok(());
        }
        scored.retain(|&(_, n)| n != base);
        scored.sort_by(|(da, na), (db, nb)| da.total_cmp(db).then_with(|| na.cmp(nb)));
        let mut seen_nodes = std::collections::HashSet::with_capacity(scored.len());
        scored.retain(|&(_, n)| seen_nodes.insert(n));

        for &(dist_to_base, cand) in scored.iter() {
            checkpoint()?;
            let cand_vec = &vectors[cand];
            let cand_norm = norms[cand];
            let mut occluded = false;
            for &(_, r) in selected.iter() {
                let d_cr = cosine_distance_with_norms(cand_vec, cand_norm, &vectors[r], norms[r]);
                if d_cr < dist_to_base || (dist_to_base == 0.0 && d_cr == 0.0) {
                    occluded = true;
                    break;
                }
            }
            if !occluded {
                selected.push((dist_to_base, cand));
                if selected.len() == m_layer {
                    break;
                }
            } else {
                discarded.push((dist_to_base, cand));
            }
        }
        if selected.len() < m_layer {
            let need = m_layer - selected.len();
            selected.extend(discarded.iter().take(need).copied());
        }
        Ok(())
    }

    /// True when `src` can reach `dst` at `layer` in 1 or 2 directed hops.
    fn has_two_hop_path_dense(&self, src: usize, dst: usize, layer: usize) -> bool {
        let adj = &self.graph[src][layer];
        if adj.contains(&dst) {
            return true;
        }
        adj.iter().any(|&mid| self.graph[mid][layer].contains(&dst))
    }

    /// True when `candidate` in `graph[owner][layer]` is still reachable in 2
    /// directed hops from `owner` via some OTHER neighbor `mid != candidate`.
    fn is_two_hop_redundant_neighbor(&self, owner: usize, candidate: usize, layer: usize) -> bool {
        self.graph[owner][layer]
            .iter()
            .any(|&mid| mid != candidate && self.graph[mid][layer].contains(&candidate))
    }

    /// Restore a directed 2-hop escape bridge `n -> new_node -> target` at
    /// `layer` while strictly preserving `degree_limit` and never isolating any
    /// neighbor (`in_degree > 1`). Only displaces a neighbor that is already
    /// 2-hop redundant from `new_node` (e.g., an intra-cluster peer).
    fn preserve_outgoing_bridge_dense(
        &mut self,
        new_node: usize,
        target: usize,
        layer: usize,
        degree_limit: usize,
    ) {
        if target == new_node || degree_limit == 0 || self.graph[new_node][layer].contains(&target)
        {
            return;
        }
        if self.graph[new_node][layer].len() < degree_limit {
            self.graph[new_node][layer].push(target);
            self.in_degree[target][layer] += 1;
            return;
        }
        let nv = &self.vectors[new_node];
        let nn = self.norms[new_node];
        let mut victim: Option<(usize, f32)> = None;
        for (pos, &x) in self.graph[new_node][layer].iter().enumerate() {
            if self.in_degree[x][layer] <= 1 {
                continue;
            }
            if !self.is_two_hop_redundant_neighbor(new_node, x, layer) {
                continue;
            }
            let d = cosine_distance_with_norms(nv, nn, &self.vectors[x], self.norms[x]);
            if victim.is_none_or(|(_, best_d)| d >= best_d) {
                victim = Some((pos, d));
            }
        }
        if let Some((victim_pos, _)) = victim {
            let displaced = self.graph[new_node][layer][victim_pos];
            self.graph[new_node][layer][victim_pos] = target;
            debug_assert!(self.in_degree[displaced][layer] > 0);
            self.in_degree[displaced][layer] -= 1;
            self.in_degree[target][layer] += 1;
        }
    }

    /// Force the bridge owner to retain `new_node` at `layer` while preserving
    /// the `degree_limit` cap (cosine distance). No-op returning `None` if the
    /// owner already retains `new_node` or has spare capacity; if full, replace
    /// the farthest retained edge and return the evicted node.
    fn force_bounded_edge_cosine(
        &mut self,
        owner: usize,
        new_node: usize,
        layer: usize,
        degree_limit: usize,
    ) -> Option<usize> {
        if self.graph[owner][layer].contains(&new_node) {
            return None;
        }
        if self.graph[owner][layer].len() < degree_limit {
            self.graph[owner][layer].push(new_node);
            self.in_degree[new_node][layer] += 1;
            return None;
        }
        let owner_vec = &self.vectors[owner];
        let owner_norm = self.norms[owner];
        let mut worst_pos: usize = 0;
        let mut worst_d: f32 = -1.0;
        for (pos, &x) in self.graph[owner][layer].iter().enumerate() {
            let d =
                cosine_distance_with_norms(owner_vec, owner_norm, &self.vectors[x], self.norms[x]);
            if d >= worst_d {
                worst_d = d;
                worst_pos = pos;
            }
        }
        let evicted = self.graph[owner][layer][worst_pos];
        self.graph[owner][layer][worst_pos] = new_node;
        debug_assert!(self.in_degree[evicted][layer] > 0);
        self.in_degree[evicted][layer] -= 1;
        self.in_degree[new_node][layer] += 1;
        Some(evicted)
    }

    /// Whether `node` has at least one incoming edge at `layer`. Maintained
    /// in exact O(1) via `in_degree[node][layer]`.
    #[inline]
    fn has_incoming_edge(&self, node: usize, layer: usize) -> bool {
        self.in_degree
            .get(node)
            .and_then(|layers| layers.get(layer))
            .is_some_and(|&deg| deg > 0)
    }

    /// Re-establish a back-edge from the new node to `evicted_node` by
    /// adding `evicted_node` to `new_node`'s adjacency at `layer`. The
    /// degree bound is enforced via cosine distance.
    fn preserve_into_new_node_adj_dense(
        &mut self,
        new_node: usize,
        evicted_node: usize,
        layer: usize,
        degree_limit: usize,
    ) {
        if evicted_node == new_node
            || degree_limit == 0
            || self.graph[new_node][layer].contains(&evicted_node)
        {
            return;
        }
        if self.graph[new_node][layer].len() < degree_limit {
            self.graph[new_node][layer].push(evicted_node);
            self.in_degree[evicted_node][layer] += 1;
            return;
        }
        let nv = &self.vectors[new_node];
        let nn = self.norms[new_node];
        let mut redundant_pos: Option<(usize, f32)> = None;
        let mut safe_pos: Option<(usize, f32)> = None;
        let mut worst_pos: usize = 0;
        let mut worst_d: f32 = -1.0;
        for (pos, &x) in self.graph[new_node][layer].iter().enumerate() {
            let d = cosine_distance_with_norms(nv, nn, &self.vectors[x], self.norms[x]);
            if self.in_degree[x][layer] > 1 {
                if self.is_two_hop_redundant_neighbor(new_node, x, layer)
                    && redundant_pos.is_none_or(|(_, bd)| d >= bd)
                {
                    redundant_pos = Some((pos, d));
                }
                if safe_pos.is_none_or(|(_, bd)| d >= bd) {
                    safe_pos = Some((pos, d));
                }
            }
            if d >= worst_d {
                worst_d = d;
                worst_pos = pos;
            }
        }
        let chosen_pos = redundant_pos
            .or(safe_pos)
            .map(|(pos, _)| pos)
            .unwrap_or(worst_pos);
        // Always replace — the connectivity invariant requires the evicted
        // node to remain reachable from the new node regardless of distance
        // (spec §7.4).
        let displaced = self.graph[new_node][layer][chosen_pos];
        self.graph[new_node][layer][chosen_pos] = evicted_node;
        debug_assert!(self.in_degree[displaced][layer] > 0);
        self.in_degree[displaced][layer] -= 1;
        self.in_degree[evicted_node][layer] += 1;
    }

    /// Checked k-nearest neighbors of `query` (cosine distance).
    pub fn try_search(&self, query: &[f32], k: usize, ef: usize) -> Result<Vec<(RowId, f32)>> {
        // Floor the beam at 2·k (not just k): the engine's candidate-cap loop
        // starts the first ANN probe at exactly k, which starves recall on
        // small top-k queries — the beam finishes before the graph's
        // closer-than-current-worst neighbors get expanded. 2·k matches the
        // recall budget used in the dense recall test.
        let ef = ef.max(k.saturating_mul(2));
        self.search_with_context(query, k, ef, None)
    }

    /// k-nearest neighbors of `query` (cosine distance). `ef` controls beam
    /// width (larger ⇒ higher recall).
    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Vec<(RowId, f32)> {
        self.try_search(query, k, ef)
            .expect("context-free dense HNSW search cannot fail")
    }

    pub fn search_with_context(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        context: Option<&AiExecutionContext>,
    ) -> Result<Vec<(RowId, f32)>> {
        if query.len() != self.dim {
            return Err(crate::MongrelError::InvalidArgument(format!(
                "dense query length {} does not match index dim {}",
                query.len(),
                self.dim
            )));
        }
        if !query.iter().all(|x| x.is_finite()) {
            return Err(crate::MongrelError::InvalidArgument(
                "dense query contains non-finite value".into(),
            ));
        }
        let Some(entry) = self.entry else {
            return Ok(Vec::new());
        };
        if k == 0 {
            return Ok(Vec::new());
        }
        let query_norm = l2_norm(query);
        let ef = ef.max(k);
        if ef >= self.vectors.len() {
            let mut results = Vec::with_capacity(self.row_to_latest_node.len());
            for (node, vector) in self.vectors.iter().enumerate() {
                if self.row_to_latest_node.get(&self.row_ids[node]) != Some(&node) {
                    continue;
                }
                if let Some(context) = context {
                    context.consume(crate::query::work_units(
                        self.dim,
                        crate::query::FLOAT_WORK_QUANTUM,
                    ))?;
                }
                results.push((
                    cosine_distance_with_norms(query, query_norm, vector, self.norms[node]),
                    node,
                ));
            }
            let cmp = |(da, na): &(f32, usize), (db, nb): &(f32, usize)| {
                da.total_cmp(db)
                    .then_with(|| self.row_ids[*na].cmp(&self.row_ids[*nb]))
            };
            if k < results.len() {
                results.select_nth_unstable_by(k, cmp);
                results.truncate(k);
            }
            results.sort_by(cmp);
            return Ok(results
                .into_iter()
                .map(|(distance, node)| (self.row_ids[node], distance))
                .collect());
        }
        if let Some(context) = context {
            context.consume(crate::query::work_units(
                self.dim,
                crate::query::FLOAT_WORK_QUANTUM,
            ))?;
        }
        let mut ep: Vec<(f32, usize)> = vec![(
            cosine_distance_with_norms(query, query_norm, &self.vectors[entry], self.norms[entry]),
            entry,
        )];
        for lc in (1..=self.max_level).rev() {
            ep = self.search_layer_with_context(query, query_norm, ep, 1, lc, context)?;
        }
        let mut results = self.search_layer_with_context(query, query_norm, ep, ef, 0, context)?;
        if self.row_to_latest_node.len() < self.vectors.len() {
            // Duplicate RowIds exist inside this graph: always score each
            // visited row's latest vector and deduplicate by RowId so a stale
            // version can never outrank or shadow the current version.
            let mut latest_by_row: HashMap<RowId, (f32, usize)> =
                HashMap::with_capacity(results.len());
            for (dist, node) in results {
                let row_id = self.row_ids[node];
                let Some(&latest_node) = self.row_to_latest_node.get(&row_id) else {
                    continue;
                };
                if latest_by_row.contains_key(&row_id) {
                    continue;
                }
                let latest_dist = if latest_node == node {
                    dist
                } else {
                    cosine_distance_with_norms(
                        query,
                        query_norm,
                        &self.vectors[latest_node],
                        self.norms[latest_node],
                    )
                };
                latest_by_row.insert(row_id, (latest_dist, latest_node));
            }
            results = latest_by_row.into_values().collect();
        }
        results.sort_by(|(da, na), (db, nb)| {
            da.total_cmp(db)
                .then_with(|| self.row_ids[*na].cmp(&self.row_ids[*nb]))
        });
        Ok(results
            .into_iter()
            .take(k)
            .map(|(d, n)| (self.row_ids[n], d))
            .collect())
    }

    /// Exact cosine scores for `row_ids`, using each row's latest vector.
    pub fn score_subset_with_context(
        &self,
        query: &[f32],
        row_ids: &[RowId],
        k: usize,
        context: Option<&AiExecutionContext>,
    ) -> Result<Vec<(RowId, f32)>> {
        if query.len() != self.dim {
            return Err(crate::MongrelError::InvalidArgument(format!(
                "dense query length {} does not match index dim {}",
                query.len(),
                self.dim
            )));
        }
        if !query.iter().all(|x| x.is_finite()) {
            return Err(crate::MongrelError::InvalidArgument(
                "dense query contains non-finite value".into(),
            ));
        }
        if k == 0 || row_ids.is_empty() {
            return Ok(Vec::new());
        }
        let query_norm = l2_norm(query);
        let mut scored = Vec::with_capacity(row_ids.len());
        for &row_id in row_ids {
            let Some(&node) = self.row_to_latest_node.get(&row_id) else {
                continue;
            };
            if let Some(context) = context {
                context.consume(crate::query::work_units(
                    self.dim,
                    crate::query::FLOAT_WORK_QUANTUM,
                ))?;
            }
            scored.push((
                row_id,
                cosine_distance_with_norms(
                    query,
                    query_norm,
                    &self.vectors[node],
                    self.norms[node],
                ),
            ));
        }
        let cmp = |(left_id, left_d): &(RowId, f32), (right_id, right_d): &(RowId, f32)| {
            left_d
                .total_cmp(right_d)
                .then_with(|| left_id.cmp(right_id))
        };
        if k < scored.len() {
            scored.select_nth_unstable_by(k, cmp);
            scored.truncate(k);
        }
        scored.sort_by(cmp);
        Ok(scored)
    }

    /// Bounded-memory exact streaming top-`k` scan over latest vectors matching
    /// `accept`. Retains only a `k`-entry max-heap rather than materializing
    /// all rows in memory. Returns `(candidates, has_more)`.
    pub(crate) fn exact_scan_filtered_with_context(
        &self,
        query: &[f32],
        k: usize,
        context: Option<&AiExecutionContext>,
        accept: &mut dyn FnMut(RowId) -> bool,
    ) -> Result<(Vec<(RowId, f32)>, bool)> {
        if query.len() != self.dim {
            return Err(crate::MongrelError::InvalidArgument(format!(
                "dense query length {} does not match index dim {}",
                query.len(),
                self.dim
            )));
        }
        if !query.iter().all(|x| x.is_finite()) {
            return Err(crate::MongrelError::InvalidArgument(
                "dense query contains non-finite value".into(),
            ));
        }
        if k == 0 || self.vectors.is_empty() {
            return Ok((Vec::new(), false));
        }
        let query_norm = l2_norm(query);
        let mut heap: BinaryHeap<(DistF32, RowId)> = BinaryHeap::with_capacity(k.min(4096) + 1);
        let mut has_more = false;
        let work = crate::query::work_units(self.dim, crate::query::FLOAT_WORK_QUANTUM);
        for (node, vector) in self.vectors.iter().enumerate() {
            if node & 255 == 0 {
                if let Some(context) = context {
                    context.checkpoint()?;
                }
            }
            let row_id = self.row_ids[node];
            if self.row_to_latest_node.get(&row_id) != Some(&node) {
                continue;
            }
            if !accept(row_id) {
                continue;
            }
            if let Some(context) = context {
                context.consume(work)?;
            }
            let distance = cosine_distance_with_norms(query, query_norm, vector, self.norms[node]);
            let entry = (DistF32(distance), row_id);
            if heap.len() < k {
                heap.push(entry);
            } else if let Some(&worst) = heap.peek() {
                has_more = true;
                if entry < worst {
                    heap.pop();
                    heap.push(entry);
                }
            }
        }
        let mut out: Vec<(RowId, f32)> = heap
            .into_iter()
            .map(|(distance, row_id)| (row_id, distance.0))
            .collect();
        out.sort_unstable_by(|(left_id, left_d), (right_id, right_d)| {
            left_d
                .total_cmp(right_d)
                .then_with(|| left_id.cmp(right_id))
        });
        Ok((out, has_more))
    }

    #[allow(clippy::too_many_arguments)]
    fn search_layer_insert_with_checkpoint<F>(
        vectors: &[Vec<f32>],
        norms: &[f64],
        row_ids: &[RowId],
        graph: &[Vec<Vec<usize>>],
        scratch: &mut DenseInsertScratch,
        query_node: usize,
        entry_points: &[(f32, usize)],
        ef: usize,
        layer: usize,
        checkpoint: &mut F,
    ) -> Result<Vec<(f32, usize)>>
    where
        F: FnMut() -> Result<()>,
    {
        let query = &vectors[query_node];
        let query_norm = norms[query_node];
        scratch.visited.reset(vectors.len());
        scratch.candidates.clear();
        scratch.results.clear();
        for &(distance, node) in entry_points {
            scratch.visited.insert(node);
            scratch.candidates.push(Reverse((DistF32(distance), node)));
            scratch
                .results
                .push((DistF32(distance), row_ids[node], node));
        }

        while let Some(Reverse((candidate_distance, candidate))) = scratch.candidates.pop() {
            checkpoint()?;
            let worst = scratch
                .results
                .peek()
                .map(|(distance, _, _)| distance.0)
                .unwrap_or(f32::INFINITY);
            if candidate_distance.0 > worst && scratch.results.len() >= ef {
                break;
            }
            for &neighbor in &graph[candidate][layer] {
                checkpoint()?;
                if scratch.visited.insert(neighbor) {
                    let distance = cosine_distance_with_norms(
                        query,
                        query_norm,
                        &vectors[neighbor],
                        norms[neighbor],
                    );
                    scratch
                        .candidates
                        .push(Reverse((DistF32(distance), neighbor)));
                    let worst_key = scratch
                        .results
                        .peek()
                        .map(|(distance, row_id, _)| (*distance, *row_id))
                        .unwrap_or((DistF32(f32::INFINITY), RowId(u64::MAX)));
                    if (DistF32(distance), row_ids[neighbor]) < worst_key
                        || scratch.results.len() < ef
                    {
                        scratch
                            .results
                            .push((DistF32(distance), row_ids[neighbor], neighbor));
                        if scratch.results.len() > ef {
                            scratch.results.pop();
                        }
                    }
                }
            }
        }
        Ok(scratch
            .results
            .drain()
            .map(|(distance, _, node)| (distance.0, node))
            .collect())
    }

    fn search_layer_with_context(
        &self,
        query: &[f32],
        query_norm: f64,
        entry_points: Vec<(f32, usize)>,
        ef: usize,
        layer: i32,
        context: Option<&AiExecutionContext>,
    ) -> Result<Vec<(f32, usize)>> {
        let mut visited: HashSet<usize> = HashSet::with_capacity(ef.saturating_mul(4).max(16));
        for &(_, n) in &entry_points {
            visited.insert(n);
        }
        let mut candidates: BinaryHeap<Reverse<(DistF32, usize)>> = entry_points
            .iter()
            .map(|(d, n)| Reverse((DistF32(*d), *n)))
            .collect();
        let mut results: BinaryHeap<(DistF32, RowId, usize)> = entry_points
            .iter()
            .map(|(d, n)| (DistF32(*d), self.row_ids[*n], *n))
            .collect();
        while let Some(Reverse((cd, c))) = candidates.pop() {
            if let Some(context) = context {
                context.checkpoint()?;
            }
            let worst = results.peek().map(|(d, _, _)| d.0).unwrap_or(f32::INFINITY);
            if cd.0 > worst && results.len() >= ef {
                break;
            }
            for &e in &self.graph[c][layer as usize] {
                if visited.insert(e) {
                    if let Some(context) = context {
                        context.consume(crate::query::work_units(
                            self.dim,
                            crate::query::FLOAT_WORK_QUANTUM,
                        ))?;
                    }
                    let d = cosine_distance_with_norms(
                        query,
                        query_norm,
                        &self.vectors[e],
                        self.norms[e],
                    );
                    candidates.push(Reverse((DistF32(d), e)));
                    let worst_key = results
                        .peek()
                        .map(|(distance, row_id, _)| (*distance, *row_id))
                        .unwrap_or((DistF32(f32::INFINITY), RowId(u64::MAX)));
                    if (DistF32(d), self.row_ids[e]) < worst_key || results.len() < ef {
                        results.push((DistF32(d), self.row_ids[e], e));
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }
        }
        Ok(results.into_iter().map(|(d, _, n)| (d.0, n)).collect())
    }

    /// Degree limit for `layer` (M at upper layers, 2M at layer 0).
    /// Test-only structural invariant accessor.
    pub fn degree_limit_for_layer(&self, layer: usize) -> usize {
        if layer == 0 {
            self.m * 2
        } else {
            self.m
        }
    }

    /// Number of nodes reachable from the entry point at `layer` via a BFS
    /// over outgoing edges at that layer. Test-only connectivity probe (see
    /// the spec §7.3 structural invariant). Returns the row ids of every
    /// reachable node in BFS order.
    pub fn reachable_from_entry(&self, layer: usize) -> Vec<RowId> {
        let Some(entry) = self.entry else {
            return Vec::new();
        };
        if layer > self.max_level as usize {
            return Vec::new();
        }
        let mut visited: HashSet<usize> = HashSet::new();
        let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        visited.insert(entry);
        queue.push_back(entry);
        let mut order = Vec::new();
        while let Some(node) = queue.pop_front() {
            order.push(self.row_ids[node]);
            for &n in &self.graph[node][layer] {
                if visited.insert(n) {
                    queue.push_back(n);
                }
            }
        }
        order
    }

    /// Maximum degree observed at `layer` across every node. Test-only.
    pub fn max_adjacency_at(&self, layer: usize) -> usize {
        self.graph
            .iter()
            .filter(|adj| layer < adj.len())
            .map(|adj| adj[layer].len())
            .max()
            .unwrap_or(0)
    }

    /// Maximum top layer present in any node's graph. Test-only.
    pub fn top_layer(&self) -> i32 {
        self.max_level
    }

    /// Number of nodes in the graph. Test-only convenience.
    pub fn node_count(&self) -> usize {
        self.vectors.len()
    }

    /// True iff layer 0 forms a single strongly connected component (every
    /// node can reach every other node along directed outgoing edges). Uses
    /// iterative Tarjan SCC so arbitrarily large graphs never overflow the
    /// stack. Empty and single-node graphs are trivially strongly connected.
    pub fn layer0_strongly_connected(&self) -> bool {
        let n = self.vectors.len();
        if n <= 1 {
            return true;
        }
        let mut index = vec![u32::MAX; n];
        let mut lowlink = vec![u32::MAX; n];
        let mut on_stack = vec![false; n];
        let mut tarjan_stack = Vec::with_capacity(n);
        let mut call_stack: Vec<(usize, usize)> = Vec::new();
        let mut next_index = 0u32;
        let mut scc_count = 0usize;

        for start in 0..n {
            if index[start] != u32::MAX {
                continue;
            }
            index[start] = next_index;
            lowlink[start] = next_index;
            next_index += 1;
            tarjan_stack.push(start);
            on_stack[start] = true;
            call_stack.push((start, 0));

            while let Some((v, next_edge)) = call_stack.last_mut() {
                let v_node = *v;
                let adj = &self.graph[v_node][0];
                if *next_edge < adj.len() {
                    let w = adj[*next_edge];
                    *next_edge += 1;
                    if index[w] == u32::MAX {
                        index[w] = next_index;
                        lowlink[w] = next_index;
                        next_index += 1;
                        tarjan_stack.push(w);
                        on_stack[w] = true;
                        call_stack.push((w, 0));
                    } else if on_stack[w] {
                        lowlink[v_node] = lowlink[v_node].min(index[w]);
                    }
                } else {
                    let completed = v_node;
                    call_stack.pop();
                    if let Some(&(parent, _)) = call_stack.last() {
                        lowlink[parent] = lowlink[parent].min(lowlink[completed]);
                    }
                    if lowlink[completed] == index[completed] {
                        scc_count += 1;
                        while let Some(member) = tarjan_stack.pop() {
                            on_stack[member] = false;
                            if member == completed {
                                break;
                            }
                        }
                    }
                }
            }
        }
        scc_count == 1
    }

    /// Minimum number of layer-0 nodes reachable along outgoing edges from any
    /// upper-layer descent endpoint (nodes with height >= 1 plus `entry`).
    /// Directly checks for `<N` absorbing components reachable after upper-
    /// layer greedy descent.
    pub fn min_reachable_from_upper_layers(&self) -> usize {
        let n = self.vectors.len();
        if n == 0 {
            return 0;
        }
        let mut starts = Vec::new();
        if let Some(entry) = self.entry {
            starts.push(entry);
        }
        for (node, layers) in self.graph.iter().enumerate() {
            if layers.len() > 1 && !starts.contains(&node) {
                starts.push(node);
            }
        }
        let mut min_reach = n;
        let mut visited = vec![false; n];
        let mut queue = std::collections::VecDeque::new();
        for start in starts {
            visited.fill(false);
            queue.clear();
            visited[start] = true;
            queue.push_back(start);
            let mut count = 0usize;
            while let Some(v) = queue.pop_front() {
                count += 1;
                for &w in &self.graph[v][0] {
                    if !visited[w] {
                        visited[w] = true;
                        queue.push_back(w);
                    }
                }
            }
            min_reach = min_reach.min(count);
        }
        min_reach
    }

    #[cfg(test)]
    fn assert_in_degree_exact(&self) {
        let expected = validate_graph_and_compute_in_degree(
            &self.graph,
            self.vectors.len(),
            self.entry,
            self.max_level,
        )
        .expect("graph must be valid");
        assert_eq!(
            self.in_degree, expected,
            "dense HNSW in_degree diverged from actual graph adjacency"
        );
        assert_eq!(self.norms.len(), self.vectors.len());
        for (i, v) in self.vectors.iter().enumerate() {
            assert_eq!(self.norms[i].to_bits(), l2_norm(v).to_bits());
        }
    }
}

#[cfg(test)]
mod dense_tests {
    use super::*;

    #[test]
    fn cosine_zero_norm_is_distance_one() {
        assert_eq!(cosine_distance(&[0.0, 0.0], &[1.0, 0.0]), 1.0);
        assert_eq!(cosine_distance(&[1.0, 0.0], &[0.0, 0.0]), 1.0);
        assert_eq!(cosine_distance(&[0.0, 0.0], &[0.0, 0.0]), 1.0);
    }

    #[test]
    fn cosine_identical_is_distance_zero() {
        let v = [0.5f32, -0.25, 1.0];
        let d = cosine_distance(&v, &v);
        assert!(d.abs() < 1e-6, "identical cosine distance {d}");
    }

    #[test]
    fn dense_finds_exact_match() {
        let mut h = DenseHnsw::new(3, 8, 32);
        h.insert(vec![1.0, 0.0, 0.0], RowId(100));
        h.insert(vec![0.0, 1.0, 0.0], RowId(2));
        h.insert(vec![1.0, 0.0, 0.0], RowId(1));
        let top = h.search(&[1.0, 0.0, 0.0], 1, 32);
        assert_eq!(top[0].1, 0.0);
        assert_eq!(top[0].0, RowId(1));
    }

    #[test]
    fn dense_float_work_scales_with_dim() {
        let mut narrow = DenseHnsw::new(4, 8, 32);
        narrow.insert(vec![1.0; 4], RowId(0));
        let narrow_context = AiExecutionContext::new(None, usize::MAX);
        narrow
            .search_with_context(&[1.0; 4], 1, 32, Some(&narrow_context))
            .unwrap();

        let mut wide = DenseHnsw::new(512, 8, 32);
        wide.insert(vec![1.0; 512], RowId(0));
        let wide_context = AiExecutionContext::new(None, usize::MAX);
        wide.search_with_context(&[1.0; 512], 1, 32, Some(&wide_context))
            .unwrap();

        assert!(wide_context.consumed_work() > narrow_context.consumed_work());
    }

    #[test]
    fn dense_recall_against_brute_force() {
        let n = 300;
        let dim = 32;
        let mut data: Vec<(Vec<f32>, RowId)> = Vec::with_capacity(n);
        let mut seed = 12345u64;
        for i in 0..n {
            let mut v = vec![0f32; dim];
            for b in v.iter_mut() {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                // Signed random in [-1, 1)
                let u = ((seed >> 33) as u32) as f32 / (u32::MAX as f32);
                *b = u * 2.0 - 1.0;
            }
            data.push((v, RowId(i as u64)));
        }
        let mut h = DenseHnsw::new(dim, 16, 64);
        for (v, rid) in &data {
            h.insert(v.clone(), *rid);
        }

        let brute_topk = |q: &[f32], k: usize| -> std::collections::HashSet<u64> {
            let mut s: Vec<(f32, u64)> = data
                .iter()
                .map(|(v, rid)| (cosine_distance(q, v), rid.0))
                .collect();
            s.sort_by(|(da, ra), (db, rb)| da.total_cmp(db).then_with(|| ra.cmp(rb)));
            s.into_iter().take(k).map(|(_, r)| r).collect()
        };

        let mut total_recall = 0.0;
        let queries = 20;
        for qi in 0..queries {
            let q = data[qi * 7 % n].0.clone();
            let truth = brute_topk(&q, 10);
            let got: std::collections::HashSet<u64> =
                h.search(&q, 10, 64).into_iter().map(|(r, _)| r.0).collect();
            let inter = truth.intersection(&got).count() as f64;
            total_recall += inter / 10.0;
        }
        let avg = total_recall / queries as f64;
        assert!(avg >= 0.90, "dense HNSW recall@10 too low: {avg:.2}");
    }

    /// Dense ANN top-k after a churn of deletes + reinserts through the
    /// `search_filtered` visibility filter. HNSW has no cheap node removal,
    /// so a "delete" is modelled by excluding the row id from the visibility
    /// predicate; a "reinsert" hands the index a fresh rid. The two searches
    /// assert the merged HNSW stays consistent with brute-force cosine
    /// ranking across the visible set (regression target for the
    /// `churn_oracle_ann_hnsw_dense` integration oracle).
    #[test]
    fn dense_topk_after_delete_and_reinsert() {
        use crate::index::AnnIndex;
        use crate::schema::AnnQuantization;

        let dim = 8;
        let mut index = AnnIndex::with_quantization(dim, 16, 64, 64, AnnQuantization::Dense);

        // Deterministic signed-random generator so the assertions are stable.
        #[allow(clippy::unusual_byte_groupings)]
        let mut seed: u64 = 0xC0FFEE_1234_5678;
        let next = |s: &mut u64| {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*s >> 33) as u32) as f32 / (u32::MAX as f32);
            u * 2.0 - 1.0
        };

        // 1. Insert 100 vectors with known embeddings (rids 0..100).
        let mut data: Vec<(Vec<f32>, RowId)> = Vec::with_capacity(150);
        for i in 0..100u64 {
            let v: Vec<f32> = (0..dim).map(|_| next(&mut seed)).collect();
            let rid = RowId(i);
            data.push((v.clone(), rid));
            index.insert(&v, rid).unwrap();
        }

        let brute_topk =
            |query: &[f32], k: usize, pool: &[(Vec<f32>, RowId)]| -> Vec<(RowId, f32)> {
                let mut scored: Vec<(RowId, f32)> = pool
                    .iter()
                    .map(|(v, rid)| (*rid, cosine_distance(query, v)))
                    .collect();
                scored.sort_by(|(ra, da), (rb, db)| da.total_cmp(db).then_with(|| ra.0.cmp(&rb.0)));
                scored.truncate(k);
                scored
            };

        // 2. Search top-10 — the 10 closest vectors by cosine among all 100.
        let query = data[0].0.clone();
        let expected_first = brute_topk(&query, 10, &data);
        let first = index.search_filtered(&query, 10, &|_: RowId| true).unwrap();
        assert_eq!(
            first.len(),
            10,
            "first top-10 should return 10 hits (got {})",
            first.len()
        );
        for (rank, (got_rid, _)) in first.iter().enumerate() {
            assert_eq!(
                got_rid.0, expected_first[rank].0 .0,
                "first-search rank {rank}: got rid {} expected {} (brute: {:?})",
                got_rid.0, expected_first[rank].0 .0, expected_first
            );
        }

        // 3. Delete 50 — visibility excludes the first 50 rids.
        let deleted: HashSet<u64> = (0..50).collect();
        let visible = |rid: RowId| !deleted.contains(&rid.0);

        // 4. Re-insert 50 new vectors with fresh rids (100..150).
        for i in 0..50u64 {
            let v: Vec<f32> = (0..dim).map(|_| next(&mut seed)).collect();
            let rid = RowId(100 + i);
            data.push((v.clone(), rid));
            index.insert(&v, rid).unwrap();
        }

        // 5. Search top-10 again — brute-force over the visible set
        //    (50 original non-deleted + 50 newly-inserted = 100).
        let visible_pool: Vec<(Vec<f32>, RowId)> = data
            .iter()
            .filter(|(_, rid)| !deleted.contains(&rid.0))
            .cloned()
            .collect();
        let expected_second = brute_topk(&query, 10, &visible_pool);
        let second = index.search_filtered(&query, 10, &visible).unwrap();
        assert_eq!(
            second.len(),
            10,
            "second top-10 should return 10 hits (got {})",
            second.len()
        );
        for (rank, (got_rid, _)) in second.iter().enumerate() {
            assert_eq!(
                got_rid.0, expected_second[rank].0 .0,
                "second-search rank {rank}: got rid {} expected {} (brute: {:?})",
                got_rid.0, expected_second[rank].0 .0, expected_second
            );
        }
        // No result may be one of the deleted rids.
        for (rid, _) in &second {
            assert!(
                !deleted.contains(&rid.0),
                "deleted rid {} leaked into second top-10",
                rid.0
            );
        }
    }

    #[test]
    fn binary_and_dense_in_degree_matches_graph_after_heavy_prune_and_thaw() {
        // Small M forces heavy pruning, forced bridge evictions, and cascading
        // back-edge preservation across multiple layers.
        let mut bh = Hnsw::new(4, 2, 16);
        let mut dh = DenseHnsw::new(8, 2, 16);
        let mut seed = 0x5150_CAFE_BABEu64;
        let next = |s: &mut u64| {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s
        };
        // Mix dense duplicate clusters, distant outliers, and random vectors.
        for i in 0..250u64 {
            let bits = if i < 40 {
                vec![0xFF; 4]
            } else if i == 40 {
                vec![0x00; 4]
            } else {
                (0..4).map(|_| (next(&mut seed) >> 33) as u8).collect()
            };
            bh.insert(bits, RowId(i));
            if i % 25 == 0 {
                bh.assert_in_degree_exact();
            }

            let vec = if i < 40 {
                vec![1.0f32; 8]
            } else if i == 40 {
                vec![-1.0f32; 8]
            } else if i == 41 {
                vec![0.0f32; 8]
            } else {
                (0..8)
                    .map(|_| {
                        let u = ((next(&mut seed) >> 33) as u32) as f32 / (u32::MAX as f32);
                        u * 2.0 - 1.0
                    })
                    .collect()
            };
            dh.insert(vec, RowId(i));
            if i % 25 == 0 {
                dh.assert_in_degree_exact();
            }
        }
        bh.assert_in_degree_exact();
        dh.assert_in_degree_exact();

        // Serialize/deserialize (thaw) and continue inserting to verify
        // reconstructed in_degree and cached norms remain exact.
        let bh_bytes = bincode::serialize(&bh).unwrap();
        let mut bh_thawed: Hnsw = bincode::deserialize(&bh_bytes).unwrap();
        bh_thawed.assert_in_degree_exact();
        for i in 250..320u64 {
            let bits: Vec<u8> = (0..4).map(|_| (next(&mut seed) >> 33) as u8).collect();
            bh_thawed.insert(bits, RowId(i));
        }
        bh_thawed.assert_in_degree_exact();
        for layer in 0..=bh_thawed.top_layer() as usize {
            assert!(bh_thawed.max_adjacency_at(layer) <= bh_thawed.degree_limit_for_layer(layer));
        }
        assert!(bh_thawed
            .search(&[0x00; 4], 1, 32)
            .iter()
            .any(|(rid, _)| *rid == RowId(40)));

        let dh_bytes = bincode::serialize(&dh).unwrap();
        let mut dh_thawed: DenseHnsw = bincode::deserialize(&dh_bytes).unwrap();
        dh_thawed.assert_in_degree_exact();
        for i in 250..320u64 {
            let vec: Vec<f32> = (0..8)
                .map(|_| {
                    let u = ((next(&mut seed) >> 33) as u32) as f32 / (u32::MAX as f32);
                    u * 2.0 - 1.0
                })
                .collect();
            dh_thawed.insert(vec, RowId(i));
        }
        dh_thawed.assert_in_degree_exact();
        for layer in 0..=dh_thawed.top_layer() as usize {
            assert!(dh_thawed.max_adjacency_at(layer) <= dh_thawed.degree_limit_for_layer(layer));
        }
        assert!(dh_thawed
            .search(&[-1.0f32; 8], 1, 32)
            .iter()
            .any(|(rid, _)| *rid == RowId(40)));
    }

    #[test]
    fn dense_cosine_handles_extreme_finite_magnitudes_without_nan_or_overflow() {
        let huge = [1e38f32, 1e38f32, 0.0, 0.0];
        let huge_orth = [0.0, 0.0, 1e38f32, 1e38f32];
        let tiny = [1e-38f32, 1e-38f32, 0.0, 0.0];
        let tiny_orth = [0.0, 0.0, 1e-38f32, 1e-38f32];

        let d_huge_same = cosine_distance(&huge, &huge);
        assert!(d_huge_same.is_finite() && d_huge_same.abs() < 1e-5);
        let d_huge_orth = cosine_distance(&huge, &huge_orth);
        assert!(d_huge_orth.is_finite() && (d_huge_orth - 1.0).abs() < 1e-5);

        let d_tiny_same = cosine_distance(&tiny, &tiny);
        assert!(d_tiny_same.is_finite() && d_tiny_same.abs() < 1e-5);
        let d_tiny_orth = cosine_distance(&tiny, &tiny_orth);
        assert!(d_tiny_orth.is_finite() && (d_tiny_orth - 1.0).abs() < 1e-5);

        let mut dh = DenseHnsw::new(4, 8, 32);
        dh.insert(huge.to_vec(), RowId(1));
        dh.insert(huge_orth.to_vec(), RowId(2));
        dh.insert(tiny.to_vec(), RowId(3));
        let hits = dh.search(&huge, 2, 16);
        assert_eq!(hits.len(), 2);
        assert!(hits[0].1.is_finite() && hits[0].1 < 1e-4);

        // Low-level public entry points reject mismatched dimensions and non-finite inputs.
        assert!(dh.search_with_context(&[1.0, 2.0], 1, 8, None).is_err());
        assert!(dh
            .search_with_context(&[f32::NAN, 0.0, 0.0, 0.0], 1, 8, None)
            .is_err());
        let mut bh = Hnsw::new(4, 8, 32);
        bh.insert(vec![0xAA; 4], RowId(1));
        assert!(bh.search_with_context(&[0xAA; 2], 1, 8, None).is_err());
    }

    #[test]
    fn hnsw_and_dense_hnsw_try_from_reject_malformed_graphs() {
        #[derive(serde::Serialize)]
        struct BadDense {
            dim: usize,
            m: usize,
            ef_construction: usize,
            entry: Option<usize>,
            max_level: i32,
            vectors: Vec<Vec<f32>>,
            row_ids: Vec<RowId>,
            graph: Vec<Vec<Vec<usize>>>,
            rng_state: u64,
        }
        // Out-of-range neighbor target.
        let bad_target = BadDense {
            dim: 2,
            m: 4,
            ef_construction: 8,
            entry: Some(0),
            max_level: 0,
            vectors: vec![vec![1.0, 0.0]],
            row_ids: vec![RowId(1)],
            graph: vec![vec![vec![99]]],
            rng_state: 1,
        };
        assert!(
            bincode::deserialize::<DenseHnsw>(&bincode::serialize(&bad_target).unwrap()).is_err()
        );

        // Non-finite vector component.
        let bad_nan = BadDense {
            dim: 2,
            m: 4,
            ef_construction: 8,
            entry: Some(0),
            max_level: 0,
            vectors: vec![vec![f32::NAN, 0.0]],
            row_ids: vec![RowId(1)],
            graph: vec![vec![vec![]]],
            rng_state: 1,
        };
        assert!(bincode::deserialize::<DenseHnsw>(&bincode::serialize(&bad_nan).unwrap()).is_err());

        // Neighbor absent from upper layer (node 0 has 2 layers, node 1 only has 1).
        let bad_layer = BadDense {
            dim: 2,
            m: 4,
            ef_construction: 8,
            entry: Some(0),
            max_level: 1,
            vectors: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            row_ids: vec![RowId(1), RowId(2)],
            graph: vec![vec![vec![1], vec![1]], vec![vec![0]]],
            rng_state: 1,
        };
        assert!(
            bincode::deserialize::<DenseHnsw>(&bincode::serialize(&bad_layer).unwrap()).is_err()
        );

        // Binary Hnsw wrong vector width.
        #[derive(serde::Serialize)]
        struct BadBinary {
            bytes_per_vec: usize,
            m: usize,
            ef_construction: usize,
            entry: Option<usize>,
            max_level: i32,
            vectors: Vec<Vec<u8>>,
            row_ids: Vec<RowId>,
            graph: Vec<Vec<Vec<usize>>>,
            rng_state: u64,
        }
        let bad_bin = BadBinary {
            bytes_per_vec: 4,
            m: 4,
            ef_construction: 8,
            entry: Some(0),
            max_level: 0,
            vectors: vec![vec![1, 2]], // width 2 != 4
            row_ids: vec![RowId(1)],
            graph: vec![vec![vec![]]],
            rng_state: 1,
        };
        assert!(bincode::deserialize::<Hnsw>(&bincode::serialize(&bad_bin).unwrap()).is_err());
    }

    #[test]
    fn checked_try_insert_and_try_search_return_errors_instead_of_panicking() {
        let mut bin = Hnsw::new(4, 8, 32);
        assert!(bin.try_insert(vec![1, 2], RowId(1)).is_err());
        bin.try_insert(vec![1, 2, 3, 4], RowId(1)).unwrap();
        assert!(bin.try_search(&[1, 2], 1, 8).is_err());
        assert_eq!(bin.try_search(&[1, 2, 3, 4], 1, 8).unwrap().len(), 1);

        let mut dense = DenseHnsw::new(3, 8, 32);
        assert!(dense.try_insert(vec![1.0, 2.0], RowId(1)).is_err());
        assert!(dense
            .try_insert(vec![1.0, f32::NAN, 0.0], RowId(1))
            .is_err());
        assert!(dense
            .try_insert(vec![1.0, f32::INFINITY, 0.0], RowId(1))
            .is_err());
        dense.try_insert(vec![1.0, 0.0, 0.0], RowId(1)).unwrap();
        assert!(dense.try_search(&[1.0, 0.0], 1, 8).is_err());
        assert!(dense.try_search(&[f32::NAN, 0.0, 0.0], 1, 8).is_err());
        assert_eq!(dense.try_search(&[1.0, 0.0, 0.0], 1, 8).unwrap().len(), 1);
    }
}
