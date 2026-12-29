use super::{SearchReadContext, Table};
use crate::embedding::{
    RetrievalProviders, DEFAULT_MAX_EMBEDDING_INPUT_BYTES, DEFAULT_MAX_EMBEDDING_TEXTS,
    DEFAULT_MAX_EMBEDDING_TEXT_BYTES,
};
use crate::query::{
    AiExecutionContext, ComponentScore, Fusion, NamedRetriever, Rerank, Retriever, RetrieverScore,
    SearchAfter, SearchRequest, MAX_RETRIEVER_WEIGHT,
};
use crate::schema::{AnnQuantization, ColumnFlags, TypeId};
use crate::{EmbeddingSource, MongrelError, Result, RowId, Value};
use std::collections::{HashMap, HashSet};

pub(super) type Ranked = (RowId, f64, Vec<ComponentScore>, Option<f32>, f64);

fn invalid(message: &str) -> MongrelError {
    MongrelError::InvalidArgument(message.into())
}

impl Table {
    pub(super) fn sparse_source(&self, id: u16) -> Result<&EmbeddingSource> {
        self.schema
            .columns
            .iter()
            .find(|c| c.id == id)
            .and_then(|c| c.embedding_source.as_ref())
            .filter(|s| {
                matches!(s, EmbeddingSource::GeneratedSparse { .. })
                    && self.sparse.contains_key(&id)
            })
            .ok_or_else(|| invalid("LearnedSparse requires a managed sparse index"))
    }

    pub(super) fn validate_local_search(
        &self,
        request: &SearchRequest,
        providers: Option<&RetrievalProviders<'_>>,
        after: Option<SearchAfter>,
    ) -> Result<()> {
        if after.is_some() {
            return Err(invalid("local hybrid search does not support pagination"));
        }
        if providers.is_none()
            && (self.is_shared()
                || self.wal_is_read_only()
                || request
                    .retrievers
                    .iter()
                    .any(|r| matches!(r.retriever, Retriever::LearnedSparse { .. }))
                || matches!(request.rerank, Some(Rerank::CrossEncoder { .. })))
        {
            return Err(invalid(
                "local hybrid search requires principal-aware Database search",
            ));
        }
        let z_score = matches!(request.fusion, Fusion::WeightedZScore);
        for leg in &request.retrievers {
            let id = leg.retriever.column_id();
            if matches!(&leg.retriever, Retriever::Bm25 {query,..} if query.len() > DEFAULT_MAX_EMBEDDING_TEXT_BYTES)
            {
                return Err(invalid("BM25 query exceeds hybrid text limit"));
            }
            if leg.weight == 0.0 {
                return Err(invalid("local hybrid search requires positive weights"));
            }
            if z_score {
                if self
                    .schema
                    .columns
                    .iter()
                    .any(|c| c.id == id && c.flags.contains(ColumnFlags::NULLABLE))
                    || self
                        .schema
                        .indexes
                        .iter()
                        .any(|i| i.column_id == id && i.predicate.is_some())
                {
                    return Err(invalid(
                        "WeightedZScore requires non-null columns and full indexes",
                    ));
                }
                match &leg.retriever {
                    Retriever::Ann { .. }
                        if !matches!(self.ann[&id].quantization(), AnnQuantization::Dense) =>
                    {
                        return Err(invalid("WeightedZScore requires dense cosine ANN"))
                    }
                    Retriever::MinHash { .. } => {
                        return Err(invalid("WeightedZScore does not support MinHash"))
                    }
                    _ => {}
                }
            }
        }
        let (depth, weight, max_depth, max_weight) = match &request.rerank {
            Some(Rerank::AdjacentPairs {
                candidate_limit,
                weight,
            }) => {
                if !matches!(request.retrievers.as_slice(), [NamedRetriever { retriever: Retriever::Bm25 { k, .. }, .. }] if k >= candidate_limit)
                {
                    return Err(invalid(
                        "AdjacentPairs requires one BM25 leg covering candidate_limit",
                    ));
                }
                (
                    candidate_limit,
                    weight,
                    DEFAULT_MAX_EMBEDDING_TEXTS - 1,
                    MAX_RETRIEVER_WEIGHT,
                )
            }
            Some(Rerank::CrossEncoder {
                text_column,
                query,
                provider,
                candidate_limit,
                weight,
            }) => {
                if !self.schema.columns.iter().any(|c| {
                    c.id == *text_column && c.ty == TypeId::Bytes && c.embedding_source.is_none()
                }) || query.trim().is_empty()
                    || query.len() > DEFAULT_MAX_EMBEDDING_TEXT_BYTES
                    || provider.dimension != 1
                {
                    return Err(invalid(
                        "CrossEncoder requires a text column, bounded query and scalar provider",
                    ));
                }
                provider
                    .validate_retrieval()
                    .map_err(MongrelError::EmbeddingIdentity)?;
                (
                    candidate_limit,
                    weight,
                    DEFAULT_MAX_EMBEDDING_TEXTS - 1,
                    1.0,
                )
            }
            Some(Rerank::ExactVector { .. }) => {
                return Err(invalid(
                    "ExactVector is unsupported with local hybrid search",
                ))
            }
            None => return Ok(()),
        };
        if *depth < request.limit
            || *depth > max_depth
            || !weight.is_finite()
            || !(0.0..=max_weight).contains(weight)
        {
            return Err(invalid("invalid text rerank candidate_limit or weight"));
        }
        Ok(())
    }

    pub(super) fn complete_z_scores(
        &self,
        legs: &[&NamedRetriever],
        buffers: Vec<Vec<(RowId, f64)>>,
        fused: &mut HashMap<RowId, (f64, Vec<ComponentScore>)>,
        context: Option<&AiExecutionContext>,
        read: &mut SearchReadContext<'_>,
    ) -> Result<()> {
        let mut ids: Vec<_> = fused.keys().copied().collect();
        ids.sort_unstable();
        let slots: HashMap<_, _> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let total = legs.iter().map(|leg| leg.weight).sum::<f64>();
        let n = ids.len() as f64;
        let mut scores = vec![0.0; ids.len()];
        let mut order: Vec<_> = (0..ids.len()).collect();
        for (leg, buffer) in legs.iter().zip(buffers) {
            if let Some(ctx) = context {
                ctx.consume(buffer.len() + ids.len() * 4)?;
            }
            scores.fill(0.0);
            let mut raw = vec![RetrieverScore::SparseDotProduct(0.0); ids.len()];
            if let Retriever::Ann {
                column_id, query, ..
            } = &leg.retriever
            {
                let index = &self.ann[column_id];
                let distances = if self.ann_subset_needs_visible_vectors(read.snapshot)? {
                    self.score_visible_ann_subset(
                        index,
                        query,
                        *column_id,
                        &ids,
                        ids.len(),
                        context,
                        read,
                    )?
                } else {
                    index.score_subset_with_context(query, &ids, ids.len(), context)?
                };
                if distances.len() != ids.len() {
                    return Err(invalid("incomplete cosine scores"));
                }
                for (id, distance) in distances {
                    let crate::index::AnnDistance::Cosine(d) = distance else {
                        return Err(invalid("expected cosine distance"));
                    };
                    let i = slots[&id];
                    scores[i] = 1.0 - f64::from(d);
                    raw[i] = RetrieverScore::AnnCosineDistance(d);
                }
            } else {
                // Only authorized IDs have slots. Absence from the full buffer means no overlap.
                for (id, score) in buffer {
                    if let Some(&i) = slots.get(&id) {
                        scores[i] = score;
                    }
                }
                for (value, &score) in raw.iter_mut().zip(&scores) {
                    *value = if matches!(leg.retriever, Retriever::Bm25 { .. }) {
                        RetrieverScore::Bm25(score)
                    } else {
                        RetrieverScore::SparseDotProduct(score)
                    };
                }
            }
            let mean = scores.iter().sum::<f64>() / n;
            let sd = (scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / n).sqrt();
            if !sd.is_finite() {
                return Err(invalid("nonfinite score distribution"));
            }
            order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            let name: std::sync::Arc<str> = leg.name.as_str().into();
            for (rank, &i) in order.iter().enumerate() {
                let contribution = if sd <= 1e-12 {
                    0.0
                } else {
                    leg.weight / total * ((scores[i] - mean) / sd)
                };
                let (score, parts) = fused.get_mut(&ids[i]).expect("union member");
                *score += contribution;
                if !score.is_finite() {
                    return Err(invalid("nonfinite fusion score"));
                }
                parts.push(ComponentScore {
                    retriever_name: name.clone(),
                    rank: rank + 1,
                    raw_score: raw[i],
                    contribution,
                });
            }
        }
        Ok(())
    }

    pub(super) fn rerank_text(
        &self,
        request: &SearchRequest,
        ranked: &mut Vec<Ranked>,
        context: Option<&AiExecutionContext>,
        read: &mut SearchReadContext<'_>,
        providers: Option<&RetrievalProviders<'_>>,
    ) -> Result<()> {
        let (column, query, depth, weight, provider) = match &request.rerank {
            Some(Rerank::AdjacentPairs {
                candidate_limit,
                weight,
            }) => {
                let Retriever::Bm25 {
                    column_id, query, ..
                } = &request.retrievers[0].retriever
                else {
                    unreachable!()
                };
                (*column_id, query, *candidate_limit, *weight, None)
            }
            Some(Rerank::CrossEncoder {
                text_column,
                query,
                candidate_limit,
                weight,
                provider,
            }) => (
                *text_column,
                query,
                *candidate_limit,
                *weight,
                Some(provider),
            ),
            _ => unreachable!(),
        };
        if let Some(ctx) = context {
            ctx.consume(ranked.len())?;
        }
        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.truncate(depth);
        let ids: Vec<_> = ranked.iter().map(|r| r.0).collect();
        let _memory = providers
            .map(|p| p.reserve(DEFAULT_MAX_EMBEDDING_INPUT_BYTES))
            .transpose()?;
        let mut remaining = DEFAULT_MAX_EMBEDDING_INPUT_BYTES - query.len();
        let values = read.gather_column_for_rids_with_context(&ids, column, context)?;
        if values.len() != ids.len() {
            return Err(invalid("missing rerank row"));
        }
        let docs = values
            .iter()
            .map(|(_, cell)| {
                let Value::Bytes(bytes) = cell else {
                    return Err(invalid("missing text for rerank"));
                };
                if bytes.len() > DEFAULT_MAX_EMBEDDING_TEXT_BYTES || bytes.len() > remaining {
                    return Err(invalid("rerank text exceeds input budget"));
                }
                remaining -= bytes.len();
                if let Some(ctx) = context {
                    ctx.consume(crate::query::work_units(
                        bytes.len(),
                        crate::query::PARSE_WORK_QUANTUM,
                    ))?;
                }
                std::str::from_utf8(bytes).map_err(|_| invalid("rerank requires UTF-8 text"))
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(identity) = provider {
            let logits = providers
                .expect("validated provider access")
                .rerank(identity, query, &docs)?;
            let (min_f, range_f) = scale(ranked.iter().map(|r| r.1))?;
            let (min_l, range_l) = scale(logits.iter().copied())?;
            for (hit, logit) in ranked.iter_mut().zip(logits) {
                hit.4 = (1.0 - weight) * ((hit.1 - min_f) / range_f)
                    + weight * ((logit - min_l) / range_l);
            }
        } else {
            let config = &self.bm25[&column].options().analyzer;
            let tokens = crate::index::analyze_text(query, config);
            let pairs: HashSet<_> = tokens.windows(2).collect();
            let bm25 = |hit: &Ranked| match hit.2[0].raw_score {
                RetrieverScore::Bm25(s) => s,
                _ => unreachable!(),
            };
            let best = bm25(&ranked[0]);
            if best <= 0.0 || !best.is_finite() {
                return Err(invalid("invalid top BM25 score"));
            }
            for (hit, doc) in ranked.iter_mut().zip(docs) {
                if let Some(ctx) = context {
                    ctx.checkpoint()?;
                }
                let terms = crate::index::analyze_text(doc, config);
                let found: HashSet<_> = terms
                    .windows(2)
                    .filter(|pair| pairs.contains(pair))
                    .collect();
                hit.4 =
                    bm25(hit) / best + weight * (found.len() as f64 / pairs.len().max(1) as f64);
            }
        }
        Ok(())
    }
}

fn scale(values: impl Iterator<Item = f64>) -> Result<(f64, f64)> {
    let (min, max) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
        (lo.min(x), hi.max(x))
    });
    let range = (max - min).max(1e-12);
    if !range.is_finite() {
        return Err(invalid("nonfinite rerank range"));
    }
    Ok((min, range))
}
