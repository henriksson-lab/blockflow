//! Faithful feature-space evaluation from upstream `src/evaluation/{coverage,knn}.py`.
//!
//! Translated from MIT-licensed upstream commit
//! `9615f037562c2ea57cf163381d7103bd01a778a2`; see LICENSE-UPSTREAM.
//! These helpers consume feature banks, not images or external training models.
use anyhow::{ensure, Result};
use std::collections::{BTreeMap, BTreeSet};
use tch::{Device, Kind, Tensor};

fn feature_pair(a: &Tensor, b: &Tensor) -> Result<()> {
    ensure!(
        a.dim() == 2 && b.dim() == 2,
        "feature banks must have shape [N, D]"
    );
    ensure!(
        a.size()[1] == b.size()[1] && a.size()[1] > 0,
        "feature widths must match and be positive"
    );
    Ok(())
}
fn labels_match(features: &Tensor, labels: &Tensor) -> Result<()> {
    ensure!(
        labels.dim() == 1 && labels.size()[0] == features.size()[0],
        "labels must have shape [N] matching their feature bank"
    );
    ensure!(labels.kind() == Kind::Int64, "class labels must be int64");
    Ok(())
}
fn normalize(features: &Tensor) -> Result<Tensor> {
    let norm = features
        .f_norm_scalaropt_dim(2., [-1], true)?
        .f_clamp_min(1e-12)?;
    Ok(features.f_div(&norm)?)
}

/// Fraction of real feature vectors whose k-nearest-real-neighbor ball contains
/// a synthetic feature vector. Features are cast to float32 and L2-normalized;
/// distance is Euclidean chord distance. Self-neighbors are excluded and ball
/// membership uses a strict `<` comparison, including for zero-radius balls.
/// Returns NaN when the synthetic bank is empty or there are fewer than k+1 reals.
/// This matches upstream's dense O(N_real² + N_real*N_synth) distance matrices.
pub fn coverage(real: &Tensor, synth: &Tensor, k: i64) -> Result<f64> {
    feature_pair(real, synth)?;
    ensure!(k > 0, "k must be positive");
    ensure!(
        real.device() == synth.device(),
        "coverage banks must share a device"
    );
    if synth.size()[0] == 0 || real.size()[0] <= k {
        return Ok(f64::NAN);
    }
    tch::no_grad(|| -> Result<f64> {
        let real = normalize(&real.f_to_kind(Kind::Float)?)?;
        let synth = normalize(&synth.f_to_kind(Kind::Float)?)?;
        let mut distances = Tensor::f_cdist(&real, &real, 2., None)?;
        let _ = distances.f_fill_diagonal_(f64::INFINITY, false)?;
        let radii = distances.f_kthvalue(k, 1, false)?.0;
        let cross = Tensor::f_cdist(&real, &synth, 2., None)?;
        Ok(cross
            .f_lt_tensor(&radii.f_unsqueeze(1)?)?
            .f_any_dim(1, false)?
            .f_to_kind(Kind::Float)?
            .f_mean(Kind::Float)?
            .double_value(&[]))
    })
}

/// Evaluate each class present in the distilled/support bank (`feats`, `labels`)
/// against that class's real validation bank (`qfeats`, `qlabels`). Classes found
/// only in validation are omitted; missing or too-small validation classes yield NaN.
/// Labels may live on CPU while their feature banks live on an accelerator.
pub fn per_class_coverage(
    feats: &Tensor,
    labels: &Tensor,
    qfeats: &Tensor,
    qlabels: &Tensor,
    k: i64,
) -> Result<BTreeMap<i64, f64>> {
    feature_pair(feats, qfeats)?;
    labels_match(feats, labels)?;
    labels_match(qfeats, qlabels)?;
    ensure!(k > 0, "k must be positive");
    let classes: BTreeSet<i64> = Vec::<i64>::try_from(labels.f_to_device(Device::Cpu)?)?
        .into_iter()
        .collect();
    let mut out = BTreeMap::new();
    for class in classes {
        let support = feats.f_index(&[Some(labels.f_eq(class)?.f_to_device(feats.device())?)])?;
        let query = qfeats.f_index(&[Some(qlabels.f_eq(class)?.f_to_device(qfeats.device())?)])?;
        out.insert(class, coverage(&query, &support, k)?);
    }
    Ok(out)
}

/// Top-1 accuracy in percent for uniform-vote cosine k-NN, with bounded query
/// chunks. k is capped at support size. Equal vote counts choose the lowest class
/// index; equal similarities use LibTorch's topk ordering, exactly as upstream
/// (there is no added stable tie-breaker). Unlike upstream's runtime exceptions,
/// invalid inputs, including empty query/support banks, return an error.
pub fn knn_accuracy(
    query_feats: &Tensor,
    query_labels: &Tensor,
    support_feats: &Tensor,
    support_labels: &Tensor,
    k: i64,
    chunk_size: i64,
) -> Result<f64> {
    feature_pair(query_feats, support_feats)?;
    labels_match(query_feats, query_labels)?;
    labels_match(support_feats, support_labels)?;
    ensure!(k > 0 && chunk_size > 0, "k and chunk_size must be positive");
    let nq = query_feats.size()[0];
    let ns = support_feats.size()[0];
    ensure!(nq > 0 && ns > 0, "query and support banks must be nonempty");
    ensure!(
        query_feats.kind() == support_feats.kind(),
        "kNN feature dtypes must match"
    );
    ensure!(
        matches!(
            query_feats.kind(),
            Kind::Float | Kind::Double | Kind::Half | Kind::BFloat16
        ),
        "kNN features must have floating-point dtype"
    );
    ensure!(
        support_labels.f_min()?.int64_value(&[]) >= 0,
        "support labels must be nonnegative"
    );
    let classes = support_labels
        .f_max()?
        .int64_value(&[])
        .checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("class index overflow"))?;
    tch::no_grad(|| -> Result<f64> {
        let device = support_feats.device();
        let queries = normalize(query_feats)?;
        let support_t = normalize(support_feats)?.f_transpose(0, 1)?;
        let support_labels = support_labels.f_to_device(device)?;
        let k = k.min(ns);
        let mut correct = 0i64;
        let mut start = 0;
        while start < nq {
            let count = chunk_size.min(nq - start);
            let q = queries.f_narrow(0, start, count)?.f_to_device(device)?;
            let indices = q.f_matmul(&support_t)?.f_topk(k, 1, true, true)?.1;
            let neighbors = support_labels
                .f_index_select(0, &indices.f_reshape([-1])?)?
                .f_reshape([count, k])?;
            let ones = Tensor::f_ones([count, k], (Kind::Float, device))?;
            let votes = Tensor::f_zeros([count, classes], (Kind::Float, device))?
                .f_scatter_add(1, &neighbors, &ones)?;
            let truth = query_labels
                .f_narrow(0, start, count)?
                .f_to_device(device)?;
            correct += votes
                .f_argmax(1, false)?
                .f_eq_tensor(&truth)?
                .f_sum(Kind::Int64)?
                .int64_value(&[]);
            start += count;
        }
        Ok(100. * correct as f64 / nq as f64)
    })
}
