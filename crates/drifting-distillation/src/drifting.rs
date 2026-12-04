//! Translation of src/distillation/drifting.py at upstream
//! 9615f037562c2ea57cf163381d7103bd01a778a2. See LICENSE-UPSTREAM.
use anyhow::{ensure, Result};
use tch::{no_grad, Kind, Tensor};

pub struct LossStats {
    pub loss: Tensor,
    pub positive_magnitude: Tensor,
    pub negative_magnitude: Tensor,
    pub raw_field_rms: Tensor,
}

/// One named feature preserves upstream insertion order and sample-major layout.
pub struct Feature {
    pub name: String,
    pub values: Tensor,
}
pub type Features = Vec<Feature>;

pub fn single_feature_loss(
    gen_feat: &Tensor,
    pos_feat: &Tensor,
    g: i64,
    p: i64,
    temps: &[f64],
) -> Result<LossStats> {
    ensure!(
        g > 0 && p > 0 && !temps.is_empty(),
        "positive sample counts and temperatures required"
    );
    ensure!(
        temps.iter().all(|t| t.is_finite() && *t > 0.),
        "temperatures must be finite and positive"
    );
    ensure!(
        gen_feat.dim() == 2 && pos_feat.dim() == 2,
        "features must have shape [samples*locations,channels]"
    );
    let c = gen_feat.size()[1];
    ensure!(
        c > 0 && gen_feat.size()[0] % g == 0 && pos_feat.size()[1] == c,
        "incompatible feature shape"
    );
    let locs = gen_feat.size()[0] / g;
    ensure!(
        locs > 0 && pos_feat.size()[0] == p * locs,
        "real and synthetic feature locations differ"
    );
    ensure!(
        gen_feat.device() == pos_feat.device(),
        "features must share a device"
    );
    let gen = gen_feat.reshape([g, locs, c]).permute([1, 0, 2]);
    let pos = pos_feat.reshape([p, locs, c]).permute([1, 0, 2]);
    let (s, v, vp, vn, raw) = no_grad(|| {
        let detached = gen.detach();
        let d_pos = Tensor::cdist(&detached, &pos, 2., None);
        let d_neg = Tensor::cdist(&detached, &detached, 2., None);
        let sqrt_c = (c as f64).sqrt();
        let mean_dist = Tensor::cat(&[d_pos.flatten(0, -1), d_neg.flatten(0, -1)], 0)
            .mean(None::<Kind>)
            .clamp_min(1e-8);
        let s = &mean_dist / sqrt_c;
        let diagonal = Tensor::eye(g, (Kind::Bool, gen.device())).unsqueeze(0);
        let d_neg = d_neg.masked_fill(&diagonal, 1e6);
        let dp = &d_pos / &s;
        let dn = &d_neg / &s;
        let phi_pos = &pos / &s;
        let phi_neg = &detached / &s;
        let mut v = Tensor::zeros([locs, g, c], (gen.kind(), gen.device()));
        let mut vp = v.zeros_like();
        let mut vn = v.zeros_like();
        let mut raw = v.zeros_like();
        for tau in temps {
            let logits = Tensor::cat(&[-&dp / (*tau * sqrt_c), -&dn / (*tau * sqrt_c)], -1);
            let a = (logits.softmax(-1, None::<Kind>) * logits.softmax(-2, None::<Kind>))
                .clamp_min(1e-6)
                .sqrt();
            let ap = a.narrow(-1, 0, p);
            let an = a.narrow(-1, p, g);
            let wp = &ap * an.sum_dim_intlist([-1i64].as_slice(), true, None::<Kind>);
            let wn = &an * ap.sum_dim_intlist([-1i64].as_slice(), true, None::<Kind>);
            let vpt = wp.matmul(&phi_pos);
            let vnt = wn.matmul(&phi_neg);
            let vt = &vpt - &vnt;
            let lam = (vt
                .pow_tensor_scalar(2)
                .sum_dim_intlist([-1i64].as_slice(), false, None::<Kind>)
                .mean(None::<Kind>)
                / (c as f64))
                .sqrt()
                .clamp_min(1e-8);
            raw = &raw + &vt;
            v = &v + &vt / &lam;
            vp = &vp + &vpt / &lam;
            vn = &vn + &vnt / &lam;
        }
        (s, v, vp, vn, raw)
    });
    let phi_gen = (&gen / s).permute([1, 0, 2]).reshape([g * locs, c]);
    let target = phi_gen.detach() + v.permute([1, 0, 2]).reshape([g * locs, c]);
    let loss = phi_gen.mse_loss(&target, tch::Reduction::Mean);
    let positive_magnitude = vp.norm_scalaropt_dim(2., [-1i64], false).mean(None::<Kind>);
    let negative_magnitude = vn.norm_scalaropt_dim(2., [-1i64], false).mean(None::<Kind>);
    let raw_field_rms = (raw
        .pow_tensor_scalar(2)
        .sum_dim_intlist([-1i64].as_slice(), false, None::<Kind>)
        .mean(None::<Kind>)
        / (c as f64))
        .sqrt();
    Ok(LossStats {
        loss,
        positive_magnitude,
        negative_magnitude,
        raw_field_rms,
    })
}

pub fn drifting_loss<F>(
    syn: &Tensor,
    pos: &Features,
    temps: &[f64],
    extractor: F,
) -> Result<LossStats>
where
    F: FnOnce(&Tensor) -> Result<Features>,
{
    ensure!(
        syn.dim() == 4 && syn.size()[0] > 0,
        "synthetic input must be nonempty BCHW"
    );
    let generated = extractor(syn)?;
    ensure!(
        !generated.is_empty() && generated.len() == pos.len(),
        "extractor feature groups differ"
    );
    let g = syn.size()[0];
    let mut total = Tensor::zeros([], (syn.kind(), syn.device()));
    let mut pm = total.zeros_like();
    let mut nm = total.zeros_like();
    let mut rr = total.zeros_like();
    let mut names = std::collections::HashSet::new();
    ensure!(
        pos.iter().all(|f| names.insert(f.name.as_str())),
        "duplicate positive feature names"
    );
    let mut generated_names = std::collections::HashSet::new();
    for feature in &generated {
        ensure!(
            generated_names.insert(feature.name.as_str()),
            "duplicate generated feature names"
        );
        ensure!(
            feature.values.dim() == 2 && feature.values.size()[0] % g == 0,
            "generated feature layout differs"
        );
        let positive = pos
            .iter()
            .find(|f| f.name == feature.name)
            .ok_or_else(|| anyhow::anyhow!("missing real feature {}", feature.name))?;
        ensure!(
            positive.values.dim() == 2,
            "positive features must be matrices"
        );
        let locs = feature.values.size()[0] / g;
        ensure!(
            locs > 0 && positive.values.size()[0] % locs == 0,
            "feature sample/location layout differs"
        );
        let p = positive.values.size()[0] / locs;
        let stat = single_feature_loss(&feature.values, &positive.values, g, p, temps)?;
        total = &total + stat.loss;
        pm = &pm + stat.positive_magnitude;
        nm = &nm + stat.negative_magnitude;
        rr = &rr + stat.raw_field_rms;
    }
    let n = generated.len() as f64;
    Ok(LossStats {
        loss: total,
        positive_magnitude: pm / n,
        negative_magnitude: nm / n,
        raw_field_rms: rr / n,
    })
}
