//! Frozen image encoders translated from upstream `src/extractors/image` at
//! 9615f037562c2ea57cf163381d7103bd01a778a2 (MIT, see LICENSE-UPSTREAM).
//!
//! Encoder parameters are frozen, but synthetic-image forward passes must keep
//! their autograd graph. Do not surround `extract` with `no_grad` during training.
use crate::{
    drifting::{Feature, Features},
    UPSTREAM_COMMIT,
};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::Read,
    path::Path,
};
use tch::{CModule, Device, IValue, Kind, Tensor};

pub trait FeatureExtractor {
    fn extract(&self, images: &Tensor) -> Result<Features>;
}

/// Metadata accompanying a frozen encoder artifact. Weight identity is explicit
/// because upstream source provenance alone does not identify model parameters.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EncoderManifest {
    pub schema_version: u32,
    pub upstream_commit: String,
    pub artifact_kind: String,
    pub artifact_sha256: String,
    pub backbone: String,
    pub mode: String,
    pub standardize: bool,
    pub feature_names: Vec<String>,
    pub input_channels: i64,
    pub input_size: i64,
    pub normalization_owned: bool,
    pub weights_source: String,
    pub torch_version: String,
}

pub fn sha256_file(path: impl AsRef<Path>) -> Result<String> {
    let mut file = fs::File::open(path.as_ref())?;
    let mut digest = Sha256::new();
    let mut block = [0u8; 65536];
    loop {
        let n = file.read(&mut block)?;
        if n == 0 {
            break;
        }
        digest.update(&block[..n]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn check_input(images: &Tensor, device: Device) -> Result<()> {
    ensure!(images.dim() == 4, "encoder expects [batch,3,height,width]");
    let s = images.size();
    ensure!(
        s[0] > 0 && s[1] == 3 && s[2] > 0 && s[3] > 0,
        "encoder expects nonempty RGB images"
    );
    ensure!(
        images.device() == device,
        "encoder input and weights must share a device"
    );
    ensure!(
        images.kind() == Kind::Float,
        "encoder input must be float32 in [0,1]; mixed precision is controlled by autocast"
    );
    Ok(())
}

/// Native torchvision ResNet-18 feature path, including ImageNet normalization.
/// Safetensor keys retain torchvision names (conv1, bn1, layer1.0, ...).
pub struct ResNet18Extractor {
    weights: HashMap<String, Tensor>,
    pub mode: String,
    pub standardize: bool,
    device: Device,
}
impl ResNet18Extractor {
    pub fn load(
        path: impl AsRef<Path>,
        mode: &str,
        standardize: bool,
        device: Device,
    ) -> Result<Self> {
        ensure!(
            matches!(mode, "cls" | "cls_grid2"),
            "ResNet-18 supports cls or cls_grid2, not {mode}"
        );
        let weights = Tensor::read_safetensors(path)?
            .into_iter()
            .map(|(name, value)| (name, value.to_device(device).set_requires_grad(false)))
            .collect::<HashMap<_, _>>();
        let encoder = Self {
            weights,
            mode: mode.into(),
            standardize,
            device,
        };
        encoder.validate_weights()?;
        Ok(encoder)
    }
    /// Load the artifact using its recorded feature configuration and identity.
    pub fn load_verified(
        artifact: impl AsRef<Path>,
        manifest: impl AsRef<Path>,
        device: Device,
    ) -> Result<Self> {
        let manifest: EncoderManifest = serde_json::from_slice(&fs::read(manifest)?)?;
        ensure!(
            manifest.schema_version == 1,
            "unsupported encoder manifest version"
        );
        ensure!(
            manifest.upstream_commit == UPSTREAM_COMMIT,
            "encoder was exported from a different upstream revision"
        );
        ensure!(
            manifest.artifact_kind == "native-resnet18" && manifest.backbone == "resnet18",
            "expected a native ResNet-18 artifact"
        );
        ensure!(
            manifest.input_channels == 3 && manifest.input_size > 0 && manifest.normalization_owned,
            "encoder input contract must be raw RGB with normalization in the graph"
        );
        let expected_names: &[&str] = match manifest.mode.as_str() {
            "cls" => &["cls"],
            "cls_grid2" => &["cls_grid", "grid2"],
            _ => bail!("unsupported native ResNet-18 feature mode"),
        };
        ensure!(
            manifest
                .feature_names
                .iter()
                .map(String::as_str)
                .eq(expected_names.iter().copied()),
            "native feature names differ from the selected mode"
        );
        ensure!(
            sha256_file(&artifact)? == manifest.artifact_sha256,
            "encoder artifact SHA256 differs from its manifest"
        );
        Self::load(artifact, &manifest.mode, manifest.standardize, device)
    }

    /// Original frozen classifier, without feature standardization.
    /// Custom checkpoints may have any positive number of output classes.
    /// This shares the image normalization and convolution path with `extract`.
    pub fn classify(&self, images: &Tensor) -> Result<Tensor> {
        let weight = self
            .weights
            .get("fc.weight")
            .context("classifier weight missing")?;
        let bias = self
            .weights
            .get("fc.bias")
            .context("classifier bias missing")?;
        ensure!(
            weight.dim() == 2
                && weight.size()[0] > 0
                && weight.size()[1] == 512
                && bias.size() == [weight.size()[0]],
            "incompatible ResNet classifier shape"
        );
        ensure!(
            weight.kind() == Kind::Float && bias.kind() == Kind::Float,
            "classifier weights must be float32"
        );
        let (_, final_stage) = self.stages(images)?;
        Ok(final_stage
            .mean_dim([2i64, 3].as_slice(), false, final_stage.kind())
            .linear(weight, Some(bias)))
    }

    fn w(&self, name: &str) -> &Tensor {
        &self.weights[name]
    }
    fn validate_weights(&self) -> Result<()> {
        let mut shapes = vec![("conv1.weight".to_owned(), vec![64, 3, 7, 7])];
        let mut norms = vec![("bn1".to_owned(), 64)];
        for stage in 1..=4 {
            let channels = 64 * (1 << (stage - 1));
            for block in 0..2 {
                let prefix = format!("layer{stage}.{block}");
                let inputs = if stage > 1 && block == 0 {
                    channels / 2
                } else {
                    channels
                };
                shapes.push((
                    format!("{prefix}.conv1.weight"),
                    vec![channels, inputs, 3, 3],
                ));
                shapes.push((
                    format!("{prefix}.conv2.weight"),
                    vec![channels, channels, 3, 3],
                ));
                norms.push((format!("{prefix}.bn1"), channels));
                norms.push((format!("{prefix}.bn2"), channels));
                if stage > 1 && block == 0 {
                    shapes.push((
                        format!("{prefix}.downsample.0.weight"),
                        vec![channels, inputs, 1, 1],
                    ));
                    norms.push((format!("{prefix}.downsample.1"), channels));
                }
            }
        }
        for (norm, channels) in norms {
            for suffix in ["weight", "bias", "running_mean", "running_var"] {
                shapes.push((format!("{norm}.{suffix}"), vec![channels]));
            }
        }
        for (name, shape) in shapes {
            let weight = self
                .weights
                .get(&name)
                .with_context(|| format!("ResNet-18 checkpoint missing {name}"))?;
            ensure!(
                weight.size() == shape,
                "ResNet-18 checkpoint {name} has incompatible shape"
            );
            ensure!(
                weight.kind() == Kind::Float,
                "ResNet-18 checkpoint {name} must be float32"
            );
        }
        Ok(())
    }
    fn conv(&self, x: &Tensor, name: &str, stride: i64, padding: i64) -> Tensor {
        x.conv2d(
            self.w(&format!("{name}.weight")),
            Option::<&Tensor>::None,
            [stride, stride],
            [padding, padding],
            [1, 1],
            1,
        )
    }
    fn bn(&self, x: &Tensor, name: &str) -> Tensor {
        x.batch_norm(
            Some(self.w(&format!("{name}.weight"))),
            Some(self.w(&format!("{name}.bias"))),
            Some(self.w(&format!("{name}.running_mean"))),
            Some(self.w(&format!("{name}.running_var"))),
            false,
            0.1,
            1e-5,
            true,
        )
    }
    fn block(&self, x: &Tensor, stage: i64, index: i64) -> Tensor {
        let name = format!("layer{stage}.{index}");
        let stride = if stage > 1 && index == 0 { 2 } else { 1 };
        let identity = if stride == 2 {
            self.bn(
                &self.conv(x, &format!("{name}.downsample.0"), 2, 0),
                &format!("{name}.downsample.1"),
            )
        } else {
            x.shallow_clone()
        };
        let y = self
            .bn(
                &self.conv(x, &format!("{name}.conv1"), stride, 1),
                &format!("{name}.bn1"),
            )
            .relu();
        let y = self.bn(
            &self.conv(&y, &format!("{name}.conv2"), 1, 1),
            &format!("{name}.bn2"),
        );
        (y + identity).relu()
    }
}
impl ResNet18Extractor {
    fn stages(&self, images: &Tensor) -> Result<(Tensor, Tensor)> {
        check_input(images, self.device)?;
        let mean = Tensor::from_slice(&[0.485f32, 0.456, 0.406])
            .to_device(self.device)
            .to_kind(images.kind())
            .reshape([1, 3, 1, 1]);
        let std = Tensor::from_slice(&[0.229f32, 0.224, 0.225])
            .to_device(self.device)
            .to_kind(images.kind())
            .reshape([1, 3, 1, 1]);
        let mut x = (images - mean) / std;
        x = self
            .bn(&self.conv(&x, "conv1", 2, 3), "bn1")
            .relu()
            .max_pool2d([3, 3], [2, 2], [1, 1], [1, 1], false);
        for stage in 1..=2 {
            for block in 0..2 {
                x = self.block(&x, stage, block);
            }
        }
        for block in 0..2 {
            x = self.block(&x, 3, block);
        }
        let penultimate = x.shallow_clone();
        for block in 0..2 {
            x = self.block(&x, 4, block);
        }
        Ok((penultimate, x))
    }
}
impl FeatureExtractor for ResNet18Extractor {
    fn extract(&self, images: &Tensor) -> Result<Features> {
        let (penultimate, x) = self.stages(images)?;
        let gap = x.mean_dim([2i64, 3].as_slice(), false, x.kind());
        let mut features = if self.mode == "cls" {
            vec![Feature {
                name: "cls".into(),
                values: gap,
            }]
        } else {
            let s = x.size();
            let grid = x.reshape([s[0], s[1], s[2] * s[3]]).transpose(1, 2);
            let fused = Tensor::cat(&[gap.unsqueeze(1), grid], 1).reshape([-1, s[1]]);
            let ps = penultimate.size();
            vec![
                Feature {
                    name: "cls_grid".into(),
                    values: fused,
                },
                Feature {
                    name: "grid2".into(),
                    values: penultimate.permute([0, 2, 3, 1]).reshape([-1, ps[1]]),
                },
            ]
        };
        if self.standardize {
            for feature in &mut features {
                let c = feature.values.size()[1];
                feature.values = feature.values.layer_norm(
                    [c],
                    Option::<&Tensor>::None,
                    Option::<&Tensor>::None,
                    1e-5,
                    true,
                );
            }
        }
        Ok(features)
    }
}

/// A frozen upstream encoder exported with an ordered tuple of feature tensors.
/// Its graph owns preprocessing and retains autograd with respect to its input.
pub struct TorchScriptExtractor {
    module: CModule,
    pub manifest: EncoderManifest,
    device: Device,
}
impl TorchScriptExtractor {
    pub fn load(
        artifact: impl AsRef<Path>,
        manifest: impl AsRef<Path>,
        device: Device,
    ) -> Result<Self> {
        let manifest: EncoderManifest = serde_json::from_slice(&fs::read(manifest)?)?;
        ensure!(
            manifest.schema_version == 1,
            "unsupported encoder manifest version"
        );
        ensure!(
            manifest.upstream_commit == UPSTREAM_COMMIT,
            "encoder was exported from a different upstream revision"
        );
        ensure!(
            manifest.artifact_kind == "torchscript",
            "expected a TorchScript artifact"
        );
        ensure!(
            manifest.input_channels == 3 && manifest.input_size > 0 && manifest.normalization_owned,
            "encoder input contract must be raw RGB with normalization in the graph"
        );
        ensure!(
            !manifest.feature_names.is_empty()
                && manifest.feature_names.iter().all(|name| !name.is_empty())
                && manifest.feature_names.iter().collect::<HashSet<_>>().len()
                    == manifest.feature_names.len(),
            "encoder feature names must be nonempty and unique"
        );
        ensure!(
            sha256_file(&artifact)? == manifest.artifact_sha256,
            "encoder artifact SHA256 differs from its manifest"
        );
        let mut module =
            CModule::load_on_device(artifact.as_ref(), device).context("loading frozen encoder")?;
        module.set_eval();
        for (_, parameter) in module.named_parameters()? {
            let _ = parameter.set_requires_grad(false);
        }
        Ok(Self {
            module,
            manifest,
            device,
        })
    }
}
impl FeatureExtractor for TorchScriptExtractor {
    fn extract(&self, images: &Tensor) -> Result<Features> {
        check_input(images, self.device)?;
        let output = self
            .module
            .forward_is(&[IValue::Tensor(images.shallow_clone())])?;
        let tensors = match output {
            IValue::Tensor(t) => vec![t],
            IValue::Tuple(values) | IValue::GenericList(values) => values
                .into_iter()
                .map(|v| {
                    if let IValue::Tensor(t) = v {
                        Ok(t)
                    } else {
                        bail!("exported encoder returned a non-tensor feature")
                    }
                })
                .collect::<Result<Vec<_>>>()?,
            IValue::TensorList(values) => values,
            _ => bail!("exported encoder must return an ordered tensor tuple"),
        };
        ensure!(
            tensors.len() == self.manifest.feature_names.len(),
            "encoder feature count differs from manifest"
        );
        let batch = images.size()[0];
        tensors.into_iter().zip(&self.manifest.feature_names).map(|(values,name)| {
            ensure!(values.dim()==2 && values.size()[0]>0 && values.size()[0]%batch==0 && values.size()[1]>0,"encoder feature {name} must have sample-major [batch*locations,channels] layout");
            Ok(Feature{name:name.clone(),values})
        }).collect()
    }
}
