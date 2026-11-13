// SPDX-License-Identifier: MIT
//! Release benchmark driver. Float files are little-endian x-fastest raw f32.
use blockflow::{
    budget::MemoryBudget,
    ops::deconvolution::{self, Box3, Method, Options, Psf, Source, Stopping, ZarrState},
    Error, Result,
};
use clap::{Parser, ValueEnum};
use ndarray::Array3;
use serde_json::json;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::PathBuf,
    time::Instant,
};

#[derive(Clone, Copy, ValueEnum)]
enum Algorithm {
    Rl,
    Shb,
}
#[derive(Parser)]
struct Args {
    #[arg(long, value_delimiter = ',', num_args = 1)]
    shape: Vec<usize>,
    #[arg(long, value_delimiter = ',', num_args = 1)]
    psf_shape: Vec<usize>,
    #[arg(long)]
    input_raw: Option<PathBuf>,
    #[arg(long)]
    psf_raw: Option<PathBuf>,
    #[arg(long)]
    output_raw: Option<PathBuf>,
    #[arg(long, default_value_t = 12)]
    iterations: usize,
    #[arg(long, value_enum, default_value = "shb")]
    method: Algorithm,
    #[arg(long, value_delimiter = ',', num_args = 1)]
    block: Option<Vec<usize>>,
    #[arg(long, default_value_t = 1)]
    workers: usize,
    #[arg(long, default_value_t = 4096)]
    memory_mb: u64,
    #[arg(long, default_value_t = 1e-5)]
    sensitivity_threshold: f32,
    /// Use disk-backed state and a streaming source. Requires an explicit block.
    #[arg(long)]
    disk: Option<PathBuf>,
}
struct Input {
    shape: [usize; 3],
    path: Option<PathBuf>,
}
impl Source for Input {
    fn shape(&self) -> [usize; 3] {
        self.shape
    }
    fn read(&self, region: Box3) -> Result<Vec<f32>> {
        let mut result = Vec::with_capacity(region.len());
        if let Some(path) = &self.path {
            let mut file = File::open(path).map_err(Error::backend)?;
            let mut row = vec![0u8; region.shape[2] * 4];
            for z in region.start[0]..region.start[0] + region.shape[0] {
                for y in region.start[1]..region.start[1] + region.shape[1] {
                    let offset =
                        ((z * self.shape[1] + y) * self.shape[2] + region.start[2]) as u64 * 4;
                    file.seek(SeekFrom::Start(offset)).map_err(Error::backend)?;
                    file.read_exact(&mut row).map_err(Error::backend)?;
                    result.extend(
                        row.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&v| f32::from_le_bytes(v)),
                    );
                }
            }
        } else {
            for z in region.start[0]..region.start[0] + region.shape[0] {
                for y in region.start[1]..region.start[1] + region.shape[1] {
                    for x in region.start[2]..region.start[2] + region.shape[2] {
                        result.push(3. + ((z * 19 + y * 7 + x * 13) % 97) as f32 * 0.1);
                    }
                }
            }
        }
        Ok(result)
    }
    fn scratch_bytes(&self, shape: [usize; 3]) -> u64 {
        shape[2] as u64 * 4
    }
}
fn three(v: Vec<usize>) -> Result<[usize; 3]> {
    v.try_into().map_err(|_| Error::invalid("requires z,y,x"))
}
fn main() -> Result<()> {
    if cfg!(debug_assertions) {
        return Err(Error::invalid("benchmark requires --release"));
    }
    let args = Args::parse();
    let shape = three(args.shape)?;
    let psf_shape = three(args.psf_shape)?;
    if shape.contains(&0) || psf_shape.contains(&0) {
        return Err(Error::invalid("nonempty dimensions required"));
    }
    let source = Input {
        shape,
        path: args.input_raw,
    };
    let psf_input = Input {
        shape: psf_shape,
        path: args.psf_raw,
    };
    let values = psf_input.read(Box3 {
        start: [0; 3],
        shape: psf_shape,
    })?;
    let psf = Psf::from_vec(psf_shape, values)?;
    let budget = MemoryBudget::new(args.memory_mb.saturating_mul(1 << 20));
    let block = match args.block {
        Some(v) => three(v)?,
        None => [usize::MAX; 3],
    };
    let options = Options {
        sensitivity_threshold: args.sensitivity_threshold,
        method: match args.method {
            Algorithm::Rl => Method::RichardsonLucy,
            Algorithm::Shb => Method::ScaledHeavyBall,
        },
        stopping: Stopping::Fixed(args.iterations),
        block,
        workers: args.workers,
        ..Default::default()
    };
    if let Some(path) = args.disk {
        if block == [usize::MAX; 3] {
            return Err(Error::invalid("specify --block for disk benchmark"));
        }
        if args.output_raw.is_some() {
            return Err(Error::invalid(
                "raw output is supported for resident benchmarks only",
            ));
        }
        let store = ZarrState::create(path, options.latent_shape(shape, &psf)?, block)?;
        let started = Instant::now();
        let report = deconvolution::solve(&source, &store, &psf, &options, &budget)?;
        println!(
            "{}",
            json!({"mode":"disk","shape":shape,"psf_shape":psf_shape,"seconds":started.elapsed().as_secs_f64(),"report":report})
        );
    } else {
        let input = Array3::from_shape_vec(
            shape,
            source.read(Box3 {
                start: [0; 3],
                shape,
            })?,
        )
        .map_err(Error::backend)?;
        let started = Instant::now();
        let (output, report) = deconvolution::deconvolve(&input, &psf, &options, &budget)?;
        let seconds = started.elapsed().as_secs_f64();
        if let Some(path) = args.output_raw {
            let mut file = File::create(path).map_err(Error::backend)?;
            let mut bytes = Vec::with_capacity(output.len() * 4);
            for v in &output {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            file.write_all(&bytes).map_err(Error::backend)?;
        }
        println!(
            "{}",
            json!({"mode":"resident","shape":shape,"psf_shape":psf_shape,"seconds":seconds,"report":report})
        );
    }
    Ok(())
}
