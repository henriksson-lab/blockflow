// SPDX-License-Identifier: MIT
use blockflow::{
    ops::psf_fit::{BeadOptions, FitOptions},
    Error, Result,
};
use blockflow_psf_fit_ome_zarr::{calibrate, prepare, Config};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
#[derive(Parser)]
#[command(about = "Fit isolated calibration beads and export empirical and Gaussian PSFs")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    Prepare {
        #[arg(long)]
        out: PathBuf,
    },
    Run(Box<RunArgs>),
}
#[derive(clap::Args)]
struct RunArgs {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 0)]
    channel: usize,
    #[arg(long, default_value_t = 0)]
    time: usize,
    #[arg(long, default_value_t = 0)]
    level: usize,
    /// Initial bead widths in z,y,x pixels of the selected level.
    #[arg(long, value_delimiter = ',', num_args = 1, default_value = "1.6,1,1")]
    sigma: Vec<f64>,
    /// Upper bounds for fitted z,y,x widths, in selected-level pixels.
    #[arg(long, value_delimiter = ',', num_args = 1, default_value = "3,3,3")]
    maximum_sigma: Vec<f64>,
    #[arg(long, value_delimiter = ',', num_args = 1, default_value = "7,7,7")]
    fit_radius: Vec<usize>,
    #[arg(long, value_delimiter = ',', num_args = 1, default_value = "4,4,4")]
    psf_radius: Vec<usize>,
    #[arg(long, value_delimiter = ',', num_args = 1, default_value = "15,15,15")]
    isolation_radius: Vec<usize>,
    #[arg(long, default_value_t = 5.)]
    minimum_response: f64,
    #[arg(long, default_value_t = 100.)]
    minimum_flux: f64,
    #[arg(long, default_value_t = 5.)]
    maximum_deviance: f64,
    /// Reject the entire bead window if any pixel reaches this intensity.
    #[arg(long)]
    saturation: Option<f64>,
    #[arg(long, default_value_t = 3)]
    minimum_beads: u64,
    #[arg(long, value_delimiter = ',', num_args = 1, default_value = "16,32,32")]
    block: Vec<usize>,
    #[arg(long, default_value_t = 1)]
    workers: usize,
    #[arg(long, default_value_t = 512)]
    memory_mb: u64,
}

fn three<T>(v: Vec<T>) -> Result<[T; 3]> {
    v.try_into().map_err(|_| Error::invalid("requires z,y,x"))
}
fn main() -> Result<()> {
    if cfg!(debug_assertions) {
        return Err(Error::invalid("use cargo run --release"));
    }
    match Cli::parse().command {
        Command::Prepare { out } => prepare(&out),
        Command::Run(args) => {
            let RunArgs {
                input,
                out,
                channel,
                time,
                level,
                sigma,
                maximum_sigma,
                fit_radius,
                psf_radius,
                isolation_radius,
                minimum_response,
                minimum_flux,
                maximum_deviance,
                saturation,
                minimum_beads,
                block,
                workers,
                memory_mb,
            } = *args;
            let options = BeadOptions {
                fit: FitOptions {
                    initial_sigma: three(sigma)?,
                    maximum_sigma: three(maximum_sigma)?,
                    ..Default::default()
                },
                fit_radius: three(fit_radius)?,
                psf_radius: three(psf_radius)?,
                isolation_radius: three(isolation_radius)?,
                minimum_response,
                minimum_flux,
                maximum_reduced_deviance: maximum_deviance,
                saturation,
            };
            let result = calibrate(
                &Config {
                    input,
                    channel,
                    time,
                    level,
                    options,
                    block: three(block)?,
                    workers,
                    memory_mb,
                    minimum_beads,
                },
                &out,
            )?;
            println!("{result}");
            Ok(())
        }
    }
}
