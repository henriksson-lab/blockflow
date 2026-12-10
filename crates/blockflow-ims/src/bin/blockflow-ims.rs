// SPDX-License-Identifier: MIT
//
// Export an OME-Zarr image (level 0, every channel, every time point) to an
// Imaris 5.5 (.ims) file with a full resolution pyramid per time point.
//
//     blockflow-ims <image.ome.zarr> <out.ims> [--time T[,T...]] [--start DATETIME]
//         [--interval SECONDS] [--gzip 0-9] [--shuffle] [--unit-mb MB] [--hdf5-110]
//         [--name NAME] [--quiet]
//
// Time points are written one after another with bounded memory. Their
// spacing is the image's t-axis scale (in its unit) unless --interval is
// given; --start sets the first one's date-time (default: now).
//
// The input is read in bounded units and written chunk by chunk, so the
// volume may be larger than memory; see the `blockflow_ims` crate docs. Channel names,
// colours and display windows come from the image's `omero` metadata when it
// has any. `--hdf5-110` writes HDF5 1.10 fixed-array chunk indexes instead of
// the HDF5 1.8 B-trees every Imaris version reads.

use std::path::PathBuf;
use std::process::ExitCode;

use blockflow_ims::{ImsOptions, OmeZarrExport};

const USAGE: &str = "usage: blockflow-ims <image.ome.zarr> <out.ims> [--time T[,T...]] \
[--start 'YYYY-MM-DD HH:MM:SS[.fff]'] [--interval SECONDS] [--gzip 0-9] [--shuffle] \
[--unit-mb MB] [--hdf5-110] [--name NAME] [--quiet]";

fn main() -> ExitCode {
    if cfg!(debug_assertions) {
        eprintln!("blockflow-ims: build with --release");
        return ExitCode::FAILURE;
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("blockflow-ims: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut options = ImsOptions {
        verbose: true,
        ..ImsOptions::default()
    };
    let mut times: Option<Vec<usize>> = None;
    let mut start: Option<String> = None;
    let mut interval: Option<f64> = None;
    let mut name: Option<String> = None;
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| args.next().ok_or_else(|| format!("{flag} needs a value"));
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--time" => {
                times = Some(
                    value("--time")?
                        .split(',')
                        .map(|t| t.trim().parse().map_err(|e| format!("--time: {e}")))
                        .collect::<Result<_, _>>()?,
                )
            }
            "--start" => start = Some(value("--start")?),
            "--interval" => {
                let s: f64 = value("--interval")?
                    .parse()
                    .map_err(|e| format!("--interval: {e}"))?;
                interval = Some(s);
            }
            "--gzip" => {
                options.gzip_level = value("--gzip")?
                    .parse()
                    .map_err(|e| format!("--gzip: {e}"))?
            }
            "--shuffle" => options.shuffle = true,
            "--unit-mb" => {
                let mb: usize = value("--unit-mb")?
                    .parse()
                    .map_err(|e| format!("--unit-mb: {e}"))?;
                options.read_unit_bytes = mb << 20;
            }
            "--hdf5-110" => options.hdf5_18_compatible = false,
            "--name" => name = Some(value("--name")?),
            "--quiet" => options.verbose = false,
            flag if flag.starts_with('-') => return Err(format!("unknown option {flag}\n{USAGE}")),
            _ => positional.push(PathBuf::from(arg)),
        }
    }
    let [input, output] = <[PathBuf; 2]>::try_from(positional).map_err(|_| USAGE.to_string())?;
    let mut export = OmeZarrExport::open_times(&input, times).map_err(|e| e.to_string())?;
    if let Some(name) = name {
        export.metadata.name = name;
    }
    if let Some(start) = start {
        blockflow_ims::parse_datetime(&start).map_err(|e| e.to_string())?;
        export.metadata.recording_date = Some(start);
    }
    if let Some(interval) = interval {
        export.metadata.time_interval_s = interval;
        export.metadata.time_offsets_s = None;
    }
    eprintln!(
        "blockflow-ims: {} {:?} {:?}, {} channel(s), {} time point(s), voxel {:?} um",
        input.display(),
        export.dtype,
        export.shape,
        export.metadata.channels.len(),
        export.times.len(),
        export.metadata.voxel_size_um
    );
    let report = export.write(&output, &options).map_err(|e| e.to_string())?;
    eprintln!(
        "blockflow-ims: wrote {} ({:.1} MiB, {} chunks, {} levels {:?}) in {:.1} s",
        output.display(),
        report.file_bytes as f64 / (1u64 << 20) as f64,
        report.chunks,
        report.level_sizes.len(),
        report.level_sizes,
        report.seconds
    );
    Ok(())
}
