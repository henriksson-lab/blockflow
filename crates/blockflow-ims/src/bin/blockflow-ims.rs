// SPDX-License-Identifier: MIT
//
// Export an OME-Zarr image (level 0, every channel, one time point) to an
// Imaris 5.5 (.ims) file with a full resolution pyramid.
//
//     blockflow-ims <image.ome.zarr> <out.ims> [--time T] [--gzip 0-9]
//         [--shuffle] [--unit-mb MB] [--hdf5-110] [--name NAME] [--quiet]
//
// The input is read in bounded units and written chunk by chunk, so the
// volume may be larger than memory; see the `blockflow_ims` crate docs. Channel names,
// colours and display windows come from the image's `omero` metadata when it
// has any. `--hdf5-110` writes HDF5 1.10 fixed-array chunk indexes instead of
// the HDF5 1.8 B-trees every Imaris version reads.

use std::path::PathBuf;
use std::process::ExitCode;

use blockflow_ims::{ImsOptions, OmeZarrExport};

const USAGE: &str = "usage: blockflow-ims <image.ome.zarr> <out.ims> [--time T] [--gzip 0-9] \
[--shuffle] [--unit-mb MB] [--hdf5-110] [--name NAME] [--quiet]";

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
    let mut time = 0usize;
    let mut name: Option<String> = None;
    while let Some(arg) = args.next() {
        let mut value = |flag: &str| args.next().ok_or_else(|| format!("{flag} needs a value"));
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--time" => {
                time = value("--time")?
                    .parse()
                    .map_err(|e| format!("--time: {e}"))?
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
    let mut export = OmeZarrExport::open(&input, time).map_err(|e| e.to_string())?;
    if let Some(name) = name {
        export.metadata.name = name;
    }
    eprintln!(
        "blockflow-ims: {} {:?} {:?}, {} channel(s), voxel {:?} um",
        input.display(),
        export.dtype,
        export.shape,
        export.metadata.channels.len(),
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
