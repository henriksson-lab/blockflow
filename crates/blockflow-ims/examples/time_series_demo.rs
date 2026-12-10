// SPDX-License-Identifier: MIT
//
// A three-time-point Imaris file from one OME-Zarr volume, for checking time
// series in Imaris: time point 0 is the image, 1 is shifted by +60 voxels in
// y and x, 2 is shifted by -60 in y and its intensities scaled by 1.5
// (saturating). Time points are 60 s apart. It shows how to export a series
// through the API from any per-(time, channel) sources.
//
//     cargo run --release --example time_series_demo -- IN.ome.zarr OUT.ims

use std::path::PathBuf;

use blockflow::error::Result;
use blockflow::region::{Region, RegionSource};
use blockflow_ims::{write_ims_series, ImsOptions, OmeZarrChannel, OmeZarrExport};
use ndarray::{ArrayD, IxDyn};

/// `inner` moved by `shift` voxels (`[z, y, x]`, zeros where it leaves the
/// volume) and multiplied by `scale`.
struct ShiftScale<'a> {
    inner: &'a OmeZarrChannel<u16>,
    shift: [isize; 3],
    scale: f64,
}

impl RegionSource<u16> for ShiftScale<'_> {
    fn shape(&self) -> &[usize] {
        self.inner.shape()
    }

    fn read_region(&self, region: &Region) -> Result<ArrayD<u16>> {
        let shape = self.inner.shape();
        let mut out = ArrayD::<u16>::zeros(IxDyn(&region.shape));
        // Source box that lands in the region.
        let mut lo = [0usize; 3];
        let mut hi = [0usize; 3];
        for a in 0..3 {
            let start = region.start[a] as isize - self.shift[a];
            let end = start + region.shape[a] as isize;
            lo[a] = start.clamp(0, shape[a] as isize) as usize;
            hi[a] = end.clamp(0, shape[a] as isize) as usize;
            if hi[a] <= lo[a] {
                return Ok(out);
            }
        }
        let src = self.inner.read_region(&Region::new(
            &lo,
            &[hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]],
        ))?;
        for (index, &v) in src.indexed_iter() {
            let at: Vec<usize> = (0..3)
                .map(|a| {
                    (lo[a] as isize + index[a] as isize + self.shift[a]) as usize - region.start[a]
                })
                .collect();
            out[IxDyn(&at)] = (f64::from(v) * self.scale).round().min(65535.0) as u16;
        }
        Ok(out)
    }
}

fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    let [input, output] = <[PathBuf; 2]>::try_from(args).map_err(|_| {
        blockflow::error::Error::invalid("usage: time_series_demo IN.ome.zarr OUT.ims")
    })?;
    let export = OmeZarrExport::open(&input, 0)?;
    let channels = export.channels::<u16>(0);
    let variants: [([isize; 3], f64); 3] =
        [([0, 0, 0], 1.0), ([0, 60, 60], 1.0), ([0, -60, 0], 1.5)];
    let wrapped: Vec<Vec<ShiftScale<'_>>> = variants
        .iter()
        .map(|&(shift, scale)| {
            channels
                .iter()
                .map(|inner| ShiftScale {
                    inner,
                    shift,
                    scale,
                })
                .collect()
        })
        .collect();
    let sources: Vec<Vec<&dyn RegionSource<u16>>> = wrapped
        .iter()
        .map(|row| row.iter().map(|s| s as &dyn RegionSource<u16>).collect())
        .collect();
    let mut metadata = export.metadata.clone();
    metadata.name = format!(
        "{} (3 time points: original, shifted, shifted + x1.5)",
        metadata.name
    );
    metadata.recording_date = Some("2026-12-10 12:00:00.000".into());
    metadata.time_offsets_s = None;
    metadata.time_interval_s = 60.0;
    let options = ImsOptions {
        verbose: true,
        ..ImsOptions::default()
    };
    let report = write_ims_series(&output, &sources, &metadata, &options)?;
    eprintln!(
        "wrote {} ({:.1} MiB, {} time points, levels {:?}) in {:.1} s",
        output.display(),
        report.file_bytes as f64 / (1u64 << 20) as f64,
        report.time_points,
        report.level_sizes,
        report.seconds
    );
    Ok(())
}
