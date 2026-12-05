// SPDX-License-Identifier: MIT
//! `zarr2tiff IN.ome.zarr OUT.ome.tif [--tile 512] [--split z:N] [--compression zstd|deflate] [--level N] [--max-levels N] [--threads N]`

use std::path::PathBuf;
use std::time::Instant;

use ome_tiff_writer::{convert, Compression, Options};

fn usage() -> ! {
    eprintln!("usage: zarr2tiff IN.ome.zarr OUT.ome.tif [--tile 512] [--split z:N] [--compression zstd|deflate] [--level N] [--max-levels N] [--threads N]");
    std::process::exit(2)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 2 {
        usage();
    }
    let (inp, out) = (PathBuf::from(&a[0]), PathBuf::from(&a[1]));
    let mut opt = Options {
        tile: 512,
        split_z: None,
        compression: Compression::Zstd(3),
        max_levels: None,
    };
    let (mut comp, mut level, mut threads) = ("zstd".to_string(), None::<i64>, 24usize);
    let mut i = 2;
    while i < a.len() {
        let v = a.get(i + 1).cloned().unwrap_or_else(|| usage());
        match a[i].as_str() {
            "--tile" => opt.tile = v.parse().expect("tile"),
            "--split" => {
                opt.split_z = Some(
                    v.strip_prefix("z:")
                        .unwrap_or_else(|| usage())
                        .parse()
                        .expect("split"),
                )
            }
            "--compression" => comp = v,
            "--level" => level = Some(v.parse().expect("level")),
            "--max-levels" => opt.max_levels = Some(v.parse().expect("levels")),
            "--threads" => threads = v.parse().expect("threads"),
            _ => usage(),
        }
        i += 2;
    }
    if opt.tile % 16 != 0 {
        eprintln!("--tile must be a multiple of 16");
        std::process::exit(2);
    }
    opt.compression = match comp.as_str() {
        "zstd" => Compression::Zstd(level.unwrap_or(3) as i32),
        "deflate" => Compression::Deflate(level.unwrap_or(6) as u32),
        _ => usage(),
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .unwrap();
    if out.exists() {
        eprintln!("{} exists", out.display());
        std::process::exit(1);
    }
    let t = Instant::now();
    match convert(&inp, &out, &opt) {
        Ok(r) => {
            let el = t.elapsed().as_secs_f64();
            println!(
                "{{\"files\": {:?}, \"bytes\": {}, \"tiles\": {}, \"zero_tiles\": {}, \"elapsed_s\": {:.2}, \"threads\": {}}}",
                r.files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
                r.bytes,
                r.tiles,
                r.zero_tiles,
                el,
                threads
            );
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}
