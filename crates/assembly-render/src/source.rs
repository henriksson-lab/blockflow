// SPDX-License-Identifier: MIT
//! Source chunk cache (LRU, byte-bounded, lock-striped) and the gather of a
//! source box into one dense buffer. Chunks are read and decompressed on the
//! rayon worker that needs them, in parallel.

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use lru::LruCache;
use rayon::prelude::*;

use crate::manifest::Piece;
use crate::zarr::Result;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Key {
    pub piece: u16,
    pub level: u8,
    pub c: u8,
    pub z: u32,
    pub y: u32,
    pub x: u32,
}

struct Stripe {
    lru: LruCache<Key, Option<Arc<Vec<u16>>>>,
    bytes: u64,
}

pub struct ChunkCache {
    stripes: Vec<Mutex<Stripe>>,
    cap_per_stripe: u64,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub read_bytes: AtomicU64,
}

impl ChunkCache {
    pub fn new(cap_bytes: u64) -> Self {
        let n = 64;
        ChunkCache {
            stripes: (0..n)
                .map(|_| {
                    Mutex::new(Stripe {
                        lru: LruCache::unbounded(),
                        bytes: 0,
                    })
                })
                .collect(),
            cap_per_stripe: cap_bytes / n as u64,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            read_bytes: AtomicU64::new(0),
        }
    }

    fn stripe(&self, k: &Key) -> &Mutex<Stripe> {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        k.hash(&mut h);
        &self.stripes[(h.finish() as usize) % self.stripes.len()]
    }

    /// The decoded chunk (None = fill / absent).
    pub fn get(&self, piece: &Piece, k: Key) -> Result<Option<Arc<Vec<u16>>>> {
        {
            let mut s = self.stripe(&k).lock().unwrap();
            if let Some(v) = s.lru.get(&k) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(v.clone());
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let arr = &piece.arrays[k.level as usize];
        let raw = arr.read_inner(&[0, k.c as usize, k.z as usize, k.y as usize, k.x as usize])?;
        let v = raw.map(|b| {
            self.read_bytes.fetch_add(b.len() as u64, Ordering::Relaxed);
            Arc::new(
                b.chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect::<Vec<u16>>(),
            )
        });
        let sz = v.as_ref().map_or(64, |v| v.len() as u64 * 2 + 64);
        let mut s = self.stripe(&k).lock().unwrap();
        s.bytes += sz;
        s.lru.put(k, v.clone());
        while s.bytes > self.cap_per_stripe {
            match s.lru.pop_lru() {
                Some((_, ev)) => s.bytes -= ev.as_ref().map_or(64, |v| v.len() as u64 * 2 + 64),
                None => break,
            }
        }
        Ok(v)
    }
}

/// A dense box of a source level: channels x z x y x x, origin `lo` (voxel index xyz).
pub struct Gathered {
    pub data: Vec<u16>,
    pub lo: [usize; 3],
    pub n: [usize; 3], // x, y, z
    pub channels: usize,
}

/// Gather source level `level` voxels lo..=hi (xyz, inclusive) of every channel.
pub fn gather(
    cache: &ChunkCache,
    piece: &Piece,
    pi: u16,
    level: usize,
    lo: [usize; 3],
    hi: [usize; 3],
) -> Result<Gathered> {
    let arr = &piece.arrays[level];
    let ch = piece.levels[level].channels;
    let ck = [arr.inner[4], arr.inner[3], arr.inner[2]]; // chunk x, y, z
    let n = [hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1];
    let c0 = [lo[0] / ck[0], lo[1] / ck[1], lo[2] / ck[2]];
    let c1 = [hi[0] / ck[0], hi[1] / ck[1], hi[2] / ck[2]];
    let mut keys = vec![];
    for c in 0..ch {
        for z in c0[2]..=c1[2] {
            for y in c0[1]..=c1[1] {
                for x in c0[0]..=c1[0] {
                    keys.push(Key {
                        piece: pi,
                        level: level as u8,
                        c: c as u8,
                        z: z as u32,
                        y: y as u32,
                        x: x as u32,
                    });
                }
            }
        }
    }
    let got: Vec<(Key, Option<Arc<Vec<u16>>>)> = keys
        .par_iter()
        .map(|&k| Ok((k, cache.get(piece, k)?)))
        .collect::<Result<_>>()?;
    let map: std::collections::HashMap<Key, Option<Arc<Vec<u16>>>> = got.into_iter().collect();
    let mut data = vec![0u16; ch * n[0] * n[1] * n[2]];
    let plane = n[0] * n[1];
    data.par_chunks_mut(plane)
        .enumerate()
        .for_each(|(ci_z, out)| {
            let c = ci_z / n[2];
            let gz = lo[2] + ci_z % n[2];
            let cz = gz / ck[2];
            for cy in c0[1]..=c1[1] {
                let gy0 = (cy * ck[1]).max(lo[1]);
                let gy1 = ((cy + 1) * ck[1] - 1).min(hi[1]);
                for cx in c0[0]..=c1[0] {
                    let k = Key {
                        piece: pi,
                        level: level as u8,
                        c: c as u8,
                        z: cz as u32,
                        y: cy as u32,
                        x: cx as u32,
                    };
                    let Some(Some(chunk)) = map.get(&k) else {
                        continue;
                    };
                    let gx0 = (cx * ck[0]).max(lo[0]);
                    let gx1 = ((cx + 1) * ck[0] - 1).min(hi[0]);
                    let w = gx1 - gx0 + 1;
                    for gy in gy0..=gy1 {
                        let src = ((gz - cz * ck[2]) * ck[1] + (gy - cy * ck[1])) * ck[0]
                            + (gx0 - cx * ck[0]);
                        let dst = (gy - lo[1]) * n[0] + (gx0 - lo[0]);
                        out[dst..dst + w].copy_from_slice(&chunk[src..src + w]);
                    }
                }
            }
        });
    Ok(Gathered {
        data,
        lo,
        n,
        channels: ch,
    })
}
