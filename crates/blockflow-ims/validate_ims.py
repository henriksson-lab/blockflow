#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check an Imaris 5.5 (.ims) file written by `blockflow-ims` with h5py.

    validate_ims.py OUT.ims [--zarr IMAGE.ome.zarr] [--time T] [--reader]

* structure: root, DataSet, DataSetInfo and Thumbnail groups and attributes;
  every text attribute a 1-D array of 1-byte NULLTERM C strings;
* per level and channel: Data chunked + gzip, padded to whole chunks with
  zeros, ImageSize* attributes, a 256-bin u64 Histogram summing to the voxel
  count with HistogramMin/Max equal to the data range;
* pyramid: level sizes follow the Imaris halving rule and every level equals
  the 2x mean (f32 sum, truncated) of the level above it;
* with --zarr: level 0 of every channel equals the OME-Zarr level 0;
* with --reader: the independent `imaris_ims_file_reader` package opens the
  file and reads the same voxels and resolutions.

Reads in z slabs, so memory stays bounded for large files. Exits non-zero on
the first failed check.
"""
import argparse
import sys

import h5py
import numpy as np

failures = []


def check(cond, message):
    if not cond:
        failures.append(message)
        print("FAIL:", message)


def text(obj, name):
    a = obj.attrs[name]
    aid = h5py.h5a.open(obj.id, name.encode())
    t = aid.get_type()
    check(isinstance(t, h5py.h5t.TypeStringID) and t.get_size() == 1
          and t.get_strpad() == h5py.h5t.STR_NULLTERM and aid.shape is not None and len(aid.shape) == 1,
          f"{obj.name}@{name}: not a 1-D array of 1-byte NULLTERM strings")
    return bytes(np.asarray(a)).decode("ascii")


def pyramid_sizes(xyz, max_voxels):
    out = [tuple(xyz)]
    s = list(xyz)
    while s[0] * s[1] * s[2] > max_voxels:
        red = [s[0] > 1 and (10 * s[0]) ** 2 > s[1] * s[2],
               s[1] > 1 and (10 * s[1]) ** 2 > s[0] * s[2],
               s[2] > 1 and (10 * s[2]) ** 2 > s[0] * s[1]]
        if not any(red):
            break
        s = [v // 2 if r else v for v, r in zip(s, red)]
        out.append(tuple(s))
    return out


def downsample(src, size):
    """Mean of 2-windows along halved axes: f32 sum, truncated cast."""
    z, y, x = size
    steps = [2 if src.shape[a] // 2 == size[a] and src.shape[a] != size[a] else 1 for a in range(3)]
    s = src[: z * steps[0], : y * steps[1], : x * steps[2]].astype(np.float32)
    acc = np.zeros(size, np.float32)
    for dz in range(steps[0]):
        for dy in range(steps[1]):
            for dx in range(steps[2]):
                acc += s[dz::steps[0], dy::steps[1], dx::steps[2]]
    mean = acc / np.float32(steps[0] * steps[1] * steps[2])
    if np.issubdtype(src.dtype, np.integer):
        return np.trunc(mean).astype(src.dtype)
    return mean.astype(src.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ims")
    ap.add_argument("--zarr")
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--reader", action="store_true")
    ap.add_argument("--slab", type=int, default=64)
    args = ap.parse_args()

    f = h5py.File(args.ims, "r")
    # Root.
    expect = {"ImarisDataSet": "ImarisDataSet", "ImarisVersion": "5.5.0",
              "DataSetDirectoryName": "DataSet", "DataSetInfoDirectoryName": "DataSetInfo",
              "ThumbnailDirectoryName": "Thumbnail"}
    for k, v in expect.items():
        check(text(f, k) == v, f"root {k}")
    n = f.attrs["NumberOfDataSets"]
    check(n.dtype == np.uint32 and n.shape == (1,) and n[0] == 1, "NumberOfDataSets")

    info = f["DataSetInfo"]
    img = info["Image"]
    X, Y, Z = (int(text(img, k)) for k in "XYZ")
    noc = int(text(img, "Noc"))
    check(text(img, "Unit") == "um", "Unit")
    ext = [(float(text(img, f"ExtMin{i}")), float(text(img, f"ExtMax{i}"))) for i in range(3)]
    vox = [(hi - lo) / s for (lo, hi), s in zip(ext, (X, Y, Z))]
    print(f"image {X}x{Y}x{Z} (x,y,z), {noc} channel(s), voxel {vox} um, extent {ext}")
    for k in ("Name", "Description", "RecordingDate"):
        text(img, k)
    ti = info["TimeInfo"]
    check(text(ti, "FileTimePoints") == "1" and text(ti, "DatasetTimePoints") == "1", "TimeInfo")
    text(ti, "TimePoint1")
    text(info["ImarisDataSet"], "Creator")
    text(info["Log"], "Entries")
    for c in range(noc):
        ch = info[f"Channel {c}"]
        color = [float(v) for v in text(ch, "Color").split()]
        rng = [float(v) for v in text(ch, "ColorRange").split()]
        check(len(color) == 3 and len(rng) == 2, f"Channel {c} Color/ColorRange")
        print(f"channel {c}: {text(ch, 'Name')!r} color {color} range {rng}")
    th = f["Thumbnail/Data"]
    check(th.dtype == np.uint8 and th.shape == (256, 1024), "Thumbnail")

    ds = f["DataSet"]
    levels = len(ds)
    esize = ds["ResolutionLevel 0/TimePoint 0/Channel 0/Data"].dtype.itemsize
    sizes = pyramid_sizes((X, Y, Z), (1 << 20) // esize)
    check(levels == len(sizes), f"levels {levels} != rule {len(sizes)}")
    print(f"{levels} levels: " + ", ".join(f"{s}" for s in sizes))

    src = None
    if args.zarr:
        import zarr
        g = zarr.open_group(args.zarr, mode="r")
        ms = g.attrs["ome"]["multiscales"][0] if "ome" in g.attrs else g.attrs["multiscales"][0]
        axes = [a["name"].lower() for a in ms["axes"]]
        arr = g[ms["datasets"][0]["path"]]

        def src(c, z0, z1):
            key = []
            for a in axes:
                key.append({"t": args.time, "c": c, "z": slice(z0, z1)}.get(a, slice(None)))
            return np.asarray(arr[tuple(key)])

    for r in range(levels):
        for c in range(noc):
            g = ds[f"ResolutionLevel {r}/TimePoint 0/Channel {c}"]
            d = g["Data"]
            sx, sy, sz = (int(text(g, f"ImageSize{a}")) for a in "XYZ")
            check((sx, sy, sz) == sizes[r], f"L{r}C{c} ImageSize {(sx, sy, sz)} != {sizes[r]}")
            check(d.chunks is not None and d.compression == "gzip", f"L{r}C{c} not chunked gzip")
            check(all(d.shape[a] % d.chunks[a] == 0 for a in range(3)), f"L{r}C{c} not padded to chunks")
            check(all(d.shape[a] >= (sz, sy, sx)[a] and d.shape[a] - (sz, sy, sx)[a] < d.chunks[a] for a in range(3)),
                  f"L{r}C{c} padding size")
            h = g["Histogram"][()]
            check(h.dtype == np.uint64 and h.shape == (256,), f"L{r}C{c} Histogram type")
            check(int(h.sum()) == sx * sy * sz, f"L{r}C{c} Histogram sum {int(h.sum())} != {sx * sy * sz}")
            hmin, hmax = float(text(g, "HistogramMin")), float(text(g, "HistogramMax"))
            # Data range, padding, and equality with the source or the level above.
            lo, hi = np.inf, -np.inf
            prev = ds[f"ResolutionLevel {r - 1}/TimePoint 0/Channel {c}/Data"] if r else None
            psz = sizes[r - 1] if r else None
            zstep = 2 if r and psz[2] // 2 == sz and psz[2] != sz else 1
            slab = max(1, args.slab // zstep)
            for z0 in range(0, sz, slab):
                z1 = min(sz, z0 + slab)
                block = d[z0:z1, :sy, :sx]
                lo, hi = min(lo, float(block.min())), max(hi, float(block.max()))
                if r == 0 and src is not None:
                    check(np.array_equal(block, src(c, z0, z1)), f"L0C{c} z {z0}:{z1} differs from zarr")
                if r > 0:
                    above = prev[z0 * zstep:z1 * zstep, :psz[1], :psz[0]]
                    want = downsample(above, (z1 - z0, sy, sx))
                    check(np.array_equal(block, want), f"L{r}C{c} z {z0}:{z1} is not the 2x mean of L{r - 1}")
            # Written with 3 decimals, as Imaris does.
            check(abs(lo - hmin) <= 1e-3 and abs(hi - hmax) <= 1e-3, f"L{r}C{c} HistogramMin/Max {hmin},{hmax} != data {lo},{hi}")
            for z0 in range(0, d.shape[0], args.slab):
                pad = d[z0:z0 + args.slab]
                inner = pad.copy()
                inner[: max(0, min(sz - z0, pad.shape[0])), :sy, :sx] = 0
                check(not inner.any(), f"L{r}C{c} padding not zero")
            print(f"L{r} C{c}: size {(sx, sy, sz)} stored {d.shape} chunks {d.chunks} range [{lo}, {hi}] ok")
    f.close()

    if args.reader:
        from imaris_ims_file_reader.ims import ims
        im = ims(args.ims, squeeze_output=False)
        print(f"imaris_ims_file_reader: shape {im.shape} levels {im.ResolutionLevels} "
              f"resolution {im.resolution} dtype {im.dtype}")
        check(im.shape == (1, noc, Z, Y, X), "reader shape")
        check(im.ResolutionLevels == levels, "reader levels")
        with h5py.File(args.ims, "r") as f2:
            for r in range(levels):
                sx, sy, sz = sizes[r]
                im.change_resolution_lock(r)
                for c in range(noc):
                    zc = sz // 2
                    got = np.asarray(im[0, c, zc, :, :]).squeeze()
                    want = f2[f"DataSet/ResolutionLevel {r}/TimePoint 0/Channel {c}/Data"][zc, :sy, :sx]
                    check(got.shape == want.shape and np.array_equal(got, want), f"reader L{r}C{c} z={zc}")
                print(f"reader L{r}: {im.metaData[r, 0, 0, 'shape']} resolution {im.metaData[r, 0, 0, 'resolution']} ok")
        if src is not None:
            im.change_resolution_lock(0)
            for c in range(noc):
                z = Z // 3
                check(np.array_equal(np.asarray(im[0, c, z]).squeeze(), src(c, z, z + 1)[0]), f"reader vs zarr C{c}")

    if failures:
        print(f"{len(failures)} check(s) failed")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
