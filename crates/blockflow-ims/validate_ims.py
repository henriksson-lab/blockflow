#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check an Imaris 5.5 (.ims) file written by `blockflow-ims` with h5py.

    validate_ims.py OUT.ims [--zarr IMAGE.ome.zarr] [--times T,T,...] [--reader]

* structure: root, DataSet, DataSetInfo, DataSetTimes and Thumbnail groups
  and attributes; every text attribute a 1-D array of 1-byte NULLTERM C
  strings; voxel type one of u8, u16, u32, f32;
* time: TimeInfo (DatasetTimePoints, FileTimePoints, TimePoint1..N strictly
  increasing) agrees with DataSetTimes/Time {ID, Birth, Death, IDTimeBegin}
  and DataSetTimes/TimeBegin;
* per level, time point and channel: Data chunked (gzip, or no filter at level 0), padded to whole
  chunks with zeros, ImageSize* attributes, Histogram (256) and, for 16/32-bit
  data, Histogram1024 equal to the histograms recomputed from the data (u8,
  u16 over the level's own range; u32, f32 over the time point's level-0
  range), HistogramMin/Max accordingly;
* pyramid: level sizes follow the Imaris halving rule and every level equals
  the f64 2x mean (truncated for integers) of the level above;
* with --zarr: level 0 of every channel and time point equals the OME-Zarr
  level 0 (time points --times, default all);
* with --reader: the independent `imaris_ims_file_reader` package opens the
  file and reads the same voxels and resolutions at every level and time.

Reads in z slabs, so memory stays bounded for large files. Exits non-zero
when any check failed.
"""
import argparse
import datetime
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
    """f64 mean of 2-windows along halved axes; truncated for integers."""
    z, y, x = size
    steps = [2 if src.shape[a] // 2 == size[a] and src.shape[a] != size[a] else 1 for a in range(3)]
    s = src[: z * steps[0], : y * steps[1], : x * steps[2]].astype(np.float64)
    acc = np.zeros(size, np.float64)
    for dz in range(steps[0]):
        for dy in range(steps[1]):
            for dx in range(steps[2]):
                acc += s[dz::steps[0], dy::steps[1], dx::steps[2]]
    mean = acc / float(steps[0] * steps[1] * steps[2])
    if np.issubdtype(src.dtype, np.integer):
        return np.trunc(mean).astype(src.dtype)
    return mean.astype(src.dtype)


def bins_of(values, lo, hi, nbins, integer):
    """Bin indices as blockflow-ims assigns them (see histogram_bin):
    floor((v - lo) * nbins / (hi - lo)) over the closed range, clamped."""
    if hi <= lo:
        return np.zeros(values.shape, np.int64)
    if integer:
        v = values.astype(np.uint64) - np.uint64(lo)
        # v < 2^32 and nbins <= 1024: the product fits in u64.
        b = (v * np.uint64(nbins)) // np.uint64(int(hi) - int(lo))
    else:
        b = np.floor((values.astype(np.float64) - lo) / (hi - lo) * nbins)
    return np.minimum(b, nbins - 1).astype(np.int64)


def parse_dt(s):
    return datetime.datetime.strptime(s[:26] if len(s) > 26 else s, "%Y-%m-%d %H:%M:%S.%f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ims")
    ap.add_argument("--zarr")
    ap.add_argument("--times", help="the zarr's time point of each file time point, comma-separated")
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

    # Time.
    ds = f["DataSet"]
    nt = len(ds["ResolutionLevel 0"])
    ti = info["TimeInfo"]
    check(text(ti, "FileTimePoints") == str(nt) and text(ti, "DatasetTimePoints") == str(nt), "TimeInfo counts")
    stamps = [text(ti, f"TimePoint{t + 1}") for t in range(nt)]
    check(all(len(s) == 23 for s in stamps), "TimePoint format YYYY-MM-DD HH:MM:SS.mmm")
    dts = [parse_dt(s) for s in stamps]
    check(all(a < b for a, b in zip(dts, dts[1:])), "TimePoints strictly increasing")
    check(text(img, "RecordingDate") == stamps[0], "RecordingDate == TimePoint1")
    tt = f["DataSetTimes/Time"][()]
    tb = f["DataSetTimes/TimeBegin"][()]
    check(tt.dtype.names == ("ID", "Birth", "Death", "IDTimeBegin") and all(tt.dtype[k] == np.int64 for k in tt.dtype.names),
          f"DataSetTimes/Time type {tt.dtype}")
    check(tb.dtype.names == ("ID", "ObjectTimeBegin") and tb.dtype["ObjectTimeBegin"].itemsize == 256 and tb.shape == (1,),
          f"DataSetTimes/TimeBegin type {tb.dtype} {tb.shape}")
    begin = tb[0]["ObjectTimeBegin"].decode()
    check(len(begin) == 29, f"TimeBegin {begin!r} has 9 fraction digits")
    b0 = parse_dt(begin[:26])
    check(len(tt) == nt and list(tt["ID"]) == list(range(nt)) and not tt["IDTimeBegin"].any(), "Time IDs")
    for t in range(nt):
        want = b0 + datetime.timedelta(microseconds=int(tt["Birth"][t]) // 1000)
        check(want.strftime("%Y-%m-%d %H:%M:%S.%f")[:23] == stamps[t], f"TimePoint{t + 1} {stamps[t]} != TimeBegin + Birth {want}")
        check(tt["Death"][t] > tt["Birth"][t] and (t + 1 == nt or tt["Death"][t] == tt["Birth"][t + 1]), f"Death of {t}")
    print(f"{nt} time point(s): {stamps[0]} .. {stamps[-1]}, TimeBegin {begin}")

    levels = len(ds)
    d0 = ds["ResolutionLevel 0/TimePoint 0/Channel 0/Data"]
    check(d0.dtype in (np.uint8, np.uint16, np.uint32, np.float32), f"voxel type {d0.dtype}")
    esize = d0.dtype.itemsize
    integer = np.issubdtype(d0.dtype, np.integer)
    exact = esize <= 2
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
        ztimes = [int(v) for v in args.times.split(",")] if args.times else list(range(nt))

        def src(t, c, z0, z1):
            key = []
            for a in axes:
                key.append({"t": ztimes[t], "c": c, "z": slice(z0, z1)}.get(a, slice(None)))
            return np.asarray(arr[tuple(key)])

    for t in range(nt):
        for c in range(noc):
            lvl0_range = None
            for r in range(levels):
                g = ds[f"ResolutionLevel {r}/TimePoint {t}/Channel {c}"]
                d = g["Data"]
                tag = f"L{r}T{t}C{c}"
                sx, sy, sz = (int(text(g, f"ImageSize{a}")) for a in "XYZ")
                check((sx, sy, sz) == sizes[r], f"{tag} ImageSize {(sx, sy, sz)} != {sizes[r]}")
                check(d.dtype == d0.dtype, f"{tag} dtype")
                check(d.chunks is not None and d.compression in ("gzip", None), f"{tag} not chunked (gzip or uncompressed)")
                check(all(d.shape[a] % d.chunks[a] == 0 for a in range(3)), f"{tag} not padded to chunks")
                check(all(d.shape[a] >= (sz, sy, sx)[a] and d.shape[a] - (sz, sy, sx)[a] < d.chunks[a] for a in range(3)),
                      f"{tag} padding size")
                prev = ds[f"ResolutionLevel {r - 1}/TimePoint {t}/Channel {c}/Data"] if r else None
                psz = sizes[r - 1] if r else None
                zstep = 2 if r and psz[2] // 2 == sz and psz[2] != sz else 1
                slab = max(1, args.slab // zstep)
                lo, hi = np.inf, -np.inf
                for z0 in range(0, sz, slab):
                    z1 = min(sz, z0 + slab)
                    block = d[z0:z1, :sy, :sx]
                    fin = block[np.isfinite(block)] if not integer else block
                    if fin.size:
                        lo, hi = min(lo, float(fin.min())), max(hi, float(fin.max()))
                    if r == 0 and src is not None:
                        check(np.array_equal(block, src(t, c, z0, z1)), f"{tag} z {z0}:{z1} differs from zarr")
                    if r > 0:
                        above = prev[z0 * zstep:z1 * zstep, :psz[1], :psz[0]]
                        want = downsample(above, (z1 - z0, sy, sx))
                        check(np.array_equal(block, want, equal_nan=not integer),
                              f"{tag} z {z0}:{z1} is not the 2x mean of L{r - 1}")
                if r == 0:
                    lvl0_range = (lo, hi)
                hlo, hhi = (lo, hi) if exact else lvl0_range
                if hlo > hhi:
                    hlo = hhi = 0.0
                hmin, hmax = float(text(g, "HistogramMin")), float(text(g, "HistogramMax"))
                # Written with 3 decimals, as Imaris does.
                check(abs(hlo - hmin) <= 1e-3 * max(1, abs(hlo)) and abs(hhi - hmax) <= 1e-3 * max(1, abs(hhi)),
                      f"{tag} HistogramMin/Max {hmin},{hmax} != {hlo},{hhi}")
                for name, nbins in (("Histogram", 256), ("Histogram1024", 1024)):
                    if name == "Histogram1024" and esize == 1:
                        check(name not in g, f"{tag} unexpected {name}")
                        continue
                    h = g[name][()]
                    check(h.dtype == np.uint64 and h.shape == (nbins,), f"{tag} {name} type")
                    want = np.zeros(nbins, np.uint64)
                    for z0 in range(0, sz, slab):
                        block = d[z0:min(sz, z0 + slab), :sy, :sx].ravel()
                        if not integer:
                            block = block[np.isfinite(block)]
                        want += np.bincount(bins_of(block, hlo, hhi, nbins, integer), minlength=nbins).astype(np.uint64)
                    check(np.array_equal(h, want), f"{tag} {name} differs from the data's")
                    if name == "Histogram1024":
                        check(abs(float(text(g, "HistogramMin1024")) - hmin) < 1e-9
                              and abs(float(text(g, "HistogramMax1024")) - hmax) < 1e-9, f"{tag} {name} range")
                for z0 in range(0, d.shape[0], args.slab):
                    pad = d[z0:z0 + args.slab]
                    inner = pad.copy()
                    inner[: max(0, min(sz - z0, pad.shape[0])), :sy, :sx] = 0
                    check(not inner.any(), f"{tag} padding not zero")
                print(f"{tag}: size {(sx, sy, sz)} stored {d.shape} chunks {d.chunks} range [{lo}, {hi}] ok")
    f.close()

    if args.reader:
        from imaris_ims_file_reader.ims import ims
        im = ims(args.ims, squeeze_output=False)
        print(f"imaris_ims_file_reader: shape {im.shape} levels {im.ResolutionLevels} "
              f"resolution {im.resolution} dtype {im.dtype}")
        check(im.shape == (nt, noc, Z, Y, X), "reader shape")
        check(im.ResolutionLevels == levels and im.TimePoints == nt and im.Channels == noc, "reader counts")
        with h5py.File(args.ims, "r") as f2:
            for r in range(levels):
                sx, sy, sz = sizes[r]
                im.change_resolution_lock(r)
                for t in range(nt):
                    for c in range(noc):
                        zc = sz // 2
                        got = np.asarray(im[t, c, zc, :, :]).squeeze()
                        want = f2[f"DataSet/ResolutionLevel {r}/TimePoint {t}/Channel {c}/Data"][zc, :sy, :sx]
                        check(got.shape == want.shape and np.array_equal(got, want, equal_nan=not integer),
                              f"reader L{r}T{t}C{c} z={zc}")
                print(f"reader L{r}: {im.metaData[r, 0, 0, 'shape']} resolution {im.metaData[r, 0, 0, 'resolution']} ok")
        if src is not None:
            im.change_resolution_lock(0)
            for t in range(nt):
                for c in range(noc):
                    z = Z // 3
                    check(np.array_equal(np.asarray(im[t, c, z]).squeeze(), src(t, c, z, z + 1)[0]), f"reader vs zarr T{t}C{c}")

    if failures:
        print(f"{len(failures)} check(s) failed")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
