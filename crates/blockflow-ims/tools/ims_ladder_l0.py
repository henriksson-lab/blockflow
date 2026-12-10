#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Ladder rung L0: re-write an .ims file's content through libhdf5 (h5py) the
way Bitplane's ImarisWriter does, as a known-good layout baseline.

    ims_ladder_l0.py SOURCE.ims L0.ims

ImarisWriter (writer/bpWriterHDF5.cxx): H5Fcreate with libver bounds
(V18, V18), close, H5Fopen with default access (so the v2 superblock stays and
objects are created by the 1.8 rules); root attributes first; per channel
group ImageSizeX/Y/Z, then the chunked `Data` (H5P_DEFAULT fill and
allocation, gzip only when compressing); HistogramMin/Max and `Histogram`
(u64, contiguous); DataSetInfo sections; Thumbnail. Every text attribute is a
1-D array of 1-byte NULLTERM C strings. DataSetTimes is copied as Imaris
itself writes it (ImarisWriter omits it).

Data values, chunk shapes, filters and attribute values are taken from
SOURCE, so the only differences from SOURCE are in how the file is built.
"""
import sys

import h5py
import numpy as np

src_path, dst_path = sys.argv[1], sys.argv[2]

CHAR = h5py.h5t.C_S1.copy()
CHAR.set_size(1)
CHAR.set_strpad(h5py.h5t.STR_NULLTERM)


def text(obj, name, value):
    """ImarisWriter WriteAttribute: H5T_C_S1 (size 1), dataspace {len}."""
    raw = np.frombuffer(value.encode() or b"\0", dtype="S1")
    space = h5py.h5s.create_simple((len(raw),))
    attr = h5py.h5a.create(obj.id, name.encode(), CHAR, space)
    attr.write(raw, mtype=CHAR)


def copy_attrs(src, dst):
    for name, value in src.attrs.items():
        if value.dtype.kind == "S" and value.dtype.itemsize == 1:
            text(dst, name, value.tobytes().decode())
        else:
            dst.attrs.create(name, value, dtype=value.dtype)


src = h5py.File(src_path, "r")
# Create with (V18, V18), close, reopen with defaults, as ImarisWriter.
h5py.File(dst_path, "w", libver=("v108", "v108")).close()
dst = h5py.File(dst_path, "r+")

root_order = ["ImarisDataSet", "ImarisVersion", "DataSetInfoDirectoryName",
              "ThumbnailDirectoryName", "DataSetDirectoryName"]
for name in root_order:
    text(dst, name, src.attrs[name].tobytes().decode())
dst.attrs.create("NumberOfDataSets", np.array([1], dtype=np.uint32))

levels = sorted(src["DataSet"], key=lambda s: int(s.split()[-1]))
for level in levels:
    for tp in sorted(src["DataSet"][level], key=lambda s: int(s.split()[-1])):
        for ch in sorted(src["DataSet"][level][tp], key=lambda s: int(s.split()[-1])):
            path = f"DataSet/{level}/{tp}/{ch}"
            s = src[path]
            g = dst.require_group(path)
            for name in ("ImageSizeX", "ImageSizeY", "ImageSizeZ"):
                text(g, name, s.attrs[name].tobytes().decode())
            data = s["Data"]
            kwargs = {}
            if data.compression == "gzip" and data.compression_opts:
                kwargs = dict(compression="gzip", compression_opts=data.compression_opts)
            if data.shuffle:
                kwargs["shuffle"] = True
            d = g.create_dataset("Data", shape=data.shape, dtype=data.dtype,
                                 chunks=data.chunks, **kwargs)
            step = data.chunks[0]
            for z in range(0, data.shape[0], step):  # one chunk slab at a time
                d[z:z + step] = data[z:z + step]
            for suffix in ("", "1024"):
                if "Histogram" + suffix not in s:
                    continue
                text(g, "HistogramMin" + suffix, s.attrs["HistogramMin" + suffix].tobytes().decode())
                text(g, "HistogramMax" + suffix, s.attrs["HistogramMax" + suffix].tobytes().decode())
                g.create_dataset("Histogram" + suffix, data=s["Histogram" + suffix][...].astype(np.uint64))

info = dst.require_group("DataSetInfo")
for section in src["DataSetInfo"]:
    copy_attrs(src["DataSetInfo"][section], info.require_group(section))

def nullterm_compound(dtype):
    """The numpy compound as an HDF5 type with NULLTERM strings (as Imaris'
    ObjectTimeBegin char[256]; numpy's S256 would map to NULLPAD)."""
    t = h5py.h5t.create(h5py.h5t.COMPOUND, dtype.itemsize)
    for name in dtype.names:
        field, offset = dtype.fields[name][:2]
        if field.kind == "S":
            member = h5py.h5t.C_S1.copy()
            member.set_size(field.itemsize)
            member.set_strpad(h5py.h5t.STR_NULLTERM)
        else:
            member = h5py.h5t.py_create(field)
        t.insert(name.encode(), offset, member)
    return t


if "DataSetTimes" in src:
    times = dst.require_group("DataSetTimes")
    for name in src["DataSetTimes"]:
        values = src["DataSetTimes"][name][...]
        htype = nullterm_compound(values.dtype)
        space = h5py.h5s.create_simple(values.shape)
        ds = h5py.h5d.create(times.id, name.encode(), htype, space)
        ds.write(h5py.h5s.ALL, h5py.h5s.ALL, values, mtype=htype)

if "Thumbnail" in src:
    dst.require_group("Thumbnail").create_dataset(
        "Data", data=src["Thumbnail/Data"][...].astype(np.uint8))

dst.close()
print(dst_path)
