# Destriping an OME-Zarr image

Runs one of the three destriping methods in `blockflow::ops::destriping` on
the channels and time points of one pyramid level. Writes one new
`t, c, z, y, x` OME-Zarr 0.5 pyramid with the source level's voxel size,
origin, spatial units and `omero` channel entries (labels, colours, windows).
Run parameters and per-volume timings go in the group's
`blockflow_destripe` attribute.

- `--channels 0,2` and `--times 0,1,5` select what to process; the default is
  all of each. The output keeps the selected order: output channel `i` is the
  `i`-th listed.
- `--dtype input|u8|u16|f32` is the stored type. `input` keeps uint8/uint16
  inputs as they are and stores anything else as float32. Integers are
  rounded and clamped to the type's range.
- Coarser levels are means of complete `2 x 2` windows in y and x (and z
  while z is at least 64 planes) of the stored level above, down to under 128
  pixels in-plane.
- Each `(t, c)` volume is its own one-phase plan, with blocks of whole planes
  (`--slab` planes along the normal). Its f64 scratch (`--work`, default
  `<out>.work`) is removed once the volume is written, so scratch holds at
  most one volume.

| `--method` | stripe model | use for |
|---|---|---|
| `wedge` | infinite, any angle (`ops::destripe`) | stripes much longer than the objects; fails when objects are a sizeable fraction of the plane (it removes their column means too) |
| `wavelet` | infinite, axis-aligned, widths up to `2^levels` (Münch et al. 2009) | the cheap default for straight stripes; `L` levels remove at most `1 - 2^-L` of a one-pixel stripe's energy |
| `variational` | finite stripes from an elongated kernel, any angle, total-variation image prior (VSNR, Fehrenbach et al. 2012) | shadows that start and stop; `--kernel one-sided` points the shadow in `+angle` |

`--plane yx|zx|zy` picks the planes: `zy`/`zx` planes contain z, so streaks
that persist through depth are stripes along their axis 0. `--multiplicative
--offset <dark level>` runs the method on `ln(v - offset)` and applies the
correction as a factor, which is the right model for light-sheet shadows.

```bash
cargo build --release -p blockflow-destripe-ome-zarr
target/release/blockflow-destripe-ome-zarr \
  --input image.ome.zarr --out destriped.ome.zarr \
  --plane zy --method wavelet --along 0 --levels 4 --order 4 --sigma 0.004 \
  --multiplicative --offset 100 --workers 16
```

`cargo test --release -p blockflow-destripe-ome-zarr` runs an end-to-end
check on a two-time, three-channel uint16 fixture. It checks the layout,
channel order, every level's placement, that each volume lands in its own
slot, and that stripes are removed.

## Measured on BLAZE H2760 6a (292 x 1000 x 1000, uint16)

40-core host, 16 workers, z-y planes:

- `wavelet` (L=4, db4, σ=0.004, multiplicative, offset 100), all three
  channels to uint16: 7–10 s per channel to destripe, 16–28 s per channel to
  write; 90 s in total.
- `variational` (300 iterations): ~0.55 s per z-y plane per worker, so
  ~10 min for the volume.

On this block the y/z "stripes" are mostly the long, asymmetric axial tails
of bright objects (about 6.5 % of peak at 400 µm on one side). They are signal
spread along z, not additive stripe noise. `wavelet` on z-y planes removes the
thin full-depth lines. The variational method with α ≥ 1 changes nothing, and
at α = 0.3 it dims the brightest voxels by 15–22 % while leaving the tails.
Axial deconvolution is the appropriate tool for the tails.

Limitations: one pyramid level and one parameter set per run; all selected
volumes must share one shape; no automatic choice of parameters or stripe
direction; the variational `α` scales with intensity (≈ 1/intensity
scale; logarithms in the multiplicative domain).
