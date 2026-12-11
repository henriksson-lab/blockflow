# In situ sequencing spot and color calling

Decode cycle-resolved microscopy images one field of view at a time. The example
uses Blockflow's multiscale Laplacian of Gaussian and regional peak kernels
to find spots in the maximum image across cycles and colors. It measures
each candidate in a two-pixel disk, subtracts the mean in a surrounding annulus,
and normalizes each cycle/channel by the 90th percentile of its positive spot
contrasts. The strongest normalized channel wins each cycle. Confidence is the
fractional margin over the runner-up. A cycle with no positive contrast is
written as `?`.

## Run Slide A with Blockflow

Copy [slide-a.toml](slide-a.toml) to a run directory. Download the stitched
TIFFs and the headerless barcode-to-gene codebook into a `slide-a/`
subdirectory beside it. The dataset is available at
https://doi.org/10.6084/m9.figshare.7246952 and the codebook at
https://raw.githubusercontent.com/Moldia/in_situ_seq/master/input_example/NatMeth/ID_NatMeth.csv.

From the Blockflow checkout, run
`cargo run --release -p blockflow-iss -- --run-manifest /path/to/slide-a.toml`.
Blockflow tiles the TIFFs, aligns cycles using DAPI, calls and assigns spots,
and writes a new OME-Zarr reference with the RoZT point table inside it.
Open `slide-a.ome.zarr` in RoZT and select the `iss_spots` point layer.

For your own stitched acquisition, list one unsigned grayscale projected TIFF
per cycle and color. The plane paths in `input.grid.cycles` are relative to
`input.path`, and the signal list follows `input.colors`. Choose a grid
large enough to cover every plane. Smaller planes are padded on the right
and bottom. All inputs must share the same pixel pitch, orientation, and
origin before per-field cycle alignment. If the rounds already align,
set `registration.mode = "already_aligned"` and omit DAPI. A representative
first-cycle image or anchor TIFF can serve as `reference_tiff`. That image
controls output dimensions, so use one with the intended analysis footprint.
With an existing registered OME-Zarr, omit `reference_tiff` and set
`output.image` to the existing store. For TIFFs saved per field, use the
prepared SpaceTX interface below.

## Publish an ISS point table for RoZT

For prepared projected TIFFs in SpaceTX, save this as `run.toml` and run
`cargo run --release -p blockflow-iss -- --run-manifest /path/to/run.toml`.
Paths are relative to the manifest. The same command assigns genes and
publishes the points, so a separate export command is unnecessary.

```toml
schema_version = 1

[input]
format = "spacetx"
path = "prepared/experiment.json"
colors = "ACGT"
# fields = ["fov_000", "fov_001"]

[registration]
mode = "dapi_translation"   # or "already_aligned"

[placement]
mode = "spacetx_pixel_bounds"
# clip_padding = true       # Slide A's padded right and bottom tiles

[assignment]
codebook = "barcode_to_gene.csv"

[output]
image = "registered.ome.zarr"
layer = "iss_spots"

# [detection]
# threshold = 0.0015
# peak_calls = true
# anchor_minimum = 0.045

# [detection.anchors]
# fov_000 = "anchor-fov_000.tif"
# fov_001 = "anchor-fov_001.tif"
```

The existing OME-Zarr image defines the level-zero reference frame. Only
declare `spacetx_pixel_bounds` when `xc` and `yc` are integer, half-open
bounds in that image's pixels, `[origin, origin + plane size]`. When bounds
use other units or conventions, use explicit origins instead:

```toml
[placement]
mode = "field_origins"
origins = { fov_000 = [0, 0], fov_001 = [2000, 0] } # [x, y] in reference pixels
```

Both modes assume the field and the reference image have the same pixel
spacing and orientation. Placement offsets are nonnegative integers. The
runner validates them against the reference dimensions. Enable
`clip_padding` only for known trailing padding so detections outside the
image are counted and dropped. DAPI registration aligns cycles within a
field. Each optional anchor TIFF must already be in its field's
first-cycle frame. Fields without a dedicated anchor use the maximum
projection across sequencing cycles and channels.

Supply a headerless CSV whose first two columns are barcode and gene,
with one exact mapping per barcode. The point table retains incomplete and
unlisted calls with an explicit assignment status. Open the `iss_spots`
point layer in RoZT.
The run publishes `table.csv` and `run.json` together under
`registered.ome.zarr/tables/iss_spots/`. The run record includes resolved
settings, SHA-256 hashes of the source files, measured cycle offsets in
`(dy, dx)` order, and per-field call counts. To publish another run, pick a different layer name.

Both readers expect projected planes. Microscope export, projection,
and any acquisition stitching happen before decoding. The legacy SpaceTX
command shown below still produces its original CSV.

## Run on the Lee 2024 organoid benchmark

The image input is the SpaceTX directory containing `experiment.json`,
the primary FOV manifest, and its TIFFs, with one projected Z plane per
cycle/channel. Data preparation for the benchmark used Moldia's ISS2025 to
project the z-stacks, stitch the acquisition fields, and align the cycles.
This allows both callers to use the same input pixels when comparing spots
and colors. The output is streamed across FOVs while each FOV is resident in
memory.

```sh
data=/path/to/iss2025-reference/R1/decoding
cargo run --release -p blockflow-iss -- \
  "$data/1_SpaceTX_format" \
  --reference "$data/2_decoded/R1_decoded.csv" \
  --output iss-calls.csv
```

Add `--fov fov_005` for a single field. The default `ABCDE` channel order
corresponds to AF750, AF488, Cy3, Cy5 and CFP **in the prepared SpaceTX
data**. Set `--colors` in the input channel order for a different experiment.
The five-letter words encode dye calls from the organoid mock codebook.

For unaligned, projected FOVs on a common grid, pass `--register` when SpaceTX
contains a `nuclei` image per cycle. This estimates a subpixel translation
against the first cycle by phase correlation and applies Blockflow's linear
affine resampling to every color in the moving cycle. Its diagnostic reports
the measured displacement in `(dy, dx)` order. The benchmark images already
share a grid, so the command above leaves this option off.

## Comparing calls

The comparison finds one-to-one matches by increasing Euclidean distance
within each FOV, using `x,y` in tile-local pixels. The radius defaults to two
pixels. It reports spatial precision and recall against Moldia, followed
by exact color-word and per-cycle color agreement among spatial matches.
The output also contains `xc,yc` in the experiment's declared coordinate
system, the detection response, and per-cycle quality values. The
`--threshold` option changes the minimum bright-blob response.

On the 16 organoid tiles, the default settings called 93,653 spots. Of these,
67,340 matched the 79,494 ISS2025 spots within two pixels.

| Metric | Agreement with ISS2025 |
|---|---:|
| Spatial precision | 71.9% |
| Spatial recall | 84.7% |
| Exact five-cycle color word among spatial matches | 76.9% |
| Per-cycle color among spatial matches | 91.7% |

A synthetic two-cycle check with known `(dy, dx) = (4, -3)` recovered both
spots and both expected color words under `--register`.

Moldia's calls are a software comparison for spot and color recovery. The
organoid mock codebook covers all combinations of the five dyes. A biological
target assignment requires the acquisition's experiment-specific codebook.

Sources: [Lee et al. 2024 test dataset](https://figshare.com/s/8e0c2bd43a3975fcff4a)
and [Moldia ISS2025](https://github.com/Moldia/ISS2025).

## Dedicated anchor and peak calling

Pass `--anchor` with a spot-stain TIFF in the first cycle's coordinate frame.
Select one FOV when the experiment contains multiple tiles. This path applies
Blockflow grayscale morphology to produce a white top-hat, finds multiscale
peaks, and checks that the surrounding 3×3 area has enough anchor signal.
`--anchor-minimum` sets the minimum mean support in normalized TIFF units.

Use `--peak-calls` to call colors from disk maxima after annulus background
subtraction. It can also be used without an anchor. The confidence score
combines color purity with absolute peak signal and reports the weakest
cycle. Its scale differs from the original confidence score.

```sh
cargo run --release -p blockflow-iss -- /tmp/iss-example --colors ACGT \
  --register --anchor /tmp/iss-example/anchor.tif --peak-calls -o calls.csv
```
