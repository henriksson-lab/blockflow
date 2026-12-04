# In situ sequencing spot and color calling

Decode cycle-resolved microscopy images one field of view at a time. The example
uses Blockflow's multiscale Laplacian of Gaussian and regional peak kernels
to find spots in the maximum image across cycles and colors. It measures
each candidate in a two-pixel disk, subtracts the mean in a surrounding annulus,
and normalizes each cycle/channel by the 90th percentile of its positive spot
contrasts. The strongest normalized channel wins each cycle. Confidence is the
fractional margin over the runner-up. A cycle with no positive contrast is
written as `?`.

## Run on the Lee 2024 organoid benchmark

The image input is the SpaceTX directory containing `experiment.json`,
the primary FOV manifest, and its TIFFs, with one projected Z plane per
cycle/channel. Data preparation for the benchmark used Moldia's ISS2025 to
project the z-stacks, stitch the acquisition fields, and align the cycles.
This allows both callers to use the same input pixels when comparing spots
and colors. The output is streamed across FOVs while each FOV is resident in
memory. For this benchmark the example reads the prepared TIFFs directly. The local
`img2omezarr` tool is available to convert future microscopy acquisitions when
preparing an OME-Zarr workflow.

```sh
data=/husky/otherdataset/teresa/felice/lee-2024-iss-test/iss2025-reference/R1/decoding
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
