# blockflow-bspline

The shared implementation of uniform cubic displacement fields for assembly-render,
ROZT and ULF. This crate builds independently of the Blockflow processing engine.
It contains the field document, nested and encoded control grids, evaluation,
derivatives, refinement and fold bounds. The viewer decides how to admit edits.

Deserialize a `BSplineDisplacementV1`, call `validate`, then pass points in field
axis order to `displacement3`. Both coordinates and displacements are in micrometres.
The pull map samples at the point plus its displacement. Controls outside the stored
grid are zero. Blockflow's image interpolation uses different boundary conditions.

Moved from [ROZT's field crate](https://github.com/henriksson-lab/rozt/tree/25b8a75567837b4bc924547546a3fa6127968f96/crates/newvolim-bspline)
and released here under MIT. See the [format specification](https://github.com/henriksson-lab/rozt/blob/main/docs/design/BSPLINE_TRANSFORM_LAYERS.md).
