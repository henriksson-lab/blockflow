// SPDX-License-Identifier: MIT
//
// Original work for this crate. Written from the definition of the operation —
// smooth, differentiate twice, decompose, combine — not adapted from any
// implementation of it.
//
// A multi-scale second-derivative structure filter: the response is large where
// the local intensity forms an **elongated ridge** and small where it forms a
// blob or a sheet — or, with [`PlateResponse`], large on a **sheet** instead.
//
// The construction, in four steps
// -------------------------------
// At one scale, and per voxel:
//
// 1. **Smooth.** A separable Gaussian of a per-axis standard deviation,
//    truncated at a stated multiple of it and normalised to sum to one. Per-axis
//    rather than scalar because a volume's voxels are not required to be cubes,
//    and which sigma belongs on which axis is the caller's knowledge, not this
//    file's.
// 2. **Differentiate twice.** The six components of the Hessian, by the central
//    stencils `[1, -2, 1]` on a diagonal and the four-corner difference off it.
//    Each is scaled by `sigma_a^gamma * sigma_b^gamma` — without that the
//    derivatives of a wider Gaussian are uniformly smaller and step 4's maximum
//    would always choose the narrowest scale, which is not a preference but an
//    artefact.
// 3. **Decompose.** The three eigenvalues of that symmetric 3x3, in closed form.
//    See [`symmetric_eigenvalues`] for what "closed form" costs and what is done
//    about it.
// 4. **Combine.** A [`Response`] folds the eigenvalues into one number. There
//    are three of them and they answer differently, which is why the choice is a
//    parameter rather than a constant:
//    * [`RidgeResponse`] orders the eigenvalues by magnitude and multiplies
//      three saturating terms — the two shape ratios that separate a line from a
//      sheet and from a blob, times a term that suppresses the near-flat
//      background. Bounded by one.
//    * [`RatioResponse`] takes them in algebraic order and carries the largest
//      curvature's **magnitude** through two power-law terms. Unbounded, and in
//      the units of the input's own second derivative. See its documentation for
//      why no setting of the first is the second.
//    * [`PlateResponse`] asks the other question: a **sheet** (one large
//      curvature, two small), Descoteaux-2005 style, which both of the above
//      score as zero. Bounded by one. This is the response for membranes.
//
// The multi-scale form runs 1-4 at each scale in the list and keeps the largest
// response, which is what makes the filter answer for structures of a range of
// widths rather than one.
//
// The reach, and where its two terms come from
// --------------------------------------------
// `reach = gaussian radius + 1`, per axis, maximised over the scales.
//
// The `+ 1` is the derivative stencil and it is not decoration. To answer at
// voxel `v` the filter needs the *smoothed* field at `v ± 1` on each axis (the
// cross terms need `v ± 1` on two axes at once), and the smoothed field at `u`
// needs the input within the Gaussian radius of `u`. The two compose by
// addition, exactly the way `local.rs`'s lattice distance and window radius do,
// and an implementation that declared only the Gaussian radius would be short by
// one voxel everywhere.
//
// It is *tight*: the outermost tap of the truncated Gaussian has a non-zero
// weight and the outer coefficient of the second-difference stencil is 1, so the
// answer at `v` genuinely depends on the input at `v ± (radius + 1)`. The
// integration suite understates it by exactly one voxel and requires the output
// to change.
//
// Why the intermediates are **not** side outputs
// ----------------------------------------------
// The smoothed volume, the six Hessian components and the three eigenvalues stay
// internal to `apply`. A side output is terminal — nothing reads one back inside
// the chain — while here the primary result is computed *from* the Hessian; and
// `apply_side` is handed the operands and never an intermediate, so declaring
// them would not hand the executor a field that already exists, it would make
// the op compute them a second time. With `S` scales that is `10 * S` arrays the
// size of the image, written, for fields that are a pure function of the input
// and the parameters.
//
// What *is* offered as a side output
// ----------------------------------
// One thing, opt-in: **which scale won** ([`RidgeFilterOp::with_scale_map`]).
// That is a result rather than an intermediate — it is not derivable from the
// response, and it is the second half of the answer for a caller who wants to
// know how wide the structure at a voxel is, not only that there is one. It is
// opt-in because declaring it runs the whole multi-scale pass **twice**; see
// [`RidgeFilterOp::with_scale_map`] for why the argmax cannot be recovered from
// what `apply_side` is handed.
//
// Costs
// -----
// Measured; see [`cost_report`], which is runnable and prints the table the two
// constants at the bottom of this file were read off.
//
// The smoothing's *own* speed has a second measurement of its own,
// [`SMOOTHING_MEASUREMENT`], because the separable pass is not only this filter's
// first step — it is what `ops::smooth` and `ops::deconvolve` are made of, and it
// is the one piece here whose inner loop has been rewritten for speed rather than
// written for clarity. That measurement times the rewritten walk against the
// one-voxel-at-a-time form it replaced, and checks in the same run that the two
// still agree on every bit.

use ndarray::{Array3, ArrayD, ArrayView3, ArrayViewMut3, Axis, Slice};

use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::op::{Anchor, BlockOp, Output, SideBlock, Slicing, SourceInputs};
use crate::reach::Reach;
use crate::voxels::Voxels;

use super::shapes_agree;
use super::structure_tensor::Eigenvalue;

// ------------------------------------------------------------ smoothing --

/// How far a Gaussian of `sigma` truncated at `truncate` standard deviations
/// reaches, in voxels.
///
/// `ceil`, not `round`: the kernel must contain every tap whose weight is
/// counted, and rounding down would build a narrower kernel than the one this
/// number describes — which is the reach and the arithmetic disagreeing, the
/// failure this crate is arranged against.
///
/// Zero for a zero sigma, which is the **axis this blur does not touch** — see
/// [`gaussian_weights`]. [`ScaleSpace`] still refuses one, because a ridge
/// filter differentiates the smoothed field on every axis and has its own reason
/// to want all three positive.
pub fn gaussian_radius(sigma: f64, truncate: f64) -> usize {
    if !(sigma > 0.0) || !(truncate > 0.0) || !sigma.is_finite() || !truncate.is_finite() {
        return 0;
    }
    (truncate * sigma).ceil() as usize
}

/// The normalised, truncated Gaussian along one axis, lowest offset first.
///
/// The weights are computed from `x * x`, so the kernel is exactly symmetric —
/// the tap at `-k` and the tap at `+k` are the same bits, not merely the same
/// number to within a rounding. That matters for the second-difference stencil
/// above it, whose whole business is cancellation.
///
/// **A sigma of zero is the identity on that axis**, and returns the one-tap
/// kernel `[1.0]`. It is not a degenerate case to be refused: it is how a caller
/// says *this axis is not blurred*, which is what a blur flat on one axis — a
/// plane-by-plane smoothing of a volume — consists of.
///
/// The zero case is returned before the loop rather than falling out of it,
/// because the loop divides by `sigma`: at zero the single tap would be
/// `0.0 / 0.0`, and `NaN.exp()` is `NaN`. A special case that produces the
/// obviously right answer is better than arithmetic that produces a quiet one.
pub fn gaussian_weights(sigma: f64, truncate: f64) -> Result<Vec<f64>> {
    if sigma < 0.0 || !sigma.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "a smoothing scale must be a non-negative, finite number of voxels; got {sigma}. \
             Zero is legitimate and means the axis is not blurred."
        )));
    }
    if sigma == 0.0 {
        return Ok(vec![1.0]);
    }
    if !(truncate > 0.0) || !truncate.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "a truncation must be a positive, finite multiple of the scale; got {truncate}"
        )));
    }
    let radius = gaussian_radius(sigma, truncate) as isize;
    let mut weights: Vec<f64> = (-radius..=radius)
        .map(|step| {
            let ratio = step as f64 / sigma;
            (-0.5 * ratio * ratio).exp()
        })
        .collect();
    let total: f64 = weights.iter().sum();
    if !(total > 0.0) || !total.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "a Gaussian of sigma {sigma} truncated at {truncate} has no usable weight"
        )));
    }
    for weight in &mut weights {
        *weight /= total;
    }
    Ok(weights)
}

/// What a neighbourhood reads when it runs off the end of the array it was
/// handed.
///
/// A convolution of radius `r` asks for the sample at `v - r` even when `v` is
/// the first voxel of an axis, and no arithmetic answers that question — it is a
/// **convention**, so it is named here, in the one place a neighbourhood turns
/// an offset into an index, and the caller states which one they meant. The two
/// differ **only** where the offset leaves the array; inside, they are the same
/// index and therefore the same bits.
///
/// **A boundary rule is about the array's own edge**, so what it means depends
/// entirely on whether that edge is real. This crate hands a block its core
/// grown by the halo and *clipped at the volume*, so the array's edge is the
/// volume's face exactly when the volume has a face there, and is otherwise
/// interior — where the halo guarantees no tap of a core voxel reaches it. Both
/// modes therefore reproduce the whole-volume answer under decomposition, and
/// they reproduce it at the volume's face rather than at a block's seam.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum Boundary {
    /// The nearest sample inside the array is repeated outwards:
    /// `a a a a | a b c d | d d d d`.
    ///
    /// The default, and the convention every neighbourhood in `ops` used before
    /// there was a choice. It is the one that leaves a constant field constant
    /// at a face, because every invented sample is a sample that was really
    /// there.
    #[default]
    Clamp,
    /// The array is mirrored about the position **half a sample outside** each
    /// end, so the edge sample is repeated once and the run then reverses:
    /// `d c b a | a b c d | d c b a`.
    ///
    /// In indices: `-1` reads `0`, `-2` reads `1`, and at the top `n` reads
    /// `n - 1` and `n + 1` reads `n - 2`. There is no fixed point at the edge —
    /// the mirror sits *between* `-1` and `0` — which is what distinguishes it
    /// from the other reflection in common use, the one whose mirror lands *on*
    /// the edge sample so that `-1` reads `1`. The two differ in every boundary
    /// voxel and the choice here is the first, which is the more usual default.
    ///
    /// This also leaves a constant field constant, and unlike [`Self::Clamp`] it
    /// leaves a *linear ramp* looking like a ramp reversed rather than like a
    /// plateau, which is the reason to want it.
    Reflect,
}

impl Boundary {
    /// The halo, `(below, above)`, that a stencil reading `lo` below and `hi`
    /// above each output needs on one axis under this convention.
    ///
    /// **Under [`Self::Clamp`] it is the stencil's own two sides**: a clamped
    /// tap lands on the edge sample, which is within the side it left by.
    ///
    /// **Under [`Self::Reflect`] an asymmetric stencil needs more.** A tap that
    /// leaves the volume through the high face by `k` samples reads the sample
    /// `k - 1` *below* the face, so a core voxel next to the face reads up to
    /// `hi - 1` samples below itself through the reflection even when the
    /// stencil's low side `lo` is shorter; the low face mirrors that. Hence
    /// `(max(lo, hi - 1), max(hi, lo - 1))`. A symmetric stencil (`lo == hi`)
    /// is unchanged, which is why every Gaussian in this crate could ignore it;
    /// a lopsided [`super::convolve::Kernel`] cannot.
    pub fn read_sides(self, lo: usize, hi: usize) -> (usize, usize) {
        match self {
            Boundary::Clamp => (lo, hi),
            Boundary::Reflect => (lo.max(hi.saturating_sub(1)), hi.max(lo.saturating_sub(1))),
        }
    }

    /// The sample `position` names, as an index into an axis of `extent`.
    ///
    /// `position` is signed and unbounded on purpose: it is `centre + offset`
    /// and both ends can leave the axis, on the same call, when the kernel is
    /// wider than the array. That is not a corner case to be assumed away — a
    /// radius of forty against an axis of three voxels is an ordinary thing to
    /// ask of a wide blur on a thin volume — so [`Self::Reflect`] folds
    /// **repeatedly**, by the periodicity rather than by a single mirror. A
    /// one-fold reflection would answer `-38` with `37`, which is not an index
    /// of a three-voxel axis at all.
    ///
    /// The period is `2 * extent`: one traversal outwards and one back, with no
    /// sample shared between them, which is the counting that makes the mirror
    /// sit half a sample outside the edge. Written as a remainder rather than a
    /// loop so the cost does not grow with how far outside the position is.
    ///
    /// An axis of one voxel has one answer under both conventions, and an empty
    /// axis has none — it is never sampled, because the smoothing returns before
    /// its loop when any extent is zero. Both are folded into the same early
    /// return, which also keeps `Clamp`'s `clamp(0, extent - 1)` away from the
    /// empty axis's inverted range.
    pub fn index(self, position: isize, extent: usize) -> usize {
        if extent <= 1 {
            return 0;
        }
        let extent = extent as isize;
        match self {
            Boundary::Clamp => position.clamp(0, extent - 1) as usize,
            Boundary::Reflect => {
                let period = 2 * extent;
                let mut folded = position % period;
                if folded < 0 {
                    folded += period;
                }
                if folded >= extent {
                    (period - folded - 1) as usize
                } else {
                    folded as usize
                }
            }
        }
    }
}

/// One separable pass: convolve `src` along `axis` with `kernel` into `dst`.
///
/// **Generic over the element type**, which is as far as the algorithm allows: a
/// convolution accumulates, so it needs a way into `f64` and nothing else. The
/// three passes of a smoothing therefore share one function — the first reads the
/// caller's element type with no copy, the second and third read `f64`.
///
/// The neighbourhood is resolved against the array handed in by `boundary`, and
/// that is the **only** place this file decides what lies outside an array — see
/// [`Boundary`] for what that means at a volume face against a block seam.
///
/// **Two implementations of one sum**, and the choice between them is a property
/// of the memory and never of the arithmetic. [`convolve_axis_packed`] runs when
/// both arrays are contiguous in the standard order, which is what every array
/// this crate allocates is and what every caller in `ops` hands over;
/// [`convolve_axis_strided`] is the statement of what the fast path has to
/// reproduce and the fallback for a view that is neither. They agree **bit for
/// bit** — see `the_packed_and_strided_walks_agree_on_every_bit`, which is what
/// makes this a rewrite of the walk rather than a second convolution.
fn convolve_axis<T>(
    src: ArrayView3<'_, T>,
    axis: usize,
    kernel: &[f64],
    boundary: Boundary,
    mut dst: ArrayViewMut3<'_, f64>,
) where
    T: Copy + Into<f64>,
{
    let shape = [src.shape()[0], src.shape()[1], src.shape()[2]];
    if src.as_slice().is_some() && dst.as_slice().is_some() {
        let source = src.as_slice().expect("just checked");
        let target = dst.as_slice_mut().expect("just checked");
        convolve_axis_packed(source, shape, axis, kernel, boundary, target);
        return;
    }
    convolve_axis_strided(src, axis, kernel, boundary, dst);
}

/// [`convolve_axis`] written out one voxel at a time.
///
/// This is the **definition**: for each output voxel, the taps in ascending
/// order, each resolved against the array by `boundary`. Every faster form here
/// is a re-association of these loops that leaves each output voxel's own sum in
/// this order, and the test that says so compares the bits.
fn convolve_axis_strided<T>(
    src: ArrayView3<'_, T>,
    axis: usize,
    kernel: &[f64],
    boundary: Boundary,
    mut dst: ArrayViewMut3<'_, f64>,
) where
    T: Copy + Into<f64>,
{
    let shape = [src.shape()[0], src.shape()[1], src.shape()[2]];
    let radius = (kernel.len() / 2) as isize;
    let extent = shape[axis];
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                let here = [i, j, k];
                let centre = here[axis] as isize;
                let mut total = 0.0;
                // Lowest offset first, always: the summation order is part of
                // the answer, and two blocks that summed the same taps in two
                // orders would disagree in the last bit.
                for (step, &weight) in kernel.iter().enumerate() {
                    let mut index = here;
                    index[axis] = boundary.index(centre + step as isize - radius, extent);
                    total += weight * src[index].into();
                }
                dst[here] = total;
            }
        }
    }
}

/// [`convolve_axis`] over two flat buffers in the standard order.
///
/// **Same sum, same order, different loop nest.** Both forms give the output at
/// `v` the value `((0 + w0 x0) + w1 x1) + ...` with the taps ascending; what
/// changes is *when* each of those additions happens. Swapping the tap loop
/// outside the loop over the positions that share a tap index does not reorder
/// any one voxel's sum — it only interleaves the sums of voxels that never
/// interact — so the transformation is exact rather than approximate, and the
/// `+ 0.0` the accumulator starts from is kept rather than folded away because
/// `0.0 + (-0.0)` is `+0.0` and `-0.0` is not.
///
/// What that buys, in the order the profile ranked it:
///
/// * **The boundary fold leaves the inner loop.** [`Boundary::Reflect`] costs an
///   integer division, and at a radius of forty it was **62% of the whole pass**
///   — more than the multiply and the add together, measured as the difference
///   between the two conventions, which are otherwise the same walk. Resolved
///   once per (position, tap) instead of once per (voxel, tap), it is amortised
///   over every voxel that shares the index, which is the length of the trailing
///   axes. ([`convolve_innermost_packed`] has no trailing axes to amortise over
///   and gets rid of it a different way.)
/// * **The accumulation vectorises.** One voxel's sum is a chain of dependent
///   `add`s and nothing can overlap them; a *row* of voxels sharing one tap is
///   as many independent chains as the row is long, which is a contiguous read,
///   a broadcast weight, and as many lanes at once as the target has.
/// * **The subscript becomes a slice.** No per-tap stride dot product, no three
///   bounds checks, and no `[usize; 3]` spilled to the stack and reloaded
///   because `axis` is a runtime value. This was the *obvious* candidate and the
///   profile put it third: about 12% between the two of them, against the fold's
///   62%.
///
/// `dst` is the accumulator. It is a different buffer from `src` in every caller
/// — a separable pass that read and wrote one array would already be wrong,
/// tap-hoisted or not.
fn convolve_axis_packed<T>(
    src: &[T],
    shape: [usize; 3],
    axis: usize,
    kernel: &[f64],
    boundary: Boundary,
    dst: &mut [f64],
) where
    T: Copy + Into<f64>,
{
    let extent = shape[axis];
    if shape[0] == 0 || shape[1] == 0 || shape[2] == 0 {
        return;
    }
    // How many voxels share one position on `axis`, and how many independent
    // slabs of those there are. The two are the whole of the layout: the voxel
    // at position `a` of slab `o`, offset `b` along the trailing axes, lives at
    // `(o * extent + a) * inner + b`.
    let inner: usize = shape[axis + 1..].iter().product();
    let outer: usize = shape[..axis].iter().product();
    if inner == 1 {
        convolve_innermost_packed(src, outer, extent, kernel, boundary, dst);
        return;
    }
    let radius = (kernel.len() / 2) as isize;
    // Which sample each (position, tap) reads. **Built once for the whole axis**,
    // not once per slab: the fold does not depend on where along the leading axes
    // the row is. So the boundary convention costs `extent * taps` divisions for
    // an array of any size, rather than that many per slab.
    //
    // Measured neutral at 64 x 64 x 64, where there are only sixty-four slabs and
    // the per-slab form was already amortised past the point of mattering; kept
    // because what it removes grows with the leading axes and what it costs does
    // not, so the shape where it would show is exactly the shape nobody times.
    let table: Vec<usize> = (0..extent)
        .flat_map(|position| {
            (0..kernel.len())
                .map(move |step| position as isize + step as isize - radius)
                .map(|at| boundary.index(at, extent))
        })
        .collect();
    for slab in 0..outer {
        let base = slab * extent * inner;
        for position in 0..extent {
            let taps = &table[position * kernel.len()..(position + 1) * kernel.len()];
            let out_row = &mut dst[base + position * inner..base + (position + 1) * inner];
            accumulate_row(src, base, inner, taps, kernel, out_row);
        }
    }
}

/// How many output voxels one pass over the taps carries at a time.
///
/// The accumulator for that many is small enough to live in registers for the
/// whole run over the kernel, which is what makes the difference: written to
/// memory, every tap costs a load of the partial sum and a store of it back, and
/// at eighty-one taps that is two memory operations per useful multiply-add.
///
/// It also shortens the reuse distance. The taps of one output position read
/// `taps.len()` runs of this many elements rather than of the whole trailing
/// extent, so the working set of the innermost loop is a few hundred bytes
/// wherever the array's trailing axes are large.
///
/// **Sixteen, measured rather than reasoned.** Four, eight, twelve, sixteen,
/// twenty-four and thirty-two were all tried at a radius of forty. Four is
/// 1.4x worse than sixteen on the two-axis blur and 1.7x on the three-axis one —
/// too few output voxels in flight to cover the multiply's latency — eight is
/// about 1.1x worse, and thirty-two is level with sixteen and no better. The
/// width of the machine's vector registers does not by itself say where that
/// curve turns over, which is why the number is a measurement and not a
/// derivation, and why the sweep is written down rather than the conclusion
/// alone.
const ROW_TILE: usize = 16;

/// One output row's worth of the accumulation in [`convolve_axis_packed`]:
/// `out[b] = sum over taps of weight * src[base + tap * stride + b]`, taps
/// ascending, `b` running over the length of `out_row`.
///
/// **There is deliberately no `inline` attribute here, and that is a
/// measurement.** `inline(never)` was worth about 13% at a radius of forty while
/// this was the only caller's inner loop — the register allocator, having to
/// keep that caller's slab and position bookkeeping live, was spilling the tile
/// [`ROW_TILE`] exists to hold. Once [`convolve_innermost_packed`] became a
/// second caller the attribute measured **neutral to marginally negative** over
/// four repetitions of the table each way, so it was taken out rather than left
/// in as a charm. A hint that used to pay is not the same thing as a hint that
/// pays.
fn accumulate_row<T>(
    src: &[T],
    base: usize,
    stride: usize,
    taps: &[usize],
    kernel: &[f64],
    out_row: &mut [f64],
) where
    T: Copy + Into<f64>,
{
    let width = out_row.len();
    let mut start = 0;
    while start + ROW_TILE <= width {
        let mut total = [0.0f64; ROW_TILE];
        for (&tap, &weight) in taps.iter().zip(kernel) {
            let at = base + tap * stride + start;
            let values = &src[at..at + ROW_TILE];
            for (slot, value) in total.iter_mut().zip(values) {
                *slot += weight * (*value).into();
            }
        }
        out_row[start..start + ROW_TILE].copy_from_slice(&total);
        start += ROW_TILE;
    }
    if start < width {
        let tail = &mut out_row[start..];
        let rest = width - start;
        tail.fill(0.0);
        for (&tap, &weight) in taps.iter().zip(kernel) {
            let at = base + tap * stride + start;
            for (slot, value) in tail.iter_mut().zip(&src[at..at + rest]) {
                *slot += weight * (*value).into();
            }
        }
    }
}

/// [`convolve_axis_packed`] for a pass with **nothing after it to accumulate
/// over**, where every tap of a row reads that same row, shifted.
///
/// That is the innermost axis of any array, and also either of the other two
/// when the axes after it are one voxel wide — which is not a curiosity, it is
/// what a one-voxel-deep volume is.
///
/// There is no trailing extent to accumulate over here — `inner` is one — so the
/// trick that pays for the other two axes has nothing to spread the boundary
/// fold over, and a row narrower than the kernel is *entirely* boundary. So the
/// edge is dealt with **once, ahead of the arithmetic**, by copying each row into
/// a buffer already extended by the kernel's reach at both ends: `padded[j]` is
/// the sample the tap at `j - radius` reads, whichever convention resolves it.
/// The output at `a` is then `sum over t of w[t] * padded[a + t]` with no
/// condition in it at all, which is the same shape of sum
/// [`accumulate_row`] already does — so it is that function, called with a stride
/// of one and the taps in their natural order.
///
/// Two things fall out. The fold is computed `extent + taps - 1` times **for the
/// whole axis** rather than once per (voxel, tap): the index table is built once
/// and every row reuses it. And the conversion into `f64` happens once per
/// padded sample rather than once per tap, which for a wide kernel is eighty
/// conversions saved for every one kept.
///
/// The extension costs a copy of about `extent + 2 * radius` values per row
/// against `extent * taps` multiply-adds, which at any kernel worth optimising is
/// a few percent. It is also the reason this form has no special case for an
/// axis narrower than the kernel: the table folds repeatedly if it has to, once,
/// and the arithmetic never learns that it did.
fn convolve_innermost_packed<T>(
    src: &[T],
    rows: usize,
    extent: usize,
    kernel: &[f64],
    boundary: Boundary,
    dst: &mut [f64],
) where
    T: Copy + Into<f64>,
{
    let radius = (kernel.len() / 2) as isize;
    let span = extent + kernel.len().saturating_sub(1);
    // The taps of the extended row are consecutive, by construction.
    let consecutive: Vec<usize> = (0..kernel.len()).collect();
    if span == extent {
        // A kernel of one tap reaches nowhere, so the row is already its own
        // extension and copying it would be the whole of the work. This is the
        // **axis a zero sigma does not blur**, and a plane-by-plane smoothing of
        // a volume is exactly one wide pass, one wide pass and this.
        for row in 0..rows {
            let base = row * extent;
            accumulate_row(
                src,
                base,
                1,
                &consecutive,
                kernel,
                &mut dst[base..base + extent],
            );
        }
        return;
    }
    // Which sample each position of the extended row reads. Built once for the
    // axis; this is the whole of the boundary convention's cost.
    let table: Vec<usize> = (0..span)
        .map(|at| boundary.index(at as isize - radius, extent))
        .collect();
    let mut padded = vec![0.0f64; span];
    for row in 0..rows {
        let base = row * extent;
        for (slot, &at) in padded.iter_mut().zip(&table) {
            *slot = src[base + at].into();
        }
        accumulate_row(
            &padded,
            0,
            1,
            &consecutive,
            kernel,
            &mut dst[base..base + extent],
        );
    }
}

/// Smooth `input` with a separable Gaussian, one kernel per axis, resolving the
/// array's edge by [`Boundary::Clamp`].
///
/// The passes run in axis order 0, 1, 2. That is a choice and it is fixed here
/// rather than left to the caller, because two callers that ordered them
/// differently would get different last bits from the same parameters.
pub fn gaussian_smooth_into<T>(
    input: ArrayView3<'_, T>,
    kernels: &[Vec<f64>; 3],
    out: ArrayViewMut3<'_, f64>,
) -> Result<()>
where
    T: Copy + Into<f64>,
{
    gaussian_smooth_into_with(input, kernels, Boundary::Clamp, out)
}

/// The same smoothing with the edge convention stated.
///
/// [`gaussian_smooth_into`] is this at [`Boundary::Clamp`], which is the
/// convention it had before there was a second one — the shorter name keeps the
/// default where every existing caller already is, and this one exists for the
/// caller who needs to say something else.
///
/// **The convention is applied on every pass and only at the array's edge**, so
/// the reach is exactly the reach the clamped form declares: the taps of the
/// voxel at `v` land on positions in `[v - r, v + r]` whichever mode resolves
/// them, because a reflection maps an offset that left the array back to a
/// position *nearer* the edge it left by, never further out. A boundary rule
/// changes which sample a tap reads, never how far the op reaches.
pub fn gaussian_smooth_into_with<T>(
    input: ArrayView3<'_, T>,
    kernels: &[Vec<f64>; 3],
    boundary: Boundary,
    mut out: ArrayViewMut3<'_, f64>,
) -> Result<()>
where
    T: Copy + Into<f64>,
{
    shapes_agree(input.shape(), out.shape(), "gaussian_smooth_into")?;
    let dim = (input.shape()[0], input.shape()[1], input.shape()[2]);
    if dim.0 == 0 || dim.1 == 0 || dim.2 == 0 {
        return Ok(());
    }
    let mut scratch = Array3::<f64>::zeros(dim);
    convolve_axis(input, 0, &kernels[0], boundary, scratch.view_mut());
    let mut second = Array3::<f64>::zeros(dim);
    convolve_axis(scratch.view(), 1, &kernels[1], boundary, second.view_mut());
    convolve_axis(second.view(), 2, &kernels[2], boundary, out.view_mut());
    Ok(())
}

/// [`gaussian_smooth_into_with`] computed only over `region` of `input`:
/// `out` (shaped like the region) gets exactly the bits the whole-array
/// smoothing has there.
///
/// Each pass computes no more than the passes after it read: the first (axis
/// 0) only the region's positions along axis 0, over the whole extent of the
/// other two axes; the second also narrows axis 1; the last writes the region.
/// The boundary is still resolved at the **array's** edge on every axis, so a
/// region that does not touch an edge sees the samples beyond it. For a cube
/// grown by the Gaussian's reach on every side this does about two thirds of
/// the work of smoothing the grown cube and cropping it.
pub fn gaussian_smooth_region_into<T>(
    input: ArrayView3<'_, T>,
    kernels: &[Vec<f64>; 3],
    boundary: Boundary,
    region: [[usize; 2]; 3],
    mut out: ArrayViewMut3<'_, f64>,
) -> Result<()>
where
    T: Copy + Into<f64>,
{
    let shape = [input.shape()[0], input.shape()[1], input.shape()[2]];
    if (0..3).any(|a| region[a][0] > region[a][1] || region[a][1] > shape[a]) {
        return Err(Error::InvalidArgument(format!(
            "gaussian_smooth_region_into: region {region:?} is not inside an array of {shape:?}"
        )));
    }
    let extent: [usize; 3] = std::array::from_fn(|a| region[a][1] - region[a][0]);
    shapes_agree(out.shape(), &extent, "gaussian_smooth_region_into")?;
    if extent.contains(&0) {
        return Ok(());
    }
    let owned;
    let source: &[T] = match input.as_slice() {
        Some(slice) => slice,
        None => {
            owned = input.as_standard_layout().into_owned();
            owned.as_slice().expect("standard layout")
        }
    };
    let first_shape = [extent[0], shape[1], shape[2]];
    let mut first = vec![0.0f64; first_shape.iter().product()];
    convolve_axis_range(
        source,
        shape,
        0,
        &kernels[0],
        boundary,
        region[0],
        &mut first,
    );
    let second_shape = [extent[0], extent[1], shape[2]];
    let mut second = vec![0.0f64; second_shape.iter().product()];
    convolve_axis_range(
        &first,
        first_shape,
        1,
        &kernels[1],
        boundary,
        region[1],
        &mut second,
    );
    match out.as_slice_mut() {
        Some(target) => convolve_axis_range(
            &second,
            second_shape,
            2,
            &kernels[2],
            boundary,
            region[2],
            target,
        ),
        None => {
            let mut target = vec![0.0f64; extent.iter().product()];
            convolve_axis_range(
                &second,
                second_shape,
                2,
                &kernels[2],
                boundary,
                region[2],
                &mut target,
            );
            out.assign(
                &ArrayView3::from_shape((extent[0], extent[1], extent[2]), &target)
                    .expect("region shape"),
            );
        }
    }
    Ok(())
}

/// [`convolve_axis_packed`] writing only the positions `range` along `axis`:
/// `dst` is `src`'s shape with that axis cut to the range. Each output voxel is
/// the same sum, in the same order, as the full pass gives it; the boundary is
/// resolved against the whole extent of `src`.
fn convolve_axis_range<T>(
    src: &[T],
    shape: [usize; 3],
    axis: usize,
    kernel: &[f64],
    boundary: Boundary,
    range: [usize; 2],
    dst: &mut [f64],
) where
    T: Copy + Into<f64>,
{
    let extent = shape[axis];
    let kept = range[1] - range[0];
    let inner: usize = shape[axis + 1..].iter().product();
    let outer: usize = shape[..axis].iter().product();
    let radius = (kernel.len() / 2) as isize;
    if inner == 1 {
        // The innermost form of `convolve_innermost_packed`: each row extended
        // once by the boundary, then accumulated with a stride of one.
        let span = extent + kernel.len().saturating_sub(1);
        let consecutive: Vec<usize> = (0..kernel.len()).collect();
        let table: Vec<usize> = (0..span)
            .map(|at| boundary.index(at as isize - radius, extent))
            .collect();
        let mut padded = vec![0.0f64; span];
        for row in 0..outer {
            for (slot, &at) in padded.iter_mut().zip(&table) {
                *slot = src[row * extent + at].into();
            }
            accumulate_row(
                &padded,
                range[0],
                1,
                &consecutive,
                kernel,
                &mut dst[row * kept..(row + 1) * kept],
            );
        }
        return;
    }
    let table: Vec<usize> = (range[0]..range[1])
        .flat_map(|position| {
            (0..kernel.len())
                .map(move |step| position as isize + step as isize - radius)
                .map(|at| boundary.index(at, extent))
        })
        .collect();
    for slab in 0..outer {
        let base = slab * extent * inner;
        let out_base = slab * kept * inner;
        for position in 0..kept {
            let taps = &table[position * kernel.len()..(position + 1) * kernel.len()];
            let out_row = &mut dst[out_base + position * inner..out_base + (position + 1) * inner];
            accumulate_row(src, base, inner, taps, kernel, out_row);
        }
    }
}

// ------------------------------------------------------------- Hessian --

/// The six distinct components of the Hessian at `at`, as
/// `[xx, yy, zz, xy, xz, yz]`.
///
/// Central differences in voxel units: `[1, -2, 1]` on a diagonal component and
/// the quarter four-corner difference off it. Sampling is clamped to `field`,
/// for the smoothing's reason and with the same consequence at a seam: right at
/// a real volume boundary, deliberately wrong short of a sufficient halo.
///
/// **This stencil takes no [`Boundary`], and does not need one.** It reaches
/// exactly one voxel per axis, and at that distance the two conventions are the
/// same function: `-1` resolves to `0` and `n` to `n - 1` under both. So a
/// caller who asks [`ScaleSpace`] for a different convention gets it applied to
/// the smoothing, which is the only step where the choice is observable, and the
/// filter stays one convention throughout rather than two. There is a test that
/// says so, so that a mode which *did* differ at one voxel could not be added
/// here without noticing this.
///
/// **The expression order is load-bearing.** `plus - 2 * mid + minus` is
/// evaluated left to right, so on a field that is constant it is
/// `(c - 2c) + c`, which is `+0.0` exactly in IEEE arithmetic rather than
/// approximately zero. The four-corner form is exactly zero for the same reason.
/// That is what lets [`RidgeFilterOp::constant_maps_to`] be declared at all —
/// see the note there, and the test that checks the bits rather than the theory.
pub fn hessian_at(field: ArrayView3<'_, f64>, at: [usize; 3]) -> [f64; 6] {
    let shape = [field.shape()[0], field.shape()[1], field.shape()[2]];
    let sample = |delta: [isize; 3]| -> f64 {
        let mut index = [0usize; 3];
        for axis in 0..3 {
            let last = shape[axis] as isize - 1;
            index[axis] = (at[axis] as isize + delta[axis]).clamp(0, last) as usize;
        }
        field[index]
    };
    let mid = sample([0, 0, 0]);

    let mut second = [0.0f64; 3];
    for axis in 0..3 {
        let mut plus = [0isize; 3];
        plus[axis] = 1;
        let mut minus = [0isize; 3];
        minus[axis] = -1;
        second[axis] = sample(plus) - 2.0 * mid + sample(minus);
    }

    let mut cross = [0.0f64; 3];
    for (slot, (a, b)) in [(0usize, 1usize), (0, 2), (1, 2)].into_iter().enumerate() {
        let corner = |sa: isize, sb: isize| {
            let mut delta = [0isize; 3];
            delta[a] = sa;
            delta[b] = sb;
            sample(delta)
        };
        cross[slot] = (corner(1, 1) - corner(1, -1) - corner(-1, 1) + corner(-1, -1)) * 0.25;
    }

    [
        second[0], second[1], second[2], cross[0], cross[1], cross[2],
    ]
}

// --------------------------------------------------------- eigenvalues --

/// The three eigenvalues of the symmetric 3x3 `[xx, yy, zz, xy, xz, yz]`, in
/// **descending algebraic order**.
///
/// Closed form, and no dependency: a symmetric 3x3 characteristic polynomial is
/// a cubic whose roots are all real, so the trigonometric solution applies and
/// there is nothing to iterate. Three things are done that the textbook form
/// does not do, and each answers a way it breaks:
///
/// * **The matrix is scaled by its largest magnitude entry first**, and the
///   eigenvalues scaled back at the end. Without it the sum of squares below
///   underflows for a Hessian around `1e-160` — squares of `1e-160` are
///   subnormal and squares of `1e-200` are zero — so `p` comes out zero, the
///   function takes its repeated-root exit and reports three equal eigenvalues
///   for a matrix that has none. A flat region of a smoothed volume produces
///   exactly such a Hessian. There is a test at `1e-200`.
/// * **`acos`'s argument is clamped to `[-1, 1]`.** It is `det(B) / 2` and is
///   *algebraically* in range, but a matrix with a repeated eigenvalue sits
///   exactly at an endpoint and rounding steps outside it — `acos(1 + 1e-16)` is
///   `NaN`, and a `NaN` here becomes a `NaN` voxel. There is a test on a rotated
///   repeated-eigenvalue matrix.
/// * **The middle eigenvalue is recovered from the trace** rather than evaluated
///   as a third cosine, so the three returned always sum to the trace of what was
///   handed in.
///
/// A non-finite component has no eigen-decomposition to report and yields
/// `[0, 0, 0]`, which the response above treats as "no structure". Propagating
/// the `NaN` instead would put it in the output volume, where it is neither a
/// diagnosis nor a value.
///
/// **What it does not fix, stated rather than discovered later.** At a *repeated*
/// eigenvalue the closed form keeps about half the mantissa — `acos` is
/// evaluated at an endpoint of its domain, where its derivative is unbounded, so
/// an error of one ulp in `det(B) / 2` becomes an error of `sqrt(eps)` in the
/// angle. Measured here: a matrix with the exact double root `2` is answered to
/// `1.5e-8`, while its simple root is exact to the last bits. That is inherent to
/// solving a cubic by its trigonometric form and is not something a scaling or a
/// clamp can recover; an iterative Jacobi rotation would, at several times the
/// cost. It is harmless for what this file does with the numbers — the response
/// above is a ratio of magnitudes fed through an exponential, and `1.5e-8` on an
/// eigenvalue is far below the difference between any two structures — but it is
/// the reason `symmetric_eigenvalues` should not be reached for where a
/// well-conditioned decomposition is what is wanted.
pub fn symmetric_eigenvalues(hessian: [f64; 6]) -> [f64; 3] {
    // Stated as an explicit predicate rather than left to the fold below:
    // `f64::max` *ignores* a `NaN` operand, so a fold would quietly report the
    // largest of the finite entries and carry the `NaN` into the arithmetic.
    if !hessian.iter().all(|value| value.is_finite()) {
        return [0.0, 0.0, 0.0];
    }
    let scale = hessian
        .iter()
        .fold(0.0f64, |widest, value| widest.max(value.abs()));
    if scale == 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let [xx, yy, zz, xy, xz, yz] = hessian.map(|value| value / scale);

    let third = (xx + yy + zz) / 3.0;
    let (dx, dy, dz) = (xx - third, yy - third, zz - third);
    let spread = (dx * dx + dy * dy + dz * dz + 2.0 * (xy * xy + xz * xz + yz * yz)) / 6.0;
    let p = spread.sqrt();
    if !(p > 0.0) {
        // A multiple of the identity: every eigenvalue is the mean of the
        // diagonal, and this is the exit that must not be reached by underflow,
        // which is what the scaling above is for.
        let repeated = third * scale;
        return [repeated, repeated, repeated];
    }

    // B = (A - third * I) / p, whose determinant halved is the cosine of three
    // times the angle the roots are spaced by.
    let (bx, by, bz) = (dx / p, dy / p, dz / p);
    let (bxy, bxz, byz) = (xy / p, xz / p, yz / p);
    let determinant =
        bx * (by * bz - byz * byz) - bxy * (bxy * bz - byz * bxz) + bxz * (bxy * byz - by * bxz);
    let phase = (determinant / 2.0).clamp(-1.0, 1.0).acos() / 3.0;

    let high = third + 2.0 * p * phase.cos();
    // `phase` lies in `[0, pi/3]`, so `phase + 2pi/3` lies in `[2pi/3, pi]` and
    // its cosine is the most negative of the three roots' — which is what makes
    // this the smallest without having to sort.
    let low = third + 2.0 * p * (phase + 2.0 * std::f64::consts::FRAC_PI_3).cos();
    let middle = 3.0 * third - high - low;
    [high * scale, middle * scale, low * scale]
}

// ------------------------------------------------------------ response --

/// Which side of its surroundings a structure is on.
///
/// A ridge in the intensity has two negative curvatures across it; a valley has
/// two positive ones. Which of the two a caller is looking for is the caller's
/// knowledge, so it is a parameter and not a convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Polarity {
    /// Structures **brighter** than what surrounds them.
    Ridge,
    /// Structures **darker** than what surrounds them.
    Valley,
}

/// How the three eigenvalues become one number.
///
/// Ordered by magnitude as `|e1| <= |e2| <= |e3|`, an elongated structure has
/// `|e1|` small — nothing curves along it — and `|e2| ~ |e3|` large. Three terms
/// separate that from everything else, and each has one parameter:
///
/// | term | large when | parameter |
/// |---|---|---|
/// | `1 - exp(-(\|e2\|/\|e3\|)^2 / 2a^2)` | the cross-section is round rather than flat, so a line and not a sheet | `line` |
/// | `exp(-(\|e1\|/sqrt(\|e2 e3\|))^2 / 2b^2)` | there is no curvature along the structure, so a line and not a blob | `blob` |
/// | `1 - exp(-\|e\|^2 / 2c^2)` | there is curvature at all, so structure and not background | `strength` |
///
/// The response is their product, and zero wherever the two large curvatures do
/// not both have [`Polarity`]'s sign.
///
/// **All three are parameters and none has a default here.** `strength` in
/// particular is in the units of the input's own second derivative, so a value
/// that suits one dataset is meaningless for another — baking one in would be
/// precisely the leak `README.md`'s rule 1 describes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RidgeResponse {
    line: f64,
    blob: f64,
    strength: f64,
    polarity: Polarity,
}

impl RidgeResponse {
    pub fn new(line: f64, blob: f64, strength: f64, polarity: Polarity) -> Result<Self> {
        for (what, value) in [("line", line), ("blob", blob), ("strength", strength)] {
            if !(value > 0.0) || !value.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "the {what} sensitivity divides an exponent and must be positive and \
                     finite; got {value}"
                )));
            }
        }
        Ok(Self {
            line,
            blob,
            strength,
            polarity,
        })
    }

    pub fn polarity(&self) -> Polarity {
        self.polarity
    }

    /// Fold eigenvalues in **descending algebraic order** — what
    /// [`symmetric_eigenvalues`] returns — into the response.
    ///
    /// Two exits before the arithmetic, and both are about division rather than
    /// about modelling:
    ///
    /// * the wrong polarity, which is the ordinary "not this kind of structure"
    ///   answer;
    /// * a largest magnitude of exactly zero, which is a Hessian of exactly zero
    ///   and would otherwise make the first ratio `0 / 0`. This is the exit a
    ///   constant block takes, and it returns `0.0` rather than a value that
    ///   merely rounds to it.
    pub fn evaluate(&self, eigenvalues: [f64; 3]) -> f64 {
        let mut ordered = eigenvalues;
        ordered.sort_by(|left, right| left.abs().total_cmp(&right.abs()));
        let [small, middle, large] = ordered;

        let wanted = match self.polarity {
            Polarity::Ridge => -1.0,
            Polarity::Valley => 1.0,
        };
        if middle * wanted < 0.0 || large * wanted < 0.0 {
            return 0.0;
        }
        let (small, middle, large) = (small.abs(), middle.abs(), large.abs());
        if large == 0.0 {
            return 0.0;
        }

        let flatness = middle / large;
        let product = middle * large;
        // `middle` is zero only if `small` is too, and then the flatness term
        // below is already zero — so the value chosen here cannot change the
        // answer, and zero is the one that cannot produce a `NaN`.
        let roundness = if product > 0.0 {
            small / product.sqrt()
        } else {
            0.0
        };
        let energy = small * small + middle * middle + large * large;

        let line = 1.0 - (-(flatness * flatness) / (2.0 * self.line * self.line)).exp();
        let blob = (-(roundness * roundness) / (2.0 * self.blob * self.blob)).exp();
        let present = 1.0 - (-energy / (2.0 * self.strength * self.strength)).exp();
        line * blob * present
    }
}

/// The **second** response, and a different question from the first rather than
/// a re-parameterisation of it.
///
/// Over the same three eigenvalues in the same descending algebraic order, and
/// with `high >= middle >= low`:
///
/// ```text
/// zero unless both middle and low have the polarity's sign
/// |low| * (middle / low)^cross * along^along_power
/// where along = 1 + high / |middle|            if high has the polarity's sign or is zero
///               1 - opposed * |high| / |middle| if it has the opposite sign, and zero if that is negative
/// ```
///
/// **No setting of [`RidgeResponse`]'s three sensitivities is this, and the
/// difference is structural rather than a matter of tuning.** Three ways:
///
/// * **The magnitude is carried, not saturated.** `|low|` appears as a factor,
///   so the response is in the units of the input's own second derivative and is
///   unbounded above. `RidgeResponse`'s corresponding term is
///   `1 - exp(-|e|^2 / 2c^2)`, which is bounded by one and saturates: past a few
///   `strength` it stops distinguishing a strong ridge from an overwhelming one.
///   Which is wanted depends on what reads the number — a comparison against a
///   fixed level wants the first, a product of shape terms wants the second.
/// * **The cross-section term is a power, not a Gaussian.** `(middle / low)` is
///   in `(0, 1]` and is raised to `cross`; `RidgeResponse` puts the same ratio
///   through `1 - exp(-r^2 / 2a^2)`. At `cross = 0` the term is exactly one and
///   the response stops distinguishing a line from a sheet at all, which is a
///   configuration the exponential form cannot reach for any positive `line`.
/// * **The along-axis term is signed and one-sided.** A curvature along the
///   structure that has the *same* sign as the two across it reduces the
///   response linearly towards zero; one of the opposite sign reduces it at
///   `opposed` times the rate and cuts it to zero outright once it dominates.
///   `RidgeResponse` folds the same eigenvalue through `|small| / sqrt(|middle
///   low|)` and an exponential, which is even in the sign it discards.
///
/// The three parameters
/// --------------------
/// | parameter | what it weights |
/// |---|---|
/// | `cross` | the exponent on the ratio of the two curvatures across the structure. `0` ignores the cross-section's shape, larger values punish a flat one harder |
/// | `along_power` | the exponent on the along-axis term |
/// | `opposed` | how hard a curvature of the *wrong* sign along the structure is punished, relative to one of the right sign |
///
/// None has a default here, for [`RidgeResponse`]'s reason: they trade against
/// each other and against the data, and a value baked in would be this crate
/// knowing something about a caller's images.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RatioResponse {
    cross: f64,
    along_power: f64,
    opposed: f64,
    polarity: Polarity,
}

impl RatioResponse {
    pub fn new(cross: f64, along_power: f64, opposed: f64, polarity: Polarity) -> Result<Self> {
        for (what, value) in [
            ("cross", cross),
            ("along_power", along_power),
            ("opposed", opposed),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(Error::InvalidArgument(format!(
                    "the {what} weight must be finite and not negative; got {value}. The two \
                     exponents are applied to bases in [0, 1], where a negative exponent sends \
                     a base of zero to an infinity; a negative {what} would make a flatter \
                     cross-section or a stronger opposing curvature respond *more*, which \
                     inverts what this response is."
                )));
            }
        }
        Ok(Self {
            cross,
            along_power,
            opposed,
            polarity,
        })
    }

    pub fn polarity(&self) -> Polarity {
        self.polarity
    }

    /// Fold eigenvalues in **descending algebraic order** — what
    /// [`symmetric_eigenvalues`] returns — into the response.
    ///
    /// [`Polarity::Valley`] is served by negating the triple, which reverses the
    /// order, and evaluating the ridge form on it. That is exact rather than
    /// approximate: negation of a finite `f64` is a sign-bit flip and every
    /// quantity below is a ratio or a magnitude of the negated values, so a
    /// valley of a volume answers bit-for-bit what a ridge of its negation
    /// does.
    ///
    /// **What the eigenvalues' own conditioning costs here**, since this reads
    /// them as ratios rather than through an exponential. `symmetric_
    /// eigenvalues` keeps only about `sqrt(eps)` at a repeated root — see its
    /// note, which measures it — and `middle / low` is exactly the ratio that is
    /// near one there. So the cross-section term is accurate to about `1e-8`
    /// precisely where it is closest to its maximum, and the response's
    /// derivative with respect to the shape is smallest there too, so the error
    /// moves the answer by less than that. The along-axis term divides by
    /// `|middle|`, the well-conditioned root of the pair unless all three
    /// coincide — a sphere, where the response is near zero for any parameters.
    /// Stated so that a caller reading `1e-8` differences between two runs knows
    /// where they came from.
    pub fn evaluate(&self, eigenvalues: [f64; 3]) -> f64 {
        let [high, middle, low] = match self.polarity {
            Polarity::Ridge => eigenvalues,
            Polarity::Valley => [-eigenvalues[2], -eigenvalues[1], -eigenvalues[0]],
        };
        // Both curvatures across the structure must be strictly negative. Not
        // `<= 0`: a zero `low` would make the ratio below `0 / 0`, and a
        // structure with no curvature across it is not this structure.
        if !(middle < 0.0 && low < 0.0) {
            return 0.0;
        }
        let cross = powf_exact(middle / low, self.cross);
        let along = if high <= 0.0 {
            // `high` is between `middle` and zero, so this is in `[0, 1]` and
            // is one exactly where there is no curvature along the structure.
            1.0 + high / middle.abs()
        } else {
            let opposed = self.opposed * high / middle.abs();
            // Stated as `!(x < 1)` rather than `x >= 1` so that a `NaN` — which
            // this cannot produce from finite eigenvalues, but a caller passing
            // eigenvalues from elsewhere could — takes the zero exit instead of
            // being carried into the product.
            if !(opposed < 1.0) {
                // The opposing curvature dominates. Returned here rather than
                // letting `(1 - opposed)` go negative and be raised to a
                // fractional power, which is a `NaN`.
                return 0.0;
            }
            1.0 - opposed
        };
        low.abs() * cross * powf_exact(along, self.along_power)
    }
}

/// `base.powf(exponent)`, with the two exponents this filter is nearly always
/// given taken out of the library call.
///
/// **Bit-identical, not approximately so, and that is what licenses it.**
/// IEEE-754 requires `pow(x, 1)` to be exactly `x` and `pow(x, 0)` to be exactly
/// `1` for every finite `x`, including the signed zeros and including a `NaN`
/// base for the second — so these two arms return what the call would have
/// returned, to the bit, rather than what it would have returned to a tolerance.
/// Every other exponent goes to the library untouched.
///
/// It is worth taking out because [`RatioResponse`] is evaluated **once per
/// voxel** and the ordinary parameterisation gives both exponents as one:
/// `powf` is a generic transcendental that cannot know that, and the branch
/// costs a comparison. Measured by the worker that found it at `2.7x` to `9.0x`
/// on this fold in isolation — **and that is the fold and not the filter**, of
/// whose per-voxel cost the eigenvalue solve is the larger part, so the figure
/// must not be read as a speed-up of `ops::ridge`.
#[inline]
fn powf_exact(base: f64, exponent: f64) -> f64 {
    if exponent == 1.0 {
        base
    } else if exponent == 0.0 {
        1.0
    } else {
        base.powf(exponent)
    }
}

/// The **third** response, and the one the other two refuse: it scores a
/// **sheet** (a plate, a membrane) rather than a line.
///
/// Ordered by magnitude as `|e1| <= |e2| <= |e3|`, a sheet curves strongly in
/// one direction only — across it — so `|e3|` is large and carries the
/// polarity's sign while `|e1|` and `|e2|` are both small. The measure is the
/// plate form of Descoteaux, Collins and Siddiqi (2005), built from three
/// terms with one parameter each, exactly as [`RidgeResponse`] is:
///
/// | term | large when | parameter |
/// |---|---|---|
/// | `exp(-(\|e2\|/\|e3\|)^2 / 2a^2)` | only one direction curves, so a sheet and not a line | `line` |
/// | `1 - exp(-(\|2\|e3\| - \|e2\| - \|e1\|\| / \|e3\|)^2 / 2b^2)` | the curvature is not shared by all three axes, so a sheet and not a blob | `blob` |
/// | `1 - exp(-\|e\|^2 / 2c^2)` | there is curvature at all, so structure and not background | `strength` |
///
/// The second ratio is near `2` for a sheet, near `1` for a line and near `0`
/// for a blob, which is why it separates a sheet from a blob and leaves the
/// line to the first term. The response is the product of the three, bounded
/// by one, and zero wherever `e3` does not have [`Polarity`]'s sign: negative
/// for a bright sheet ([`Polarity::Ridge`]), positive for a dark one
/// ([`Polarity::Valley`]) — the dark membranes of an electron micrograph are
/// the second.
///
/// No defaults, for [`RidgeResponse`]'s reason; `strength` is in the units of
/// the input's own (scale-normalised) second derivative.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlateResponse {
    line: f64,
    blob: f64,
    strength: f64,
    polarity: Polarity,
}

impl PlateResponse {
    pub fn new(line: f64, blob: f64, strength: f64, polarity: Polarity) -> Result<Self> {
        for (what, value) in [("line", line), ("blob", blob), ("strength", strength)] {
            if !(value > 0.0) || !value.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "the plate {what} sensitivity divides an exponent and must be positive \
                     and finite; got {value}"
                )));
            }
        }
        Ok(Self {
            line,
            blob,
            strength,
            polarity,
        })
    }

    pub fn polarity(&self) -> Polarity {
        self.polarity
    }

    /// Fold eigenvalues in **descending algebraic order** — what
    /// [`symmetric_eigenvalues`] returns — into the response.
    ///
    /// A largest magnitude of exactly zero returns `0.0` before any division,
    /// which is the exit a constant block takes.
    pub fn evaluate(&self, eigenvalues: [f64; 3]) -> f64 {
        let mut ordered = eigenvalues;
        ordered.sort_by(|left, right| left.abs().total_cmp(&right.abs()));
        let [small, middle, large] = ordered;
        let wanted = match self.polarity {
            Polarity::Ridge => -1.0,
            Polarity::Valley => 1.0,
        };
        if !(large * wanted > 0.0) {
            return 0.0;
        }
        let (small, middle, large) = (small.abs(), middle.abs(), large.abs());
        let flatness = middle / large;
        let spread = (2.0 * large - middle - small).abs() / large;
        let energy = small * small + middle * middle + large * large;

        let sheet = (-(flatness * flatness) / (2.0 * self.line * self.line)).exp();
        let blob = 1.0 - (-(spread * spread) / (2.0 * self.blob * self.blob)).exp();
        let present = 1.0 - (-energy / (2.0 * self.strength * self.strength)).exp();
        sheet * blob * present
    }
}

/// Which of the three responses a filter folds its eigenvalues with.
///
/// An enum rather than a trait object because there are three of them and all are
/// small `Copy` structs: the whole point of [`EigenResponse`] below is that the
/// kernel can be generic and pay nothing, and a `Box<dyn>` per voxel would undo
/// that.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Response {
    /// [`RidgeResponse`]: three saturating shape terms multiplied, bounded by
    /// one.
    Saturating(RidgeResponse),
    /// [`RatioResponse`]: the largest curvature's magnitude scaled by two
    /// powers, unbounded.
    Ratio(RatioResponse),
    /// [`PlateResponse`]: three saturating terms that score a **sheet** rather
    /// than a line, bounded by one.
    Plate(PlateResponse),
}

impl Response {
    pub fn polarity(&self) -> Polarity {
        match self {
            Response::Saturating(response) => response.polarity(),
            Response::Ratio(response) => response.polarity(),
            Response::Plate(response) => response.polarity(),
        }
    }
}

impl From<RidgeResponse> for Response {
    fn from(response: RidgeResponse) -> Self {
        Response::Saturating(response)
    }
}

impl From<RatioResponse> for Response {
    fn from(response: RatioResponse) -> Self {
        Response::Ratio(response)
    }
}

impl From<PlateResponse> for Response {
    fn from(response: PlateResponse) -> Self {
        Response::Plate(response)
    }
}

/// Anything that folds three eigenvalues into one number.
///
/// It exists so that [`ridge_response_into`] is generic over the fold rather
/// than naming one of them, which is what lets a second response be added
/// without touching the first.
///
/// Deliberately not a hook for arbitrary caller-supplied folds — it is a
/// vocabulary this file's two implementations share and the [`Response`] enum
/// closes over. A caller with a third fold may implement it and call the kernel;
/// what they cannot do is put it in a [`RidgeFilterOp`].
pub trait EigenResponse {
    /// The eigenvalues arrive in **descending algebraic order**, which is what
    /// [`symmetric_eigenvalues`] produces.
    fn evaluate(&self, eigenvalues: [f64; 3]) -> f64;
}

impl EigenResponse for RidgeResponse {
    fn evaluate(&self, eigenvalues: [f64; 3]) -> f64 {
        RidgeResponse::evaluate(self, eigenvalues)
    }
}

impl EigenResponse for RatioResponse {
    fn evaluate(&self, eigenvalues: [f64; 3]) -> f64 {
        RatioResponse::evaluate(self, eigenvalues)
    }
}

impl EigenResponse for PlateResponse {
    fn evaluate(&self, eigenvalues: [f64; 3]) -> f64 {
        PlateResponse::evaluate(self, eigenvalues)
    }
}

impl EigenResponse for Response {
    fn evaluate(&self, eigenvalues: [f64; 3]) -> f64 {
        match self {
            Response::Saturating(response) => response.evaluate(eigenvalues),
            Response::Ratio(response) => response.evaluate(eigenvalues),
            Response::Plate(response) => response.evaluate(eigenvalues),
        }
    }
}

// --------------------------------------------------------- scale space --

/// The scales the filter is evaluated at, and everything the smoothing and the
/// reach are derived from.
///
/// A scale is a **per-axis** sigma. Anisotropic voxels are the ordinary case and
/// a scalar sigma would quietly assume they are cubes; [`Self::isotropic`] is
/// the convenience for when they are.
#[derive(Debug, Clone, PartialEq)]
pub struct ScaleSpace {
    scales: Vec<[f64; 3]>,
    truncate: f64,
    gamma: f64,
    boundary: Boundary,
}

impl ScaleSpace {
    /// `truncate` is how many standard deviations the Gaussian is cut at, and
    /// `gamma` is the exponent that makes responses at different scales
    /// comparable. Both are parameters: the first trades reach against
    /// faithfulness and the second trades the filter's preference between narrow
    /// and wide structures, and neither has an answer that is right for every
    /// caller.
    pub fn new(scales: Vec<[f64; 3]>, truncate: f64, gamma: f64) -> Result<Self> {
        if scales.is_empty() {
            return Err(Error::InvalidArgument(
                "a scale space needs at least one scale; with none there is nothing to \
                 take a maximum over"
                    .to_string(),
            ));
        }
        for sigma in &scales {
            for axis in 0..3 {
                if !(sigma[axis] > 0.0) || !sigma[axis].is_finite() {
                    return Err(Error::InvalidArgument(format!(
                        "every axis of a scale must be a positive, finite number of voxels; \
                         got {sigma:?}. An axis of extent one is not an exception — smoothing \
                         it clamps to its single plane and costs nothing."
                    )));
                }
            }
        }
        if !(truncate > 0.0) || !truncate.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "a truncation must be a positive, finite multiple of the scale; got {truncate}"
            )));
        }
        if !gamma.is_finite() || gamma < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "a scale normalisation exponent must be finite and not negative; got {gamma}"
            )));
        }
        // The radius is `ceil(truncate * sigma)` cast to `usize`, and a cast in
        // Rust saturates rather than wrapping — so a sigma of `1e30` would give
        // a reach of `usize::MAX` and every arithmetic on it downstream would
        // overflow. The bound is generous rather than tuned: nothing that reads
        // a million voxels either side of the one it writes is a local op, and
        // saying so here is better than saying it as a panic in a cost model.
        for sigma in &scales {
            for axis in 0..3 {
                if truncate * sigma[axis] > 1e6 {
                    return Err(Error::InvalidArgument(format!(
                        "a scale of {sigma:?} truncated at {truncate} reaches more than a \
                         million voxels on axis {axis}. That is not a local operation, and a \
                         reach that large overflows every number derived from it."
                    )));
                }
            }
        }
        Ok(Self {
            scales,
            truncate,
            gamma,
            boundary: Boundary::default(),
        })
    }

    /// The convention the smoothing resolves the array's edge by.
    ///
    /// A builder rather than an argument to [`Self::new`], because it has a
    /// default that is right for almost everyone and adding it to the
    /// constructor would make every caller state it. It reaches the Gaussian and
    /// nothing else — see [`hessian_at`] for why the second difference needs no
    /// say in it — and for these symmetric kernels it changes no reach, which
    /// [`Self::reach`] is free to stay silent about for that reason (see
    /// [`Boundary::read_sides`] for the asymmetric case, where it does).
    pub fn with_boundary(mut self, boundary: Boundary) -> Self {
        self.boundary = boundary;
        self
    }

    pub fn boundary(&self) -> Boundary {
        self.boundary
    }

    /// The same sigma on every axis, one scale per entry.
    pub fn isotropic(sigmas: &[f64], truncate: f64, gamma: f64) -> Result<Self> {
        Self::new(
            sigmas.iter().map(|&sigma| [sigma; 3]).collect(),
            truncate,
            gamma,
        )
    }

    pub fn scales(&self) -> &[[f64; 3]] {
        &self.scales
    }

    pub fn truncate(&self) -> f64 {
        self.truncate
    }

    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    /// The Gaussian radius of scale `which` on `axis`.
    pub fn radius(&self, which: usize, axis: usize) -> usize {
        gaussian_radius(self.scales[which][axis], self.truncate)
    }

    /// **The reach, derived and not configured**: the widest Gaussian in the
    /// list, plus the one voxel the second-difference stencil adds on top of it.
    ///
    /// The maximum over scales rather than the sum, because the scales are
    /// alternatives folded by a maximum rather than stages applied in turn — the
    /// same distinction `Chain` draws between `Alternative` and `Sequence`,
    /// arising here inside one op.
    pub fn reach(&self, axis: usize) -> usize {
        (0..self.scales.len())
            .map(|which| self.radius(which, axis) + 1)
            .max()
            .unwrap_or(0)
    }

    /// The three separable kernels of scale `which`.
    pub fn kernels(&self, which: usize) -> Result<[Vec<f64>; 3]> {
        let sigma = self.scales[which];
        Ok([
            gaussian_weights(sigma[0], self.truncate)?,
            gaussian_weights(sigma[1], self.truncate)?,
            gaussian_weights(sigma[2], self.truncate)?,
        ])
    }

    /// The factor each Hessian component of scale `which` is multiplied by, as
    /// one `sigma_a^gamma` per axis — a component differentiated twice along `a`
    /// is scaled by the square of it, a cross component by the product of the
    /// two axes it differentiates along.
    ///
    /// A per-axis form rather than a single `sigma^(2 gamma)` because the scales
    /// here are per-axis; collapsing them to one number would have to pick a mean
    /// and would normalise an anisotropic scale wrongly on both of its axes.
    pub fn normalisation(&self, which: usize) -> [f64; 3] {
        let sigma = self.scales[which];
        [
            sigma[0].powf(self.gamma),
            sigma[1].powf(self.gamma),
            sigma[2].powf(self.gamma),
        ]
    }
}

/// Multiply a Hessian by a per-axis normalisation.
fn normalise(hessian: [f64; 6], factor: [f64; 3]) -> [f64; 6] {
    [
        hessian[0] * factor[0] * factor[0],
        hessian[1] * factor[1] * factor[1],
        hessian[2] * factor[2] * factor[2],
        hessian[3] * factor[0] * factor[1],
        hessian[4] * factor[0] * factor[2],
        hessian[5] * factor[1] * factor[2],
    ]
}

// -------------------------------------------------------------- kernel --

/// The whole filter: the largest response over the scales, and optionally which
/// scale gave it.
///
/// Generic over the element type as far as the algorithm allows. Everything past
/// the first convolution is `f64` and has to be — a second difference of a
/// smoothed field is signed and fractional whatever the input was, which is the
/// same reason `local.rs` states for its own accumulator.
///
/// `chosen`, where given, receives the **index** into the scale list rather than
/// a sigma: a scale here is three numbers, and an index is the one answer that
/// does not have to choose which of them to report.
///
/// Ties go to the earlier scale, by comparing strictly. That is a decision and
/// not an accident: it makes the answer a function of the parameters rather than
/// of the iteration order.
pub fn ridge_response_into<T, R>(
    input: ArrayView3<'_, T>,
    scales: &ScaleSpace,
    response: &R,
    mut out: ArrayViewMut3<'_, f64>,
    mut chosen: Option<ArrayViewMut3<'_, f64>>,
) -> Result<()>
where
    T: Copy + Into<f64>,
    R: EigenResponse + ?Sized,
{
    shapes_agree(input.shape(), out.shape(), "ridge_response_into")?;
    if let Some(chosen) = chosen.as_ref() {
        shapes_agree(
            input.shape(),
            chosen.shape(),
            "ridge_response_into (scale map)",
        )?;
    }
    let dim = (input.shape()[0], input.shape()[1], input.shape()[2]);
    if dim.0 == 0 || dim.1 == 0 || dim.2 == 0 {
        return Ok(());
    }

    let mut smoothed = Array3::<f64>::zeros(dim);
    for which in 0..scales.scales().len() {
        let kernels = scales.kernels(which)?;
        gaussian_smooth_into_with(input, &kernels, scales.boundary(), smoothed.view_mut())?;
        let factor = scales.normalisation(which);
        for i in 0..dim.0 {
            for j in 0..dim.1 {
                for k in 0..dim.2 {
                    let hessian = normalise(hessian_at(smoothed.view(), [i, j, k]), factor);
                    let value = response.evaluate(symmetric_eigenvalues(hessian));
                    if which == 0 || value > out[[i, j, k]] {
                        out[[i, j, k]] = value;
                        if let Some(chosen) = chosen.as_mut() {
                            chosen[[i, j, k]] = which as f64;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

// --------------------------------------------- the eigenvalues, unfolded --

/// **One eigenvalue of the Hessian at one scale**, emitted as a number rather
/// than folded into a response.
///
/// [`RidgeFilterOp`] answers "how ridge-like is this voxel", which is three
/// eigenvalues put through an [`EigenResponse`] and reduced to one. A pixel
/// classifier wants the opposite: the three numbers themselves, as three
/// separate features, so that a forest can learn its own fold from labelled
/// data instead of being handed one. Labkit's stack lists exactly that — "Hessian
/// eigenvalues, 3 outputs per scale" — and `docs/design/pixel-classification.md`
/// counts on it.
///
/// **Not a new [`Response`], which is where it might have gone.** A response is
/// by construction a fold of all three into one, and `Response` is a closed enum
/// so that the set of folds is a vocabulary rather than a hook. Selecting one of
/// three is not a fold, and pretending it was would have made every existing
/// response's documentation — which is written about *shape* — describe
/// something that no longer has one.
///
/// One scale, not a [`ScaleSpace`]: the argmax over scales is the thing a
/// response needs and a feature is per scale by definition. A caller who wants
/// three scales builds three ops, and the planner sees three arms it can
/// schedule rather than one it cannot.
pub struct HessianEigenvalueOp {
    name: &'static str,
    sigma: [f64; 3],
    truncate: f64,
    boundary: Boundary,
    which: Eigenvalue,
    cost: f64,
}

impl HessianEigenvalueOp {
    pub fn new(
        name: &'static str,
        sigma: [f64; 3],
        truncate: f64,
        which: Eigenvalue,
    ) -> Result<Self> {
        // **Validated against `gaussian_weights` and deliberately not against
        // `ScaleSpace`.** A scale space refuses a zero on any axis, and its
        // message says why: it is a list of alternatives folded by a maximum,
        // and an axis nobody smooths is one the maximum cannot be taken over
        // meaningfully. That reasoning does not reach a single-scale feature. A
        // zero here is how a caller says *this axis is not blurred*, which is
        // exactly Labkit's plane-wise mode — `gaussian_weights` accepts it,
        // documents it, and returns the one-tap identity — and refusing it here
        // would have made `ops::features::Geometry::PlaneWise` unbuildable for
        // this one family out of eight.
        for axis in 0..3 {
            let _ = gaussian_weights(sigma[axis], truncate)?;
        }
        if !truncate.is_finite() || truncate <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "a truncation must be a positive, finite multiple of the scale; got {truncate}"
            )));
        }
        Ok(Self {
            name,
            sigma,
            truncate,
            boundary: Boundary::Clamp,
            which,
            cost: SMOOTH_COST_PER_TAP
                * (0..3)
                    .map(|axis| 2 * gaussian_radius(sigma[axis], truncate) + 1)
                    .sum::<usize>() as f64
                + DECOMPOSITION_COST,
        })
    }

    pub fn which(&self) -> Eigenvalue {
        self.which
    }

    pub fn sigma(&self) -> [f64; 3] {
        self.sigma
    }

    pub fn with_boundary(mut self, boundary: Boundary) -> Self {
        self.boundary = boundary;
        self
    }

    pub fn with_cost(mut self, cost: f64) -> Self {
        self.cost = cost;
        self
    }

    /// `radius(sigma) + 1`: the smoothing, and the one voxel the second-difference
    /// stencil adds. The same rule [`ScaleSpace::reach`] states, at one scale.
    pub fn reach_on(&self, axis: usize) -> usize {
        gaussian_radius(self.sigma[axis], self.truncate) + 1
    }

    fn eigenvalue_into<T>(
        &self,
        input: ArrayView3<'_, T>,
        mut out: ArrayViewMut3<'_, f64>,
    ) -> Result<()>
    where
        T: Copy + Into<f64>,
    {
        let dim = (input.shape()[0], input.shape()[1], input.shape()[2]);
        let mut smoothed = Array3::<f64>::zeros(dim);
        let kernels = [
            gaussian_weights(self.sigma[0], self.truncate)?,
            gaussian_weights(self.sigma[1], self.truncate)?,
            gaussian_weights(self.sigma[2], self.truncate)?,
        ];
        gaussian_smooth_into_with(input, &kernels, self.boundary, smoothed.view_mut())?;
        let index = self.which.index();
        for i in 0..dim.0 {
            for j in 0..dim.1 {
                for k in 0..dim.2 {
                    let hessian = hessian_at(smoothed.view(), [i, j, k]);
                    out[[i, j, k]] = symmetric_eigenvalues(hessian)[index];
                }
            }
        }
        Ok(())
    }
}

impl BlockOp for HessianEigenvalueOp {
    fn slicing(&self) -> Slicing {
        Slicing::Stencil
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, axis: usize, _volume_len: usize) -> usize {
        self.reach_on(axis)
    }

    fn reach_spec(&self, _volume: [usize; 3]) -> Reach {
        Reach::symmetric([self.reach_on(0), self.reach_on(1), self.reach_on(2)])
    }

    fn accepts(&self, dtype: Dtype) -> bool {
        dtype != Dtype::F16
    }

    fn produces(&self, _input: Dtype) -> Dtype {
        Dtype::F64
    }

    fn apply(&self, input: &Voxels, out: &mut Voxels, _at: &Anchor) -> Result<()> {
        let out = out.view_mut::<f64>()?;
        dispatch_f64_input!(
            input,
            Error::InvalidArgument(format!(
                "{}: no buffer holds half-precision; `accepts` refuses it before a run starts",
                self.name
            )),
            |view| { self.eigenvalue_into(view, out) }
        )
    }

    /// A constant field has a zero Hessian, so every eigenvalue of it is zero —
    /// and a clamped neighbour of a constant is the same constant, so the edge
    /// is no exception. Note this is a stronger claim than [`RidgeFilterOp`]'s
    /// only because that one has a response in the way; the underlying fact is
    /// the same one.
    fn constant_maps_to(&self, _value: f64) -> Option<f64> {
        Some(0.0)
    }

    fn cost_per_voxel(&self) -> f64 {
        self.cost
    }
}

// --------------------------------------------------------------- shell --

/// A multi-scale Hessian ridge filter as a [`BlockOp`].
pub struct RidgeFilterOp {
    name: &'static str,
    scales: ScaleSpace,
    response: Response,
    scale_map: Option<&'static str>,
    cost: f64,
}

impl RidgeFilterOp {
    /// `response` is any of the three folds — see [`Response`] — and is taken
    /// as `impl Into<Response>`, so either may be handed over directly.
    pub fn new(name: &'static str, scales: ScaleSpace, response: impl Into<Response>) -> Self {
        let cost = cost_for(&scales);
        Self {
            name,
            scales,
            response: response.into(),
            scale_map: None,
            cost,
        }
    }

    /// Also write, as a side output named `{name}.{suffix}`, the index of the
    /// scale whose response won at each voxel.
    ///
    /// **This doubles the op's compute for a block**, and the reason is
    /// structural: `apply_side` is handed the operands — the input, the images
    /// read beside it and the primary result — and the argmax is carried by none
    /// of them, so the multi-scale pass runs again to recover it. The winning
    /// scale is made and discarded inside `apply` rather than stored anywhere.
    /// That is why the map is opt-in — a caller who does not ask pays nothing.
    pub fn with_scale_map(mut self, suffix: &'static str) -> Self {
        self.scale_map = Some(suffix);
        self
    }

    pub fn scales(&self) -> &ScaleSpace {
        &self.scales
    }

    pub fn response(&self) -> &Response {
        &self.response
    }

    pub fn with_cost(mut self, cost: f64) -> Self {
        self.cost = cost;
        self
    }

    /// The dispatch from the tagged buffer to the generic kernel.
    ///
    /// Three groups, and the middle one is the interesting one. The types with a
    /// lossless `Into<f64>` reach the kernel with **no copy**, which is the whole
    /// point of the kernel stating a standard-library bound. `bool`, `u64` and
    /// `i64` have no such conversion — `bool` has none at all and the two wide
    /// integers have none that is lossless — so the shell widens them through
    /// `Voxels::widened`, which is a copy it is *choosing* rather than a
    /// conversion the kernel would have to invent. `f16` is refused before a run
    /// starts, by `accepts`, because no buffer holds one.
    fn evaluate(
        &self,
        input: &Voxels,
        out: ArrayViewMut3<'_, f64>,
        chosen: Option<ArrayViewMut3<'_, f64>>,
    ) -> Result<()> {
        dispatch_f64_input!(
            input,
            Error::InvalidArgument(format!(
                "{}: no buffer holds half-precision; `accepts` refuses it before a run starts",
                self.name
            )),
            |view| { ridge_response_into(view, &self.scales, &self.response, out, chosen) }
        )
    }
}

impl BlockOp for RidgeFilterOp {
    fn name(&self) -> &'static str {
        self.name
    }

    /// The widest Gaussian radius in the scale list, plus the derivative
    /// stencil's one voxel.
    fn reach(&self, axis: usize, _volume_len: usize) -> usize {
        self.scales.reach(axis)
    }

    /// Every element type a buffer holds. The filter reads and accumulates; what
    /// it accumulates into is its own business and is always `f64`.
    fn accepts(&self, dtype: Dtype) -> bool {
        dtype != Dtype::F16
    }

    /// `f64` whatever came in. The response is a product of exponentials of
    /// ratios of second derivatives, which is fractional and signed-in-the-middle
    /// even for a `u8` volume; narrowing it back would be the shell inventing a
    /// quantisation the caller did not ask for.
    fn produces(&self, _input: Dtype) -> Dtype {
        Dtype::F64
    }

    fn apply(&self, input: &Voxels, out: &mut Voxels, _at: &Anchor) -> Result<()> {
        self.evaluate(input, out.view_mut::<f64>()?, None)
    }

    /// **Exactly zero, for every constant** — and that is a stronger claim than
    /// the local mean can make, so it is worth saying why it holds here.
    ///
    /// The mean withholds its mapping because `(v + ... + v) / m` is not `v` in
    /// binary floating point. This op never needs that step to be exact. The
    /// smoothing of a constant field produces the *same* value at every voxel —
    /// whatever that value is, and it is not exactly `v` — because every voxel
    /// sums the same taps in the same order, clamping included. The second
    /// difference of a field that is bit-for-bit constant is `(c - 2c) + c`,
    /// which IEEE arithmetic makes exactly `+0.0`; the four-corner difference is
    /// exactly `+0.0` for the same reason. A Hessian of exactly zero has a
    /// largest magnitude of exactly zero, which is the exit
    /// [`RidgeResponse::evaluate`] takes before it divides, and it returns
    /// `0.0`. The maximum over scales of zeroes is zero.
    ///
    /// So the rounding happens *before* a cancellation that is exact regardless
    /// of what it cancels; `a_constant_block_is_exactly_zero_and_not_nearly_zero`
    /// checks the bits over a range of constants.
    ///
    /// **The last step is asked rather than assumed.** What is exactly true is
    /// that the eigenvalues are `[0, 0, 0]`; what that *becomes* is the
    /// response's business, so the declaration evaluates the response on that
    /// triple instead of writing its answer down. All three folds return zero
    /// there — the saturating and plate folds take their "largest magnitude is
    /// zero" exit, the ratio fold its "no curvature across the structure" exit —
    /// so the number is unchanged, but a fold that did something else would be
    /// declared correctly rather than wrongly.
    fn constant_maps_to(&self, _value: f64) -> Option<f64> {
        Some(self.response.evaluate([0.0, 0.0, 0.0]))
    }

    fn side_outputs(&self, volume: [usize; 3]) -> Vec<Output> {
        match self.scale_map {
            None => Vec::new(),
            // `U32` rather than `F64`: the values are scale indices, which are
            // small non-negative integers exactly representable in either, and
            // an image's worth of `f64` for a number below the scale count is
            // eight times the bytes for nothing. A side output carrying its own
            // dtype is what makes that a declaration rather than a cast.
            Some(suffix) => vec![Output::new(
                format!("{}.{suffix}", self.name),
                Dtype::U32,
                &volume,
            )],
        }
    }

    fn apply_side(
        &self,
        input: &Voxels,
        _sources: SourceInputs<'_>,
        _primary: &Voxels,
        block: &SideBlock<'_>,
    ) -> Result<Vec<ArrayD<f64>>> {
        if self.scale_map.is_none() {
            return Ok(Vec::new());
        }
        let shape = input.shape();
        let dim = (shape[0], shape[1], shape[2]);
        // The second pass. See `with_scale_map` for why there is one.
        let mut response = Array3::<f64>::zeros(dim);
        let mut chosen = Array3::<f64>::zeros(dim);
        self.evaluate(input, response.view_mut(), Some(chosen.view_mut()))?;

        // The trustworthy sub-box of the buffer: a side output is written once
        // per output voxel and the halo is read, not written.
        let mut trusted = chosen.view();
        for (axis, (&start, &len)) in block
            .within
            .start
            .iter()
            .zip(block.within.shape.iter())
            .enumerate()
        {
            trusted.slice_axis_inplace(Axis(axis), Slice::from(start..start + len));
        }
        Ok(vec![trusted.to_owned().into_dyn()])
    }

    fn cost_per_voxel(&self) -> f64 {
        self.cost
    }
}

// ---------------------------------------------------------------- cost --

/// Measured; see [`cost_report`].
///
/// Two terms per scale, summed over the scales, because that is the shape of the
/// work: a separable smoothing costs one multiply-add per tap and there are
/// `2r + 1` taps on each of three axes, while the Hessian, the eigenvalues and
/// the response are a fixed slab per voxel that no filter width changes. A
/// single number would be right for one scale list only.
pub(super) fn cost_for(scales: &ScaleSpace) -> f64 {
    (0..scales.scales().len())
        .map(|which| {
            let taps: usize = (0..3).map(|axis| 2 * scales.radius(which, axis) + 1).sum();
            SMOOTH_COST_PER_TAP * taps as f64 + DECOMPOSITION_COST
        })
        .sum()
}

/// Measured; see [`cost_report`]. One tap of one separable pass, relative to a
/// voxelwise map.
///
/// **It was `0.79`, and that was wrong by a factor of eleven.** The re-measured
/// figure comes from [`smoothing_report`], which times the same separable pass on
/// its own: `0.407 ns/tap`, against a voxelwise map at `1.19 ns`. At the widest
/// scale in this file's own table the old constant charged a ridge filter more
/// for its taps than for its eigen-decomposition, which the measurement says is
/// 2.4% of the work.
pub(super) const SMOOTH_COST_PER_TAP: f64 = 0.0718;

/// Measured; see [`cost_report`]. The Hessian, the eigenvalues and the response
/// at one voxel at one scale, relative to a voxelwise map. Large, and that is
/// the figure that matters most: a planner pricing this as a neighbourhood
/// filter would be out by more than an order of magnitude, because the work per
/// voxel is a cubic root-finder rather than a window.
///
/// # It was `41.2`, and the re-fit is a correction of *shape* rather than scale
///
/// The old pair said the taps were 29% of a `sigma = 1` filter's cost. The
/// measurement says **2.4%**: at 21 taps the smoothing is `8.00 ns` of the
/// filter's `327.13`. So this constant was under-stating the decomposition and
/// [`SMOOTH_COST_PER_TAP`] was over-stating the smoothing, and the two errors
/// cancelled at one scale and diverged everywhere else — a `sigma = 4` filter
/// was priced 39% high, a three-scale space 22%.
///
/// **The total was preserved and only the split moved.** The re-fit is anchored
/// so that `sigmas [1.0]` still prices at `57.79`, which is what it always
/// priced at. That is deliberate: this module's constants are relative to a
/// voxelwise map that has since become six times faster, so re-fitting the
/// *scale* here would put `ops::ridge` in different units from
/// `ops::morphology`, `ops::rank` and `ops::local`, and `super::COST_MEASUREMENT`
/// is explicit that a systematic factor is absorbed by
/// [`crate::statistics::calibrate`] while a relative one between families is not.
/// The shape is the part no calibration can repair, and it is the part that was
/// wrong.
///
/// # It agrees with `ops::structure_tensor`, which is the corroboration
///
/// That module fitted its own per-voxel slab, from a different instrument on a
/// different day, and got `54.72` where this is `56.28` — 3% apart for what is
/// the same [`symmetric_eigenvalues`] over the same six numbers. While this
/// constant was `41.2` the two disagreed by 37%, and
/// `ops::structure_tensor` had to carry a per-tap constant of its own with a
/// note explaining that it could not use this one. It uses this one now.
pub(super) const DECOMPOSITION_COST: f64 = 56.28;

/// The measurement the two constants above came from, kept as text so that a
/// re-run somewhere else can be compared against it rather than merely replacing
/// it. `--release`, one thread, 48 x 32 x 32, best of 3, on the machine this
/// crate was developed on; the unit is the voxelwise map at 6.05 ns/voxel.
///
/// ```text
/// case                                       ns/voxel     taps   relative
/// voxelwise map (the unit)                       6.05        0       1.00
/// ridge, sigmas [1.0], truncate 3              334.06       21      55.21
/// ridge, sigmas [2.0], truncate 3              391.95       39      64.78
/// ridge, sigmas [4.0], truncate 3              577.82       75      95.50
/// ridge, sigmas [1.0, 2.0], truncate 3         776.15       60     128.28
/// ridge, sigmas [1.0, 2.0, 4.0], truncate 3   1432.04      135     236.69
/// ```
///
/// **That table is the old one, and its constants were right for the code it was
/// taken on.** Its slope is `0.761` per tap against the `0.79` stored, which is
/// as good a fit as the instrument supports. Re-taken on 2026-09-01, on the same
/// fixture:
///
/// ```text
/// case                                       ns/voxel     taps   measured     stored
/// voxelwise map (the unit)                       1.19        0       1.00       1.00
/// ridge, sigmas [1.0], truncate 3              327.13       21     273.92      57.79
/// ridge, sigmas [2.0], truncate 3              337.54       39     282.64      72.01
/// ridge, sigmas [4.0], truncate 3              316.81       75     265.28     100.45
/// ridge, sigmas [1.0, 2.0], truncate 3         629.26       60     526.90     129.80
/// ridge, sigmas [1.0, 2.0, 4.0], truncate 3    931.26      135     779.78     230.25
/// ```
///
/// **The tap term has gone flat**, and a least squares fit over those five rows
/// returns a *negative* per-tap coefficient — which is not a measurement of
/// anything except that the term is now below the noise. One scale costs about
/// the same at 21 taps as at 75.
///
/// # What changed was the code, not the machine
///
/// [`convolve_axis`] gained a packed walk, and [`smoothing_report`] measures what
/// it bought: **12 to 25 times**, on every row of that table. So the smoothing
/// stopped being a third of a ridge filter's cost and became 2.4% of it, and the
/// constants below were never re-fitted after it. The old per-tap of `0.761` and
/// the new `0.0718` are 10.6x apart, which is that speed-up seen from the other
/// side.
///
/// # How the re-fit was anchored
///
/// The per-tap figure is taken from [`smoothing_report`], which times the
/// separable pass on its own — `0.407 ns/tap` — because the ridge rows above
/// cannot separate a term worth 2.4% of themselves from their own noise. The
/// slab is then the residual, and the pair is scaled so that `sigmas [1.0]`
/// still prices at `57.79`, which is what it priced at before. See
/// [`DECOMPOSITION_COST`] for why only the shape was allowed to move.
///
/// The two constants are the least-squares fit of `relative = tap * taps +
/// decomposition * scales` over all five rows — two predictors and no intercept,
/// because the model *is* the shape of the work. It reproduces the five rows to
/// within 11% at worst and 2% at the multi-scale end, which is where the
/// planner's decisions are made. `docs/design/BLOCK_OPS.md` §"Simulating
/// strategies" is the standard being met: trust "A beats B", distrust "A takes
/// 40 minutes".
pub const COST_MEASUREMENT: &str = "ops::ridge::cost_report";

/// Retake the measurement the two constants above were read off.
///
/// Same method as `super::cost`: through `BlockOp::apply`, which is the entry
/// point the executor uses; the **best** of several repetitions, because
/// contention on a shared machine is one-sided and a mean over such samples is
/// worthless; expressed relative to the voxelwise map, which is this module's
/// unit of work.
///
/// The table has one row per configuration and prints the tap count, so the two
/// constants can be read off as a straight line: the slope between two rows of
/// different radius is the per-tap cost, and the intercept is the per-voxel
/// decomposition.
pub fn cost_report(shape: [usize; 3], repetitions: usize) -> String {
    let anchor = Anchor::whole(shape);
    let input = super::cost::ramp(shape);

    let response = RidgeResponse::new(0.5, 0.5, 30.0, Polarity::Ridge).unwrap();
    let mut cases: Vec<(String, Box<dyn BlockOp>, f64)> = vec![(
        "voxelwise map (the unit)".to_string(),
        Box::new(super::voxelwise::VoxelwiseMapOp::threshold(
            "map", 500.0, 1.0, 0.0,
        )),
        0.0,
    )];
    for sigmas in [
        vec![1.0f64],
        vec![2.0],
        vec![4.0],
        vec![1.0, 2.0],
        vec![1.0, 2.0, 4.0],
    ] {
        let scales = ScaleSpace::isotropic(&sigmas, 3.0, 1.0).unwrap();
        let taps: f64 = (0..scales.scales().len())
            .map(|which| {
                (0..3)
                    .map(|axis| 2 * scales.radius(which, axis) + 1)
                    .sum::<usize>() as f64
            })
            .sum();
        cases.push((
            format!("ridge, sigmas {sigmas:?}, truncate 3"),
            Box::new(RidgeFilterOp::new("ridge", scales, response)),
            taps,
        ));
    }

    let mut rows = Vec::new();
    for (name, op, taps) in cases {
        rows.push((
            name,
            super::cost::measure_block_op(&*op, &input, &anchor, shape, repetitions),
            taps,
            op.cost_per_voxel(),
        ));
    }

    let unit = rows.first().map(|(_, nanos, _, _)| *nanos).unwrap_or(1.0);
    let mut out = format!(
        "ridge cost, {}x{}x{}, best of {repetitions}\n{:<40} {:>10} {:>8} {:>10} {:>10}\n",
        shape[0], shape[1], shape[2], "case", "ns/voxel", "taps", "measured", "stored"
    );
    for (name, nanos, taps, stored) in &rows {
        out.push_str(&format!(
            "{name:<40} {nanos:>10.2} {taps:>8.0} {:>10.2} {stored:>10.2}\n",
            nanos / unit
        ));
    }
    out
}

/// What the walk in [`convolve_axis_packed`] is worth, as a number rather than a
/// claim.
///
/// `--release`, one thread, 64 x 64 x 64, best of several repetitions, on the
/// machine this crate was developed on. Rebuild it with [`smoothing_report`];
/// the columns are the two walks that [`convolve_axis`] chooses between, so the
/// row is a before and an after of the same arithmetic on the same data.
///
/// ```text
/// smoothing walk, 64x64x64, best of 5
/// case                            taps  strided/vx   packed/vx    speed-up
/// sigma 1, flat, Clamp              19       56.45        6.81        8.28
/// sigma 1, flat, Reflect            19      113.52        6.79       16.73
/// sigma 2, flat, Clamp              35      103.03       13.70        7.52
/// sigma 2, flat, Reflect            35      212.04       12.00       17.67
/// sigma 4, flat, Clamp              67      186.74       22.81        8.19
/// sigma 4, flat, Reflect            67      410.34       22.91       17.91
/// sigma 10, flat, Clamp            163      470.59       59.16        7.95
/// sigma 10, flat, Reflect          163     1112.24       62.42       17.82
/// sigma 4, isotropic, Reflect       99      602.69       32.28       18.67
/// sigma 10, isotropic, Reflect     243     1669.63       85.94       19.43
/// ```
///
/// Two things in it are worth reading rather than skimming. **The `Reflect` rows
/// used to cost about 2.4x the `Clamp` ones and now cost about 1.1x**: the fold
/// is an integer division and it was the single largest term in the old walk, so
/// moving it out of the inner loop is most of the difference between the two
/// columns and nearly all of the difference between the two conventions. And the
/// **`flat` rows are the shipped shape** — a wide blur on two axes and the
/// one-tap kernel on the third — where at the widest radius the walk is 17x
/// faster for the same bits.
///
/// The figures are per voxel of the array handed to one call and say nothing
/// about how many times a decomposed run hands over the same voxel. A block
/// whose halo is wide relative to its core is smoothed at every block that
/// reaches it, and that multiplier belongs to the decomposition rather than to
/// this walk: it is set by the block size against the reach, and it is unchanged
/// by anything here.
pub const SMOOTHING_MEASUREMENT: &str = "ops::ridge::smoothing_report";

/// Retake the measurement in [`SMOOTHING_MEASUREMENT`].
///
/// Times the two walks [`convolve_axis`] dispatches between, over the same
/// input, at each of several kernel widths and under both edge conventions. The
/// **best** of `repetitions`, for [`cost_report`]'s reason.
///
/// `flat` is a wide kernel on two axes and the one-tap kernel on the third,
/// which is a plane-by-plane blur and the shape the widest caller uses;
/// `isotropic` is the same sigma on all three, which is what a scale space asks
/// for. Both are reported because the two exercise different halves of the
/// packed walk — a pass along the innermost axis has no trailing extent to
/// accumulate over and takes its own form.
pub fn smoothing_report(shape: [usize; 3], repetitions: usize) -> String {
    use std::time::Instant;

    let dim = (shape[0], shape[1], shape[2]);
    let voxels = (shape[0] * shape[1] * shape[2]) as f64;
    let mut input = Array3::<f64>::zeros(dim);
    for (flat, value) in input.iter_mut().enumerate() {
        *value = ((flat * 7919) % 1013) as f64;
    }

    let mut cases: Vec<(String, [Vec<f64>; 3], Boundary)> = Vec::new();
    for sigma in [1.0f64, 2.0, 4.0, 10.0] {
        // the truncation that reproduces the widest shipped radius
        let truncate = 3.95;
        let wide = gaussian_weights(sigma, truncate).unwrap();
        let single = gaussian_weights(0.0, truncate).unwrap();
        for boundary in [Boundary::Clamp, Boundary::Reflect] {
            cases.push((
                format!("sigma {sigma}, flat, {boundary:?}"),
                [wide.clone(), wide.clone(), single.clone()],
                boundary,
            ));
        }
    }
    for sigma in [4.0f64, 10.0] {
        let wide = gaussian_weights(sigma, 3.95).unwrap();
        cases.push((
            format!("sigma {sigma}, isotropic, Reflect"),
            [wide.clone(), wide.clone(), wide],
            Boundary::Reflect,
        ));
    }

    let mut out = format!(
        "smoothing walk, {}x{}x{}, best of {repetitions}\n{:<30} {:>5} {:>11} {:>11} {:>11}\n",
        shape[0], shape[1], shape[2], "case", "taps", "strided/vx", "packed/vx", "speed-up"
    );
    let mut strided = Array3::<f64>::zeros(dim);
    let mut scratch = Array3::<f64>::zeros(dim);
    let mut packed = Array3::<f64>::zeros(dim);
    for (name, kernels, boundary) in cases {
        let taps: usize = kernels.iter().map(|kernel| kernel.len()).sum();
        let mut slow = f64::INFINITY;
        let mut fast = f64::INFINITY;
        for _ in 0..repetitions.max(1) {
            let started = Instant::now();
            convolve_axis_strided(input.view(), 0, &kernels[0], boundary, scratch.view_mut());
            convolve_axis_strided(scratch.view(), 1, &kernels[1], boundary, strided.view_mut());
            convolve_axis_strided(strided.view(), 2, &kernels[2], boundary, scratch.view_mut());
            slow = slow.min(started.elapsed().as_secs_f64() * 1e9 / voxels);
            std::hint::black_box(scratch[[0, 0, 0]]);

            let started = Instant::now();
            gaussian_smooth_into_with(input.view(), &kernels, boundary, packed.view_mut()).unwrap();
            fast = fast.min(started.elapsed().as_secs_f64() * 1e9 / voxels);
            std::hint::black_box(packed[[0, 0, 0]]);
        }
        // the same bits out of both walks, or the row above is a comparison of
        // two different answers
        for (a, b) in scratch.iter().zip(packed.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "{name}: the walks disagree");
        }
        out.push_str(&format!(
            "{name:<30} {taps:>5} {slow:>11.2} {fast:>11.2} {:>11.2}\n",
            slow / fast
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    /// A region of the smoothing is the same bits as the region of the whole
    /// smoothing, under both conventions, from a non-contiguous input, for
    /// regions touching every face and none.
    #[test]
    fn a_region_of_the_smoothing_is_bit_identical() {
        let big = Array3::from_shape_fn((15, 14, 19), |(i, j, k)| {
            ((i * 31 + j * 17 + k * 7) % 23) as f64 - 9.5 + (i * k) as f64 * 0.125
        });
        let input = big.slice(ndarray::s![1..14, 2..13, 1..18;2]);
        let kernels = [
            gaussian_weights(1.0, 3.0).unwrap(),
            gaussian_weights(1.5, 3.0).unwrap(),
            gaussian_weights(0.7, 4.0).unwrap(),
        ];
        for boundary in [Boundary::Clamp, Boundary::Reflect] {
            let mut whole = Array3::<f64>::zeros(input.raw_dim());
            gaussian_smooth_into_with(input, &kernels, boundary, whole.view_mut()).unwrap();
            for region in [
                [[0, 13], [0, 11], [0, 9]],
                [[3, 9], [4, 7], [2, 6]],
                [[0, 2], [6, 11], [8, 9]],
                [[12, 13], [0, 1], [0, 9]],
            ] {
                let extent: [usize; 3] = std::array::from_fn(|a| region[a][1] - region[a][0]);
                let mut out = Array3::<f64>::zeros(extent);
                gaussian_smooth_region_into(input, &kernels, boundary, region, out.view_mut())
                    .unwrap();
                let expected = whole.slice(ndarray::s![
                    region[0][0]..region[0][1],
                    region[1][0]..region[1][1],
                    region[2][0]..region[2][1]
                ]);
                for (got, want) in out.iter().zip(expected.iter()) {
                    assert_eq!(got.to_bits(), want.to_bits(), "{boundary:?} {region:?}");
                }
            }
        }
    }

    use super::*;

    /// **The Hessian eigenvalues' closed form.** Over the quadratic
    /// `q = (c1 x^2 + c2 y^2 + c3 z^2) / 2` the Hessian is `diag(c1, c2, c3)`
    /// exactly — a central second difference of a quadratic is its coefficient,
    /// with no truncation error at all, and Gaussian smoothing adds only a
    /// constant, which second differences annihilate. So the three eigenvalues
    /// are the three coefficients in descending order.
    ///
    /// The coefficients are chosen with mixed signs and no repeats: a repeated
    /// root would cost half the mantissa (see [`symmetric_eigenvalues`]) and
    /// weaken the tolerance, and an all-positive set would not distinguish
    /// descending *algebraic* order from descending magnitude — which is a real
    /// distinction here, because `RidgeFilterOp`'s responses sort by magnitude
    /// and this op does not.
    #[test]
    fn the_hessian_eigenvalues_of_a_quadratic_are_its_coefficients() {
        let coefficients = [0.5, -1.25, 0.125];
        let dim = (19, 19, 19);
        let centre = [9.0, 9.0, 9.0];
        let input = Array3::from_shape_fn(dim, |(i, j, k)| {
            let at = [
                i as f64 - centre[0],
                j as f64 - centre[1],
                k as f64 - centre[2],
            ];
            0.5 * (coefficients[0] * at[0] * at[0]
                + coefficients[1] * at[1] * at[1]
                + coefficients[2] * at[2] * at[2])
        });

        let mut want = coefficients;
        want.sort_by(|left, right| right.total_cmp(left));
        assert_eq!(
            want,
            [0.5, 0.125, -1.25],
            "descending algebraic, not by magnitude"
        );

        let source: Voxels = input.into();
        for (index, which) in Eigenvalue::ALL.into_iter().enumerate() {
            let op = HessianEigenvalueOp::new("hessian", [1.0; 3], 3.0, which).unwrap();
            assert_eq!(op.reach_on(0), 4);
            let mut out = Voxels::zeros(Dtype::F64, [dim.0, dim.1, dim.2]).unwrap();
            op.apply(&source, &mut out, &Anchor::whole([dim.0, dim.1, dim.2]))
                .unwrap();
            let got = out.view::<f64>().unwrap();
            let reach = op.reach_on(0);
            let mut checked = 0;
            for i in reach..dim.0 - reach {
                for j in reach..dim.1 - reach {
                    for k in reach..dim.2 - reach {
                        assert!(
                            (got[[i, j, k]] - want[index]).abs() < 1e-9,
                            "{:?}: {} at {i},{j},{k}, want {}",
                            which,
                            got[[i, j, k]],
                            want[index]
                        );
                        checked += 1;
                    }
                }
            }
            assert!(checked > 0);
        }
    }

    /// **The three eigenvalues sum to the Laplacian**, because the trace of a
    /// matrix is the sum of its eigenvalues and the trace of a Hessian is the
    /// Laplacian. An independent invariant: it holds voxel by voxel on an
    /// arbitrary field, where the quadratic oracle above holds only on a fixture
    /// built to satisfy it.
    #[test]
    fn the_three_hessian_eigenvalues_sum_to_the_laplacian() {
        let dim = (15, 13, 11);
        let mut state: u64 = 20260831;
        let input = Array3::from_shape_fn(dim, |_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 33) as f64 / (1u64 << 31) as f64) - 1.0
        });
        let source: Voxels = input.into();
        let shape = [dim.0, dim.1, dim.2];

        let mut sum = Array3::<f64>::zeros(dim);
        for which in Eigenvalue::ALL {
            let op = HessianEigenvalueOp::new("hessian", [1.0; 3], 3.0, which).unwrap();
            let mut out = Voxels::zeros(Dtype::F64, shape).unwrap();
            op.apply(&source, &mut out, &Anchor::whole(shape)).unwrap();
            sum = sum + out.view::<f64>().unwrap();
        }

        // The Laplacian read straight off the same smoothed field, which is the
        // trace of exactly the matrix `symmetric_eigenvalues` was handed.
        let kernels = [
            gaussian_weights(1.0, 3.0).unwrap(),
            gaussian_weights(1.0, 3.0).unwrap(),
            gaussian_weights(1.0, 3.0).unwrap(),
        ];
        let mut smoothed = Array3::<f64>::zeros(dim);
        gaussian_smooth_into(source.view::<f64>().unwrap(), &kernels, smoothed.view_mut()).unwrap();
        let mut worst = 0.0f64;
        for i in 0..dim.0 {
            for j in 0..dim.1 {
                for k in 0..dim.2 {
                    let hessian = hessian_at(smoothed.view(), [i, j, k]);
                    let laplacian = hessian[0] + hessian[1] + hessian[2];
                    worst = worst.max((sum[[i, j, k]] - laplacian).abs());
                }
            }
        }
        assert!(worst < 1e-12, "the trace is off by {worst:e}");
    }

    /// **A zero on one axis is accepted and a negative one is not**, which is
    /// `gaussian_weights`' rule rather than [`ScaleSpace`]'s — see the comment
    /// in `new` for why the two differ.
    ///
    /// A zero on *every* axis is accepted too, and is not degenerate: it is the
    /// unsmoothed Hessian, the second differences of the raw volume. It reaches
    /// one voxel and no more.
    #[test]
    fn a_hessian_eigenvalue_op_takes_the_zero_scale_a_scale_space_refuses() {
        let plane_wise =
            HessianEigenvalueOp::new("h", [0.0, 1.0, 1.0], 3.0, Eigenvalue::Largest).unwrap();
        assert_eq!(plane_wise.reach_on(0), 1, "only the stencil, on the normal");
        assert_eq!(plane_wise.reach_on(1), 4);
        assert!(ScaleSpace::new(vec![[0.0, 1.0, 1.0]], 3.0, 1.0).is_err());

        let unsmoothed = HessianEigenvalueOp::new("h", [0.0; 3], 3.0, Eigenvalue::Largest).unwrap();
        assert_eq!(unsmoothed.reach_on(2), 1);

        assert!(HessianEigenvalueOp::new("h", [-1.0; 3], 3.0, Eigenvalue::Largest).is_err());
        assert!(HessianEigenvalueOp::new("h", [1.0; 3], 0.0, Eigenvalue::Largest).is_err());
        assert!(HessianEigenvalueOp::new("h", [f64::NAN; 3], 3.0, Eigenvalue::Largest).is_err());
    }

    fn ramp(dim: (usize, usize, usize)) -> Array3<f64> {
        let mut array = Array3::zeros(dim);
        for (flat, value) in array.iter_mut().enumerate() {
            *value = ((flat * 7919) % 1013) as f64;
        }
        array
    }

    fn scales() -> ScaleSpace {
        ScaleSpace::isotropic(&[1.0, 2.0], 3.0, 1.0).unwrap()
    }

    fn response() -> RidgeResponse {
        RidgeResponse::new(0.5, 0.5, 5.0, Polarity::Ridge).unwrap()
    }

    // -------------------------------------------------------- boundary --

    /// The reflection folded the slow, obvious way: mirror once, and keep
    /// mirroring until the position lands inside the axis.
    ///
    /// This is the *definition* the closed form is checked against, and it is
    /// written here rather than reused from the implementation on purpose — a
    /// test that called `Boundary::index` to compute what `Boundary::index`
    /// should have said would agree with any bug at all. The mirror sits half a
    /// sample outside each end, so `-1` folds to `0` (`-p - 1`) and `n` folds to
    /// `n - 1` (`2n - 1 - p`), and neither fold has a fixed point.
    fn folded(position: isize, extent: usize) -> usize {
        let extent = extent as isize;
        let mut position = position;
        loop {
            if position < 0 {
                position = -position - 1;
            } else if position >= extent {
                position = 2 * extent - 1 - position;
            } else {
                return position as usize;
            }
        }
    }

    /// The rule, written out at the two ends of a small axis rather than
    /// described. `d c b a | a b c d | d c b a`: the edge sample is repeated
    /// once and the run then reverses.
    #[test]
    fn the_reflection_repeats_the_edge_sample_and_then_runs_backwards() {
        // an axis of four: 0 1 2 3
        let want = [
            (-4, 3),
            (-3, 2),
            (-2, 1),
            (-1, 0),
            (0, 0),
            (1, 1),
            (2, 2),
            (3, 3),
            (4, 3),
            (5, 2),
            (6, 1),
            (7, 0),
        ];
        for (position, expected) in want {
            assert_eq!(
                Boundary::Reflect.index(position, 4),
                expected,
                "reflecting {position} into an axis of four"
            );
        }

        // and the other reflection — the one whose mirror lands *on* the edge
        // sample, so that -1 reads 1 — is emphatically not what this is
        assert_ne!(Boundary::Reflect.index(-1, 4), 1);
    }

    /// Clamping is untouched, stated as its own table so that a change to the
    /// shared index function cannot move it silently.
    #[test]
    fn clamping_repeats_the_edge_sample_forever() {
        for position in -8..0 {
            assert_eq!(Boundary::Clamp.index(position, 4), 0);
        }
        for position in 4..12 {
            assert_eq!(Boundary::Clamp.index(position, 4), 3);
        }
        for position in 0..4 {
            assert_eq!(Boundary::Clamp.index(position, 4), position as usize);
        }
        assert_eq!(Boundary::default(), Boundary::Clamp);
    }

    /// **The case a single fold gets wrong.** A radius of forty against an axis
    /// of three voxels is not hypothetical — a wide blur on a thin volume asks
    /// for exactly that — and the position `-38` has to fold five times before
    /// it lands. Checked against the repeated-fold definition over a range far
    /// wider than the axis, and separately checked to be *in range*, which is
    /// the property a one-fold reflection breaks outright.
    #[test]
    fn the_reflection_folds_repeatedly_when_it_is_wider_than_the_axis() {
        for extent in 1..=7usize {
            for position in -100isize..=100 {
                let got = Boundary::Reflect.index(position, extent);
                assert!(
                    got < extent,
                    "reflecting {position} into an axis of {extent} left the axis at {got}"
                );
                assert_eq!(
                    got,
                    folded(position, extent),
                    "reflecting {position} into an axis of {extent}"
                );
            }
        }

        // the specific shape the wide-kernel case has: radius forty, axis three.
        // A single mirror would have answered -38 with 37 and 42 with -37,
        // neither of them an index of a three-voxel axis at all.
        assert_eq!(Boundary::Reflect.index(-38, 3), 1);
        assert_eq!(folded(-38, 3), 1);
        assert_eq!(Boundary::Reflect.index(42, 3), 0);
        assert_eq!(folded(42, 3), 0);
    }

    /// An axis of one has one answer whatever the convention, and an axis of
    /// none is never sampled. Both matter because the clamped form's own
    /// `clamp(0, extent - 1)` has an inverted range at an extent of zero.
    #[test]
    fn a_degenerate_axis_has_one_index_or_none() {
        for boundary in [Boundary::Clamp, Boundary::Reflect] {
            for position in -5isize..=5 {
                assert_eq!(boundary.index(position, 1), 0);
                assert_eq!(boundary.index(position, 0), 0);
            }
        }
    }

    /// **Why [`hessian_at`] takes no convention.** At one voxel out, the two
    /// agree exactly: both send `-1` to `0` and `n` to `n - 1`. So the second
    /// difference is the same stencil under either, and a filter that reflects
    /// its smoothing is still one convention throughout.
    ///
    /// If a third mode were ever added that *did* differ at one voxel, this is
    /// what would fail, and the stencil would have to grow the parameter.
    #[test]
    fn the_two_conventions_agree_one_voxel_outside_which_is_what_frees_the_stencil() {
        for extent in 2..=9usize {
            for position in [-1isize, extent as isize] {
                assert_eq!(
                    Boundary::Clamp.index(position, extent),
                    Boundary::Reflect.index(position, extent),
                    "extent {extent} at {position}"
                );
            }
        }
        // and they part company at two voxels out, so the agreement above is a
        // fact about the stencil's width rather than about the modes
        assert_ne!(Boundary::Clamp.index(-2, 5), Boundary::Reflect.index(-2, 5));
    }

    // ------------------------------------------------------- smoothing --

    /// The three passes done by the definition — [`convolve_axis_strided`],
    /// which is the one-voxel-at-a-time form — so that the packed walk has
    /// something to be equal to.
    fn smooth_by_definition<T>(
        input: ArrayView3<'_, T>,
        kernels: &[Vec<f64>; 3],
        boundary: Boundary,
    ) -> Array3<f64>
    where
        T: Copy + Into<f64>,
    {
        let dim = (input.shape()[0], input.shape()[1], input.shape()[2]);
        let mut first = Array3::<f64>::zeros(dim);
        convolve_axis_strided(input, 0, &kernels[0], boundary, first.view_mut());
        let mut second = Array3::<f64>::zeros(dim);
        convolve_axis_strided(first.view(), 1, &kernels[1], boundary, second.view_mut());
        let mut third = Array3::<f64>::zeros(dim);
        convolve_axis_strided(second.view(), 2, &kernels[2], boundary, third.view_mut());
        third
    }

    /// The kernels the identity is checked over: wide and narrow, symmetric and
    /// not, even-length as well as odd, and the one-tap kernel a zero sigma
    /// gives — which is how a caller says *this axis is not blurred*.
    fn kernels_to_check() -> Vec<Vec<f64>> {
        vec![
            gaussian_weights(0.0, 3.0).unwrap(),
            vec![0.3, 0.7],
            vec![0.125, 0.25, 0.625],
            gaussian_weights(1.0, 3.0).unwrap(),
            gaussian_weights(2.5, 4.0).unwrap(),
            gaussian_weights(10.0, 3.95).unwrap(),
        ]
    }

    /// **The packed walk and the strided one agree on every bit.**
    ///
    /// This is the assertion the rewrite of the walk stands on. Hoisting the tap
    /// out of the loop over the voxels that share it does not reorder any one
    /// voxel's sum — but "does not" is a claim about floating point, where the
    /// order *is* the answer, so it is checked rather than argued: `to_bits`,
    /// not `==`, so that a `-0.0` that had become a `+0.0` would fail and two
    /// `NaN`s would not silently pass.
    ///
    /// The shapes are chosen for the cases the packed form has to get right:
    /// axes of one voxel, an axis **narrower than the kernel** so the reflection
    /// folds repeatedly, and shapes where the innermost axis is and is not the
    /// one being convolved. The six kernels are rotated through the three axes,
    /// so each of them is the wide one, the narrow one and the one-tap one in
    /// turn, and every shape is run under both conventions.
    #[test]
    fn the_packed_and_strided_walks_agree_on_every_bit() {
        let choices = kernels_to_check();
        let mut compared = 0usize;
        for dim in [
            (1usize, 1usize, 1usize),
            (1, 5, 7),
            (3, 3, 3),
            (2, 41, 3),
            (7, 11, 13),
            (17, 4, 9),
        ] {
            let mut field = ramp(dim);
            // a negative zero somewhere, because `0.0 + (-0.0)` is `+0.0` and
            // the accumulator this form starts from has to be the one the
            // definition starts from
            if let Some(slot) = field.iter_mut().next() {
                *slot = -0.0;
            }
            for boundary in [Boundary::Clamp, Boundary::Reflect] {
                for rotation in 0..choices.len() {
                    let kernels = [
                        choices[rotation].clone(),
                        choices[(rotation + 1) % choices.len()].clone(),
                        choices[(rotation + 2) % choices.len()].clone(),
                    ];
                    let want = smooth_by_definition(field.view(), &kernels, boundary);
                    let mut got = Array3::<f64>::zeros(dim);
                    gaussian_smooth_into_with(field.view(), &kernels, boundary, got.view_mut())
                        .unwrap();
                    for (a, b) in want.iter().zip(got.iter()) {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "the packed walk moved a bit at {dim:?} under {boundary:?}"
                        );
                        compared += 1;
                    }
                }
            }
        }
        // stated rather than felt: the identity is asserted on this many voxels
        assert_eq!(compared, 23_064);
    }

    /// The same identity for the element types a caller actually hands over,
    /// where the conversion into `f64` happens inside the inner loop.
    #[test]
    fn the_packed_walk_agrees_on_every_bit_for_a_narrow_element_type() {
        let dim = (9usize, 7usize, 11usize);
        let mut narrow = Array3::<u8>::zeros(dim);
        for (flat, value) in narrow.iter_mut().enumerate() {
            *value = ((flat * 7919) % 251) as u8;
        }
        let mut signed = Array3::<i16>::zeros(dim);
        for (flat, value) in signed.iter_mut().enumerate() {
            *value = (((flat * 7919) % 2003) as i16) - 1001;
        }
        let kernels = [
            gaussian_weights(2.0, 3.0).unwrap(),
            vec![0.125, 0.25, 0.625],
            gaussian_weights(1.0, 3.0).unwrap(),
        ];
        for boundary in [Boundary::Clamp, Boundary::Reflect] {
            let want = smooth_by_definition(narrow.view(), &kernels, boundary);
            let mut got = Array3::<f64>::zeros(dim);
            gaussian_smooth_into_with(narrow.view(), &kernels, boundary, got.view_mut()).unwrap();
            for (a, b) in want.iter().zip(got.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            let want = smooth_by_definition(signed.view(), &kernels, boundary);
            let mut got = Array3::<f64>::zeros(dim);
            gaussian_smooth_into_with(signed.view(), &kernels, boundary, got.view_mut()).unwrap();
            for (a, b) in want.iter().zip(got.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    /// **The fast walk is the walk a block actually takes.**
    ///
    /// [`convolve_axis`] picks the packed form only when both arrays hand back a
    /// slice, and a buffer this crate hands an op is an owned `Array3` in the
    /// standard order, so it always does. That is a property of `Voxels` rather
    /// than of this file, which is exactly why it is worth asserting here: a
    /// change over there that started handing ops a *view of* a larger buffer
    /// would silently put every smoothing back on the slow walk, and nothing else
    /// in the suite would notice, because the answer would not move by one bit.
    #[test]
    fn the_buffer_an_op_is_handed_takes_the_packed_walk() {
        for dtype in [Dtype::U8, Dtype::U16, Dtype::F32, Dtype::F64] {
            let block = Voxels::zeros(dtype, [5, 6, 7]).unwrap();
            let contiguous = match dtype {
                Dtype::U8 => block.view::<u8>().unwrap().as_slice().is_some(),
                Dtype::U16 => block.view::<u16>().unwrap().as_slice().is_some(),
                Dtype::F32 => block.view::<f32>().unwrap().as_slice().is_some(),
                _ => block.view::<f64>().unwrap().as_slice().is_some(),
            };
            assert!(contiguous, "{dtype:?} was handed over strided");
            let mut out = Voxels::zeros(Dtype::F64, [5, 6, 7]).unwrap();
            assert!(out.view_mut::<f64>().unwrap().as_slice().is_some());
        }
    }

    /// A view that is **not** contiguous takes the strided walk, and gets the
    /// same bits the packed walk gives the same numbers laid out contiguously.
    ///
    /// Without this the fallback would be a branch nothing exercised, and the
    /// first caller to hand over a slice of a larger array would be the test.
    #[test]
    fn a_non_contiguous_view_is_convolved_to_the_same_bits() {
        let large = ramp((14, 9, 22));
        let strided = large.slice(ndarray::s![2..12;2, .., 1..21;2]);
        assert!(strided.as_slice().is_none(), "the view has to be strided");
        let dim = (strided.shape()[0], strided.shape()[1], strided.shape()[2]);
        let packed = strided.to_owned();
        assert!(packed.as_slice().is_some());
        let kernels = [
            gaussian_weights(1.5, 3.0).unwrap(),
            gaussian_weights(0.0, 3.0).unwrap(),
            vec![0.3, 0.7],
        ];
        for boundary in [Boundary::Clamp, Boundary::Reflect] {
            let mut from_view = Array3::<f64>::zeros(dim);
            gaussian_smooth_into_with(strided, &kernels, boundary, from_view.view_mut()).unwrap();
            let mut from_packed = Array3::<f64>::zeros(dim);
            gaussian_smooth_into_with(packed.view(), &kernels, boundary, from_packed.view_mut())
                .unwrap();
            for (a, b) in from_view.iter().zip(from_packed.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[test]
    fn the_kernel_is_normalised_symmetric_and_as_wide_as_the_radius_says() {
        let weights = gaussian_weights(1.5, 3.0).unwrap();
        let radius = gaussian_radius(1.5, 3.0);
        assert_eq!(radius, 5);
        assert_eq!(weights.len(), 2 * radius + 1);
        // Exactly symmetric, bit for bit, because the weight is built from a
        // square. The second-difference stencil above it lives on cancellation.
        for step in 0..=radius {
            assert_eq!(weights[radius - step], weights[radius + step]);
        }
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // and the outermost tap is not zero, which is what makes the reach tight
        assert!(weights[0] > 0.0);
    }

    #[test]
    fn a_scale_must_be_positive_and_finite_on_every_axis() {
        assert!(ScaleSpace::new(vec![[1.0, 1.0, 0.0]], 3.0, 1.0).is_err());
        assert!(ScaleSpace::new(vec![[1.0, -1.0, 1.0]], 3.0, 1.0).is_err());
        assert!(ScaleSpace::new(vec![[1.0, f64::NAN, 1.0]], 3.0, 1.0).is_err());
        assert!(ScaleSpace::new(Vec::new(), 3.0, 1.0).is_err());
        assert!(ScaleSpace::isotropic(&[1.0], 0.0, 1.0).is_err());
        assert!(ScaleSpace::isotropic(&[1.0], 3.0, -1.0).is_err());
        assert!(ScaleSpace::isotropic(&[1.0], 3.0, 1.0).is_ok());
        // a scale so wide that the derived reach would saturate the cast it is
        // computed through, refused where it is stated rather than overflowing
        // wherever it is next used
        assert!(ScaleSpace::isotropic(&[1e30], 3.0, 1.0).is_err());
    }

    /// The two terms, separately visible: change the sigma and the reach moves
    /// with the radius; the `+ 1` is there at every sigma.
    #[test]
    fn the_reach_is_the_widest_radius_plus_the_derivative_stencil() {
        let space = ScaleSpace::new(vec![[1.0, 2.0, 0.5], [3.0, 0.5, 0.5]], 3.0, 1.0).unwrap();
        // radii: axis 0 -> ceil(3), ceil(9) = 9; axis 1 -> ceil(6), ceil(1.5) = 6;
        // axis 2 -> ceil(1.5), ceil(1.5) = 2
        assert_eq!(space.reach(0), 9 + 1);
        assert_eq!(space.reach(1), 6 + 1);
        assert_eq!(space.reach(2), 2 + 1);

        let op = RidgeFilterOp::new("ridge", space, response());
        assert_eq!(op.reach(0, 10_000), 10);
        assert_eq!(op.reach(1, 10_000), 7);
        assert_eq!(op.reach(2, 10_000), 3);
        // and it does not depend on the volume, which is what makes it a local
        // op rather than a planning barrier
        assert_eq!(op.reach(0, 12), 10);
    }

    /// The scale space carries the convention, it defaults to the one that was
    /// there before, it changes **no reach**, and it does reach the answer.
    ///
    /// The last of those is the half that a "the parameter is stored" test would
    /// miss: a builder that set a field nothing read would pass every other
    /// assertion here.
    #[test]
    fn a_scale_space_carries_the_convention_without_moving_the_reach() {
        let clamped = ScaleSpace::isotropic(&[1.0, 2.0], 3.0, 1.0).unwrap();
        assert_eq!(
            clamped.boundary(),
            Boundary::Clamp,
            "the default is additive"
        );
        let reflected = clamped.clone().with_boundary(Boundary::Reflect);
        assert_eq!(reflected.boundary(), Boundary::Reflect);

        for axis in 0..3 {
            assert_eq!(
                clamped.reach(axis),
                reflected.reach(axis),
                "a boundary convention decides which sample a tap reads, not how far \
                 the op reaches"
            );
            assert_eq!(clamped.radius(1, axis), reflected.radius(1, axis));
        }
        assert_eq!(clamped.kernels(0).unwrap(), reflected.kernels(0).unwrap());

        // and the two answers differ, near a face, on a field that is not
        // symmetric about it — so the parameter is read and not merely held
        // wide enough that the centre is further from every face than the
        // reach, which is 7 here
        let field = ramp((21, 21, 21));
        let mut under_clamp = Array3::<f64>::zeros((21, 21, 21));
        let mut under_reflect = Array3::<f64>::zeros((21, 21, 21));
        ridge_response_into(
            field.view(),
            &clamped,
            &response(),
            under_clamp.view_mut(),
            None,
        )
        .unwrap();
        ridge_response_into(
            field.view(),
            &reflected,
            &response(),
            under_reflect.view_mut(),
            None,
        )
        .unwrap();
        assert_ne!(under_clamp[[0, 10, 10]], under_reflect[[0, 10, 10]]);
        // deep enough inside, nothing the convention invents is read, so the
        // two are the same bits
        assert_eq!(under_clamp[[10, 10, 10]], under_reflect[[10, 10, 10]]);
    }

    // --------------------------------------------------------- Hessian --

    /// The stencil against the analytic answer on a field it is exact for: a
    /// quadratic. `f = 3x^2 + y^2 - 2z^2 + 5xy` has a constant Hessian, and a
    /// central second difference reproduces a quadratic exactly.
    #[test]
    fn the_stencil_reproduces_the_hessian_of_a_quadratic_exactly() {
        let dim = (9, 9, 9);
        let field = Array3::from_shape_fn(dim, |(i, j, k)| {
            let (x, y, z) = (i as f64, j as f64, k as f64);
            3.0 * x * x + y * y - 2.0 * z * z + 5.0 * x * y
        });
        let got = hessian_at(field.view(), [4, 4, 4]);
        assert_eq!(got, [6.0, 2.0, -4.0, 5.0, 0.0, 0.0]);
    }

    #[test]
    fn a_constant_field_has_a_hessian_of_exactly_zero() {
        for constant in [0.0, 0.1, -7.5, 1e300, 1e-300, f64::MIN_POSITIVE] {
            let field = Array3::from_elem((5, 5, 5), constant);
            for at in [[2, 2, 2], [0, 0, 0], [4, 2, 0]] {
                assert_eq!(
                    hessian_at(field.view(), at),
                    [0.0; 6],
                    "constant {constant}, at {at:?}"
                );
            }
        }
    }

    // ----------------------------------------------------- eigenvalues --

    /// The generic case, checked against what an eigenvalue *is* rather than
    /// against a second implementation: the characteristic polynomial vanishes,
    /// the trace is the sum and the determinant is the product.
    #[test]
    fn the_eigenvalues_satisfy_the_characteristic_polynomial() {
        let cases = [
            [3.0, -1.0, 2.0, 0.5, -0.25, 0.75],
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [-2.0, -2.0, -9.0, 0.1, 0.1, 0.1],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [5.0, -5.0, 0.0, 3.0, -3.0, 3.0],
            [1e6, 1.0, -1e6, 1.0, 1.0, 1.0],
        ];
        for hessian in cases {
            let [xx, yy, zz, xy, xz, yz] = hessian;
            let got = symmetric_eigenvalues(hessian);
            assert!(got.iter().all(|value| value.is_finite()), "{hessian:?}");
            assert!(
                got[0] >= got[1] && got[1] >= got[2],
                "{hessian:?} -> {got:?}"
            );

            let widest = hessian.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let trace = xx + yy + zz;
            assert!(
                (got.iter().sum::<f64>() - trace).abs() < 1e-9 * widest.max(1.0),
                "{hessian:?} -> {got:?}"
            );
            let determinant =
                xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
            assert!(
                (got[0] * got[1] * got[2] - determinant).abs() < 1e-8 * widest.powi(3).max(1.0),
                "{hessian:?} -> {got:?}"
            );
            for &value in &got {
                let residual = (xx - value) * ((yy - value) * (zz - value) - yz * yz)
                    - xy * (xy * (zz - value) - yz * xz)
                    + xz * (xy * yz - (yy - value) * xz);
                assert!(
                    residual.abs() < 1e-8 * widest.powi(3).max(1.0),
                    "{hessian:?} -> {got:?}, residual {residual}"
                );
            }
        }
    }

    /// **Degenerate case 1: nothing at all.** The zero matrix, exactly zero out,
    /// which is the case `constant_maps_to` rests on.
    #[test]
    fn the_zero_matrix_gives_exactly_zero_eigenvalues() {
        assert_eq!(symmetric_eigenvalues([0.0; 6]), [0.0, 0.0, 0.0]);
        assert_eq!(symmetric_eigenvalues([-0.0; 6]), [0.0, 0.0, 0.0]);
    }

    /// **Degenerate case 2: a triple root.** A multiple of the identity has one
    /// eigenvalue three times, and the `p == 0` exit must return it exactly
    /// rather than dividing by zero on the way.
    #[test]
    fn a_multiple_of_the_identity_gives_that_multiple_three_times() {
        for value in [1.0, -3.25, 1e-200, 1e200] {
            let got = symmetric_eigenvalues([value, value, value, 0.0, 0.0, 0.0]);
            assert_eq!(got, [value, value, value], "{value}");
        }
    }

    /// **Degenerate case 3: a double root, off the axes.** `diag(5, 2, 2)`
    /// rotated by 45 degrees about y. The rotation makes `det(B) / 2` land on
    /// `1` up to rounding, which is where an unclamped `acos` returns `NaN` —
    /// the failure this asserts is absent.
    #[test]
    fn a_repeated_eigenvalue_is_stable_and_never_produces_a_nan() {
        let (c, s) = (
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
        );
        // A = R diag(5, 2, 2) R^T, R a 45-degree rotation about y, so the simple
        // root 5 mixes with a repeated 2. Rotating about x instead would leave
        // the `2 * I` y-z block invariant and prove nothing.
        let (a, b) = (5.0f64, 2.0f64);
        let xx = a * c * c + b * s * s;
        let zz = a * s * s + b * c * c;
        let xz = (a - b) * c * s;
        let got = symmetric_eigenvalues([xx, b, zz, 0.0, xz, 0.0]);
        assert!(got.iter().all(|value| value.is_finite()), "{got:?}");
        // The *simple* root keeps full precision; the double root keeps half of
        // it. That is the closed form's known limit, not a bug in this one — see
        // `symmetric_eigenvalues` — so the two are asserted to their own
        // standards rather than to one loose common tolerance that would hide
        // the difference.
        assert!((got[0] - 5.0).abs() < 1e-14, "{got:?}");
        let half = f64::EPSILON.sqrt();
        assert!((got[1] - 2.0).abs() < 10.0 * half, "{got:?}");
        assert!((got[2] - 2.0).abs() < 10.0 * half, "{got:?}");
        assert!(got[1] >= got[2], "still ordered: {got:?}");

        // and the endpoint itself: a matrix whose `det(B) / 2` is exactly -1.
        let got = symmetric_eigenvalues([2.0, 2.0, 5.0, 0.0, 0.0, 0.0]);
        assert!(got.iter().all(|value| value.is_finite()), "{got:?}");
        assert_eq!(got[0], 5.0);
    }

    /// **Degenerate case 4: a Hessian too small to square.** At `1e-200` the sum
    /// of squares underflows to zero, and an unscaled solver takes its
    /// triple-root exit and reports three equal eigenvalues for a matrix with
    /// three distinct ones. The scaling in `symmetric_eigenvalues` is what makes
    /// this pass, and this test is the reason it is there.
    #[test]
    fn a_near_zero_hessian_keeps_its_eigenvalues_in_proportion() {
        let base = [3.0, -1.0, 2.0, 0.5, -0.25, 0.75];
        let reference = symmetric_eigenvalues(base);
        for tiny in [1e-100, 1e-160, 1e-200, 1e-250] {
            let scaled = base.map(|value| value * tiny);
            let got = symmetric_eigenvalues(scaled);
            for axis in 0..3 {
                let want = reference[axis] * tiny;
                assert!(
                    (got[axis] - want).abs() <= 1e-12 * want.abs(),
                    "at {tiny}: {got:?} is not {reference:?} scaled"
                );
            }
            // the failure mode the scaling removes: three equal eigenvalues
            assert!(got[0] != got[1] && got[1] != got[2], "at {tiny}: {got:?}");
        }
    }

    /// A non-finite Hessian has no decomposition to report, and reports zero
    /// rather than putting a `NaN` in the output volume.
    #[test]
    fn a_non_finite_hessian_yields_no_structure_rather_than_a_nan() {
        assert_eq!(
            symmetric_eigenvalues([f64::NAN, 1.0, 1.0, 0.0, 0.0, 0.0]),
            [0.0; 3]
        );
        assert_eq!(
            symmetric_eigenvalues([f64::INFINITY, 1.0, 1.0, 0.0, 0.0, 0.0]),
            [0.0; 3]
        );
    }

    // -------------------------------------------------------- response --

    /// What the filter is *for*, stated on eigenvalues directly: a line beats a
    /// sheet, a line beats a blob, and the wrong polarity is nothing at all.
    #[test]
    fn the_response_ranks_a_line_above_a_sheet_and_a_blob() {
        let response = RidgeResponse::new(0.5, 0.5, 1.0, Polarity::Ridge).unwrap();
        // Descending algebraic order, as `symmetric_eigenvalues` returns.
        let line = response.evaluate([0.0, -10.0, -10.0]);
        let sheet = response.evaluate([0.0, 0.0, -10.0]);
        let blob = response.evaluate([-10.0, -10.0, -10.0]);
        assert!(line > sheet, "line {line}, sheet {sheet}");
        assert!(line > blob, "line {line}, blob {blob}");
        assert!(
            line > 0.5,
            "a clean line should be a strong response, got {line}"
        );

        // the other polarity of the same structure is not this structure
        assert_eq!(response.evaluate([10.0, 10.0, 0.0]), 0.0);
        let valley = RidgeResponse::new(0.5, 0.5, 1.0, Polarity::Valley).unwrap();
        assert_eq!(valley.evaluate([10.0, 10.0, 0.0]), line);
    }

    #[test]
    fn a_zero_hessian_is_zero_response_and_not_a_nan() {
        let response = response();
        assert_eq!(response.evaluate([0.0, 0.0, 0.0]), 0.0);
        // and the one-non-zero case, where the flatness ratio is 0 / x
        assert_eq!(response.evaluate([0.0, 0.0, -3.0]), 0.0);
    }

    #[test]
    fn the_sensitivities_must_be_positive_and_finite() {
        assert!(RidgeResponse::new(0.0, 0.5, 1.0, Polarity::Ridge).is_err());
        assert!(RidgeResponse::new(0.5, -0.5, 1.0, Polarity::Ridge).is_err());
        assert!(RidgeResponse::new(0.5, 0.5, f64::INFINITY, Polarity::Ridge).is_err());
    }

    // -------------------------------------------------- ratio response --

    fn ratio() -> RatioResponse {
        RatioResponse::new(0.5, 1.0, 0.25, Polarity::Ridge).unwrap()
    }

    #[test]
    fn the_ratio_weights_must_be_finite_and_not_negative() {
        assert!(RatioResponse::new(-1.0, 1.0, 0.25, Polarity::Ridge).is_err());
        assert!(RatioResponse::new(0.5, -1.0, 0.25, Polarity::Ridge).is_err());
        assert!(RatioResponse::new(0.5, 1.0, -0.25, Polarity::Ridge).is_err());
        assert!(RatioResponse::new(f64::NAN, 1.0, 0.25, Polarity::Ridge).is_err());
        // zero is legitimate for all three and is a meaningful setting: it turns
        // the term it weights off
        assert!(RatioResponse::new(0.0, 0.0, 0.0, Polarity::Ridge).is_ok());
    }

    /// The same ranking the first response is asked for, over the same triples,
    /// so that the two are known to be answering the same *question* even though
    /// they are not the same function.
    #[test]
    fn the_ratio_response_also_ranks_a_line_above_a_sheet_and_a_blob() {
        let response = RatioResponse::new(1.0, 1.0, 0.25, Polarity::Ridge).unwrap();
        let line = response.evaluate([0.0, -10.0, -10.0]);
        let sheet = response.evaluate([0.0, 0.0, -10.0]);
        let blob = response.evaluate([-10.0, -10.0, -10.0]);
        assert!(line > sheet, "line {line}, sheet {sheet}");
        assert!(line > blob, "line {line}, blob {blob}");
        assert_eq!(sheet, 0.0, "a sheet has no second negative curvature");
        assert_eq!(
            blob, 0.0,
            "curvature along the structure cancels it exactly"
        );

        // the other polarity of the same structure is not this structure...
        assert_eq!(response.evaluate([10.0, 10.0, 0.0]), 0.0);
        // ...and is exactly this one on the negated triple
        let valley = RatioResponse::new(1.0, 1.0, 0.25, Polarity::Valley).unwrap();
        assert_eq!(valley.evaluate([10.0, 10.0, 0.0]), line);
    }

    /// The two exits that keep a division or a fractional power from producing
    /// a `NaN`, and the one that is a modelling decision rather than a guard.
    #[test]
    fn the_ratio_response_has_no_nan_and_cuts_a_dominating_opposed_curvature() {
        let response = RatioResponse::new(0.5, 0.5, 0.25, Polarity::Ridge).unwrap();
        assert_eq!(response.evaluate([0.0, 0.0, 0.0]), 0.0);
        assert_eq!(response.evaluate([0.0, 0.0, -3.0]), 0.0);
        // opposed * e1 / |e2| >= 1 cuts the response to zero rather than raising
        // a negative base to a fractional power
        assert_eq!(response.evaluate([40.0, -1.0, -10.0]), 0.0);
        // and just short of the cut it is positive, and less than the same
        // structure with no opposing curvature at all
        let just_short = response.evaluate([3.0, -1.0, -10.0]);
        let unopposed = response.evaluate([0.0, -1.0, -10.0]);
        assert!(
            just_short > 0.0 && just_short < unopposed,
            "{just_short} against {unopposed}"
        );
    }

    /// The response is **unbounded**, which is the property no setting of
    /// [`RidgeResponse`] has: it carries the largest curvature's magnitude.
    #[test]
    fn the_ratio_response_carries_the_magnitude_rather_than_saturating_it() {
        let response = RatioResponse::new(1.0, 1.0, 0.25, Polarity::Ridge).unwrap();
        let weak = response.evaluate([0.0, -1.0, -1.0]);
        let strong = response.evaluate([0.0, -1000.0, -1000.0]);
        assert_eq!(weak, 1.0);
        assert_eq!(strong, 1000.0);
        for strength in [0.01f64, 1.0, 1e6] {
            let existing = RidgeResponse::new(0.5, 0.5, strength, Polarity::Ridge).unwrap();
            assert!(existing.evaluate([0.0, -1000.0, -1000.0]) <= 1.0);
        }
    }

    /// A constant block is exactly zero for this fold too, and the op's
    /// declaration is the fold's own answer rather than a number written down
    /// beside it.
    #[test]
    fn a_constant_block_is_exactly_zero_for_the_ratio_response_as_well() {
        let op = RidgeFilterOp::new("ratio", scales(), ratio());
        for constant in [0.0, 0.1, -7.5, 1e12] {
            let input: Voxels = Array3::from_elem((9, 8, 7), constant).into();
            let mut out = Voxels::zeros(Dtype::F64, [9, 8, 7]).unwrap();
            op.apply(&input, &mut out, &Anchor::whole([9, 8, 7]))
                .unwrap();
            assert!(out.view::<f64>().unwrap().iter().all(|&value| value == 0.0));
            assert_eq!(op.constant_maps_to(constant), Some(0.0));
        }
    }

    /// The op takes either fold, and the choice changes the answer rather than
    /// merely the type: on the same volume the two produce different numbers.
    #[test]
    fn the_filter_takes_either_fold_and_the_two_do_not_agree() {
        let dim = (5usize, 15, 15);
        let field = Array3::from_shape_fn(dim, |(_, j, k)| {
            let (dy, dz) = (j as f64 - 7.0, k as f64 - 7.0);
            if dy * dy + dz * dz <= 4.0 {
                1.0
            } else {
                0.0
            }
        });
        let run = |op: RidgeFilterOp| {
            let input: Voxels = field.clone().into();
            let mut out = Voxels::zeros(Dtype::F64, [dim.0, dim.1, dim.2]).unwrap();
            op.apply(&input, &mut out, &Anchor::whole([dim.0, dim.1, dim.2]))
                .unwrap();
            out.view::<f64>().unwrap().to_owned()
        };
        let saturating = run(RidgeFilterOp::new("saturating", scales(), response()));
        let ratios = run(RidgeFilterOp::new("ratio", scales(), ratio()));
        assert!(saturating.iter().all(|&value| value <= 1.0));
        assert!(
            ratios.iter().any(|&value| value > 0.0),
            "the ratio fold answered nothing at all"
        );
        assert_ne!(saturating, ratios);
        // both find the structure, which is what makes them two answers to one
        // question rather than one answer and one accident
        assert!(saturating[[2, 7, 7]] > saturating[[2, 1, 1]]);
        assert!(ratios[[2, 7, 7]] > ratios[[2, 1, 1]]);
    }

    // ---------------------------------------------------------- kernel --

    /// **The claim `constant_maps_to` makes, checked in bits.**
    ///
    /// Not "close to zero": `== 0.0`, over a range of constants including ones
    /// whose Gaussian-weighted sum is emphatically not themselves. This is the
    /// test `local.rs`'s mean would fail, and the reason this op may declare what
    /// the mean may not.
    #[test]
    fn a_constant_block_is_exactly_zero_and_not_nearly_zero() {
        let op = RidgeFilterOp::new("ridge", scales(), response());
        for constant in [0.0, 0.1, 1.0, -7.5, 1e12, 1e-12, 1e300] {
            let input: Voxels = Array3::from_elem((11, 9, 8), constant).into();
            let mut out = Voxels::zeros(Dtype::F64, [11, 9, 8]).unwrap();
            op.apply(&input, &mut out, &Anchor::whole([11, 9, 8]))
                .unwrap();
            let view = out.view::<f64>().unwrap();
            assert!(
                view.iter().all(|&value| value == 0.0),
                "constant {constant}: got {:?}",
                view.iter().find(|&&value| value != 0.0)
            );
            assert_eq!(op.constant_maps_to(constant), Some(0.0));
        }
    }

    /// The kernel on a synthetic line: a bright cylinder along one axis must
    /// respond more strongly than the background it sits in.
    #[test]
    fn a_bright_line_responds_more_than_its_background() {
        let dim = (5usize, 21usize, 21usize);
        let field = Array3::from_shape_fn(dim, |(_, j, k)| {
            let (dy, dz) = (j as f64 - 10.0, k as f64 - 10.0);
            if dy * dy + dz * dz <= 4.0 {
                1.0
            } else {
                0.0
            }
        });
        let space = ScaleSpace::isotropic(&[1.0, 2.0], 3.0, 1.0).unwrap();
        let response = RidgeResponse::new(0.5, 0.5, 0.05, Polarity::Ridge).unwrap();
        let mut out = Array3::zeros(dim);
        ridge_response_into(field.view(), &space, &response, out.view_mut(), None).unwrap();
        let centre = out[[2, 10, 10]];
        let corner = out[[2, 1, 1]];
        assert!(
            centre > 10.0 * corner.max(1e-9),
            "on the line {centre}, off it {corner}"
        );
    }

    /// The scale map records the argmax, and the argmax is a real choice: a
    /// narrow structure and a wide one in the same volume must not both be won
    /// by the same scale.
    #[test]
    fn the_scale_map_records_which_scale_won() {
        let dim = (5usize, 41usize, 21usize);
        let field = Array3::from_shape_fn(dim, |(_, j, k)| {
            let dz = k as f64 - 10.0;
            let narrow = (j as f64 - 10.0).powi(2) + dz * dz <= 1.0;
            let wide = (j as f64 - 30.0).powi(2) + dz * dz <= 16.0;
            if narrow || wide {
                1.0
            } else {
                0.0
            }
        });
        let space = ScaleSpace::isotropic(&[0.8, 3.0], 3.0, 1.0).unwrap();
        let response = RidgeResponse::new(0.5, 0.5, 0.02, Polarity::Ridge).unwrap();
        let mut out = Array3::zeros(dim);
        let mut chosen = Array3::zeros(dim);
        ridge_response_into(
            field.view(),
            &space,
            &response,
            out.view_mut(),
            Some(chosen.view_mut()),
        )
        .unwrap();
        assert_eq!(
            chosen[[2, 10, 10]],
            0.0,
            "the narrow line wants the small scale"
        );
        assert_eq!(
            chosen[[2, 30, 10]],
            1.0,
            "the wide line wants the large scale"
        );
    }

    /// The kernel is generic, and the shell bridges every type a buffer holds.
    /// A `u8` volume reaches it with no copy; `bool` and the wide integers reach
    /// it through the widening the shell chooses.
    #[test]
    fn every_element_type_a_buffer_holds_reaches_the_kernel() {
        let op = RidgeFilterOp::new("ridge", scales(), response());
        let dim = [9usize, 8, 7];
        let reference = {
            let input: Voxels = ramp((dim[0], dim[1], dim[2]))
                .mapv(|v| (v as u8) as f64)
                .into();
            let mut out = Voxels::zeros(Dtype::F64, dim).unwrap();
            op.apply(&input, &mut out, &Anchor::whole(dim)).unwrap();
            out.view::<f64>().unwrap().to_owned()
        };
        let narrowed = ramp((dim[0], dim[1], dim[2])).mapv(|v| v as u8);
        let input: Voxels = narrowed.into();
        let mut out = Voxels::zeros(Dtype::F64, dim).unwrap();
        op.apply(&input, &mut out, &Anchor::whole(dim)).unwrap();
        assert_eq!(out.view::<f64>().unwrap().to_owned(), reference);

        // the widened group, which must at least run and produce finite values
        for input in [
            Voxels::from(ramp((dim[0], dim[1], dim[2])).mapv(|v| v as u64)),
            Voxels::from(ramp((dim[0], dim[1], dim[2])).mapv(|v| v as i64)),
            Voxels::from(ramp((dim[0], dim[1], dim[2])).mapv(|v| v > 500.0)),
        ] {
            assert!(op.accepts(input.dtype()));
            let mut out = Voxels::zeros(Dtype::F64, dim).unwrap();
            op.apply(&input, &mut out, &Anchor::whole(dim)).unwrap();
            assert!(out.view::<f64>().unwrap().iter().all(|v| v.is_finite()));
        }
        assert!(!op.accepts(Dtype::F16));
        assert_eq!(op.produces(Dtype::U8), Dtype::F64);
    }

    /// The stored cost keeps the ordering the measurement found: this op is far
    /// more expensive per voxel than anything else in the module, a wider scale
    /// costs more than a narrow one, and a second scale costs more than one.
    #[test]
    fn the_stored_cost_keeps_the_order_the_measurement_found() {
        let narrow = RidgeFilterOp::new(
            "narrow",
            ScaleSpace::isotropic(&[1.0], 3.0, 1.0).unwrap(),
            response(),
        );
        let wide = RidgeFilterOp::new(
            "wide",
            ScaleSpace::isotropic(&[4.0], 3.0, 1.0).unwrap(),
            response(),
        );
        let both = RidgeFilterOp::new(
            "both",
            ScaleSpace::isotropic(&[1.0, 4.0], 3.0, 1.0).unwrap(),
            response(),
        );
        assert!(wide.cost_per_voxel() > narrow.cost_per_voxel());
        assert!(both.cost_per_voxel() > wide.cost_per_voxel());
        assert!(
            (both.cost_per_voxel() - narrow.cost_per_voxel() - wide.cost_per_voxel()).abs() < 1e-9,
            "the scales are independent passes and the cost is their sum"
        );

        let map = super::super::voxelwise::VoxelwiseMapOp::new("map", |value| value);
        assert!(narrow.cost_per_voxel() > 10.0 * map.cost_per_voxel());
    }

    /// Retaking the measurement. Ignored because timing in a test suite measures
    /// the machine's mood, not the code — but it is here and it is one command:
    ///
    /// ```text
    /// cargo test --release -- --ignored --nocapture ops::ridge
    /// ```
    #[test]
    #[ignore = "a measurement, not an assertion"]
    fn print_the_cost_table() {
        println!("{}", cost_report([48, 32, 32], 3));
    }

    /// Retaking the before and after of the walk, on the same command as the
    /// cost table. This is the one that says whether the packed form is still
    /// worth what [`SMOOTHING_MEASUREMENT`] claims; it also asserts, inside the
    /// timing loop, that the two walks are still giving the same bits, so a
    /// speed-up that had been bought by changing the answer would fail here
    /// rather than be printed.
    #[test]
    #[ignore = "a measurement, not an assertion"]
    fn print_the_smoothing_table() {
        println!("{}", smoothing_report([64, 64, 64], 5));
    }

    /// **`powf_exact` is the library call, to the bit** — which is the whole
    /// licence for taking it out, since a filter that agreed to a tolerance
    /// would break the decomposition invariance every other test here asserts.
    ///
    /// The exponents are the two the short circuit claims, and the bases include
    /// the values a `powf` is allowed to be surprising at: the signed zeros, one,
    /// the subnormals, the infinities and a `NaN`.
    #[test]
    fn the_exponent_short_circuit_is_the_library_call_to_the_bit() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut bases: Vec<f64> = vec![
            0.0,
            -0.0,
            1.0,
            0.5,
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE / 2.0,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for _ in 0..20_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            bases.push((state >> 11) as f64 / (1u64 << 53) as f64);
        }
        let mut checked = 0usize;
        for &base in &bases {
            for exponent in [0.0f64, 1.0] {
                let short = powf_exact(base, exponent);
                let library = base.powf(exponent);
                assert_eq!(
                    short.to_bits(),
                    library.to_bits(),
                    "powf_exact({base}, {exponent}) is {short} and powf is {library}"
                );
                checked += 1;
            }
            // And an exponent the short circuit does not claim must be handed
            // straight through, which is the liveness partner: a `powf_exact`
            // that returned its base unconditionally would pass every assertion
            // above.
            let other = powf_exact(base, 0.75);
            assert_eq!(other.to_bits(), base.powf(0.75).to_bits());
        }
        assert!(
            checked > 40_000,
            "only {checked} pairs checked, which is not the sweep this claims"
        );
        // Liveness on the fixtures themselves: a base of 1.0 is a fixed point of
        // every exponent, so a sweep of only such bases would prove nothing.
        assert!(
            bases.iter().filter(|&&b| b != 1.0 && b.is_finite()).count() > 20_000,
            "the sweep must contain bases that distinguish one exponent from another"
        );
    }

    // -------------------------------------------------- plate response --

    /// On eigenvalues directly: a sheet beats a line and a blob, the wrong
    /// polarity is nothing, and the dark sheet is the negated bright one.
    #[test]
    fn the_plate_response_ranks_a_sheet_above_a_line_and_a_blob() {
        let response = PlateResponse::new(0.5, 0.5, 1.0, Polarity::Ridge).unwrap();
        let sheet = response.evaluate([0.0, 0.0, -10.0]);
        let line = response.evaluate([0.0, -10.0, -10.0]);
        let blob = response.evaluate([-10.0, -10.0, -10.0]);
        assert!(
            sheet > 0.9,
            "a clean sheet is a strong response, got {sheet}"
        );
        assert!(sheet > 5.0 * line, "sheet {sheet}, line {line}");
        assert!(sheet > 5.0 * blob, "sheet {sheet}, blob {blob}");
        assert_eq!(response.evaluate([10.0, 0.0, 0.0]), 0.0);
        assert_eq!(response.evaluate([0.0; 3]), 0.0);
        let valley = PlateResponse::new(0.5, 0.5, 1.0, Polarity::Valley).unwrap();
        assert_eq!(valley.evaluate([10.0, 0.0, 0.0]), sheet);
        assert!(PlateResponse::new(0.0, 0.5, 1.0, Polarity::Ridge).is_err());
        assert!(PlateResponse::new(0.5, f64::NAN, 1.0, Polarity::Ridge).is_err());
    }

    fn gaussian_profile(distance_squared: f64, width: f64) -> f64 {
        (-distance_squared / (2.0 * width * width)).exp()
    }

    fn plate_at_centre(field: &Array3<f64>, scales: &ScaleSpace, response: PlateResponse) -> f64 {
        let op = RidgeFilterOp::new("plate", scales.clone(), response);
        let shape = field.shape();
        let dim = [shape[0], shape[1], shape[2]];
        let input: Voxels = field.clone().into();
        let mut out = Voxels::zeros(Dtype::F64, dim).unwrap();
        op.apply(&input, &mut out, &Anchor::whole(dim)).unwrap();
        out.view::<f64>().unwrap()[[dim[0] / 2, dim[1] / 2, dim[2] / 2]]
    }

    /// Through the op, on synthetic volumes: a bright plane responds strongly,
    /// a bright line and a bright blob of the same profile weakly.
    #[test]
    fn a_bright_plane_responds_and_a_line_and_a_blob_do_not() {
        let dim = (21usize, 21usize, 21usize);
        let c = 10.0;
        let plane = Array3::from_shape_fn(dim, |(i, _, _)| {
            gaussian_profile((i as f64 - c).powi(2), 1.5)
        });
        let line = Array3::from_shape_fn(dim, |(_, j, k)| {
            gaussian_profile((j as f64 - c).powi(2) + (k as f64 - c).powi(2), 1.5)
        });
        let blob = Array3::from_shape_fn(dim, |(i, j, k)| {
            gaussian_profile(
                (i as f64 - c).powi(2) + (j as f64 - c).powi(2) + (k as f64 - c).powi(2),
                1.5,
            )
        });
        let scales = ScaleSpace::isotropic(&[1.5], 3.0, 1.0).unwrap();
        let response = PlateResponse::new(0.5, 0.5, 0.02, Polarity::Ridge).unwrap();
        let on_plane = plate_at_centre(&plane, &scales, response);
        let on_line = plate_at_centre(&line, &scales, response);
        let on_blob = plate_at_centre(&blob, &scales, response);
        assert!(on_plane > 0.8, "plane {on_plane}");
        assert!(on_line < 0.2 * on_plane, "line {on_line}, plane {on_plane}");
        assert!(on_blob < 0.2 * on_plane, "blob {on_blob}, plane {on_plane}");

        // the line filter, by contrast, scores the same plane as nothing much
        let lines = RidgeResponse::new(0.5, 0.5, 0.02, Polarity::Ridge).unwrap();
        let mut out = Array3::zeros(dim);
        ridge_response_into(plane.view(), &scales, &lines, out.view_mut(), None).unwrap();
        assert!(out[[10, 10, 10]] < 0.05, "{}", out[[10, 10, 10]]);
    }

    /// A dark plane on a bright ground — a membrane in a micrograph — is found
    /// by the valley polarity and not by the ridge one.
    #[test]
    fn a_dark_plane_is_found_with_valley_polarity() {
        let dim = (21usize, 21usize, 21usize);
        let plane = Array3::from_shape_fn(dim, |(_, j, _)| {
            1.0 - 0.6 * gaussian_profile((j as f64 - 10.0).powi(2), 1.0)
        });
        let scales = ScaleSpace::isotropic(&[1.0, 2.0], 3.0, 1.0).unwrap();
        let valley = PlateResponse::new(0.5, 0.5, 0.02, Polarity::Valley).unwrap();
        let ridge = PlateResponse::new(0.5, 0.5, 0.02, Polarity::Ridge).unwrap();
        assert!(plate_at_centre(&plane, &scales, valley) > 0.8);
        assert_eq!(plate_at_centre(&plane, &scales, ridge), 0.0);
    }

    /// Anisotropic voxels: z sampled at twice the xy spacing, so a plane normal
    /// to z is half as many voxels thick as one normal to y. With the per-axis
    /// sigma matched to the sampling both respond equally strongly, the
    /// constant declaration holds, and the scale map is declared.
    #[test]
    fn the_plate_response_takes_an_anisotropic_scale_and_a_scale_map() {
        let dim = (21usize, 31usize, 21usize);
        let normal_to_z = Array3::from_shape_fn(dim, |(i, _, _)| {
            gaussian_profile((i as f64 - 10.0).powi(2), 1.0)
        });
        let normal_to_y = Array3::from_shape_fn(dim, |(_, j, _)| {
            gaussian_profile((j as f64 - 15.0).powi(2), 2.0)
        });
        let scales = ScaleSpace::new(vec![[1.0, 2.0, 2.0]], 3.0, 1.0).unwrap();
        let response = PlateResponse::new(0.5, 0.5, 0.02, Polarity::Ridge).unwrap();
        let z = plate_at_centre(&normal_to_z, &scales, response);
        let y = plate_at_centre(&normal_to_y, &scales, response);
        assert!(z > 0.8 && y > 0.8, "normal to z {z}, normal to y {y}");

        let op = RidgeFilterOp::new("plate", scales.clone(), response).with_scale_map("scale");
        assert_eq!(op.reach(0, 21), gaussian_radius(1.0, 3.0) + 1);
        assert_eq!(op.reach(1, 31), gaussian_radius(2.0, 3.0) + 1);
        assert_eq!(op.constant_maps_to(3.5), Some(0.0));
        assert_eq!(op.side_outputs([21, 31, 21]).len(), 1);

        // the argmax over scales picks the wider scale for the wider plane
        let two = ScaleSpace::isotropic(&[0.8, 3.0], 3.0, 1.0).unwrap();
        let narrow = Array3::from_shape_fn(dim, |(_, j, _)| {
            gaussian_profile((j as f64 - 15.0).powi(2), 0.8)
        });
        let wide = Array3::from_shape_fn(dim, |(_, j, _)| {
            gaussian_profile((j as f64 - 15.0).powi(2), 3.0)
        });
        for (field, want) in [(narrow, 0.0), (wide, 1.0)] {
            let mut out = Array3::zeros(dim);
            let mut chosen = Array3::zeros(dim);
            ridge_response_into(
                field.view(),
                &two,
                &response,
                out.view_mut(),
                Some(chosen.view_mut()),
            )
            .unwrap();
            assert_eq!(chosen[[10, 15, 10]], want);
        }
    }
}
