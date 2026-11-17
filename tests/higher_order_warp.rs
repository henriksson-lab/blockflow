// SPDX-License-Identifier: MIT
use blockflow::ops::transform::{
    warp_into, CoordinateMap, TransformBoundary as B, TransformInterpolation as I,
};
use ndarray::Array3;
fn map(offset: [f64; 3]) -> CoordinateMap {
    CoordinateMap::affine([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], offset).unwrap()
}
#[test]
fn cubic_reproduces_quadratic_interior_and_preserves_integer_samples() {
    let input = Array3::from_shape_fn([9, 10, 11], |(z, y, x)| {
        2. + z as f64 + 0.2 * (y * y) as f64 + 0.1 * (x * x) as f64
    });
    let mut output = Array3::zeros([1, 1, 1]);
    let p = [3.2, 4.7, 5.3];
    warp_into(
        input.view(),
        &map(p),
        [1; 3],
        I::Cubic,
        B::Clamp,
        output.view_mut(),
    )
    .unwrap();
    let expected = 2. + p[0] + 0.2 * p[1] * p[1] + 0.1 * p[2] * p[2];
    assert!((output[[0, 0, 0]] - expected).abs() < 1e-11);
    for interpolation in [I::Cubic, I::Lanczos3] {
        let mut exact = Array3::zeros([9, 10, 11]);
        warp_into(
            input.view(),
            &map([0.; 3]),
            [9, 10, 11],
            interpolation,
            B::Clamp,
            exact.view_mut(),
        )
        .unwrap();
        assert_eq!(exact, input);
    }
}
#[test]
fn lanczos_matches_independent_full_support_tensor_sum_and_constant_extension() {
    let input = Array3::from_shape_fn([4, 5, 6], |(z, y, x)| {
        ((z * 17 + y * 7 + x * 3) % 29) as f64
    });
    let p = [-0.4, 2.3, 5.2];
    let mut output = Array3::zeros([1; 3]);
    for boundary in [B::Clamp, B::Constant(-2.)] {
        warp_into(
            input.view(),
            &map(p),
            [1; 3],
            I::Lanczos3,
            boundary,
            output.view_mut(),
        )
        .unwrap();
        let mut sum = 0.;
        let mut mass = 0.;
        let sinc = |x: f64| {
            if x.abs() < 1e-14 {
                1.
            } else {
                (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
            }
        };
        // Enumerate a superset of support without the implementation's tap builder.
        for z in -4..8 {
            for y in -2..9 {
                for x in 1..11 {
                    let pos = [z, y, x];
                    let w = (0..3)
                        .map(|a| {
                            let d = p[a] - pos[a] as f64;
                            if d.abs() >= 3. {
                                0.
                            } else {
                                sinc(d) * sinc(d / 3.)
                            }
                        })
                        .product::<f64>();
                    if w == 0. {
                        continue;
                    }
                    mass += w;
                    let value = if (0..3).all(|a| pos[a] >= 0 && pos[a] < input.shape()[a] as i32) {
                        input[pos.map(|v| v as usize)]
                    } else {
                        match boundary {
                            B::Constant(v) => v,
                            B::Clamp => {
                                input[std::array::from_fn::<_, 3, _>(|a| {
                                    pos[a].clamp(0, input.shape()[a] as i32 - 1) as usize
                                })]
                            }
                        }
                    };
                    sum += w * value;
                }
            }
        }
        assert!((output[[0, 0, 0]] - sum / mass).abs() < 1e-10);
    }
    for interpolation in [I::Cubic, I::Lanczos3] {
        let input = Array3::from_elem([3, 4, 5], 7.);
        warp_into(
            input.view(),
            &map([-0.2, 1.7, 3.4]),
            [1; 3],
            interpolation,
            B::Clamp,
            output.view_mut(),
        )
        .unwrap();
        assert!((output[[0, 0, 0]] - 7.).abs() < 1e-12);
    }
}
#[test]
fn high_order_does_not_blend_labels_or_read_zero_weight_nan_neighbors() {
    let input = Array3::from_elem([4; 3], 3u16);
    let mut output = Array3::zeros([1; 3]);
    assert!(warp_into(
        input.view(),
        &map([1.; 3]),
        [1; 3],
        I::Cubic,
        B::Clamp,
        output.view_mut()
    )
    .is_err());
    let mut input = Array3::from_elem([4; 3], f64::NAN);
    input[[1, 1, 1]] = 7.;
    let mut output = Array3::zeros([1; 3]);
    warp_into(
        input.view(),
        &map([1.; 3]),
        [1; 3],
        I::Lanczos3,
        B::Clamp,
        output.view_mut(),
    )
    .unwrap();
    assert_eq!(output[[0, 0, 0]], 7.);
}

#[test]
fn spline_coefficients_solve_integer_interpolation_system_including_singletons() {
    use blockflow::ops::spline::coefficients_axis;
    for shape in [[1, 5, 7], [4, 5, 6]] {
        let input =
            Array3::from_shape_fn(shape, |(z, y, x)| ((17 * z + 13 * y + 7 * x) % 31) as f64);
        let mut coefficients = input.clone();
        for axis in 0..3 {
            let previous = coefficients.clone();
            coefficients_axis(previous.view(), coefficients.view_mut(), axis).unwrap();
            // Independently apply the defining tridiagonal stencil.
            for z in 0..shape[0] {
                for y in 0..shape[1] {
                    for x in 0..shape[2] {
                        let q = [z, y, x];
                        let mut lo = q;
                        let mut hi = q;
                        lo[axis] = lo[axis].saturating_sub(1);
                        hi[axis] = (hi[axis] + 1).min(shape[axis] - 1);
                        let reconstructed =
                            (coefficients[lo] + 4. * coefficients[q] + coefficients[hi]) / 6.;
                        assert!((reconstructed - previous[q]).abs() < 1e-11);
                    }
                }
            }
        }
        let mut output = Array3::zeros(shape);
        warp_into(
            coefficients.view(),
            &map([0.; 3]),
            shape,
            I::CubicBSpline,
            B::Clamp,
            output.view_mut(),
        )
        .unwrap();
        assert!(output
            .iter()
            .zip(&input)
            .all(|(a, b)| (a - b).abs() < 1e-10));
    }
    let input = Array3::from_elem([3; 3], f64::NAN);
    let mut output = Array3::zeros([3; 3]);
    assert!(coefficients_axis(input.view(), output.view_mut(), 1).is_err());
}
