//! Groups without variance, constant features, large offsets and raw regressors, against
//! closed-form group statistics and a direct enumeration of every split.

#![allow(clippy::unwrap_used)]

use modewise_stats::{Blocks, Exchange, Glm, PermutationTest, Tail, TestResult};
use ndarray::{Array2, Axis, array, concatenate, s};

fn column(y: &[f64]) -> Array2<f64> {
    Array2::from_shape_vec((y.len(), 1), y.to_vec()).unwrap()
}

/// The first `a` rows minus the rest.
fn two_groups(n: usize, a: usize, own_variances: bool) -> Glm {
    let design = Array2::from_shape_fn((n, 2), |(i, c)| f64::from(c == 0 || i < a));
    let glm = Glm::new(design, array![[0.0, 1.0]]).unwrap();
    if !own_variances {
        return glm;
    }
    glm.with_variance_groups((0..n).map(|i| usize::from(i >= a)).collect())
        .unwrap()
}

fn run(glm: Glm, exchange: Exchange, blocks: Option<Blocks>, y: &Array2<f64>) -> TestResult {
    PermutationTest {
        glm,
        exchange,
        blocks,
        tail: Tail::Both,
        n_permutations: 50_000,
        seed: 0,
        nbs: None,
    }
    .run(y.view())
    .unwrap()
}

fn mean_and_variance(x: &[f64]) -> (f64, f64) {
    let m = x.iter().sum::<f64>() / x.len() as f64;
    let ss: f64 = x.iter().map(|v| (v - m).powi(2)).sum();
    (m, ss / (x.len() - 1) as f64)
}

/// Welch's t from group means and variances.
fn welch(a: &[f64], b: &[f64]) -> f64 {
    let ((ma, va), (mb, vb)) = (mean_and_variance(a), mean_and_variance(b));
    (ma - mb) / (va / a.len() as f64 + vb / b.len() as f64).sqrt()
}

/// Share of all splits into the first `k` and the rest whose |Welch t| reaches the observed one.
fn enumerated_p(y: &[f64], k: usize) -> f64 {
    let observed = welch(&y[..k], &y[k..]).abs();
    let (mut reached, mut total) = (0, 0);
    for mask in 0u32..1 << y.len() {
        if mask.count_ones() as usize == k {
            let pick = |inside| {
                let chosen = (0..y.len()).filter(|i| (mask >> i & 1 == 1) == inside);
                chosen.map(|i| y[i]).collect::<Vec<_>>()
            };
            total += 1;
            reached += usize::from(welch(&pick(true), &pick(false)).abs() >= observed - 1e-9);
        }
    }
    f64::from(u32::try_from(reached).unwrap()) / f64::from(total)
}

#[test]
fn one_group_without_variance_still_gives_welch() {
    let y = [1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let r = run(
        two_groups(10, 5, true),
        Exchange::Permute,
        None,
        &column(&y),
    );
    assert!((r.t[0] - 18f64.sqrt()).abs() < 1e-12, "{}", r.t[0]);
    assert!((r.df[0] - 4.0).abs() < 1e-12, "{}", r.df[0]);
    assert!((r.p_parametric[0] - 0.013_235_599_563_682_72).abs() < 1e-10);
    assert!((r.p_permutation[0] - 2.0 / 252.0).abs() < 0.002);
}

#[test]
fn zero_inflated_features_match_an_enumeration_of_every_split() {
    for y in [
        [0.0, 2.0, 4.0, 6.0, 0.0, 0.0, 0.0, 2.0],
        [1.0, 2.0, 3.0, 2.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0],
        [5.0, 5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 2.0],
    ] {
        let r = run(two_groups(8, 4, true), Exchange::Permute, None, &column(&y));
        assert!(r.exhaustive);
        let want = welch(&y[..4], &y[4..]);
        assert!((r.t[0] - want).abs() < 1e-12 * want.abs(), "{y:?}");
        let p = enumerated_p(&y, 4);
        assert!(
            (r.p_permutation[0] - p).abs() < 1e-12,
            "{y:?}: {} vs {p}",
            r.p_permutation[0]
        );
    }
}

#[test]
fn group_variances_may_differ_by_any_factor() {
    for spread in [1e-3, 1e-5, 1e-6, 1e-7, 1e-9] {
        let y: Vec<f64> = [0.3, -0.8, 1.1, 0.4]
            .into_iter()
            .chain([0.5, -0.2, 0.9, -1.2].map(|v| 3.0 + spread * v))
            .collect();
        let r = run(two_groups(8, 4, true), Exchange::Permute, None, &column(&y));
        let want = welch(&y[..4], &y[4..]);
        assert!((r.t[0] - want).abs() < 1e-12 * want.abs(), "{spread}");
        assert!((r.p_permutation[0] - 2.0 / 70.0).abs() < 1e-12, "{spread}");
    }
}

#[test]
fn g_with_a_group_without_variance_is_the_limit_of_welch_anova() {
    let groups = [
        vec![1.0, 2.0, 4.0, 3.0],
        vec![2.0; 5],
        vec![5.0, 3.0, 4.5, 6.0, 4.0],
    ];
    let label: Vec<usize> = (0..3).flat_map(|g| vec![g; groups[g].len()]).collect();
    let design = Array2::from_shape_fn((14, 3), |(i, c)| f64::from(label[i] == c));
    let glm = Glm::new(design, array![[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
        .unwrap()
        .with_variance_groups(label)
        .unwrap();
    let got = glm.statistic(column(&groups.concat()).view())[0];
    // The weighted mean is the constant group's, and that group has all the weight.
    let part = |g: &Vec<f64>| {
        let (m, v) = mean_and_variance(g);
        (m - 2.0).powi(2) * g.len() as f64 / v
    };
    let between = (part(&groups[0]) + part(&groups[2])) / 2.0;
    let lambda = 1.0 + 2.0 / 8.0 * (1.0 / 3.0 + 1.0 / 4.0);
    assert!(
        (got - between / lambda).abs() < 1e-12 * got,
        "{got} vs {}",
        between / lambda
    );
}

/// The limit of Welch's ANOVA F of cell means as constant groups lose their variance, or `None`
/// if constant groups differ.
fn welch_anova_limit(groups: &[Vec<f64>]) -> Option<f64> {
    let k = groups.len() as f64;
    let stats: Vec<(f64, f64, f64)> = groups
        .iter()
        .map(|g| {
            let (m, v) = mean_and_variance(g);
            (g.len() as f64, m, v)
        })
        .collect();
    let constant: Vec<_> = stats.iter().filter(|(_, _, v)| *v == 0.0).collect();
    if constant.iter().any(|(_, m, _)| *m != constant[0].1) {
        return None;
    }
    // All the weight lies on constant groups, shared by their residual degrees of freedom
    // (each variance is the same floor over them) times size over degrees of freedom: n − 1.
    let weights: Vec<f64> = stats
        .iter()
        .map(|(n, _, v)| match (constant.is_empty(), *v == 0.0) {
            (true, _) => n / v,
            (false, true) => n * (n - 1.0),
            (false, false) => 0.0,
        })
        .collect();
    let total: f64 = weights.iter().sum();
    let centre = weights
        .iter()
        .zip(&stats)
        .map(|(w, s)| w * s.1)
        .sum::<f64>()
        / total;
    let between: f64 = stats
        .iter()
        .filter(|(_, _, v)| *v > 0.0)
        .map(|(n, m, v)| n / v * (m - centre).powi(2))
        .sum();
    let spread: f64 = weights
        .iter()
        .zip(&stats)
        .map(|(w, (n, _, _))| (1.0 - w / total).powi(2) / (n - 1.0))
        .sum();
    let s = k - 1.0;
    Some(between / s / (1.0 + 2.0 * (s - 1.0) / (s * (s + 2.0)) * spread))
}

/// Every order of the rows, by Heap's algorithm.
fn each_order(y: &mut [f64], k: usize, visit: &mut impl FnMut(&[f64])) {
    if k <= 1 {
        return visit(y);
    }
    for i in 0..k {
        each_order(y, k - 1, visit);
        y.swap(if k.is_multiple_of(2) { i } else { 0 }, k - 1);
    }
}

#[test]
fn g_of_zero_inflated_features_matches_an_enumeration() {
    for (y, sizes) in [
        (vec![1.0, 2.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![3, 3, 2]),
        (vec![1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![3, 3, 2]),
        (vec![5.0, 6.0, 8.0, 5.0, 5.0, 5.0, 5.0, 5.0], vec![4, 2, 2]),
        (
            vec![1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![2, 2, 2, 2],
        ),
    ] {
        let split = |y: &[f64]| {
            let mut rest = y;
            sizes
                .iter()
                .map(|&n| {
                    let (group, after) = rest.split_at(n);
                    rest = after;
                    group.to_vec()
                })
                .collect::<Vec<_>>()
        };
        let observed = welch_anova_limit(&split(&y)).unwrap();
        let (mut reached, mut total) = (0u32, 0u32);
        each_order(&mut y.clone(), y.len(), &mut |order| {
            total += 1;
            let g = welch_anova_limit(&split(order));
            reached += u32::from(g.is_none_or(|g| g >= observed * (1.0 - 1e-9)));
        });
        let label: Vec<usize> = (0..sizes.len()).flat_map(|g| vec![g; sizes[g]]).collect();
        let k = sizes.len();
        let design = Array2::from_shape_fn((8, k), |(i, c)| f64::from(label[i] == c));
        let contrast = Array2::from_shape_fn((k - 1, k), |(r, c)| {
            f64::from(c == r) - f64::from(c == r + 1)
        });
        let glm = Glm::new(design, contrast)
            .unwrap()
            .with_variance_groups(label)
            .unwrap();
        for scale in [1.0, 1e-12, 1e9] {
            let r = run(
                glm.clone(),
                Exchange::Permute,
                None,
                &column(&y).mapv(|v| v * scale),
            );
            assert!(
                (r.t[0] - observed).abs() < 1e-12 * observed,
                "{y:?} {sizes:?}: {} vs {observed}",
                r.t[0]
            );
            let p = f64::from(reached) / f64::from(total);
            assert!(
                r.exhaustive && (r.p_permutation[0] - p).abs() < 1e-12,
                "{y:?} {sizes:?} {scale}: {} vs {p}",
                r.p_permutation[0]
            );
        }
    }
}

#[test]
fn contrasts_of_several_rows_take_regressors_with_offsets() {
    let n = 30;
    let wave = |i: usize| ((i * 7) as f64).sin();
    let y = Array2::from_shape_fn((n, 1), |(i, _)| ((i * i) as f64).cos() + wave(i));
    let f = |offset: f64, contrast: Array2<f64>| {
        let design = Array2::from_shape_fn((n, 3), |(i, c)| match c {
            0 => 1.0,
            1 => offset + wave(i),
            _ => ((i * 3) as f64).cos(),
        });
        Glm::new(design, contrast).unwrap().statistic(y.view())[0]
    };
    // Intercept and slope both zero, whatever the offset and however the rows combine them.
    let want = f(0.0, array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    for offset in [0.0, 1e3, 1e6] {
        let got = f(offset, array![[1.0, 1.0, 0.0], [1.0, -1.0, 0.0]]);
        assert!(
            (got - want).abs() < 1e-8 * want,
            "{offset}: {got} vs {want}"
        );
    }
    let nan = array![[f64::NAN, 1.0]];
    let refused = Glm::new(Array2::ones((4, 2)), nan).unwrap_err();
    assert!(refused.to_string().contains("finite"));
}

#[test]
fn constant_features_have_no_statistic() {
    for value in [0.0, 0.1, 0.3, 1234.567, -1e6] {
        for own_variances in [false, true] {
            let y = Array2::from_elem((11, 1), value);
            let r = run(
                two_groups(11, 5, own_variances),
                Exchange::Permute,
                None,
                &y,
            );
            assert!(
                r.t[0].is_nan()
                    && r.p_parametric[0].is_nan()
                    && r.p_permutation[0].is_nan()
                    && r.p_fwer[0].is_nan(),
                "{value} {own_variances}: {r:?}"
            );
        }
    }
}

#[test]
fn constant_features_of_long_designs_have_no_statistic() {
    let n = 20_000;
    let design = Array2::from_shape_fn((n, 4), |(i, c)| match c {
        0 => 1.0,
        c => ((i * (2 * c + 1)) as f64 * 0.37).sin(),
    });
    let glm = Glm::new(design, array![[0.0, 1.0, 0.0, 0.0]]).unwrap();
    let y = Array2::from_shape_fn((n, 3), |(_, f)| [0.1, 1234.567, -0.7][f]);
    let t = glm.statistic(y.view());
    assert!(t.iter().all(|t| t.is_nan()), "{t}");
}

#[test]
fn splitting_a_group_without_residuals_does_not_change_v() {
    // Rows 0-5 share one design row and are fitted exactly; as one or two variance groups they
    // fix the same mean.
    let (n, fixed) = (16, 6);
    for level in [0.3, -0.45, 0.71, 1.9] {
        let wave = |i: usize, k: f64| {
            if i < fixed {
                level
            } else {
                (i as f64 * k).sin()
            }
        };
        let design = Array2::from_shape_fn((n, 4), |(i, c)| match c {
            0 => 1.0,
            c => wave(i, [0.0, 1.3, 0.7, 2.9][c]),
        });
        // Noise in the other rows that the design cannot explain.
        let rest = design.slice(s![fixed.., ..]);
        let noise = Array2::from_shape_fn((n - fixed, 1), |(i, _)| (i as f64 * 1.9).cos());
        let with_noise = concatenate![Axis(1), rest, noise.mapv(|v| v * v)];
        let left = Glm::new(with_noise, array![[0.0, 0.0, 0.0, 0.0, 1.0]])
            .unwrap()
            .nuisance_residuals(noise.view());
        let mut y = design.dot(&array![[2.0], [-1.0], [0.5], [0.4]]);
        y.slice_mut(s![fixed.., ..]).scaled_add(1.0, &left);

        let v = |group: &dyn Fn(usize) -> usize| {
            Glm::new(design.clone(), array![[0.0, 0.0, 0.0, 1.0]])
                .unwrap()
                .with_variance_groups((0..n).map(group).collect())
                .unwrap()
                .statistic(y.view())[0]
        };
        let one = v(&|i| usize::from(i >= fixed));
        let two = v(&|i| if i < fixed { usize::from(i < 2) } else { 2 });
        assert!(
            (one - two).abs() < 1e-12 * one.abs(),
            "{level}: {one} vs {two}"
        );
    }
}

#[test]
fn groups_that_differ_without_any_variance_are_the_most_extreme_split() {
    let y = [2.0, 2.0, 2.0, 2.0, 0.1, 0.1, 0.1, 0.1];
    for own_variances in [false, true] {
        let glm = two_groups(8, 4, own_variances);
        let r = run(glm, Exchange::Permute, None, &column(&y));
        assert!(r.t[0] > 1e9 && r.p_parametric[0] < 1e-12);
        assert!((r.p_permutation[0] - 2.0 / 70.0).abs() < 1e-12);
        assert!((r.p_fwer[0] - 2.0 / 70.0).abs() < 1e-12);
    }
}

#[test]
fn a_large_offset_does_not_split_ties() {
    let y: Vec<f64> = (0..8)
        .map(|i| if i < 4 { 5.0 } else { 0.0 } + 0.1 * f64::from(i * i).sin())
        .collect();
    for offset in [0.0, 1e5, 1e6, 1e8] {
        let shifted: Vec<f64> = y.iter().map(|v| v + offset).collect();
        for own_variances in [false, true] {
            let glm = two_groups(8, 4, own_variances);
            let r = run(glm, Exchange::Permute, None, &column(&shifted));
            assert!(
                (r.p_permutation[0] - 2.0 / 70.0).abs() < 1e-12,
                "{offset} {own_variances}: {}",
                r.p_permutation[0]
            );
        }
    }
}

#[test]
fn units_and_offsets_of_regressors_do_not_matter() {
    let n = 40;
    let wave = |i: usize| ((i * 7) as f64).sin();
    let y = Array2::from_shape_fn((n, 1), |(i, _)| {
        ((i * i) as f64).cos() + 0.3 * wave(i) + 0.5 * (i % 2) as f64
    });
    let t = |offset: f64, scale: f64, contrast: [f64; 3]| {
        let design = Array2::from_shape_fn((n, 3), |(i, c)| match c {
            0 => 1.0,
            1 => (i % 2) as f64,
            _ => offset + scale * wave(i),
        });
        let contrast = Array2::from_shape_vec((1, 3), contrast.to_vec()).unwrap();
        Glm::new(design, contrast).unwrap().statistic(y.view())[0]
    };
    for contrast in [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
        let want = t(0.0, 1.0, contrast);
        // Brain volume in mm³, time stamps in seconds, and a very small unit.
        for (offset, scale) in [(1.5e6, 1.3e5), (1.6e9, 1e3), (0.0, 1e-7)] {
            let got = t(offset, scale, contrast);
            assert!((got - want).abs() < 1e-7, "{offset}: {got} vs {want}");
        }
    }
}

#[test]
fn permutations_that_cannot_change_the_effect_are_refused() {
    let y = Array2::from_shape_fn((8, 1), |(i, _)| 3.0 + (i as f64).sin());
    let test = |glm: Glm, exchange, blocks: Option<(Vec<usize>, bool)>| {
        PermutationTest {
            glm,
            exchange,
            blocks: blocks.map(|(block, whole)| Blocks { block, whole }),
            tail: Tail::Both,
            n_permutations: 100,
            seed: 0,
            nbs: None,
        }
        .run(y.view())
    };
    let mean = || Glm::new(Array2::ones((8, 1)), array![[1.0]]).unwrap();
    let group = || two_groups(8, 4, false);
    let pairs: Vec<usize> = (0..8).map(|i| i / 2).collect();
    let (permute, flip) = (Exchange::Permute, Exchange::SignFlip);
    assert!(test(mean(), permute, None).is_err());
    assert!(
        test(group(), permute, Some((pairs.clone(), false))).is_err(),
        "an effect between blocks, permuted within them"
    );
    assert!(
        test(group(), permute, Some(((0..8).collect(), false))).is_err(),
        "blocks of one row"
    );
    assert!(test(group(), permute, None).is_ok());
    assert!(test(group(), permute, Some((pairs.clone(), true))).is_ok());
    assert!(test(mean(), flip, None).is_ok());
    assert!(test(mean(), flip, Some((pairs.clone(), true))).is_ok());
    assert!(
        test(mean(), flip, Some((pairs, false))).is_err(),
        "flipping rows one by one ignores the blocks"
    );
}
