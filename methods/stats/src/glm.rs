//! Least squares for many features sharing one design, tested by a contrast (Winkler et al. 2014).

use modewise_method::MethodError;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, concatenate, s};

/// A design matrix (observations × regressors) and a contrast (rows × regressors). One row gives
/// t, several give F. With variance groups, t becomes Aspin–Welch v and F becomes G.
///
/// Held as orthonormal columns, so results do not depend on the units or offsets of regressors.
#[derive(Debug, Clone)]
pub struct Glm {
    /// Columns for the nuisance space {Mb : Cb = 0}, then one per contrast row for the tested
    /// rest. For one row, the tested column's product with the data has the sign of the contrast.
    design: Array2<f64>,
    n_nuisance: usize,
    variance: Option<VarianceGroups>,
}

/// Groups of observations with their own error variance.
#[derive(Debug, Clone)]
struct VarianceGroups {
    group: Vec<usize>,
    /// Sum of the residual-forming matrix's diagonal over each group.
    trace: Vec<f64>,
    /// Size of each group.
    size: Vec<f64>,
    /// Per group, few rows with the same cross products as its rows of [nuisance, tested].
    rows: Vec<Array2<f64>>,
}

/// The fit of every feature.
struct Fit {
    /// Coefficients of the tested columns (contrast rows × features); 0 where only rounding.
    effect: Array2<f64>,
    /// Residual sums of squares (variance groups × features), at least the rounding floor.
    rss: Array2<f64>,
}

impl Glm {
    pub fn new(design: Array2<f64>, contrast: Array2<f64>) -> Result<Self, MethodError> {
        let (n, p) = design.dim();
        if contrast.ncols() != p || contrast.nrows() == 0 {
            return Err(MethodError::invalid(
                "contrast",
                format!(
                    "needs at least one row of {p} weights, one per regressor; got {} × {}",
                    contrast.nrows(),
                    contrast.ncols()
                ),
            ));
        }
        if n <= p {
            return Err(MethodError::invalid(
                "design",
                format!("{n} observations cannot fit {p} regressors with error left over"),
            ));
        }
        let mut basis = Vec::with_capacity(p);
        for column in design.columns() {
            let next = independent(column.to_owned(), &basis)
                .ok_or_else(|| MethodError::invalid("design", "regressors are collinear"))?;
            basis.push(next);
        }
        let q = columns(&basis, n);
        // M = QR, so Cb = (CR⁻¹)(Rb): the same contrast on the coefficients of Q.
        let r = q.t().dot(&design);
        let mut contrast = contrast;
        for mut row in contrast.rows_mut() {
            for j in 0..p {
                let known: f64 = (0..j).map(|i| row[i] * r[[i, j]]).sum();
                row[j] = (row[j] - known) / r[[j, j]];
            }
        }
        let (rows, null) = row_and_null_space(&contrast)
            .ok_or_else(|| MethodError::invalid("contrast", "rows must be linearly independent"))?;
        Ok(Self {
            design: q.dot(&concatenate![Axis(1), null, rows]),
            n_nuisance: null.ncols(),
            variance: None,
        })
    }

    /// Gives each group (0, 1, … per observation) its own error variance (Winkler et al. 2014).
    pub fn with_variance_groups(mut self, group: Vec<usize>) -> Result<Self, MethodError> {
        let n = self.n_observations();
        if group.len() != n {
            return Err(MethodError::ShapeMismatch(format!(
                "{} variance groups for {n} observations",
                group.len()
            )));
        }
        let count = group.iter().max().map_or(0, |g| g + 1);
        if count < 2 {
            return Err(MethodError::invalid(
                "variance groups",
                "need at least two; with one, use the GLM without them",
            ));
        }
        let mut variance = VarianceGroups {
            trace: Vec::with_capacity(count),
            size: Vec::with_capacity(count),
            rows: Vec::with_capacity(count),
            group,
        };
        for g in 0..count {
            let members: Vec<usize> = (0..n).filter(|&i| variance.group[i] == g).collect();
            let part = self.design.select(Axis(0), &members);
            let trace = members.len() as f64 - part.iter().map(|v| v * v).sum::<f64>();
            if trace <= 1e-9 {
                return Err(MethodError::invalid(
                    "variance groups",
                    format!(
                        "group {g} has no residual degrees of freedom (empty, or fitted exactly by the design)"
                    ),
                ));
            }
            variance.trace.push(trace);
            variance.size.push(members.len() as f64);
            variance.rows.push(compressed(&part));
        }
        self.variance = Some(variance);
        Ok(self)
    }

    pub fn n_observations(&self) -> usize {
        self.design.nrows()
    }

    /// Rows of the contrast: 1 for t or v, more for F or G.
    pub fn rank(&self) -> usize {
        self.design.ncols() - self.n_nuisance
    }

    /// "t", "F", "v" or "G".
    pub fn name(&self) -> &'static str {
        match (self.variance.is_some(), self.rank() == 1) {
            (false, true) => "t",
            (false, false) => "F",
            (true, true) => "v",
            (true, false) => "G",
        }
    }

    /// The statistic for each feature (column of `y`); NaN where the nuisance regressors explain
    /// the feature completely, such as a constant channel.
    pub fn statistic(&self, y: ArrayView2<f64>) -> Array1<f64> {
        let floor = self.rounding(y);
        let left = self.nuisance_residuals(y);
        let mut statistic = self.statistic_above(left.view(), &floor);
        for ((s, r), floor) in statistic.iter_mut().zip(left.columns()).zip(&floor) {
            if r.dot(&r) <= *floor {
                *s = f64::NAN;
            }
        }
        statistic
    }

    /// As `statistic`, with the rounding floor of the data that `y` was derived from, and 0 where
    /// nothing is left to test.
    pub(crate) fn statistic_above(&self, y: ArrayView2<f64>, floor: &Array1<f64>) -> Array1<f64> {
        let s = self.rank() as f64;
        let fit = self.fit(y, floor);
        Array1::from_shape_fn(y.ncols(), |f| {
            let effect = fit.effect.column(f);
            let explained = match &self.variance {
                None => effect.dot(&effect) * self.residual_df() / fit.rss[[0, f]],
                Some(vg) => {
                    let weights = vg.weights(fit.rss.column(f));
                    let lambda = 1.0 + 2.0 * (s - 1.0) / (s * (s + 2.0)) * vg.spread(&weights);
                    vg.weighted_effect(&weights, effect) / lambda
                }
            };
            if self.rank() == 1 {
                explained.sqrt().copysign(effect[0])
            } else {
                explained / s
            }
        })
    }

    /// Denominator degrees of freedom per feature: n − rank(M) without variance groups; with
    /// them, Welch's approximation s(s + 2) / (3 Σ), which for one contrast row and two groups
    /// is Welch–Satterthwaite.
    pub fn degrees_of_freedom(&self, y: ArrayView2<f64>) -> Array1<f64> {
        match &self.variance {
            None => Array1::from_elem(y.ncols(), self.residual_df()),
            Some(vg) => {
                let s = self.rank() as f64;
                let fit = self.fit(self.nuisance_residuals(y).view(), &self.rounding(y));
                fit.rss.map_axis(Axis(0), |rss| {
                    s * (s + 2.0) / (3.0 * vg.spread(&vg.weights(rss)))
                })
            }
        }
    }

    /// Residuals of each feature after the nuisance regressors (Freedman & Lane 1983).
    pub fn nuisance_residuals(&self, y: ArrayView2<f64>) -> Array2<f64> {
        let nuisance = self.design.slice(s![.., ..self.n_nuisance]);
        &y - &nuisance.dot(&nuisance.t().dot(&y))
    }

    /// Per feature, the sum of squares that rounding alone can leave in its residuals.
    pub(crate) fn rounding(&self, y: ArrayView2<f64>) -> Array1<f64> {
        let relative = 16.0 * f64::EPSILON * self.n_observations() as f64;
        y.map_axis(Axis(0), |c| relative.powi(2) * c.dot(&c))
    }

    /// The tested part of the design, one row per observation.
    pub(crate) fn tested(&self) -> ArrayView2<'_, f64> {
        self.design.slice(s![.., self.n_nuisance..])
    }

    fn fit(&self, y: ArrayView2<f64>, floor: &Array1<f64>) -> Fit {
        let coefficients = self.design.t().dot(&y);
        let residuals = &y - &self.design.dot(&coefficients);
        let mut effect = coefficients.slice_move(s![self.n_nuisance.., ..]);
        for (mut e, floor) in effect.columns_mut().into_iter().zip(floor) {
            if e.dot(&e) <= *floor {
                e.fill(0.0);
            }
        }
        let groups = self.variance.as_ref().map_or(1, |vg| vg.trace.len());
        let mut rss = Array2::<f64>::zeros((groups, y.ncols()));
        for (i, row) in residuals.rows().into_iter().enumerate() {
            let g = self.variance.as_ref().map_or(0, |vg| vg.group[i]);
            rss.row_mut(g).zip_mut_with(&row, |sum, r| *sum += r * r);
        }
        for mut row in rss.rows_mut() {
            // `max` would turn NaN into the floor.
            row.zip_mut_with(floor, |sum, floor| {
                if *sum < *floor {
                    *sum = *floor;
                }
            });
        }
        Fit { effect, rss }
    }

    fn residual_df(&self) -> f64 {
        (self.design.nrows() - self.design.ncols()) as f64
    }
}

impl VarianceGroups {
    /// Per group, its residual degrees of freedom over its residual sum of squares: one over
    /// its variance (Horn et al. 1975).
    fn weights(&self, rss: ArrayView1<f64>) -> Vec<f64> {
        self.trace.iter().zip(rss).map(|(t, r)| t / r).collect()
    }

    /// Σ over groups of (1 − share of the total weight)² / residual degrees of freedom.
    fn spread(&self, weights: &[f64]) -> f64 {
        let total: f64 = weights.iter().zip(&self.size).map(|(w, n)| w * n).sum();
        (0..weights.len())
            .map(|g| (1.0 - weights[g] * self.size[g] / total).powi(2) / self.trace[g])
            .sum()
    }

    /// eᵀ(C(MᵀWM)⁻¹Cᵀ)⁻¹e, computed as the weighted sum of squares of the tested effect that the
    /// nuisance regressors cannot explain. Nothing is inverted, so weights may differ by any
    /// factor, as when one group does not vary.
    fn weighted_effect(&self, weights: &[f64], effect: ArrayView1<f64>) -> f64 {
        let nuisance = self.rows[0].ncols() - effect.len();
        let mut rows: Vec<Vec<f64>> = Vec::new();
        for (part, w) in self.rows.iter().zip(weights) {
            let scale = w.sqrt();
            for row in part.rows() {
                let (z, u) = row.split_at(Axis(0), nuisance);
                let mut scaled: Vec<f64> = z.iter().map(|v| v * scale).collect();
                scaled.push(u.dot(&effect) * scale);
                rows.push(scaled);
            }
        }
        unexplained(rows)
    }
}

/// Sum of squares left of the last column after least squares on the others, by Householder
/// reflections with sorted rows and column pivoting, which stay accurate for rows of very
/// different size (Cox & Higham 1998).
fn unexplained(mut a: Vec<Vec<f64>>) -> f64 {
    let size = |row: &Vec<f64>| row.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    a.sort_by(|x, y| size(y).total_cmp(&size(x)));
    let last = a[0].len() - 1;
    let steps = last.min(a.len());
    for k in 0..steps {
        let norm2 = |a: &[Vec<f64>], j: usize| a[k..].iter().map(|r| r[j] * r[j]).sum::<f64>();
        let pivot = (k..last)
            .max_by(|&i, &j| norm2(&a, i).total_cmp(&norm2(&a, j)))
            .unwrap_or(k);
        for row in &mut a {
            row.swap(k, pivot);
        }
        let norm = norm2(&a, k).sqrt();
        if norm == 0.0 {
            return a[k..].iter().map(|r| r[last] * r[last]).sum();
        }
        let mut v: Vec<f64> = a[k..].iter().map(|r| r[k]).collect();
        v[0] += norm.copysign(v[0]);
        let vv: f64 = v.iter().map(|x| x * x).sum();
        for j in k + 1..=last {
            let along: f64 = v.iter().zip(&a[k..]).map(|(x, r)| x * r[j]).sum();
            for (x, row) in v.iter().zip(&mut a[k..]) {
                row[j] -= 2.0 * along / vv * x;
            }
        }
    }
    a[steps..].iter().map(|r| r[last] * r[last]).sum()
}

/// As few rows as the rank of `part`, with the same cross products.
fn compressed(part: &Array2<f64>) -> Array2<f64> {
    let mut basis = Vec::new();
    for column in part.columns() {
        basis.extend(independent(column.to_owned(), &basis));
    }
    let rows = columns(&basis, part.nrows()).t().dot(part);
    // Exact zeros where a direction is absent, so that no weight can magnify rounding.
    rows.mapv(|v| if v.abs() < 1e-13 { 0.0 } else { v })
}

/// The unit vector along the part of `v` orthogonal to an orthonormal `basis` (Gram–Schmidt,
/// twice); `None` if `v` is in its span.
fn independent(mut v: Array1<f64>, basis: &[Array1<f64>]) -> Option<Array1<f64>> {
    let scale = v.dot(&v).sqrt();
    for _ in 0..2 {
        for b in basis {
            let along = v.dot(b);
            v.scaled_add(-along, b);
        }
    }
    let norm = v.dot(&v).sqrt();
    (norm > 1e-10 * scale).then(|| v / norm)
}

fn columns(vectors: &[Array1<f64>], len: usize) -> Array2<f64> {
    Array2::from_shape_fn((len, vectors.len()), |(i, c)| vectors[c][i])
}

/// Orthonormal bases (as columns) of the rows of C and of the vectors b with Cb = 0; `None` when
/// the rows are linearly dependent.
fn row_and_null_space(contrast: &Array2<f64>) -> Option<(Array2<f64>, Array2<f64>)> {
    let p = contrast.ncols();
    let mut basis: Vec<Array1<f64>> = Vec::new();
    for row in contrast.rows() {
        let next = independent(row.to_owned(), &basis)?;
        basis.push(next);
    }
    let rows = basis.len();
    for j in 0..p {
        if basis.len() == p {
            break;
        }
        let unit = Array1::from_shape_fn(p, |k| f64::from(k == j));
        basis.extend(independent(unit, &basis));
    }
    Some((columns(&basis[..rows], p), columns(&basis[rows..], p)))
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    fn tested(j: usize, p: usize) -> Array2<f64> {
        Array2::from_shape_fn((1, p), |(_, k)| f64::from(k == j))
    }

    #[test]
    fn rejections() {
        let collinear = array![[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]];
        assert!(Glm::new(collinear, tested(1, 2)).is_err());
        assert!(
            Glm::new(Array2::ones((2, 2)), tested(0, 2)).is_err(),
            "no error degrees of freedom"
        );
        assert!(Glm::new(Array2::ones((4, 1)), tested(1, 2)).is_err());
        assert!(Glm::new(Array2::ones((4, 1)), Array2::zeros((0, 1))).is_err());
        let design = array![[1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 0.5]];
        assert!(
            Glm::new(design.clone(), array![[0.0, 1.0], [0.0, 2.0]]).is_err(),
            "dependent contrast rows"
        );
        assert!(Glm::new(design.clone(), array![[0.0, 0.0]]).is_err());
        let glm = Glm::new(design, tested(1, 2)).unwrap();
        assert!(glm.clone().with_variance_groups(vec![0; 4]).is_err());
        assert!(
            glm.clone().with_variance_groups(vec![0; 5]).is_err(),
            "one group"
        );
        assert!(
            glm.with_variance_groups(vec![0, 0, 0, 0, 2]).is_err(),
            "group 1 is empty"
        );
    }

    #[test]
    fn one_sample_t_by_hand() {
        let y = array![[1.0], [2.0], [3.0], [6.0]];
        let glm = Glm::new(Array2::ones((4, 1)), array![[1.0]]).unwrap();
        // mean 3, sd sqrt(14/3), t = 3 / (sd / 2).
        let expected = 3.0 / ((14.0f64 / 3.0).sqrt() / 2.0);
        assert!((glm.statistic(y.view())[0] - expected).abs() < 1e-12);
        assert_eq!(glm.nuisance_residuals(y.view()), y);
        assert_eq!(glm.degrees_of_freedom(y.view())[0], 3.0);
        assert_eq!((glm.n_observations(), glm.rank(), glm.name()), (4, 1, "t"));
    }

    #[test]
    fn null_space_is_orthogonal_to_the_contrast() {
        let c = array![[0.0, 1.0, -1.0, 0.0], [1.0, 1.0, 0.0, 0.0]];
        let (_, n) = row_and_null_space(&c).unwrap();
        assert_eq!(n.dim(), (4, 2));
        assert!(c.dot(&n).iter().all(|v| v.abs() < 1e-14));
        assert!(
            (&n.t().dot(&n) - &Array2::<f64>::eye(2))
                .iter()
                .all(|v| v.abs() < 1e-14)
        );
    }

    #[test]
    fn f_of_one_row_is_t_squared_and_names_follow_the_test() {
        let design = array![
            [1.0, 0.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [1.0, 0.5],
            [1.0, 0.2]
        ];
        let y = array![[1.0], [2.5], [0.7], [3.0], [1.9], [1.1]];
        let t = Glm::new(design.clone(), tested(1, 2)).unwrap();
        let f = Glm::new(design.clone(), array![[0.0, 1.0], [1.0, 0.0]]).unwrap();
        assert_eq!((f.name(), f.rank()), ("F", 2));
        let groups = vec![0, 0, 0, 1, 1, 1];
        let v = t.clone().with_variance_groups(groups.clone()).unwrap();
        let g = f.with_variance_groups(groups).unwrap();
        assert_eq!((v.name(), g.name()), ("v", "G"));
        assert!(v.degrees_of_freedom(y.view())[0] > 0.0);
        let scaled = Glm::new(design, array![[0.0, 2.0]]).unwrap();
        assert!(
            (scaled.statistic(y.view())[0].powi(2) - t.statistic(y.view())[0].powi(2)).abs()
                < 1e-12,
            "scaling a contrast does not change t²"
        );
    }
}
