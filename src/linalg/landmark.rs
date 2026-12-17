//! A single three-coordinate elimination kernel for survey and automatic graphs.
//! Each graph chooses damping and global storage. Neither has to materialize W V⁻¹.

type Vector = [f64; 3];

#[inline]
fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Row-major V⁻¹. Keep all entries for the survey pseudoinverse, whose
/// mirrored entries can differ by a rounding bit after eigendecomposition.
#[derive(Clone, Copy)]
pub(crate) struct LandmarkInverse(pub [f64; 9]);

/// One row of W V⁻¹. The index is in the reduced global system.
#[derive(Clone, Copy)]
pub(crate) struct ReducedRow {
    pub column: usize,
    weights: Vector,
}

impl ReducedRow {
    /// Corresponding entry of W V⁻¹ Wᵀ.
    #[inline]
    pub fn contribution(self, other: Vector) -> f64 {
        dot(self.weights, other)
    }
}

impl LandmarkInverse {
    #[inline]
    pub fn from_upper([xx, xy, xz, yy, yz, zz]: [f64; 6]) -> Self {
        Self([xx, xy, xz, xy, yy, yz, xz, yz, zz])
    }

    #[inline]
    pub fn apply(&self, v: Vector) -> Vector {
        std::array::from_fn(|k| {
            let i = 3 * k;
            dot([self.0[i], self.0[i + 1], self.0[i + 2]], v)
        })
    }

    #[inline]
    pub fn weight(&self, w: Vector) -> Vector {
        std::array::from_fn(|k| w[0] * self.0[k] + w[1] * self.0[k + 3] + w[2] * self.0[k + 6])
    }

    /// Subtract W V⁻¹ g while streaming the matching rows to the matrix
    /// accumulator. Keep incoming column order for deterministic reductions.
    #[inline]
    pub fn eliminate(
        &self,
        couplings: impl IntoIterator<Item = (usize, Vector)>,
        gradient: Vector,
        mut rhs: Option<&mut [f64]>,
        mut accumulate: impl FnMut(usize, ReducedRow),
    ) {
        for (i, (column, w)) in couplings.into_iter().enumerate() {
            let row = ReducedRow { column, weights: self.weight(w) };
            if let Some(b) = rhs.as_deref_mut() {
                b[column] -= row.contribution(gradient);
            }
            accumulate(i, row);
        }
    }

    /// V⁻¹ (rhs − Wᵀ global). The optimizer passes −g and the covariance
    /// operator passes the point components of the measurement gradient.
    #[inline]
    pub fn recover(
        &self,
        mut rhs: Vector,
        couplings: impl IntoIterator<Item = (usize, Vector)>,
        global: &[f64],
    ) -> Vector {
        for (column, w) in couplings {
            let delta = global[column];
            for k in 0..3 {
                rhs[k] -= w[k] * delta;
            }
        }
        self.apply(rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::LandmarkInverse;

    #[test]
    fn split_and_indexed_tracks_produce_identical_reduction_and_recovery() {
        // Non-contiguous global indices exercise the order used by bundle adjustment.
        let columns = [3, 0, 2];
        let cross = [[1., 1., 0.], [-1., 2., 1.], [0., 0., 2.]];
        let indexed: Vec<_> = columns.into_iter().zip(cross).collect();
        let inverse = LandmarkInverse::from_upper([2., 1., 0., 3., 1., 2.]);
        let g = [1., 2., -1.];
        let mut rhs = [0.; 4];
        let mut matrix = [[0.; 4]; 4];
        inverse.eliminate(columns.into_iter().zip(cross), g, Some(&mut rhs), |_, row| {
            for &(j, w) in &indexed {
                matrix[row.column][j] -= row.contribution(w);
            }
        });
        let mut covariance = [[0.; 4]; 4];
        inverse.eliminate(indexed.iter().copied(), g, None, |i, row| {
            for &(j, w) in &indexed[i..] {
                covariance[row.column][j] -= row.contribution(w);
                covariance[j][row.column] = covariance[row.column][j];
            }
        });
        assert_eq!(matrix, covariance);
        // W V⁻¹ g, W V⁻¹ Wᵀ and V⁻¹ (g − Wᵀ δ) evaluated by hand.
        assert_eq!(rhs, [-8., 0., 0., -10.]);
        assert_eq!(matrix[3], [-6., 0., -2., -7.]);
        let step = [1., 0., 1., 1.];
        let recovered = inverse.recover(g, indexed.iter().copied(), &step);
        assert_eq!(recovered, inverse.recover(g, columns.into_iter().zip(cross), &step));
        assert_eq!(recovered, [1., -6., -9.]);
    }
}
