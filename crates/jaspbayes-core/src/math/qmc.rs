//! Randomized Quasi-Monte Carlo (RQMC) low-discrepancy sequences.
//!
//! Uses a Cranley-Patterson randomly shifted Halton sequence over prime bases.
//! For dimensions `d <= 32`, RQMC typically cuts importance-sampling variance
//! by 10x-50x compared to plain pseudo-random draws, while remaining strictly
//! unbiased and providing valid replicate-based standard errors.

use rand::Rng;

const PRIMES: [u64; 32] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131,
];

/// Radical inverse of `index` in base `base`.
#[inline]
fn radical_inverse(mut index: u64, base: u64) -> f64 {
    let mut f = 1.0;
    let mut r = 0.0;
    let inv_base = 1.0 / (base as f64);
    while index > 0 {
        f *= inv_base;
        r += f * ((index % base) as f64);
        index /= base;
    }
    r
}

/// Generate a single Cranley-Patterson shifted Halton point in `(0, 1)^dim`.
#[inline]
pub fn shifted_halton_point(index: u64, shifts: &[f64], out: &mut [f64]) {
    let idx = index + 1;
    for (d, (o, &shift)) in out.iter_mut().zip(shifts.iter()).enumerate() {
        let base = PRIMES[d % PRIMES.len()];
        let u = (radical_inverse(idx, base) + shift).fract();
        // Clamp away from exact 0/1 for safe inverse-CDF transforms
        *o = u.clamp(1e-15, 1.0 - 1e-15);
    }
}

/// Draw random Cranley-Patterson shifts in `[0, 1)^dim`.
pub fn random_shifts<R: Rng>(dim: usize, rng: &mut R) -> Vec<f64> {
    (0..dim).map(|_| rng.gen::<f64>()).collect()
}
