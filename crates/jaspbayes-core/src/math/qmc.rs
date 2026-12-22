//! Randomized Quasi-Monte Carlo (RQMC) low-discrepancy sequences.
//!
//! Uses a Cranley-Patterson randomly shifted Halton sequence over prime bases.
//! For dimensions `d <= 32`, RQMC typically cuts importance-sampling variance
//! by 10x-50x compared to plain pseudo-random draws, while remaining strictly
//! unbiased and providing valid replicate-based standard errors.

use std::sync::OnceLock;
use rand::Rng;

/// Precompute first 512 primes so high-dimensional RQMC never wraps bases (eliminating
/// 1D-diagonal projection collapse for `m >= 32` effect blocks).
fn primes_table() -> &'static [u64] {
    static PRIMES: OnceLock<Vec<u64>> = OnceLock::new();
    PRIMES.get_or_init(|| {
        let mut primes = Vec::with_capacity(512);
        let mut cand = 2u64;
        while primes.len() < 512 {
            let mut is_prime = true;
            for &p in &primes {
                if p * p > cand {
                    break;
                }
                if cand % p == 0 {
                    is_prime = false;
                    break;
                }
            }
            if is_prime {
                primes.push(cand);
            }
            cand += if cand == 2 { 1 } else { 2 };
        }
        primes
    })
}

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
// @method: num-qmc-halton
#[inline]
pub fn shifted_halton_point(index: u64, shifts: &[f64], out: &mut [f64]) {
    let idx = index + 1;
    let primes = primes_table();
    for (d, (o, &shift)) in out.iter_mut().zip(shifts.iter()).enumerate() {
        let base = if d < primes.len() {
            primes[d]
        } else {
            // Dynamically continue odd prime search only for extreme dim > 512
            let mut p = *primes.last().unwrap() + 2;
            let mut extra = d - primes.len();
            loop {
                let mut is_prime = true;
                for &q in primes {
                    if q * q > p {
                        break;
                    }
                    if p % q == 0 {
                        is_prime = false;
                        break;
                    }
                }
                if is_prime {
                    if extra == 0 {
                        break p;
                    }
                    extra -= 1;
                }
                p += 2;
            }
        };
        let u = (radical_inverse(idx, base) + shift).fract();
        // Clamp away from exact 0/1 for safe inverse-CDF transforms
        *o = u.clamp(1e-15, 1.0 - 1e-15);
    }
}

/// Draw random Cranley-Patterson shifts in `[0, 1)^dim`.
pub fn random_shifts<R: Rng>(dim: usize, rng: &mut R) -> Vec<f64> {
    (0..dim).map(|_| rng.gen::<f64>()).collect()
}
