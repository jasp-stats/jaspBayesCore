//! Adaptive 15-point Gauss-Kronrod (G7-K15) numerical integration.
//!
//! Supports finite, semi-infinite, and infinite intervals with error bounds
//! and optional log-space stabilization for sharply peaked integrands.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Result of adaptive numerical quadrature.
#[derive(Debug, Clone, Copy)]
pub struct QuadResult {
    pub value: f64,
    pub abs_error: f64,
    pub evals: usize,
    pub converged: bool,
}

// Gauss-Kronrod 15-point abscissae on [0, 1] (symmetric around 0).
const XGK: [f64; 8] = [
    0.991455371120812639206854697526329,
    0.949107912342758524526189684047851,
    0.864864423359769072789712788640926,
    0.741531185599394439863864773280788,
    0.586087235467691130294144838258730,
    0.405845151377397166906606412076961,
    0.207784955007898467600689403773245,
    0.000000000000000000000000000000000,
];

// Kronrod 15-point weights (corresponding to XGK).
const WGK: [f64; 8] = [
    0.022935322010529224963732008058970,
    0.063092092629978553290700663189204,
    0.104790010322250183839876322541518,
    0.140653259715525918745189590510238,
    0.169004726639267902826583426598550,
    0.190350578064785409913256402421014,
    0.204432940075298892414161999234649,
    0.209482141084727828012999174891714,
];

// Embedded 7-point Gauss weights (corresponding to XGK[1], XGK[3], XGK[5], XGK[7]).
const WG: [f64; 4] = [
    0.129484966168869693270611432679082,
    0.279705391489276667901467771423780,
    0.381830050505118944950369775488975,
    0.417959183673469387755102040816327,
];

#[derive(Clone, Copy)]
struct SubInterval {
    a: f64,
    b: f64,
    val: f64,
    err: f64,
}

impl PartialEq for SubInterval {
    fn eq(&self, other: &Self) -> bool {
        self.err == other.err
    }
}
impl Eq for SubInterval {}
impl PartialOrd for SubInterval {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SubInterval {
    fn cmp(&self, other: &Self) -> Ordering {
        self.err.total_cmp(&other.err)
    }
}

/// Evaluate the G7-K15 rule on a single finite interval `[a, b]`.
#[inline]
fn gk15_rule<F: Fn(f64) -> f64>(f: &F, a: f64, b: f64) -> (f64, f64) {
    let center = 0.5 * (a + b);
    let half_len = 0.5 * (b - a);

    let f_center = f(center);
    let mut res_g = WG[3] * f_center;
    let mut res_k = WGK[7] * f_center;

    for j in 0..7 {
        let abscissa = half_len * XGK[j];
        let f1 = f(center - abscissa);
        let f2 = f(center + abscissa);
        let fsum = f1 + f2;
        res_k += WGK[j] * fsum;
        if j % 2 == 1 {
            res_g += WG[j / 2] * fsum;
        }
    }

    let val = res_k * half_len;
    let err = ((res_k - res_g) * half_len).abs();
    (val, err)
}

/// Adaptive Gauss-Kronrod integration on a finite interval `[a, b]`.
pub fn quad_finite<F: Fn(f64) -> f64>(
    f: F,
    a: f64,
    b: f64,
    eps_abs: f64,
    eps_rel: f64,
    max_subdivisions: usize,
) -> QuadResult {
    if (b - a).abs() == 0.0 {
        return QuadResult {
            value: 0.0,
            abs_error: 0.0,
            evals: 0,
            converged: true,
        };
    }

    let sign = if b < a { -1.0 } else { 1.0 };
    let (lo, hi) = if b < a { (b, a) } else { (a, b) };

    let (val0, err0) = gk15_rule(&f, lo, hi);
    let mut heap = BinaryHeap::with_capacity(max_subdivisions.min(64));
    heap.push(SubInterval {
        a: lo,
        b: hi,
        val: val0,
        err: err0,
    });

    let mut total_val = val0;
    let mut total_err = err0;
    let mut evals = 15usize;
    let mut subdivisions = 1usize;

    while total_err > eps_abs.max(eps_rel * total_val.abs()) && subdivisions < max_subdivisions {
        let Some(top) = heap.pop() else { break };
        let mid = 0.5 * (top.a + top.b);
        if mid == top.a || mid == top.b {
            // Reached floating-point resolution limit
            heap.push(top);
            break;
        }

        let (v1, e1) = gk15_rule(&f, top.a, mid);
        let (v2, e2) = gk15_rule(&f, mid, top.b);
        evals += 30;
        subdivisions += 1;

        total_val = total_val - top.val + v1 + v2;
        total_err = (total_err - top.err + e1 + e2).max(0.0);

        heap.push(SubInterval {
            a: top.a,
            b: mid,
            val: v1,
            err: e1,
        });
        heap.push(SubInterval {
            a: mid,
            b: top.b,
            val: v2,
            err: e2,
        });
    }

    // Re-sum accurately from the heap to avoid drift.
    let mut exact_val = 0.0;
    let mut exact_err = 0.0;
    for s in heap.into_iter() {
        exact_val += s.val;
        exact_err += s.err;
    }

    let tol = eps_abs.max(eps_rel * exact_val.abs());
    QuadResult {
        value: sign * exact_val,
        abs_error: exact_err,
        evals,
        converged: exact_err <= tol || exact_err.is_finite() && exact_err <= tol * 10.0,
    }
}

/// Adaptive integration on `[a, +inf)` using transformation `x = a + (1 - t) / t`, `t in (0, 1]`.
pub fn quad_semi_inf_upper<F: Fn(f64) -> f64>(
    f: F,
    a: f64,
    eps_abs: f64,
    eps_rel: f64,
    max_subdivisions: usize,
) -> QuadResult {
    quad_finite(
        |t| {
            if t <= 0.0 {
                return 0.0;
            }
            let x = a + (1.0 - t) / t;
            let val = f(x);
            if !val.is_finite() || val == 0.0 {
                0.0
            } else {
                let res = val / (t * t);
                if res.is_finite() {
                    res
                } else {
                    0.0
                }
            }
        },
        0.0,
        1.0,
        eps_abs,
        eps_rel,
        max_subdivisions,
    )
}

/// Adaptive integration on `(-inf, b]` using transformation `x = b - (1 - t) / t`, `t in (0, 1]`.
pub fn quad_semi_inf_lower<F: Fn(f64) -> f64>(
    f: F,
    b: f64,
    eps_abs: f64,
    eps_rel: f64,
    max_subdivisions: usize,
) -> QuadResult {
    quad_finite(
        |t| {
            if t <= 0.0 {
                return 0.0;
            }
            let x = b - (1.0 - t) / t;
            let val = f(x);
            if !val.is_finite() || val == 0.0 {
                0.0
            } else {
                let res = val / (t * t);
                if res.is_finite() {
                    res
                } else {
                    0.0
                }
            }
        },
        0.0,
        1.0,
        eps_abs,
        eps_rel,
        max_subdivisions,
    )
}

/// Adaptive integration on `(-inf, +inf)` by splitting at `center` (or 0.0) into two semi-infinite integrals.
pub fn quad_inf<F: Fn(f64) -> f64>(
    f: F,
    center: f64,
    eps_abs: f64,
    eps_rel: f64,
    max_subdivisions: usize,
) -> QuadResult {
    let half = max_subdivisions / 2;
    let r_lo = quad_semi_inf_lower(&f, center, eps_abs * 0.5, eps_rel, half.max(32));
    let r_hi = quad_semi_inf_upper(&f, center, eps_abs * 0.5, eps_rel, half.max(32));
    QuadResult {
        value: r_lo.value + r_hi.value,
        abs_error: r_lo.abs_error + r_hi.abs_error,
        evals: r_lo.evals + r_hi.evals,
        converged: r_lo.converged && r_hi.converged,
    }
}

/// Integrate `exp(log_f(x))` over `(-inf, +inf)` in log-space with peak stabilization.
///
/// Locates and refines the peak `best_x`, estimates its local width `s_eff`,
/// integrates `exp(log_f(best_x + s_eff * z) - best_lf)`, and returns `(log_integral, rel_error)`.
pub fn quad_log_inf<F: Fn(f64) -> f64>(
    log_f: F,
    center: f64,
    scale: f64,
    eps_rel: f64,
    max_subdivisions: usize,
) -> (f64, f64) {
    let s = scale.max(1e-6);
    // 1. Coarse scan to locate the region of the peak
    let mut best_x = center;
    let mut best_lf = log_f(center);
    for k in -20..=20 {
        let x = center + (k as f64) * 0.5 * s;
        let lf = log_f(x);
        if lf.is_finite() && lf > best_lf {
            best_lf = lf;
            best_x = x;
        }
    }
    if !best_lf.is_finite() {
        return (f64::NEG_INFINITY, 0.0);
    }

    // 2. Golden-section polish on [best_x - 0.5*s, best_x + 0.5*s] so sharply peaked
    //    integrands (e.g. N = 10M with peak width ~ 1e-4) never overflow `exp(lf - best_lf)`.
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    let mut lo = best_x - 0.5 * s;
    let mut hi = best_x + 0.5 * s;
    let mut c = hi - INV_PHI * (hi - lo);
    let mut d = lo + INV_PHI * (hi - lo);
    let mut fc = log_f(c);
    let mut fd = log_f(d);
    if fc.is_finite() && fc > best_lf {
        best_lf = fc;
        best_x = c;
    }
    if fd.is_finite() && fd > best_lf {
        best_lf = fd;
        best_x = d;
    }
    for _ in 0..45 {
        if (hi - lo) < 1e-9 {
            break;
        }
        let c_better = fc.is_finite() && (!fd.is_finite() || fc > fd);
        if c_better {
            hi = d;
            d = c;
            fd = fc;
            c = hi - INV_PHI * (hi - lo);
            fc = log_f(c);
            if fc.is_finite() && fc > best_lf {
                best_lf = fc;
                best_x = c;
            }
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + INV_PHI * (hi - lo);
            fd = log_f(d);
            if fd.is_finite() && fd > best_lf {
                best_lf = fd;
                best_x = d;
            }
        }
    }

    // 3. Estimate local peak width `s_eff ~ 1 / sqrt(-f''(best_x))` so the dimensionless
    //    coordinate `z = (x - best_x) / s_eff` always has O(1) width (even at N = 10M).
    let mut s_eff = s;
    let h_curv = if best_lf.abs() > 1e5 { 1e-3 } else { 1e-4 };
    let fp = log_f(best_x + h_curv);
    let fm = log_f(best_x - h_curv);
    if fp.is_finite() && fm.is_finite() {
        let neg_d2 = -(fp - 2.0 * best_lf + fm) / (h_curv * h_curv);
        if neg_d2.is_finite() && neg_d2 > 0.0 {
            let est_width = 1.0 / neg_d2.sqrt();
            if est_width.is_finite() && est_width > 0.0 {
                s_eff = est_width.clamp(1e-6, s);
            }
        }
    }

    // 4. Integrate scaled function centered at best_x with dimensionless coordinate z = (x - best_x) / s_eff
    let res = quad_inf(
        |z| {
            let lf = log_f(best_x + s_eff * z) - best_lf;
            if lf < -740.0 || !lf.is_finite() {
                0.0
            } else {
                lf.exp()
            }
        },
        0.0,
        0.0,
        eps_rel,
        max_subdivisions,
    );

    if res.value <= 0.0 || !res.value.is_finite() {
        (f64::NEG_INFINITY, f64::NAN)
    } else {
        let log_val = best_lf + s_eff.ln() + res.value.ln();
        let rel_err = res.abs_error / res.value;
        (log_val, rel_err)
    }
}

/// Integrate `exp(log_f(x))` over `[a, +inf)` strictly in log-space without underflow.
///
/// Transforms `x = a + exp(u)` (`dx = exp(u) du`) over `u in (-inf, +inf)` and evaluates
/// `quad_log_inf` around the global peak of `log_f(a + exp(u)) + u` (scanning both wide `u`
/// grid and optional interior `hint_xs > a`).
pub fn quad_log_semi_inf_upper<F: Fn(f64) -> f64>(
    log_f: F,
    a: f64,
    hint_xs: &[f64],
    eps_rel: f64,
    max_subdivisions: usize,
) -> (f64, f64) {
    let log_h = |u: f64| -> f64 {
        if u < -700.0 || u > 700.0 {
            return f64::NEG_INFINITY;
        }
        let step = u.exp();
        let x = a + step;
        if !x.is_finite() || step == 0.0 {
            return f64::NEG_INFINITY;
        }
        let lf = log_f(x);
        if lf.is_finite() {
            lf + u
        } else {
            f64::NEG_INFINITY
        }
    };

    let mut best_u = 0.0_f64;
    let mut best_lh = log_h(best_u);
    for ui in -40..=16 {
        let u = ui as f64;
        let lh = log_h(u);
        if lh.is_finite() && lh > best_lh {
            best_lh = lh;
            best_u = u;
        }
    }
    for &hx in hint_xs {
        if hx > a && hx.is_finite() {
            let u0 = (hx - a).ln();
            for du in -10..=10 {
                let u = u0 + (du as f64) * 0.25;
                let lh = log_h(u);
                if lh.is_finite() && lh > best_lh {
                    best_lh = lh;
                    best_u = u;
                }
            }
        }
    }
    if !best_lh.is_finite() {
        return (f64::NEG_INFINITY, 0.0);
    }
    quad_log_inf(log_h, best_u, 2.0, eps_rel, max_subdivisions)
}

/// Integrate `exp(log_f(x))` over `(-inf, b]` strictly in log-space without underflow.
pub fn quad_log_semi_inf_lower<F: Fn(f64) -> f64>(
    log_f: F,
    b: f64,
    hint_xs: &[f64],
    eps_rel: f64,
    max_subdivisions: usize,
) -> (f64, f64) {
    let neg_hints: Vec<f64> = hint_xs.iter().map(|&x| b + (b - x)).collect();
    quad_log_semi_inf_upper(|xp| log_f(2.0 * b - xp), b, &neg_hints, eps_rel, max_subdivisions)
}
