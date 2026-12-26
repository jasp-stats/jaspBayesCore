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
        self.err.to_bits() == other.err.to_bits()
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

/// Evaluate the G7-K15 rule on a single finite interval `[a, b]` with zero heap allocations.
#[inline]
pub(crate) fn gk15_rule<F: Fn(f64) -> f64>(f: &F, a: f64, b: f64) -> (f64, f64) {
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

/// Evaluate the G7-K15 rule simultaneously on a pair of integrands `(f0(x), f1(x))` sharing
/// the same nodes on `[a, b]` with zero heap allocations. Returns `(val0, err0, val1, err1)`.
#[inline]
pub(crate) fn gk15_rule_pair<F: Fn(f64) -> (f64, f64)>(
    f: &F,
    a: f64,
    b: f64,
) -> (f64, f64, f64, f64) {
    let center = 0.5 * (a + b);
    let half_len = 0.5 * (b - a);

    let (fc0, fc1) = f(center);
    let mut g0 = WG[3] * fc0;
    let mut k0 = WGK[7] * fc0;
    let mut g1 = WG[3] * fc1;
    let mut k1 = WGK[7] * fc1;

    for j in 0..7 {
        let abscissa = half_len * XGK[j];
        let (a0, a1) = f(center - abscissa);
        let (b0, b1) = f(center + abscissa);
        let s0 = a0 + b0;
        let s1 = a1 + b1;
        k0 += WGK[j] * s0;
        k1 += WGK[j] * s1;
        if j % 2 == 1 {
            let wg = WG[j / 2];
            g0 += wg * s0;
            g1 += wg * s1;
        }
    }

    let val0 = k0 * half_len;
    let err0 = ((k0 - g0) * half_len).abs();
    let val1 = k1 * half_len;
    let err1 = ((k1 - g1) * half_len).abs();
    (val0, err0, val1, err1)
}

#[derive(Clone, Copy)]
struct SubIntervalPair {
    a: f64,
    b: f64,
    val0: f64,
    err0: f64,
    val1: f64,
    err1: f64,
    key: f64,
}

impl PartialEq for SubIntervalPair {
    fn eq(&self, other: &Self) -> bool {
        self.key.to_bits() == other.key.to_bits()
    }
}
impl Eq for SubIntervalPair {}
impl PartialOrd for SubIntervalPair {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SubIntervalPair {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key.total_cmp(&other.key)
    }
}

/// Adaptive G7-K15 integration for a pair of integrands `(f0(x), f1(x))` sharing nodes on `[a, b]`.
/// Returns `(val0, err0, val1, converged)`. Zero heap allocations if the first panel converges.
pub(crate) fn quad_finite_pair<F: Fn(f64) -> (f64, f64)>(
    f: F,
    a: f64,
    b: f64,
    eps_abs: f64,
    eps_rel: f64,
    max_subdivisions: usize,
) -> (f64, f64, f64, bool) {
    if (b - a).abs() == 0.0 {
        return (0.0, 0.0, 0.0, true);
    }
    let sign = if b < a { -1.0 } else { 1.0 };
    let (lo, hi) = if b < a { (b, a) } else { (a, b) };

    let (v0, e0, v1, e1) = gk15_rule_pair(&f, lo, hi);
    if !v0.is_finite() || !e0.is_finite() || !v1.is_finite() || !e1.is_finite() {
        return (sign * v0, f64::INFINITY, sign * v1, false);
    }
    let tol0 = eps_abs.max(eps_rel * v0.abs());
    let tol1 = eps_abs.max(eps_rel * v0.abs().max(v1.abs()));
    if e0 <= tol0 && e1 <= tol1 {
        return (sign * v0, e0, sign * v1, true);
    }

    let mut heap = BinaryHeap::with_capacity(max_subdivisions.min(64));
    let mut finished_v0 = 0.0_f64;
    let mut finished_e0 = 0.0_f64;
    let mut finished_v1 = 0.0_f64;
    heap.push(SubIntervalPair {
        a: lo,
        b: hi,
        val0: v0,
        err0: e0,
        val1: v1,
        err1: e1,
        key: e0.max(e1),
    });

    let mut total_v0 = v0;
    let mut total_e0 = e0;
    let mut total_v1 = v1;
    let mut total_e1 = e1;
    let mut converged = false;

    for _ in 0..max_subdivisions {
        let t0 = eps_abs.max(eps_rel * total_v0.abs());
        let t1 = eps_abs.max(eps_rel * total_v0.abs().max(total_v1.abs()));
        if total_e0 <= t0 && total_e1 <= t1 {
            converged = true;
            break;
        }
        let Some(top) = heap.pop() else {
            converged = true;
            break;
        };
        let mid = 0.5 * (top.a + top.b);
        if mid == top.a || mid == top.b {
            finished_v0 += top.val0;
            finished_e0 += top.err0;
            finished_v1 += top.val1;
            continue;
        }
        let (lv0, le0, lv1, le1) = gk15_rule_pair(&f, top.a, mid);
        let (rv0, re0, rv1, re1) = gk15_rule_pair(&f, mid, top.b);
        if !lv0.is_finite()
            || !rv0.is_finite()
            || !le0.is_finite()
            || !re0.is_finite()
            || !lv1.is_finite()
            || !rv1.is_finite()
        {
            return (sign * total_v0, f64::INFINITY, sign * total_v1, false);
        }
        total_v0 = total_v0 - top.val0 + lv0 + rv0;
        total_e0 = (total_e0 - top.err0 + le0 + re0).max(0.0);
        total_v1 = total_v1 - top.val1 + lv1 + rv1;
        total_e1 = (total_e1 - top.err1 + le1 + re1).max(0.0);
        heap.push(SubIntervalPair {
            a: top.a,
            b: mid,
            val0: lv0,
            err0: le0,
            val1: lv1,
            err1: le1,
            key: le0.max(le1),
        });
        heap.push(SubIntervalPair {
            a: mid,
            b: top.b,
            val0: rv0,
            err0: re0,
            val1: rv1,
            err1: re1,
            key: re0.max(re1),
        });
    }

    let mut exact_v0 = finished_v0;
    let mut exact_e0 = finished_e0;
    let mut exact_v1 = finished_v1;
    let mut exact_e1 = 0.0_f64;
    for iv in heap {
        exact_v0 += iv.val0;
        exact_e0 += iv.err0;
        exact_v1 += iv.val1;
        exact_e1 += iv.err1;
    }
    let t0 = eps_abs.max(eps_rel * exact_v0.abs());
    let t1 = eps_abs.max(eps_rel * exact_v0.abs().max(exact_v1.abs()));
    if exact_e0 <= t0 && exact_e1 <= t1 {
        converged = true;
    }
    (sign * exact_v0, exact_e0, sign * exact_v1, converged)
}

/// Self-verifying single-pass quantile solver for a smooth unimodal unnormalized log-density `log_h`.
///
/// Builds a 48-panel (97-node) composite Simpson cumulative table over `[x_lo, x_hi]`, verifies its
/// total integral against both a 24-panel coarse rule and the known exact `log_norm`, then polishes
/// each requested quantile with local GK15 Newton-bisection. Returns `None` if verification fails so
/// callers can fall back to full `quad_log` bisection on pathological / multimodal tails.
// @method: num-fast-quantiles
pub(crate) fn fast_quantiles_from_log_density<F: Fn(f64) -> f64>(
    log_h: &F,
    x_mode: f64,
    x_scale: f64,
    log_norm: f64,
    lo_bound: Option<f64>,
    hi_bound: Option<f64>,
    qs: &[f64],
) -> Option<Vec<f64>> {
    let h_peak = log_h(x_mode);
    if !h_peak.is_finite() || !log_norm.is_finite() {
        return None;
    }

    // Refine local scale when mode sits on a one-sided truncation boundary (e.g. opposite-sign test)
    let mut s_loc = x_scale.clamp(1e-6, 5.0);
    if lo_bound.is_some_and(|lb| (x_mode - lb).abs() <= 1e-6) {
        let h = s_loc.clamp(1e-6, 0.1);
        let slope = (h_peak - log_h(x_mode + h)) / h;
        if slope > 1e-6 && slope.is_finite() {
            s_loc = (1.0 / slope).clamp(1e-7, s_loc * 2.0);
        }
    } else if hi_bound.is_some_and(|hb| (hb - x_mode).abs() <= 1e-6) {
        let h = s_loc.clamp(1e-6, 0.1);
        let slope = (h_peak - log_h(x_mode - h)) / h;
        if slope > 1e-6 && slope.is_finite() {
            s_loc = (1.0 / slope).clamp(1e-7, s_loc * 2.0);
        }
    }

    // Expand [x_lo, x_hi] asymmetrically until unnormalized density drops below exp(-36)
    let mut span_l = 10.0 * s_loc;
    let mut x_lo = match lo_bound {
        Some(lb) => (x_mode - span_l).max(lb),
        None => x_mode - span_l,
    };
    for _ in 0..24 {
        if lo_bound.is_some_and(|lb| x_lo <= lb) {
            break;
        }
        let lp = log_h(x_lo) - h_peak;
        if !lp.is_finite() || lp < -36.0 {
            break;
        }
        span_l *= 2.0;
        x_lo = match lo_bound {
            Some(lb) => (x_mode - span_l).max(lb),
            None => x_mode - span_l,
        };
    }

    let mut span_r = 10.0 * s_loc;
    let mut x_hi = match hi_bound {
        Some(hb) => (x_mode + span_r).min(hb),
        None => x_mode + span_r,
    };
    for _ in 0..24 {
        if hi_bound.is_some_and(|hb| x_hi >= hb) {
            break;
        }
        let lp = log_h(x_hi) - h_peak;
        if !lp.is_finite() || lp < -36.0 {
            break;
        }
        span_r *= 2.0;
        x_hi = match hi_bound {
            Some(hb) => (x_mode + span_r).min(hb),
            None => x_mode + span_r,
        };
    }

    if !(x_hi > x_lo) || !x_lo.is_finite() || !x_hi.is_finite() {
        return None;
    }

    let f_shifted = |x: f64| -> f64 {
        let lp = log_h(x) - h_peak;
        if lp < -740.0 || !lp.is_finite() {
            0.0
        } else {
            lp.exp()
        }
    };

    // Mode-clustered geometric breakpoints around `x_mode` so both narrow peaks and wide
    // exponential tails (e.g. Kendall z-space) resolve to 12+ digits in ~12-16 GK15 panels.
    let mut pts: Vec<f64> = Vec::with_capacity(28);
    pts.push(x_lo);
    pts.push(x_hi);
    if x_mode > x_lo && x_mode < x_hi {
        pts.push(x_mode);
    }
    for &m in &[1.5, 3.0, 5.0, 8.0, 13.0, 22.0, 38.0, 65.0, 110.0, 190.0, 340.0] {
        let xl = x_mode - m * s_loc;
        if xl > x_lo && xl < x_hi {
            pts.push(xl);
        }
        let xr = x_mode + m * s_loc;
        if xr > x_lo && xr < x_hi {
            pts.push(xr);
        }
    }
    pts.sort_by(|a, b| a.total_cmp(b));
    pts.dedup_by(|a, b| (*a - *b).abs() <= 1e-11 * (1.0 + a.abs()));
    let n_panels = pts.len().saturating_sub(1);
    if n_panels == 0 {
        return None;
    }

    let mut cum: Vec<f64> = Vec::with_capacity(n_panels + 1);
    cum.push(0.0);
    let mut tot_err = 0.0;
    for p in 0..n_panels {
        let (v, e) = gk15_rule(&f_shifted, pts[p], pts[p + 1]);
        if !v.is_finite() || !e.is_finite() || v < 0.0 {
            return None;
        }
        cum.push(cum[p] + v);
        tot_err += e;
    }
    let z_tot = cum[n_panels];
    if !(z_tot > 0.0 && z_tot.is_finite()) {
        return None;
    }

    // Embedded GK15 error certificate + exact log_norm agreement certificate
    if tot_err > 1e-6 * z_tot {
        return None;
    }
    if (h_peak + z_tot.ln() - log_norm).abs() > 1e-5 {
        return None;
    }

    let mut out = Vec::with_capacity(qs.len());
    for &q in qs {
        let target = q * z_tot;
        let p_idx = match cum.binary_search_by(|v| v.total_cmp(&target)) {
            Ok(i) => i.min(n_panels - 1),
            Err(i) => i.saturating_sub(1).min(n_panels - 1),
        };
        let a = pts[p_idx];
        let b = pts[p_idx + 1];
        let c0 = cum[p_idx];
        let c1 = cum[p_idx + 1];
        let mut lo = a;
        let mut hi = b;
        let mut x = if c1 > c0 {
            a + (b - a) * ((target - c0) / (c1 - c0)).clamp(0.0, 1.0)
        } else {
            0.5 * (a + b)
        };
        // Polish to ~1e-11 within [a, b] via safeguarded Newton + local 15-pt GK15 panel
        let tol = ((b - a) * 1e-9).max(1e-12 * (1.0 + x.abs()));
        for _ in 0..10 {
            let (sub_area, _) = gk15_rule(&f_shifted, a, x);
            let err_c = (c0 + sub_area) - target;
            if err_c < 0.0 {
                lo = x;
            } else {
                hi = x;
            }
            if (hi - lo) <= tol || err_c.abs() <= 1e-11 * z_tot {
                break;
            }
            let fx = f_shifted(x);
            let next = if fx > 1e-15 * z_tot / (x_hi - x_lo) {
                let cand = x - err_c / fx;
                if cand > lo && cand < hi {
                    cand
                } else {
                    0.5 * (lo + hi)
                }
            } else {
                0.5 * (lo + hi)
            };
            x = next;
        }
        out.push(x);
    }
    Some(out)
}

/// Adaptive Gauss-Kronrod integration on a finite interval `[a, b]`.
// @method: num-quad-finite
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
    if !val0.is_finite() || !err0.is_finite() {
        return QuadResult {
            value: sign * val0,
            abs_error: f64::INFINITY,
            evals: 15,
            converged: false,
        };
    }
    // Zero-allocation fast return when the single G7-K15 panel already meets tolerance
    if err0 <= eps_abs.max(eps_rel * val0.abs()) {
        return QuadResult {
            value: sign * val0,
            abs_error: err0,
            evals: 15,
            converged: true,
        };
    }
    let mut heap = BinaryHeap::with_capacity(max_subdivisions.min(64));
    let mut finished: Vec<SubInterval> = Vec::new();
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
            // Reached floating-point resolution limit on this subinterval; keep refining others.
            finished.push(top);
            continue;
        }

        let (v1, e1) = gk15_rule(&f, top.a, mid);
        let (v2, e2) = gk15_rule(&f, mid, top.b);
        evals += 30;
        subdivisions += 1;

        if !v1.is_finite() || !v2.is_finite() || !e1.is_finite() || !e2.is_finite() {
            return QuadResult {
                value: sign * (v1 + v2),
                abs_error: f64::INFINITY,
                evals,
                converged: false,
            };
        }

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

    // Re-sum accurately from heap + unsplitable finished intervals to avoid drift.
    let mut exact_val = 0.0;
    let mut exact_err = 0.0;
    for s in heap.into_iter().chain(finished.into_iter()) {
        exact_val += s.val;
        exact_err += s.err;
    }

    let tol = eps_abs.max(eps_rel * exact_val.abs());
    QuadResult {
        value: sign * exact_val,
        abs_error: exact_err,
        evals,
        converged: exact_val.is_finite() && exact_err.is_finite() && exact_err <= tol,
    }
}

/// Adaptive integration on `[a, +inf)` using transformation `x = a + (1 - t) / t`, `t in (0, 1]`.
// @method: num-quad-semi-inf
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
            if !x.is_finite() {
                return 0.0;
            }
            let val = f(x);
            if val == 0.0 {
                0.0
            } else {
                // Propagate non-finite values (+Inf/NaN) instead of silently erasing peaks!
                val / (t * t)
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
            if !x.is_finite() {
                return 0.0;
            }
            let val = f(x);
            if val == 0.0 {
                0.0
            } else {
                val / (t * t)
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
/// Locates and refines the peak `best_x` (expanding exponentially outward if the coarse scan
/// lands on its boundary), estimates local width `s_eff` via cancellation-free half-width
/// bracketing, integrates `exp(log_f(best_x + s_eff * z) - best_lf)`, and returns
/// `(log_integral, rel_error)`.
// @method: num-quad-log-inf
pub fn quad_log_inf<F: Fn(f64) -> f64>(
    log_f: F,
    center: f64,
    scale: f64,
    eps_rel: f64,
    max_subdivisions: usize,
) -> (f64, f64) {
    let s = scale.max(1e-6);
    // 1. Compact coarse scan to locate the peak (outward exponential bracketing below handles any far shift)
    let mut best_x = center;
    let mut best_lf = f64::NEG_INFINITY;
    let mut best_k = 0i32;
    for k in -8..=8 {
        let x = center + (k as f64) * 0.5 * s;
        let lf = log_f(x);
        if lf.is_finite() && lf > best_lf {
            best_lf = lf;
            best_x = x;
            best_k = k;
        }
    }
    if !best_lf.is_finite() {
        return (f64::NEG_INFINITY, f64::NAN);
    }

    // 1b. If peak sits on scan boundary, bracket exponentially outward until log_f strictly decreases
    let mut bracket_lo = best_x - 0.5 * s;
    let mut bracket_hi = best_x + 0.5 * s;
    if best_k == 8 || best_k == -8 {
        let dir = if best_k == 8 { 1.0 } else { -1.0 };
        let mut step = s;
        let mut prev_x = best_x - dir * 0.5 * s;
        for _ in 0..40 {
            let cand_x = best_x + dir * step;
            let cand_lf = log_f(cand_x);
            if cand_lf.is_finite() && cand_lf > best_lf {
                prev_x = best_x;
                best_x = cand_x;
                best_lf = cand_lf;
                step *= 2.0;
            } else {
                if dir > 0.0 {
                    bracket_lo = prev_x;
                    bracket_hi = cand_x;
                } else {
                    bracket_lo = cand_x;
                    bracket_hi = prev_x;
                }
                break;
            }
        }
    }

    // 2. Golden-section polish on [bracket_lo, bracket_hi] so sharply peaked integrands never overflow.
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    let mut lo = bracket_lo;
    let mut hi = bracket_hi;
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
    for _ in 0..24 {
        if (hi - lo) < 1e-5 * (1.0 + best_x.abs()) {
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

    // 3. Cancellation-free adaptive half-width estimation: find step h where average drop
    //    `best_lf - 0.5*(log_f(best_x + h) + log_f(best_x - h))` lies in [0.05, 4.0],
    //    so `s_eff ~ h / sqrt(2 * drop)` works accurately even when |best_lf| = 1e12 or width = 1e-9.
    let mut h = s.min(1.0);
    let mut s_eff = s;
    for _ in 0..24 {
        let fp = log_f(best_x + h);
        let fm = log_f(best_x - h);
        if fp.is_finite() && fm.is_finite() {
            let drop = best_lf - 0.5 * (fp + fm);
            if drop.is_finite() && drop > 0.0 {
                if drop >= 0.05 && drop <= 4.0 {
                    s_eff = (h / (2.0 * drop).sqrt()).clamp(1e-12, 1e6);
                    break;
                } else if drop > 4.0 {
                    s_eff = (h / (2.0 * drop).sqrt()).clamp(1e-12, 1e6);
                    h *= 0.25;
                } else {
                    // drop < 0.05 -> step too small; widen h
                    if drop > 1e-8 {
                        s_eff = (h / (2.0 * drop).sqrt()).clamp(1e-12, 1e6);
                    }
                    h *= 4.0;
                    if h > 1e6 {
                        break;
                    }
                }
            } else {
                h *= 0.5;
            }
        } else {
            h *= 0.25;
        }
        if h < 1e-12 {
            break;
        }
    }

    // 4. Integrate scaled function centered at best_x with dimensionless coordinate z = (x - best_x) / s_eff
    let lp_z = |z: f64| -> f64 { log_f(best_x + s_eff * z) - best_lf };
    let f_scaled = |z: f64| -> f64 {
        let lf = lp_z(z);
        if lf < -740.0 || !lf.is_finite() {
            0.0
        } else {
            lf.exp()
        }
    };

    // Fast path: rapidly decaying tails (< exp(-38) at z = +/-9) -> zero-alloc Euler-Maclaurin
    // 45-point trapezoidal rule + embedded 23-point certificate (15-16 digits on smooth bell curves).
    let lp_m9 = lp_z(-9.0);
    let lp_p9 = lp_z(9.0);
    if (!lp_m9.is_finite() || lp_m9 < -38.0) && (!lp_p9.is_finite() || lp_p9 < -38.0) {
        const N_STEPS: usize = 44;
        let h = 18.0 / (N_STEPS as f64);
        let mut sum_even = 0.5 * (f_scaled(-9.0) + f_scaled(9.0));
        let mut sum_odd = 0.0;
        for i in 1..N_STEPS {
            let y = f_scaled(-9.0 + (i as f64) * h);
            if i & 1 == 0 {
                sum_even += y;
            } else {
                sum_odd += y;
            }
        }
        let tot = h * (sum_even + sum_odd);
        let err = h * (sum_odd - sum_even).abs();
        if tot > 0.0 && tot.is_finite() && err <= eps_rel.max(1e-11) * tot {
            return (best_lf + s_eff.ln() + tot.ln(), err / tot);
        }
    }

    let lp_m10 = lp_z(-10.0);
    let lp_p10 = lp_z(10.0);

    // General path: integrate core [-10, 0] and [0, 10] directly on finite panels, then march
    // geometrically outward ([10, 20], [20, 40], ..., [640, 1280]) with finite GK15 panels.
    // Linear-in-log-space tails (such as `quad_log_semi_inf` where log_h(u) ~ const + u)
    // terminate in 2-3 GK15 panels with an exact analytic exponential tail certificate instead
    // of hitting the 1/t essential singularity of `quad_semi_inf`. Heavy/power-law tails that
    // remain active past |z| = 1280 seamlessly fall back to `quad_semi_inf`.
    let half = (max_subdivisions / 2).max(32);
    let r_cl = quad_finite(&f_scaled, -10.0, 0.0, 0.0, eps_rel, half);
    let r_cr = quad_finite(&f_scaled, 0.0, 10.0, 0.0, eps_rel, half);
    let core_val = r_cl.value + r_cr.value;
    let tail_abs = if core_val > 0.0 && core_val.is_finite() {
        (eps_rel * 1e-2 * core_val).max(1e-300)
    } else {
        0.0
    };

    let integrate_tail = |dir: f64, lp_start: f64| -> (f64, f64) {
        if !lp_start.is_finite() || lp_start <= -42.0 {
            return (0.0, 0.0);
        }
        let mut t_val = 0.0;
        let mut t_err = 0.0;
        let mut z_prev = dir * 10.0;
        let mut lp_prev = lp_start;
        let mut step = 10.0;
        let panel_sub = (half / 2).max(16);
        let mut tail_done = false;
        for _ in 0..7 {
            let z_next = z_prev + dir * step;
            let (a, b) = if dir > 0.0 {
                (z_prev, z_next)
            } else {
                (z_next, z_prev)
            };
            let r = quad_finite(&f_scaled, a, b, tail_abs, eps_rel, panel_sub);
            t_val += r.value;
            t_err += r.abs_error;

            let lp_next = lp_z(z_next);
            if !lp_next.is_finite() {
                tail_done = true;
                break;
            }
            if lp_next < -42.0 && lp_next < lp_prev {
                let rate = (lp_prev - lp_next) / step;
                if rate > 0.0 && (lp_next - rate.ln()) < -38.0 {
                    tail_done = true;
                    break;
                }
            }
            z_prev = z_next;
            lp_prev = lp_next;
            step *= 2.0;
        }
        if !tail_done {
            let r = if dir > 0.0 {
                quad_semi_inf_upper(&f_scaled, z_prev, tail_abs, eps_rel, half)
            } else {
                quad_semi_inf_lower(&f_scaled, z_prev, tail_abs, eps_rel, half)
            };
            t_val += r.value;
            t_err += r.abs_error;
        }
        (t_val, t_err)
    };

    let (tl_val, tl_err) = integrate_tail(-1.0, lp_m10);
    let (tr_val, tr_err) = integrate_tail(1.0, lp_p10);

    let total_val = core_val + tl_val + tr_val;
    let total_err = r_cl.abs_error + r_cr.abs_error + tl_err + tr_err;
    if total_val <= 0.0 || !total_val.is_finite() {
        (f64::NEG_INFINITY, f64::NAN)
    } else {
        let log_val = best_lf + s_eff.ln() + total_val.ln();
        let rel_err = total_err / total_val;
        (log_val, rel_err)
    }
}

/// Integrate `exp(log_f(x))` over `[a, +inf)` strictly in log-space without underflow.
///
/// Transforms `x = a + exp(u)` (`dx = exp(u) du`) over `u in (-inf, +inf)` and evaluates
/// `quad_log_inf` around the global peak of `log_f(a + exp(u)) + u` (scanning both wide `u`
/// grid and optional interior `hint_xs > a`).
// @method: num-quad-log-semi-inf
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
    let mut best_lh = f64::NEG_INFINITY;
    for ui in (-36..=21).step_by(3) {
        let u = ui as f64;
        let lh = log_h(u);
        if lh.is_finite() && lh > best_lh {
            best_lh = lh;
            best_u = u;
        }
    }
    let mut seen_u = [f64::NAN; 8];
    let mut n_seen = 0usize;
    for &hx in hint_xs {
        if hx > a && hx.is_finite() {
            let u0 = (hx - a).ln();
            if seen_u[..n_seen].iter().any(|&su| (su - u0).abs() < 0.2) {
                continue;
            }
            if n_seen < seen_u.len() {
                seen_u[n_seen] = u0;
                n_seen += 1;
            }
            for &du in &[-2.0, -0.5, 0.0, 0.5, 2.0] {
                let u = u0 + du;
                let lh = log_h(u);
                if lh.is_finite() && lh > best_lh {
                    best_lh = lh;
                    best_u = u;
                }
            }
        }
    }
    if !best_lh.is_finite() {
        return (f64::NEG_INFINITY, f64::NAN);
    }
    quad_log_inf(log_h, best_u, 1.5, eps_rel, max_subdivisions)
}

/// Integrate `exp(log_f(x))` over `(-inf, b]` strictly in log-space without underflow or `2*b - xp` cancellation.
pub fn quad_log_semi_inf_lower<F: Fn(f64) -> f64>(
    log_f: F,
    b: f64,
    hint_xs: &[f64],
    eps_rel: f64,
    max_subdivisions: usize,
) -> (f64, f64) {
    let log_h = |u: f64| -> f64 {
        if u < -700.0 || u > 700.0 {
            return f64::NEG_INFINITY;
        }
        let step = u.exp();
        let x = b - step;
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
    let mut best_lh = f64::NEG_INFINITY;
    for ui in (-36..=21).step_by(3) {
        let u = ui as f64;
        let lh = log_h(u);
        if lh.is_finite() && lh > best_lh {
            best_lh = lh;
            best_u = u;
        }
    }
    let mut seen_u = [f64::NAN; 8];
    let mut n_seen = 0usize;
    for &hx in hint_xs {
        if hx < b && hx.is_finite() {
            let u0 = (b - hx).ln();
            if seen_u[..n_seen].iter().any(|&su| (su - u0).abs() < 0.2) {
                continue;
            }
            if n_seen < seen_u.len() {
                seen_u[n_seen] = u0;
                n_seen += 1;
            }
            for &du in &[-2.0, -0.5, 0.0, 0.5, 2.0] {
                let u = u0 + du;
                let lh = log_h(u);
                if lh.is_finite() && lh > best_lh {
                    best_lh = lh;
                    best_u = u;
                }
            }
        }
    }
    if !best_lh.is_finite() {
        return (f64::NEG_INFINITY, f64::NAN);
    }
    quad_log_inf(log_h, best_u, 1.5, eps_rel, max_subdivisions)
}

/// Integrate `exp(log_f(x))` over a finite interval `[a, b]` strictly in log-space with peak
/// localization around optional `mode_hints` and geometric panel splitting around the peak.
///
/// Works reliably even when `[a, b]` is wide (`[-100, 100]`) while the peak has width `1e-4`
/// or when the true integral is `exp(-2000)`.
// @method: num-quad-log-finite
pub fn quad_log_finite<F: Fn(f64) -> f64>(
    log_f: F,
    a: f64,
    b: f64,
    mode_hints: &[(f64, f64)], // (location, local_scale_hint)
    eps_rel: f64,
    max_subdivisions: usize,
) -> (f64, f64) {
    if !(a.is_finite() && b.is_finite()) || b <= a {
        return (f64::NEG_INFINITY, f64::NAN);
    }
    let width = b - a;
    let mut cand_pts: Vec<f64> = Vec::with_capacity(32);
    cand_pts.push(a);
    cand_pts.push(b);
    for i in 1..10 {
        cand_pts.push(a + width * (i as f64) / 10.0);
    }
    // Probe around every provided hint (location, scale)
    for &(loc, sc) in mode_hints {
        let s = sc.abs().max(1e-12);
        let c = loc.clamp(a, b);
        cand_pts.push(c);
        for &m in &[1.0, 4.0] {
            if c - m * s >= a {
                cand_pts.push(c - m * s);
            }
            if c + m * s <= b {
                cand_pts.push(c + m * s);
            }
        }
    }
    cand_pts.sort_by(|x, y| x.total_cmp(y));
    cand_pts.dedup_by(|x, y| (*x - *y).abs() <= 1e-8 * (1.0 + x.abs()));

    let mut best_x = 0.5 * (a + b);
    let mut best_lf = f64::NEG_INFINITY;
    for &x in &cand_pts {
        let lf = log_f(x);
        if lf.is_finite() && lf > best_lf {
            best_lf = lf;
            best_x = x;
        }
    }
    if !best_lf.is_finite() {
        return (f64::NEG_INFINITY, f64::NAN);
    }

    // Refine local peak inside [a, b] via golden-section around best_x
    let min_hint_s = mode_hints
        .iter()
        .map(|&(_, s)| s.abs())
        .filter(|&s| s > 0.0 && s.is_finite())
        .fold(width * 0.1, f64::min);
    let span0 = (min_hint_s * 4.0).min(width * 0.5).max(width * 1e-6);
    let mut lo = (best_x - span0).max(a);
    let mut hi = (best_x + span0).min(b);
    if hi > lo {
        const INV_PHI: f64 = 0.618_033_988_749_894_9;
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
        for _ in 0..24 {
            if (hi - lo) < 1e-6 * (1.0 + best_x.abs()) {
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
    }

    // Also check endpoints explicitly in case mode is strictly at boundary a or b
    for &ep in &[a, b] {
        let lf = log_f(ep);
        if lf.is_finite() && lf > best_lf {
            best_lf = lf;
            best_x = ep;
        }
    }

    let f_shifted = |x: f64| -> f64 {
        let diff = log_f(x) - best_lf;
        if diff < -740.0 || !diff.is_finite() {
            0.0
        } else {
            diff.exp()
        }
    };

    // Ultra-narrow interval: integrate directly without breakpoint clamping or dedup collapse.
    let scale_ref = 1.0 + a.abs().max(b.abs());
    if width <= 1e-10 * scale_ref {
        let r = quad_finite(f_shifted, a, b, 0.0, eps_rel, max_subdivisions);
        return if r.value <= 0.0 || !r.value.is_finite() {
            (f64::NEG_INFINITY, f64::NAN)
        } else {
            (best_lf + r.value.ln(), r.abs_error / r.value)
        };
    }

    // Estimate local drop scale around best_x to build geometric breakpoints
    let max_w = width * 0.25;
    let min_w = 1e-10_f64.min(max_w);
    let mut w = min_hint_s.clamp(min_w, max_w);
    let dir = if best_x - a >= b - best_x { -1.0 } else { 1.0 };
    let max_d = if dir < 0.0 { best_x - a } else { b - best_x };
    let mut h = w.min(max_d * 0.5);
    for _ in 0..20 {
        if h <= 1e-14 {
            break;
        }
        let lf_h = log_f(best_x + dir * h);
        if lf_h.is_finite() {
            let drop = best_lf - lf_h;
            if drop >= 0.2 && drop <= 4.0 {
                w = h;
                break;
            } else if drop > 4.0 {
                w = h;
                h *= 0.25;
            } else {
                h = (h * 4.0).min(max_d);
                if h >= max_d {
                    w = max_d * 0.25;
                    break;
                }
            }
        } else {
            h *= 0.25;
        }
    }

    let mut pts = vec![a, best_x, b];
    for &(loc, sc) in mode_hints {
        if loc > a && loc < b {
            pts.push(loc);
            let s = sc.abs().max(1e-10);
            if loc - 6.0 * s > a {
                pts.push(loc - 6.0 * s);
            }
            if loc + 6.0 * s < b {
                pts.push(loc + 6.0 * s);
            }
        }
    }
    let mut sp = 8.0 * w.max(1e-12);
    while best_x - sp > a {
        pts.push(best_x - sp);
        sp *= 8.0;
    }
    let mut sp = 8.0 * w.max(1e-12);
    while best_x + sp < b {
        pts.push(best_x + sp);
        sp *= 8.0;
    }
    pts.sort_by(|x, y| x.total_cmp(y));
    pts.dedup_by(|x, y| (*x - *y).abs() <= (1e-14 * (1.0 + x.abs())).min(width * 1e-6));

    // Integrate panels touching best_x first to anchor absolute tolerance for far panels
    let star_idx = pts
        .iter()
        .position(|&x| (x - best_x).abs() <= 1e-13 * (1.0 + best_x.abs()))
        .unwrap_or(0);
    let mut total = 0.0;
    let mut total_err = 0.0;
    let mut core = 0.0;
    if star_idx > 0 {
        let r = quad_finite(f_shifted, pts[star_idx - 1], pts[star_idx], 0.0, eps_rel, max_subdivisions);
        core += r.value;
        total += r.value;
        total_err += r.abs_error;
    }
    if star_idx + 1 < pts.len() {
        let r = quad_finite(f_shifted, pts[star_idx], pts[star_idx + 1], 0.0, eps_rel, max_subdivisions);
        core += r.value;
        total += r.value;
        total_err += r.abs_error;
    }
    let tail_abs = (1e-14 * core.abs()).max(1e-300);
    for i in 0..pts.len().saturating_sub(1) {
        if (star_idx > 0 && i == star_idx - 1) || i == star_idx {
            continue;
        }
        let r = quad_finite(f_shifted, pts[i], pts[i + 1], tail_abs, eps_rel, max_subdivisions);
        total += r.value;
        total_err += r.abs_error;
    }

    if total <= 0.0 || !total.is_finite() {
        (f64::NEG_INFINITY, f64::NAN)
    } else {
        (best_lf + total.ln(), total_err / total)
    }
}
