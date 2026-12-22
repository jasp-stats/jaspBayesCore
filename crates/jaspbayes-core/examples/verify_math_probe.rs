//! Verification probe for `jaspbayes-core::math::{quad, qmc, special}`.
//!
//! Emits exact IEEE-754 `f64` outputs (`{:.17e}`) as JSON on stdout so
//! `docs/methods/verify/verify_08_numerical_methods.py` can compare every
//! numerical primitive directly against 50-digit `mpmath` (and optional R `Rmath`).

use std::f64::consts::LN_2;

use jaspbayes_core::math::qmc::{random_shifts, shifted_halton_point};
use jaspbayes_core::math::quad::{
    quad_finite, quad_log_finite, quad_log_inf, quad_log_semi_inf_lower, quad_log_semi_inf_upper,
    quad_semi_inf_upper,
};
use jaspbayes_core::math::special::{
    inv_log_beta_cdf, log1mexp, log_complement_norm_prob, log_dnct, log_dt_scaled, log_ndtr,
    log_norm_ppf, log_pbeta_pair, logsumexp, sample_trunc_norm_exact, stirling_corr,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn fmt_f64(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.17e}")
    } else if x.is_nan() {
        "null".to_string()
    } else if x.is_sign_positive() {
        "\"Inf\"".to_string()
    } else {
        "\"-Inf\"".to_string()
    }
}

fn fmt_vec(xs: &[f64]) -> String {
    let mut s = String::with_capacity(xs.len() * 24 + 2);
    s.push('[');
    for (i, &x) in xs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&fmt_f64(x));
    }
    s.push(']');
    s
}

fn main() {
    // ── 1. Adaptive G7-K15 Quadrature (math::quad) ──────────────────────────
    let q_pi = quad_finite(|x| 4.0 / (1.0 + x * x), 0.0, 1.0, 0.0, 1e-12, 128);
    let q_sing = quad_finite(|x| x.powf(-0.5), 0.0, 1.0, 0.0, 1e-10, 256);

    let q_semi_cauchy = quad_semi_inf_upper(|x| 1.0 / (1.0 + x * x), 0.0, 0.0, 1e-11, 256);
    let q_semi_exp = quad_semi_inf_upper(|x| (-x).exp(), 1.0, 0.0, 1e-11, 256);

    // Log-space infinite quadrature: sharp peak in deep log-underflow, far-shifted peak, heavy tail
    let (ql_sharp_val, ql_sharp_err) = quad_log_inf(
        |x| -2000.0 - (x - 3.0).powi(2) / (2.0 * 1e-8),
        0.0,
        1.0,
        1e-11,
        128,
    );
    let (ql_shift_val, ql_shift_err) = quad_log_inf(
        |x| -500.0 - 0.5 * (x - 250.0).powi(2),
        0.0,
        1.0,
        1e-11,
        128,
    );
    let (ql_heavy_val, ql_heavy_err) = quad_log_inf(
        |x| -2.0 * (1.0 + (x * x) / 3.0).ln(),
        0.0,
        1.0,
        1e-10,
        256,
    );

    // Log-space semi-infinite quadrature: sharp interior peak & boundary Gamma kernel & lower half
    let (qls_gauss_val, qls_gauss_err) = quad_log_semi_inf_upper(
        |x| -1500.0 - 0.5 * ((x - 5.0) / 0.1).powi(2),
        2.0,
        &[5.0],
        1e-11,
        256,
    );
    let (qls_gamma_val, qls_gamma_err) = quad_log_semi_inf_upper(
        |x| -1000.0 + 4.0 * x.ln() - 2.0 * x,
        0.0,
        &[2.0],
        1e-11,
        256,
    );
    let (qls_lower_val, qls_lower_err) = quad_log_semi_inf_lower(
        |x| -800.0 - 0.5 * ((x + 4.0) / 0.25).powi(2),
        -1.0,
        &[-4.0],
        1e-11,
        256,
    );

    // Log-space finite quadrature: wide domain [-100, 100] with narrow width-1e-4 peak at -2000
    let (qlf_sharp_val, qlf_sharp_err) = quad_log_finite(
        |x| -2000.0 - (x - 3.0).powi(2) / (2.0 * 1e-8),
        -100.0,
        100.0,
        &[(3.0, 1e-4)],
        1e-11,
        256,
    );
    let (qlf_bdry_val, qlf_bdry_err) = quad_log_finite(
        |x| -500.0 - 20.0 * x,
        0.0,
        10.0,
        &[],
        1e-11,
        256,
    );

    // ── 2. Randomized Quasi-Monte Carlo Halton (math::qmc) ──────────────────
    let zero_shifts3 = [0.0_f64; 3];
    let mut halton_pts: Vec<Vec<f64>> = Vec::with_capacity(8);
    for idx in 0..8u64 {
        let mut pt = vec![0.0_f64; 3];
        shifted_halton_point(idx, &zero_shifts3, &mut pt);
        halton_pts.push(pt);
    }
    let shifts3 = [0.3, 0.7, 0.9];
    let mut shifted0 = vec![0.0_f64; 3];
    shifted_halton_point(0, &shifts3, &mut shifted0);

    // High-dimension non-wrapping check (dim = 40: d = 0 -> base 2, d = 32 -> 33rd prime 137)
    let zero_shifts40 = vec![0.0_f64; 40];
    let mut pt40 = vec![0.0_f64; 40];
    shifted_halton_point(0, &zero_shifts40, &mut pt40);
    let halton_d0 = pt40[0];
    let halton_d32 = pt40[32];
    let halton_d39 = pt40[39];

    // Multi-replicate RQMC vs plain PRNG on 3D integral of exp(u1 + u2 + u3) on [0,1]^3 = (e-1)^3
    let eval_rqmc = |n_per_rep: usize| -> (f64, f64) {
        let n_rep = 8usize;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut rep_means = Vec::with_capacity(n_rep);
        let mut u = [0.0_f64; 3];
        for _ in 0..n_rep {
            let sh = random_shifts(3, &mut rng);
            let mut sum = 0.0;
            for i in 0..n_per_rep {
                shifted_halton_point(i as u64, &sh, &mut u);
                sum += (u[0] + u[1] + u[2]).exp();
            }
            rep_means.push(sum / (n_per_rep as f64));
        }
        let mean = rep_means.iter().sum::<f64>() / (n_rep as f64);
        let var = rep_means
            .iter()
            .map(|&m| (m - mean).powi(2))
            .sum::<f64>()
            / ((n_rep - 1) as f64);
        let se = (var / (n_rep as f64)).sqrt();
        (mean, se)
    };
    let (rqmc_1024_est, rqmc_1024_se) = eval_rqmc(128);
    let (rqmc_8192_est, rqmc_8192_se) = eval_rqmc(1024);

    // Crude PRNG baseline at N = 8192 (8 replicates x 1024)
    let (mc_8192_est, mc_8192_se) = {
        let n_rep = 8usize;
        let n_per_rep = 1024usize;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut rep_means = Vec::with_capacity(n_rep);
        for _ in 0..n_rep {
            let mut sum = 0.0;
            for _ in 0..n_per_rep {
                let u0: f64 = rng.gen();
                let u1: f64 = rng.gen();
                let u2: f64 = rng.gen();
                sum += (u0 + u1 + u2).exp();
            }
            rep_means.push(sum / (n_per_rep as f64));
        }
        let mean = rep_means.iter().sum::<f64>() / (n_rep as f64);
        let var = rep_means
            .iter()
            .map(|&m| (m - mean).powi(2))
            .sum::<f64>()
            / ((n_rep - 1) as f64);
        let se = (var / (n_rep as f64)).sqrt();
        (mean, se)
    };

    // ── 3. Special Functions (math::special) ────────────────────────────────
    let sc_2p5 = stirling_corr(2.5);
    let sc_10 = stirling_corr(10.0);
    let sc_1e8 = stirling_corr(1e8);
    let sc_1e100 = stirling_corr(1e100);

    let l1m_1e12 = log1mexp(1e-12);
    let l1m_0p5 = log1mexp(0.5);
    let l1m_ln2 = log1mexp(LN_2);
    let l1m_50 = log1mexp(50.0);

    // Normalized log-probabilities for leave-one-out complement
    let raw_a = [0.0_f64, -30.0, -50.0];
    let z_a = logsumexp(&raw_a);
    let lp_a: Vec<f64> = raw_a.iter().map(|&v| v - z_a).collect();
    let comp_a0 = log_complement_norm_prob(&lp_a, 0, true);
    let comp_a1 = log_complement_norm_prob(&lp_a, 1, true);

    let raw_b = [0.0_f64, -500.0, -700.0];
    let z_b = logsumexp(&raw_b);
    let lp_b: Vec<f64> = raw_b.iter().map(|&v| v - z_b).collect();
    let comp_b0 = log_complement_norm_prob(&lp_b, 0, true);

    // Location-scale Student-t log-PDF
    let ldt_oost = log_dt_scaled(2.5, 0.35, 0.102, 3.0);
    let ldt_huge_df = log_dt_scaled(3.0, 0.0, 1.0, 1e12);
    let ldt_huge_x = log_dt_scaled(1e100, 0.0, 1.0, 5.0);

    // Exact noncentral Student-t log-PDF
    let ldnct_mod = log_dnct(2.5, 19.0, 3.0);
    let ldnct_opp = log_dnct(-10.0, 50.0, 20.0);
    let ldnct_huge_df = log_dnct(2.0, 1e8, 3.0);

    // Underflow-free standard normal log-CDF
    let lndtr_p10 = log_ndtr(10.0);
    let lndtr_m8 = log_ndtr(-8.0);
    let lndtr_m35 = log_ndtr(-35.0);
    let lndtr_m50 = log_ndtr(-50.0);
    let lndtr_m1000 = log_ndtr(-1000.0);

    // Log-space inverse normal CDF
    let lppf_m1 = log_norm_ppf(-1.0, 0.0, 1.0);
    let lppf_r20 = log_norm_ppf(-1e-20, 0.0, 1.0);
    let lppf_r50 = log_norm_ppf(-1e-50, 0.0, 1.0);
    let lppf_m1000 = log_norm_ppf(-1000.0, 0.0, 1.0);
    let lppf_m1e6 = log_norm_ppf(-1e6, 0.0, 1.0);

    // Two-argument regularized incomplete beta log-CDF
    let lpbeta_lo = log_pbeta_pair(0.2, 0.8, 5.0, 10.0);
    let lpbeta_hi = log_pbeta_pair(0.95, 0.05, 5.0, 10.0);
    let lpbeta_deep = log_pbeta_pair(0.5, 0.5, 90_000.0, 10_000.0);
    let lpbeta_near1 = log_pbeta_pair(1.0 - 1e-12, 1e-12, 20.0, 3.0);
    let lpbeta_huge_mid = log_pbeta_pair(0.5, 0.5, 5_000_000.0, 5_000_000.0);

    // Log-space inverse beta CDF
    let ilb_bulk = inv_log_beta_cdf(-1.0, 10.0, 50.0);
    let ilb_m100 = inv_log_beta_cdf(-100.0, 10.0, 50.0);
    let ilb_m500_a5 = inv_log_beta_cdf(-500.0, 5.0, 50.0);
    let ilb_m500_a30 = inv_log_beta_cdf(-500.0, 30.0, 50.0);
    let ilb_m500_a10 = inv_log_beta_cdf(-500.0, 10.0, 50.0);
    let ilb_r20 = inv_log_beta_cdf(-1e-20, 10.0, 50.0);

    // Exact truncated normal sampling across all 3 regimes:
    //   (1) bulk [-1, 2], (2a) Robert (1995) right tail [8, 10],
    //   (2b) narrow log-survival tail [8, 8.01], (3) mirrored left tail [-10, -8]
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let sample_regime = |lo: f64, hi: f64, n_stat: usize, n_ks: usize, rng: &mut ChaCha8Rng| {
        let mut draws_ks = Vec::with_capacity(n_ks);
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for i in 0..n_stat {
            let x = sample_trunc_norm_exact(lo, hi, 0.0, 1.0, rng);
            sum += x;
            sum_sq += x * x;
            if x < min_v {
                min_v = x;
            }
            if x > max_v {
                max_v = x;
            }
            if i < n_ks {
                draws_ks.push(x);
            }
        }
        let nf = n_stat as f64;
        let mean = sum / nf;
        let var = (sum_sq - nf * mean * mean) / (nf - 1.0);
        (mean, var, min_v, max_v, draws_ks)
    };
    let (tn_bulk_mean, tn_bulk_var, tn_bulk_min, tn_bulk_max, tn_bulk_ks) =
        sample_regime(-1.0, 2.0, 50_000, 4_000, &mut rng);
    let (tn_tail_mean, tn_tail_var, tn_tail_min, tn_tail_max, tn_tail_ks) =
        sample_regime(8.0, 10.0, 50_000, 4_000, &mut rng);
    let (tn_narrow_mean, tn_narrow_var, tn_narrow_min, tn_narrow_max, tn_narrow_ks) =
        sample_regime(8.0, 8.01, 50_000, 4_000, &mut rng);
    let (tn_left_mean, tn_left_var, tn_left_min, tn_left_max, tn_left_ks) =
        sample_regime(-10.0, -8.0, 50_000, 4_000, &mut rng);

    // Emit clean JSON
    println!("{{");
    println!("  \"quad\": {{");
    println!(
        "    \"finite_pi\": {{\"value\": {}, \"abs_error\": {}, \"evals\": {}, \"converged\": {}}},",
        fmt_f64(q_pi.value),
        fmt_f64(q_pi.abs_error),
        q_pi.evals,
        q_pi.converged
    );
    println!(
        "    \"finite_sing\": {{\"value\": {}, \"abs_error\": {}, \"evals\": {}, \"converged\": {}}},",
        fmt_f64(q_sing.value),
        fmt_f64(q_sing.abs_error),
        q_sing.evals,
        q_sing.converged
    );
    println!(
        "    \"semi_inf_cauchy\": {{\"value\": {}, \"abs_error\": {}, \"evals\": {}, \"converged\": {}}},",
        fmt_f64(q_semi_cauchy.value),
        fmt_f64(q_semi_cauchy.abs_error),
        q_semi_cauchy.evals,
        q_semi_cauchy.converged
    );
    println!(
        "    \"semi_inf_exp\": {{\"value\": {}, \"abs_error\": {}, \"evals\": {}, \"converged\": {}}},",
        fmt_f64(q_semi_exp.value),
        fmt_f64(q_semi_exp.abs_error),
        q_semi_exp.evals,
        q_semi_exp.converged
    );
    println!(
        "    \"log_inf_sharp\": {{\"log_val\": {}, \"rel_err\": {}}},",
        fmt_f64(ql_sharp_val),
        fmt_f64(ql_sharp_err)
    );
    println!(
        "    \"log_inf_shifted\": {{\"log_val\": {}, \"rel_err\": {}}},",
        fmt_f64(ql_shift_val),
        fmt_f64(ql_shift_err)
    );
    println!(
        "    \"log_inf_heavy\": {{\"log_val\": {}, \"rel_err\": {}}},",
        fmt_f64(ql_heavy_val),
        fmt_f64(ql_heavy_err)
    );
    println!(
        "    \"log_semi_inf_gauss\": {{\"log_val\": {}, \"rel_err\": {}}},",
        fmt_f64(qls_gauss_val),
        fmt_f64(qls_gauss_err)
    );
    println!(
        "    \"log_semi_inf_gamma\": {{\"log_val\": {}, \"rel_err\": {}}},",
        fmt_f64(qls_gamma_val),
        fmt_f64(qls_gamma_err)
    );
    println!(
        "    \"log_semi_inf_lower\": {{\"log_val\": {}, \"rel_err\": {}}},",
        fmt_f64(qls_lower_val),
        fmt_f64(qls_lower_err)
    );
    println!(
        "    \"log_finite_sharp\": {{\"log_val\": {}, \"rel_err\": {}}},",
        fmt_f64(qlf_sharp_val),
        fmt_f64(qlf_sharp_err)
    );
    println!(
        "    \"log_finite_bdry\": {{\"log_val\": {}, \"rel_err\": {}}}",
        fmt_f64(qlf_bdry_val),
        fmt_f64(qlf_bdry_err)
    );
    println!("  }},");

    println!("  \"qmc\": {{");
    print!("    \"halton_unshifted\": [");
    for (i, pt) in halton_pts.iter().enumerate() {
        if i > 0 {
            print!(", ");
        }
        print!("{}", fmt_vec(pt));
    }
    println!("],");
    println!("    \"halton_shifted_0\": {},", fmt_vec(&shifted0));
    println!(
        "    \"halton_high_dim\": {{\"d0\": {}, \"d32\": {}, \"d39\": {}}},",
        fmt_f64(halton_d0),
        fmt_f64(halton_d32),
        fmt_f64(halton_d39)
    );
    println!(
        "    \"rqmc_1024\": {{\"est\": {}, \"se\": {}}},",
        fmt_f64(rqmc_1024_est),
        fmt_f64(rqmc_1024_se)
    );
    println!(
        "    \"rqmc_8192\": {{\"est\": {}, \"se\": {}}},",
        fmt_f64(rqmc_8192_est),
        fmt_f64(rqmc_8192_se)
    );
    println!(
        "    \"mc_8192\": {{\"est\": {}, \"se\": {}}}",
        fmt_f64(mc_8192_est),
        fmt_f64(mc_8192_se)
    );
    println!("  }},");

    println!("  \"special\": {{");
    println!(
        "    \"stirling_corr\": {{\"x2p5\": {}, \"x10\": {}, \"x1e8\": {}, \"x1e100\": {}}},",
        fmt_f64(sc_2p5),
        fmt_f64(sc_10),
        fmt_f64(sc_1e8),
        fmt_f64(sc_1e100)
    );
    println!(
        "    \"log1mexp\": {{\"x1e_12\": {}, \"x0p5\": {}, \"xln2\": {}, \"x50\": {}}},",
        fmt_f64(l1m_1e12),
        fmt_f64(l1m_0p5),
        fmt_f64(l1m_ln2),
        fmt_f64(l1m_50)
    );
    println!(
        "    \"log_complement\": {{\"a0\": {}, \"a1\": {}, \"b0\": {}}},",
        fmt_f64(comp_a0),
        fmt_f64(comp_a1),
        fmt_f64(comp_b0)
    );
    println!(
        "    \"log_dt_scaled\": {{\"oost\": {}, \"huge_df\": {}, \"huge_x\": {}}},",
        fmt_f64(ldt_oost),
        fmt_f64(ldt_huge_df),
        fmt_f64(ldt_huge_x)
    );
    println!(
        "    \"log_dnct\": {{\"mod\": {}, \"opp\": {}, \"huge_df\": {}}},",
        fmt_f64(ldnct_mod),
        fmt_f64(ldnct_opp),
        fmt_f64(ldnct_huge_df)
    );
    println!(
        "    \"log_ndtr\": {{\"p10\": {}, \"m8\": {}, \"m35\": {}, \"m50\": {}, \"m1000\": {}}},",
        fmt_f64(lndtr_p10),
        fmt_f64(lndtr_m8),
        fmt_f64(lndtr_m35),
        fmt_f64(lndtr_m50),
        fmt_f64(lndtr_m1000)
    );
    println!(
        "    \"log_norm_ppf\": {{\"m1\": {}, \"r20\": {}, \"r50\": {}, \"m1000\": {}, \"m1e6\": {}}},",
        fmt_f64(lppf_m1),
        fmt_f64(lppf_r20),
        fmt_f64(lppf_r50),
        fmt_f64(lppf_m1000),
        fmt_f64(lppf_m1e6)
    );
    println!(
        "    \"log_pbeta_pair\": {{\"lo\": {}, \"hi\": {}, \"deep\": {}, \"near1\": {}, \"huge_mid\": {}}},",
        fmt_f64(lpbeta_lo),
        fmt_f64(lpbeta_hi),
        fmt_f64(lpbeta_deep),
        fmt_f64(lpbeta_near1),
        fmt_f64(lpbeta_huge_mid)
    );
    println!(
        "    \"inv_log_beta_cdf\": {{\"bulk\": {}, \"m100\": {}, \"m500_a5\": {}, \"m500_a30\": {}, \"m500_a10\": {}, \"r20\": {}}},",
        fmt_f64(ilb_bulk),
        fmt_f64(ilb_m100),
        fmt_f64(ilb_m500_a5),
        fmt_f64(ilb_m500_a30),
        fmt_f64(ilb_m500_a10),
        fmt_f64(ilb_r20)
    );
    println!("    \"trunc_norm\": {{");
    println!(
        "      \"bulk\": {{\"mean\": {}, \"var\": {}, \"min\": {}, \"max\": {}, \"draws\": {}}},",
        fmt_f64(tn_bulk_mean),
        fmt_f64(tn_bulk_var),
        fmt_f64(tn_bulk_min),
        fmt_f64(tn_bulk_max),
        fmt_vec(&tn_bulk_ks)
    );
    println!(
        "      \"tail_8_10\": {{\"mean\": {}, \"var\": {}, \"min\": {}, \"max\": {}, \"draws\": {}}},",
        fmt_f64(tn_tail_mean),
        fmt_f64(tn_tail_var),
        fmt_f64(tn_tail_min),
        fmt_f64(tn_tail_max),
        fmt_vec(&tn_tail_ks)
    );
    println!(
        "      \"narrow_8_8p01\": {{\"mean\": {}, \"var\": {}, \"min\": {}, \"max\": {}, \"draws\": {}}},",
        fmt_f64(tn_narrow_mean),
        fmt_f64(tn_narrow_var),
        fmt_f64(tn_narrow_min),
        fmt_f64(tn_narrow_max),
        fmt_vec(&tn_narrow_ks)
    );
    println!(
        "      \"left_m10_m8\": {{\"mean\": {}, \"var\": {}, \"min\": {}, \"max\": {}, \"draws\": {}}}",
        fmt_f64(tn_left_mean),
        fmt_f64(tn_left_var),
        fmt_f64(tn_left_min),
        fmt_f64(tn_left_max),
        fmt_vec(&tn_left_ks)
    );
    println!("    }}");
    println!("  }}");
    println!("}}");
}
