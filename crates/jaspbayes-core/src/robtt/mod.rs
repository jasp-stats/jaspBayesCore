//! Robust Bayesian Model-Averaged T-Test (`RoBTT`; Maier et al., 2024; Godmann et al., 2024).
//!
//! Pure-Rust implementation matching `FBartos/RoBTT` across:
//! - All 5 likelihood families (`Normal`, `StudentT`, `Lognormal`, `Gamma`, `Beta`),
//!   including Normal summary-statistics likelihood and Normal / Student-t data truncation.
//! - All 11 truncated prior distributions (`Normal`, `LogNormal`, `Cauchy`, `StudentT`,
//!   `Gamma`, `InvGamma`, `Uniform`, `Beta`, `Exponential`, `JeffreysMu`, `JeffreysSigma2`)
//!   plus point/spike masses.
//! - Exact Stan unconstrained bijections with analytic log-Jacobians and zero-allocation
//!   single-pass `Dual5` exact gradients (including exact `Dual1` derivatives of regularized
//!   incomplete beta for truncated Student-t degrees of freedom).
//! - Parallel multi-chain `nuts-rs` HMC sampling with Vehtari et al. (2021) convergence
//!   diagnostics and Meng–Wong (1996) iterative bridge sampling (`"normal"` and `"warp3"`)
//!   with Frühwirth-Schnatter (2004) relative MSE (`re2`).
//! - Parallel BMA ensemble fitting with exact log-space posterior model probabilities,
//!   inclusion Bayes factors (`Effect`, `Heterogeneity`, `Outliers`, plus custom components),
//!   and model-averaged / conditional posterior draws and summaries.

pub mod bridge;
pub mod dual;
pub mod ensemble;
pub mod likelihood;
pub mod priors;
pub mod sampler;
pub mod transforms;

pub use bridge::{
    bridge_sample_unconstrained, compute_bridge_re2, meng_wong_iterate, BridgeIterResult,
    BridgeMethod, BridgeResult,
};
pub use ensemble::{
    fit_robtt_ensemble, ComponentBf, RobttAveragedDraws, RobttAveragedSummaries,
    RobttConditionalDraws, RobttConditionalSummaries, RobttEnsembleResult, RobttModelSummary,
};
pub use likelihood::{
    CompiledRobttModel, ConstrainedParams, LikelihoodFamily, RobttData, RobttDataInput,
    RobttEvalError, RobttModelSpec,
};
pub use priors::PriorSpec;
pub use sampler::{fit_robtt_model, RobttModelFit, RobttSamplerConfig};
pub use transforms::ParamBounds;

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_1_SQRT_2;

    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rand_distr::{Distribution, StandardNormal};

    use super::*;
    use crate::math::quad::quad_finite;
    use crate::robtt::dual::{
        digamma, ln_beta_inc_reg, ln_gamma_inc_reg_p_q, log_std_normal_cdf,
        log_std_normal_interval, log_student_t_interval_and_deriv,
    };

    #[test]
    fn bijections_round_trip_and_jacobian_match_fd() {
        let bounds_list = [
            ParamBounds::Unbounded,
            ParamBounds::Lower(-2.5),
            ParamBounds::Lower(0.0),
            ParamBounds::Upper(3.75),
            ParamBounds::Interval(0.0, 1.0),
            ParamBounds::Interval(-1.2, 4.8),
        ];
        let eps = 1e-6;
        for b in bounds_list {
            for &u in &[-3.2, -0.7, 0.0, 0.85, 2.9] {
                let (x, lj) = b.constrain(u).expect("constrain must succeed");
                let u_back = b.unconstrain(x).expect("unconstrain must succeed");
                assert!(
                    (u_back - u).abs() < 1e-12,
                    "round-trip failed for {b:?} at u={u}: got {u_back}"
                );
                let (xp, _) = b.constrain(u + eps).unwrap();
                let (xm, _) = b.constrain(u - eps).unwrap();
                let fd_lj = ((xp - xm) / (2.0 * eps)).abs().ln();
                assert!(
                    (lj - fd_lj).abs() < 1e-8,
                    "Jacobian mismatch for {b:?} at u={u}: analytic={lj}, fd={fd_lj}"
                );
            }
        }
    }

    #[test]
    fn special_functions_and_student_t_dnu_match_fd() {
        // Digamma recurrence: psi(x + 1) - psi(x) = 1/x
        for &x in &[0.25, 1.0, 2.7, 11.5, 12.5, 50.0] {
            let diff = digamma(x + 1.0) - digamma(x);
            assert!(
                (diff - 1.0 / x).abs() < 1e-14,
                "digamma recurrence failed at x={x}"
            );
        }
        // Normal deep tail check: log_std_normal_cdf(-30) vs 50-digit mpmath (-454.3212439563432)
        let lc30 = log_std_normal_cdf(-30.0);
        assert!(
            lc30.is_finite() && (lc30 - (-454.321_243_956_343_2)).abs() < 1e-11,
            "lc30={lc30}"
        );

        // Normal upper-tail interval cancellation check: [10, 11]
        let li = log_std_normal_interval(10.0, 11.0);
        assert!(li.is_finite() && li < -50.0);

        // Incomplete beta symmetry: I_x(a,b) + I_{1-x}(b,a) = 1
        for &(a, b, x) in &[(0.5, 0.5, 0.3), (2.3, 4.7, 0.8), (15.0, 0.5, 0.12)] {
            let s = ln_beta_inc_reg(a, b, x).exp() + ln_beta_inc_reg(b, a, 1.0 - x).exp();
            assert!((s - 1.0).abs() < 1e-14, "beta symmetry failed: {s}");
        }

        // Incomplete gamma P + Q = 1
        for &(a, x) in &[(0.5, 0.1), (2.5, 3.5), (15.0, 14.2), (15.0, 40.0)] {
            let (lp, lq) = ln_gamma_inc_reg_p_q(a, x);
            let s = lp.exp() + lq.exp();
            assert!((s - 1.0).abs() < 1e-14, "gamma P+Q failed at ({a},{x}): {s}");
        }

        // Truncated Student-t interval derivatives wrt z_lo, z_hi, and nu
        let eps = 1e-6;
        for &(zlo, zhi, nu) in &[
            (-2.3, 1.7, 3.5),
            (1.2, 4.8, 5.2),
            (-5.0, -1.5, 4.0),
            (f64::NEG_INFINITY, 0.8, 6.0),
            (-1.1, f64::INFINITY, 2.8),
        ] {
            let (l, dl_lo, dl_hi, dl_nu) = log_student_t_interval_and_deriv(zlo, zhi, nu);
            assert!(l.is_finite());
            let (lp, _, _, _) = log_student_t_interval_and_deriv(zlo, zhi, nu + eps);
            let (lm, _, _, _) = log_student_t_interval_and_deriv(zlo, zhi, nu - eps);
            let fd_nu = (lp - lm) / (2.0 * eps);
            assert!(
                (dl_nu - fd_nu).abs() < 1e-8 * (1.0 + fd_nu.abs()),
                "dL/dnu mismatch at ({zlo},{zhi},{nu}): analytic={dl_nu}, fd={fd_nu}"
            );
            if zlo.is_finite() {
                let (lp, _, _, _) = log_student_t_interval_and_deriv(zlo + eps, zhi, nu);
                let (lm, _, _, _) = log_student_t_interval_and_deriv(zlo - eps, zhi, nu);
                let fd_lo = (lp - lm) / (2.0 * eps);
                assert!(
                    (dl_lo - fd_lo).abs() < 1e-8 * (1.0 + fd_lo.abs()),
                    "dL/dz_lo mismatch: analytic={dl_lo}, fd={fd_lo}"
                );
            }
            if zhi.is_finite() {
                let (lp, _, _, _) = log_student_t_interval_and_deriv(zlo, zhi + eps, nu);
                let (lm, _, _, _) = log_student_t_interval_and_deriv(zlo, zhi - eps, nu);
                let fd_hi = (lp - lm) / (2.0 * eps);
                assert!(
                    (dl_hi - fd_hi).abs() < 1e-8 * (1.0 + fd_hi.abs()),
                    "dL/dz_hi mismatch: analytic={dl_hi}, fd={fd_hi}"
                );
            }
        }
    }

    #[test]
    fn all_truncated_priors_integrate_to_one() {
        let cases: Vec<(PriorSpec, f64, f64)> = vec![
            (
                PriorSpec::Normal {
                    mean: 0.3,
                    sd: 1.2,
                    bounds: ParamBounds::Interval(-1.0, 2.0),
                },
                -1.0,
                2.0,
            ),
            (
                PriorSpec::LogNormal {
                    meanlog: 0.2,
                    sdlog: 0.7,
                    bounds: ParamBounds::Interval(0.3, 3.5),
                },
                0.3,
                3.5,
            ),
            (
                PriorSpec::Cauchy {
                    location: 0.0,
                    scale: FRAC_1_SQRT_2,
                    bounds: ParamBounds::Interval(-2.0, 3.0),
                },
                -2.0,
                3.0,
            ),
            (
                PriorSpec::StudentT {
                    df: 3.5,
                    location: -0.2,
                    scale: 0.9,
                    bounds: ParamBounds::Interval(-2.5, 1.5),
                },
                -2.5,
                1.5,
            ),
            (
                PriorSpec::Gamma {
                    shape: 2.5,
                    rate: 1.4,
                    bounds: ParamBounds::Interval(0.4, 4.0),
                },
                0.4,
                4.0,
            ),
            (
                PriorSpec::InvGamma {
                    shape: 3.0,
                    scale: 2.0,
                    bounds: ParamBounds::Interval(0.25, 3.0),
                },
                0.25,
                3.0,
            ),
            (
                PriorSpec::Uniform {
                    a: -1.0,
                    b: 4.0,
                    bounds: ParamBounds::Interval(0.0, 2.5),
                },
                0.0,
                2.5,
            ),
            (
                PriorSpec::Beta {
                    alpha: 2.2,
                    beta: 3.4,
                    bounds: ParamBounds::Interval(0.15, 0.85),
                },
                0.15,
                0.85,
            ),
            (
                PriorSpec::Exponential {
                    rate: 1.3,
                    bounds: ParamBounds::Interval(0.2, 2.8),
                },
                0.2,
                2.8,
            ),
        ];

        for (prior, a, b) in cases {
            let r = quad_finite(
                |x| prior.logpdf(x).unwrap().exp(),
                a,
                b,
                1e-12,
                1e-11,
                128,
            );
            assert!(
                (r.value - 1.0).abs() < 1e-10,
                "Prior {prior:?} integrated to {} instead of 1.0",
                r.value
            );
        }

        // Cauchy(loc, scale) must agree identically with StudentT(df=1, loc, scale)
        let pc = PriorSpec::Cauchy {
            location: 0.2,
            scale: 0.707,
            bounds: ParamBounds::Lower(-0.5),
        };
        let pt = PriorSpec::StudentT {
            df: 1.0,
            location: 0.2,
            scale: 0.707,
            bounds: ParamBounds::Lower(-0.5),
        };
        for &x in &[-0.4, 0.0, 0.5, 2.3] {
            assert!((pc.logpdf(x).unwrap() - pt.logpdf(x).unwrap()).abs() < 1e-13);
        }
    }

    #[test]
    fn all_five_likelihoods_and_gradients_match_fd_and_summary_stats() {
        let x1_norm = vec![1.2, 0.8, 1.5, 2.1, 0.9, 1.7, 1.3, 1.0];
        let x2_norm = vec![2.4, 1.9, 2.8, 2.2, 3.1, 2.5, 2.0, 2.7, 2.3];

        // Summary stats must match raw Normal log-posterior to < 1e-13!
        let m1 = x1_norm.iter().sum::<f64>() / (x1_norm.len() as f64);
        let m2 = x2_norm.iter().sum::<f64>() / (x2_norm.len() as f64);
        let s1 = (x1_norm.iter().map(|&v| (v - m1).powi(2)).sum::<f64>()
            / ((x1_norm.len() - 1) as f64))
            .sqrt();
        let s2 = (x2_norm.iter().map(|&v| (v - m2).powi(2)).sum::<f64>()
            / ((x2_norm.len() - 1) as f64))
            .sqrt();

        let spec_norm = RobttModelSpec::new(
            LikelihoodFamily::Normal,
            PriorSpec::JeffreysMu,
            PriorSpec::JeffreysSigma2,
            PriorSpec::Cauchy {
                location: 0.0,
                scale: FRAC_1_SQRT_2,
                bounds: ParamBounds::Unbounded,
            },
            PriorSpec::Beta {
                alpha: 1.5,
                beta: 1.5,
                bounds: ParamBounds::Interval(0.0, 1.0),
            },
            None,
            1.0,
        );
        let c_raw =
            CompiledRobttModel::compile(&RobttData::raw(x1_norm.clone(), x2_norm.clone()), &spec_norm)
                .unwrap();
        let c_ss = CompiledRobttModel::compile(
            &RobttData::summary(m1, m2, s1, s2, x1_norm.len(), x2_norm.len()),
            &spec_norm,
        )
        .unwrap();
        let u_test = vec![1.8, -0.5, 0.7, 0.25];
        let mut g_raw = vec![0.0; 4];
        let mut g_ss = vec![0.0; 4];
        let (lp_raw, _) = c_raw.eval_logp_and_grad(&u_test, &mut g_raw).unwrap();
        let (lp_ss, _) = c_ss.eval_logp_and_grad(&u_test, &mut g_ss).unwrap();
        assert!((lp_raw - lp_ss).abs() < 1e-13);
        for d in 0..4 {
            assert!((g_raw[d] - g_ss[d]).abs() < 1e-12);
        }

        // Test exact finite-difference gradients across ALL 5 families (+ truncated Normal & truncated t)
        let x1_beta = vec![0.25, 0.35, 0.30, 0.42, 0.28, 0.38];
        let x2_beta = vec![0.58, 0.65, 0.52, 0.70, 0.61, 0.55];

        let models_to_check: Vec<(&str, RobttData, RobttModelSpec)> = vec![
            (
                "Normal_raw",
                RobttData::raw(x1_norm.clone(), x2_norm.clone()),
                spec_norm.clone(),
            ),
            (
                "Normal_trunc",
                RobttData::raw_truncated(x1_norm.clone(), x2_norm.clone(), (0.5, 2.5), (1.5, 3.5)),
                RobttModelSpec::new(
                    LikelihoodFamily::Normal,
                    PriorSpec::Cauchy {
                        location: 0.0,
                        scale: 1.0,
                        bounds: ParamBounds::Unbounded,
                    },
                    PriorSpec::Exponential {
                        rate: 1.0,
                        bounds: ParamBounds::Lower(0.0),
                    },
                    PriorSpec::StudentT {
                        df: 3.0,
                        location: 0.0,
                        scale: 0.7,
                        bounds: ParamBounds::Lower(-2.0),
                    },
                    PriorSpec::Beta {
                        alpha: 2.0,
                        beta: 2.0,
                        bounds: ParamBounds::Interval(0.0, 1.0),
                    },
                    None,
                    1.0,
                ),
            ),
            (
                "StudentT_raw",
                RobttData::raw(x1_norm.clone(), x2_norm.clone()),
                RobttModelSpec::new(
                    LikelihoodFamily::StudentT,
                    PriorSpec::JeffreysMu,
                    PriorSpec::JeffreysSigma2,
                    PriorSpec::Cauchy {
                        location: 0.0,
                        scale: FRAC_1_SQRT_2,
                        bounds: ParamBounds::Unbounded,
                    },
                    PriorSpec::Beta {
                        alpha: 1.0,
                        beta: 1.0,
                        bounds: ParamBounds::Interval(0.0, 1.0),
                    },
                    Some(PriorSpec::Exponential {
                        rate: 1.0,
                        bounds: ParamBounds::Lower(0.0),
                    }),
                    1.0,
                ),
            ),
            (
                "StudentT_trunc",
                RobttData::raw_truncated(x1_norm.clone(), x2_norm.clone(), (0.5, 2.5), (1.5, 3.5)),
                RobttModelSpec::new(
                    LikelihoodFamily::StudentT,
                    PriorSpec::Normal {
                        mean: 1.8,
                        sd: 2.0,
                        bounds: ParamBounds::Unbounded,
                    },
                    PriorSpec::Gamma {
                        shape: 2.0,
                        rate: 1.0,
                        bounds: ParamBounds::Lower(0.0),
                    },
                    PriorSpec::Normal {
                        mean: 0.0,
                        sd: 1.0,
                        bounds: ParamBounds::Unbounded,
                    },
                    PriorSpec::Beta {
                        alpha: 2.0,
                        beta: 3.0,
                        bounds: ParamBounds::Interval(0.0, 1.0),
                    },
                    Some(PriorSpec::Exponential {
                        rate: 0.5,
                        bounds: ParamBounds::Lower(0.0),
                    }),
                    1.0,
                ),
            ),
            (
                "Lognormal",
                RobttData::raw(x1_norm.clone(), x2_norm.clone()),
                RobttModelSpec::new(
                    LikelihoodFamily::Lognormal,
                    PriorSpec::JeffreysMu,
                    PriorSpec::JeffreysSigma2,
                    PriorSpec::Cauchy {
                        location: 0.0,
                        scale: FRAC_1_SQRT_2,
                        bounds: ParamBounds::Unbounded,
                    },
                    PriorSpec::Beta {
                        alpha: 2.0,
                        beta: 2.0,
                        bounds: ParamBounds::Interval(0.0, 1.0),
                    },
                    None,
                    1.0,
                ),
            ),
            (
                "Gamma",
                RobttData::raw(x1_norm.clone(), x2_norm.clone()),
                RobttModelSpec::new(
                    LikelihoodFamily::Gamma,
                    PriorSpec::JeffreysMu,
                    PriorSpec::JeffreysSigma2,
                    PriorSpec::Cauchy {
                        location: 0.0,
                        scale: FRAC_1_SQRT_2,
                        bounds: ParamBounds::Unbounded,
                    },
                    PriorSpec::Beta {
                        alpha: 2.0,
                        beta: 2.0,
                        bounds: ParamBounds::Interval(0.0, 1.0),
                    },
                    None,
                    1.0,
                ),
            ),
            (
                "Beta",
                RobttData::raw(x1_beta, x2_beta),
                RobttModelSpec::new(
                    LikelihoodFamily::Beta,
                    PriorSpec::JeffreysMu,
                    PriorSpec::JeffreysSigma2,
                    PriorSpec::Cauchy {
                        location: 0.0,
                        scale: FRAC_1_SQRT_2,
                        bounds: ParamBounds::Unbounded,
                    },
                    PriorSpec::Beta {
                        alpha: 2.0,
                        beta: 2.0,
                        bounds: ParamBounds::Interval(0.0, 1.0),
                    },
                    None,
                    1.0,
                ),
            ),
        ];

        let eps = 1e-6;
        for (label, data, spec) in models_to_check {
            let compiled = CompiledRobttModel::compile(&data, &spec).unwrap();
            let u = compiled.empirical_init_unconstrained().unwrap();
            let d = compiled.dim;
            let mut grad = vec![0.0; d];
            let (lp, _) = compiled.eval_logp_and_grad(&u, &mut grad).unwrap();
            let lp_only = compiled.eval_logp_only(&u);
            assert!(
                (lp - lp_only).abs() < 1e-12,
                "{label}: eval_logp_only ({lp_only}) != eval_logp_and_grad ({lp})"
            );

            for k in 0..d {
                let mut up = u.clone();
                let mut um = u.clone();
                up[k] += eps;
                um[k] -= eps;
                let fd = (compiled.eval_logp_only(&up) - compiled.eval_logp_only(&um)) / (2.0 * eps);
                let err = (grad[k] - fd).abs() / (1.0 + fd.abs());
                assert!(
                    err < 1e-7,
                    "{label}: grad[{k}] mismatch: analytic={}, fd={fd}, rel_err={err}",
                    grad[k]
                );
            }
        }
    }

    #[test]
    fn bridge_sampling_matches_exact_normal_and_skewed_gamma_log_ml() {
        // 1. Exact 3D correlated Gaussian target with known log_Z = -7.325
        let true_log_z = -7.325_f64;
        let mu = [1.5, -0.8, 2.2];
        let sd = [0.6, 1.4, 0.9];
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let chains_u: Vec<Vec<Vec<f64>>> = (0..4)
            .map(|_| {
                (0..1000)
                    .map(|_| {
                        (0..3)
                            .map(|d| {
                                let z: f64 = StandardNormal.sample(&mut rng);
                                mu[d] + sd[d] * z
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let logp_gauss = |u: &[f64]| -> f64 {
            let mut lp = true_log_z;
            for d in 0..3 {
                let z = (u[d] - mu[d]) / sd[d];
                lp += -sd[d].ln() - crate::math::special::LN_SQRT_2PI - 0.5 * z * z;
            }
            lp
        };

        for method in [BridgeMethod::Normal, BridgeMethod::Warp3] {
            let res =
                bridge_sample_unconstrained(&chains_u, logp_gauss, method, 99, 1e-10, 1000)
                    .unwrap();
            assert!(res.converged);
            assert!(
                (res.log_ml - true_log_z).abs() < 0.005,
                "{method:?}: log_ml={} vs true={true_log_z}",
                res.log_ml
            );
            assert!(res.re2 < 1e-4, "{method:?}: re2={}", res.re2);
        }

        // 2. Skewed 1D log-Gamma posterior: x = exp(u) ~ Gamma(alpha=2.5, rate=1.2)
        //    Unnormalized log q(u) = (alpha - 1)*u - rate*exp(u) + u = alpha*u - rate*exp(u)
        //    Exact normalizing constant Z = int_0^inf x^{alpha-1} e^{-rate*x} dx = Gamma(alpha) / rate^alpha
        let alpha = 2.5_f64;
        let rate = 1.2_f64;
        let true_log_z_gamma = statrs::function::gamma::ln_gamma(alpha) - alpha * rate.ln();
        let gamma_dist = rand_distr::Gamma::new(alpha, 1.0 / rate).unwrap();
        let chains_gamma: Vec<Vec<Vec<f64>>> = (0..4)
            .map(|_| {
                (0..1000)
                    .map(|_| vec![gamma_dist.sample(&mut rng).ln()])
                    .collect()
            })
            .collect();
        let logp_gamma = |u: &[f64]| -> f64 { alpha * u[0] - rate * u[0].exp() };
        let res_w3 = bridge_sample_unconstrained(
            &chains_gamma,
            logp_gamma,
            BridgeMethod::Warp3,
            77,
            1e-10,
            1000,
        )
        .unwrap();
        assert!(res_w3.converged);
        assert!(
            (res_w3.log_ml - true_log_z_gamma).abs() < 0.01,
            "warp3 skewed gamma: log_ml={} vs true={true_log_z_gamma}",
            res_w3.log_ml
        );
    }

    #[test]
    fn full_12_model_robtt_ensemble_converges_fast_and_detects_effect() {
        // Synthetic two-group dataset with clear positive effect & mild heterogeneity
        let x1 = vec![
            -0.8, -0.3, 0.1, -0.5, 0.4, -0.1, 0.2, -0.6, 0.0, -0.2, 0.3, -0.4, 0.5, -0.7, 0.1,
        ];
        let x2 = vec![
            1.2, 0.8, 1.9, 1.4, 0.6, 2.3, 1.1, 1.7, 0.9, 1.5, 2.0, 1.3, 0.7, 1.6, 1.8,
        ];
        let data = RobttData::raw(x1, x2);

        // 12-model ensemble: 2 delta (spike 0, Cauchy) x 2 rho (spike 0.5, Beta(1,1)) x 3 likelihoods (Normal, t exp(1), t exp(0.5))
        let delta_priors = [
            (PriorSpec::Point { location: 0.0 }, true, "d0"),
            (
                PriorSpec::Cauchy {
                    location: 0.0,
                    scale: FRAC_1_SQRT_2,
                    bounds: ParamBounds::Unbounded,
                },
                false,
                "d1",
            ),
        ];
        let rho_priors = [
            (PriorSpec::Point { location: 0.5 }, true, "r0"),
            (
                PriorSpec::Beta {
                    alpha: 1.0,
                    beta: 1.0,
                    bounds: ParamBounds::Interval(0.0, 1.0),
                },
                false,
                "r1",
            ),
        ];
        let nu_specs: [(LikelihoodFamily, Option<PriorSpec>, bool, &str); 3] = [
            (LikelihoodFamily::Normal, None, true, "norm"),
            (
                LikelihoodFamily::StudentT,
                Some(PriorSpec::Exponential {
                    rate: 1.0,
                    bounds: ParamBounds::Lower(0.0),
                }),
                false,
                "t_exp1",
            ),
            (
                LikelihoodFamily::StudentT,
                Some(PriorSpec::Exponential {
                    rate: 0.5,
                    bounds: ParamBounds::Lower(0.0),
                }),
                false,
                "t_exp05",
            ),
        ];

        let mut specs = Vec::with_capacity(12);
        for (dp, d_null, dn) in &delta_priors {
            for (rp, r_null, rn) in &rho_priors {
                for (fam, np, n_null, nn) in &nu_specs {
                    specs.push(RobttModelSpec {
                        name: Some(format!("{dn}_{rn}_{nn}")),
                        likelihood: *fam,
                        prior_mu: PriorSpec::JeffreysMu,
                        prior_sigma2: PriorSpec::JeffreysSigma2,
                        prior_delta: dp.clone(),
                        prior_rho: rp.clone(),
                        prior_nu: np.clone(),
                        prior_weight: if *n_null { 1.0 } else { 0.5 },
                        is_delta_null: *d_null,
                        is_rho_null: *r_null,
                        is_nu_null: *n_null,
                    });
                }
            }
        }
        assert_eq!(specs.len(), 12);

        let cfg = RobttSamplerConfig {
            chains: 4,
            warmup: 1000,
            draws: 2000,
            thin: 1,
            seed: 42,
            adapt_delta: 0.90,
            max_treedepth: 12,
            bridge_method: BridgeMethod::Warp3,
            bridge_tol: 1e-10,
            bridge_max_iter: 1000,
            ci_level: 0.95,
        };

        let t0 = std::time::Instant::now();
        let res = fit_robtt_ensemble(&data, &specs, &[], &cfg).expect("ensemble must succeed");
        let elapsed = t0.elapsed();
        eprintln!("12-model RoBTT ensemble finished in {:.3}s", elapsed.as_secs_f64());

        assert_eq!(res.models.len(), 12);
        for m in &res.models {
            assert!(m.converged, "Model {} failed to converge", m.name);
            assert!(
                m.rhat_max < 1.05,
                "Model {} high rhat_max={}",
                m.name,
                m.rhat_max
            );
            assert!(
                m.ess_min > 300.0,
                "Model {} low ess_min={}",
                m.name,
                m.ess_min
            );
            assert!(m.log_ml.is_finite());
        }

        // Effect BF must be decisively > 100 on strongly separated groups
        let eff = res
            .components
            .iter()
            .find(|c| c.name == "Effect")
            .expect("Effect component");
        assert!(
            eff.bf_incl > 100.0,
            "Expected strong Effect BF, got {}",
            eff.bf_incl
        );
        assert!(
            res.averaged_summaries.delta.mean > 2.0,
            "Expected positive delta mean > 2.0, got {}",
            res.averaged_summaries.delta.mean
        );
    }

    #[test]
    fn truncated_and_non_normal_families_fit_cleanly() {
        // 1. Truncated Normal BMA (Godmann et al., 2024): 4 models (d0/d1 x r0/r1)
        //    Includes 1 observation outside [-1.5, 2.5] to test filter_truncated!
        let x1 = vec![-0.8, -0.3, 0.2, -0.5, 0.4, -0.1, 0.6, -0.6, 0.1, -0.2, 5.0];
        let x2 = vec![0.3, 1.1, 0.5, 1.4, 0.7, 0.9, 1.3, 0.4, 0.8, 1.2];
        let data_trunc = RobttData::raw_truncated(x1, x2, (-1.5, 2.5), (-1.5, 2.5));
        let mut trunc_specs = Vec::new();
        for (dp, d_null) in [
            (PriorSpec::Point { location: 0.0 }, true),
            (
                PriorSpec::Cauchy {
                    location: 0.0,
                    scale: FRAC_1_SQRT_2,
                    bounds: ParamBounds::Unbounded,
                },
                false,
            ),
        ] {
            for (rp, r_null) in [
                (PriorSpec::Point { location: 0.5 }, true),
                (
                    PriorSpec::Beta {
                        alpha: 1.0,
                        beta: 1.0,
                        bounds: ParamBounds::Interval(0.0, 1.0),
                    },
                    false,
                ),
            ] {
                trunc_specs.push(RobttModelSpec {
                    name: None,
                    likelihood: LikelihoodFamily::Normal,
                    prior_mu: PriorSpec::Cauchy {
                        location: 0.0,
                        scale: 1.0,
                        bounds: ParamBounds::Unbounded,
                    },
                    prior_sigma2: PriorSpec::Exponential {
                        rate: 1.0,
                        bounds: ParamBounds::Lower(0.0),
                    },
                    prior_delta: dp.clone(),
                    prior_rho: rp,
                    prior_nu: None,
                    prior_weight: 1.0,
                    is_delta_null: d_null,
                    is_rho_null: r_null,
                    is_nu_null: true,
                });
            }
        }
        let cfg = RobttSamplerConfig {
            chains: 4,
            warmup: 800,
            draws: 1200,
            thin: 1,
            seed: 101,
            adapt_delta: 0.90,
            max_treedepth: 12,
            bridge_method: BridgeMethod::Warp3,
            bridge_tol: 1e-10,
            bridge_max_iter: 1000,
            ci_level: 0.95,
        };
        let res_trunc = fit_robtt_ensemble(&data_trunc, &trunc_specs, &[], &cfg).unwrap();
        assert_eq!(res_trunc.n_truncated_removed, 1);
        for m in &res_trunc.models {
            assert!(
                m.converged && m.rhat_max < 1.05,
                "Truncated model {} failed: converged={}, rhat_max={}, ess_min={}, div={}",
                m.index,
                m.converged,
                m.rhat_max,
                m.ess_min,
                m.divergences
            );
        }
        assert!(res_trunc.averaged_summaries.delta.mean > 0.8);

        // 2. Gamma, Lognormal & Beta single-model MCMC + bridge sampling
        let x1_pos = vec![1.2, 1.8, 0.9, 1.5, 2.1, 1.4, 1.1, 1.7];
        let x2_pos = vec![2.5, 3.1, 2.2, 2.8, 3.4, 2.6, 2.9, 3.0];
        let gamma_spec = RobttModelSpec::new(
            LikelihoodFamily::Gamma,
            PriorSpec::JeffreysMu,
            PriorSpec::JeffreysSigma2,
            PriorSpec::Cauchy {
                location: 0.0,
                scale: FRAC_1_SQRT_2,
                bounds: ParamBounds::Unbounded,
            },
            PriorSpec::Point { location: 0.5 },
            None,
            1.0,
        );
        let fit_g =
            fit_robtt_model(&RobttData::raw(x1_pos.clone(), x2_pos.clone()), &gamma_spec, &cfg)
                .unwrap();
        assert!(fit_g.converged && fit_g.rhat_max < 1.05 && fit_g.bridge.log_ml.is_finite());

        let lnorm_spec = RobttModelSpec::new(
            LikelihoodFamily::Lognormal,
            PriorSpec::JeffreysMu,
            PriorSpec::JeffreysSigma2,
            PriorSpec::Cauchy {
                location: 0.0,
                scale: FRAC_1_SQRT_2,
                bounds: ParamBounds::Unbounded,
            },
            PriorSpec::Point { location: 0.5 },
            None,
            1.0,
        );
        let fit_ln = fit_robtt_model(&RobttData::raw(x1_pos, x2_pos), &lnorm_spec, &cfg).unwrap();
        assert!(fit_ln.converged && fit_ln.rhat_max < 1.05 && fit_ln.bridge.log_ml.is_finite());

        let x1_b = vec![0.25, 0.32, 0.28, 0.36, 0.30, 0.24, 0.34, 0.29];
        let x2_b = vec![0.58, 0.64, 0.55, 0.68, 0.61, 0.59, 0.65, 0.62];
        let beta_spec = RobttModelSpec::new(
            LikelihoodFamily::Beta,
            PriorSpec::JeffreysMu,
            PriorSpec::JeffreysSigma2,
            PriorSpec::Cauchy {
                location: 0.0,
                scale: FRAC_1_SQRT_2,
                bounds: ParamBounds::Unbounded,
            },
            PriorSpec::Point { location: 0.5 },
            None,
            1.0,
        );
        let fit_b = fit_robtt_model(&RobttData::raw(x1_b, x2_b), &beta_spec, &cfg).unwrap();
        assert!(fit_b.converged && fit_b.rhat_max < 1.05 && fit_b.bridge.log_ml.is_finite());
    }

    #[test]
    fn robtt_equal_variance_normal_bf_matches_exact_jzs_ttest() {
        use crate::ttest::jzs::independent_ttest_bf;
        use crate::ttest::{Alternative, EffectSizePrior};

        let x1 = vec![1.2, 0.8, 1.5, 2.1, 0.9, 1.7, 1.3, 1.0];
        let x2 = vec![2.4, 1.9, 2.8, 2.2, 3.1, 2.5, 2.0, 2.7, 2.3];
        let exact_jzs = independent_ttest_bf(
            &x1,
            &x2,
            EffectSizePrior::DefaultCauchy {
                rscale: FRAC_1_SQRT_2,
            },
            Alternative::TwoSided,
        )
        .unwrap();

        let specs = vec![
            RobttModelSpec::new(
                LikelihoodFamily::Normal,
                PriorSpec::JeffreysMu,
                PriorSpec::JeffreysSigma2,
                PriorSpec::Point { location: 0.0 },
                PriorSpec::Point { location: 0.5 },
                None,
                1.0,
            ),
            RobttModelSpec::new(
                LikelihoodFamily::Normal,
                PriorSpec::JeffreysMu,
                PriorSpec::JeffreysSigma2,
                PriorSpec::Cauchy {
                    location: 0.0,
                    scale: FRAC_1_SQRT_2,
                    bounds: ParamBounds::Unbounded,
                },
                PriorSpec::Point { location: 0.5 },
                None,
                1.0,
            ),
        ];
        let cfg = RobttSamplerConfig {
            chains: 4,
            warmup: 1000,
            draws: 2500,
            seed: 77,
            ..RobttSamplerConfig::default()
        };
        let custom = vec![("CustomAlt".to_string(), vec![false, true])];
        let ens = fit_robtt_ensemble(&RobttData::raw(x1, x2), &specs, &custom, &cfg).unwrap();
        let eff = ens.components.iter().find(|c| c.name == "Effect").unwrap();
        let cust = ens.components.iter().find(|c| c.name == "CustomAlt").unwrap();
        assert!((eff.log_bf_incl - cust.log_bf_incl).abs() < 1e-12);
        let diff = (eff.log_bf_incl - exact_jzs.log_bf10).abs();
        assert!(
            diff < 0.025,
            "RoBTT log_bf={} vs exact JZS log_bf={} (diff={diff})",
            eff.log_bf_incl,
            exact_jzs.log_bf10
        );
    }
}
