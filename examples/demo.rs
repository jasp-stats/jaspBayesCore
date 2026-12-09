use std::f64::consts::FRAC_1_SQRT_2;
use std::time::Instant;

use jaspbayes_core::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};

fn main() {
    println!("=== jaspbayes-rs Demo & Timing Benchmark ===\n");

    // 1. JZS Bayesian t-test (1000 calls benchmark)
    let t0 = Instant::now();
    let mut last_bf = 0.0;
    for i in 0..1000 {
        let t = 1.5 + (i as f64) * 0.001;
        let res =
            ttest_bf_from_stat(t, 40, Some(40), FRAC_1_SQRT_2, Alternative::TwoSided).unwrap();
        last_bf = res.bf10;
    }
    let elapsed_tt = t0.elapsed();
    println!(
        "1) 1,000 JZS independent t-tests: {:?} ({:.1} µs/test), last BF10 = {:.4}",
        elapsed_tt,
        elapsed_tt.as_secs_f64() * 1e3,
        last_bf
    );

    // 2. Repeated-Measures Mixed ANOVA with 120 subjects x 4 conditions (480 random params!)
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let norm = Normal::new(0.0, 1.0).unwrap();
    let n_subj = 120usize;
    let conds = ["T1", "T2", "T3", "T4"];

    let mut y = Vec::with_capacity(n_subj * conds.len());
    let mut subj = Vec::with_capacity(n_subj * conds.len());
    let mut within = Vec::with_capacity(n_subj * conds.len());
    let mut between = Vec::with_capacity(n_subj * conds.len());

    for s in 0..n_subj {
        let subj_int = norm.sample(&mut rng) * 2.0;
        let grp = if s < n_subj / 2 {
            "Control"
        } else {
            "Treatment"
        };
        let grp_eff = if grp == "Treatment" { 0.8 } else { 0.0 };
        for (ci, &c) in conds.iter().enumerate() {
            let cond_eff = (ci as f64) * 0.35;
            y.push(10.0 + subj_int + grp_eff + cond_eff + norm.sample(&mut rng));
            subj.push(format!("S{s:03}"));
            within.push(c.to_string());
            between.push(grp.to_string());
        }
    }

    let mut dt = DataTable::new(y).unwrap();
    dt.add_factor("subject", &subj, FactorKind::Random).unwrap();
    dt.add_factor("time", &within, FactorKind::Fixed).unwrap();
    dt.add_factor("group", &between, FactorKind::Fixed).unwrap();

    let terms = vec![
        Term::main("subject"),
        Term::main("time"),
        Term::main("group"),
        Term::interaction(&["time", "group"]),
    ];
    let nuisance = vec![true, false, false, false];

    let t1 = Instant::now();
    let anova_res = anova_bf(
        &dt,
        &terms,
        &nuisance,
        &RScaleConfig::default(),
        &AnovaConfig::default(),
    )
    .unwrap();
    let elapsed_rm = t1.elapsed();

    println!(
        "\n2) Mixed RM-ANOVA (N = {}, 120 random subjects, 5 candidate models, 10k RQMC draws/model): {:?}\n",
        n_subj * conds.len(),
        elapsed_rm
    );
    println!(
        "{:<32} {:>10} {:>14} {:>10}",
        "Model", "P(M|data)", "log(BF10)", "error %"
    );
    println!("{}", "-".repeat(70));
    for row in &anova_res.models {
        println!(
            "{:<32} {:>10.4} {:>14.4} {:>9.3}%",
            row.label,
            row.post_prob,
            row.log_bf10,
            row.rel_error * 100.0
        );
    }

    println!("\nAnalysis of Effects (matched models):");
    for eff in &anova_res.effects_matched_models {
        println!(
            "  {:<15} P(incl)={:.3}  P(incl|data)={:.4}  BF_incl={:.3e}",
            eff.effect, eff.p_incl, eff.p_incl_data, eff.bf_incl
        );
    }
}
