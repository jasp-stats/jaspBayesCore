//! Reversible-jump Metropolis-Hastings tree proposals (BIRTH, DEATH, CHANGE, SWAP)
//! with exact Chipman, George & McCulloch (1998, 2010) / Linero (2018) Hastings ratios.

use rand::Rng;

use crate::bart::cutpoints::BartCutpoints;
use crate::bart::priors::tree_split_prior;
use crate::bart::tree::{leaf_log_marginal_contrib, BartTree};

/// Base move selection probabilities for trees with at least 1 internal node.
pub const P_BIRTH_BASE: f64 = 0.25;
pub const P_DEATH_BASE: f64 = 0.25;
pub const P_CHANGE_BASE: f64 = 0.40;
pub const P_SWAP_BASE: f64 = 0.10;

/// Reusable scratch workspace eliminating per-step heap allocations during MCMC.
#[derive(Debug, Default)]
pub struct MoveScratch {
    pub growable: Vec<usize>,
    pub nogs: Vec<usize>,
    pub avail_vars: Vec<(usize, usize, usize)>,
    pub swap_pairs: Vec<(usize, usize)>,
    pub subtree_leaves: Vec<usize>,
    pub in_subtree: Vec<bool>,
    pub old_w: Vec<f64>,
    pub old_s: Vec<f64>,
    pub new_w: Vec<f64>,
    pub new_s: Vec<f64>,
    pub new_n: Vec<usize>,
    pub leaf_w: Vec<f64>,
    pub leaf_s: Vec<f64>,
}

/// Shared tree-step context passed into each RJMCMC proposal.
pub struct TreeMoveCtx<'a> {
    pub cuts: &'a BartCutpoints,
    pub residuals: &'a [f64],
    pub weights: &'a [f64],
    pub s_weights: &'a [f64],
    pub tau2: f64,
    pub sigma2: f64,
    pub base: f64,
    pub power: f64,
    pub min_leaf_obs: usize,
}

/// Sample an active variable `(var_idx, lo, hi)` from `avail_vars` proportional to `s_weights[var_idx]`.
fn sample_var_weighted<R: Rng + ?Sized>(
    avail_vars: &[(usize, usize, usize)],
    s_weights: &[f64],
    rng: &mut R,
) -> Option<(usize, usize, usize)> {
    let mut total = 0.0;
    for &(v, _, _) in avail_vars {
        total += s_weights[v];
    }
    if !(total.is_finite() && total > 0.0) {
        return None;
    }
    let mut target = rng.gen::<f64>() * total;
    for &entry in avail_vars {
        target -= s_weights[entry.0];
        if target <= 0.0 {
            return Some(entry);
        }
    }
    avail_vars.last().copied()
}

/// Execute one reversible-jump Metropolis-Hastings move on `tree` (updating `leaf_assign` in place).
/// Returns `true` if the proposal was accepted.
pub fn metropolis_tree_step<R: Rng + ?Sized>(
    tree: &mut BartTree,
    leaf_assign: &mut [usize],
    ctx: &TreeMoveCtx<'_>,
    scratch: &mut MoveScratch,
    rng: &mut R,
) -> bool {
    if ctx.cuts.p_active() == 0 {
        return false;
    }
    if tree.n_internal == 0 {
        return propose_birth(tree, leaf_assign, ctx, scratch, rng);
    }

    let u: f64 = rng.gen();
    if u < P_BIRTH_BASE {
        propose_birth(tree, leaf_assign, ctx, scratch, rng)
    } else if u < P_BIRTH_BASE + P_DEATH_BASE {
        propose_death(tree, leaf_assign, ctx, scratch, rng)
    } else if u < P_BIRTH_BASE + P_DEATH_BASE + P_CHANGE_BASE {
        propose_change(tree, leaf_assign, ctx, scratch, rng)
    } else {
        propose_swap(tree, leaf_assign, ctx, scratch, rng)
    }
}

/// Exact RJMCMC **BIRTH** proposal: select a growable leaf $\eta$ uniformly from $b(T)$ growable
/// leaves, draw $(v, c)$ from the tree rule prior $\tilde{s}_v(\eta) / n_c(\eta, v)$, enforce
/// minimum leaf occupancy, and accept with exact Metropolis-Hastings ratio:
///
/// ```text
/// log r_BIRTH = log(p_split(d)) + log(1 - p_split_eff(L)) + log(1 - p_split_eff(R))
///               - log(1 - p_split(d))
///               + log(P_D(T') * b(T) / (P_B(T) * w_2(T')))
///               + ell(W_L, S_L) + ell(W_R, S_R) - ell(W_eta, S_eta)
/// ```
// @method: bart-rjmcmc-birth
pub fn propose_birth<R: Rng + ?Sized>(
    tree: &mut BartTree,
    leaf_assign: &mut [usize],
    ctx: &TreeMoveCtx<'_>,
    scratch: &mut MoveScratch,
    rng: &mut R,
) -> bool {
    tree.collect_growable_leaves(ctx.cuts, &mut scratch.growable);
    let n_grow = scratch.growable.len();
    if n_grow == 0 {
        return false;
    }

    let leaf_id = scratch.growable[rng.gen_range(0..n_grow)];
    tree.available_vars(leaf_id, ctx.cuts, &mut scratch.avail_vars);
    let Some((var_idx, lo, hi)) = sample_var_weighted(&scratch.avail_vars, ctx.s_weights, rng)
    else {
        return false;
    };
    let cut_idx = rng.gen_range(lo..=hi);

    // Single pass to accumulate left/right sufficient statistics and check min_leaf_obs.
    let mut n_l = 0usize;
    let mut n_r = 0usize;
    let mut w_l = 0.0;
    let mut s_l = 0.0;
    let mut w_r = 0.0;
    let mut s_r = 0.0;

    for i in 0..ctx.residuals.len() {
        if leaf_assign[i] == leaf_id {
            let wi = ctx.weights[i];
            let ri = ctx.residuals[i];
            if ctx.cuts.goes_left(i, var_idx, cut_idx) {
                n_l += 1;
                w_l += wi;
                s_l += wi * ri;
            } else {
                n_r += 1;
                w_r += wi;
                s_r += wi * ri;
            }
        }
    }

    if n_l < ctx.min_leaf_obs || n_r < ctx.min_leaf_obs {
        return false;
    }

    // Exact growability of left and right children after splitting leaf_id at (var_idx, cut_idx).
    let has_other_var = scratch.avail_vars.len() >= 2;
    let left_growable = has_other_var || cut_idx > lo;
    let right_growable = has_other_var || cut_idx < hi;

    // Exact nog count in T' after the birth.
    tree.collect_nog_nodes(&mut scratch.nogs);
    let n_nog_cur = scratch.nogs.len();
    let n_nog_after = match tree.nodes[leaf_id].parent {
        None => 1,
        Some(par) => {
            if tree.is_nog(par) {
                n_nog_cur
            } else {
                n_nog_cur + 1
            }
        }
    };

    let p_birth_cur = if tree.n_internal == 0 {
        1.0
    } else {
        P_BIRTH_BASE
    };
    let p_death_after = P_DEATH_BASE;

    let d = tree.nodes[leaf_id].depth;
    let p_split_d = tree_split_prior(d, ctx.base, ctx.power);
    let p_split_child = tree_split_prior(d + 1, ctx.base, ctx.power);
    let log_not_l = if left_growable {
        (1.0 - p_split_child).ln()
    } else {
        0.0
    };
    let log_not_r = if right_growable {
        (1.0 - p_split_child).ln()
    } else {
        0.0
    };

    let log_prior_prop = p_split_d.ln() + log_not_l + log_not_r - (1.0 - p_split_d).ln()
        + ((p_death_after * n_grow as f64) / (p_birth_cur * n_nog_after as f64)).ln();

    let log_lik_diff = leaf_log_marginal_contrib(w_l, s_l, ctx.tau2, ctx.sigma2)
        + leaf_log_marginal_contrib(w_r, s_r, ctx.tau2, ctx.sigma2)
        - leaf_log_marginal_contrib(w_l + w_r, s_l + s_r, ctx.tau2, ctx.sigma2);

    let log_alpha = log_prior_prop + log_lik_diff;
    let u: f64 = rng.gen::<f64>().clamp(1e-300, 1.0);
    if u.ln() < log_alpha {
        let (l_id, r_id) = tree.apply_birth(leaf_id, var_idx, cut_idx);
        for (i, slot) in leaf_assign.iter_mut().enumerate() {
            if *slot == leaf_id {
                *slot = if ctx.cuts.goes_left(i, var_idx, cut_idx) {
                    l_id
                } else {
                    r_id
                };
            }
        }
        true
    } else {
        false
    }
}

/// Exact RJMCMC **DEATH** proposal: select a nog internal node $\eta$ uniformly from $w_2(T)$
/// nog nodes, propose collapsing its two leaf children back into $\eta$, and accept with the
/// exact reciprocal Hastings ratio of [`propose_birth`].
// @method: bart-rjmcmc-death
pub fn propose_death<R: Rng + ?Sized>(
    tree: &mut BartTree,
    leaf_assign: &mut [usize],
    ctx: &TreeMoveCtx<'_>,
    scratch: &mut MoveScratch,
    rng: &mut R,
) -> bool {
    tree.collect_nog_nodes(&mut scratch.nogs);
    let n_nog = scratch.nogs.len();
    if n_nog == 0 {
        return false;
    }

    let nog_id = scratch.nogs[rng.gen_range(0..n_nog)];
    let l_id = tree.nodes[nog_id].left.expect("nog node has left child");
    let r_id = tree.nodes[nog_id].right.expect("nog node has right child");

    let mut w_l = 0.0;
    let mut s_l = 0.0;
    let mut w_r = 0.0;
    let mut s_r = 0.0;
    for i in 0..ctx.residuals.len() {
        let lid = leaf_assign[i];
        if lid == l_id {
            let wi = ctx.weights[i];
            w_l += wi;
            s_l += wi * ctx.residuals[i];
        } else if lid == r_id {
            let wi = ctx.weights[i];
            w_r += wi;
            s_r += wi * ctx.residuals[i];
        }
    }

    tree.collect_growable_leaves(ctx.cuts, &mut scratch.growable);
    let n_grow_cur = scratch.growable.len();
    let left_growable = tree.is_growable(l_id, ctx.cuts);
    let right_growable = tree.is_growable(r_id, ctx.cuts);
    // After collapse, nog_id itself is guaranteed growable (it currently holds a valid rule).
    let n_grow_after = n_grow_cur - (left_growable as usize) - (right_growable as usize) + 1;

    let p_death_cur = P_DEATH_BASE;
    let p_birth_after = if tree.n_internal == 1 {
        1.0
    } else {
        P_BIRTH_BASE
    };

    let d = tree.nodes[nog_id].depth;
    let p_split_d = tree_split_prior(d, ctx.base, ctx.power);
    let p_split_child = tree_split_prior(d + 1, ctx.base, ctx.power);
    let log_not_l = if left_growable {
        (1.0 - p_split_child).ln()
    } else {
        0.0
    };
    let log_not_r = if right_growable {
        (1.0 - p_split_child).ln()
    } else {
        0.0
    };

    let log_prior_prop = (1.0 - p_split_d).ln() - p_split_d.ln() - log_not_l - log_not_r
        + ((p_birth_after * n_nog as f64) / (p_death_cur * n_grow_after as f64)).ln();

    let log_lik_diff = leaf_log_marginal_contrib(w_l + w_r, s_l + s_r, ctx.tau2, ctx.sigma2)
        - leaf_log_marginal_contrib(w_l, s_l, ctx.tau2, ctx.sigma2)
        - leaf_log_marginal_contrib(w_r, s_r, ctx.tau2, ctx.sigma2);

    let log_alpha = log_prior_prop + log_lik_diff;
    let u: f64 = rng.gen::<f64>().clamp(1e-300, 1.0);
    if u.ln() < log_alpha {
        tree.apply_death(nog_id);
        for slot in leaf_assign.iter_mut() {
            if *slot == l_id || *slot == r_id {
                *slot = nog_id;
            }
        }
        true
    } else {
        false
    }
}

/// Exact RJMCMC **CHANGE** proposal: select a nog internal node $\eta$ uniformly from $w_2(T)$
/// nog nodes and resample its decision rule $(v', c')$ from the exact rule prior
/// $\tilde{s}_{v'}(\eta) / n_c(\eta, v')$. Because the rule prior cancels identically against
/// the proposal ratio, the Hastings ratio depends only on the marginal likelihood difference
/// and any boundary growability change of $\eta$'s two leaf children.
// @method: bart-rjmcmc-change
pub fn propose_change<R: Rng + ?Sized>(
    tree: &mut BartTree,
    leaf_assign: &mut [usize],
    ctx: &TreeMoveCtx<'_>,
    scratch: &mut MoveScratch,
    rng: &mut R,
) -> bool {
    tree.collect_nog_nodes(&mut scratch.nogs);
    let n_nog = scratch.nogs.len();
    if n_nog == 0 {
        return false;
    }

    let nog_id = scratch.nogs[rng.gen_range(0..n_nog)];
    let old_v = tree.nodes[nog_id].var_idx;
    let old_c = tree.nodes[nog_id].cut_idx;
    let l_id = tree.nodes[nog_id].left.expect("nog has left child");
    let r_id = tree.nodes[nog_id].right.expect("nog has right child");

    tree.available_vars(nog_id, ctx.cuts, &mut scratch.avail_vars);
    let Some((new_v, lo_new, hi_new)) = sample_var_weighted(&scratch.avail_vars, ctx.s_weights, rng)
    else {
        return false;
    };
    let new_c = rng.gen_range(lo_new..=hi_new);
    if new_v == old_v && new_c == old_c {
        return false;
    }

    let mut w_l_old = 0.0;
    let mut s_l_old = 0.0;
    let mut w_r_old = 0.0;
    let mut s_r_old = 0.0;
    let mut n_l_new = 0usize;
    let mut n_r_new = 0usize;
    let mut w_l_new = 0.0;
    let mut s_l_new = 0.0;
    let mut w_r_new = 0.0;
    let mut s_r_new = 0.0;

    for i in 0..ctx.residuals.len() {
        let lid = leaf_assign[i];
        if lid == l_id || lid == r_id {
            let wi = ctx.weights[i];
            let ri = ctx.residuals[i];
            if lid == l_id {
                w_l_old += wi;
                s_l_old += wi * ri;
            } else {
                w_r_old += wi;
                s_r_old += wi * ri;
            }
            if ctx.cuts.goes_left(i, new_v, new_c) {
                n_l_new += 1;
                w_l_new += wi;
                s_l_new += wi * ri;
            } else {
                n_r_new += 1;
                w_r_new += wi;
                s_r_new += wi * ri;
            }
        }
    }

    if n_l_new < ctx.min_leaf_obs || n_r_new < ctx.min_leaf_obs {
        return false;
    }

    let old_l_grow = tree.is_growable(l_id, ctx.cuts);
    let old_r_grow = tree.is_growable(r_id, ctx.cuts);
    let has_other_var = scratch.avail_vars.len() >= 2;
    let new_l_grow = has_other_var || new_c > lo_new;
    let new_r_grow = has_other_var || new_c < hi_new;

    let d_child = tree.nodes[nog_id].depth + 1;
    let p_split_child = tree_split_prior(d_child, ctx.base, ctx.power);
    let grow_delta = (new_l_grow as i32 + new_r_grow as i32)
        - (old_l_grow as i32 + old_r_grow as i32);
    let log_prior_diff = (grow_delta as f64) * (1.0 - p_split_child).ln();

    let log_lik_diff = leaf_log_marginal_contrib(w_l_new, s_l_new, ctx.tau2, ctx.sigma2)
        + leaf_log_marginal_contrib(w_r_new, s_r_new, ctx.tau2, ctx.sigma2)
        - leaf_log_marginal_contrib(w_l_old, s_l_old, ctx.tau2, ctx.sigma2)
        - leaf_log_marginal_contrib(w_r_old, s_r_old, ctx.tau2, ctx.sigma2);

    let log_alpha = log_prior_diff + log_lik_diff;
    let u: f64 = rng.gen::<f64>().clamp(1e-300, 1.0);
    if u.ln() < log_alpha {
        tree.nodes[nog_id].var_idx = new_v;
        tree.nodes[nog_id].cut_idx = new_c;
        for (i, slot) in leaf_assign.iter_mut().enumerate() {
            if *slot == l_id || *slot == r_id {
                *slot = if ctx.cuts.goes_left(i, new_v, new_c) {
                    l_id
                } else {
                    r_id
                };
            }
        }
        true
    } else {
        false
    }
}

/// Exact RJMCMC **SWAP** proposal: select an internal parent-child edge $(p, c)$ uniformly from
/// all internal parent-child pairs, swap their decision rules $(r_p \leftrightarrow r_c)$,
/// reject if any descendant cutpoint violates path bounds or any leaf violates `min_leaf_obs`,
/// and accept using the exact subtree log-prior difference plus marginal log-likelihood ratio.
/// Because the proposal is a symmetric involution on fixed topology, $q(T' \to T) / q(T \to T') = 1$.
// @method: bart-rjmcmc-swap
pub fn propose_swap<R: Rng + ?Sized>(
    tree: &mut BartTree,
    leaf_assign: &mut [usize],
    ctx: &TreeMoveCtx<'_>,
    scratch: &mut MoveScratch,
    rng: &mut R,
) -> bool {
    tree.collect_swap_pairs(&mut scratch.swap_pairs);
    let n_pairs = scratch.swap_pairs.len();
    if n_pairs == 0 {
        return false;
    }

    let (p_id, c_id) = scratch.swap_pairs[rng.gen_range(0..n_pairs)];
    let v_p = tree.nodes[p_id].var_idx;
    let cut_p = tree.nodes[p_id].cut_idx;
    let v_c = tree.nodes[c_id].var_idx;
    let cut_c = tree.nodes[c_id].cut_idx;

    // Swapping two splits on the same variable always violates parent-child cutpoint ordering.
    if v_p == v_c {
        return false;
    }

    let Some(log_prior_old) =
        tree.subtree_log_prior(p_id, ctx.cuts, ctx.s_weights, ctx.base, ctx.power)
    else {
        return false;
    };

    // Temporarily apply swap to validate cutpoint bounds and compute exact new subtree prior.
    tree.nodes[p_id].var_idx = v_c;
    tree.nodes[p_id].cut_idx = cut_c;
    tree.nodes[c_id].var_idx = v_p;
    tree.nodes[c_id].cut_idx = cut_p;

    let Some(log_prior_new) =
        tree.subtree_log_prior(p_id, ctx.cuts, ctx.s_weights, ctx.base, ctx.power)
    else {
        tree.nodes[p_id].var_idx = v_p;
        tree.nodes[p_id].cut_idx = cut_p;
        tree.nodes[c_id].var_idx = v_c;
        tree.nodes[c_id].cut_idx = cut_c;
        return false;
    };

    // Collect all leaves in the subtree rooted at p_id.
    let n_slots = tree.nodes.len();
    scratch.subtree_leaves.clear();
    scratch.in_subtree.clear();
    scratch.in_subtree.resize(n_slots, false);

    let mut stack = Vec::with_capacity(16);
    stack.push(p_id);
    while let Some(id) = stack.pop() {
        let n = &tree.nodes[id];
        if let (Some(l), Some(r)) = (n.left, n.right) {
            stack.push(l);
            stack.push(r);
        } else {
            scratch.subtree_leaves.push(id);
            scratch.in_subtree[id] = true;
        }
    }

    scratch.old_w.clear();
    scratch.old_w.resize(n_slots, 0.0);
    scratch.old_s.clear();
    scratch.old_s.resize(n_slots, 0.0);
    scratch.new_w.clear();
    scratch.new_w.resize(n_slots, 0.0);
    scratch.new_s.clear();
    scratch.new_s.resize(n_slots, 0.0);
    scratch.new_n.clear();
    scratch.new_n.resize(n_slots, 0);

    for i in 0..ctx.residuals.len() {
        let old_lid = leaf_assign[i];
        if scratch.in_subtree[old_lid] {
            let wi = ctx.weights[i];
            let ri = ctx.residuals[i];
            scratch.old_w[old_lid] += wi;
            scratch.old_s[old_lid] += wi * ri;

            let new_lid = tree.route_train(p_id, i, ctx.cuts);
            scratch.new_n[new_lid] += 1;
            scratch.new_w[new_lid] += wi;
            scratch.new_s[new_lid] += wi * ri;
        }
    }

    // Enforce minimum leaf occupancy on all leaves in the swapped subtree.
    for &lid in &scratch.subtree_leaves {
        if scratch.new_n[lid] < ctx.min_leaf_obs {
            tree.nodes[p_id].var_idx = v_p;
            tree.nodes[p_id].cut_idx = cut_p;
            tree.nodes[c_id].var_idx = v_c;
            tree.nodes[c_id].cut_idx = cut_c;
            return false;
        }
    }

    let mut log_lik_old = 0.0;
    let mut log_lik_new = 0.0;
    for &lid in &scratch.subtree_leaves {
        log_lik_old +=
            leaf_log_marginal_contrib(scratch.old_w[lid], scratch.old_s[lid], ctx.tau2, ctx.sigma2);
        log_lik_new +=
            leaf_log_marginal_contrib(scratch.new_w[lid], scratch.new_s[lid], ctx.tau2, ctx.sigma2);
    }

    let log_alpha = (log_prior_new - log_prior_old) + (log_lik_new - log_lik_old);
    let u: f64 = rng.gen::<f64>().clamp(1e-300, 1.0);
    if u.ln() < log_alpha {
        for (i, slot) in leaf_assign.iter_mut().enumerate() {
            if scratch.in_subtree[*slot] {
                *slot = tree.route_train(p_id, i, ctx.cuts);
            }
        }
        true
    } else {
        tree.nodes[p_id].var_idx = v_p;
        tree.nodes[p_id].cut_idx = cut_p;
        tree.nodes[c_id].var_idx = v_c;
        tree.nodes[c_id].cut_idx = cut_c;
        false
    }
}
