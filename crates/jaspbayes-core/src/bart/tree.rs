//! Arena-based binary regression tree representation, cutpoint domain bounds,
//! exact analytical collapsed tree marginal likelihood (`bart_tree_log_marginal`),
//! conjugate leaf mean Gibbs sampling, and compact forest serialization for prediction.

use std::f64::consts::PI;

use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

use crate::bart::cutpoints::BartCutpoints;
use crate::bart::priors::tree_split_prior;
use crate::error::{BfError, Result};

/// Node in a mutable arena-backed BART regression tree.
#[derive(Debug, Clone)]
pub struct TreeNode {
    pub parent: Option<usize>,
    pub left: Option<usize>,
    pub right: Option<usize>,
    pub depth: u16,
    /// Active variable index in `0..p_active` (valid when internal).
    pub var_idx: usize,
    /// Cutpoint index in `0..cutpoints[var_idx].len()` (valid when internal).
    pub cut_idx: usize,
    /// Leaf mean parameter $\mu_{j\ell}$ (valid when leaf).
    pub leaf_val: f64,
    pub alive: bool,
}

impl TreeNode {
    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.alive && self.left.is_none()
    }

    #[inline]
    pub fn is_internal(&self) -> bool {
        self.alive && self.left.is_some()
    }
}

/// Mutable arena-based binary regression tree.
/// Node `0` is always the root and is always alive.
#[derive(Debug, Clone)]
pub struct BartTree {
    pub nodes: Vec<TreeNode>,
    pub free_nodes: Vec<usize>,
    pub n_internal: usize,
}

impl BartTree {
    /// Create a single-root-leaf tree initialized to `leaf_val = 0.0`.
    pub fn new_root() -> Self {
        Self {
            nodes: vec![TreeNode {
                parent: None,
                left: None,
                right: None,
                depth: 0,
                var_idx: 0,
                cut_idx: 0,
                leaf_val: 0.0,
                alive: true,
            }],
            free_nodes: Vec::new(),
            n_internal: 0,
        }
    }

    /// Allocate a new node slot from the arena free-list (or push a new entry).
    fn alloc_node(&mut self, node: TreeNode) -> usize {
        if let Some(id) = self.free_nodes.pop() {
            self.nodes[id] = node;
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(node);
            id
        }
    }

    /// Returns `true` iff `id` is a "nog" (no-grandchildren) internal node:
    /// internal, and both its children are leaves.
    #[inline]
    pub fn is_nog(&self, id: usize) -> bool {
        let n = &self.nodes[id];
        if let (Some(l), Some(r)) = (n.left, n.right) {
            n.alive && self.nodes[l].is_leaf() && self.nodes[r].is_leaf()
        } else {
            false
        }
    }

    /// Compute the inclusive valid cutpoint index range `[lo, hi]` for active variable `var_idx`
    /// at `node_id` induced by ancestor splits along the root-to-node path.
    ///
    /// Returns `None` if no valid cutpoint remains (`lo > hi` or `n_cuts == 0`).
    pub fn cutpoint_range(
        &self,
        node_id: usize,
        var_idx: usize,
        n_cuts: usize,
    ) -> Option<(usize, usize)> {
        if n_cuts == 0 {
            return None;
        }
        let mut lo = 0usize;
        let mut hi = n_cuts - 1;
        let mut cur = node_id;
        while let Some(par) = self.nodes[cur].parent {
            let pnode = &self.nodes[par];
            if pnode.var_idx == var_idx {
                if pnode.left == Some(cur) {
                    if pnode.cut_idx == 0 {
                        return None;
                    }
                    hi = hi.min(pnode.cut_idx - 1);
                } else {
                    if pnode.cut_idx + 1 >= n_cuts {
                        return None;
                    }
                    lo = lo.max(pnode.cut_idx + 1);
                }
                if lo > hi {
                    return None;
                }
            }
            cur = par;
        }
        Some((lo, hi))
    }

    /// Collect all active variables with at least one valid cutpoint at `node_id`,
    /// writing `(var_idx, lo, hi)` tuples into `out`.
    pub fn available_vars(
        &self,
        node_id: usize,
        cuts: &BartCutpoints,
        out: &mut Vec<(usize, usize, usize)>,
    ) {
        out.clear();
        for v in 0..cuts.p_active() {
            if let Some((lo, hi)) = self.cutpoint_range(node_id, v, cuts.n_cuts(v)) {
                out.push((v, lo, hi));
            }
        }
    }

    /// Returns `true` iff `node_id` has at least one active variable with an available cutpoint.
    pub fn is_growable(&self, node_id: usize, cuts: &BartCutpoints) -> bool {
        if !self.nodes[node_id].is_leaf() {
            return false;
        }
        for v in 0..cuts.p_active() {
            if self.cutpoint_range(node_id, v, cuts.n_cuts(v)).is_some() {
                return true;
            }
        }
        false
    }

    /// Fill `out` with all growable leaf node IDs in the tree.
    pub fn collect_growable_leaves(&self, cuts: &BartCutpoints, out: &mut Vec<usize>) {
        out.clear();
        for (id, node) in self.nodes.iter().enumerate() {
            if node.is_leaf() && self.is_growable(id, cuts) {
                out.push(id);
            }
        }
    }

    /// Fill `out` with all nog (no-grandchildren) internal node IDs.
    pub fn collect_nog_nodes(&self, out: &mut Vec<usize>) {
        out.clear();
        for id in 0..self.nodes.len() {
            if self.is_nog(id) {
                out.push(id);
            }
        }
    }

    /// Fill `out` with all internal parent-child pairs `(parent_id, child_id)` eligible for SWAP.
    pub fn collect_swap_pairs(&self, out: &mut Vec<(usize, usize)>) {
        out.clear();
        for (id, node) in self.nodes.iter().enumerate() {
            if !node.is_internal() {
                continue;
            }
            if let Some(l) = node.left {
                if self.nodes[l].is_internal() {
                    out.push((id, l));
                }
            }
            if let Some(r) = node.right {
                if self.nodes[r].is_internal() {
                    out.push((id, r));
                }
            }
        }
    }

    /// Split leaf `leaf_id` using rule `(var_idx, cut_idx)`, returning `(left_id, right_id)`.
    pub fn apply_birth(&mut self, leaf_id: usize, var_idx: usize, cut_idx: usize) -> (usize, usize) {
        debug_assert!(self.nodes[leaf_id].is_leaf());
        let child_depth = self.nodes[leaf_id].depth + 1;
        let left_id = self.alloc_node(TreeNode {
            parent: Some(leaf_id),
            left: None,
            right: None,
            depth: child_depth,
            var_idx: 0,
            cut_idx: 0,
            leaf_val: 0.0,
            alive: true,
        });
        let right_id = self.alloc_node(TreeNode {
            parent: Some(leaf_id),
            left: None,
            right: None,
            depth: child_depth,
            var_idx: 0,
            cut_idx: 0,
            leaf_val: 0.0,
            alive: true,
        });
        let parent = &mut self.nodes[leaf_id];
        parent.left = Some(left_id);
        parent.right = Some(right_id);
        parent.var_idx = var_idx;
        parent.cut_idx = cut_idx;
        self.n_internal += 1;
        (left_id, right_id)
    }

    /// Collapse nog node `nog_id` back into a leaf, returning its former `(left_id, right_id)`.
    pub fn apply_death(&mut self, nog_id: usize) -> (usize, usize) {
        debug_assert!(self.is_nog(nog_id));
        let l = self.nodes[nog_id].left.expect("nog has left child");
        let r = self.nodes[nog_id].right.expect("nog has right child");
        self.nodes[l].alive = false;
        self.nodes[r].alive = false;
        self.free_nodes.push(r);
        self.free_nodes.push(l);
        let node = &mut self.nodes[nog_id];
        node.left = None;
        node.right = None;
        self.n_internal -= 1;
        (l, r)
    }

    /// Route training observation `obs` from `start_node` down to its leaf node ID.
    #[inline]
    pub fn route_train(&self, start_node: usize, obs: usize, cuts: &BartCutpoints) -> usize {
        let mut cur = start_node;
        while let (Some(l), Some(r)) = (self.nodes[cur].left, self.nodes[cur].right) {
            let n = &self.nodes[cur];
            cur = if cuts.goes_left(obs, n.var_idx, n.cut_idx) {
                l
            } else {
                r
            };
        }
        cur
    }

    /// Compute the exact log prior $\ln p(T_{\mathrm{sub}})$ of the subtree rooted at `root_id`
    /// given variable weights `s_weights`, CGM splitting prior `(base, power)`, and `cuts`.
    ///
    /// Returns `None` if ANY internal node inside the subtree has an out-of-range cutpoint
    /// or zero splitting weight (invalid tree configuration).
    pub fn subtree_log_prior(
        &self,
        root_id: usize,
        cuts: &BartCutpoints,
        s_weights: &[f64],
        base: f64,
        power: f64,
    ) -> Option<f64> {
        let mut log_p = 0.0;
        let mut stack = Vec::with_capacity(16);
        let mut avail = Vec::with_capacity(cuts.p_active());
        stack.push(root_id);

        while let Some(id) = stack.pop() {
            let node = &self.nodes[id];
            self.available_vars(id, cuts, &mut avail);
            let p_split = tree_split_prior(node.depth, base, power);

            if let (Some(l), Some(r)) = (node.left, node.right) {
                // Internal node: must have a valid cutpoint in `avail`.
                let mut total_w = 0.0;
                let mut chosen_w = 0.0;
                let mut chosen_nc = 0usize;
                for &(v, lo, hi) in &avail {
                    let w = s_weights[v];
                    total_w += w;
                    if v == node.var_idx && node.cut_idx >= lo && node.cut_idx <= hi {
                        chosen_w = w;
                        chosen_nc = hi - lo + 1;
                    }
                }
                if chosen_nc == 0 || chosen_w <= 0.0 || total_w <= 0.0 {
                    return None;
                }
                log_p += p_split.ln() + (chosen_w / total_w).ln() - (chosen_nc as f64).ln();
                stack.push(l);
                stack.push(r);
            } else if !avail.is_empty() {
                // Growable leaf node.
                log_p += (1.0 - p_split).ln();
            }
            // Ungrowable leaf contributes log(1) = 0.
        }
        Some(log_p)
    }

    /// Accumulate internal-node variable split counts into `counts` (indexed by active variable).
    pub fn add_var_counts(&self, counts: &mut [usize]) {
        for node in &self.nodes {
            if node.is_internal() {
                counts[node.var_idx] += 1;
            }
        }
    }

    /// Convert this mutable tree into a compact, cache-friendly immutable tree for fast prediction.
    pub fn to_compact(&self, cuts: &BartCutpoints) -> CompactTree {
        let mut out = Vec::new();
        fn build(
            tree: &BartTree,
            node_id: usize,
            cuts: &BartCutpoints,
            out: &mut Vec<CompactNode>,
        ) -> u32 {
            let my_idx = out.len() as u32;
            let node = &tree.nodes[node_id];
            if let (Some(l), Some(r)) = (node.left, node.right) {
                let orig_col = cuts.active_columns[node.var_idx] as u32;
                let cut_val = cuts.cutpoints[node.var_idx][node.cut_idx];
                out.push(CompactNode {
                    val: cut_val,
                    col: orig_col,
                    left: 0,
                    right: 0,
                });
                let l_idx = build(tree, l, cuts, out);
                let r_idx = build(tree, r, cuts, out);
                out[my_idx as usize].left = l_idx;
                out[my_idx as usize].right = r_idx;
            } else {
                out.push(CompactNode {
                    val: node.leaf_val,
                    col: 0,
                    left: 0,
                    right: 0,
                });
            }
            my_idx
        }
        build(self, 0, cuts, &mut out);
        CompactTree { nodes: out }
    }
}

/// Compact 24-byte tree node for fast out-of-sample prediction.
/// `left == 0` unambiguously marks a leaf node (node `0` is always the root).
#[derive(Debug, Clone)]
pub struct CompactNode {
    /// Leaf value $\mu_{j\ell}$ if leaf (`left == 0`), or split threshold $c_{v,k}$ if internal.
    pub val: f64,
    /// Original 0-based feature index in `x_test` (valid when internal).
    pub col: u32,
    /// Left child index (`0` iff leaf).
    pub left: u32,
    /// Right child index.
    pub right: u32,
}

/// Compact immutable tree stored inside retained posterior ensembles.
#[derive(Debug, Clone)]
pub struct CompactTree {
    pub nodes: Vec<CompactNode>,
}

impl CompactTree {
    /// Evaluate $g(x; T, M)$ on a single feature slice `x_row` of length `n_features_raw`.
    #[inline]
    pub fn predict_row(&self, x_row: &[f64]) -> f64 {
        let mut idx = 0usize;
        loop {
            let node = &self.nodes[idx];
            if node.left == 0 {
                return node.val;
            }
            idx = if x_row[node.col as usize] < node.val {
                node.left as usize
            } else {
                node.right as usize
            };
        }
    }
}

/// Exact analytical leaf log-marginal-likelihood contribution (up to tree-invariant baseline terms):
///
/// ```text
/// ell(W, S; tau, sigma2) = -0.5 * ln(1 + (tau^2 / sigma2) * W)
///                          + (tau^2 * S^2) / (2 * sigma2 * (sigma2 + tau^2 * W))
/// ```
#[inline]
pub fn leaf_log_marginal_contrib(w_sum: f64, s_sum: f64, tau2: f64, sigma2: f64) -> f64 {
    if tau2 == 0.0 || w_sum == 0.0 {
        return 0.0;
    }
    let ratio = (tau2 / sigma2) * w_sum;
    let denom = sigma2 + tau2 * w_sum;
    -0.5 * ratio.ln_1p() + (tau2 * s_sum * s_sum) / (2.0 * sigma2 * denom)
}

/// Output of [`bart_tree_log_marginal`]: exact collapsed tree marginal log-likelihood and
/// per-leaf conjugate Normal posterior parameters.
#[derive(Debug, Clone)]
pub struct TreeMarginalOutput {
    /// Exact $\log p(R \mid T, \sigma^2)$.
    pub log_marginal: f64,
    /// Conjugate posterior leaf means $m_\ell = \frac{\tau^2 S_\ell}{\sigma^2 + \tau^2 W_\ell}$.
    pub leaf_means: Vec<f64>,
    /// Conjugate posterior leaf variances $v_\ell = \frac{\sigma^2 \tau^2}{\sigma^2 + \tau^2 W_\ell}$.
    pub leaf_vars: Vec<f64>,
}

/// Exact analytical tree marginal log-likelihood and conjugate leaf posterior moments for
/// a partition of partial residuals $R_1, \dots, R_n$ into `n_leaves` leaves under
/// $R_i \mid \mu_{\ell(i)}, \sigma^2 \sim \mathcal{N}(\mu_{\ell(i)}, \sigma^2 / w_i)$ and
/// $\mu_\ell \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, \tau^2)$:
///
/// ```text
/// log p(R | T, sigma^2)
///   = sum_{l=1}^L [ -0.5 * ln(1 + (tau^2 / sigma^2) * W_l)
///                   + tau^2 * S_l^2 / (2 * sigma^2 * (sigma^2 + tau^2 * W_l)) ]
///     - (n / 2) * ln(2 * pi * sigma^2)
///     + 0.5 * sum_i ln(w_i)
///     - (1 / (2 * sigma^2)) * sum_i w_i * R_i^2
/// ```
///
/// where $W_\ell = \sum_{i \in B_\ell} w_i$ and $S_\ell = \sum_{i \in B_\ell} w_i R_i$.
// @method: bart-tree-marginal
pub fn bart_tree_log_marginal(
    residuals: &[f64],
    leaf_ids: &[usize],
    n_leaves: usize,
    tau: f64,
    sigma2: f64,
    weights: Option<&[f64]>,
) -> Result<TreeMarginalOutput> {
    let n = residuals.len();
    if n == 0 {
        return Err(BfError::InsufficientData(
            "residuals must be non-empty".into(),
        ));
    }
    if leaf_ids.len() != n {
        return Err(BfError::InvalidInput(format!(
            "leaf_ids length ({}) must match residuals length ({})",
            leaf_ids.len(),
            n
        )));
    }
    if n_leaves == 0 {
        return Err(BfError::InvalidInput("n_leaves must be >= 1".into()));
    }
    if !(tau.is_finite() && tau >= 0.0) {
        return Err(BfError::InvalidInput("tau must be finite and >= 0".into()));
    }
    if !(sigma2.is_finite() && sigma2 > 0.0) {
        return Err(BfError::InvalidInput(
            "sigma2 must be finite and > 0".into(),
        ));
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(BfError::InvalidInput(format!(
                "weights length ({}) must match residuals length ({})",
                w.len(),
                n
            )));
        }
    }

    let mut w_sums = vec![0.0; n_leaves];
    let mut s_sums = vec![0.0; n_leaves];
    let mut weighted_r2 = 0.0;
    let mut sum_log_w = 0.0;

    for i in 0..n {
        let r = residuals[i];
        if !r.is_finite() {
            return Err(BfError::InvalidInput(
                "residuals contains NaN or infinite values".into(),
            ));
        }
        let lid = leaf_ids[i];
        if lid >= n_leaves {
            return Err(BfError::InvalidInput(format!(
                "leaf_ids[{i}] = {lid} is out of range for n_leaves = {n_leaves}"
            )));
        }
        let wi = match weights {
            Some(ws) => {
                let w = ws[i];
                if !(w.is_finite() && w > 0.0) {
                    return Err(BfError::InvalidInput(
                        "all observation weights must be finite and > 0".into(),
                    ));
                }
                sum_log_w += w.ln();
                w
            }
            None => 1.0,
        };
        w_sums[lid] += wi;
        s_sums[lid] += wi * r;
        weighted_r2 += wi * r * r;
    }

    let tau2 = tau * tau;
    let mut leaf_contrib = 0.0;
    let mut leaf_means = Vec::with_capacity(n_leaves);
    let mut leaf_vars = Vec::with_capacity(n_leaves);

    for l in 0..n_leaves {
        let wl = w_sums[l];
        let sl = s_sums[l];
        leaf_contrib += leaf_log_marginal_contrib(wl, sl, tau2, sigma2);
        let denom = sigma2 + tau2 * wl;
        leaf_means.push((tau2 * sl) / denom);
        leaf_vars.push((sigma2 * tau2) / denom);
    }

    let baseline = -0.5 * (n as f64) * (2.0 * PI * sigma2).ln() + 0.5 * sum_log_w
        - weighted_r2 / (2.0 * sigma2);
    Ok(TreeMarginalOutput {
        log_marginal: leaf_contrib + baseline,
        leaf_means,
        leaf_vars,
    })
}

/// Exact conjugate Gaussian Gibbs update for all leaf parameters of a single tree $T_j$:
///
/// ```text
/// mu_{j,l} | R_j, T_j, sigma^2 ~ N( tau^2 S_l / (sigma^2 + tau^2 W_l),
///                                   sigma^2 tau^2 / (sigma^2 + tau^2 W_l) )
/// ```
///
/// Reuses caller-provided scratch buffers `leaf_w` and `leaf_s` to avoid allocations inside MCMC.
// @method: bart-leaf-gibbs
pub fn sample_tree_leaves<R: Rng + ?Sized>(
    tree: &mut BartTree,
    leaf_assign: &[usize],
    residuals: &[f64],
    weights: &[f64],
    tau2: f64,
    sigma2: f64,
    leaf_w: &mut Vec<f64>,
    leaf_s: &mut Vec<f64>,
    rng: &mut R,
) {
    let n_slots = tree.nodes.len();
    leaf_w.clear();
    leaf_w.resize(n_slots, 0.0);
    leaf_s.clear();
    leaf_s.resize(n_slots, 0.0);

    for i in 0..residuals.len() {
        let lid = leaf_assign[i];
        let wi = weights[i];
        leaf_w[lid] += wi;
        leaf_s[lid] += wi * residuals[i];
    }

    for (id, node) in tree.nodes.iter_mut().enumerate() {
        if node.is_leaf() {
            let denom = sigma2 + tau2 * leaf_w[id];
            let post_mean = (tau2 * leaf_s[id]) / denom;
            let post_sd = ((sigma2 * tau2) / denom).sqrt();
            let z: f64 = StandardNormal.sample(rng);
            node.leaf_val = post_mean + post_sd * z;
        }
    }
}
