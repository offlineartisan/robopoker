use super::*;
use kicker::*;
use monge::*;
use pokerkit::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

// Caches `OT_ε(h, h)`: correct only while the three invariants in README.md
// ("Self-cost cache") hold, else it serves stale values.
const SELF_COST_CACHE_LIMIT: usize = 1 << 18;
// Threshold on max(C[i, j] / T) below which exp(-C[i, j] / T) stays safely above
// f32::MIN_POSITIVE (~1.175e-38, exp(-87.3)) so linear-domain scaling avoids underflow.
const KERNEL_DOMAIN_MAX_REG: Entropy = 75.0;

#[derive(Default)]
struct SinkhornScratch {
    xs: Vec<Abstraction>,
    ys: Vec<Abstraction>,
    mu_w: Vec<Energy>,
    nu_w: Vec<Energy>,
    u: Vec<Energy>,
    v: Vec<Energy>,
    cost_mat: Vec<Energy>,
    k_row: Vec<Energy>,
    k_col: Vec<Energy>,
}

thread_local! {
    pub(super) static SELF_COST_CACHE: RefCell<HashMap<u64, Energy>> = RefCell::new(HashMap::new());
    static SINKHORN_SCRATCH: RefCell<SinkhornScratch> = RefCell::new(SinkhornScratch::default());
}

/// Four-way independent accumulator dot product over contiguous slices.
#[inline]
fn dot4(a: &[Energy], b: &[Energy]) -> Energy {
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        a0 += ca[0] * cb[0];
        a1 += ca[1] * cb[1];
        a2 += ca[2] * cb[2];
        a3 += ca[3] * cb[3];
    }
    let mut sum = (a0 + a1) + (a2 + a3);
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        sum += x * y;
    }
    sum
}

/// Entropic optimal transport via Sinkhorn iteration: EMD (Wasserstein-1) between two
/// histograms in O(n²) instead of O(n³ log n), at the price of approximation error.
///
/// Works in the Kantorovich-Rubinstein dual — uniform potentials, alternating LHS/RHS scaling
/// until the potential delta falls under tolerance, then transport cost from the final
/// coupling.
pub struct Sinkhorn<'emd> {
    /// Ground metric for distance between abstractions.
    metric: &'emd Metric,
    /// Source distribution.
    mu: &'emd Histogram,
    /// Target distribution.
    nu: &'emd Histogram,
    /// LHS potential (dual variable).
    lhs: Potential,
    /// RHS potential (dual variable).
    rhs: Potential,
    /// Transport cost cached by `minimize()` to avoid re-scanning potentials in `cost()`.
    cached_cost: Option<Energy>,
}

impl<'emd> Sinkhorn<'emd> {
    fn metric(&self) -> &'emd Metric {
        self.metric
    }

    fn mu(&self) -> &'emd Histogram {
        self.mu
    }

    fn nu(&self) -> &'emd Histogram {
        self.nu
    }

    fn phi(&self) -> &Potential {
        &self.lhs
    }

    fn psi(&self) -> &Potential {
        &self.rhs
    }

    fn phi_mut(&mut self) -> &mut Potential {
        &mut self.lhs
    }

    fn psi_mut(&mut self) -> &mut Potential {
        &mut self.rhs
    }

    /// Runs Sinkhorn iteration until convergence.
    ///
    /// Precomputes the compact support and Gibbs kernel `K[i, j] = exp(-C[i, j] / T)` once
    /// so each iteration reduces to contiguous matrix-vector dot products instead of repeated
    /// sparse support scans and inner-loop `exp`/`ln` calls. Falls back to log-domain
    /// iterations if `max(C / T)` risks `f32` underflow or if scaling loses finiteness.
    fn sinkhorn(&mut self) {
        let converged = SINKHORN_SCRATCH.with_borrow_mut(|scratch| self.sinkhorn_kernel(scratch));
        if !converged {
            self.sinkhorn_log_domain();
        }
    }

    /// Log-domain Sinkhorn fallback for extreme regularization scales.
    pub(super) fn sinkhorn_log_domain(&mut self) {
        self.cached_cost = None;
        self.lhs = Potential::uniform(self.mu);
        self.rhs = Potential::uniform(self.nu);
        for _ in 0..Self::iterations() {
            if self.relax() < Self::tolerance() {
                break;
            }
        }
    }

    /// Extracts compact supports and precomputes `cost_mat`, `K`, and `K^T`.
    fn prepare_kernel(&self, s: &mut SinkhornScratch) -> Option<(usize, usize)> {
        s.xs.clear();
        s.mu_w.clear();
        for x in self.mu.support() {
            s.xs.push(x);
            s.mu_w.push(self.mu.density(&x));
        }
        s.ys.clear();
        s.nu_w.clear();
        for y in self.nu.support() {
            s.ys.push(y);
            s.nu_w.push(self.nu.density(&y));
        }

        let m = s.xs.len();
        let n = s.ys.len();
        if m == 0 || n == 0 {
            return Some((m, n));
        }

        let inv_temp = 1.0 / Self::temperature();
        let mn = m * n;
        s.cost_mat.clear();
        s.cost_mat.resize(mn, 0.0);
        s.k_row.clear();
        s.k_row.resize(mn, 0.0);
        s.k_col.clear();
        s.k_col.resize(mn, 0.0);

        let mut max_reg = 0.0f32;
        for i in 0..m {
            let x = s.xs[i];
            let row_off = i * n;
            for j in 0..n {
                let d = self.metric.raw_distance(&x, &s.ys[j]);
                let reg = d * inv_temp;
                if reg > max_reg {
                    max_reg = reg;
                }
                s.cost_mat[row_off + j] = d;
            }
        }
        if !max_reg.is_finite() || max_reg > KERNEL_DOMAIN_MAX_REG {
            return None;
        }

        for i in 0..m {
            let row_off = i * n;
            for j in 0..n {
                let k = (-s.cost_mat[row_off + j] * inv_temp).exp();
                s.k_row[row_off + j] = k;
                s.k_col[j * m + i] = k;
            }
        }
        Some((m, n))
    }

    /// Linear-domain Sinkhorn scaling over the compact support using precomputed `K` and `K^T`.
    fn sinkhorn_kernel(&mut self, s: &mut SinkhornScratch) -> bool {
        let Some((m, n)) = self.prepare_kernel(s) else {
            return false;
        };
        if m == 0 || n == 0 {
            self.cached_cost = Some(0.0);
            return true;
        }

        s.u.clear();
        s.u.resize(m, 1.0 / m as Energy);
        s.v.clear();
        s.v.resize(n, 1.0 / n as Energy);

        let tol = Self::tolerance();
        for _ in 0..Self::iterations() {
            let mut lerr = 0.0f32;
            for i in 0..m {
                let row = &s.k_row[i * n..(i + 1) * n];
                let denom = dot4(row, &s.v[..n]).max(Energy::MIN_POSITIVE);
                let next = s.mu_w[i] / denom;
                lerr += (next - s.u[i]).abs();
                s.u[i] = next;
            }

            let mut rerr = 0.0f32;
            for j in 0..n {
                let col = &s.k_col[j * m..(j + 1) * m];
                let denom = dot4(col, &s.u[..m]).max(Energy::MIN_POSITIVE);
                let next = s.nu_w[j] / denom;
                rerr += (next - s.v[j]).abs();
                s.v[j] = next;
            }

            if !lerr.is_finite() || !rerr.is_finite() {
                return false;
            }
            if lerr + rerr < tol {
                break;
            }
        }

        if s.u.iter().any(|&x| !(x > 0.0 && x.is_finite()))
            || s.v.iter().any(|&x| !(x > 0.0 && x.is_finite()))
        {
            return false;
        }

        for i in 0..m {
            self.lhs.set(&s.xs[i], s.u[i].ln());
        }
        for j in 0..n {
            self.rhs.set(&s.ys[j], s.v[j].ln());
        }

        let mut total = 0.0f32;
        for i in 0..m {
            let row_off = i * n;
            let k_r = &s.k_row[row_off..row_off + n];
            let c_r = &s.cost_mat[row_off..row_off + n];
            let mut row_sum = 0.0f32;
            for j in 0..n {
                row_sum += s.v[j] * k_r[j] * c_r[j];
            }
            total += s.u[i] * row_sum;
        }
        if !total.is_finite() {
            return false;
        }
        self.cached_cost = Some(total);
        true
    }

    fn relax(&mut self) -> Energy {
        let lhs = self.lhs();
        let lerr = Self::delta(self.phi(), &lhs);
        *self.phi_mut() = lhs;
        let rhs = self.rhs();
        let rerr = Self::delta(self.psi(), &rhs);
        *self.psi_mut() = rhs;
        lerr + rerr
    }

    /// Computes updated LHS potential via Sinkhorn scaling.
    fn lhs(&self) -> Potential {
        let mut next = Potential::zeroes(self.mu());
        self.phi()
            .support()
            .map(|x| (x, self.softmin(x, self.mu(), self.psi())))
            .inspect(|(_, d)| debug_assert!(d.is_finite(), "lhs entropy overflow"))
            .for_each(|(x, d)| next.set(&x, d));
        next
    }

    /// Computes updated RHS potential via Sinkhorn scaling.
    fn rhs(&self) -> Potential {
        let mut next = Potential::zeroes(self.nu());
        self.psi()
            .support()
            .map(|x| (x, self.softmin(x, self.nu(), self.phi())))
            .inspect(|(_, d)| debug_assert!(d.is_finite(), "rhs entropy overflow"))
            .for_each(|(x, d)| next.set(&x, d));
        next
    }

    /// Computes coupling mass at (x, y) from potentials.
    fn coupling(&self, x: Abstraction, y: Abstraction) -> Energy {
        (self.phi().density(&x) + self.psi().density(&y) - self.regularization(x, y)).exp()
    }

    /// Computes log-scale potential update for one support element.
    /// Balances the marginal constraint via softmin over opposing potential.
    fn softmin(&self, x: Abstraction, histogram: &Histogram, potential: &Potential) -> Entropy {
        histogram.density(&x).ln()
            - potential
                .support()
                .map(|y| potential.density(&y) - self.regularization(x, y))
                .map(f32::exp)
                .map(|e| e.max(Energy::MIN_POSITIVE))
                .sum::<Energy>()
                .ln()
    }

    /// Regularized cost: distance / temperature.
    fn regularization(&self, x: Abstraction, y: Abstraction) -> Entropy {
        self.metric().raw_distance(&x, &y) / Self::temperature()
    }

    /// Computes L1 change in potential (stopping criterion).
    fn delta(prev: &Potential, next: &Potential) -> Energy {
        prev.support()
            .map(|x| next.density(&x).exp() - prev.density(&x).exp())
            .map(f32::abs)
            .sum::<Energy>()
    }

    /// Entropic regularization strength. Lower = closer to exact EMD.
    fn temperature() -> Entropy {
        crate::SinkhornHyperParams::DEFAULT.temperature()
    }

    /// Maximum iteration count before forced termination.
    fn iterations() -> usize {
        crate::SinkhornHyperParams::DEFAULT.iterations()
    }

    /// Convergence tolerance for early stopping.
    fn tolerance() -> Energy {
        crate::SinkhornHyperParams::DEFAULT.tolerance()
    }

    /// Sinkhorn divergence: entropic-bias-debiased EMD.
    ///
    /// `S_ε(μ, ν) = OT_ε(μ, ν) − ½·OT_ε(μ, μ) − ½·OT_ε(ν, ν)`
    ///
    /// Restores `S_ε(μ, μ) = 0` and recovers a true semi-metric in the presence of entropic
    /// regularization. The two self-terms cancel the diagonal coupling that the regularizer
    /// cannot reach. See Feydy et al.
    pub fn divergence(mu: &Histogram, nu: &Histogram, metric: &Metric) -> Energy {
        let xy = Sinkhorn::from((mu, nu, metric)).minimize().cost();
        let xx = Self::self_cost(mu, metric);
        let yy = Self::self_cost(nu, metric);
        (xy - 0.5 * xx - 0.5 * yy).max(0.0)
    }

    /// Memoised `OT_ε(h, h)`. Cache key combines histogram content hash
    /// with the metric's street, since two metrics on different streets
    /// over the same histogram shape would yield different self-costs.
    fn self_cost(h: &Histogram, metric: &Metric) -> Energy {
        let ref mut hasher = std::collections::hash_map::DefaultHasher::new();
        h.hash(hasher);
        metric.street().hash(hasher);
        let key = hasher.finish();
        SELF_COST_CACHE.with_borrow_mut(|cache| {
            if let Some(&v) = cache.get(&key) {
                return v;
            }
            let v = Sinkhorn::from((h, h, metric)).minimize().cost();
            if cache.len() >= SELF_COST_CACHE_LIMIT {
                cache.clear();
            }
            cache.insert(key, v);
            v
        })
    }
}

impl Coupling for Sinkhorn<'_> {
    type X = ClusterAbs;
    type Y = ClusterAbs;
    type P = Potential;
    type Q = Potential;
    type M = Metric;

    fn minimize(mut self) -> Self {
        self.sinkhorn();
        self
    }

    fn flow(&self, x: &Self::X, y: &Self::Y) -> Energy {
        self.coupling(**x, **y) * self.metric().raw_distance(x, y)
    }

    fn cost(&self) -> Energy {
        if let Some(cost) = self.cached_cost {
            debug_assert!(cost.is_finite());
            return cost;
        }
        self.phi()
            .support()
            .flat_map(|x| self.psi().support().map(move |y| (x, y)))
            .map(|(x, y)| self.flow(&ClusterAbs::from(x), &ClusterAbs::from(y)))
            .inspect(|x| debug_assert!(x.is_finite()))
            .sum::<Energy>()
    }
}

impl<'emd> From<(&'emd Histogram, &'emd Histogram, &'emd Metric)> for Sinkhorn<'emd> {
    fn from((mu, nu, metric): (&'emd Histogram, &'emd Histogram, &'emd Metric)) -> Self {
        Self {
            metric,
            mu,
            nu,
            lhs: Potential::uniform(mu),
            rhs: Potential::uniform(nu),
            cached_cost: None,
        }
    }
}
