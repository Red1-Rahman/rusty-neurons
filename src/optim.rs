//! Optimizers: [`Sgd`] (with momentum and Nesterov), [`Adam`] and AdamW.
//!
//! Design notes
//!
//! - Optimizers own hyperparameters and per-parameter state, never the parameters. Each
//!   call receives the parameters as an iterator of `&mut Param`, which keeps the borrow
//!   checker out of the way of backward passes.
//! - Stateful optimizers keep one state slot per parameter, matched by iteration position.
//!   Pass the parameters in the same order on every call. The `Param::id` values are
//!   recorded on the first step and verified afterwards, so a reordered or resized
//!   parameter list is an error instead of silent corruption.
//! - `step` is atomic. All inputs are validated (shapes, finite gradients, state alignment)
//!   before the first weight is written, so a returned `Err` means nothing changed.
//! - Update rules follow `torch.optim.SGD`, `torch.optim.Adam` and `torch.optim.AdamW`.
//!
//! Deliberately not implemented: parameter groups (use one optimizer per group), step
//! hooks, closures, sparse gradients, and the foreach, fused or capturable code paths.

use std::collections::HashSet;

use crate::param::{OptimError, Param};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn check_lr(lr: f32) -> Result<(), OptimError> {
    if lr.is_finite() && lr >= 0.0 {
        Ok(())
    } else {
        Err(OptimError::InvalidHyperparameter(
            "lr must be finite and >= 0.0",
        ))
    }
}

fn check_weight_decay(weight_decay: f32) -> Result<(), OptimError> {
    if weight_decay.is_finite() && weight_decay >= 0.0 {
        Ok(())
    } else {
        Err(OptimError::InvalidHyperparameter(
            "weight_decay must be finite and >= 0.0",
        ))
    }
}

/// Collects the parameters, rejecting an empty list and duplicate ids.
fn collect_params<'a, I>(params: I) -> Result<Vec<&'a mut Param>, OptimError>
where
    I: IntoIterator<Item = &'a mut Param>,
{
    let params: Vec<&'a mut Param> = params.into_iter().collect();
    if params.is_empty() {
        return Err(OptimError::NoParameters);
    }
    let mut seen = HashSet::with_capacity(params.len());
    for p in &params {
        if !seen.insert(p.id) {
            return Err(OptimError::DuplicateParam { param_id: p.id });
        }
    }
    Ok(params)
}

/// Checks every trainable gradient for shape and finiteness without modifying anything.
fn validate_grads(params: &[&mut Param]) -> Result<(), OptimError> {
    for p in params {
        if !p.requires_grad {
            continue;
        }
        let Some(g) = p.grad.as_ref() else { continue };
        if g.len() != p.data.len() {
            return Err(OptimError::ShapeMismatch {
                param_id: p.id,
                expected: p.data.len(),
                got: g.len(),
            });
        }
        if g.iter().any(|v| !v.is_finite()) {
            return Err(OptimError::NonFiniteGradient { param_id: p.id });
        }
    }
    Ok(())
}

/// Per-parameter optimizer state, aligned with the parameter order of the first step.
///
/// The fields are public so state can be saved and restored (checkpointing) without any
/// serialization dependency. `slots[i]` is `None` until parameter `i` receives its first
/// gradient.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizerState<T> {
    pub param_ids: Vec<usize>,
    pub slots: Vec<Option<T>>,
}

impl<T> Default for OptimizerState<T> {
    fn default() -> Self {
        Self {
            param_ids: Vec::new(),
            slots: Vec::new(),
        }
    }
}

impl<T> OptimizerState<T> {
    /// Binds to the parameter list on the first call and verifies it on later calls.
    fn bind(&mut self, params: &[&mut Param]) -> Result<(), OptimError> {
        if self.param_ids.is_empty() {
            self.param_ids = params.iter().map(|p| p.id).collect();
            self.slots.clear();
            self.slots.resize_with(params.len(), || None);
            return Ok(());
        }
        if self.param_ids.len() != params.len() {
            return Err(OptimError::StateMismatch {
                param_id: params[0].id,
                reason: "parameter count changed since the first step",
            });
        }
        for (expected, p) in self.param_ids.iter().zip(params) {
            if *expected != p.id {
                return Err(OptimError::StateMismatch {
                    param_id: p.id,
                    reason: "parameter order or identity changed since the first step",
                });
            }
        }
        Ok(())
    }

    fn check_shape(&self) -> Result<(), OptimError> {
        if self.param_ids.len() != self.slots.len() {
            return Err(OptimError::StateMismatch {
                param_id: 0,
                reason: "param_ids and slots have different lengths",
            });
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Trait
// ---------------------------------------------------------------------------

pub trait Optimizer {
    /// Current learning rate.
    fn lr(&self) -> f32;

    /// Updates the learning rate, for example from a scheduler. Validated like the constructor.
    fn set_lr(&mut self, lr: f32) -> Result<(), OptimError>;

    /// Resets gradients.
    /// - `set_to_none = true`: drops gradient buffers to reclaim memory.
    /// - `set_to_none = false`: zeros existing buffers in place (`None` stays `None`).
    ///
    /// With `None` gradients, `step` skips the parameter. With zeroed gradients it still
    /// applies weight decay and momentum, as in PyTorch.
    fn zero_grad<'a, I>(&mut self, params: I, set_to_none: bool)
    where
        I: IntoIterator<Item = &'a mut Param>,
    {
        for p in params {
            if set_to_none {
                p.grad = None;
            } else if let Some(g) = p.grad.as_mut() {
                g.fill(0.0);
            }
        }
    }

    /// Applies one update to every param with `requires_grad == true` and a gradient.
    ///
    /// Errors, all raised before any weight changes: [`OptimError::NoParameters`],
    /// [`OptimError::DuplicateParam`], [`OptimError::ShapeMismatch`],
    /// [`OptimError::NonFiniteGradient`] and [`OptimError::StateMismatch`].
    fn step<'a, I>(&mut self, params: I) -> Result<(), OptimError>
    where
        I: IntoIterator<Item = &'a mut Param>;
}

// ---------------------------------------------------------------------------
// SGD
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct SgdConfig {
    pub lr: f32,
    /// Momentum factor. `0.0` disables momentum and keeps the optimizer stateless.
    pub momentum: f32,
    /// Dampening for momentum. Must be `0.0` with Nesterov.
    pub dampening: f32,
    /// Coupled L2 penalty: `grad += weight_decay * w`.
    pub weight_decay: f32,
    /// Nesterov momentum. Requires `momentum > 0.0` and `dampening == 0.0`.
    pub nesterov: bool,
    /// Ascend instead of descend by negating the gradient.
    pub maximize: bool,
}

impl Default for SgdConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
            maximize: false,
        }
    }
}

impl SgdConfig {
    fn validate(&self) -> Result<(), OptimError> {
        check_lr(self.lr)?;
        check_weight_decay(self.weight_decay)?;
        if !self.momentum.is_finite() || self.momentum < 0.0 {
            return Err(OptimError::InvalidHyperparameter(
                "momentum must be finite and >= 0.0",
            ));
        }
        if !self.dampening.is_finite() || !(0.0..=1.0).contains(&self.dampening) {
            return Err(OptimError::InvalidHyperparameter(
                "dampening must be in [0.0, 1.0]",
            ));
        }
        if self.nesterov && (self.momentum <= 0.0 || self.dampening != 0.0) {
            return Err(OptimError::InvalidHyperparameter(
                "nesterov requires momentum > 0.0 and dampening == 0.0",
            ));
        }
        Ok(())
    }
}

/// Stochastic gradient descent, matching `torch.optim.SGD`.
///
/// Per element, with `g` the gradient (negated if `maximize`):
///
/// ```text
/// g += weight_decay * w
/// buf = g                                   (first step of this parameter)
/// buf = momentum * buf + (1 - dampening) * g   (later steps)
/// g = nesterov ? g + momentum * buf : buf
/// w -= lr * g
/// ```
///
/// Without momentum the buffer is skipped and `g` is used directly.
#[derive(Debug, Clone)]
pub struct Sgd {
    cfg: SgdConfig,
    state: OptimizerState<Vec<f32>>,
}

impl Sgd {
    pub fn with_config(cfg: SgdConfig) -> Result<Self, OptimError> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            state: OptimizerState::default(),
        })
    }

    /// Plain SGD with coupled weight decay and no momentum.
    pub fn new(lr: f32, weight_decay: f32) -> Result<Self, OptimError> {
        Self::with_config(SgdConfig {
            lr,
            weight_decay,
            ..SgdConfig::default()
        })
    }

    pub fn config(&self) -> &SgdConfig {
        &self.cfg
    }

    /// Copies the momentum buffers for checkpointing.
    pub fn export_state(&self) -> OptimizerState<Vec<f32>> {
        self.state.clone()
    }

    /// Restores momentum buffers. Lengths are checked against the parameters on the next step.
    pub fn load_state(&mut self, state: OptimizerState<Vec<f32>>) -> Result<(), OptimError> {
        state.check_shape()?;
        self.state = state;
        Ok(())
    }
}

impl Optimizer for Sgd {
    fn lr(&self) -> f32 {
        self.cfg.lr
    }

    fn set_lr(&mut self, lr: f32) -> Result<(), OptimError> {
        check_lr(lr)?;
        self.cfg.lr = lr;
        Ok(())
    }

    fn step<'a, I>(&mut self, params: I) -> Result<(), OptimError>
    where
        I: IntoIterator<Item = &'a mut Param>,
    {
        let mut params = collect_params(params)?;
        validate_grads(&params)?;

        let SgdConfig {
            lr,
            momentum,
            dampening,
            weight_decay,
            nesterov,
            maximize,
        } = self.cfg;
        let use_momentum = momentum != 0.0;

        if use_momentum {
            self.state.bind(&params)?;
            for (p, slot) in params.iter().zip(&self.state.slots) {
                if let Some(buf) = slot {
                    if buf.len() != p.data.len() {
                        return Err(OptimError::StateMismatch {
                            param_id: p.id,
                            reason: "momentum buffer length differs from parameter length",
                        });
                    }
                }
            }
        }

        // Nothing below can fail, so the update is all-or-nothing.
        for (i, p) in params.iter_mut().enumerate() {
            if !p.requires_grad {
                continue;
            }
            let Param { data, grad, .. } = &mut **p;
            let Some(g) = grad.as_ref() else { continue };

            if use_momentum {
                let slot = &mut self.state.slots[i];
                let first = slot.is_none();
                let buf = slot.get_or_insert_with(|| vec![0.0; data.len()]);
                for ((w, &gv), b) in data.iter_mut().zip(g.iter()).zip(buf.iter_mut()) {
                    let mut gr = if maximize { -gv } else { gv };
                    if weight_decay != 0.0 {
                        gr += weight_decay * *w;
                    }
                    *b = if first {
                        gr
                    } else {
                        momentum * *b + (1.0 - dampening) * gr
                    };
                    let update = if nesterov { gr + momentum * *b } else { *b };
                    *w -= lr * update;
                }
            } else {
                for (w, &gv) in data.iter_mut().zip(g.iter()) {
                    let mut gr = if maximize { -gv } else { gv };
                    if weight_decay != 0.0 {
                        gr += weight_decay * *w;
                    }
                    *w -= lr * gr;
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Adam and AdamW
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct AdamConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Use the AMSGrad variant (running max of the second moment).
    pub amsgrad: bool,
    /// Ascend instead of descend by negating the gradient.
    pub maximize: bool,
    /// `false`: Adam with coupled L2 (`grad += weight_decay * w`).
    /// `true`: AdamW, where decay shrinks the weights directly and never enters the moments.
    pub decoupled_weight_decay: bool,
}

impl Default for AdamConfig {
    /// `torch.optim.Adam` defaults.
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            amsgrad: false,
            maximize: false,
            decoupled_weight_decay: false,
        }
    }
}

impl AdamConfig {
    /// `torch.optim.AdamW` defaults: decoupled decay with `weight_decay = 1e-2`.
    pub fn adamw() -> Self {
        Self {
            weight_decay: 1e-2,
            decoupled_weight_decay: true,
            ..Self::default()
        }
    }

    fn validate(&self) -> Result<(), OptimError> {
        check_lr(self.lr)?;
        check_weight_decay(self.weight_decay)?;
        if !self.eps.is_finite() || self.eps < 0.0 {
            return Err(OptimError::InvalidHyperparameter(
                "eps must be finite and >= 0.0",
            ));
        }
        if !self.beta1.is_finite() || !(0.0..1.0).contains(&self.beta1) {
            return Err(OptimError::InvalidHyperparameter(
                "beta1 must be in [0.0, 1.0)",
            ));
        }
        if !self.beta2.is_finite() || !(0.0..1.0).contains(&self.beta2) {
            return Err(OptimError::InvalidHyperparameter(
                "beta2 must be in [0.0, 1.0)",
            ));
        }
        Ok(())
    }
}

/// State for one parameter: step count and the moment estimates.
#[derive(Debug, Clone, PartialEq)]
pub struct AdamParamState {
    pub step: u64,
    pub exp_avg: Vec<f32>,
    pub exp_avg_sq: Vec<f32>,
    /// Present only when `amsgrad` is enabled.
    pub max_exp_avg_sq: Option<Vec<f32>>,
}

/// Adam and AdamW, matching `torch.optim.Adam` and `torch.optim.AdamW`.
///
/// Per element, with `g` the gradient (negated if `maximize`) and step count `t`:
///
/// ```text
/// decoupled: w *= 1 - lr * weight_decay        coupled: g += weight_decay * w
/// m = beta1 * m + (1 - beta1) * g
/// v = beta2 * v + (1 - beta2) * g^2            (amsgrad: v = max(v_max, v))
/// w -= (lr / (1 - beta1^t)) * m / (sqrt(v) / sqrt(1 - beta2^t) + eps)
/// ```
///
/// Bias corrections are computed in `f64`. Each parameter has its own step count, which
/// advances only when that parameter actually receives an update.
#[derive(Debug, Clone)]
pub struct Adam {
    cfg: AdamConfig,
    state: OptimizerState<AdamParamState>,
}

/// AdamW is [`Adam`] built from [`AdamConfig::adamw`].
pub type AdamW = Adam;

impl Adam {
    pub fn new(cfg: AdamConfig) -> Result<Self, OptimError> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            state: OptimizerState::default(),
        })
    }

    pub fn config(&self) -> &AdamConfig {
        &self.cfg
    }

    /// Copies step counts and moment estimates for checkpointing.
    pub fn export_state(&self) -> OptimizerState<AdamParamState> {
        self.state.clone()
    }

    /// Restores state. Buffer lengths are checked against the parameters on the next step.
    pub fn load_state(&mut self, state: OptimizerState<AdamParamState>) -> Result<(), OptimError> {
        state.check_shape()?;
        for (id, slot) in state.param_ids.iter().zip(&state.slots) {
            let Some(s) = slot else { continue };
            if s.exp_avg.len() != s.exp_avg_sq.len() {
                return Err(OptimError::StateMismatch {
                    param_id: *id,
                    reason: "exp_avg and exp_avg_sq have different lengths",
                });
            }
            match &s.max_exp_avg_sq {
                Some(m) if !self.cfg.amsgrad || m.len() != s.exp_avg.len() => {
                    return Err(OptimError::StateMismatch {
                        param_id: *id,
                        reason: "max_exp_avg_sq does not match the amsgrad setting or length",
                    });
                }
                None if self.cfg.amsgrad => {
                    return Err(OptimError::StateMismatch {
                        param_id: *id,
                        reason: "amsgrad is enabled but max_exp_avg_sq is missing",
                    });
                }
                _ => {}
            }
        }
        self.state = state;
        Ok(())
    }
}

impl Optimizer for Adam {
    fn lr(&self) -> f32 {
        self.cfg.lr
    }

    fn set_lr(&mut self, lr: f32) -> Result<(), OptimError> {
        check_lr(lr)?;
        self.cfg.lr = lr;
        Ok(())
    }

    fn step<'a, I>(&mut self, params: I) -> Result<(), OptimError>
    where
        I: IntoIterator<Item = &'a mut Param>,
    {
        let mut params = collect_params(params)?;
        validate_grads(&params)?;
        self.state.bind(&params)?;
        for (p, slot) in params.iter().zip(&self.state.slots) {
            if let Some(s) = slot {
                if s.exp_avg.len() != p.data.len() {
                    return Err(OptimError::StateMismatch {
                        param_id: p.id,
                        reason: "moment buffer length differs from parameter length",
                    });
                }
            }
        }

        let AdamConfig {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            amsgrad,
            maximize,
            decoupled_weight_decay,
        } = self.cfg;

        // Nothing below can fail, so the update is all-or-nothing.
        for (i, p) in params.iter_mut().enumerate() {
            if !p.requires_grad {
                continue;
            }
            let Param { data, grad, .. } = &mut **p;
            let Some(g) = grad.as_ref() else { continue };

            let n = data.len();
            let st = self.state.slots[i].get_or_insert_with(|| AdamParamState {
                step: 0,
                exp_avg: vec![0.0; n],
                exp_avg_sq: vec![0.0; n],
                max_exp_avg_sq: amsgrad.then(|| vec![0.0; n]),
            });
            st.step += 1;

            let t = st.step as f64;
            let bias1 = 1.0 - (beta1 as f64).powf(t);
            let bias2 = 1.0 - (beta2 as f64).powf(t);
            let step_size = (lr as f64 / bias1) as f32;
            let bias2_sqrt = bias2.sqrt() as f32;
            let decay = 1.0 - lr * weight_decay;

            for k in 0..n {
                let mut gr = if maximize { -g[k] } else { g[k] };
                if weight_decay != 0.0 {
                    if decoupled_weight_decay {
                        data[k] *= decay;
                    } else {
                        gr += weight_decay * data[k];
                    }
                }
                st.exp_avg[k] += (1.0 - beta1) * (gr - st.exp_avg[k]);
                st.exp_avg_sq[k] = beta2 * st.exp_avg_sq[k] + (1.0 - beta2) * gr * gr;
                let v = match st.max_exp_avg_sq.as_mut() {
                    Some(max) => {
                        if st.exp_avg_sq[k] > max[k] {
                            max[k] = st.exp_avg_sq[k];
                        }
                        max[k]
                    }
                    None => st.exp_avg_sq[k],
                };
                let denom = v.sqrt() / bias2_sqrt + eps;
                data[k] -= step_size * st.exp_avg[k] / denom;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f32 = 1e-5;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= TOL * (1.0 + b.abs())
    }

    fn param(id: usize, data: &[f32]) -> Param {
        Param::new(id, format!("p{id}"), data.to_vec(), true)
    }

    fn grad_at(t: usize) -> f32 {
        ((t as f32) * 0.7).sin() + 0.1
    }

    // ----- f64 reference implementations, written independently of the optimizers -----

    #[allow(clippy::too_many_arguments)]
    fn ref_sgd(
        w0: f64,
        steps: usize,
        lr: f64,
        mom: f64,
        damp: f64,
        wd: f64,
        nesterov: bool,
        maximize: bool,
    ) -> f64 {
        let (mut w, mut buf) = (w0, None::<f64>);
        for t in 1..=steps {
            let mut g = grad_at(t) as f64;
            if maximize {
                g = -g;
            }
            g += wd * w;
            if mom != 0.0 {
                let b = match buf {
                    None => g,
                    Some(b) => mom * b + (1.0 - damp) * g,
                };
                buf = Some(b);
                g = if nesterov { g + mom * b } else { b };
            }
            w -= lr * g;
        }
        w
    }

    fn ref_adam(w0: f64, steps: usize, c: &AdamConfig) -> f64 {
        let (lr, b1, b2) = (c.lr as f64, c.beta1 as f64, c.beta2 as f64);
        let (eps, wd) = (c.eps as f64, c.weight_decay as f64);
        let (mut w, mut m, mut v, mut vmax) = (w0, 0.0, 0.0, 0.0f64);
        for t in 1..=steps {
            let mut g = grad_at(t) as f64;
            if c.maximize {
                g = -g;
            }
            if c.decoupled_weight_decay {
                w *= 1.0 - lr * wd;
            } else {
                g += wd * w;
            }
            m = b1 * m + (1.0 - b1) * g;
            v = b2 * v + (1.0 - b2) * g * g;
            let m_hat = m / (1.0 - b1.powi(t as i32));
            let v_used = if c.amsgrad {
                vmax = vmax.max(v);
                vmax
            } else {
                v
            };
            let v_hat = v_used / (1.0 - b2.powi(t as i32));
            w -= lr * m_hat / (v_hat.sqrt() + eps);
        }
        w
    }

    fn run<O: Optimizer>(opt: &mut O, w0: f32, steps: usize) -> f32 {
        let mut p = param(0, &[w0]);
        for t in 1..=steps {
            p.accumulate_grad(&[grad_at(t)], 1.0).unwrap();
            opt.step([&mut p]).unwrap();
            opt.zero_grad([&mut p], true);
        }
        p.data()[0]
    }

    // ----- hyperparameter validation -----

    #[test]
    fn sgd_rejects_bad_hyperparameters() {
        let bad = |c: SgdConfig| Sgd::with_config(c).is_err();
        assert!(bad(SgdConfig { lr: -0.1, ..Default::default() }));
        assert!(bad(SgdConfig { lr: f32::NAN, ..Default::default() }));
        assert!(bad(SgdConfig { weight_decay: -1.0, ..Default::default() }));
        assert!(bad(SgdConfig { momentum: -0.5, ..Default::default() }));
        assert!(bad(SgdConfig { dampening: 1.5, ..Default::default() }));
        // Nesterov needs momentum and zero dampening.
        assert!(bad(SgdConfig { nesterov: true, ..Default::default() }));
        assert!(bad(SgdConfig { nesterov: true, momentum: 0.9, dampening: 0.1, ..Default::default() }));
        assert!(Sgd::with_config(SgdConfig { nesterov: true, momentum: 0.9, ..Default::default() }).is_ok());
        assert!(Sgd::new(0.0, 0.0).is_ok());
    }

    #[test]
    fn adam_rejects_bad_hyperparameters() {
        let bad = |c: AdamConfig| Adam::new(c).is_err();
        assert!(bad(AdamConfig { lr: f32::INFINITY, ..Default::default() }));
        assert!(bad(AdamConfig { beta1: 1.0, ..Default::default() }));
        assert!(bad(AdamConfig { beta2: -0.1, ..Default::default() }));
        assert!(bad(AdamConfig { eps: -1e-8, ..Default::default() }));
        assert!(bad(AdamConfig { weight_decay: f32::NAN, ..Default::default() }));
        assert!(Adam::new(AdamConfig::default()).is_ok());
        assert!(Adam::new(AdamConfig::adamw()).is_ok());
    }

    #[test]
    fn set_lr_is_validated() {
        let mut opt = Sgd::new(0.1, 0.0).unwrap();
        opt.set_lr(0.05).unwrap();
        assert_eq!(opt.lr(), 0.05);
        assert!(opt.set_lr(-1.0).is_err());
        assert_eq!(opt.lr(), 0.05);
    }

    // ----- numerical agreement with the references -----

    #[test]
    fn plain_sgd_hand_computation() {
        let mut p = param(0, &[0.5]);
        let mut opt = Sgd::new(0.01, 1e-4).unwrap();
        p.accumulate_grad(&[0.2], 1.0).unwrap();
        opt.step([&mut p]).unwrap();
        // 0.5 - 0.01 * (0.2 + 1e-4 * 0.5) = 0.4979995
        assert!(close(p.data()[0], 0.4979995), "got {}", p.data()[0]);
    }

    #[test]
    fn sgd_variants_match_reference() {
        let cases = [
            (0.0, 0.0, 0.0, false, false),
            (0.9, 0.0, 0.0, false, false),
            (0.9, 0.1, 0.0, false, false),
            (0.9, 0.0, 0.01, true, false),
            (0.5, 0.0, 0.02, false, true),
            (0.0, 0.0, 0.05, false, true),
        ];
        for (mom, damp, wd, nesterov, maximize) in cases {
            let cfg = SgdConfig {
                lr: 0.05,
                momentum: mom,
                dampening: damp,
                weight_decay: wd,
                nesterov,
                maximize,
            };
            let mut opt = Sgd::with_config(cfg).unwrap();
            let got = run(&mut opt, 1.0, 40);
            let want = ref_sgd(1.0, 40, 0.05, mom as f64, damp as f64, wd as f64, nesterov, maximize);
            assert!(
                (got as f64 - want).abs() < 1e-4,
                "mom={mom} damp={damp} wd={wd} nesterov={nesterov} maximize={maximize}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn adam_variants_match_reference() {
        let base = AdamConfig { lr: 0.01, ..AdamConfig::default() };
        let variants = [
            base.clone(),
            AdamConfig { weight_decay: 0.1, ..base.clone() },
            AdamConfig { weight_decay: 0.1, decoupled_weight_decay: true, ..base.clone() },
            AdamConfig { amsgrad: true, ..base.clone() },
            AdamConfig { maximize: true, amsgrad: true, weight_decay: 0.05, ..base.clone() },
            AdamConfig { beta1: 0.0, ..base.clone() },
        ];
        for cfg in variants {
            let mut opt = Adam::new(cfg.clone()).unwrap();
            let got = run(&mut opt, 1.0, 60);
            let want = ref_adam(1.0, 60, &cfg);
            assert!(
                (got as f64 - want).abs() < 1e-4,
                "{cfg:?}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn adam_first_step_is_lr_times_sign() {
        // With bias correction the first step is lr * g / (|g| + eps), about lr * sign(g).
        let mut p = param(0, &[1.0]);
        let mut opt = Adam::new(AdamConfig { lr: 0.1, ..Default::default() }).unwrap();
        p.accumulate_grad(&[0.5], 1.0).unwrap();
        opt.step([&mut p]).unwrap();
        assert!(close(p.data()[0], 0.9), "got {}", p.data()[0]);
    }

    #[test]
    fn coupled_and_decoupled_decay_differ() {
        let step_once = |decoupled: bool| {
            let mut p = param(0, &[1.0]);
            let cfg = AdamConfig {
                lr: 0.1,
                weight_decay: 0.1,
                decoupled_weight_decay: decoupled,
                ..Default::default()
            };
            let mut opt = Adam::new(cfg).unwrap();
            p.accumulate_grad(&[0.5], 1.0).unwrap();
            opt.step([&mut p]).unwrap();
            p.data()[0]
        };
        // Coupled: g = 0.5 + 0.1 = 0.6, step is still about lr, so w = 0.9.
        assert!(close(step_once(false), 0.9));
        // Decoupled: w = 1 * (1 - 0.1 * 0.1) = 0.99, then minus lr = 0.89.
        assert!(close(step_once(true), 0.89));
    }

    #[test]
    fn optimizers_converge_on_a_quadratic() {
        // Minimize (w - 3)^2, gradient 2 * (w - 3).
        fn solve<O: Optimizer>(mut opt: O, iters: usize) -> f32 {
            let mut p = param(0, &[-4.0]);
            for _ in 0..iters {
                opt.zero_grad([&mut p], true);
                let g = 2.0 * (p.data()[0] - 3.0);
                p.accumulate_grad(&[g], 1.0).unwrap();
                opt.step([&mut p]).unwrap();
            }
            p.data()[0]
        }
        let sgd = Sgd::with_config(SgdConfig { lr: 0.05, momentum: 0.9, nesterov: true, ..Default::default() }).unwrap();
        assert!((solve(sgd, 300) - 3.0).abs() < 1e-2);
        let adam = Adam::new(AdamConfig { lr: 0.1, ..Default::default() }).unwrap();
        assert!((solve(adam, 400) - 3.0).abs() < 1e-2);
    }

    // ----- skipping, zeroing, input validation -----

    #[test]
    fn frozen_and_gradless_params_are_untouched() {
        let mut frozen = Param::new(0, "frozen", vec![1.0], false);
        let mut no_grad = param(1, &[2.0]);
        let mut active = param(2, &[3.0]);
        frozen.accumulate_grad(&[9.0], 1.0).unwrap();
        active.accumulate_grad(&[1.0], 1.0).unwrap();
        let mut opt = Adam::new(AdamConfig { weight_decay: 0.5, decoupled_weight_decay: true, ..Default::default() }).unwrap();
        opt.step([&mut frozen, &mut no_grad, &mut active]).unwrap();
        assert_eq!(frozen.data(), &[1.0]);
        assert_eq!(no_grad.data(), &[2.0]);
        assert_ne!(active.data(), &[3.0]);
    }

    #[test]
    fn zero_grad_modes() {
        let mut a = param(0, &[1.0, 2.0]);
        let mut b = param(1, &[3.0]);
        let mut opt = Sgd::new(0.1, 0.0).unwrap();
        a.accumulate_grad(&[0.5, 0.5], 1.0).unwrap();

        opt.zero_grad([&mut a, &mut b], false);
        assert_eq!(a.grad(), Some(&[0.0, 0.0][..]));
        assert!(b.grad().is_none());

        opt.zero_grad([&mut a, &mut b], true);
        assert!(a.grad().is_none());
    }

    #[test]
    fn works_with_a_vec_of_params() {
        let mut params = vec![param(0, &[1.0]), param(1, &[1.0])];
        let mut opt = Sgd::new(0.5, 0.0).unwrap();
        params[0].accumulate_grad(&[1.0], 1.0).unwrap();
        opt.step(params.iter_mut()).unwrap();
        assert!(close(params[0].data()[0], 0.5));
        assert!(close(params[1].data()[0], 1.0));
    }

    #[test]
    fn empty_and_duplicate_params_are_rejected() {
        let mut opt = Sgd::new(0.1, 0.0).unwrap();
        let none: [&mut Param; 0] = [];
        assert_eq!(opt.step(none), Err(OptimError::NoParameters));

        let mut a = param(7, &[1.0]);
        let mut b = param(7, &[1.0]);
        assert_eq!(
            opt.step([&mut a, &mut b]),
            Err(OptimError::DuplicateParam { param_id: 7 })
        );
    }

    #[test]
    fn non_finite_gradient_leaves_everything_untouched() {
        for cfg_is_adam in [false, true] {
            let mut good = param(0, &[1.0]);
            let mut bad = param(1, &[1.0]);
            good.accumulate_grad(&[1.0], 1.0).unwrap();
            bad.accumulate_grad(&[f32::NAN], 1.0).unwrap();

            let err = if cfg_is_adam {
                Adam::new(AdamConfig::default()).unwrap().step([&mut good, &mut bad])
            } else {
                Sgd::new(0.1, 0.0).unwrap().step([&mut good, &mut bad])
            };
            assert_eq!(err, Err(OptimError::NonFiniteGradient { param_id: 1 }));
            assert_eq!(good.data(), &[1.0], "earlier param must not be updated");
        }
    }

    #[test]
    fn shape_mismatch_is_atomic() {
        let mut good = param(0, &[1.0]);
        let mut bad = param(1, &[1.0, 2.0]);
        good.accumulate_grad(&[1.0], 1.0).unwrap();
        bad.grad = Some(vec![1.0]); // wrong length, only possible inside the crate
        let mut opt = Sgd::new(0.1, 0.0).unwrap();
        assert_eq!(
            opt.step([&mut good, &mut bad]),
            Err(OptimError::ShapeMismatch { param_id: 1, expected: 2, got: 1 })
        );
        assert_eq!(good.data(), &[1.0]);
    }

    // ----- state handling -----

    #[test]
    fn reordered_or_resized_params_are_detected() {
        let mut opt = Adam::new(AdamConfig::default()).unwrap();
        let mut a = param(0, &[1.0]);
        let mut b = param(1, &[1.0]);
        a.accumulate_grad(&[1.0], 1.0).unwrap();
        b.accumulate_grad(&[1.0], 1.0).unwrap();
        opt.step([&mut a, &mut b]).unwrap();

        assert!(matches!(
            opt.step([&mut b, &mut a]),
            Err(OptimError::StateMismatch { .. })
        ));
        assert!(matches!(
            opt.step([&mut a]),
            Err(OptimError::StateMismatch { .. })
        ));
        // The right order still works afterwards.
        opt.step([&mut a, &mut b]).unwrap();
    }

    #[test]
    fn param_that_gets_a_gradient_later_starts_its_own_step_count() {
        let mut opt = Adam::new(AdamConfig::default()).unwrap();
        let mut a = param(0, &[1.0]);
        let mut b = param(1, &[1.0]);
        a.accumulate_grad(&[1.0], 1.0).unwrap();
        opt.step([&mut a, &mut b]).unwrap();
        b.accumulate_grad(&[1.0], 1.0).unwrap();
        opt.step([&mut a, &mut b]).unwrap();
        let st = opt.export_state();
        assert_eq!(st.slots[0].as_ref().unwrap().step, 2);
        assert_eq!(st.slots[1].as_ref().unwrap().step, 1);
    }

    #[test]
    fn export_and_load_state_resume_identically() {
        let cfg = AdamConfig { lr: 0.01, amsgrad: true, ..Default::default() };
        let mut opt_a = Adam::new(cfg.clone()).unwrap();
        let mut pa = param(0, &[1.0, -1.0]);
        for t in 1..=5 {
            pa.accumulate_grad(&[grad_at(t), -grad_at(t)], 1.0).unwrap();
            opt_a.step([&mut pa]).unwrap();
            opt_a.zero_grad([&mut pa], true);
        }

        // Fresh optimizer and a copy of the weights, resumed from the saved state.
        let mut opt_b = Adam::new(cfg).unwrap();
        opt_b.load_state(opt_a.export_state()).unwrap();
        let mut pb = pa.clone();

        for t in 6..=10 {
            for (opt, p) in [(&mut opt_a, &mut pa), (&mut opt_b, &mut pb)] {
                p.accumulate_grad(&[grad_at(t), -grad_at(t)], 1.0).unwrap();
                opt.step([&mut *p]).unwrap();
                opt.zero_grad([&mut *p], true);
            }
        }
        assert_eq!(pa.data(), pb.data());
    }

    #[test]
    fn load_state_rejects_inconsistent_state() {
        let mut opt = Adam::new(AdamConfig { amsgrad: true, ..Default::default() }).unwrap();
        let bad = OptimizerState {
            param_ids: vec![0],
            slots: vec![Some(AdamParamState {
                step: 1,
                exp_avg: vec![0.0],
                exp_avg_sq: vec![0.0],
                max_exp_avg_sq: None, // amsgrad needs it
            })],
        };
        assert!(opt.load_state(bad).is_err());

        let mut sgd = Sgd::new(0.1, 0.0).unwrap();
        let ragged = OptimizerState { param_ids: vec![0, 1], slots: vec![None] };
        assert!(sgd.load_state(ragged).is_err());
    }

    #[test]
    fn loaded_state_with_wrong_length_fails_on_step() {
        let mut opt = Sgd::with_config(SgdConfig { momentum: 0.9, ..Default::default() }).unwrap();
        opt.load_state(OptimizerState { param_ids: vec![0], slots: vec![Some(vec![0.0; 3])] }).unwrap();
        let mut p = param(0, &[1.0]);
        p.accumulate_grad(&[1.0], 1.0).unwrap();
        assert!(matches!(opt.step([&mut p]), Err(OptimError::StateMismatch { .. })));
        assert_eq!(p.data(), &[1.0]);
    }

    #[test]
    fn micro_batch_accumulation_feeds_the_optimizer() {
        let mut p = param(0, &[0.5]);
        p.accumulate_grad(&[0.2], 0.5).unwrap();
        p.accumulate_grad(&[0.2], 0.5).unwrap();
        assert!(close(p.grad().unwrap()[0], 0.2));
        let mut opt = Sgd::new(0.01, 1e-4).unwrap();
        opt.step([&mut p]).unwrap();
        assert!(close(p.data()[0], 0.4979995));
    }
}
