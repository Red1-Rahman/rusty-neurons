use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum OptimError {
    ShapeMismatch { param_id: usize, expected: usize, got: usize },
    InvalidHyperparameter(&'static str),
    /// A gradient contained NaN or infinity. Reported before any parameter is modified.
    NonFiniteGradient { param_id: usize },
    /// Optimizer state no longer lines up with the parameters it is applied to.
    StateMismatch { param_id: usize, reason: &'static str },
    /// The same `Param::id` appeared twice in one call.
    DuplicateParam { param_id: usize },
    /// `step` was called with no parameters at all.
    NoParameters,
}

impl fmt::Display for OptimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OptimError::ShapeMismatch { param_id, expected, got } => write!(
                f,
                "shape mismatch for param {param_id}: expected {expected}, got {got}"
            ),
            OptimError::InvalidHyperparameter(msg) => write!(f, "invalid hyperparameter: {msg}"),
            OptimError::NonFiniteGradient { param_id } => {
                write!(f, "non-finite gradient for param {param_id}")
            }
            OptimError::StateMismatch { param_id, reason } => {
                write!(f, "optimizer state mismatch at param {param_id}: {reason}")
            }
            OptimError::DuplicateParam { param_id } => {
                write!(f, "param {param_id} was passed more than once")
            }
            OptimError::NoParameters => write!(f, "optimizer received no parameters"),
        }
    }
}

impl std::error::Error for OptimError {}

#[derive(Debug, Clone)]
pub struct Param {
    pub id: usize,
    pub name: String,
    pub(crate) data: Vec<f32>,
    pub(crate) grad: Option<Vec<f32>>,
    pub requires_grad: bool,
}

impl Param {
    pub fn new(id: usize, name: impl Into<String>, data: Vec<f32>, requires_grad: bool) -> Self {
        Self { id, name: name.into(), data, grad: None, requires_grad }
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn grad(&self) -> Option<&[f32]> {
        self.grad.as_deref()
    }

    pub fn accumulate_grad(&mut self, incoming: &[f32], scale: f32) -> Result<(), OptimError> {
        if !scale.is_finite() {
            return Err(OptimError::InvalidHyperparameter("scale must be finite"));
        }
        if !self.requires_grad {
            return Ok(());
        }
        if incoming.len() != self.data.len() {
            return Err(OptimError::ShapeMismatch {
                param_id: self.id,
                expected: self.data.len(),
                got: incoming.len(),
            });
        }
        match &mut self.grad {
            Some(existing) => {
                for (dst, &src) in existing.iter_mut().zip(incoming) {
                    *dst += src * scale;
                }
            }
            None => self.grad = Some(incoming.iter().map(|&v| v * scale).collect()),
        }
        Ok(())
    }
}
