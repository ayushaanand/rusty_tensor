use crate::consts::TensorFType;

pub(super) struct ConstLrOptim<T: TensorFType> {
    lr: T,
}

impl<T: TensorFType> ConstLrOptim<T> {
    pub(super) fn apply(&self, data: &mut T, grad: &T) {
        *data -= self.lr * *grad;
    }

    pub(super) fn step(&mut self) {}

    pub(super) fn new(lr: T) -> Self {
        Self { lr }
    }
}
