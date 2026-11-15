use crate::consts::TensorFType;
use crate::math::graph::GradGraph;

mod const_lr;

use const_lr::ConstLrOptim;

enum OptimizerState<T: TensorFType> {
    ConstLr(ConstLrOptim<T>),
}

impl<T: TensorFType> OptimizerState<T> {
    fn apply(&self, data: &mut T, grad: &T) {
        match self {
            Self::ConstLr(optim) => optim.apply(data, grad),
        }
    }

    fn step(&mut self) {
        match self {
            Self::ConstLr(optim) => optim.step(),
        }
    }
}

pub struct Optimizer<T: TensorFType> {
    graph: GradGraph<T>,
    state: OptimizerState<T>,
}

impl<T: TensorFType> Optimizer<T> {
    pub(super) fn update(&self) {
        for expr in &self.graph.topo_seq {
            let (Some(grad), Some(it)) = (&expr.storage.grad, expr.ident_iter()) else {
                continue;
            };

            let (grad, it) = (&*grad.borrow(), &mut *it.borrow_mut());
            let data = &mut *expr.storage.data.borrow_mut();
            it.for_each(|pos| {
                self.state.apply(&mut data[pos[0]], &grad[pos[0]]);
            })
        }
    }

    pub fn step(&mut self) {
        self.update();
        self.state.step();
    }

    pub fn const_lr(graph: GradGraph<T>, lr: T) -> Self {
        Self {
            graph,
            state: OptimizerState::ConstLr({ const_lr::ConstLrOptim::new(lr) }),
        }
    }

    pub fn train(&mut self) {
        self.graph.eval_fwd();
        self.graph.eval_bwd();
        self.step();
    }

    pub fn eval_fwd(&self) {
        self.graph.eval_fwd();
    }

    pub fn train_for_epochs(&mut self, epochs: usize) {
        for _ in 0..epochs {
            self.train();
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::math::graph::GradGraph;
    use crate::math::op::binary::{add, mul, sub};
    use crate::math::op::ident::ident;
    use crate::math::op::matmul::mm;
    use crate::math::op::unary::silu;
    use crate::math::optimizer::Optimizer;
    use crate::tensor::Tensor;

    #[test]
    fn basic_test() {
        let x = ident(Tensor::new(&[10, 1], 1.0), false);
        let w = ident(Tensor::rand(&[5, 10]), true);
        let b = ident(Tensor::rand(&[5, 1]), true);
        let targets = ident(Tensor::new(&[5, 1], 10.0), false);

        let a = add(&mm(&w, &x).unwrap(), &b).unwrap();
        let z = silu(&a).unwrap();

        let err = sub(&z, &targets).unwrap();
        let loss = mul(&err, &err).unwrap();
        let graph = GradGraph::compile_from(&[&loss]);
        let mut optim = Optimizer::const_lr(graph, 0.01);

        optim.train_for_epochs(100);

        optim.eval_fwd();
        println!("loss: {:?}", loss.storage.data.borrow());
        println!("z: {:?}", z.storage.data.borrow());
        println!("a: {:?}", a.storage.data.borrow());
        println!("w: {:?}", w.storage.data.borrow());
        println!("b: {:?}", b.storage.data.borrow());
    }
}
