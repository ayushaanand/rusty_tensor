use crate::consts::*;
use crate::math::{Expr, Storage, op::Op};
use crate::tensor::Tensor;

use crate::iterator::TensorIter;
use crate::tensor::TensorMeta;
use std::cell::RefCell;
use std::rc::Rc;

pub(crate) struct IdentOp {
    pub(super) it: RefCell<TensorIter>,
}

fn build_ident_op<T: TensorFType>(meta: TensorMeta, storage: Rc<Storage<T>>) -> Rc<Expr<T>> {
    Rc::new(Expr {
        op: Op::Ident(IdentOp {
            it: RefCell::new(TensorIter::new([&meta], 0).unwrap()),
        }),
        meta: meta,
        storage: storage,
    })
}

pub fn ident<T: TensorFType>(input: Tensor<T>, requires_grad: bool) -> Rc<Expr<T>> {
    build_ident_op(
        input.meta,
        Rc::new(Storage::new_from(input.data, requires_grad)),
    )
}

pub fn ident_expr<T: TensorFType>(input: &Rc<Expr<T>>) -> Rc<Expr<T>> {
    build_ident_op(input.meta.clone(), input.storage.clone())
}
