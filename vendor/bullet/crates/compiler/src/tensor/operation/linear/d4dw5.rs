use crate::tensor::{DType, IRTrace, OpType, TNode, TType, TValue, TensorOp};

pub const D4DW5_SQUARES: usize = 49;
pub const D4DW5_POOL_REGIONS: usize = 5;
pub const D4DW5_RADII: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct T5bFrontOp {
    pub batch: usize,
    pub width: usize,
    pub vocab: usize,
    /// DW-pair (T5B4): pooled output also carries pool(clamp^2) as second half.
    pub pair: bool,
}

impl T5bFrontOp {
    pub fn new(batch: usize, width: usize, vocab: usize) -> Self {
        assert!(width > 0 && vocab > 0);
        Self { batch, width, vocab, pair: false }
    }
}

#[inline]
pub fn d2_to_rad(dr: i32, dc: i32) -> Option<usize> {
    let a = dr.abs();
    let b = dc.abs();
    match (a.min(b), a.max(b)) {
        (0, 0) => Some(0),
        (0, 1) => Some(1),
        (1, 1) => Some(2),
        (0, 2) => Some(3),
        (1, 2) => Some(4),
        (2, 2) => Some(5),
        _ => None,
    }
}

#[inline]
pub fn sq_region_and_scale(sq: usize) -> (usize, f32) {
    let (r, c) = (sq / 7, sq % 7);
    if (2..=4).contains(&r) && (2..=4).contains(&c) {
        (1, 0.125)
    } else if (1..=5).contains(&r) && (1..=5).contains(&c) {
        (2, 0.125)
    } else if (r == 0 || r == 6) && (c == 0 || c == 6) {
        (4, 0.25)
    } else {
        (3, 0.125)
    }
}

impl OpType for T5bFrontOp {
    fn opname(&self) -> String {
        format!("T5bFront<b={}, w={}, v={}>", self.batch, self.width, self.vocab)
    }

    fn inputs(&self) -> Vec<TType> {
        vec![
            TType::new(self.width * self.vocab, DType::F32),
            TType::new(self.width * D4DW5_RADII, DType::F32),
            TType::new(self.width, DType::F32),
            TType::new(self.batch * D4DW5_SQUARES, DType::I32),
        ]
    }

    fn outputs(&self) -> Vec<TType> {
        let regions = if self.pair { 2 * D4DW5_POOL_REGIONS } else { D4DW5_POOL_REGIONS };
        vec![TType::new(self.batch * regions * self.width, DType::F32)]
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        let (TValue::F32(lutw), TValue::F32(dw), TValue::F32(dwb), TValue::I32(pats)) =
            (inputs[0], inputs[1], inputs[2], inputs[3])
        else {
            return false;
        };
        let TValue::F32(pooled) = &mut outputs[0] else {
            return false;
        };
        let w = self.width;
        pooled.fill(0.0);

        let mut x = vec![0.0f32; D4DW5_SQUARES * w];
        for b in 0..self.batch {
            let bp = &pats[b * D4DW5_SQUARES..(b + 1) * D4DW5_SQUARES];
            for sq in 0..D4DW5_SQUARES {
                let pat = bp[sq];
                let dst = &mut x[sq * w..(sq + 1) * w];
                if pat >= 0 {
                    let src = &lutw[pat as usize * w..(pat as usize + 1) * w];
                    dst.copy_from_slice(src);
                } else {
                    dst.fill(0.0);
                }
            }

            let regions = if self.pair { 2 * D4DW5_POOL_REGIONS } else { D4DW5_POOL_REGIONS };
            let out_b = &mut pooled[b * regions * w..(b + 1) * regions * w];
            for sq in 0..D4DW5_SQUARES {
                let (r0, c0) = ((sq / 7) as i32, (sq % 7) as i32);
                let (reg, scale) = sq_region_and_scale(sq);
                for c in 0..w {
                    let mut s = [0.0f32; D4DW5_RADII];
                    s[0] = x[sq * w + c];
                    for dr in -2..=2 {
                        let nr = r0 + dr;
                        if !(0..7).contains(&nr) {
                            continue;
                        }
                        for dc in -2..=2 {
                            if dr == 0 && dc == 0 {
                                continue;
                            }
                            let nc = c0 + dc;
                            if !(0..7).contains(&nc) {
                                continue;
                            }
                            if let Some(rad) = d2_to_rad(dr, dc) {
                                let nsq = (nr * 7 + nc) as usize;
                                s[rad] += x[nsq * w + c];
                            }
                        }
                    }
                    let mut pre = s[0] + dwb[c];
                    for r in 0..D4DW5_RADII {
                        pre += dw[r * w + c] * s[r];
                    }
                    let y = pre.clamp(0.0, 1.0);
                    out_b[c] += 0.0625 * y;
                    out_b[reg * w + c] += scale * y;
                    if self.pair {
                        let y2 = y * y;
                        out_b[D4DW5_POOL_REGIONS * w + c] += 0.0625 * y2;
                        out_b[D4DW5_POOL_REGIONS * w + reg * w + c] += scale * y2;
                    }
                }
            }
        }
        true
    }

    fn backward<'a>(&self, inputs: Vec<TNode<'a>>, output_grads: Vec<TNode<'a>>) -> Result<Vec<TNode<'a>>, IRTrace> {
        let op = T5bFrontBwdOp(*self);
        output_grads[0]
            .builder()
            .add_op([inputs[0], inputs[1], inputs[2], inputs[3], output_grads[0]], op)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct T5bFrontBwdOp(pub T5bFrontOp);

impl OpType for T5bFrontBwdOp {
    fn opname(&self) -> String {
        let T5bFrontOp { batch, width, vocab, pair } = self.0;
        format!("T5bFrontBwd<b={batch}, w={width}, v={vocab}, pair={pair}>")
    }

    fn inputs(&self) -> Vec<TType> {
        let mut ins = self.0.inputs();
        let regions = if self.0.pair { 2 * D4DW5_POOL_REGIONS } else { D4DW5_POOL_REGIONS };
        ins.push(TType::new(self.0.batch * regions * self.0.width, DType::F32));
        ins
    }

    fn outputs(&self) -> Vec<TType> {
        vec![
            TType::new(self.0.width * self.0.vocab, DType::F32),
            TType::new(self.0.width * D4DW5_RADII, DType::F32),
            TType::new(self.0.width, DType::F32),
        ]
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        let (TValue::F32(lutw), TValue::F32(dw), TValue::F32(dwb), TValue::I32(pats), TValue::F32(d_pooled)) =
            (inputs[0], inputs[1], inputs[2], inputs[3], inputs[4])
        else {
            return false;
        };
        let (out0, rest) = outputs.split_at_mut(1);
        let (out1, out2) = rest.split_at_mut(1);
        let (TValue::F32(dlutw), TValue::F32(ddw), TValue::F32(ddwb)) =
            (&mut out0[0], &mut out1[0], &mut out2[0])
        else {
            return false;
        };

        let T5bFrontOp { batch, width: w, .. } = self.0;
        dlutw.fill(0.0);
        ddw.fill(0.0);
        ddwb.fill(0.0);

        let mut x = vec![0.0f32; D4DW5_SQUARES * w];
        let mut dpre = vec![0.0f32; D4DW5_SQUARES * w];

        for b in 0..batch {
            let bp = &pats[b * D4DW5_SQUARES..(b + 1) * D4DW5_SQUARES];
            for sq in 0..D4DW5_SQUARES {
                let pat = bp[sq];
                let dst = &mut x[sq * w..(sq + 1) * w];
                if pat >= 0 {
                    dst.copy_from_slice(&lutw[pat as usize * w..(pat as usize + 1) * w]);
                } else {
                    dst.fill(0.0);
                }
            }
            let regions = if self.0.pair { 2 * D4DW5_POOL_REGIONS } else { D4DW5_POOL_REGIONS };
            let dp = &d_pooled[b * regions * w..(b + 1) * regions * w];

            for sq in 0..D4DW5_SQUARES {
                let (r0, c0) = ((sq / 7) as i32, (sq % 7) as i32);
                let (reg, scale) = sq_region_and_scale(sq);
                for c in 0..w {
                    let mut s = [0.0f32; D4DW5_RADII];
                    s[0] = x[sq * w + c];
                    for dr in -2..=2 {
                        let nr = r0 + dr;
                        if !(0..7).contains(&nr) {
                            continue;
                        }
                        for dc in -2..=2 {
                            if dr == 0 && dc == 0 {
                                continue;
                            }
                            let nc = c0 + dc;
                            if !(0..7).contains(&nc) {
                                continue;
                            }
                            if let Some(rad) = d2_to_rad(dr, dc) {
                                s[rad] += x[(nr * 7 + nc) as usize * w + c];
                            }
                        }
                    }
                    let mut pre = s[0] + dwb[c];
                    for r in 0..D4DW5_RADII {
                        pre += dw[r * w + c] * s[r];
                    }
                    let mut dy = 0.0625 * dp[c] + scale * dp[reg * w + c];
                    if self.0.pair {
                        let y = pre.clamp(0.0, 1.0);
                        dy += 2.0 * y * (0.0625 * dp[D4DW5_POOL_REGIONS * w + c] + scale * dp[D4DW5_POOL_REGIONS * w + reg * w + c]);
                    }
                    let g = if pre > 0.0 && pre < 1.0 { dy } else { 0.0 };
                    dpre[sq * w + c] = g;
                    ddwb[c] += g;
                    for r in 0..D4DW5_RADII {
                        ddw[r * w + c] += g * s[r];
                    }
                }
            }

            for sq in 0..D4DW5_SQUARES {
                let pat = bp[sq];
                if pat < 0 {
                    continue;
                }
                let (r0, c0) = ((sq / 7) as i32, (sq % 7) as i32);
                let pat_off = pat as usize * w;
                for c in 0..w {
                    let mut g = [0.0f32; D4DW5_RADII];
                    g[0] = dpre[sq * w + c];
                    for dr in -2..=2 {
                        let nr = r0 + dr;
                        if !(0..7).contains(&nr) {
                            continue;
                        }
                        for dc in -2..=2 {
                            if dr == 0 && dc == 0 {
                                continue;
                            }
                            let nc = c0 + dc;
                            if !(0..7).contains(&nc) {
                                continue;
                            }
                            if let Some(rad) = d2_to_rad(dr, dc) {
                                g[rad] += dpre[(nr * 7 + nc) as usize * w + c];
                            }
                        }
                    }
                    let mut dx = g[0];
                    for r in 0..D4DW5_RADII {
                        dx += dw[r * w + c] * g[r];
                    }
                    dlutw[pat_off + c] += dx;
                }
            }
        }

        true
    }

    fn backward<'a>(&self, _inputs: Vec<TNode<'a>>, _output_grads: Vec<TNode<'a>>) -> Result<Vec<TNode<'a>>, IRTrace> {
        Err("Cannot call `backward` on `T5bFrontBwdOp`!".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_case(batch: usize, width: usize) {
        let vocab = 64;
        let op = T5bFrontOp::new(batch, width, vocab);
        let bwd = T5bFrontBwdOp(op);

        let mut lutw = vec![0.0f32; width * vocab];
        for (i, v) in lutw.iter_mut().enumerate() {
            *v = ((i * 37 % 101) as f32 - 42.0) * 0.005;
        }
        let mut dw = vec![0.0f32; width * D4DW5_RADII];
        for (i, v) in dw.iter_mut().enumerate() {
            *v = ((i * 19 % 41) as f32 - 20.0) * 0.01;
        }
        let mut dwb = vec![0.0f32; width];
        for (i, v) in dwb.iter_mut().enumerate() {
            // Mix interior (0.45..0.55) and saturated (< -0.5 or > 1.5) channels safely away from {0, 1} hinges.
            *v = match i % 5 {
                0 => -0.8,
                1 => 1.8,
                _ => 0.45 + ((i * 7 % 11) as f32) * 0.01,
            };
        }
        let mut pats = vec![0i32; batch * D4DW5_SQUARES];
        for (i, p) in pats.iter_mut().enumerate() {
            *p = if i % 17 == 5 { -1 } else { ((i * 13) % vocab) as i32 };
        }
        let mut d_pooled = vec![0.0f32; batch * D4DW5_POOL_REGIONS * width];
        for (i, v) in d_pooled.iter_mut().enumerate() {
            *v = ((i * 23 % 59) as f32 - 29.0) * 0.04;
        }

        let eval_loss = |lw: &[f32], d: &[f32], db: &[f32]| -> f64 {
            let mut out = TValue::F32(vec![0.0; batch * D4DW5_POOL_REGIONS * width]);
            assert!(op.evaluate(
                vec![
                    &TValue::F32(lw.to_vec()),
                    &TValue::F32(d.to_vec()),
                    &TValue::F32(db.to_vec()),
                    &TValue::I32(pats.clone()),
                ],
                vec![&mut out],
            ));
            let TValue::F32(ov) = out else { unreachable!() };
            ov.iter().zip(d_pooled.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
        };

        let mut dlutw = TValue::F32(vec![9.0; width * vocab]);
        let mut ddw = TValue::F32(vec![9.0; width * D4DW5_RADII]);
        let mut ddwb = TValue::F32(vec![9.0; width]);
        assert!(bwd.evaluate(
            vec![
                &TValue::F32(lutw.clone()),
                &TValue::F32(dw.clone()),
                &TValue::F32(dwb.clone()),
                &TValue::I32(pats.clone()),
                &TValue::F32(d_pooled.clone()),
            ],
            vec![&mut dlutw, &mut ddw, &mut ddwb],
        ));

        let eps = 5e-4f32;
        let TValue::F32(dlutw_v) = dlutw else { unreachable!() };
        let TValue::F32(ddw_v) = ddw else { unreachable!() };
        let TValue::F32(ddwb_v) = ddwb else { unreachable!() };

        for i in 0..dwb.len() {
            let mut p = dwb.clone();
            let mut m = dwb.clone();
            p[i] += eps;
            m[i] -= eps;
            let fd = ((eval_loss(&lutw, &dw, &p) - eval_loss(&lutw, &dw, &m)) / (2.0 * eps as f64)) as f32;
            assert!((fd - ddwb_v[i]).abs() < 2e-3, "ddwb[{i}]: ad={} fd={fd}", ddwb_v[i]);
        }
        for i in 0..dw.len() {
            let mut p = dw.clone();
            let mut m = dw.clone();
            p[i] += eps;
            m[i] -= eps;
            let fd = ((eval_loss(&lutw, &p, &dwb) - eval_loss(&lutw, &m, &dwb)) / (2.0 * eps as f64)) as f32;
            assert!((fd - ddw_v[i]).abs() < 2e-3, "ddw[{i}]: ad={} fd={fd}", ddw_v[i]);
        }
        for i in (0..lutw.len()).step_by(7) {
            let mut p = lutw.clone();
            let mut m = lutw.clone();
            p[i] += eps;
            m[i] -= eps;
            let fd = ((eval_loss(&p, &dw, &dwb) - eval_loss(&m, &dw, &dwb)) / (2.0 * eps as f64)) as f32;
            assert!((fd - dlutw_v[i]).abs() < 2e-3, "dlutw[{i}]: ad={} fd={fd}", dlutw_v[i]);
        }
    }

    #[test]
    fn t5b_front_fd_check() {
        test_case(1, 16);
        test_case(5, 32);
        test_case(3, 64);
    }
}
