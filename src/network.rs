//! A small policy/value network with a native CPU training path. No pretrained
//! weights, GPU runtime, or Python ML dependency is required.
use crate::{actions::Rng, features};
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct Mlp {
    pub input: usize,
    pub hidden: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: f32,
}
impl Mlp {
    pub fn new(input: usize, hidden: usize, rng: &mut Rng) -> Self {
        let s1 = (6. / (input + hidden) as f32).sqrt();
        let s2 = (6. / (hidden + 1) as f32).sqrt();
        Self {
            input,
            hidden,
            w1: (0..input * hidden)
                .map(|_| (rng.unit() * 2. - 1.) * s1)
                .collect(),
            b1: vec![0.; hidden],
            w2: (0..hidden)
                .map(|_| (rng.unit() * 2. - 1.) * s2 * 0.1)
                .collect(),
            b2: 0.,
        }
    }
    pub fn forward(&self, x: &[f32]) -> (f32, Vec<f32>) {
        debug_assert_eq!(x.len(), self.input);
        let mut h = self.b1.clone();
        for (j, v) in h.iter_mut().enumerate() {
            for (i, &a) in x.iter().enumerate() {
                *v += self.w1[j * self.input + i] * a;
            }
            *v = v.tanh();
        }
        let y = self.b2 + self.w2.iter().zip(&h).map(|(w, h)| w * h).sum::<f32>();
        (y, h)
    }
    pub fn predict(&self, x: &[f32]) -> f32 {
        self.forward(x).0
    }
    pub fn update(&mut self, x: &[f32], gradient: f32, rate: f32) {
        self.update_batch(&[(x, gradient)], rate);
    }
    /// Sum gradients at one frozen parameter state, then apply one update.
    /// In particular all logits of a softmax must share that same state.
    pub fn update_batch(&mut self, examples: &[(&[f32], f32)], rate: f32) {
        let mut dw1 = vec![0.; self.w1.len()];
        let mut db1 = vec![0.; self.b1.len()];
        let mut dw2 = vec![0.; self.w2.len()];
        let mut db2 = 0.;
        for &(x, gradient) in examples {
            let (_, h) = self.forward(x);
            let g = gradient.clamp(-5., 5.);
            for (j, &hj) in h.iter().enumerate() {
                let dh = g * self.w2[j] * (1. - hj * hj);
                for (i, &xi) in x.iter().enumerate() {
                    dw1[j * self.input + i] += dh * xi;
                }
                db1[j] += dh;
                dw2[j] += g * hj;
            }
            db2 += g;
        }
        for (weights, gradients) in [
            (&mut self.w1, dw1),
            (&mut self.b1, db1),
            (&mut self.w2, dw2),
        ] {
            for (weight, gradient) in weights.iter_mut().zip(gradients) {
                *weight -= rate * gradient;
            }
        }
        self.b2 -= rate * db2;
    }
    fn valid(&self, input: usize) -> bool {
        self.input == input
            && self.hidden > 0
            && self.hidden <= 256
            && self.w1.len() == self.input * self.hidden
            && self.w2.len() == self.hidden
            && self.b1.len() == self.hidden
            && self
                .w1
                .iter()
                .chain(&self.w2)
                .chain(&self.b1)
                .chain(std::iter::once(&self.b2))
                .all(|f| f.is_finite())
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Model {
    pub format_version: u32,
    pub description: String,
    pub training_steps: u64,
    pub value: Mlp,
    pub policy: Mlp,
}
impl Model {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng(seed);
        Self {
            format_version: 1,
            description: "Randomly initialized relative-feature policy/value model".into(),
            training_steps: 0,
            value: Mlp::new(features::STATE_DIM, 32, &mut rng),
            policy: Mlp::new(features::ACTION_DIM, 32, &mut rng),
        }
    }
    pub fn load(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let m: Self = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        if m.format_version != 1
            || !m.value.valid(features::STATE_DIM)
            || !m.policy.valid(features::ACTION_DIM)
        {
            return Err("Unsupported or invalid model dimensions/weights.".into());
        }
        Ok(m)
    }
    pub fn save(&self, path: &str) -> Result<(), String> {
        if let Some(parent) = std::path::Path::new(path).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(
            path,
            serde_json::to_string(self).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())
    }
    pub fn value(&self, f: &[f32]) -> f32 {
        self.value.predict(f).tanh()
    }
    pub fn policy(&self, f: &[f32]) -> f32 {
        self.policy.predict(f)
    }
}
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return vec![];
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = logits
        .iter()
        .map(|&v| (v - max).clamp(-40., 0.).exp())
        .collect();
    let sum = p.iter().sum::<f32>();
    for v in &mut p {
        *v /= sum;
    }
    p
}
