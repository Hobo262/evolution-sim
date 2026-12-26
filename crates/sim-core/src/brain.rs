use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// 12 входів зору (3 промені × 4 канали) + ситість + вік + освітленість + is_sleeping.
pub const INPUT_SIZE: usize = 16;
/// forward, strafe_left, strafe_right, turn_left, turn_right, eat, sleep, divide.
pub const OUTPUT_SIZE: usize = 8;
/// Максимальна ширина першого (рекурентного) шару серед усіх пресетів.
pub const MAX_HIDDEN1: usize = 33;
/// Максимальна ширина другого прихованого шару серед усіх пресетів.
pub const MAX_HIDDEN2: usize = 22;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Action {
    Forward = 0,
    StrafeLeft = 1,
    StrafeRight = 2,
    TurnLeft = 3,
    TurnRight = 4,
    Eat = 5,
    Sleep = 6,
    Divide = 7,
}

impl Action {
    #[inline]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Action::Forward,
            1 => Action::StrafeLeft,
            2 => Action::StrafeRight,
            3 => Action::TurnLeft,
            4 => Action::TurnRight,
            5 => Action::Eat,
            6 => Action::Sleep,
            _ => Action::Divide,
        }
    }
}

/// Архітектура мозку Elman RNN:
/// - 1 прихований шар: Input -> H1 (з рекурентним H1 -> H1) -> Output
/// - 2 приховані шари: Input -> H1 (з рекурентним H1 -> H1) -> H2 -> Output
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrainArch {
    pub hidden1: usize,
    pub hidden2: Option<usize>,
}

impl BrainArch {
    pub const fn weight_count(self) -> usize {
        let h1 = self.hidden1;
        match self.hidden2 {
            None => INPUT_SIZE * h1 + h1 * h1 + h1 * OUTPUT_SIZE,
            Some(h2) => INPUT_SIZE * h1 + h1 * h1 + h1 * h2 + h2 * OUTPUT_SIZE,
        }
    }

    pub const fn bias_count(self) -> usize {
        match self.hidden2 {
            None => self.hidden1 + OUTPUT_SIZE,
            Some(h2) => self.hidden1 + h2 + OUTPUT_SIZE,
        }
    }

    pub const fn param_count(self) -> usize {
        self.weight_count() + self.bias_count()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BrainPreset {
    pub name: &'static str,
    pub arch: BrainArch,
}

pub const BRAIN_PRESETS: &[BrainPreset] = &[
    // 1 прихований шар (Elman RNN)
    BrainPreset { name: "rnn1_200",  arch: BrainArch { hidden1: 6,  hidden2: None } },
    BrainPreset { name: "rnn1_400",  arch: BrainArch { hidden1: 11, hidden2: None } },
    BrainPreset { name: "rnn1_600",  arch: BrainArch { hidden1: 15, hidden2: None } },
    BrainPreset { name: "rnn1_800",  arch: BrainArch { hidden1: 19, hidden2: None } },
    BrainPreset { name: "rnn1_1300", arch: BrainArch { hidden1: 26, hidden2: None } },
    BrainPreset { name: "rnn1_1900", arch: BrainArch { hidden1: 33, hidden2: None } },
    // 2 приховані шари (Elman RNN на 1-му шарі + 2-й прихований шар)
    BrainPreset { name: "rnn2_500",  arch: BrainArch { hidden1: 12, hidden2: Some(8) } },
    BrainPreset { name: "rnn2_800",  arch: BrainArch { hidden1: 16, hidden2: Some(12) } },
    BrainPreset { name: "rnn2_1200", arch: BrainArch { hidden1: 20, hidden2: Some(16) } },
    BrainPreset { name: "rnn2_1900", arch: BrainArch { hidden1: 27, hidden2: Some(22) } },
];

impl BrainPreset {
    pub fn from_name(name: &str) -> Option<&'static BrainPreset> {
        BRAIN_PRESETS.iter().find(|p| p.name == name)
    }
}

/// Щільний SoA-пул ваг і рекурентної пам'яті для всіх особин одного виду.
/// Усі мережі одного виду мають однаковий розмір, що дає лінійний доступ у пам'яті
/// (зручно для кешу CPU і майбутнього переносу на GPU/CUDA).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainPool {
    pub name: String,
    pub arch: BrainArch,
    pub param_count: usize,
    /// Ваги та зміщення всіх слотів підряд: `[slot * param_count .. (slot + 1) * param_count]`.
    pub weights: Vec<f32>,
    /// Стан пам'яті першого прихованого шару: `[slot * hidden1 .. (slot + 1) * hidden1]`.
    pub hidden: Vec<f32>,
    pub free_slots: Vec<u32>,
}

impl BrainPool {
    pub fn new(name: String, arch: BrainArch) -> Self {
        Self {
            name,
            arch,
            param_count: arch.param_count(),
            weights: Vec::new(),
            hidden: Vec::new(),
            free_slots: Vec::new(),
        }
    }

    pub fn alloc_random(&mut self, rng: &mut ChaCha8Rng) -> u32 {
        let slot = self.alloc_slot();
        let arch = self.arch;
        let h1 = arch.hidden1;
        let w = self.slot_weights_mut(slot);
        let w_ih_end = INPUT_SIZE * h1;
        let w_hh_end = w_ih_end + h1 * h1;

        // Помірна Xavier-подібна ініціалізація для уникнення насичення tanh на старті.
        let s_ih = (1.0 / INPUT_SIZE as f32).sqrt();
        let s_hh = (1.0 / h1 as f32).sqrt();

        for val in &mut w[..w_ih_end] {
            *val = rng.gen_range(-s_ih..=s_ih);
        }
        for val in &mut w[w_ih_end..w_hh_end] {
            *val = rng.gen_range(-s_hh..=s_hh);
        }
        match arch.hidden2 {
            None => {
                let w_ho_end = w_hh_end + h1 * OUTPUT_SIZE;
                for val in &mut w[w_hh_end..w_ho_end] {
                    *val = rng.gen_range(-s_hh..=s_hh);
                }
                for val in &mut w[w_ho_end..] {
                    *val = 0.0;
                }
            }
            Some(h2) => {
                let w_h12_end = w_hh_end + h1 * h2;
                let w_h2o_end = w_h12_end + h2 * OUTPUT_SIZE;
                let s_h2 = (1.0 / h2 as f32).sqrt();
                for val in &mut w[w_hh_end..w_h12_end] {
                    *val = rng.gen_range(-s_hh..=s_hh);
                }
                for val in &mut w[w_h12_end..w_h2o_end] {
                    *val = rng.gen_range(-s_h2..=s_h2);
                }
                for val in &mut w[w_h2o_end..] {
                    *val = 0.0;
                }
            }
        }

        self.reset_hidden(slot);
        slot
    }

    pub fn alloc_with_weights(&mut self, weights: &[f32]) -> u32 {
        debug_assert_eq!(weights.len(), self.param_count);
        let slot = self.alloc_slot();
        self.slot_weights_mut(slot).copy_from_slice(weights);
        self.reset_hidden(slot);
        slot
    }

    pub fn clone_from(&mut self, src_slot: u32) -> u32 {
        let dst_slot = self.alloc_slot();
        let pc = self.param_count;
        let src_start = src_slot as usize * pc;
        let dst_start = dst_slot as usize * pc;
        if src_start != dst_start {
            self.weights.copy_within(src_start..src_start + pc, dst_start);
        }
        self.reset_hidden(dst_slot);
        dst_slot
    }

    pub fn mutate(
        &mut self,
        slot: u32,
        prob: f32,
        std_dev: f32,
        clamp: f32,
        rng: &mut ChaCha8Rng,
    ) {
        if prob <= 0.0 || std_dev <= 0.0 {
            return;
        }
        let w = self.slot_weights_mut(slot);
        for val in w.iter_mut() {
            if rng.gen::<f32>() < prob {
                // Швидка наближена гаусівська мутація (Irwin-Hall, 3 рівномірні):
                // середнє 0, дисперсія = 1.0 -> множимо на std_dev.
                let noise = (rng.gen::<f32>() + rng.gen::<f32>() + rng.gen::<f32>() - 1.5) * 2.0;
                *val = (*val + noise * std_dev).clamp(-clamp, clamp);
            }
        }
    }

    pub fn reset_hidden(&mut self, slot: u32) {
        let h1 = self.arch.hidden1;
        let start = slot as usize * h1;
        self.hidden[start..start + h1].fill(0.0);
    }

    pub fn free_slot(&mut self, slot: u32) {
        self.free_slots.push(slot);
    }

    #[inline]
    pub fn slot_weights(&self, slot: u32) -> &[f32] {
        let start = slot as usize * self.param_count;
        &self.weights[start..start + self.param_count]
    }

    #[inline]
    pub fn slot_weights_mut(&mut self, slot: u32) -> &mut [f32] {
        let start = slot as usize * self.param_count;
        &mut self.weights[start..start + self.param_count]
    }

    #[inline]
    pub fn slot_hidden(&self, slot: u32) -> &[f32] {
        let h1 = self.arch.hidden1;
        let start = slot as usize * h1;
        &self.hidden[start..start + h1]
    }

    #[inline]
    pub fn set_slot_hidden(&mut self, slot: u32, next_hidden: &[f32; MAX_HIDDEN1]) {
        let h1 = self.arch.hidden1;
        let start = slot as usize * h1;
        self.hidden[start..start + h1].copy_from_slice(&next_hidden[..h1]);
    }

    fn alloc_slot(&mut self) -> u32 {
        if let Some(slot) = self.free_slots.pop() {
            slot
        } else {
            let slot = (self.weights.len() / self.param_count) as u32;
            self.weights.resize(self.weights.len() + self.param_count, 0.0);
            self.hidden.resize(self.hidden.len() + self.arch.hidden1, 0.0);
            slot
        }
    }

    /// Прямий прохід Elman RNN без жодних алокацій у купі (безпечно для паралелізму через rayon).
    #[inline]
    pub fn forward(
        &self,
        slot: u32,
        inputs: &[f32; INPUT_SIZE],
    ) -> (Action, [f32; MAX_HIDDEN1]) {
        let h1 = self.arch.hidden1;
        let w = self.slot_weights(slot);
        let prev_h1 = self.slot_hidden(slot);

        let w_ih_end = INPUT_SIZE * h1;
        let w_hh_end = w_ih_end + h1 * h1;
        let w_ih = &w[..w_ih_end];
        let w_hh = &w[w_ih_end..w_hh_end];

        let mut next_h1 = [0.0f32; MAX_HIDDEN1];
        let mut outputs = [0.0f32; OUTPUT_SIZE];

        match self.arch.hidden2 {
            None => {
                let w_ho_end = w_hh_end + h1 * OUTPUT_SIZE;
                let b_h1_end = w_ho_end + h1;
                let w_ho = &w[w_hh_end..w_ho_end];
                let b_h1 = &w[w_ho_end..b_h1_end];
                let b_out = &w[b_h1_end..b_h1_end + OUTPUT_SIZE];

                for j in 0..h1 {
                    let mut sum = b_h1[j];
                    let ih_row = &w_ih[j * INPUT_SIZE..(j + 1) * INPUT_SIZE];
                    for i in 0..INPUT_SIZE {
                        sum += inputs[i] * ih_row[i];
                    }
                    let hh_row = &w_hh[j * h1..(j + 1) * h1];
                    for i in 0..h1 {
                        sum += prev_h1[i] * hh_row[i];
                    }
                    next_h1[j] = sum.tanh();
                }

                for o in 0..OUTPUT_SIZE {
                    let mut sum = b_out[o];
                    let ho_row = &w_ho[o * h1..(o + 1) * h1];
                    for j in 0..h1 {
                        sum += next_h1[j] * ho_row[j];
                    }
                    outputs[o] = sum;
                }
            }
            Some(h2) => {
                let w_h12_end = w_hh_end + h1 * h2;
                let w_h2o_end = w_h12_end + h2 * OUTPUT_SIZE;
                let b_h1_end = w_h2o_end + h1;
                let b_h2_end = b_h1_end + h2;

                let w_h12 = &w[w_hh_end..w_h12_end];
                let w_h2o = &w[w_h12_end..w_h2o_end];
                let b_h1 = &w[w_h2o_end..b_h1_end];
                let b_h2 = &w[b_h1_end..b_h2_end];
                let b_out = &w[b_h2_end..b_h2_end + OUTPUT_SIZE];

                for j in 0..h1 {
                    let mut sum = b_h1[j];
                    let ih_row = &w_ih[j * INPUT_SIZE..(j + 1) * INPUT_SIZE];
                    for i in 0..INPUT_SIZE {
                        sum += inputs[i] * ih_row[i];
                    }
                    let hh_row = &w_hh[j * h1..(j + 1) * h1];
                    for i in 0..h1 {
                        sum += prev_h1[i] * hh_row[i];
                    }
                    next_h1[j] = sum.tanh();
                }

                let mut h2_act = [0.0f32; MAX_HIDDEN2];
                for k in 0..h2 {
                    let mut sum = b_h2[k];
                    let row = &w_h12[k * h1..(k + 1) * h1];
                    for j in 0..h1 {
                        sum += next_h1[j] * row[j];
                    }
                    h2_act[k] = sum.tanh();
                }

                for o in 0..OUTPUT_SIZE {
                    let mut sum = b_out[o];
                    let row = &w_h2o[o * h2..(o + 1) * h2];
                    for k in 0..h2 {
                        sum += h2_act[k] * row[k];
                    }
                    outputs[o] = sum;
                }
            }
        }

        let mut best_idx = 0usize;
        let mut best_val = outputs[0];
        for (idx, &val) in outputs.iter().enumerate().skip(1) {
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }

        (Action::from_index(best_idx), next_h1)
    }
}
