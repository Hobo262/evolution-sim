use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use thiserror::Error;

use crate::brain::BrainPreset;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("помилка читання файлу конфігурації: {0}")]
    Io(#[from] std::io::Error),
    #[error("помилка парсингу TOML: {0}")]
    Toml(#[from] toml::de::Error),
    #[error("невалідний параметр конфігурації: {0}")]
    Validation(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimConfig {
    pub simulation: SimulationConfig,
    pub world: WorldConfig,
    pub plants: PlantsConfig,
    pub animals: AnimalsConfig,
    pub mutation: MutationConfig,
    pub species: Vec<SpeciesConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationConfig {
    pub seed: u64,
    pub total_days: u64,
    pub checkpoint_every_days: u64,
    pub report_every_days: u64,
}

fn default_true() -> bool {
    true
}

fn default_elite_pool_size() -> usize {
    5
}

fn default_elite_clone_prob() -> f32 {
    0.8
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldConfig {
    pub width: u16,
    pub height: u16,
    pub ticks_per_day: u32,
    pub day_light_min: f32,
    pub day_light_max: f32,
    pub night_light_min: f32,
    pub night_light_max: f32,
    pub initial_animals: u32,
    pub min_population: u32,
    pub initial_plants: u32,
    /// Чи дозволено автоматичне поповнення при падінні популяції нижче `min_population`.
    #[serde(default = "default_true")]
    pub enable_refill: bool,
    /// Якщо `true`, при поповненні клонуються з мутацією найкращі особини (елітизм) замість чисто випадкових.
    #[serde(default)]
    pub elite_refill: bool,
    /// Скільки найкращих особин зберігати в архіві чемпіонів на кожен вид.
    #[serde(default = "default_elite_pool_size")]
    pub elite_pool_size: usize,
    /// Ймовірність взяти чемпіона з мутацією при елітному поповненні (решта — випадковий мозок для різноманіття).
    #[serde(default = "default_elite_clone_prob")]
    pub elite_clone_prob: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlantsConfig {
    pub spawn_prob_per_tick: f32,
    pub grow_days: u32,
    pub decay_days: u32,
    pub min_nutrition: f32,
    pub max_nutrition: f32,
    pub poison_radius: u16,
    pub poison_days: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnimalsConfig {
    pub vision_range: u16,
    pub max_age_days: u32,
    pub reproduce_min_age_days: u32,
    pub max_satiety: f32,
    pub start_satiety: f32,
    pub base_satiety_cost: f32,
    pub move_satiety_cost: f32,
    pub turn_satiety_cost: f32,
    pub sleep_cost_divisor: f32,
    pub wake_ticks: u32,
    pub poison_satiety_loss: f32,
    pub death_poison_radius: u16,
    pub death_poison_days: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MutationConfig {
    pub weight_prob: f32,
    pub weight_std: f32,
    pub weight_clamp: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeciesConfig {
    pub preset: String,
    pub brain_cost_per_tick: f32,
}

impl SimConfig {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let text = fs::read_to_string(path)?;
        let cfg: Self = toml::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        let err = |msg: &str| Err(ConfigError::Validation(msg.to_string()));

        if self.simulation.checkpoint_every_days == 0 {
            return err("simulation.checkpoint_every_days має бути >= 1");
        }
        if self.world.width < 8 || self.world.height < 8 {
            return err("world.width та world.height мають бути >= 8");
        }
        if self.world.ticks_per_day < 4 {
            return err("world.ticks_per_day має бути >= 4");
        }
        if self.world.day_light_max <= self.world.day_light_min {
            return err("world.day_light_max має бути > world.day_light_min");
        }
        if self.world.night_light_max < self.world.night_light_min {
            return err("world.night_light_max має бути >= world.night_light_min");
        }
        let max_cells = self.world.width as u64 * self.world.height as u64;
        if self.world.initial_animals as u64 + self.world.initial_plants as u64 > max_cells {
            return err("initial_animals + initial_plants перевищує кількість клітинок світу");
        }
        if self.world.min_population as u64 > max_cells {
            return err("world.min_population перевищує кількість клітинок світу");
        }
        if self.world.elite_pool_size == 0 {
            return err("world.elite_pool_size має бути >= 1");
        }
        if !(0.0..=1.0).contains(&self.world.elite_clone_prob) {
            return err("world.elite_clone_prob має бути в діапазоні [0.0, 1.0]");
        }
        if !(0.0..=1.0).contains(&self.plants.spawn_prob_per_tick) {
            return err("plants.spawn_prob_per_tick має бути в діапазоні [0.0, 1.0]");
        }
        if self.plants.grow_days == 0 || self.plants.decay_days == 0 {
            return err("plants.grow_days та plants.decay_days мають бути >= 1");
        }
        if self.plants.max_nutrition < self.plants.min_nutrition || self.plants.min_nutrition < 0.0 {
            return err("некоректні значення поживності рослин");
        }
        if self.plants.poison_days < 0.0 {
            return err("plants.poison_days має бути >= 0");
        }
        if self.animals.vision_range == 0 {
            return err("animals.vision_range має бути >= 1");
        }
        if self.animals.max_age_days == 0 {
            return err("animals.max_age_days має бути >= 1");
        }
        if self.animals.reproduce_min_age_days > self.animals.max_age_days {
            return err("animals.reproduce_min_age_days не може перевищувати max_age_days");
        }
        if self.animals.max_satiety <= 0.0 || self.animals.start_satiety <= 0.0 {
            return err("animals.max_satiety та start_satiety мають бути > 0");
        }
        if self.animals.start_satiety > self.animals.max_satiety {
            return err("animals.start_satiety не може перевищувати max_satiety");
        }
        if self.animals.sleep_cost_divisor <= 0.0 {
            return err("animals.sleep_cost_divisor має бути > 0");
        }
        if self.animals.base_satiety_cost < 0.0
            || self.animals.move_satiety_cost < 0.0
            || self.animals.turn_satiety_cost < 0.0
            || self.animals.poison_satiety_loss < 0.0
        {
            return err("витрати ситості не можуть бути від'ємними");
        }
        if self.animals.death_poison_days < 0.0 {
            return err("animals.death_poison_days має бути >= 0");
        }
        if !(0.0..=1.0).contains(&self.mutation.weight_prob) {
            return err("mutation.weight_prob має бути в діапазоні [0.0, 1.0]");
        }
        if self.mutation.weight_std < 0.0 || self.mutation.weight_clamp <= 0.0 {
            return err("некоректні параметри мутації (weight_std >= 0, weight_clamp > 0)");
        }
        if self.species.is_empty() {
            return err("має бути заданий хоча б один вид у [[species]]");
        }
        for sp in &self.species {
            if BrainPreset::from_name(&sp.preset).is_none() {
                return err(&format!(
                    "невідомий пресет виду '{}'. Запустіть `sim-cli presets` для списку.",
                    sp.preset
                ));
            }
            if sp.brain_cost_per_tick < 0.0 {
                return err("brain_cost_per_tick не може бути від'ємним");
            }
        }

        Ok(())
    }

    pub fn plant_grow_ticks(&self) -> u32 {
        self.plants.grow_days.saturating_mul(self.world.ticks_per_day)
    }

    pub fn plant_decay_ticks(&self) -> u32 {
        self.plants.decay_days.saturating_mul(self.world.ticks_per_day)
    }

    pub fn plant_total_ticks(&self) -> u32 {
        self.plant_grow_ticks().saturating_add(self.plant_decay_ticks())
    }

    pub fn plant_poison_ticks(&self) -> u32 {
        (self.plants.poison_days * self.world.ticks_per_day as f32).round() as u32
    }

    pub fn animal_death_poison_ticks(&self) -> u32 {
        (self.animals.death_poison_days * self.world.ticks_per_day as f32).round() as u32
    }

    pub fn max_age_ticks(&self) -> u32 {
        self.animals.max_age_days.saturating_mul(self.world.ticks_per_day)
    }

    pub fn reproduce_min_age_ticks(&self) -> u32 {
        self.animals
            .reproduce_min_age_days
            .saturating_mul(self.world.ticks_per_day)
    }

    pub fn light_at_tick(&self, tick: u64) -> f32 {
        let tpd = self.world.ticks_per_day as f32;
        let t = (tick % self.world.ticks_per_day as u64) as f32;
        let q = tpd * 0.25;
        let d_min = self.world.day_light_min;
        let d_max = self.world.day_light_max;
        let n_min = self.world.night_light_min;
        let n_max = self.world.night_light_max;

        if t < q {
            let f = t / q;
            d_min + (d_max - d_min) * f
        } else if t < 2.0 * q {
            let f = (t - q) / q;
            d_max + (d_min - d_max) * f
        } else if t < 3.0 * q {
            let f = (t - 2.0 * q) / q;
            n_min + (n_max - n_min) * f
        } else {
            let f = (t - 3.0 * q) / q;
            n_max + (n_min - n_max) * f
        }
    }

    pub fn light_spawn_factor(&self, light: f32) -> f32 {
        let level = light.round();
        if level <= 1.0 {
            0.0
        } else {
            let denom = (self.world.day_light_max - 1.0).max(1.0);
            ((level - 1.0) / denom).clamp(0.0, 1.0)
        }
    }

    pub fn plant_nutrition(&self, age_ticks: u32) -> f32 {
        if age_ticks == 0 {
            return 0.0;
        }
        let grow = self.plant_grow_ticks().max(1) as f32;
        let decay = self.plant_decay_ticks().max(1) as f32;
        let age = age_ticks as f32;
        let min_n = self.plants.min_nutrition;
        let max_n = self.plants.max_nutrition;

        if age <= grow {
            min_n + (max_n - min_n) * (age / grow)
        } else {
            let d = (age - grow).min(decay);
            max_n + (min_n - max_n) * (d / decay)
        }
    }
}
