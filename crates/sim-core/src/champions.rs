use serde::{Deserialize, Serialize};

use crate::brain::BrainArch;

/// Окрема збережена особина-чемпіон з її метриками та копією ваг мозку.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChampionEntry {
    pub score: f32,
    pub age_days: f32,
    pub food_eaten: u32,
    pub generation: u32,
    pub divided: bool,
    pub weights: Vec<f32>,
}

/// Архів найкращих особин одного конкретного виду.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeciesChampions {
    pub preset_name: String,
    pub arch: BrainArch,
    pub entries: Vec<ChampionEntry>,
}

impl SpeciesChampions {
    pub fn new(preset_name: String, arch: BrainArch) -> Self {
        Self {
            preset_name,
            arch,
            entries: Vec::new(),
        }
    }

    /// Додає кандидата в архів, якщо він кращий за найгірший запис або є вільне місце.
    /// Уникає повних дублікатів ваг у топі.
    pub fn try_insert(&mut self, entry: ChampionEntry, max_size: usize) {
        if max_size == 0 || entry.weights.len() != self.arch.param_count() {
            return;
        }
        if self.entries.len() >= max_size
            && self
                .entries
                .last()
                .is_some_and(|worst| entry.score <= worst.score)
        {
            return;
        }
        if self.entries.iter().any(|e| e.weights == entry.weights) {
            return;
        }

        self.entries.push(entry);
        self.entries
            .sort_by(|a, b| b.score.total_cmp(&a.score));
        self.entries.truncate(max_size);
    }

    pub fn best(&self) -> Option<&ChampionEntry> {
        self.entries.first()
    }
}

/// Збережений банк чемпіонів для повторного використання у нових експериментах.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChampionsBank {
    pub species: Vec<SpeciesChampions>,
}

impl ChampionsBank {
    pub fn find_matching(&self, preset_name: &str, arch: BrainArch) -> Option<&SpeciesChampions> {
        self.species
            .iter()
            .find(|s| s.preset_name == preset_name && s.arch == arch && !s.entries.is_empty())
    }
}

/// Прозора формула оцінки придатності (fitness) для відбору чемпіонів:
/// враховує тривалість життя, кількість з'їдених рослин, покоління та бонус за успішне ділення.
#[inline]
pub fn compute_fitness(age_days: f32, food_eaten: u32, generation: u32, divided: bool) -> f32 {
    let div_bonus = if divided { 25.0 } else { 0.0 };
    age_days + food_eaten as f32 * 3.0 + generation as f32 * 2.0 + div_bonus
}
