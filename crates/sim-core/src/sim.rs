use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::brain::{Action, BrainPool, BrainPreset, INPUT_SIZE, MAX_HIDDEN1};
use crate::champions::{compute_fitness, ChampionEntry, ChampionsBank, SpeciesChampions};
use crate::config::SimConfig;
use crate::world::{
    strafe_left_dir, strafe_right_dir, turn_left, turn_right, Animals, Grid, NewAnimal, SleepState,
    EMPTY_ANIMAL,
};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpeciesCounters {
    pub births: u64,
    pub starved: u64,
    pub old_age: u64,
    pub refills: u64,
}

#[derive(Debug, Clone)]
pub struct SpeciesDayStats {
    pub name: String,
    pub alive: u32,
    pub avg_satiety: f32,
    pub avg_age_days: f32,
    pub max_gen: u32,
    pub births_day: u64,
    pub starved_day: u64,
    pub old_age_day: u64,
}

#[derive(Debug, Clone)]
pub struct DayStats {
    pub day: u64,
    pub tick: u64,
    pub light: f32,
    pub alive_total: u32,
    pub plants: u32,
    pub poisoned_cells: u32,
    pub births_day: u64,
    pub starved_day: u64,
    pub old_age_day: u64,
    pub refills_day: u64,
    pub species: Vec<SpeciesDayStats>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RayHitKind {
    None,
    Plant,
    Animal,
    Poison,
}

#[derive(Debug, Clone, Copy)]
pub struct RayHit {
    pub ray_dir: u8,
    pub dist: u16,
    pub hit_x: u16,
    pub hit_y: u16,
    pub kind: RayHitKind,
    pub nutrition_norm: f32,
}

#[derive(Debug, Clone)]
pub struct AnimalInspection {
    pub id: u32,
    pub species_idx: usize,
    pub species_name: String,
    pub x: u16,
    pub y: u16,
    pub dir: u8,
    pub satiety: f32,
    pub age_days: f32,
    pub generation: u32,
    pub food_eaten: u32,
    pub sleep_state: SleepState,
    pub wake_timer: u32,
    pub inputs: [f32; INPUT_SIZE],
    pub chosen_action: Action,
    pub rays: [RayHit; 3],
}

#[derive(Debug, Clone, Copy)]
struct Decision {
    id: u32,
    action: Action,
    next_hidden: [f32; MAX_HIDDEN1],
}

/// Повний серіалізований стан симуляції (зберігається в чекпоінт).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Simulation {
    pub config: SimConfig,
    pub grid: Grid,
    pub animals: Animals,
    pub brain_pools: Vec<BrainPool>,
    pub brain_costs: Vec<f32>,
    pub species_counters: Vec<SpeciesCounters>,
    #[serde(default)]
    pub champions: Vec<SpeciesChampions>,
    pub tick: u64,
    pub next_refill_species: usize,
    pub rng: ChaCha8Rng,

    #[serde(skip)]
    alive_ids_buf: Vec<u32>,
    #[serde(skip)]
    decisions_buf: Vec<Decision>,
    #[serde(skip)]
    rot_cells_buf: Vec<usize>,
}

impl Simulation {
    pub fn new(config: SimConfig) -> Self {
        Self::new_with_champions(config, None)
    }

    /// Створює нову симуляцію, опціонально засіваючи стартову популяцію зі збереженого банку чемпіонів.
    pub fn new_with_champions(config: SimConfig, seed_champions: Option<&ChampionsBank>) -> Self {
        config.validate().expect("конфігурація має бути валідною");

        let rng = ChaCha8Rng::seed_from_u64(config.simulation.seed);
        let grid = Grid::new(config.world.width, config.world.height);
        let animals = Animals::with_capacity(config.world.initial_animals as usize * 2);

        let mut brain_pools = Vec::with_capacity(config.species.len());
        let mut brain_costs = Vec::with_capacity(config.species.len());
        let mut species_counters = Vec::with_capacity(config.species.len());
        let mut champions = Vec::with_capacity(config.species.len());

        for sp in &config.species {
            let preset = BrainPreset::from_name(&sp.preset)
                .expect("пресет перевірено у config.validate()");
            let mut sp_champions = SpeciesChampions::new(preset.name.to_string(), preset.arch);
            if let Some(bank) = seed_champions {
                if let Some(found) = bank.find_matching(preset.name, preset.arch) {
                    for entry in found.entries.iter().take(config.world.elite_pool_size) {
                        sp_champions
                            .try_insert(entry.clone(), config.world.elite_pool_size);
                    }
                }
            }
            brain_pools.push(BrainPool::new(preset.name.to_string(), preset.arch));
            brain_costs.push(sp.brain_cost_per_tick);
            species_counters.push(SpeciesCounters::default());
            champions.push(sp_champions);
        }

        let mut sim = Self {
            config,
            grid,
            animals,
            brain_pools,
            brain_costs,
            species_counters,
            champions,
            tick: 0,
            next_refill_species: 0,
            rng,
            alive_ids_buf: Vec::new(),
            decisions_buf: Vec::new(),
            rot_cells_buf: Vec::new(),
        };

        sim.seed_initial_world();
        sim
    }

    fn seed_initial_world(&mut self) {
        let num_species = self.brain_pools.len();
        let initial_animals = self.config.world.initial_animals as usize;
        let mut spawned_per_sp = vec![0usize; num_species];

        for i in 0..initial_animals {
            let sp_idx = i % num_species;
            let num_champs = self.champions[sp_idx].entries.len();
            let spawned = if num_champs > 0 {
                let k = spawned_per_sp[sp_idx];
                let champ_idx = k % num_champs;
                // Першу копію кожного чемпіона залишаємо без мутації, решту — злегка мутуємо.
                let mutate = k >= num_champs;
                self.spawn_from_champion(sp_idx, champ_idx, mutate)
            } else {
                self.spawn_random_animal(sp_idx)
            };
            if !spawned {
                break;
            }
            spawned_per_sp[sp_idx] += 1;
        }
        self.next_refill_species = initial_animals % num_species;

        let max_plant_age = self.config.plant_grow_ticks().max(1);
        for _ in 0..self.config.world.initial_plants {
            if let Some(cell_idx) = self.find_random_empty_cell(true) {
                // Випадковий початковий вік рослин у фазі росту, щоб їжа була різної стиглості.
                self.grid.plant_age[cell_idx] = self.rng.gen_range(1..=max_plant_age);
            } else {
                break;
            }
        }
    }

    pub fn species_names(&self) -> Vec<String> {
        self.brain_pools.iter().map(|p| p.name.clone()).collect()
    }

    pub fn current_day(&self) -> u64 {
        self.tick / self.config.world.ticks_per_day as u64
    }

    pub fn current_light(&self) -> f32 {
        self.config.light_at_tick(self.tick)
    }

    /// Найбільший номер покоління серед усіх живих особин.
    pub fn max_generation(&self) -> u32 {
        let mut max_gen = 0u32;
        for (i, &is_alive) in self.animals.alive.iter().enumerate() {
            if is_alive && self.animals.generation[i] > max_gen {
                max_gen = self.animals.generation[i];
            }
        }
        max_gen
    }

    /// Кількість живих особин кожного виду (без скидання лічильників доби).
    pub fn alive_per_species(&self) -> Vec<u32> {
        let mut counts = vec![0u32; self.brain_pools.len()];
        for (i, &is_alive) in self.animals.alive.iter().enumerate() {
            if is_alive {
                counts[self.animals.species_idx[i] as usize] += 1;
            }
        }
        counts
    }

    /// Детальний read-only стан тварини для інспектора в GUI (входи, промені зору, поточна дія).
    pub fn inspect_animal(&self, id: u32) -> Option<AnimalInspection> {
        let i = id as usize;
        if i >= self.animals.alive.len() || !self.animals.alive[i] {
            return None;
        }
        let light = self.current_light();
        let light_norm = (light / self.config.world.day_light_max.max(1.0)).clamp(0.0, 1.0);
        let max_satiety = self.config.animals.max_satiety;
        let max_age_f = self.config.max_age_ticks().max(1) as f32;
        let vision_range = self.config.animals.vision_range;
        let plant_max_nutr = self.config.plants.max_nutrition.max(1.0);

        let (inputs, rays) = build_inputs_with_rays(
            &self.grid,
            &self.animals,
            &self.config,
            i,
            vision_range,
            plant_max_nutr,
            max_satiety,
            max_age_f,
            light_norm,
        );
        let sp = self.animals.species_idx[i] as usize;
        let slot = self.animals.brain_slot[i];
        let (chosen_action, _) = self.brain_pools[sp].forward(slot, &inputs);

        Some(AnimalInspection {
            id,
            species_idx: sp,
            species_name: self.brain_pools[sp].name.clone(),
            x: self.animals.x[i],
            y: self.animals.y[i],
            dir: self.animals.dir[i],
            satiety: self.animals.satiety[i],
            age_days: self.animals.age_ticks[i] as f32 / self.config.world.ticks_per_day.max(1) as f32,
            generation: self.animals.generation[i],
            food_eaten: self.animals.food_eaten[i],
            sleep_state: SleepState::from_u8(self.animals.sleep_state[i]),
            wake_timer: self.animals.wake_timer[i],
            inputs,
            chosen_action,
            rays,
        })
    }

    /// Один повний двофазний детермінований тік симуляції:
    /// 1) Паралельна фаза рішень (read-only світ та ваги мозків).
    /// 2) Послідовна детермінована фаза виконання дій, метаболізму, рослин і поповнення популяції.
    pub fn step(&mut self) {
        let light = self.current_light();
        let light_norm = (light / self.config.world.day_light_max.max(1.0)).clamp(0.0, 1.0);
        let max_satiety = self.config.animals.max_satiety;
        let max_age_ticks = self.config.max_age_ticks();
        let max_age_f = max_age_ticks.max(1) as f32;
        let vision_range = self.config.animals.vision_range;
        let plant_max_nutr = self.config.plants.max_nutrition.max(1.0);
        let reproduce_min_age = self.config.reproduce_min_age_ticks();
        let base_cost = self.config.animals.base_satiety_cost;
        let move_cost = self.config.animals.move_satiety_cost;
        let turn_cost = self.config.animals.turn_satiety_cost;
        let sleep_div = self.config.animals.sleep_cost_divisor;
        let wake_ticks = self.config.animals.wake_ticks;
        let poison_loss = self.config.animals.poison_satiety_loss;
        let death_poison_r = self.config.animals.death_poison_radius;
        let death_poison_t = self.config.animal_death_poison_ticks();
        let mut_prob = self.config.mutation.weight_prob;
        let mut_std = self.config.mutation.weight_std;
        let mut_clamp = self.config.mutation.weight_clamp;

        self.animals.collect_alive_ids(&mut self.alive_ids_buf);

        // --- Фаза 1: паралельне обчислення рішень ---
        let grid = &self.grid;
        let animals = &self.animals;
        let brain_pools = &self.brain_pools;
        let cfg = &self.config;
        let alive_ids = &self.alive_ids_buf;

        self.decisions_buf.clear();
        self.decisions_buf.reserve(alive_ids.len());
        alive_ids
            .par_iter()
            .map(|&id| {
                let i = id as usize;
                let inputs = build_inputs(
                    grid,
                    animals,
                    cfg,
                    i,
                    vision_range,
                    plant_max_nutr,
                    max_satiety,
                    max_age_f,
                    light_norm,
                );
                let sp = animals.species_idx[i] as usize;
                let slot = animals.brain_slot[i];
                let (action, next_hidden) = brain_pools[sp].forward(slot, &inputs);
                Decision {
                    id,
                    action,
                    next_hidden,
                }
            })
            .collect_into_vec(&mut self.decisions_buf);

        // --- Фаза 2: детерміноване застосування дій ---
        for dec in &self.decisions_buf {
            let i = dec.id as usize;
            let sp = self.animals.species_idx[i] as usize;
            let slot = self.animals.brain_slot[i];
            self.brain_pools[sp].set_slot_hidden(slot, &dec.next_hidden);
        }

        let n = self.decisions_buf.len();
        if n > 0 {
            // Зсув стартового індексу, щоб одні й ті самі менші ID не мали постійної переваги в конфліктах.
            let offset = (self.tick as usize) % n;
            for k in 0..n {
                let dec = self.decisions_buf[(k + offset) % n];
                let id = dec.id;
                let i = id as usize;
                if !self.animals.alive[i] {
                    continue;
                }

                let cur_state = SleepState::from_u8(self.animals.sleep_state[i]);
                let mut action_to_run: Option<Action> = None;

                // Сон / пробудження (тварина може заснути навіть посеред пробудження).
                if dec.action == Action::Sleep {
                    self.animals.sleep_state[i] = SleepState::Sleeping as u8;
                    self.animals.wake_timer[i] = 0;
                } else {
                    match cur_state {
                        SleepState::Sleeping => {
                            if wake_ticks == 0 {
                                self.animals.sleep_state[i] = SleepState::Awake as u8;
                                self.animals.wake_timer[i] = 0;
                                action_to_run = Some(dec.action);
                            } else {
                                self.animals.sleep_state[i] = SleepState::Waking as u8;
                                self.animals.wake_timer[i] = wake_ticks - 1;
                                if self.animals.wake_timer[i] == 0 {
                                    self.animals.sleep_state[i] = SleepState::Awake as u8;
                                }
                            }
                        }
                        SleepState::Waking => {
                            let rem = self.animals.wake_timer[i].saturating_sub(1);
                            self.animals.wake_timer[i] = rem;
                            if rem == 0 {
                                self.animals.sleep_state[i] = SleepState::Awake as u8;
                            }
                        }
                        SleepState::Awake => {
                            action_to_run = Some(dec.action);
                        }
                    }
                }

                let mut extra_cost = 0.0f32;
                let mut divided = false;

                if let Some(action) = action_to_run {
                    let x = self.animals.x[i];
                    let y = self.animals.y[i];
                    let dir = self.animals.dir[i];

                    match action {
                        Action::Forward | Action::StrafeLeft | Action::StrafeRight => {
                            let move_dir = match action {
                                Action::Forward => dir,
                                Action::StrafeLeft => strafe_left_dir(dir),
                                Action::StrafeRight => strafe_right_dir(dir),
                                _ => unreachable!(),
                            };
                            let (tx, ty) = self.grid.step_from(x, y, move_dir, 1);
                            let old_cell = self.grid.idx(x, y);
                            let new_cell = self.grid.idx(tx, ty);
                            if self.grid.is_passable(new_cell) {
                                self.grid.animal_id[old_cell] = EMPTY_ANIMAL;
                                self.grid.animal_id[new_cell] = id;
                                self.animals.x[i] = tx;
                                self.animals.y[i] = ty;
                                extra_cost += move_cost;
                            }
                        }
                        Action::TurnLeft => {
                            self.animals.dir[i] = turn_left(dir);
                            extra_cost += turn_cost;
                        }
                        Action::TurnRight => {
                            self.animals.dir[i] = turn_right(dir);
                            extra_cost += turn_cost;
                        }
                        Action::Eat => {
                            let (fx, fy) = self.grid.step_from(x, y, dir, 1);
                            let front_cell = self.grid.idx(fx, fy);
                            let plant_age = self.grid.plant_age[front_cell];
                            if plant_age > 0 {
                                let nutrition = self.config.plant_nutrition(plant_age);
                                self.grid.plant_age[front_cell] = 0;
                                self.animals.satiety[i] =
                                    (self.animals.satiety[i] + nutrition).min(max_satiety);
                                self.animals.food_eaten[i] += 1;
                            }
                        }
                        Action::Divide => {
                            if self.animals.age_ticks[i] >= reproduce_min_age
                                && self.animals.satiety[i] > 0.0
                            {
                                if let Some((cx, cy)) = self.find_free_neighbor_cell(x, y) {
                                    let half = self.animals.satiety[i] * 0.5;
                                    let sp = self.animals.species_idx[i] as usize;
                                    let parent_slot = self.animals.brain_slot[i];
                                    let child_gen = self.animals.generation[i] + 1;

                                    // Зберігаємо мозок батька (до мутації) в архів чемпіонів з бонусом за успішне ділення.
                                    self.record_champion_from_animal(i, true);

                                    // Спершу клонуємо мозок батька для 2-ї дитини, потім мутуємо обидва!
                                    let child2_slot = self.brain_pools[sp].clone_from(parent_slot);
                                    self.brain_pools[sp].mutate(
                                        parent_slot,
                                        mut_prob,
                                        mut_std,
                                        mut_clamp,
                                        &mut self.rng,
                                    );
                                    self.brain_pools[sp].reset_hidden(parent_slot);
                                    self.brain_pools[sp].mutate(
                                        child2_slot,
                                        mut_prob,
                                        mut_std,
                                        mut_clamp,
                                        &mut self.rng,
                                    );

                                    // 1-ша дитина лишається на місці батька.
                                    self.animals.satiety[i] = half;
                                    self.animals.age_ticks[i] = 0;
                                    self.animals.food_eaten[i] = 0;
                                    self.animals.generation[i] = child_gen;
                                    self.animals.sleep_state[i] = SleepState::Awake as u8;
                                    self.animals.wake_timer[i] = 0;

                                    // 2-га дитина з'являється на знайденій сусідній клітинці (радіус 1 або 2).
                                    let child2_dir = self.rng.gen_range(0..8);
                                    let child2_id = self.animals.spawn(NewAnimal {
                                        x: cx,
                                        y: cy,
                                        dir: child2_dir,
                                        satiety: half,
                                        species_idx: sp as u16,
                                        brain_slot: child2_slot,
                                        generation: child_gen,
                                    });
                                    let child2_cell = self.grid.idx(cx, cy);
                                    self.grid.animal_id[child2_cell] = child2_id;

                                    self.species_counters[sp].births += 1;
                                    divided = true;
                                }
                            }
                        }
                        Action::Sleep => {}
                    }
                }

                // Метаболізм, отруєння, старіння і перевірка смерті.
                let sp = self.animals.species_idx[i] as usize;
                let now_state = SleepState::from_u8(self.animals.sleep_state[i]);
                let metabolic_base = if now_state == SleepState::Sleeping {
                    base_cost / sleep_div
                } else {
                    base_cost
                };
                let mut total_loss = metabolic_base + self.brain_costs[sp] + extra_cost;

                let cell = self.grid.idx(self.animals.x[i], self.animals.y[i]);
                if self.grid.poison_ticks[cell] > 0 {
                    total_loss += poison_loss;
                }

                self.animals.satiety[i] -= total_loss;
                if !divided {
                    self.animals.age_ticks[i] += 1;
                }

                // Головне правило: якщо ситість <= 0 — тварина миттєво помирає від голоду.
                if self.animals.satiety[i] <= 0.0 {
                    let (ax, ay) = (self.animals.x[i], self.animals.y[i]);
                    self.kill_animal(id, ax, ay, death_poison_r, death_poison_t);
                    self.species_counters[sp].starved += 1;
                } else if self.animals.age_ticks[i] >= max_age_ticks {
                    let (ax, ay) = (self.animals.x[i], self.animals.y[i]);
                    self.kill_animal(id, ax, ay, death_poison_r, death_poison_t);
                    self.species_counters[sp].old_age += 1;
                }
            }
        }

        // --- Оновлення отруєння, рослин та виростання нових ---
        self.step_grid(light);

        // --- Підтримання мінімальної популяції (по черзі між видами) ---
        self.refill_min_population();

        self.tick += 1;
    }

    fn kill_animal(&mut self, id: u32, x: u16, y: u16, poison_radius: u16, poison_ticks: u32) {
        self.record_champion_from_animal(id as usize, false);
        let cell = self.grid.idx(x, y);
        self.grid.animal_id[cell] = EMPTY_ANIMAL;
        let (sp, slot) = self.animals.kill(id);
        self.brain_pools[sp as usize].free_slot(slot);
        if poison_ticks > 0 {
            self.grid.poison_circle(x, y, poison_radius, poison_ticks);
        }
    }

    fn record_champion_from_animal(&mut self, i: usize, divided: bool) {
        let sp = self.animals.species_idx[i] as usize;
        let max_size = self.config.world.elite_pool_size.max(1);
        let age_days =
            self.animals.age_ticks[i] as f32 / self.config.world.ticks_per_day.max(1) as f32;
        let food_eaten = self.animals.food_eaten[i];
        let generation = self.animals.generation[i];
        let score = compute_fitness(age_days, food_eaten, generation, divided);

        // Швидка перевірка перед копіюванням ваг.
        let pool = &self.champions[sp];
        if pool.entries.len() >= max_size
            && pool.entries.last().is_some_and(|w| score <= w.score)
        {
            return;
        }

        let slot = self.animals.brain_slot[i];
        let weights = self.brain_pools[sp].slot_weights(slot).to_vec();
        self.champions[sp].try_insert(
            ChampionEntry {
                score,
                age_days,
                food_eaten,
                generation,
                divided,
                weights,
            },
            max_size,
        );
    }

    /// Експортує банк найкращих особин кожного виду, поєднуючи історичний архів із поточними живими.
    pub fn export_champions(&self) -> ChampionsBank {
        let max_size = self.config.world.elite_pool_size.max(1);
        let tpd = self.config.world.ticks_per_day.max(1) as f32;
        let mut species: Vec<SpeciesChampions> = self
            .champions
            .iter()
            .cloned()
            .collect();

        for (i, &is_alive) in self.animals.alive.iter().enumerate() {
            if !is_alive {
                continue;
            }
            let sp = self.animals.species_idx[i] as usize;
            let age_days = self.animals.age_ticks[i] as f32 / tpd;
            let food_eaten = self.animals.food_eaten[i];
            let generation = self.animals.generation[i];
            let score = compute_fitness(age_days, food_eaten, generation, false);

            let pool = &species[sp];
            if pool.entries.len() >= max_size
                && pool.entries.last().is_some_and(|w| score <= w.score)
            {
                continue;
            }

            let slot = self.animals.brain_slot[i];
            let weights = self.brain_pools[sp].slot_weights(slot).to_vec();
            species[sp].try_insert(
                ChampionEntry {
                    score,
                    age_days,
                    food_eaten,
                    generation,
                    divided: false,
                    weights,
                },
                max_size,
            );
        }

        ChampionsBank { species }
    }

    fn step_grid(&mut self, light: f32) {
        let total_plant_ticks = self.config.plant_total_ticks();
        let plant_poison_r = self.config.plants.poison_radius;
        let plant_poison_t = self.config.plant_poison_ticks();
        let light_factor = self.config.light_spawn_factor(light);
        let spawn_prob = self.config.plants.spawn_prob_per_tick * light_factor;
        let spawn_thresh = if spawn_prob <= 0.0 {
            0u32
        } else if spawn_prob >= 1.0 {
            u32::MAX
        } else {
            (spawn_prob as f64 * u32::MAX as f64) as u32
        };

        let w = self.grid.width;
        self.rot_cells_buf.clear();

        for idx in 0..self.grid.len() {
            if self.grid.poison_ticks[idx] > 0 {
                self.grid.poison_ticks[idx] -= 1;
            }

            let age = self.grid.plant_age[idx];
            if age > 0 {
                let next_age = age + 1;
                if next_age > total_plant_ticks {
                    self.grid.plant_age[idx] = 0;
                    if plant_poison_t > 0 {
                        self.rot_cells_buf.push(idx);
                    }
                } else {
                    self.grid.plant_age[idx] = next_age;
                }
            } else if spawn_thresh > 0
                && self.grid.animal_id[idx] == EMPTY_ANIMAL
                && self.grid.poison_ticks[idx] == 0
                && self.rng.gen::<u32>() < spawn_thresh
            {
                self.grid.plant_age[idx] = 1;
            }
        }

        // Отруєння від гнилих рослин застосовується після проходу, щоб не зменшувалось у той самий тік.
        for &idx in &self.rot_cells_buf {
            let x = (idx % w as usize) as u16;
            let y = (idx / w as usize) as u16;
            self.grid.poison_circle(x, y, plant_poison_r, plant_poison_t);
        }
    }

    fn refill_min_population(&mut self) {
        if !self.config.world.enable_refill {
            return;
        }
        let target = self.config.world.min_population;
        let num_species = self.brain_pools.len();
        let use_elite = self.config.world.elite_refill;
        let elite_prob = self.config.world.elite_clone_prob;

        while self.animals.alive_count < target {
            let sp = self.next_refill_species % num_species;
            let num_champs = self.champions[sp].entries.len();
            let ok = if use_elite && num_champs > 0 && self.rng.gen::<f32>() < elite_prob {
                let champ_idx = self.rng.gen_range(0..num_champs);
                self.spawn_from_champion(sp, champ_idx, true)
            } else {
                self.spawn_random_animal(sp)
            };
            if !ok {
                break;
            }
            self.species_counters[sp].refills += 1;
            self.next_refill_species = (sp + 1) % num_species;
        }
    }

    fn spawn_from_champion(&mut self, sp_idx: usize, champ_idx: usize, mutate: bool) -> bool {
        let cell_idx = match self
            .find_random_empty_cell(true)
            .or_else(|| self.find_random_empty_cell(false))
        {
            Some(i) => i,
            None => return false,
        };

        let w = self.grid.width as usize;
        let x = (cell_idx % w) as u16;
        let y = (cell_idx / w) as u16;
        let dir = self.rng.gen_range(0..8);
        let champ_gen = self.champions[sp_idx].entries[champ_idx].generation;
        let slot = {
            let weights = &self.champions[sp_idx].entries[champ_idx].weights;
            self.brain_pools[sp_idx].alloc_with_weights(weights)
        };
        if mutate {
            self.brain_pools[sp_idx].mutate(
                slot,
                self.config.mutation.weight_prob,
                self.config.mutation.weight_std,
                self.config.mutation.weight_clamp,
                &mut self.rng,
            );
        }
        let id = self.animals.spawn(NewAnimal {
            x,
            y,
            dir,
            satiety: self.config.animals.start_satiety,
            species_idx: sp_idx as u16,
            brain_slot: slot,
            generation: champ_gen,
        });
        self.grid.animal_id[cell_idx] = id;
        true
    }

    fn spawn_random_animal(&mut self, sp_idx: usize) -> bool {
        let cell_idx = match self
            .find_random_empty_cell(true)
            .or_else(|| self.find_random_empty_cell(false))
        {
            Some(i) => i,
            None => return false,
        };

        let w = self.grid.width as usize;
        let x = (cell_idx % w) as u16;
        let y = (cell_idx / w) as u16;
        let dir = self.rng.gen_range(0..8);
        let slot = self.brain_pools[sp_idx].alloc_random(&mut self.rng);
        let id = self.animals.spawn(NewAnimal {
            x,
            y,
            dir,
            satiety: self.config.animals.start_satiety,
            species_idx: sp_idx as u16,
            brain_slot: slot,
            generation: 0,
        });
        self.grid.animal_id[cell_idx] = id;
        true
    }

    fn find_random_empty_cell(&mut self, require_clean: bool) -> Option<usize> {
        let len = self.grid.len();
        if len == 0 {
            return None;
        }
        // Швидкі випадкові спроби, потім лінійний запасний прохід.
        for _ in 0..32 {
            let idx = self.rng.gen_range(0..len);
            let ok = if require_clean {
                self.grid.is_clean_empty(idx)
            } else {
                self.grid.is_passable(idx)
            };
            if ok {
                return Some(idx);
            }
        }
        let start = self.rng.gen_range(0..len);
        for off in 0..len {
            let idx = (start + off) % len;
            let ok = if require_clean {
                self.grid.is_clean_empty(idx)
            } else {
                self.grid.is_passable(idx)
            };
            if ok {
                return Some(idx);
            }
        }
        None
    }

    /// Пошук найближчої вільної клітинки: спершу радіус 1 (8 сусідів), потім радіус 2 (16 клітинок).
    fn find_free_neighbor_cell(&mut self, x: u16, y: u16) -> Option<(u16, u16)> {
        const R1: [(i32, i32); 8] = [
            (0, -1), (1, -1), (1, 0), (1, 1),
            (0, 1), (-1, 1), (-1, 0), (-1, -1),
        ];
        const R2: [(i32, i32); 16] = [
            (-2, -2), (-1, -2), (0, -2), (1, -2), (2, -2),
            (2, -1), (2, 0), (2, 1), (2, 2),
            (1, 2), (0, 2), (-1, 2), (-2, 2),
            (-2, 1), (-2, 0), (-2, -1),
        ];

        let start1 = self.rng.gen_range(0..R1.len());
        for off in 0..R1.len() {
            let (dx, dy) = R1[(start1 + off) % R1.len()];
            let (wx, wy) = self.grid.wrap(x as i32 + dx, y as i32 + dy);
            if self.grid.is_passable(self.grid.idx(wx, wy)) {
                return Some((wx, wy));
            }
        }

        let start2 = self.rng.gen_range(0..R2.len());
        for off in 0..R2.len() {
            let (dx, dy) = R2[(start2 + off) % R2.len()];
            let (wx, wy) = self.grid.wrap(x as i32 + dx, y as i32 + dy);
            if self.grid.is_passable(self.grid.idx(wx, wy)) {
                return Some((wx, wy));
            }
        }

        None
    }

    /// Збирає добову статистику і скидає лічильники подій за добу.
    pub fn take_day_stats(&mut self) -> DayStats {
        let num_sp = self.brain_pools.len();
        let mut alive_per_sp = vec![0u32; num_sp];
        let mut sat_sum = vec![0.0f64; num_sp];
        let mut age_sum = vec![0.0f64; num_sp];
        let mut max_gen = vec![0u32; num_sp];

        for (i, &is_alive) in self.animals.alive.iter().enumerate() {
            if !is_alive {
                continue;
            }
            let sp = self.animals.species_idx[i] as usize;
            alive_per_sp[sp] += 1;
            sat_sum[sp] += self.animals.satiety[i] as f64;
            age_sum[sp] += self.animals.age_ticks[i] as f64;
            if self.animals.generation[i] > max_gen[sp] {
                max_gen[sp] = self.animals.generation[i];
            }
        }

        let tpd = self.config.world.ticks_per_day as f64;
        let mut species_stats = Vec::with_capacity(num_sp);
        let mut births_day = 0u64;
        let mut starved_day = 0u64;
        let mut old_age_day = 0u64;
        let mut refills_day = 0u64;

        for sp in 0..num_sp {
            let c = std::mem::take(&mut self.species_counters[sp]);
            births_day += c.births;
            starved_day += c.starved;
            old_age_day += c.old_age;
            refills_day += c.refills;
            let count = alive_per_sp[sp];
            let (avg_satiety, avg_age_days) = if count > 0 {
                (
                    (sat_sum[sp] / count as f64) as f32,
                    ((age_sum[sp] / count as f64) / tpd) as f32,
                )
            } else {
                (0.0, 0.0)
            };

            species_stats.push(SpeciesDayStats {
                name: self.brain_pools[sp].name.clone(),
                alive: count,
                avg_satiety,
                avg_age_days,
                max_gen: max_gen[sp],
                births_day: c.births,
                starved_day: c.starved,
                old_age_day: c.old_age,
            });
        }

        let plants = self.grid.plant_age.iter().filter(|&&a| a > 0).count() as u32;
        let poisoned_cells = self.grid.poison_ticks.iter().filter(|&&p| p > 0).count() as u32;

        DayStats {
            day: self.current_day(),
            tick: self.tick,
            light: self.current_light(),
            alive_total: self.animals.alive_count,
            plants,
            poisoned_cells,
            births_day,
            starved_day,
            old_age_day,
            refills_day,
            species: species_stats,
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn build_inputs_with_rays(
    grid: &Grid,
    animals: &Animals,
    cfg: &SimConfig,
    idx: usize,
    vision_range: u16,
    plant_max_nutr: f32,
    max_satiety: f32,
    max_age_f: f32,
    light_norm: f32,
) -> ([f32; INPUT_SIZE], [RayHit; 3]) {
    let mut inputs = [0.0f32; INPUT_SIZE];
    let x = animals.x[idx];
    let y = animals.y[idx];
    let dir = animals.dir[idx];
    let ray_dirs = [turn_left(dir), dir, turn_right(dir)];
    let vr = vision_range as f32;

    let mut rays = [RayHit {
        ray_dir: 0,
        dist: vision_range,
        hit_x: x,
        hit_y: y,
        kind: RayHitKind::None,
        nutrition_norm: 0.0,
    }; 3];

    for (r, &ray_dir) in ray_dirs.iter().enumerate() {
        let base = r * 4;
        let (end_x, end_y) = grid.step_from(x, y, ray_dir, vision_range as i32);
        rays[r] = RayHit {
            ray_dir,
            dist: vision_range,
            hit_x: end_x,
            hit_y: end_y,
            kind: RayHitKind::None,
            nutrition_norm: 0.0,
        };

        for dist in 1..=vision_range {
            let (cx, cy) = grid.step_from(x, y, ray_dir, dist as i32);
            let cell = grid.idx(cx, cy);
            let prox = 1.0 - (dist as f32 - 1.0) / vr;

            let plant_age = grid.plant_age[cell];
            if plant_age > 0 {
                let nut_norm = (cfg.plant_nutrition(plant_age) / plant_max_nutr).clamp(0.0, 1.0);
                inputs[base] = prox;
                inputs[base + 1] = nut_norm;
                rays[r] = RayHit {
                    ray_dir,
                    dist,
                    hit_x: cx,
                    hit_y: cy,
                    kind: RayHitKind::Plant,
                    nutrition_norm: nut_norm,
                };
                break;
            }
            if grid.animal_id[cell] != EMPTY_ANIMAL {
                inputs[base + 2] = prox;
                rays[r] = RayHit {
                    ray_dir,
                    dist,
                    hit_x: cx,
                    hit_y: cy,
                    kind: RayHitKind::Animal,
                    nutrition_norm: 0.0,
                };
                break;
            }
            if grid.poison_ticks[cell] > 0 {
                // Отруєна земля блокує подальший огляд на цьому промені.
                inputs[base + 3] = prox;
                rays[r] = RayHit {
                    ray_dir,
                    dist,
                    hit_x: cx,
                    hit_y: cy,
                    kind: RayHitKind::Poison,
                    nutrition_norm: 0.0,
                };
                break;
            }
        }
    }

    inputs[12] = (animals.satiety[idx] / max_satiety).clamp(0.0, 1.0);
    inputs[13] = (animals.age_ticks[idx] as f32 / max_age_f).clamp(0.0, 1.0);
    inputs[14] = light_norm;
    inputs[15] = if SleepState::from_u8(animals.sleep_state[idx]) == SleepState::Sleeping {
        1.0
    } else {
        0.0
    };

    (inputs, rays)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn build_inputs(
    grid: &Grid,
    animals: &Animals,
    cfg: &SimConfig,
    idx: usize,
    vision_range: u16,
    plant_max_nutr: f32,
    max_satiety: f32,
    max_age_f: f32,
    light_norm: f32,
) -> [f32; INPUT_SIZE] {
    build_inputs_with_rays(
        grid,
        animals,
        cfg,
        idx,
        vision_range,
        plant_max_nutr,
        max_satiety,
        max_age_f,
        light_norm,
    )
    .0
}
