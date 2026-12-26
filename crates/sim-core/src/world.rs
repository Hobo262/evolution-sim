use serde::{Deserialize, Serialize};

pub const EMPTY_ANIMAL: u32 = u32::MAX;

/// 8 напрямків на 2D-сітці (y зростає вниз).
pub const DIR_DELTAS: [(i32, i32); 8] = [
    (0, -1),  // 0: N
    (1, -1),  // 1: NE
    (1, 0),   // 2: E
    (1, 1),   // 3: SE
    (0, 1),   // 4: S
    (-1, 1),  // 5: SW
    (-1, 0),  // 6: W
    (-1, -1), // 7: NW
];

#[inline]
pub fn turn_left(dir: u8) -> u8 {
    (dir + 7) & 7
}

#[inline]
pub fn turn_right(dir: u8) -> u8 {
    (dir + 1) & 7
}

#[inline]
pub fn strafe_left_dir(dir: u8) -> u8 {
    (dir + 6) & 7
}

#[inline]
pub fn strafe_right_dir(dir: u8) -> u8 {
    (dir + 2) & 7
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum SleepState {
    Awake = 0,
    Sleeping = 1,
    Waking = 2,
}

impl SleepState {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => SleepState::Sleeping,
            2 => SleepState::Waking,
            _ => SleepState::Awake,
        }
    }
}

/// Замкнена 2D-сітка (тор) у форматі SoA.
/// В одній клітинці може бути або тварина, або рослина; отруєння ґрунту є окремим шаром.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Grid {
    pub width: u16,
    pub height: u16,
    /// ID тварини або `EMPTY_ANIMAL`.
    pub animal_id: Vec<u32>,
    /// Вік рослини в тіках (`0` = немає рослини).
    pub plant_age: Vec<u32>,
    /// Залишок тіків отруєння ґрунту (`0` = земля чиста).
    pub poison_ticks: Vec<u32>,
}

impl Grid {
    pub fn new(width: u16, height: u16) -> Self {
        let len = width as usize * height as usize;
        Self {
            width,
            height,
            animal_id: vec![EMPTY_ANIMAL; len],
            plant_age: vec![0; len],
            poison_ticks: vec![0; len],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.animal_id.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.animal_id.is_empty()
    }

    #[inline]
    pub fn idx(&self, x: u16, y: u16) -> usize {
        y as usize * self.width as usize + x as usize
    }

    #[inline]
    pub fn wrap(&self, x: i32, y: i32) -> (u16, u16) {
        let w = self.width as i32;
        let h = self.height as i32;
        let wx = x.rem_euclid(w) as u16;
        let wy = y.rem_euclid(h) as u16;
        (wx, wy)
    }

    #[inline]
    pub fn step_from(&self, x: u16, y: u16, dir: u8, dist: i32) -> (u16, u16) {
        let (dx, dy) = DIR_DELTAS[(dir & 7) as usize];
        self.wrap(x as i32 + dx * dist, y as i32 + dy * dist)
    }

    #[inline]
    pub fn is_passable(&self, idx: usize) -> bool {
        self.animal_id[idx] == EMPTY_ANIMAL && self.plant_age[idx] == 0
    }

    #[inline]
    pub fn is_clean_empty(&self, idx: usize) -> bool {
        self.is_passable(idx) && self.poison_ticks[idx] == 0
    }

    /// Отруїти ґрунт у круговому радіусі (з урахуванням тороїдального замикання).
    /// Залишає максимум між поточним залишком і новим `duration_ticks`.
    pub fn poison_circle(&mut self, cx: u16, cy: u16, radius: u16, duration_ticks: u32) {
        if duration_ticks == 0 {
            return;
        }
        let r = radius as i32;
        let r2 = r * r;
        let cx = cx as i32;
        let cy = cy as i32;
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r2 {
                    let (wx, wy) = self.wrap(cx + dx, cy + dy);
                    let i = self.idx(wx, wy);
                    if self.poison_ticks[i] < duration_ticks {
                        self.poison_ticks[i] = duration_ticks;
                    }
                }
            }
        }
    }
}

/// SoA-сховище всіх тварин у світі.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Animals {
    pub alive: Vec<bool>,
    pub x: Vec<u16>,
    pub y: Vec<u16>,
    pub dir: Vec<u8>,
    pub satiety: Vec<f32>,
    pub age_ticks: Vec<u32>,
    pub sleep_state: Vec<u8>,
    pub wake_timer: Vec<u32>,
    pub species_idx: Vec<u16>,
    pub brain_slot: Vec<u32>,
    pub generation: Vec<u32>,
    pub food_eaten: Vec<u32>,
    pub free_list: Vec<u32>,
    pub alive_count: u32,
}

pub struct NewAnimal {
    pub x: u16,
    pub y: u16,
    pub dir: u8,
    pub satiety: f32,
    pub species_idx: u16,
    pub brain_slot: u32,
    pub generation: u32,
}

impl Animals {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            alive: Vec::with_capacity(cap),
            x: Vec::with_capacity(cap),
            y: Vec::with_capacity(cap),
            dir: Vec::with_capacity(cap),
            satiety: Vec::with_capacity(cap),
            age_ticks: Vec::with_capacity(cap),
            sleep_state: Vec::with_capacity(cap),
            wake_timer: Vec::with_capacity(cap),
            species_idx: Vec::with_capacity(cap),
            brain_slot: Vec::with_capacity(cap),
            generation: Vec::with_capacity(cap),
            food_eaten: Vec::with_capacity(cap),
            free_list: Vec::new(),
            alive_count: 0,
        }
    }

    pub fn spawn(&mut self, a: NewAnimal) -> u32 {
        self.alive_count += 1;
        if let Some(id) = self.free_list.pop() {
            let i = id as usize;
            self.alive[i] = true;
            self.x[i] = a.x;
            self.y[i] = a.y;
            self.dir[i] = a.dir;
            self.satiety[i] = a.satiety;
            self.age_ticks[i] = 0;
            self.sleep_state[i] = SleepState::Awake as u8;
            self.wake_timer[i] = 0;
            self.species_idx[i] = a.species_idx;
            self.brain_slot[i] = a.brain_slot;
            self.generation[i] = a.generation;
            self.food_eaten[i] = 0;
            id
        } else {
            let id = self.alive.len() as u32;
            self.alive.push(true);
            self.x.push(a.x);
            self.y.push(a.y);
            self.dir.push(a.dir);
            self.satiety.push(a.satiety);
            self.age_ticks.push(0);
            self.sleep_state.push(SleepState::Awake as u8);
            self.wake_timer.push(0);
            self.species_idx.push(a.species_idx);
            self.brain_slot.push(a.brain_slot);
            self.generation.push(a.generation);
            self.food_eaten.push(0);
            id
        }
    }

    pub fn kill(&mut self, id: u32) -> (u16, u32) {
        let i = id as usize;
        debug_assert!(self.alive[i]);
        self.alive[i] = false;
        self.satiety[i] = 0.0;
        self.free_list.push(id);
        self.alive_count -= 1;
        (self.species_idx[i], self.brain_slot[i])
    }

    pub fn collect_alive_ids(&self, out: &mut Vec<u32>) {
        out.clear();
        out.reserve(self.alive_count as usize);
        for (i, &is_alive) in self.alive.iter().enumerate() {
            if is_alive {
                out.push(i as u32);
            }
        }
    }
}
