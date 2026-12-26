use eframe::egui::{self, Color32, RichText};
use sim_core::config::SpeciesConfig;
use sim_core::{
    load_champions, load_checkpoint, save_champions, Action, AnimalInspection, ChampionsBank,
    RayHitKind, SimConfig, Simulation, SleepState, BRAIN_PRESETS,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::render::{draw_line_chart, draw_world, Camera, ViewOptions};
use crate::theme::species_color;
use crate::worker::{ComputeJob, StopCondition, WorkerMsg};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Compute,
    Viewer,
    Stats,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StopMode {
    ByDays,
    ByGeneration,
}

#[derive(Default)]
struct LiveHistory {
    days: Vec<f32>,
    alive_total: Vec<f32>,
    plants: Vec<f32>,
    poisoned: Vec<f32>,
    max_gen: Vec<f32>,
    births: Vec<f32>,
    starved: Vec<f32>,
    old_age: Vec<f32>,
    species_names: Vec<String>,
    species_alive: Vec<Vec<f32>>,
    species_max_gen: Vec<Vec<f32>>,
    last_row: Option<sim_core::DayStats>,
}

impl LiveHistory {
    fn clear(&mut self, names: Vec<String>) {
        let n = names.len();
        self.days.clear();
        self.alive_total.clear();
        self.plants.clear();
        self.poisoned.clear();
        self.max_gen.clear();
        self.births.clear();
        self.starved.clear();
        self.old_age.clear();
        self.species_names = names;
        self.species_alive = vec![Vec::new(); n];
        self.species_max_gen = vec![Vec::new(); n];
        self.last_row = None;
    }

    fn push(&mut self, stats: sim_core::DayStats) {
        self.days.push(stats.day as f32);
        self.alive_total.push(stats.alive_total as f32);
        self.plants.push(stats.plants as f32);
        self.poisoned.push(stats.poisoned_cells as f32);
        let mg = stats.species.iter().map(|s| s.max_gen).max().unwrap_or(0);
        self.max_gen.push(mg as f32);
        self.births.push(stats.births_day as f32);
        self.starved.push(stats.starved_day as f32);
        self.old_age.push(stats.old_age_day as f32);

        if self.species_alive.len() != stats.species.len() {
            self.species_names = stats.species.iter().map(|s| s.name.clone()).collect();
            self.species_alive = vec![Vec::new(); stats.species.len()];
            self.species_max_gen = vec![Vec::new(); stats.species.len()];
        }
        for (i, sp) in stats.species.iter().enumerate() {
            self.species_alive[i].push(sp.alive as f32);
            self.species_max_gen[i].push(sp.max_gen as f32);
        }
        self.last_row = Some(stats);
    }
}

#[derive(Default)]
struct CsvData {
    run_name: String,
    species_names: Vec<String>,
    alive_total: Vec<f32>,
    plants: Vec<f32>,
    poisoned: Vec<f32>,
    births: Vec<f32>,
    starved: Vec<f32>,
    old_age: Vec<f32>,
    species_alive: Vec<Vec<f32>>,
    species_max_gen: Vec<Vec<f32>>,
    last_summary: Vec<(String, u32, f32, f32, u32)>,
}

struct SpeciesToggle {
    preset_name: &'static str,
    enabled: bool,
    brain_cost: f32,
}

pub struct EvoApp {
    tab: Tab,
    status_msg: String,

    // Конфігурація для вкладки «Нова симуляція»
    cfg: SimConfig,
    cfg_path: String,
    run_name: String,
    stop_mode: StopMode,
    target_days: u64,
    target_gen: u32,
    safety_max_days: u64,
    species_toggles: Vec<SpeciesToggle>,

    // Збережені чемпіони (стартові мізки для нових запусків)
    seed_champions: Option<ChampionsBank>,
    seed_champions_label: String,
    champions_path: String,
    available_champion_files: Vec<PathBuf>,

    // Фонові обчислення
    job: Option<ComputeJob>,
    live_history: LiveHistory,
    last_tps: f64,
    last_elapsed: f64,
    last_finished_dir: Option<PathBuf>,

    // Список доступних запусків у runs/
    available_runs: Vec<PathBuf>,

    // Вкладка «Візуалізація»
    viewer_run_idx: usize,
    viewer_checkpoints: Vec<PathBuf>,
    viewer_ckpt_idx: usize,
    viewer_sim: Option<Simulation>,
    playing: bool,
    ticks_per_frame: usize,
    camera: Camera,
    reset_camera_requested: bool,
    view_opts: ViewOptions,
    selected_animal_id: Option<u32>,

    // Вкладка «Статистика»
    stats_run_idx: usize,
    csv_data: Option<CsvData>,
    stats_champions: Option<ChampionsBank>,
}

impl EvoApp {
    pub fn new() -> Self {
        let cfg = SimConfig::from_file("config.toml").unwrap_or_else(|_| default_fallback_config());
        let target_days = cfg.simulation.total_days;

        let mut species_toggles = Vec::with_capacity(BRAIN_PRESETS.len());
        for preset in BRAIN_PRESETS {
            if let Some(found) = cfg.species.iter().find(|s| s.preset == preset.name) {
                species_toggles.push(SpeciesToggle {
                    preset_name: preset.name,
                    enabled: true,
                    brain_cost: found.brain_cost_per_tick,
                });
            } else {
                let default_cost = (preset.arch.weight_count() as f32 / 10_000.0).max(0.01);
                species_toggles.push(SpeciesToggle {
                    preset_name: preset.name,
                    enabled: false,
                    brain_cost: (default_cost * 100.0).round() / 100.0,
                });
            }
        }

        let mut app = Self {
            tab: Tab::Compute,
            status_msg: "Готово до запуску.".to_string(),
            cfg,
            cfg_path: "config.toml".to_string(),
            run_name: String::new(),
            stop_mode: StopMode::ByDays,
            target_days,
            target_gen: 10,
            safety_max_days: 5000,
            species_toggles,
            seed_champions: None,
            seed_champions_label: String::new(),
            champions_path: "champions.bin.gz".to_string(),
            available_champion_files: Vec::new(),
            job: None,
            live_history: LiveHistory::default(),
            last_tps: 0.0,
            last_elapsed: 0.0,
            last_finished_dir: None,
            available_runs: Vec::new(),
            viewer_run_idx: 0,
            viewer_checkpoints: Vec::new(),
            viewer_ckpt_idx: 0,
            viewer_sim: None,
            playing: false,
            ticks_per_frame: 1,
            camera: Camera::default(),
            reset_camera_requested: true,
            view_opts: ViewOptions::default(),
            selected_animal_id: None,
            stats_run_idx: 0,
            csv_data: None,
            stats_champions: None,
        };

        app.refresh_runs();
        app
    }

    fn sync_species_to_cfg(&mut self) {
        self.cfg.species = self
            .species_toggles
            .iter()
            .filter(|t| t.enabled)
            .map(|t| SpeciesConfig {
                preset: t.preset_name.to_string(),
                brain_cost_per_tick: t.brain_cost.max(0.0),
            })
            .collect();
    }

    fn sync_toggles_from_cfg(&mut self) {
        for toggle in &mut self.species_toggles {
            if let Some(found) = self.cfg.species.iter().find(|s| s.preset == toggle.preset_name) {
                toggle.enabled = true;
                toggle.brain_cost = found.brain_cost_per_tick;
            } else {
                toggle.enabled = false;
            }
        }
        self.target_days = self.cfg.simulation.total_days;
    }

    fn refresh_runs(&mut self) {
        self.available_runs.clear();
        self.available_champion_files.clear();
        let root_champ = PathBuf::from("champions.bin.gz");
        if root_champ.exists() {
            self.available_champion_files.push(root_champ);
        }
        if let Ok(entries) = fs::read_dir("runs") {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    let champ = p.join("champions.bin.gz");
                    if champ.exists() {
                        self.available_champion_files.push(champ);
                    }
                    self.available_runs.push(p);
                }
            }
        }
        self.available_runs.sort();
        self.available_runs.reverse(); // найновіші зверху
        self.available_champion_files.sort();
        self.available_champion_files.reverse();

        if !self.available_runs.is_empty() {
            self.viewer_run_idx = self.viewer_run_idx.min(self.available_runs.len() - 1);
            self.stats_run_idx = self.stats_run_idx.min(self.available_runs.len() - 1);
            self.load_run_checkpoints(self.available_runs[self.viewer_run_idx].clone());
        }
    }

    fn load_run_checkpoints(&mut self, run_dir: PathBuf) {
        self.viewer_checkpoints.clear();
        let ckpt_dir = run_dir.join("checkpoints");
        if let Ok(entries) = fs::read_dir(ckpt_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) == Some("gz") {
                    self.viewer_checkpoints.push(p);
                }
            }
        }
        self.viewer_checkpoints.sort();
        if self.viewer_ckpt_idx >= self.viewer_checkpoints.len() {
            self.viewer_ckpt_idx = 0;
        }
    }

    fn open_selected_checkpoint(&mut self) {
        if let Some(path) = self.viewer_checkpoints.get(self.viewer_ckpt_idx) {
            match load_checkpoint(path) {
                Ok(sim) => {
                    self.camera = Camera::default();
                    self.selected_animal_id = None;
                    self.playing = false;
                    self.status_msg = format!(
                        "Відкрито {} (доба {}, тік {}, живих {})",
                        path.file_name().unwrap_or_default().to_string_lossy(),
                        sim.current_day(),
                        sim.tick,
                        sim.animals.alive_count
                    );
                    self.viewer_sim = Some(sim);
                }
                Err(err) => {
                    self.status_msg = format!("Помилка відкриття чекпоінту: {err}");
                }
            }
        }
    }

    fn open_run_in_viewer(&mut self, dir: PathBuf) {
        self.refresh_runs();
        if let Some(idx) = self.available_runs.iter().position(|p| p == &dir) {
            self.viewer_run_idx = idx;
            self.load_run_checkpoints(dir);
            if !self.viewer_checkpoints.is_empty() {
                self.viewer_ckpt_idx = self.viewer_checkpoints.len() - 1;
                self.open_selected_checkpoint();
            }
        }
        self.tab = Tab::Viewer;
    }

    fn load_csv_for_selected_run(&mut self) {
        if let Some(dir) = self.available_runs.get(self.stats_run_idx) {
            let path = dir.join("stats.csv");
            match parse_stats_csv(&path, dir) {
                Ok(data) => {
                    self.csv_data = Some(data);
                    let champ_path = dir.join("champions.bin.gz");
                    self.stats_champions = if champ_path.exists() {
                        load_champions(&champ_path).ok()
                    } else {
                        None
                    };
                    self.status_msg = format!("Завантажено статистику: {}", path.display());
                }
                Err(err) => {
                    self.status_msg = format!("Не вдалося прочитати stats.csv: {err}");
                }
            }
        }
    }

    fn poll_worker(&mut self) {
        let mut finished = false;
        let mut open_after = None;
        if let Some(job) = &self.job {
            while let Ok(msg) = job.rx.try_recv() {
                match msg {
                    WorkerMsg::DayUpdate {
                        stats,
                        tps,
                        elapsed_secs,
                    } => {
                        self.last_tps = tps;
                        self.last_elapsed = elapsed_secs;
                        self.live_history.push(stats);
                    }
                    WorkerMsg::Finished {
                        out_dir,
                        day,
                        tick,
                        max_gen,
                        elapsed_secs,
                        reason,
                    } => {
                        self.last_elapsed = elapsed_secs;
                        self.status_msg = format!(
                            "{reason}. Доба {day} (тік {tick}), макс. g{max_gen}, час {elapsed_secs:.2} с."
                        );
                        open_after = Some(out_dir);
                        finished = true;
                    }
                    WorkerMsg::Error(err) => {
                        self.status_msg = format!("Помилка обчислення: {err}");
                        finished = true;
                    }
                }
            }
        }
        if finished {
            self.job = None;
            if let Some(dir) = open_after {
                self.last_finished_dir = Some(dir);
            }
            self.refresh_runs();
        }
    }
}

impl eframe::App for EvoApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_worker();

        if self.job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
        }

        if self.tab == Tab::Viewer && self.playing {
            if let Some(sim) = &mut self.viewer_sim {
                for _ in 0..self.ticks_per_frame {
                    sim.step();
                }
            }
            ctx.request_repaint();
        }

        // Верхня панель навігації
        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Симулятор еволюції");
                ui.separator();
                ui.selectable_value(&mut self.tab, Tab::Compute, "Обчислення / Налаштування");
                ui.selectable_value(&mut self.tab, Tab::Viewer, "Візуалізація / Перегляд");
                ui.selectable_value(&mut self.tab, Tab::Stats, "Статистика / Графіки");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.job.is_some() {
                        ui.label(
                            RichText::new("● Триває обчислення")
                                .color(Color32::from_rgb(102, 255, 130))
                                .strong(),
                        );
                    } else {
                        ui.label(RichText::new("CPU / SoA / Elman RNN").weak());
                    }
                });
            });
        });

        // Нижній рядок статусу
        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&self.status_msg).small());
            });
        });

        match self.tab {
            Tab::Compute => self.ui_compute(ctx),
            Tab::Viewer => self.ui_viewer(ctx),
            Tab::Stats => self.ui_stats(ctx),
        }
    }
}

impl EvoApp {
    fn ui_compute(&mut self, ctx: &egui::Context) {
        let is_running = self.job.is_some();

        egui::SidePanel::left("compute_params")
            .resizable(true)
            .default_width(400.0)
            .min_width(320.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_enabled_ui(!is_running, |ui| {
                        ui.heading("Параметри симуляції");

                        // 1. Умова зупинки (час або покоління)
                        egui::CollapsingHeader::new("Тривалість і збереження")
                            .default_open(true)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Назва папки:");
                                    ui.text_edit_singleline(&mut self.run_name)
                                        .on_hover_text("Залиш порожнім для авто-назви run_<timestamp>");
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Seed:");
                                    ui.add(egui::DragValue::new(&mut self.cfg.simulation.seed));
                                });
                                ui.separator();
                                ui.label(RichText::new("Коли зупиняти:").strong());
                                ui.horizontal(|ui| {
                                    ui.radio_value(
                                        &mut self.stop_mode,
                                        StopMode::ByDays,
                                        "За часом (доби)",
                                    );
                                    ui.radio_value(
                                        &mut self.stop_mode,
                                        StopMode::ByGeneration,
                                        "За поколінням",
                                    );
                                });
                                match self.stop_mode {
                                    StopMode::ByDays => {
                                        ui.horizontal(|ui| {
                                            ui.label("Скільки діб:");
                                            ui.add(
                                                egui::DragValue::new(&mut self.target_days)
                                                    .range(1..=1_000_000),
                                            );
                                            let total_ticks = self.target_days
                                                * self.cfg.world.ticks_per_day as u64;
                                            ui.label(
                                                RichText::new(format!("({total_ticks} тіків)"))
                                                    .weak(),
                                            );
                                        });
                                    }
                                    StopMode::ByGeneration => {
                                        ui.horizontal(|ui| {
                                            ui.label("Цільове покоління (g):");
                                            ui.add(
                                                egui::DragValue::new(&mut self.target_gen)
                                                    .range(1..=100_000),
                                            );
                                        });
                                        ui.horizontal(|ui| {
                                            ui.label("Макс. діб (запобіжник, 0=без ліміту):");
                                            ui.add(
                                                egui::DragValue::new(&mut self.safety_max_days)
                                                    .range(0..=1_000_000),
                                            );
                                        });
                                    }
                                }
                                ui.horizontal(|ui| {
                                    ui.label("Чекпоінт кожні (діб):");
                                    ui.add(
                                        egui::DragValue::new(
                                            &mut self.cfg.simulation.checkpoint_every_days,
                                        )
                                        .range(1..=10_000),
                                    );
                                });
                            });

                        // 2. Світ і освітленість
                        egui::CollapsingHeader::new("Світ і освітленість")
                            .default_open(true)
                            .show(ui, |ui| {
                                egui::Grid::new("world_grid")
                                    .num_columns(2)
                                    .spacing([12.0, 4.0])
                                    .show(ui, |ui| {
                                        ui.label("Ширина (клітинок):");
                                        ui.add(egui::DragValue::new(&mut self.cfg.world.width).range(8..=2048));
                                        ui.end_row();
                                        ui.label("Висота (клітинок):");
                                        ui.add(egui::DragValue::new(&mut self.cfg.world.height).range(8..=2048));
                                        ui.end_row();
                                        ui.label("Тіків на добу:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.world.ticks_per_day).range(4..=10_000));
                                        ui.end_row();
                                        ui.label("Стартові тварини:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.world.initial_animals).range(0..=100_000));
                                        ui.end_row();
                                        ui.label("Мін. популяція:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.world.min_population).range(0..=100_000));
                                        ui.end_row();
                                        ui.label("Стартові рослини:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.world.initial_plants).range(0..=500_000));
                                        ui.end_row();
                                        ui.label("Світло вдень (мін..макс):");
                                        ui.horizontal(|ui| {
                                            ui.add(egui::DragValue::new(&mut self.cfg.world.day_light_min).speed(0.1).range(0.0..=50.0));
                                            ui.add(egui::DragValue::new(&mut self.cfg.world.day_light_max).speed(0.1).range(1.0..=50.0));
                                        });
                                        ui.end_row();
                                        ui.label("Світло вночі (мін..макс):");
                                        ui.horizontal(|ui| {
                                            ui.add(egui::DragValue::new(&mut self.cfg.world.night_light_min).speed(0.1).range(0.0..=50.0));
                                            ui.add(egui::DragValue::new(&mut self.cfg.world.night_light_max).speed(0.1).range(0.0..=50.0));
                                        });
                                        ui.end_row();
                                    });
                                ui.separator();
                                ui.checkbox(
                                    &mut self.cfg.world.enable_refill,
                                    "Увімкнути поповнення популяції",
                                );
                                if self.cfg.world.enable_refill {
                                    ui.indent("refill_opts", |ui| {
                                        ui.checkbox(
                                            &mut self.cfg.world.elite_refill,
                                            "Елітне поповнення (клонувати найкращих)",
                                        );
                                        if self.cfg.world.elite_refill {
                                            ui.horizontal(|ui| {
                                                ui.label("Архів еліти/вид:");
                                                ui.add(
                                                    egui::DragValue::new(
                                                        &mut self.cfg.world.elite_pool_size,
                                                    )
                                                    .range(1..=50),
                                                );
                                            });
                                            ui.horizontal(|ui| {
                                                ui.label("Шанс еліти:");
                                                ui.add(
                                                    egui::Slider::new(
                                                        &mut self.cfg.world.elite_clone_prob,
                                                        0.0..=1.0,
                                                    )
                                                    .fixed_decimals(2),
                                                );
                                            });
                                        }
                                    });
                                }
                            });

                        // 3. Рослини і отруєння
                        egui::CollapsingHeader::new("Рослини і отруєння ґрунту")
                            .default_open(false)
                            .show(ui, |ui| {
                                egui::Grid::new("plants_grid")
                                    .num_columns(2)
                                    .spacing([12.0, 4.0])
                                    .show(ui, |ui| {
                                        ui.label("Імовірність росту / тік:");
                                        ui.add(
                                            egui::DragValue::new(&mut self.cfg.plants.spawn_prob_per_tick)
                                                .speed(0.0001)
                                                .fixed_decimals(5)
                                                .range(0.0..=1.0),
                                        );
                                        ui.end_row();
                                        ui.label("Днів росту поживності:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.plants.grow_days).range(1..=100));
                                        ui.end_row();
                                        ui.label("Днів спаду поживності:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.plants.decay_days).range(1..=100));
                                        ui.end_row();
                                        ui.label("Поживність мін..макс:");
                                        ui.horizontal(|ui| {
                                            ui.add(egui::DragValue::new(&mut self.cfg.plants.min_nutrition).speed(0.5).range(0.0..=500.0));
                                            ui.add(egui::DragValue::new(&mut self.cfg.plants.max_nutrition).speed(0.5).range(0.0..=500.0));
                                        });
                                        ui.end_row();
                                        ui.label("Радіус отруєння рослини:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.plants.poison_radius).range(0..=16));
                                        ui.end_row();
                                        ui.label("Час отруєння (діб):");
                                        ui.add(egui::DragValue::new(&mut self.cfg.plants.poison_days).speed(0.1).range(0.0..=50.0));
                                        ui.end_row();
                                    });
                            });

                        // 4. Тварини, сон і мутації
                        egui::CollapsingHeader::new("Тварини, сон і мутації")
                            .default_open(false)
                            .show(ui, |ui| {
                                egui::Grid::new("animals_grid")
                                    .num_columns(2)
                                    .spacing([12.0, 4.0])
                                    .show(ui, |ui| {
                                        ui.label("Радіус огляду (промені):");
                                        ui.add(egui::DragValue::new(&mut self.cfg.animals.vision_range).range(1..=20));
                                        ui.end_row();
                                        ui.label("Макс. вік (діб):");
                                        ui.add(egui::DragValue::new(&mut self.cfg.animals.max_age_days).range(1..=500));
                                        ui.end_row();
                                        ui.label("Мін. вік ділення (діб):");
                                        ui.add(egui::DragValue::new(&mut self.cfg.animals.reproduce_min_age_days).range(0..=500));
                                        ui.end_row();
                                        ui.label("Макс. ситість:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.animals.max_satiety).speed(1.0).range(1.0..=1000.0));
                                        ui.end_row();
                                        ui.label("Стартова ситість:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.animals.start_satiety).speed(1.0).range(1.0..=1000.0));
                                        ui.end_row();
                                        ui.label("Базові витрати / тік:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.animals.base_satiety_cost).speed(0.005).fixed_decimals(3).range(0.0..=10.0));
                                        ui.end_row();
                                        ui.label("Вартість кроку:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.animals.move_satiety_cost).speed(0.005).fixed_decimals(3).range(0.0..=10.0));
                                        ui.end_row();
                                        ui.label("Вартість повороту:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.animals.turn_satiety_cost).speed(0.005).fixed_decimals(3).range(0.0..=10.0));
                                        ui.end_row();
                                        ui.label("Економія сну (дільник):");
                                        ui.add(egui::DragValue::new(&mut self.cfg.animals.sleep_cost_divisor).speed(0.1).range(0.5..=20.0));
                                        ui.end_row();
                                        ui.label("Тіки пробудження:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.animals.wake_ticks).range(0..=200));
                                        ui.end_row();
                                        ui.label("Штраф на отруті / тік:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.animals.poison_satiety_loss).speed(0.05).range(0.0..=20.0));
                                        ui.end_row();
                                        ui.label("Радіус отрути після смерті:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.animals.death_poison_radius).range(0..=16));
                                        ui.end_row();
                                        ui.label("Час отрути смерті (діб):");
                                        ui.add(egui::DragValue::new(&mut self.cfg.animals.death_poison_days).speed(0.1).range(0.0..=50.0));
                                        ui.end_row();
                                        ui.label("Ймовірність мутації ваги:");
                                        ui.add(egui::DragValue::new(&mut self.cfg.mutation.weight_prob).speed(0.01).range(0.0..=1.0));
                                        ui.end_row();
                                        ui.label("Сила мутації (std):");
                                        ui.add(egui::DragValue::new(&mut self.cfg.mutation.weight_std).speed(0.01).range(0.0..=2.0));
                                        ui.end_row();
                                        ui.label("Межа ваги (±clamp):");
                                        ui.add(egui::DragValue::new(&mut self.cfg.mutation.weight_clamp).speed(0.1).range(0.5..=20.0));
                                        ui.end_row();
                                    });
                            });

                        // 5. Види (розміри мозку + індивідуальний штраф)
                        egui::CollapsingHeader::new("Види та штраф за мозок")
                            .default_open(true)
                            .show(ui, |ui| {
                                egui::Grid::new("species_grid")
                                    .num_columns(4)
                                    .spacing([8.0, 3.0])
                                    .show(ui, |ui| {
                                        ui.label(RichText::new("Вкл.").strong());
                                        ui.label(RichText::new("Вид").strong());
                                        ui.label(RichText::new("Зв'язків").strong());
                                        ui.label(RichText::new("Штраф/тік").strong());
                                        ui.end_row();

                                        for (i, t) in self.species_toggles.iter_mut().enumerate() {
                                            let preset = &BRAIN_PRESETS[i];
                                            let col = species_color(t.preset_name, i);
                                            ui.checkbox(&mut t.enabled, "");
                                            ui.label(RichText::new(t.preset_name).color(col));
                                            ui.label(format!("{}", preset.arch.weight_count()));
                                            ui.add(
                                                egui::DragValue::new(&mut t.brain_cost)
                                                    .speed(0.005)
                                                    .fixed_decimals(3)
                                                    .range(0.0..=5.0),
                                            );
                                            ui.end_row();
                                        }
                                    });
                            });

                        // 6. Чемпіони (стартові мізки для нового запуску)
                        egui::CollapsingHeader::new("Чемпіони (стартові мізки)")
                            .default_open(false)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Шлях:");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.champions_path)
                                            .desired_width(170.0),
                                    );
                                    if ui.button("Завантажити").clicked() {
                                        let p = PathBuf::from(self.champions_path.trim());
                                        match load_champions(&p) {
                                            Ok(bank) => {
                                                self.seed_champions_label = p.display().to_string();
                                                self.seed_champions = Some(bank);
                                                self.status_msg = format!(
                                                    "Завантажено чемпіонів: {}",
                                                    p.display()
                                                );
                                            }
                                            Err(e) => {
                                                self.status_msg =
                                                    format!("Помилка читання чемпіонів: {e}");
                                            }
                                        }
                                    }
                                });

                                if !self.available_champion_files.is_empty() {
                                    let mut picked: Option<PathBuf> = None;
                                    ui.horizontal(|ui| {
                                        ui.label("Зі збережених:");
                                        egui::ComboBox::from_id_salt("pick_champion_file")
                                            .selected_text("Вибрати файл...")
                                            .show_ui(ui, |ui| {
                                                for p in &self.available_champion_files {
                                                    let label = p.display().to_string();
                                                    if ui.selectable_label(false, &label).clicked() {
                                                        picked = Some(p.clone());
                                                    }
                                                }
                                            });
                                    });
                                    if let Some(p) = picked {
                                        match load_champions(&p) {
                                            Ok(bank) => {
                                                self.champions_path = p.display().to_string();
                                                self.seed_champions_label = p.display().to_string();
                                                self.seed_champions = Some(bank);
                                                self.status_msg = format!(
                                                    "Завантажено чемпіонів: {}",
                                                    p.display()
                                                );
                                            }
                                            Err(e) => {
                                                self.status_msg =
                                                    format!("Помилка читання чемпіонів: {e}");
                                            }
                                        }
                                    }
                                }

                                if let Some(bank) = &self.seed_champions {
                                    ui.label(
                                        RichText::new(format!(
                                            "Активно: {}",
                                            self.seed_champions_label
                                        ))
                                        .color(Color32::from_rgb(102, 255, 130))
                                        .small(),
                                    );
                                    for sp in &bank.species {
                                        if let Some(best) = sp.best() {
                                            ui.label(
                                                RichText::new(format!(
                                                    "  {} ({} шт): score={:.1}, їжі={}, g{}",
                                                    sp.preset_name,
                                                    sp.entries.len(),
                                                    best.score,
                                                    best.food_eaten,
                                                    best.generation
                                                ))
                                                .small(),
                                            );
                                        }
                                    }
                                    if ui.button("Очистити (випадковий старт)").clicked() {
                                        self.seed_champions = None;
                                        self.seed_champions_label.clear();
                                        self.status_msg =
                                            "Стартові чемпіони очищено.".to_string();
                                    }
                                } else {
                                    ui.label(
                                        RichText::new("Не вибрано — старт із випадковими мізками.")
                                            .weak()
                                            .small(),
                                    );
                                }
                            });

                        // Робота з config.toml
                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.label("Файл:");
                            ui.add(
                                egui::TextEdit::singleline(&mut self.cfg_path)
                                    .desired_width(140.0),
                            );
                            if ui.button("Завантажити").clicked() {
                                match SimConfig::from_file(&self.cfg_path) {
                                    Ok(c) => {
                                        self.cfg = c;
                                        self.sync_toggles_from_cfg();
                                        self.status_msg =
                                            format!("Завантажено {}", self.cfg_path);
                                    }
                                    Err(e) => {
                                        self.status_msg = format!("Помилка читання: {e}");
                                    }
                                }
                            }
                            if ui.button("Зберегти").clicked() {
                                self.sync_species_to_cfg();
                                match toml::to_string_pretty(&self.cfg) {
                                    Ok(txt) => match fs::write(&self.cfg_path, txt) {
                                        Ok(()) => {
                                            self.status_msg =
                                                format!("Збережено у {}", self.cfg_path);
                                        }
                                        Err(e) => {
                                            self.status_msg = format!("Помилка запису: {e}");
                                        }
                                    },
                                    Err(e) => {
                                        self.status_msg = format!("Помилка серіалізації: {e}");
                                    }
                                }
                            }
                        });
                    });

                    ui.separator();
                    ui.horizontal(|ui| {
                        if !is_running {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("▶ Запустити обчислення").strong(),
                                    )
                                    .min_size(egui::vec2(180.0, 32.0)),
                                )
                                .clicked()
                            {
                                self.start_compute();
                            }
                        } else if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("⏹ Зупинити")
                                        .strong()
                                        .color(Color32::from_rgb(255, 110, 110)),
                                )
                                .min_size(egui::vec2(140.0, 32.0)),
                            )
                            .clicked()
                        {
                            if let Some(job) = &self.job {
                                job.request_stop();
                                self.status_msg = "Зупинка після поточного тіку...".to_string();
                            }
                        }

                        if !is_running {
                            if let Some(dir) = self.last_finished_dir.clone() {
                                if ui.button("👁 Переглянути результат").clicked() {
                                    self.open_run_in_viewer(dir);
                                }
                            }
                        }
                    });
                });
            });

        // Права панель: живий прогрес і графіки
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.heading("Хід обчислень");

                if let Some(last) = &self.live_history.last_row {
                    let cur_max_gen = last.species.iter().map(|s| s.max_gen).max().unwrap_or(0);
                    let progress = match self.stop_mode {
                        StopMode::ByDays => {
                            (last.day as f32 / self.target_days.max(1) as f32).clamp(0.0, 1.0)
                        }
                        StopMode::ByGeneration { .. } => {
                            (cur_max_gen as f32 / self.target_gen.max(1) as f32).clamp(0.0, 1.0)
                        }
                    };
                    let label = match self.stop_mode {
                        StopMode::ByDays => {
                            format!("Доба {} / {} ({:.0}%)", last.day, self.target_days, progress * 100.0)
                        }
                        StopMode::ByGeneration => {
                            format!(
                                "Покоління g{} / g{} (доба {})",
                                cur_max_gen, self.target_gen, last.day
                            )
                        }
                    };
                    ui.add(egui::ProgressBar::new(progress).text(label).animate(is_running));
                    ui.add_space(6.0);

                    ui.horizontal_wrapped(|ui| {
                        ui.label(format!("Швидкість: {:.0} тік/с", self.last_tps));
                        ui.separator();
                        ui.label(format!("Час: {:.1} с", self.last_elapsed));
                        ui.separator();
                        ui.label(format!("Живих: {}", last.alive_total));
                        ui.separator();
                        ui.label(format!("Макс. покоління: g{cur_max_gen}"));
                        ui.separator();
                        ui.label(format!("Рослин: {}", last.plants));
                        ui.separator();
                        ui.label(format!("Отруєно: {}", last.poisoned_cells));
                        ui.separator();
                        ui.label(format!(
                            "За добу: +{} нар / {} гол / {} стар / {} поп",
                            last.births_day, last.starved_day, last.old_age_day, last.refills_day
                        ));
                    });
                } else {
                    ui.label(
                        RichText::new(
                            "Налаштуй параметри ліворуч, вибери умову зупинки (по часу чи по поколінню) і натисни «Запустити обчислення».",
                        )
                        .weak(),
                    );
                }

                ui.add_space(8.0);
                let mut sp_series: Vec<(&str, Color32, &[f32])> = self
                    .live_history
                    .species_names
                    .iter()
                    .enumerate()
                    .map(|(i, name)| {
                        (
                            name.as_str(),
                            species_color(name, i),
                            self.live_history.species_alive[i].as_slice(),
                        )
                    })
                    .collect();
                if sp_series.is_empty() {
                    sp_series.push((
                        "Усього",
                        Color32::WHITE,
                        self.live_history.alive_total.as_slice(),
                    ));
                }
                draw_line_chart(ui, "Популяція по видах", 170.0, &sp_series);

                ui.add_space(6.0);
                draw_line_chart(
                    ui,
                    "Максимальне покоління (усі види)",
                    130.0,
                    &[(
                        "Макс. покоління",
                        Color32::from_rgb(255, 213, 79),
                        self.live_history.max_gen.as_slice(),
                    )],
                );

                ui.add_space(6.0);
                draw_line_chart(
                    ui,
                    "Рослини та отруєні клітинки",
                    130.0,
                    &[
                        (
                            "Рослини",
                            Color32::from_rgb(102, 220, 120),
                            self.live_history.plants.as_slice(),
                        ),
                        (
                            "Отруєно",
                            Color32::from_rgb(195, 95, 235),
                            self.live_history.poisoned.as_slice(),
                        ),
                    ],
                );
            });
        });
    }

    fn start_compute(&mut self) {
        self.sync_species_to_cfg();
        self.cfg.simulation.total_days = self.target_days;
        if let Err(err) = self.cfg.validate() {
            self.status_msg = format!("Перевір параметри: {err}");
            return;
        }

        let dir_name = if self.run_name.trim().is_empty() {
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            format!("run_{ts}")
        } else {
            self.run_name.trim().to_string()
        };
        let out_dir = PathBuf::from("runs").join(dir_name);

        let stop_cond = match self.stop_mode {
            StopMode::ByDays => StopCondition::ByDays(self.target_days.max(1)),
            StopMode::ByGeneration => StopCondition::ByGeneration {
                target_gen: self.target_gen.max(1),
                max_days_safety: self.safety_max_days,
            },
        };

        let names: Vec<String> = self.cfg.species.iter().map(|s| s.preset.clone()).collect();
        self.live_history.clear(names);
        self.last_tps = 0.0;
        self.last_elapsed = 0.0;
        self.last_finished_dir = None;
        self.status_msg = format!("Запущено обчислення у {}...", out_dir.display());
        self.job = Some(ComputeJob::spawn(
            self.cfg.clone(),
            out_dir,
            stop_cond,
            self.seed_champions.clone(),
        ));
    }

    fn ui_viewer(&mut self, ctx: &egui::Context) {
        // Верхня панель вибору прогону і чекпоінту
        egui::TopBottomPanel::top("viewer_controls").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui.button("↻").on_hover_text("Оновити список runs/").clicked() {
                    self.refresh_runs();
                }

                ui.label("Прогін:");
                let selected_label = self
                    .available_runs
                    .get(self.viewer_run_idx)
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| "(немає)".to_string());

                let mut run_changed = false;
                egui::ComboBox::from_id_salt("viewer_run_combo")
                    .selected_text(selected_label)
                    .show_ui(ui, |ui| {
                        for (i, p) in self.available_runs.iter().enumerate() {
                            let label = p
                                .file_name()
                                .map(|n| n.to_string_lossy().to_string())
                                .unwrap_or_default();
                            if ui.selectable_value(&mut self.viewer_run_idx, i, label).changed() {
                                run_changed = true;
                            }
                        }
                    });
                if run_changed {
                    if let Some(dir) = self.available_runs.get(self.viewer_run_idx).cloned() {
                        self.viewer_ckpt_idx = 0;
                        self.load_run_checkpoints(dir);
                        self.open_selected_checkpoint();
                    }
                }

                if !self.viewer_checkpoints.is_empty() {
                    ui.separator();
                    let max_idx = self.viewer_checkpoints.len() - 1;
                    if ui.button("◀").clicked() && self.viewer_ckpt_idx > 0 {
                        self.viewer_ckpt_idx -= 1;
                        self.open_selected_checkpoint();
                    }
                    let mut idx = self.viewer_ckpt_idx;
                    if ui
                        .add(egui::Slider::new(&mut idx, 0..=max_idx).show_value(false))
                        .changed()
                    {
                        self.viewer_ckpt_idx = idx;
                    }
                    if ui.button("▶").clicked() && self.viewer_ckpt_idx < max_idx {
                        self.viewer_ckpt_idx += 1;
                        self.open_selected_checkpoint();
                    }
                    let ckpt_name = self.viewer_checkpoints[self.viewer_ckpt_idx]
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_string();
                    ui.label(ckpt_name);
                    if ui.button("Завантажити").clicked() {
                        self.open_selected_checkpoint();
                    }
                }
            });

            if self.viewer_sim.is_some() {
                ui.horizontal_wrapped(|ui| {
                    let play_label = if self.playing { "⏸ Пауза" } else { "▶ Плей" };
                    if ui.button(play_label).clicked() {
                        self.playing = !self.playing;
                    }
                    if ui.button("+1 тік").clicked() {
                        self.playing = false;
                        if let Some(sim) = &mut self.viewer_sim {
                            sim.step();
                        }
                    }
                    ui.label("Тіків/кадр:");
                    for &spd in &[1usize, 2, 5, 10, 25, 50, 100] {
                        ui.selectable_value(&mut self.ticks_per_frame, spd, format!("{spd}×"));
                    }
                    ui.separator();
                    ui.checkbox(&mut self.view_opts.show_plants, "Рослини");
                    ui.checkbox(&mut self.view_opts.show_poison, "Отрута");
                    ui.checkbox(&mut self.view_opts.show_rays, "Промені");
                    ui.checkbox(&mut self.view_opts.show_directions, "Напрям");
                    ui.checkbox(&mut self.view_opts.show_grid, "Сітка");
                    if ui.button("Скинути камеру").clicked() {
                        self.reset_camera_requested = true;
                    }
                });
            }
        });

        // Права панель інспектора
        let mut need_refresh_runs = false;
        egui::SidePanel::right("viewer_inspector")
            .resizable(true)
            .default_width(290.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let Some(sim) = &self.viewer_sim else {
                        ui.label(
                            RichText::new("Вибери прогін і натисни «Завантажити».")
                                .weak(),
                        );
                        return;
                    };

                    ui.heading("Стан світу");
                    ui.label(format!(
                        "Доба: {}  |  Тік: {}",
                        sim.current_day(),
                        sim.tick
                    ));
                    ui.label(format!("Освітленість: {:.2}", sim.current_light()));
                    ui.label(format!("Живих тварин: {}", sim.animals.alive_count));
                    ui.label(format!("Макс. покоління: g{}", sim.max_generation()));
                    if ui.button("💾 Зберегти найкращих").clicked() {
                        let out_path = self
                            .available_runs
                            .get(self.viewer_run_idx)
                            .map(|d| d.join("champions.bin.gz"))
                            .unwrap_or_else(|| PathBuf::from("champions.bin.gz"));
                        let bank = sim.export_champions();
                        match save_champions(&bank, &out_path) {
                            Ok(()) => {
                                self.status_msg = format!(
                                    "Збережено чемпіонів у {}",
                                    out_path.display()
                                );
                                need_refresh_runs = true;
                            }
                            Err(e) => {
                                self.status_msg =
                                    format!("Помилка збереження чемпіонів: {e}");
                            }
                        }
                    }

                    ui.separator();
                    ui.label(RichText::new("Види:").strong());
                    let counts = sim.alive_per_species();
                    for (i, pool) in sim.brain_pools.iter().enumerate() {
                        let col = species_color(&pool.name, i);
                        ui.horizontal(|ui| {
                            let (dot, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                            ui.painter().circle_filled(dot.center(), 4.5, col);
                            ui.label(format!("{}: {}", pool.name, counts[i]));
                        });
                    }

                    ui.separator();
                    ui.heading("Інспектор тварини");
                    if let Some(id) = self.selected_animal_id {
                        if let Some(insp) = sim.inspect_animal(id) {
                            self.draw_inspection(ui, &insp, sim.config.animals.max_satiety);
                        } else {
                            ui.label(RichText::new(format!("Тварина #{id} померла.")).color(Color32::from_rgb(255, 130, 130)));
                        }
                    } else {
                        ui.label(
                            RichText::new("Клікни по тварині на карті, щоб побачити її промені зору, стан і входи мозку.")
                                .weak(),
                        );
                    }
                });
            });

        if need_refresh_runs {
            self.refresh_runs();
        }

        // Полотно світу
        egui::CentralPanel::default().show(ctx, |ui| {
            let Some(sim) = &self.viewer_sim else {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        RichText::new(
                            "Немає відкритого чекпоінту. Вибери прогін зверху і натисни «Завантажити».",
                        )
                        .size(16.0)
                        .weak(),
                    );
                });
                return;
            };

            if self.reset_camera_requested {
                self.camera
                    .fit_grid(sim.grid.width, sim.grid.height, ui.available_size());
                self.reset_camera_requested = false;
            }
            let insp = self.selected_animal_id.and_then(|id| sim.inspect_animal(id));
            if let Some(clicked_id) =
                draw_world(ui, sim, &mut self.camera, &self.view_opts, insp.as_ref())
            {
                self.selected_animal_id = Some(clicked_id);
            }
        });
    }

    fn draw_inspection(&self, ui: &mut egui::Ui, insp: &AnimalInspection, max_satiety: f32) {
        let col = species_color(&insp.species_name, insp.species_idx);
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("ID #{}", insp.id)).strong());
            ui.label(RichText::new(&insp.species_name).color(col).strong());
            ui.label(format!("g{}", insp.generation));
        });
        ui.label(format!("Позиція: ({}, {})  напрям: {}", insp.x, insp.y, dir_label(insp.dir)));
        ui.label(format!("Вік: {:.2} діб  |  З'їдено їжі: {}", insp.age_days, insp.food_eaten));

        let sat_frac = (insp.satiety / max_satiety.max(1.0)).clamp(0.0, 1.0);
        ui.add(
            egui::ProgressBar::new(sat_frac)
                .text(format!("Ситість: {:.1} / {:.0}", insp.satiety, max_satiety)),
        );

        let sleep_txt = match insp.sleep_state {
            SleepState::Awake => "Не спить".to_string(),
            SleepState::Sleeping => "Спить (економія)".to_string(),
            SleepState::Waking => format!("Прокидається ({} тіків)", insp.wake_timer),
        };
        ui.label(format!("Стан: {sleep_txt}"));
        ui.label(
            RichText::new(format!("Вибрана дія: {}", action_label(insp.chosen_action)))
                .color(Color32::from_rgb(255, 224, 130))
                .strong(),
        );

        ui.separator();
        ui.label(RichText::new("Промені зору:").strong());
        for (idx, ray_name) in ["Лівий (45°)", "Прямо", "Правий (45°)"].iter().enumerate() {
            let r = &insp.rays[idx];
            let hit_txt = match r.kind {
                RayHitKind::None => "порожньо".to_string(),
                RayHitKind::Plant => format!("їжа (d={}, стигл. {:.0}%)", r.dist, r.nutrition_norm * 100.0),
                RayHitKind::Animal => format!("тварина (d={})", r.dist),
                RayHitKind::Poison => format!("отрута (d={})", r.dist),
            };
            ui.label(RichText::new(format!("  {ray_name}: {hit_txt}")).small());
        }

        ui.separator();
        ui.label(RichText::new("Входи мозку (16):").strong());
        ui.label(
            RichText::new(format!(
                "  ситість={:.2}  вік={:.2}  світло={:.2}  спить={:.0}",
                insp.inputs[12], insp.inputs[13], insp.inputs[14], insp.inputs[15]
            ))
            .small(),
        );
    }

    fn ui_stats(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("stats_controls").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.button("↻").on_hover_text("Оновити runs/").clicked() {
                    self.refresh_runs();
                }
                ui.label("Прогін:");
                let label = self
                    .available_runs
                    .get(self.stats_run_idx)
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| "(немає)".to_string());
                egui::ComboBox::from_id_salt("stats_run_combo")
                    .selected_text(label)
                    .show_ui(ui, |ui| {
                        for (i, p) in self.available_runs.iter().enumerate() {
                            let text = p
                                .file_name()
                                .map(|n| n.to_string_lossy().to_string())
                                .unwrap_or_default();
                            ui.selectable_value(&mut self.stats_run_idx, i, text);
                        }
                    });
                if ui.button("Завантажити stats.csv").clicked() {
                    self.load_csv_for_selected_run();
                }
            });
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                let Some(data) = &self.csv_data else {
                    ui.label(
                        RichText::new("Вибери прогін зверху і натисни «Завантажити stats.csv».")
                            .weak(),
                    );
                    return;
                };

                ui.heading(format!("Статистика: {}", data.run_name));
                let sp_alive_series: Vec<(&str, Color32, &[f32])> = data
                    .species_names
                    .iter()
                    .enumerate()
                    .map(|(i, n)| (n.as_str(), species_color(n, i), data.species_alive[i].as_slice()))
                    .collect();
                draw_line_chart(ui, "Популяція по видах", 180.0, &sp_alive_series);

                ui.add_space(6.0);
                let sp_gen_series: Vec<(&str, Color32, &[f32])> = data
                    .species_names
                    .iter()
                    .enumerate()
                    .map(|(i, n)| (n.as_str(), species_color(n, i), data.species_max_gen[i].as_slice()))
                    .collect();
                draw_line_chart(ui, "Максимальне покоління по видах", 160.0, &sp_gen_series);

                ui.add_space(6.0);
                draw_line_chart(
                    ui,
                    "Рослини та отруєні клітинки",
                    150.0,
                    &[
                        ("Рослини", Color32::from_rgb(102, 220, 120), data.plants.as_slice()),
                        ("Отруєно", Color32::from_rgb(195, 95, 235), data.poisoned.as_slice()),
                    ],
                );

                ui.add_space(6.0);
                draw_line_chart(
                    ui,
                    "Народження vs Смерті за добу",
                    150.0,
                    &[
                        ("Народження", Color32::from_rgb(100, 220, 255), data.births.as_slice()),
                        ("Голод", Color32::from_rgb(255, 110, 110), data.starved.as_slice()),
                        ("Старість", Color32::from_rgb(255, 213, 79), data.old_age.as_slice()),
                    ],
                );

                ui.add_space(8.0);
                ui.group(|ui| {
                    ui.label(RichText::new("Останній зріз по видах:").strong());
                    egui::Grid::new("stats_summary_grid")
                        .num_columns(5)
                        .striped(true)
                        .spacing([18.0, 4.0])
                        .show(ui, |ui| {
                            ui.label(RichText::new("Вид").strong());
                            ui.label(RichText::new("Живих").strong());
                            ui.label(RichText::new("Сер. ситість").strong());
                            ui.label(RichText::new("Сер. вік (діб)").strong());
                            ui.label(RichText::new("Макс. gen").strong());
                            ui.end_row();
                            for (i, (name, alive, sat, age, mgen)) in
                                data.last_summary.iter().enumerate()
                            {
                                ui.label(RichText::new(name).color(species_color(name, i)));
                                ui.label(format!("{alive}"));
                                ui.label(format!("{sat:.2}"));
                                ui.label(format!("{age:.2}"));
                                ui.label(format!("g{mgen}"));
                                ui.end_row();
                            }
                        });
                });

                if let Some(bank) = self.stats_champions.clone() {
                    ui.add_space(8.0);
                    ui.group(|ui| {
                        ui.label(RichText::new("Збережені чемпіони цього прогону:").strong());
                        for sp in &bank.species {
                            if let Some(best) = sp.best() {
                                ui.label(format!(
                                    "  {}: {} шт | топ score={:.1} (їжі={}, вік={:.2} д, g{}, ділився={})",
                                    sp.preset_name,
                                    sp.entries.len(),
                                    best.score,
                                    best.food_eaten,
                                    best.age_days,
                                    best.generation,
                                    if best.divided { "так" } else { "ні" }
                                ));
                            }
                        }
                        if ui.button("Використати цих чемпіонів у новому запуску").clicked() {
                            if let Some(dir) = self.available_runs.get(self.stats_run_idx) {
                                let p = dir.join("champions.bin.gz");
                                self.champions_path = p.display().to_string();
                                self.seed_champions_label = p.display().to_string();
                            }
                            self.seed_champions = Some(bank);
                            self.tab = Tab::Compute;
                            self.status_msg =
                                "Чемпіонів завантажено для нового запуску.".to_string();
                        }
                    });
                }
            });
        });
    }
}

fn dir_label(dir: u8) -> &'static str {
    match dir & 7 {
        0 => "↑ Пн",
        1 => "↗ ПнСх",
        2 => "→ Сх",
        3 => "↘ ПдСх",
        4 => "↓ Пд",
        5 => "↙ ПдЗх",
        6 => "← Зх",
        _ => "↖ ПнЗх",
    }
}

fn action_label(action: Action) -> &'static str {
    match action {
        Action::Forward => "Вперед",
        Action::StrafeLeft => "Крок вліво",
        Action::StrafeRight => "Крок вправо",
        Action::TurnLeft => "Поворот ліворуч",
        Action::TurnRight => "Поворот праворуч",
        Action::Eat => "Їсти",
        Action::Sleep => "Спати",
        Action::Divide => "Ділитись",
    }
}

fn parse_stats_csv(path: &Path, run_dir: &Path) -> Result<CsvData, String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut lines = text.lines();
    let header = lines
        .next()
        .ok_or_else(|| "файл stats.csv порожній".to_string())?;
    let cols: Vec<&str> = header.split(',').collect();
    if cols.len() < 10 {
        return Err("невірний формат заголовка stats.csv".to_string());
    }

    // Після 10 базових колонок ідуть групи по 7 колонок на кожен вид.
    let num_sp = (cols.len() - 10) / 7;
    let mut species_names = Vec::with_capacity(num_sp);
    for sp in 0..num_sp {
        let raw = cols[10 + sp * 7];
        let name = raw.strip_suffix("_alive").unwrap_or(raw).to_string();
        species_names.push(name);
    }

    let mut data = CsvData {
        run_name: run_dir
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default(),
        species_names,
        species_alive: vec![Vec::new(); num_sp],
        species_max_gen: vec![Vec::new(); num_sp],
        ..Default::default()
    };

    let mut last_cols: Option<Vec<&str>> = None;
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let vals: Vec<&str> = line.split(',').collect();
        if vals.len() < 10 + num_sp * 7 {
            continue;
        }
        data.alive_total.push(vals[3].parse().unwrap_or(0.0));
        data.plants.push(vals[4].parse().unwrap_or(0.0));
        data.poisoned.push(vals[5].parse().unwrap_or(0.0));
        data.births.push(vals[6].parse().unwrap_or(0.0));
        data.starved.push(vals[7].parse().unwrap_or(0.0));
        data.old_age.push(vals[8].parse().unwrap_or(0.0));

        for sp in 0..num_sp {
            let base = 10 + sp * 7;
            data.species_alive[sp].push(vals[base].parse().unwrap_or(0.0));
            data.species_max_gen[sp].push(vals[base + 3].parse().unwrap_or(0.0));
        }
        last_cols = Some(vals);
    }

    if let Some(last) = last_cols {
        for sp in 0..num_sp {
            let base = 10 + sp * 7;
            data.last_summary.push((
                data.species_names[sp].clone(),
                last[base].parse().unwrap_or(0),
                last[base + 1].parse().unwrap_or(0.0),
                last[base + 2].parse().unwrap_or(0.0),
                last[base + 3].parse().unwrap_or(0),
            ));
        }
    }

    Ok(data)
}

fn default_fallback_config() -> SimConfig {
    SimConfig {
        simulation: sim_core::config::SimulationConfig {
            seed: 42,
            total_days: 100,
            checkpoint_every_days: 1,
            report_every_days: 5,
        },
        world: sim_core::config::WorldConfig {
            width: 128,
            height: 128,
            ticks_per_day: 200,
            day_light_min: 1.0,
            day_light_max: 10.0,
            night_light_min: 1.0,
            night_light_max: 3.0,
            initial_animals: 200,
            min_population: 100,
            enable_refill: true,
            elite_refill: true,
            elite_pool_size: 5,
            elite_clone_prob: 0.8,
            initial_plants: 600,
        },
        plants: sim_core::config::PlantsConfig {
            spawn_prob_per_tick: 0.0004,
            grow_days: 3,
            decay_days: 3,
            min_nutrition: 5.0,
            max_nutrition: 35.0,
            poison_radius: 3,
            poison_days: 2.0,
        },
        animals: sim_core::config::AnimalsConfig {
            vision_range: 5,
            max_age_days: 20,
            reproduce_min_age_days: 5,
            max_satiety: 100.0,
            start_satiety: 60.0,
            base_satiety_cost: 0.25,
            move_satiety_cost: 0.10,
            turn_satiety_cost: 0.02,
            sleep_cost_divisor: 3.0,
            wake_ticks: 10,
            poison_satiety_loss: 1.5,
            death_poison_radius: 2,
            death_poison_days: 2.0,
        },
        mutation: sim_core::config::MutationConfig {
            weight_prob: 0.08,
            weight_std: 0.15,
            weight_clamp: 5.0,
        },
        species: vec![SpeciesConfig {
            preset: "rnn1_200".to_string(),
            brain_cost_per_tick: 0.02,
        }],
    }
}
