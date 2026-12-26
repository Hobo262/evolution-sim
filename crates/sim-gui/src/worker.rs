use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use sim_core::{save_champions, save_checkpoint, ChampionsBank, DayStats, SimConfig, Simulation, StatsLogger};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopCondition {
    ByDays(u64),
    ByGeneration {
        target_gen: u32,
        max_days_safety: u64,
    },
}

#[derive(Debug, Clone)]
pub enum WorkerMsg {
    DayUpdate {
        stats: DayStats,
        tps: f64,
        elapsed_secs: f64,
    },
    Finished {
        out_dir: PathBuf,
        day: u64,
        tick: u64,
        max_gen: u32,
        elapsed_secs: f64,
        reason: String,
    },
    Error(String),
}

pub struct ComputeJob {
    pub rx: Receiver<WorkerMsg>,
    pub stop_flag: Arc<AtomicBool>,
    _handle: JoinHandle<()>,
}

impl ComputeJob {
    pub fn spawn(
        cfg: SimConfig,
        out_dir: PathBuf,
        stop_cond: StopCondition,
        seed_champions: Option<ChampionsBank>,
    ) -> Self {
        let (tx, rx): (Sender<WorkerMsg>, Receiver<WorkerMsg>) = mpsc::channel();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);
        let out_clone = out_dir.clone();

        let handle = thread::spawn(move || {
            if let Err(err) =
                run_worker(cfg, out_clone, stop_cond, seed_champions, stop_clone, &tx)
            {
                let _ = tx.send(WorkerMsg::Error(err));
            }
        });

        Self {
            rx,
            stop_flag,
            _handle: handle,
        }
    }

    pub fn request_stop(&self) {
        self.stop_flag.store(true, Ordering::Relaxed);
    }
}

fn run_worker(
    cfg: SimConfig,
    out_dir: PathBuf,
    stop_cond: StopCondition,
    seed_champions: Option<ChampionsBank>,
    stop_flag: Arc<AtomicBool>,
    tx: &Sender<WorkerMsg>,
) -> Result<(), String> {
    cfg.validate().map_err(|e| e.to_string())?;

    let ckpt_dir = out_dir.join("checkpoints");
    fs::create_dir_all(&ckpt_dir).map_err(|e| e.to_string())?;

    let toml_text = toml::to_string_pretty(&cfg).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("config.toml"), toml_text).map_err(|e| e.to_string())?;

    let mut sim = Simulation::new_with_champions(cfg, seed_champions.as_ref());
    let species_names = sim.species_names();
    let mut logger =
        StatsLogger::create(out_dir.join("stats.csv"), &species_names).map_err(|e| e.to_string())?;

    let init_stats = sim.take_day_stats();
    logger.write_row(&init_stats).map_err(|e| e.to_string())?;
    save_checkpoint(&sim, ckpt_dir.join("day_0000.bin.gz")).map_err(|e| e.to_string())?;
    let _ = tx.send(WorkerMsg::DayUpdate {
        stats: init_stats,
        tps: 0.0,
        elapsed_secs: 0.0,
    });

    let tpd = sim.config.world.ticks_per_day as u64;
    let ckpt_every = sim.config.simulation.checkpoint_every_days.max(1);
    let start_time = Instant::now();
    let mut ticks_done = 0u64;
    let mut last_max_gen = 0u32;
    let mut last_ckpt_day = 0u64;

    let reason = loop {
        if stop_flag.load(Ordering::Relaxed) {
            break "Зупинено користувачем".to_string();
        }

        sim.step();
        ticks_done += 1;

        if let StopCondition::ByGeneration { target_gen, .. } = stop_cond {
            if ticks_done % 10 == 0 {
                let g = sim.max_generation();
                if g > last_max_gen {
                    last_max_gen = g;
                }
                if g >= target_gen {
                    break format!("Досягнуто цільове покоління g{g}");
                }
            }
        }

        if sim.tick % tpd == 0 {
            let day = sim.current_day();
            let stats = sim.take_day_stats();
            last_max_gen = stats
                .species
                .iter()
                .map(|s| s.max_gen)
                .max()
                .unwrap_or(last_max_gen);
            logger.write_row(&stats).map_err(|e| e.to_string())?;

            if day % ckpt_every == 0 {
                save_checkpoint(&sim, ckpt_dir.join(format!("day_{day:04}.bin.gz")))
                    .map_err(|e| e.to_string())?;
                last_ckpt_day = day;
            }

            let elapsed = start_time.elapsed().as_secs_f64();
            let tps = ticks_done as f64 / elapsed.max(1e-6);
            let _ = tx.send(WorkerMsg::DayUpdate {
                stats,
                tps,
                elapsed_secs: elapsed,
            });

            match stop_cond {
                StopCondition::ByDays(target_days) if day >= target_days => {
                    break format!("Пройдено {day} діб");
                }
                StopCondition::ByGeneration {
                    target_gen,
                    max_days_safety,
                } => {
                    if last_max_gen >= target_gen {
                        break format!("Досягнуто цільове покоління g{last_max_gen}");
                    }
                    if max_days_safety > 0 && day >= max_days_safety {
                        break format!("Досягнуто запобіжний ліміт {day} діб (макс. g{last_max_gen})");
                    }
                }
                _ => {}
            }
        }
    };

    let final_day = sim.current_day();
    if final_day != last_ckpt_day || sim.tick % tpd != 0 {
        let name = if sim.tick % tpd == 0 {
            format!("day_{final_day:04}.bin.gz")
        } else {
            format!("day_{final_day:04}_tick_{}.bin.gz", sim.tick)
        };
        save_checkpoint(&sim, ckpt_dir.join(name)).map_err(|e| e.to_string())?;
    }

    // Автоматично зберігаємо найкращих особин кожного виду в папку запуску.
    let champs = sim.export_champions();
    save_champions(&champs, out_dir.join("champions.bin.gz")).map_err(|e| e.to_string())?;

    let elapsed = start_time.elapsed().as_secs_f64();
    let _ = tx.send(WorkerMsg::Finished {
        out_dir,
        day: final_day,
        tick: sim.tick,
        max_gen: sim.max_generation(),
        elapsed_secs: elapsed,
        reason,
    });

    Ok(())
}
