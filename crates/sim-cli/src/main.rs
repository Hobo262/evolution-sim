use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use sim_core::{
    load_champions, load_checkpoint, save_champions, save_checkpoint, DayStats, SimConfig,
    Simulation, StatsLogger, BRAIN_PRESETS, INPUT_SIZE, OUTPUT_SIZE,
};

#[derive(Parser)]
#[command(
    name = "sim-cli",
    version,
    about = "Симулятор еволюції на CPU (Rust + SoA + Elman RNN)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Показати доступні пресети розмірів нейромереж
    Presets,

    /// Запустити нову симуляцію з файлу конфігурації
    Run {
        /// Шлях до config.toml
        #[arg(short, long, default_value = "config.toml")]
        config: PathBuf,
        /// Папка для збереження результатів (за замовчуванням runs/run_<timestamp>)
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Перевизначити кількість діб симуляції з config.toml
        #[arg(short, long)]
        days: Option<u64>,
        /// Завантажити стартові мізки з файлу чемпіонів (.bin.gz)
        #[arg(long)]
        champions: Option<PathBuf>,
        /// Вимкнути поповнення популяції взагалі
        #[arg(long)]
        no_refill: bool,
        /// Увімкнути елітне поповнення (клонування найкращих із мутацією)
        #[arg(long)]
        elite_refill: bool,
    },

    /// Продовжити симуляцію з наявного чекпоінту
    Resume {
        /// Шлях до файлу чекпоінту (.bin.gz)
        #[arg(short, long)]
        checkpoint: PathBuf,
        /// Скільки додаткових діб порахувати
        #[arg(short, long)]
        days: u64,
        /// Папка експерименту (за замовчуванням визначається автоматично з шляху чекпоінту)
        #[arg(short, long)]
        out: Option<PathBuf>,
    },

    /// Експортувати найкращих особин (чемпіонів) із чекпоінту у окремий файл
    ExportChampions {
        /// Шлях до файлу чекпоінту (.bin.gz)
        #[arg(short, long)]
        checkpoint: PathBuf,
        /// Шлях вихідного файлу чемпіонів (.bin.gz)
        #[arg(short, long, default_value = "champions.bin.gz")]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Presets => {
            println!("Входи (INPUT_SIZE): {INPUT_SIZE}, Виходи (OUTPUT_SIZE): {OUTPUT_SIZE}");
            println!(
                "{:<12} {:<18} {:>12} {:>10} {:>12}",
                "Пресет", "Приховані шари", "Зв'язків", "Зміщень", "Усього"
            );
            println!("{}", "-".repeat(68));
            for p in BRAIN_PRESETS {
                let layers = match p.arch.hidden2 {
                    None => format!("1 шар: {}", p.arch.hidden1),
                    Some(h2) => format!("2 шари: {}, {}", p.arch.hidden1, h2),
                };
                println!(
                    "{:<12} {:<18} {:>12} {:>10} {:>12}",
                    p.name,
                    layers,
                    p.arch.weight_count(),
                    p.arch.bias_count(),
                    p.arch.param_count()
                );
            }
        }
        Commands::Run {
            config,
            out,
            days,
            champions,
            no_refill,
            elite_refill,
        } => {
            let mut cfg = SimConfig::from_file(&config)
                .with_context(|| format!("не вдалося завантажити конфіг: {}", config.display()))?;
            if no_refill {
                cfg.world.enable_refill = false;
            }
            if elite_refill {
                cfg.world.elite_refill = true;
            }
            cfg.validate()?;

            let seed_champions = match champions {
                Some(path) => Some(load_champions(&path).with_context(|| {
                    format!("не вдалося завантажити чемпіонів: {}", path.display())
                })?),
                None => None,
            };

            let total_days = days.unwrap_or(cfg.simulation.total_days);

            let out_dir = match out {
                Some(p) => p,
                None => {
                    let ts = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    PathBuf::from("runs").join(format!("run_{ts}"))
                }
            };
            let ckpt_dir = out_dir.join("checkpoints");
            fs::create_dir_all(&ckpt_dir)?;
            fs::copy(&config, out_dir.join("config.toml"))?;

            let mut sim = Simulation::new_with_champions(cfg, seed_champions.as_ref());
            let species_names = sim.species_names();
            let mut logger = StatsLogger::create(out_dir.join("stats.csv"), &species_names)?;

            let init_stats = sim.take_day_stats();
            logger.write_row(&init_stats)?;
            save_checkpoint(&sim, ckpt_dir.join("day_0000.bin.gz"))?;

            println!(
                "Старт симуляції: світ {}×{}, видів={}, тварин={}, поповнення={}, еліта={}, тіків/добу={}, діб={}",
                sim.config.world.width,
                sim.config.world.height,
                species_names.len(),
                sim.animals.alive_count,
                if sim.config.world.enable_refill { "так" } else { "ні" },
                if sim.config.world.elite_refill { "так" } else { "ні" },
                sim.config.world.ticks_per_day,
                total_days
            );
            println!("Результати зберігаються у: {}", out_dir.display());

            run_days(&mut sim, &mut logger, &ckpt_dir, &out_dir, total_days)?;
        }
        Commands::Resume {
            checkpoint,
            days,
            out,
        } => {
            let mut sim = load_checkpoint(&checkpoint).with_context(|| {
                format!("не вдалося завантажити чекпоінт: {}", checkpoint.display())
            })?;

            let out_dir = match out {
                Some(p) => p,
                None => checkpoint
                    .parent()
                    .and_then(|p| p.parent())
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("runs/resumed")),
            };
            let ckpt_dir = out_dir.join("checkpoints");
            fs::create_dir_all(&ckpt_dir)?;

            let stats_path = out_dir.join("stats.csv");
            let mut logger = if stats_path.exists() {
                StatsLogger::open_append(&stats_path)?
            } else {
                StatsLogger::create(&stats_path, &sim.species_names())?
            };

            println!(
                "Продовження з доби {} (тіків={}), додатково діб={}, вихід: {}",
                sim.current_day(),
                sim.tick,
                days,
                out_dir.display()
            );

            run_days(&mut sim, &mut logger, &ckpt_dir, &out_dir, days)?;
        }
        Commands::ExportChampions { checkpoint, out } => {
            let sim = load_checkpoint(&checkpoint).with_context(|| {
                format!("не вдалося завантажити чекпоінт: {}", checkpoint.display())
            })?;
            let bank = sim.export_champions();
            save_champions(&bank, &out)?;
            println!("Збережено чемпіонів у: {}", out.display());
            for sp in &bank.species {
                if let Some(best) = sp.best() {
                    println!(
                        "  {:<10}: {} записів | топ score={:.1} (їжі={}, вік={:.2} д, g{}, ділився={})",
                        sp.preset_name,
                        sp.entries.len(),
                        best.score,
                        best.food_eaten,
                        best.age_days,
                        best.generation,
                        if best.divided { "так" } else { "ні" }
                    );
                } else {
                    println!("  {:<10}: порожньо", sp.preset_name);
                }
            }
        }
    }

    Ok(())
}

fn run_days(
    sim: &mut Simulation,
    logger: &mut StatsLogger,
    ckpt_dir: &Path,
    out_dir: &Path,
    additional_days: u64,
) -> Result<()> {
    let tpd = sim.config.world.ticks_per_day as u64;
    let ckpt_every = sim.config.simulation.checkpoint_every_days.max(1);
    let report_every = sim.config.simulation.report_every_days;
    let start_day = sim.current_day();
    let target_day = start_day + additional_days;
    let start_time = Instant::now();
    let mut ticks_done = 0u64;

    while sim.current_day() < target_day {
        sim.step();
        ticks_done += 1;

        if sim.tick % tpd == 0 {
            let day = sim.current_day();
            let stats = sim.take_day_stats();
            logger.write_row(&stats)?;

            if day % ckpt_every == 0 || day == target_day {
                let ckpt_path = ckpt_dir.join(format!("day_{day:04}.bin.gz"));
                save_checkpoint(sim, &ckpt_path)?;
            }

            if report_every > 0 && (day % report_every == 0 || day == target_day) {
                let elapsed = start_time.elapsed().as_secs_f64().max(1e-6);
                let tps = ticks_done as f64 / elapsed;
                print_progress(&stats, tps);
            }
        }
    }

    let champs = sim.export_champions();
    let champs_path = out_dir.join("champions.bin.gz");
    save_champions(&champs, &champs_path)?;

    let elapsed = start_time.elapsed().as_secs_f64();
    println!(
        "Готово! Пройдено {additional_days} діб ({ticks_done} тіків) за {elapsed:.2} с ({:.0} тіків/с). Чемпіони: {}",
        ticks_done as f64 / elapsed.max(1e-6),
        champs_path.display()
    );
    Ok(())
}

fn print_progress(stats: &DayStats, tps: f64) {
    let sp_summary: Vec<String> = stats
        .species
        .iter()
        .map(|s| format!("{}:{}(g{})", s.name, s.alive, s.max_gen))
        .collect();
    println!(
        "Доба {:>4} | живих={:>4} | рослин={:>5} | отруєно={:>5} | нар={} гол={} стар={} | {:.0} тік/с | {}",
        stats.day,
        stats.alive_total,
        stats.plants,
        stats.poisoned_cells,
        stats.births_day,
        stats.starved_day,
        stats.old_age_day,
        tps,
        sp_summary.join(" ")
    );
}
