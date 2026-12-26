pub mod brain;
pub mod champions;
pub mod config;
pub mod sim;
pub mod storage;
pub mod world;

pub use brain::{Action, BrainArch, BrainPool, BrainPreset, BRAIN_PRESETS, INPUT_SIZE, OUTPUT_SIZE};
pub use champions::{compute_fitness, ChampionEntry, ChampionsBank, SpeciesChampions};
pub use config::{ConfigError, SimConfig};
pub use sim::{AnimalInspection, DayStats, RayHit, RayHitKind, Simulation, SpeciesDayStats};
pub use storage::{
    load_champions, load_checkpoint, save_champions, save_checkpoint, StatsLogger, StorageError,
};
pub use world::{Animals, Grid, SleepState, EMPTY_ANIMAL};
