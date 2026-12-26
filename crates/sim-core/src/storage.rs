use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use thiserror::Error;

use crate::champions::ChampionsBank;
use crate::sim::{DayStats, Simulation};

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("помилка файлової системи: {0}")]
    Io(#[from] std::io::Error),
    #[error("помилка серіалізації/десеріалізації чекпоінту: {0}")]
    Codec(#[from] postcard::Error),
}

pub fn save_champions(bank: &ChampionsBank, path: impl AsRef<Path>) -> Result<(), StorageError> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let bytes = postcard::to_allocvec(bank)?;
    let file = File::create(path)?;
    let mut encoder = GzEncoder::new(BufWriter::new(file), Compression::fast());
    encoder.write_all(&bytes)?;
    encoder.finish()?.flush()?;
    Ok(())
}

pub fn load_champions(path: impl AsRef<Path>) -> Result<ChampionsBank, StorageError> {
    let file = File::open(path)?;
    let mut decoder = GzDecoder::new(file);
    let mut bytes = Vec::new();
    decoder.read_to_end(&mut bytes)?;
    let bank: ChampionsBank = postcard::from_bytes(&bytes)?;
    Ok(bank)
}

pub fn save_checkpoint(sim: &Simulation, path: impl AsRef<Path>) -> Result<(), StorageError> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let bytes = postcard::to_allocvec(sim)?;
    let file = File::create(path)?;
    let mut encoder = GzEncoder::new(BufWriter::new(file), Compression::fast());
    encoder.write_all(&bytes)?;
    encoder.finish()?.flush()?;
    Ok(())
}

pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<Simulation, StorageError> {
    let file = File::open(path)?;
    let mut decoder = GzDecoder::new(file);
    let mut bytes = Vec::new();
    decoder.read_to_end(&mut bytes)?;
    let sim: Simulation = postcard::from_bytes(&bytes)?;
    Ok(sim)
}

pub struct StatsLogger {
    writer: BufWriter<File>,
}

impl StatsLogger {
    pub fn create(path: impl AsRef<Path>, species_names: &[String]) -> Result<Self, StorageError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut writer = BufWriter::new(File::create(path)?);
        write!(
            writer,
            "day,tick,light,alive_total,plants,poisoned_cells,births_day,starved_day,old_age_day,refills_day"
        )?;
        for name in species_names {
            write!(
                writer,
                ",{name}_alive,{name}_avg_satiety,{name}_avg_age_days,{name}_max_gen,{name}_births,{name}_starved,{name}_old_age"
            )?;
        }
        writeln!(writer)?;
        writer.flush()?;
        Ok(Self { writer })
    }

    pub fn open_append(path: impl AsRef<Path>) -> Result<Self, StorageError> {
        let file = OpenOptions::new().create(false).append(true).open(path)?;
        Ok(Self {
            writer: BufWriter::new(file),
        })
    }

    pub fn write_row(&mut self, stats: &DayStats) -> Result<(), StorageError> {
        write!(
            self.writer,
            "{},{},{:.2},{},{},{},{},{},{},{}",
            stats.day,
            stats.tick,
            stats.light,
            stats.alive_total,
            stats.plants,
            stats.poisoned_cells,
            stats.births_day,
            stats.starved_day,
            stats.old_age_day,
            stats.refills_day,
        )?;
        for sp in &stats.species {
            write!(
                self.writer,
                ",{},{:.2},{:.2},{},{},{},{}",
                sp.alive,
                sp.avg_satiety,
                sp.avg_age_days,
                sp.max_gen,
                sp.births_day,
                sp.starved_day,
                sp.old_age_day,
            )?;
        }
        writeln!(self.writer)?;
        self.writer.flush()?;
        Ok(())
    }
}
