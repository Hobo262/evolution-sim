use sim_core::brain::BRAIN_PRESETS;
use sim_core::config::{
    AnimalsConfig, MutationConfig, PlantsConfig, SimConfig, SimulationConfig, SpeciesConfig,
    WorldConfig,
};
use sim_core::{
    load_champions, load_checkpoint, save_champions, save_checkpoint, Simulation, EMPTY_ANIMAL,
};

fn test_config() -> SimConfig {
    SimConfig {
        simulation: SimulationConfig {
            seed: 123,
            total_days: 5,
            checkpoint_every_days: 1,
            report_every_days: 1,
        },
        world: WorldConfig {
            width: 32,
            height: 32,
            ticks_per_day: 40,
            day_light_min: 1.0,
            day_light_max: 10.0,
            night_light_min: 1.0,
            night_light_max: 3.0,
            initial_animals: 20,
            min_population: 10,
            enable_refill: true,
            elite_refill: false,
            elite_pool_size: 5,
            elite_clone_prob: 0.8,
            initial_plants: 50,
        },
        plants: PlantsConfig {
            spawn_prob_per_tick: 0.002,
            grow_days: 3,
            decay_days: 3,
            min_nutrition: 5.0,
            max_nutrition: 30.0,
            poison_radius: 3,
            poison_days: 1.0,
        },
        animals: AnimalsConfig {
            vision_range: 5,
            max_age_days: 20,
            reproduce_min_age_days: 5,
            max_satiety: 100.0,
            start_satiety: 50.0,
            base_satiety_cost: 0.5,
            move_satiety_cost: 0.1,
            turn_satiety_cost: 0.02,
            sleep_cost_divisor: 3.0,
            wake_ticks: 10,
            poison_satiety_loss: 2.0,
            death_poison_radius: 2,
            death_poison_days: 1.0,
        },
        mutation: MutationConfig {
            weight_prob: 0.1,
            weight_std: 0.2,
            weight_clamp: 5.0,
        },
        species: vec![
            SpeciesConfig {
                preset: "rnn1_200".to_string(),
                brain_cost_per_tick: 0.02,
            },
            SpeciesConfig {
                preset: "rnn2_500".to_string(),
                brain_cost_per_tick: 0.05,
            },
        ],
    }
}

#[test]
fn presets_stay_within_2000_params() {
    for p in BRAIN_PRESETS {
        assert!(
            p.arch.param_count() <= 2000,
            "пресет {} має {} параметрів (> 2000)",
            p.name,
            p.arch.param_count()
        );
    }
}

#[test]
fn light_curve_matches_day_and_night_ranges() {
    let cfg = test_config();
    assert!((cfg.light_at_tick(0) - 1.0).abs() < 1e-4);
    assert!((cfg.light_at_tick(10) - 10.0).abs() < 1e-4);
    assert!((cfg.light_at_tick(20) - 1.0).abs() < 1e-4);
    assert!((cfg.light_at_tick(30) - 3.0).abs() < 1e-4);
    assert_eq!(cfg.light_spawn_factor(1.0), 0.0);
    assert!(cfg.light_spawn_factor(2.0) > 0.0);
    assert!((cfg.light_spawn_factor(10.0) - 1.0).abs() < 1e-4);
}

#[test]
fn simulation_is_deterministic_and_checkpoint_roundtrips() {
    let cfg = test_config();
    let mut sim1 = Simulation::new(cfg.clone());
    let mut sim2 = Simulation::new(cfg);

    for _ in 0..80 {
        sim1.step();
    }

    let tmp = std::env::temp_dir().join("evo_sim_test_ckpt.bin.gz");
    save_checkpoint(&sim1, &tmp).expect("збереження чекпоінту");
    let mut restored = load_checkpoint(&tmp).expect("читання чекпоінту");
    let _ = std::fs::remove_file(&tmp);

    for _ in 0..80 {
        sim2.step();
    }
    for _ in 0..40 {
        sim1.step();
        restored.step();
    }

    assert_eq!(sim1.animals.alive_count, restored.animals.alive_count);
    assert_eq!(sim1.animals.satiety, restored.animals.satiety);
    assert_eq!(sim1.grid.plant_age, restored.grid.plant_age);
    assert_eq!(sim1.grid.poison_ticks, restored.grid.poison_ticks);
    assert_eq!(sim2.tick, 80);
}

#[test]
fn starvation_kills_animal_immediately_and_poisons_soil() {
    let mut cfg = test_config();
    cfg.world.initial_animals = 1;
    cfg.world.min_population = 0;
    cfg.world.initial_plants = 0;
    cfg.plants.spawn_prob_per_tick = 0.0;
    cfg.animals.start_satiety = 0.1;
    cfg.animals.base_satiety_cost = 1.0;

    let mut sim = Simulation::new(cfg);
    assert_eq!(sim.animals.alive_count, 1);

    sim.step();
    assert_eq!(sim.animals.alive_count, 0);
    assert!(sim.grid.animal_id.iter().all(|&id| id == EMPTY_ANIMAL));
    assert!(sim.grid.poison_ticks.iter().any(|&p| p > 0));
    assert_eq!(sim.species_counters[0].starved, 1);
}

#[test]
fn disabling_refill_allows_extinction() {
    let mut cfg = test_config();
    cfg.world.initial_animals = 5;
    cfg.world.min_population = 5;
    cfg.world.enable_refill = false;
    cfg.world.initial_plants = 0;
    cfg.plants.spawn_prob_per_tick = 0.0;
    cfg.animals.start_satiety = 0.1;
    cfg.animals.base_satiety_cost = 1.0;

    let mut sim = Simulation::new(cfg);
    sim.step();
    assert_eq!(sim.animals.alive_count, 0);
}

#[test]
fn elite_refill_and_champions_bank_roundtrip() {
    let mut cfg = test_config();
    cfg.world.initial_animals = 10;
    cfg.world.min_population = 10;
    cfg.world.enable_refill = true;
    cfg.world.elite_refill = true;
    cfg.world.elite_pool_size = 3;
    cfg.world.elite_clone_prob = 1.0;

    let mut sim = Simulation::new(cfg.clone());
    for _ in 0..80 {
        sim.step();
    }

    let bank = sim.export_champions();
    assert!(!bank.species[0].entries.is_empty());

    let tmp = std::env::temp_dir().join("evo_sim_test_champs.bin.gz");
    save_champions(&bank, &tmp).expect("збереження чемпіонів");
    let loaded = load_champions(&tmp).expect("завантаження чемпіонів");
    let _ = std::fs::remove_file(&tmp);

    let seeded = Simulation::new_with_champions(cfg, Some(&loaded));
    // Перша особина першого виду має отримати точні ваги топ-чемпіона (без мутації).
    let expected_weights = &loaded.species[0].entries[0].weights;
    let first_id = seeded
        .animals
        .alive
        .iter()
        .enumerate()
        .find(|&(i, &a)| a && seeded.animals.species_idx[i] == 0)
        .map(|(i, _)| i)
        .expect("має бути хоча б одна тварина першого виду");
    let slot = seeded.animals.brain_slot[first_id];
    assert_eq!(seeded.brain_pools[0].slot_weights(slot), expected_weights.as_slice());
}
