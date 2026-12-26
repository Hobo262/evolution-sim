# Симуляція еволюції (v1 — CPU / Rust / SoA)

Проєкт реалізований на Rust у форматі **Structure of Arrays (SoA)** для високої швидкості на CPU (із можливістю майбутнього переносу обчислень на GPU/CUDA).

## Структура проєкту

- `crates/sim-core` — ядро симуляції (світ-тор, рослини, отруєння, SoA-тварини, пули мозків Elman RNN по видах, двофазний детермінований тік через `rayon`, чекпоінти `.bin.gz`, логер `stats.csv`).
- `crates/sim-cli` — консольний запуск довгих обчислень, продовження з чекпоінтів і перегляд пресетів нейромереж.
- `crates/sim-gui` — графічний інтерфейс (`eframe/egui`) з 3 вкладками: налаштування й фонові обчислення (зупинка за часом або за поколінням), 2D-візуалізатор із інспектором тварин та променями зору, та графіки статистики.
- `config.toml` — усі параметри світу, рослин, тварин, мутацій та список видів зі штрафом ситості за мозок.

> Для стиснення чекпоінтів використано `flate2` із чистим Rust-бекендом (`rust_backend`), тож проєкт не потребує C-компілятора для збірки `zstd` — зручно і на ПК, і на ноутбуці з 8 ГБ RAM.

## Встановлення Rust (якщо ще не встановлений)

У PowerShell:

```powershell
winget install Rustlang.Rustup
```

Після встановлення перезапусти термінал і перевір:

```powershell
cargo --version
```

## Команди запуску

0. Запустити графічний інтерфейс (налаштування, обчислення, 2D-візуалізація, графіки):

```powershell
cargo run --release -p sim-gui
```

1. Переглянути всі 10 пресетів нейромереж (6 одношарових і 4 двошарові Elman RNN, усі ≤ 2 000 параметрів):

```powershell
cargo run --release -p sim-cli -- presets
```

2. Запустити нову симуляцію з `config.toml`:

```powershell
cargo run --release -p sim-cli -- run --config config.toml
```

Можна задати свою папку й кількість діб:

```powershell
cargo run --release -p sim-cli -- run --config config.toml --out runs/exp1 --days 200
```

3. Продовжити з будь-якого чекпоінту:

```powershell
cargo run --release -p sim-cli -- resume --checkpoint runs/exp1/checkpoints/day_0100.bin.gz --days 100
```

4. Зберегти/використати чемпіонів (найкращих особин кожного виду):

```powershell
cargo run --release -p sim-cli -- export-champions --checkpoint runs/exp1/checkpoints/day_0100.bin.gz --out champions.bin.gz
cargo run --release -p sim-cli -- run --config config.toml --champions champions.bin.gz --elite-refill
```

Можна також повністю вимкнути поповнення прапорцем `--no-refill`.

5. Запустити тести ядра:

```powershell
cargo test
```

## Що зберігається в `runs/<name>/`

- `config.toml` — копія налаштувань цього експерименту.
- `stats.csv` — добова статистика (світло, популяція, рослини, отруєні клітинки, народження, смерті від голоду/старості, статистика кожного виду).
- `checkpoints/day_XXXX.bin.gz` — стиснені бінарні чекпоінти повного стану світу, мозків і RNG (за замовчуванням раз на добу).
