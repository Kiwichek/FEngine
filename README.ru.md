# FEngine

[English](README.md) | **Русский**

3D-движок на Rust, созданный для **симуляции робототехники и обучения ИИ / ML**:
headless-среды с физикой, сенсорами, наблюдениями, наградами и мостом `VecEnv` для
Python, которые легко векторизуются и детерминированы.

FEngine начинался как мобильный и десктопный игровой движок с редактором сцен,
плеером и экспортом. Всё это по-прежнему на месте и поддерживается, но проект
**переключает основной фокус с разработки игр на робототехнику и обучение ИИ/ML** —
обучение с подкреплением (RL), крупномасштабную симуляцию, сенсоры роботов и
headless-векторизованные среды, работающие на всех ядрах CPU без окна и без GPU.

> Статус: `0.1.0-alpha.2`. API стабилизируется, но между альфа-выпусками может
> меняться.

---

## Содержание

- [Зачем FEngine для робототехники и RL](#зачем-fengine-для-робототехники-и-rl)
- [Быстрый старт](#быстрый-старт)
- [Крейты — архитектура вкратце](#крейты--архитектура-вкратце)
- [Ядро симуляции: `fengine-sim`](#ядро-симуляции-fengine-sim)
- [Сенсоры и наблюдения](#сенсоры-и-наблюдения)
- [Эпизоды обучения с подкреплением на Luau](#эпизоды-обучения-с-подкреплением-на-luau)
- [Векторизованные среды Python: `fengine-py`](#векторизованные-среды-python-fengine-py)
- [Headless-раннер: `fengine-headless`](#headless-раннер-fengine-headless)
- [Скриптинг (Luau)](#скриптинг-luau)
- [Рендеринг: `fengine-rhi` (Vulkan / Metal)](#рендеринг-fengine-rhi-vulkan--metal)
- [Физика (Rapier3D)](#физика-rapier3d)
- [Анимации (ozz) и морф-таргеты](#анимации-ozz-и-морф-таргеты)
- [Редактор](#редактор)
- [Плеер и экспорт](#плеер-и-экспорт)
- [Виртуальная файловая система и горячая перезагрузка](#виртуальная-файловая-система-и-горячая-перезагрузка)
- [Аудио и UI](#аудио-и-ui)
- [Примеры](#примеры)
- [Документация](#документация)
- [Тулчейн и офлайн-сборка](#тулчейн-и-офлайн-сборка)
- [Лицензия](#лицензия)

---

## Зачем FEngine для робототехники и RL

- **Headless по самой своей архитектуре.** Весь тик мира — Luau-скрипты, сэмплирование
  анимаций, физика Rapier3D и синхронизация трансформов — живёт в `fengine-sim`,
  который **не** зависит от `winit`, `ash`/Vulkan, Metal, `egui` и аудио. Трейнинг-воркеры
  не тянут за собой оконную систему и GPU-драйвер.
- **Одна симуляция, два фронтенда.** Оконный рантайм (`fengine-core`) вызывает тот же
  `World::step(dt)`, так что редактор и плеер показывают ровно то, на чём учится ваша
  политика.
- **Простое распараллеливание и детерминизм.** `Scenario` один раз загружает и
  валидирует сцену со скриптами и создаёт любое количество независимых `World`.
  `World` — `Send`, `Scenario` — `Send + Sync`, глобального состояния между
  экземплярами нет.
- **Пространство наблюдений «как у робота».** Встроенные `RaycastSensorComponent`
  (лидар-веер по Rapier3D) и `StateExtractorComponent` (поза, скорости, вектор до цели)
  упаковываются в плоский `Vec<f32>` / numpy-массив `float32`.
- **Стандартные примитивы RL-цикла.** `reset_episode()` / `on_reset()`,
  `apply_action(actions)`, `add_reward(value)`, `finish_episode(done)` — плюс
  автоматический сброс и дельты награды в Python-мосте.
- **Domain randomization — это просто скрипт.** Luau умеет двигать узлы
  (`engine.set_translation`) и задавать скорости (`engine.set_velocity`) при каждом
  сбросе эпизода — ровно то, что нужно для DR.
- **Быстро на малых сценах.** Никаких накладных расходов сцен-графа вне симуляции,
  фиксированный шаг `FIXED_DT = 1/60 s`, и всё тот же `World::advance()`, который
  используется в тестах и в Python-мосте.

## Быстрый старт

```powershell
# 1) Опционально: портативный тулчейн в .toolchain/ (Rust + Android SDK/NDK + JDK + Gradle + MinGW)
powershell -ExecutionPolicy Bypass -File .\tools\setup_toolchain.ps1
. .\tools\env.ps1

# 2) Запустить редактор
cargo run -p fengine-editor --offline

# 3) Запустить оконный sandbox (физика + Luau + телеметрия на egui)
cargo run -p sandbox --offline

# 4) Симулировать 100 независимых миров по 600 шагов, headless, на всех ядрах CPU
cargo run -p fengine-headless --release --offline -- --instances 100 --steps 600

# 5) Прогнать сохранённую сцену + скрипт без окна
cargo run -p fengine-headless --release --offline -- `
  --scene scenes\main.fscene.json --script scripts\main.luau `
  --instances 100 --steps 1000 --threads 8

# 6) Собрать Python-расширение (VecEnv)
cd crates\fengine-py
maturin build --release --out dist
pip install --force-reinstall dist\fengine-*.whl
```

Короткая проверка из Python (из корня репозитория):

```python
import fengine  # имя скомпилированного модуля

env = fengine.VecEnv("examples/rl-project/project.fproj", num_envs=64)
obs = env.reset()                                  # float32 (64, obs_dim)
obs, rewards, dones = env.step(actions)            # actions: float32 (64, action_dim)
```

Полное прохождение по редактору — в [docs/QUICKSTART.md](docs/QUICKSTART.md), пайплайн
анимаций — в [docs/OZZ_ANIMATION.md](docs/OZZ_ANIMATION.md).

---

## Крейты — архитектура вкратце

Воркспейс (корневой `Cargo.toml`) содержит **12 крейтов** плюс примеры. Все сторонние
зависимости вендорены офлайн в `libs/` и подключаются через `.cargo/config.toml`
(`[source.vendored-sources]`, каталог `libs`).

| Крейт | Уровень | Что делает |
| --- | --- | --- |
| `fengine-math` | ядро | Реэкспорт `glam`, `Transform` (перенос/поворот/масштаб), помощники для углов Эйлера, serde. |
| `fengine-vfs` | ядро | Виртуальная ФС (`vfs`), манифест проекта `.fproj` (`FEngineProject`), классификация ассетов, `HotReloadWatcher` (notify), чтение через mmap. |
| `fengine-script` | ядро | Luau на `mlua` (`luau` + `serde` + `send`), `ScriptEngine`, песочница и лимиты, API `engine.*`, очередь команд сцены. |
| `fengine-scene` | ядро | `SceneWorld` (граф узлов на slotmap), компоненты (mesh, light, physics, sensors, skeleton), загрузка/сохранение `.fscene.json`, импорт glTF, генерация мешей, ozz-плеер, бейкер glTF→ozz, сборка палитры скиннинга. |
| `fengine-sim` | **ядро симуляции** | Headless `World` + `Scenario`: скрипты → анимации → физика → синхронизация трансформов. Ни окна, ни GPU, ни аудио. |
| `fengine-rhi` | рендер | Интерфейс GPU: Vulkan (`ash` + `ash-window`) на Windows/Android/Linux, Metal (`objc2-metal`) на macOS/iOS, трансляция WGSL→SPIR-V/MSL через `naga`, scene pass (PBR-подобное освещение, скиннинг, морф-таргеты), проход egui. |
| `fengine-ui` | рендер | `UiSystem` поверх `egui::Context` + `egui-winit`: отдаёт тесселированные примитивы и дельты текстур в RHI. |
| `fengine-audio` | рантайм | `AudioEngine` на `kira` с бесшумной заглушкой, если звукового устройства нет. |
| `fengine-core` | рантайм | Окно/цикл событий (`winit`), `EngineContext`, `GameCallbacks`, логгер движка, кадровый цикл, ведущий `fengine_sim::World`. |
| `fengine-editor` | инструмент | Редактор сцен: док-панели, вьюпорт, инспектор, браузер ассетов, стек команд (undo/redo), журнал, нод-граф, аудио-контекст, диалоги экспорта. |
| `fengine-player` | инструмент | Рантайм экспортированной игры: грузит папку проекта (`.fproj` + сцена + скрипт + ассеты), гоняет ту же симуляцию, рендерит через RHI. Собирается как `cdylib`/`staticlib`/`rlib`. |
| `fengine-py` | **мост к ИИ/ML** | Расширение PyO3 + rust-numpy (`import fengine`) с параллельным `VecEnv` поверх `fengine-sim` и rayon. |

Примеры в воркспейсе: `examples/sandbox` (бинарник `sandbox`), `examples/headless`
(бинарник `fengine-headless`). `examples/rl-project` — папка проекта (`.fproj`, сцена,
Luau-скрипт), используемая демо Python-моста.

Направление зависимостей (без циклов):

```
fengine-math ─┬─> fengine-scene ─┬─> fengine-sim ─┬─> fengine-py
              │                  │               │
              │                  ├─> fengine-rhi │
              │                  ├─> fengine-script
              └─> fengine-vfs    ├─> fengine-audio
                                  ├─> fengine-ui
                                  └─> fengine-core ─┬─> fengine-editor
                                                     └─> fengine-player
```

Ключевое правило, которое обеспечивает разбиение на крейты: `fengine-sim` не должен
зависеть от окон, GPU-API, UI и аудио, потому что всё, что добавлено туда, попадает в
каждый headless-воркер обучения.

---

## Ядро симуляции: `fengine-sim`

```rust
use fengine_sim::{Scenario, World, FIXED_DT};

let mut scenario = Scenario::from_scene_file("scenes/main.fscene.json")?;
scenario.add_script_file("scripts/main.luau")?;

let mut world = scenario.spawn()?; // свежая, независимая копия
world.step(FIXED_DT);              // скрипты -> анимации -> физика
world.advance(1.0, FIXED_DT);      // 60 фиксированных шагов
```

- `World::step(dt)` выполняет: Luau (`on_update`) → применение команд скрипта →
  сэмплирование анимаций → шаг физики Rapier3D → синхронизацию трансформов. `dt`
  должен быть конечным и `> 0`, иначе шаг отклоняется (`StepReport::rejected`).
- `World::advance(seconds, dt)` повторяет фиксированные шаги и возвращает их число.
- `World` выставляет `scene`, `script`, `physics_paused` и `scripts_paused` — то же
  состояние, которым управляют редактор и плеер через `EngineContext`.
- `World::tick()` / `World::elapsed()` сбрасываются при `reset_episode()`.
- `FIXED_DT` равен `1.0 / 60.0`; редактор, плеер и headless-раннер используют одну и
  ту же функцию шага.

## Сенсоры и наблюдения

Два сенсорных компонента можно повесить на любой узел сцены. Оба создаются и
редактируются в инспекторе редактора (`+ Add Component`), сериализуются в JSON сцены
и читаются `fengine-sim`:

- **`RaycastSensorComponent`** — горизонтальный веер лучей Rapier3D (2D-лидар). Поля:
  `ray_count` (1..=256, по умолчанию 9), `fov_degrees` (0..=360, по умолчанию 120),
  `max_distance` (по умолчанию 10), `yaw_degrees`, `pitch_degrees`, `origin_offset`.
  Локальный «вперёд» — это `-Z`; собственное твёрдое тело узла исключается из запроса,
  поэтому лидар и шасси робота могут жить на одном узле. Промахи возвращают
  `max_distance`. Вьюпорт редактора рисует каждый луч и точку попадания в реальном
  времени, а инспектор показывает числовой предпросмотр.
- **`StateExtractorComponent`** — упаковывает мировую позицию (3), кватернион
  поворота в мире (4), линейную скорость (3), угловую скорость (3) и, опционально,
  относительный вектор + расстояние до целевого узла (4) в плоский `Vec<f32>`.
  Каждый блок можно включить или выключить (`position`, `rotation`,
  `linear_velocity`, `angular_velocity`, `target`).

Чтение наблюдений после `step`:

```rust
let obs: Vec<f32> = world.observe(robot_node); // значения state extractor + дистанции лидара
let all: Vec<f32> = world.observe_all();       // все включённые узлы с сенсорами, в порядке сцены
```

Раскладка по узлу: `[значения state extractor..., дистанции лучей...]` (точный порядок
состояний — в `fengine_scene::StateExtractorComponent`). Выключенный узел наблюдения не
даёт; отсутствующая цель даёт четыре нуля, чтобы размер вектора оставался стабильным
между эпизодами.

Валидация сенсоров явная: `fengine_scene::validate_raycast_sensor` отклоняет
параметры вне диапазонов, а `SceneWorld::raycast_sensor` возвращает
`Vec<RaycastSensorRay>` (начало, направление, дистанция, попадание) для визуализации.

## Эпизоды обучения с подкреплением на Luau

Luau-скрипты управляют циклом обучения через привычные RL-понятия:

| Lua | Смысл |
| --- | --- |
| `on_reset()` | Вызывается из `World::reset_episode()` после возврата сцены к начальному снапшоту — сбросьте состояние скрипта и/или рандомизируйте препятствия. |
| `apply_action(actions)` | Вызывается из `World::apply_action(&[f32])` с массивом чисел с индексацией от 1 (газ, руль, прыжок, ...). |
| `add_reward(value)` | Накапливает награду текущего эпизода (`engine.add_reward` — та же функция). |
| `finish_episode(done)` | Помечает эпизод завершённым (`done` по умолчанию `true`; также `engine.finish_episode`). |
| `engine.set_translation(name, x, y, z)` | Телепортирует первый узел с этим именем (вместе с твёрдым телом; скорости динамического тела обнуляются). |
| `engine.set_velocity(name, vx, vy, vz)` | Задаёт линейную скорость динамического твёрдого тела (газ / руление). |
| `engine.log(message)` | Пишет в буфер лога скрипта (ограниченный, строка обрезается). |
| `engine.version` | Строка версии движка. |

```lua
-- scripts/drive.luau
local steps_in_episode = 0

function on_reset()
    steps_in_episode = 0
    -- domain randomization: переносим препятствие в случайную полосу
    engine.set_translation("Obstacle", math.random(-4, 4), 0.5, -8)
end

function apply_action(actions)
    -- actions = { газ, руль, прыжок } из нейросети
    engine.set_velocity("Car", actions[1] * 10.0, 0.0, actions[2] * 10.0)
end

function on_update(dt)
    steps_in_episode += 1
    add_reward(0.01) -- награда за выживание
    if steps_in_episode >= 600 then
        finish_episode(true)
    end
end
```

```rust
let mut world = scenario.spawn()?;
loop {
    world.reset_episode();                          // снапшот сцены + on_reset()
    while !world.done() {
        let action = policy(world.observe(robot));  // например [газ, руль, прыжок]
        world.apply_action(&action);                // -> apply_action(actions)
        world.step(FIXED_DT);
    }
    let episode_reward = world.reward();
}
```

`World::reset_episode()` восстанавливает снапшот сцены, снятый при создании мира (или
через `World::capture_initial_state()`), откатывает `tick()` / `elapsed()`, очищает
награду и `done`, затем вызывает `on_reset()`. Команды сцены, выданные из Lua,
применяются сразу в `apply_action` / `reset_episode` и в конце фазы скриптов каждого
`step`.

## Векторизованные среды Python: `fengine-py`

`fengine-py` — расширение PyO3 + rust-numpy (собирается [maturin](https://www.maturin.rs/)),
которое превращает проект в векторизованную RL-среду. Имя скомпилированного модуля —
`fengine`.

```powershell
cd crates\fengine-py
maturin build --release --out dist
pip install --force-reinstall dist\fengine-*.whl
# или в виртуальном окружении: maturin develop --release
```

```python
import fengine
import numpy as np

env = fengine.VecEnv("examples/rl-project/project.fproj", num_envs=64)
obs = env.reset()                              # float32 (num_envs, obs_dim)
obs, rewards, dones = env.step(actions)        # actions: float32 (num_envs, action_dim)
```

- Манифест `.fproj` читается один раз; его сцена и входной скрипт валидируются и
  превращаются в `Scenario`, после чего создаются `num_envs` независимых миров.
- `step(actions)` освобождает GIL и шагает пул параллельно через rayon. Каждая строка
  уходит в Luau `apply_action(actions)`; `rewards` — награда, собранная за этот шаг
  (дельта `add_reward`); `dones` — результат `finish_episode(...)`. Завершённые миры
  сбрасываются автоматически (`reset_episode()` → `on_reset()`); возвращённое
  наблюдение — первое наблюдение нового эпизода.
- Результаты возвращаются как numpy-массивы (`float32` / `bool`); буфер наблюдений
  только решейпится, без повторного копирования.
- Также доступны: `env.reset()`, `env.observe()`, `env.num_envs`, `env.obs_dim`,
  `env.action_dim`, `env.dt`.
- Если сцена даёт 0 наблюдений, поднимается `ValueError` — добавьте
  `RaycastSensorComponent` и/или `StateExtractorComponent` на наблюдаемые узлы.
- Демо: `examples/rl-project` (машинка + препятствие + лидар/state extractor + RL-скрипт)
  и `crates/fengine-py/examples/random_rollout.py`.
- Требования к сборке: Python 3.9+ с заголовками разработки, тулчейн Rust, `maturin`
  (`pip install maturin`). Дополнительные крейты (pyo3, numpy, rayon и их зависимости)
  вендорены в `libs/`, как и весь остальной воркспейс.

## Headless-раннер: `fengine-headless`

`examples/headless` — бинарник для пакетной симуляции и CI:

```text
cargo run -p fengine-headless --release --offline -- --instances 100 --steps 600
cargo run -p fengine-headless --release --offline -- --scene scenes\main.fscene.json --script scripts\main.luau

OPTIONS:
    --scene <PATH>       Scene JSON file saved by the Editor (default: built-in demo scene)
    --script <PATH>      Luau entry script (default: built-in demo script)
    --instances <N>      Independent worlds to simulate (default: 1)
    --steps <N>          Simulation steps per world (default: 600)
    --dt <SECONDS>       Fixed timestep in seconds (default: 0.016666668)
    --threads <N>        Worker threads (default: logical CPU count)
    -h, --help           Show this help
```

Раннер печатает время выполнения, пропускную способность, множитель реального
времени и проверяет, что все экземпляры заканчивают с одинаковым дайджестом состояния
(проверка детерминизма).

---

## Скриптинг (Luau)

- Рантайм: `mlua` с Luau (фичи `luau`, `serialize`, `send`). Лимиты песочницы:
  исходник скрипта не больше 1 МиБ, память 64 МиБ, контроль по числу прерываний
  (watchdog), ограниченные строки лога.
- Хуки жизненного цикла: `on_init()`, `on_update(dt)`, а также RL-хуки `on_reset()` и
  `apply_action(actions)`.
- API движка: `engine.log`, `engine.version`, `engine.add_reward`,
  `engine.finish_episode`, `engine.set_translation`, `engine.set_velocity`.
- Мутация сцены отложенная: скрипт складывает `ScriptCommand`, которые симуляция
  применяет одним батчем (никакой реентерабельности в `SceneWorld` из Lua).
- Файлы скриптов — `*.luau` (`.lua` тоже принимается браузером ассетов).

## Рендеринг: `fengine-rhi` (Vulkan / Metal)

- **Бэкенды:** Vulkan через `ash` + `ash-window` на Windows / Android / Linux;
  Metal через `objc2-metal` на macOS / iOS. Шейдеры пишутся на WGSL и транслируются
  `naga` (WGSL на входе, SPIR-V для Vulkan и MSL для Metal на выходе).
- **Scene pass:** один меш-пайплайн с per-frame uniform-буфером (направление и цвет
  направленного света, позиция/радиус/цвет точечного света, ambient), точечное и
  направленное освещение с простым тонмаппингом, per-frame буфер палитры скиннинга и
  буфер весов морфов, а также per-mesh буфер дельт морфов.
- **GPU-скиннинг:** до `MAX_SCENE_SKIN_INFLUENCES = 16` влияний скелета на вершину (все
  четыре набора glTF `JOINTS_n`/`WEIGHTS_n`). `SceneVertex` несёт 12 атрибутов. Палитры
  считаются как `mesh_from_skeleton * ozz_model_matrix[joint] * inverse_bind_matrix`,
  не более `MAX_SCENE_SKIN_MATRICES = 16 384` матриц на кадр.
- **Морф-таргеты:** любое число морф-таргетов glTF; per-frame веса ограничены
  `MAX_SCENE_MORPH_WEIGHTS = 8 192` float. Вершинный шейдер суммирует
  `weight_i * delta_i` до скиннинга. Веса морфов можно задавать и через
  `MeshRendererComponent::morph_weights`.
- **UI-проход:** примитивы, текстуры и вершинные/индексные буферы egui загружаются и
  рисуются тем же RHI; 3D-вьюпорт выставляется как текстура (`VIEWPORT_TEXTURE_ID`),
  чтобы редактор мог докать его внутрь UI.
- **Отладочные линии:** `DebugLineList` в данных кадра сцены (используется для скелетов и
  визуализации лучей лидара).
- Диапазоны в данных отрисовки валидируются перед записью команд
  (`validate_draw_data`), поэтому плохая сцена не приведёт к чтению за пределами
  GPU-буферов.

## Физика (Rapier3D)

- `PhysicsComponent` на узле — `body_type` (`Dynamic` / `Static` / `Kinematic`),
  `half_extents` (коллайдер-бокс), `restitution`, `friction`, `initial_velocity`.
- `SceneWorld::step_physics(dt)` двигает пайплайн Rapier3D, переносит трансформы обратно
  в узлы и обновляет запросы (их использует raycast-сенсор).
- Помощники: `SceneWorld::add_dynamic_box`, `set_node_linear_velocity_by_name`,
  `set_node_translation_by_name`, доступ к `rigid_body_set` для диагностики.
- В dev-профиле `rapier3d` / `parry3d` / `nalgebra` собраны с `opt-level = 3`, поэтому
  headless-прогоны остаются пригодными к работе и без `--release`.
- Физика отделена от скриптов флагами `physics_paused` / `scripts_paused`; анимации
  продолжают идти, даже когда физика или скрипты на паузе.

## Анимации (ozz) и морф-таргеты

- Рантайм: `ozz-animation-rs` 0.11.0 (`SamplingJob` + `LocalToModelJob`), вендорен в
  `libs/`. Поскольку крейт использует `std::simd`, воркспейс фиксирует
  `nightly-2025-10-14` в `rust-toolchain.toml`.
- `SkeletonComponent` хранит ссылки на внешние `.ozz`-ресурсы: `skeleton_path`,
  `animation_path`, `playback_speed`, `looping`, `playing`, `start_time` и опциональный
  `morph_animation_path` (сайдкар-клип `.morph.json`).
- `SceneWorld::load_skeletons` создаёт по одному `OzzAnimationPlayer` на компонент;
  `SceneWorld::update_animations` сэмплирует клипы, считает матрицы суставов в
  модельном пространстве и записывает сэмплированные веса морфов в подходящие узлы с
  `MeshRendererComponent` по имени.
- `SceneWorld::skin_palette(node_id, skin)` находит ближайшего предка со скелетом и
  строит палитру на кадр; отсутствующие суставы дают единичную матрицу.
- **Бейкинг без внешних инструментов:** `fengine_scene::ozz_bake::bake_gltf_to_ozz(gltf,
  out_dir)` конвертирует glTF в архивы `.ozz` (скелет/анимации) плюс клипы
  `.morph.json` (унион-сэмплирование LINEAR/STEP, CUBICSPLINE на плотной сетке 60 Гц,
  не-суставные анимированные узлы повышаются до дополнительных суставов, иерархия
  сохраняется). В браузере ассетов это действие `Bake to .ozz`.
- Безопасность ресурсов: `.ozz`-файлы проверяются как обычные файлы с лимитом 64 МиБ до
  открытия архива. Снапшоты сцены хранят пути и настройки воспроизведения; рантайм
  объекты пересоздаются после восстановления.
- Полные детали, ограничения и раскладка шейдера: [docs/OZZ_ANIMATION.md](docs/OZZ_ANIMATION.md).

## Редактор

`fengine-editor` — фронтенд для создания контента и самый быстрый способ собрать
сцену, на которой затем будет обучаться `fengine-sim` / `fengine-py`.

- **Хаб проектов:** создать проект (имя + родительская папка) или открыть существующий
  `.fproj`; для новых проектов создаётся стартовая сцена (земля, куб-герой, сфера,
  солнце).
- **Доки-панели:** World Viewer, Scene Preview (вьюпорт), Inspector, Asset Browser,
  Command Stack, Message Log, Audio Context, Node Graph (`egui_dock` + `egui-snarl`).
- **Вьюпорт:** гизмо-трансформация через `transform-gizmo-egui` (Move `W`, Rotate `E`,
  Scale `R`), живая визуализация лучей лидара, отладочные линии скелетов, выбор
  кликом.
- **Инспектор:** добавление / редактирование / удаление компонентов `Mesh Renderer`,
  `Light`, `Physics`, `Raycast Sensor`, `State Extractor` и `Skeleton (ozz)` с живым
  предпросмотром наблюдений для сенсоров — всё с undo/redo через стек команд.
- **Браузер ассетов:** текстуры, модели, скрипты, аудио, действие `Bake to .ozz` для
  моделей, разрешение путей внутри проекта с проверками на симлинки и выход за корень.
- **Горячая перезагрузка:** следит за открытым проектом; Luau-скрипты перезагружаются
  автоматически. Кнопка `Hot Reload: On` / `Retry` в верхней панели включает/выключает
  наблюдатель и показывает последнюю ошибку при наведении.
- **Диалог экспорта:** File → Export Game → Windows / Android / iOS.

## Плеер и экспорт

- `fengine-player` — рантайм экспортированной игры: грузит папку проекта
  (`project.fproj` + `default_scene` + `entry_script` + `assets_dir`), гоняет тот же
  `fengine_sim::World`, что и редактор, и рендерит через `fengine-rhi`.
- Раскладка экспорта: `<output>/windows|android|ios/<ProjectName>`.
- **Windows (`.exe`):** собирает плеер через cargo и кладёт `<ProjectName>.exe` рядом с
  `project.fproj`, `scenes/`, `assets/`, `scripts/`. Папку нужно держать целиком.
  Для движка Luau нужен C-компилятор; портативный MinGW ставится автоматически, если
  `CC`/`CXX` не заданы.
- **Android (`.apk`):** генерирует Gradle-проект и устанавливаемый APK (arm64 + x86_64,
  подписан отладочным ключом). Автоопределение тулчейна покрывает `ANDROID_HOME`,
  `ANDROID_NDK_HOME`, `JAVA_HOME`, пути Android Studio и портативные `.toolchain`;
  недостающие NDK/SDK/Gradle подтягиваются автоматически.
- **iOS:** генерирует проект XcodeGen (`project.yml`, `Info.plist`, `main.m`,
  `Resources/`, `build_ios.sh`) — собирать нужно на macOS в Xcode.
- `.toolchain/` (Rust + Android SDK/NDK + JDK + Gradle + MinGW, ~5.5 ГБ) в репозиторий
  не коммитится; восстановить его можно `tools/setup_toolchain.ps1` и `tools/env.ps1`.

## Виртуальная файловая система и горячая перезагрузка

`fengine-vfs` оборачивает `vfs` в песочницу корня проекта:

- `FEngineProject` — манифест `.fproj` в JSON: `name`, `engine_version`,
  `default_scene`, `entry_script`, `assets_dir`. `FEngineProject::create_in_dir`
  создаёт `scenes/`, `scripts/`, `assets/{models,textures,audio}`.
- `VfsManager` — классификация `AssetKind` (Scene / Model / Script / Audio / Image /
  Other), ограниченные чтения (512 МиБ на ассет, 4 096 записей в каталоге), чтение
  через mmap (`memmap2`).
- `HotReloadWatcher` — рекурсивный наблюдатель на `notify` с флагом включения и
  последней ошибкой для кнопки в верхней панели редактора.
- Безопасность путей: пути, приходящие из проекта, канонизируются и обязаны оставаться
  внутри корня проекта (симлинки не могут вывести наружу); `.fproj` должен быть
  обычным файлом, не симлинком.

## Аудио и UI

- `fengine-audio` — `AudioEngine` на `kira` (`AudioManager`, `Decibels`, `Tween`);
  мастер-громкость с NaN-безопасным ограничением. Если звукового устройства нет, движок
  деградирует до бесшумной заглушки вместо сбоя запуска.
- `fengine-ui` — `UiSystem` владеет `egui::Context` + `egui-winit::State`, пробрасывает
  оконные события и выдаёт `ClippedPrimitive` + `TexturesDelta` для RHI.

## Примеры

| Путь | Что показывает |
| --- | --- |
| `examples/sandbox` | Оконный (`fengine-core`) sandbox: ящики с физикой, Luau-скрипт-пульс, окно телеметрии на egui (FPS, число узлов, твёрдые тела, ошибки скриптов). |
| `examples/headless` | Пакетный раннер `fengine-headless`: N независимых миров, отчёт по пропускной способности и детерминизму. |
| `examples/rl-project` | Настоящая папка RL-проекта: `project.fproj`, `scenes/race.fscene.json` (машинка + препятствие + сенсоры), `scripts/drive.luau` (рандомизация на сбросе, `apply_action`, награды). Загружается Python-мостом. |
| `crates/fengine-py/examples/random_rollout.py` | Прогон случайной политики через `VecEnv` из Python. |

## Документация

- [docs/QUICKSTART.md](docs/QUICKSTART.md) — от загрузки до экспортированной игры,
  с разделом о проблемах.
- [docs/OZZ_ANIMATION.md](docs/OZZ_ANIMATION.md) — пайплайн ozz-скелетов и анимаций,
  GPU-скиннинг, морф-таргеты, бейкинг glTF→ozz, ограничения.
- [CHANGELOG.md](CHANGELOG.md) — заметки к выпускам (`0.1.0-alpha.2` добавил headless
  ядро симуляции, сенсоры/наблюдения, RL API на Luau, Python-мост и полный GPU-скиннинг).
- [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) — лицензии всего, что вендорено в
  `libs/`.

## Тулчейн и офлайн-сборка

- Канал Rust: `nightly-2025-10-14` (зафиксирован в `rust-toolchain.toml`), edition 2021.
- Офлайн: `.cargo/config.toml` перенаправляет `crates-io` на каталог `libs/`, поэтому
  `cargo ... --offline` работает без сети.
- Портативный тулчейн: `tools/setup_toolchain.ps1` + `tools/env.ps1` ставят Rust,
  JDK 17, Android SDK/NDK, Gradle и MinGW в `.toolchain/`.
- Платформы: Windows 10/11 x64 (Vulkan), Android (Vulkan), macOS / iOS (Metal). Linux
  поддерживается путём Vulkan в `fengine-rhi`.

## Лицензия

FEngine распространяется под **Apache License, Version 2.0**.

```
Copyright 2026 FEngine Team

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

Полный текст лицензии — в [LICENSE](LICENSE). Сторонние зависимости, вендоренные в
`libs/`, остаются под своими лицензиями (MIT, Apache-2.0, BSD, ISC, Unicode, ...) —
см. [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) и файлы лицензий соответствующих
крейтов.
