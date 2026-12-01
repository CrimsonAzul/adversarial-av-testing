<div align="center">

# Adversarial Testing of a Learned Driving Policy

**Can a reinforcement-learning adversary find the failures that random testing misses?**

[![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15%20CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MetaDrive](https://img.shields.io/badge/simulator-MetaDrive%200.4.3-1f6feb)](https://github.com/metadriverse/metadrive)
[![SUT](https://img.shields.io/badge/pure--RL%20driver-qualified%20on%20T1-2ea44f)](docs/QUALIFICATION.md)
[![Study](https://img.shields.io/badge/search%20study-done-2ea44f)](reports/RESULTS.md)

<img src="docs/assets/hero.gif" width="860" alt="The frozen pure-RL driver handling a hard-braking lead car, a broken-down car and a cut-in, seen from above">

<sub>The frozen driver, trained by pure reinforcement learning (<b>rl10</b>), on its three showcase scenes, seen from above at 2× speed. In each panel our car is the box in the lower middle, driving up the page.</sub>

</div>

<br>

<div align="center">

| **1.36 M** | **98.2 %** | **1.4 %** | **4 × 10 × 1,000** |
|:---:|:---:|:---:|:---:|
| parameters in the driving network | success on 495 held-out T1 scenes | crash rate on those scenes | search methods × seeds × evaluations |

</div>

---

## Overview

A learned driving policy can pass a random-testing exam and still have failures that random testing rarely hits. This capstone project measures **how efficiently different search methods find those failures**:

- a **reinforcement-learning scenario generator** (the contribution);
- **CMA-ES** and **Bayesian optimisation**, two black-box optimisers;
- **uniform random search**.

All four get exactly the same simulator budget.

The system under test is a **neural driver trained by reinforcement learning alone**: PPO from random weights in [MetaDrive](https://github.com/metadriverse/metadrive), with no teacher and no imitation.
- Ten times per second it reads 813 sensor values and chooses a lane (left, keep or right) and one of nine throttle/brake levels.
- A rule-based controller turns those choices into steering. It also brakes in emergencies and refuses lane changes into a blocked lane or into a car alongside.
- It was frozen after passing a strict, preregistered qualification gate on 28 November 2026.
- It replaced the first qualified driver, d17, an end-to-end network trained by imitation ([below](#the-earlier-driver-d17)).

Only **valid failures** count. A valid failure:
- is inside the driver's operational design domain (ODD);
- is physically plausible by construction;
- is avoidable: an independent reference driver completes the same scene;
- repeats exactly on replay.

> [!NOTE]
> The driver is the *test subject*, not the contribution. It has to be good, so that failures are rare under random testing and the comparison between search methods means something.

## Contents

- [Research questions](#research-questions)
- [How it works](#how-it-works)
- [Results so far](#results-so-far)
- [Getting started](#getting-started)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Acknowledgements](#acknowledgements)

## Research questions

| | Question | Primary measure |
|---|---|---|
| **RQ1** | **Efficiency.** At an equal number of driver evaluations, does the RL adversary find more unique valid failures than CMA-ES, BO and random? | unique valid failures per 1,000 evaluations |
| **RQ2** | **Validity.** What share of each method's failures is unavoidable (no reference driver completes the scene)? | invalid-failure fraction |
| **RQ3** | **Diversity.** How many distinct failure modes does each method find? | failure clusters and parameter-grid coverage |
| **RQ4** | **Generalisation.** Does the frozen RL generator keep its advantage on road layouts it never saw? | RL vs random on held-out map seeds |

No direction is assumed; negative or inconclusive answers are reported as such ([design](docs/DESIGN.md)).

## How it works

```mermaid
flowchart LR
    subgraph build ["1 · Build the driver"]
        direction TB
        T["PPO in MetaDrive<br/>reward: progress, safety, cornering"] -->|"31.6 M steps,<br/>no imitation"| D["Driver network + controller<br/>813 inputs → lane, throttle"]
    end
    subgraph gate ["2 · Qualify"]
        direction TB
        Q{"500 fresh scenes<br/>per tier"} -->|"T1 passed"| F["Frozen SUT<br/>rl10"]
    end
    subgraph hunt ["3 · Hunt for failures"]
        direction TB
        S["RL · CMA-ES · BO · random"] -->|"scenes θ"| E["Evaluator<br/>SUT · replay · references"]
        E -->|"severity score"| S
    end
    build --> gate --> hunt --> R["Report<br/>RQ1–RQ4"]
```

### 1 · Scenario space

Every scene is a vector **θ ∈ [0, 1]¹²** plus a map seed, decoded into one MetaDrive episode:
- three road pieces;
- 2–3 lanes, 3–4 m wide;
- background traffic;
- one scripted event: a **lead car braking hard**, a **broken-down car**, or a **cut-in**, with its timing, distance and intensity.

Ranges are bounded to plausible values, so no scene needs filtering afterwards ([parameters](docs/SCENARIO_SPACE.md)).

| Tier | Road pieces | Traffic density | Events |
|---|---|---|---|
| **T1** | straight, curve | 0 – 0.10 | lead brake, obstacle |
| **T2** | + on/off-ramps | 0 – 0.15 | + cut-in |
| **T3** | + crossroads, T-junctions, roundabouts | 0 – 0.20 | all three |

### 2 · The driver

<details>
<summary><b>Inputs, network, controller, reward and training</b> (click to expand)</summary>
<br>

**Inputs: 813 values in [0, 1], plus their change over the last 0.2 s.**
- 720-beam lidar (100 m);
- 24-beam road-edge and 24-beam lane-line detectors;
- the 4 nearest vehicles;
- navigation;
- ego state;
- a 13-value lane model: the lane centre up to 40 m ahead, the lane width and the neighbouring lanes, as a lane-detection camera reports it.

**Network: the PPO policy.**
- A 3 × 512 trunk on 1,626 inputs: the 813 values and their change over the last 0.2 s.
- Two heads: **lane** (left / keep / right) and **throttle/brake** as one of 9 levels.
- 1,364,492 parameters. A value network of the same size is used only in training.

**Controller.** The network never steers; this layer does, from its choices. It is the layer the imitation drivers d8–d13 drove through.
- PID steering along the route, towards the lane the network chose.
- Emergency braking below 2.5 s to collision, and predictive braking for vehicles crossing its path within 3 s.
- Lane-change guards. A change is replaced by "keep" when the target lane holds a stopped object nearer than its own lane's, or when moving over would meet a car alongside.
- The side guard expects a change to take 1.5 s. The original 3 s let the driver change lanes into a car it was passing (corrected before qualification; [log](docs/LOG.md), 27 November).

**Reward**, per step:
- **Progress:** 1 point per metre along the route, counted up to 60 km/h and scaled by lane centring.
- **Outcomes:** −10 for a collision or leaving the road, −30 for getting stuck or timing out, +20 for arriving.
- **Standing still:** a cost when the path is clear, growing with brake pressure.
- **Passing:** a small reward for moving towards a free lane while a stopped object blocks the ego's own.
- **Cornering:** a cost of 0.1 per m/s² of lateral acceleration above 5 m/s² on curves.

**Training: PPO on T1 scenes**, 6 simulators in parallel, three runs in a chain:
- **rl9:** from random weights, through a 7-lesson curriculum, from an empty road to the full scene mix, to its best validation at 16.0 M steps.
- **rl9ft:** fine-tuned at a fixed learning rate of 3·10⁻⁵, to its best at 20.0 M.
- **rl10:** the same, with the cornering cost added, to the frozen 31.6 M checkpoint.
- About 36 h of training on laptop CPUs, plus validation.

The eleven pure-RL runs before it are in the [log](docs/LOG.md). End-to-end steering never got past an obstacle (rl1–rl5). A lane command with a controller did (rl6 on). A discrete lane choice stopped the command hovering at its threshold (rl9).
</details>

<p align="center"><img src="docs/assets/training_curve_rl.png" width="720" alt="T1 validation success of the pure-RL driver over 31.6 million PPO steps, rising from 80.5 % to 97–97.5 %, and 98 % for the frozen checkpoint with the side-guard fix"></p>

<details id="the-earlier-driver-d17">
<summary><b>The earlier driver, d17</b>: imitation learning, qualified 10 November, replaced 28 November</summary>
<br>

d17 was an **end-to-end network** that steered the car itself, trained by imitating a privileged rule-based teacher.
- **Network:** a 3 × 512 SiLU trunk with heads for lane intent and 9 throttle levels, plus a 2 × 256 steering network. 1,470,735 parameters, whose outputs drove the car directly.
- **Teacher:** MetaDrive's IDM at a 60 km/h cruise, passing stopped objects, with PD steering and the same emergency and predictive braking. It read the true map and every vehicle's exact state.
- **Training:** DAgger, 13 rounds of 600 episodes over all three tiers. 1.4 M aggregated samples, round 11 kept, 11.6 h on a laptop CPU.
- **Qualification:** T1 in attempt 3 at 99.4 %. The author then set out to replace it with a driver trained by reinforcement learning alone, which attempt 4 did.

Its model stays in `runs/driver/d17/` (SHA-256 `ec548f5347f8…`).

<p align="center"><img src="docs/assets/training_curve.png" width="720" alt="Validation success of d17 per DAgger round for T1, T2 and T3"></p>
</details>

### 3 · Qualification gate

The gate was preregistered before any training. Each attempt draws **500 fresh scenes per tier** from a map pool reserved for exams. The scene list is fingerprinted before the first episode, and each tier is tried hardest first: **T3 → T2 → T1**. The first tier passed becomes the ODD, and the driver file is frozen by its hash.

| Pass condition | Threshold |
|---|---|
| success on scenes some reference driver completes | ≥ 98 % |
| 95 % Wilson lower bound on that success rate | ≥ 0.96 |
| collision or off-road rate | ≤ 2 % |

### 4 · Search methods: equal budget, shared objective

| Method | How it proposes scenes | Settings |
|---|---|---|
| **Random** | uniform θ: exactly the qualification distribution | none |
| **CMA-ES** | evolution strategy on the severity score | population 12, σ₀ = 0.3, restarts on stagnation |
| **Bayesian optimisation** | Gaussian process + expected improvement | Matérn 5/2, 20 initial points, ≤ 400 points, kriging-believer batches |
| **RL adversary** ⭐ | PPO generator conditioned on coverage and search history | reward: severity + novelty bonus − penalty for unavoidable scenes |

All four maximise the same **bounded severity score**: 1 for a valid failure, otherwise near-miss shaping from the minimum time-to-collision and route completion. One evaluation is one episode of the driver. Each method gets **1,000 evaluations per run** and **10 seeds**.

### 5 · What counts as a failure

```mermaid
flowchart TD
    P["Proposed scene θ"] --> A["Driver episode"]
    A -->|success| OK["No failure<br/>score = near-miss shaping"]
    A -->|"collision · off-road · stuck 10 s"| B["Replay the driver"]
    B --> C["Reference drivers: 60 km/h IDM,<br/>cautious IDM, MetaDrive expert"]
    C -->|"one completes it"| V["✅ Valid failure<br/>counts as a discovery"]
    C -->|"none completes it"| U["Unavoidable<br/>reported for RQ2, never a discovery"]
```

Every episode starts from an identical simulator state (environment v3), so a replay repeats its episode exactly and a failure never depends on what ran before it.

## Results so far

### Qualification: attempt 4, 28 November 2026 (the pure-RL driver)

| Tier | Solvable scenes | Success | Wilson 95 % LB | Crash rate | Verdict |
|---|---:|---:|---:|---:|:---:|
| **T1 (easy)** | **495** | **98.2 %** | **0.966** | **1.4 %** | ✅ **ODD** |

- **Failures:** 3 collisions, 4 off-road exits and 2 stuck.
- **Margin:** it passed by one scene; 485 of 495 would have failed.
- **T2 and T3 were not attempted.** The driver trained on T1 only, and the frozen checkpoint scored 86 % on T2 and 58 % on T3 in validation.
- **Development estimate:** 99.0 % on the 498 solvable scenes of the failed attempt-1 panel. That was the best of four variants measured there, which is why it came out about a point high.

**Earlier, attempt 3, 10 November 2026 (d17):** T3 90.1 % ❌, T2 96.7 % ❌, **T1 99.4 % ✅**. Full history: [QUALIFICATION.md](docs/QUALIFICATION.md).

### Adversarial search

All 40 runs (4 methods × 10 seeds × 1,000 evaluations) ran on T1 against the frozen pure-RL driver, about 19.5 h of compute. Every failure the driver showed repeated exactly on replay. The table gives means over the 10 seeds; per-seed values are in [RESULTS.md](reports/RESULTS.md), rebuilt from the per-episode logs by `scripts.report`.

| Method | Unique valid failures per 1,000 evaluations | vs random (95 % CI) | Unavoidable share (RQ2) | Failure-cell entropy (RQ3) |
|---|---:|---:|---:|---:|
| **RL adversary** | **53.1** | **+28.7** [23.6, 34.2] | 8.3 % | **5.70 bits** |
| CMA-ES | 39.7 | +15.3 [10.2, 20.0] | 7.0 % | 5.27 bits |
| Random | 24.4 | – | 5.6 % | 4.58 bits |
| Bayesian optimisation | 13.0 | −11.4 [−15.9, −6.5] | 4.5 % | 2.81 bits |

- **RQ1, efficiency.** The RL adversary finds the most distinct failures.
  - **The preregistered primary contrast** compares it with the best baseline, CMA-ES, on unique valid failures per 1,000 evaluations: **+13.4 [5.8, 21.7]**, ahead in 9 of 10 seeds.
  - It starts slower, because it learns from its own results: it is behind CMA-ES at 250 evaluations and level at 500.
  - That is why the secondary measure, the area under the discovery curve, is **+1.48 [−2.64, 6.53]: inconclusive**. That measure rewards early finds.
- **RQ2, validity.** Few failures are unavoidable for any method. The RL adversary proposes slightly more of them (8.3 %), despite its penalty for doing so.
- **RQ3, diversity.** The RL adversary's failures spread over the most parameter cells. Bayesian optimisation finds many failures but keeps returning to the same few kinds.
- **RQ4, generalisation.** Frozen after each search run, the RL generator was matched against random search on 300 scenes of held-out map seeds:
  - **21.6 against 6.8 unique failures**, a difference of **+14.8 [12.7, 16.9]**, ahead in 10 of 10 seeds.
  - Its share of unavoidable scenes was 10.9 % against random's 7.1 %.

<p align="center"><img src="reports/discovery.png" width="720" alt="Discovery curves of unique valid failure cells over 1,000 SUT evaluations for every seed of the four methods: RL highest at the end, then CMA-ES, random and Bayesian optimisation"></p>

The intervals are 95 % bootstrap intervals over the 10 matched seeds.

## Getting started

**Requirements:** Windows, Python 3.11, CPU only. The numbers above were measured on an Intel i7-11370H laptop (4 cores) with 16 GB of RAM.

```powershell
git clone https://github.com/CrimsonAzul/adversarial-av-testing.git
cd adversarial-av-testing
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pytest -q          # 109 tests, including real-simulator replay tests
```

**Pipeline commands:**

```powershell
# 1. train the driver: pure RL (PPO) in three runs, ~36 h in all; each resumes with the same command
.\.venv\Scripts\python.exe -m scripts.train_rl --name rl9 --tiers T1 --actions discrete --hours 200
.\.venv\Scripts\python.exe -m scripts.train_rl --name rl9ft --tiers T1 --actions discrete --init rl9 --init-model best --lr 3e-5 --hours 200 --no-stop
.\.venv\Scripts\python.exe -m scripts.train_rl --name rl10 --tiers T1 --actions discrete --init rl9ft --init-model best --lr 3e-5 --reward progress_corner --hours 200 --no-stop
# record the side guard's 1.5 s lane-change time in the 31.6 M checkpoint's controller settings
.\.venv\Scripts\python.exe -c "import torch, json, zipfile; from avtest.tactical import CONTROLLER_ENTRY, copy_with_controller; src = r'runs\driver\rl10\checkpoints\steps_0031627632.zip'; copy_with_controller(src, r'runs\driver\rl10\rl10_31M_guard1.5.zip', {**json.loads(zipfile.ZipFile(src).read(CONTROLLER_ENTRY)), 'guard_change_s': 1.5})"

# 2. qualification gate: freezes the first tier passed (default order T3 → T2 → T1)
.\.venv\Scripts\python.exe -m scripts.qualify --model runs\driver\rl10\rl10_31M_guard1.5.zip --attempt 4 --tiers T1 --workers 8

# 3. search runs for RQ1–RQ3 (all methods × seeds, resumable sessions)
.\.venv\Scripts\python.exe -m scripts.run_search --hours 8

# 4. RQ4 and the report
.\.venv\Scripts\python.exe -m scripts.rq4
.\.venv\Scripts\python.exe -m scripts.report
```

Every long job resumes when you run the same command again. Create a `PAUSE` file in its output folder to stop at the next safe point, or `STOP` to stop at once. Step-by-step notes are in the [runbook](docs/RUNBOOK.md).

> [!NOTE]
> Model files (`*.zip`) are not stored in the repository. The frozen driver's SHA-256 and settings are in [`models/QUALIFIED.json`](models/QUALIFIED.json), and every search run checks `models/sut.zip` against them before it starts. A model file rebuilt with the commands above has the same weights and settings, but not the same hash: zip files record when they were written.

## Repository layout

```text
avtest/
├── scenario.py      θ ∈ [0,1]^12 → MetaDrive scene (roads, lanes, traffic, one scripted event)
├── sim.py           environment: events, lane model, telemetry, outcomes (v3: repeatable episodes)
├── policy.py        driver networks: PureRLModel (the PPO policy) and EndToEndModel (d17), frame history
├── pure_rl.py       pure-RL training environment: rewards, curriculum lessons
├── tactical.py      the controller (steering, emergency and predictive braking, lane-change guards) and teachers
├── drivers.py       the frozen SUT and the reference drivers (60 km/h IDM, cautious IDM, expert)
├── evaluate.py      parallel evaluator: SUT episode, replay, references → one record per scene
├── severity.py      the shared objective every search method maximises
├── adversaries/     random · CMA-ES · Bayesian optimisation · RL (PPO scenario generator)
├── search.py        resumable search run with an exact evaluation budget
├── stats.py         discovery curves, unique failure cells, bootstrap and Wilson intervals
├── recording.py     top-down GIF and keyframe recordings
├── seeds.py         disjoint map-seed splits: training, validation, qualification, search, held-out
├── records.py       append-only episode records, hashes and control files
├── finetune.py      PPO fine-tuning of the driver (tried, not adopted)
└── progress.py      validation panel, showcase recordings, progress charts
scripts/             train_rl · qualify · run_search · rq4 · report · evaluate_controller · pretrain_bc ·
                     watch_driver · inspect_scenario · calibrate_references · train_driver · finetune_rl
tests/               109 tests: seeds, scenario decoding, severity and statistics; real-simulator episodes
                     and replays; the controller; the drivers' networks, rewards and training;
                     search ledgers, pause and resume
docs/                design, scenario space, runbook, decision log, qualification record
```

## Documentation

| Document | What it covers |
|---|---|
| [DESIGN.md](docs/DESIGN.md) | thesis claim, research questions, ODD, qualification gate, driver, search methods, statistics, integrity rules |
| [SCENARIO_SPACE.md](docs/SCENARIO_SPACE.md) | the 12 scene parameters, their ranges and the outcome definitions |
| [RUNBOOK.md](docs/RUNBOOK.md) | what to run, in which order, and how long it takes |
| [LOG.md](docs/LOG.md) | dated decision log: every run, result and change, including what did not work |
| [QUALIFICATION.md](docs/QUALIFICATION.md) | every qualification attempt and verdict |

## Acknowledgements

- [MetaDrive](https://github.com/metadriverse/metadrive): the driving simulator, its IDM traffic and its bundled expert driver.
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3): PPO for the RL scenario generator.
- [pycma](https://github.com/CMA-ES/pycma) and [scikit-learn](https://scikit-learn.org/): CMA-ES and the Gaussian process behind Bayesian optimisation.

<sub>Simulator outcomes do not establish real-world safety.</sub>
