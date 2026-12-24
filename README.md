# DNR Power Solution

Distribution network reconfiguration (DNR) with an improved PPO algorithm and a
loop-based Mixture-of-Experts policy. Accepts canonical CSV datasets or an Excel
workbook with `bus`, `branch`, and `config` sheets, validates the data against a
canonical schema, and reconfigures it to reduce losses while keeping voltages
inside 0.95–1.05 pu. OpenDSS files can be imported separately with
`dnr.io.dss_io.load_dss`.
Every result is verified by an internal power-flow solver and audited against
an independent reference, with the optimality gap reported explicitly.

The design follows the reference document in `reference/` (28 algorithms, ALG 1–28).
Import direction is strictly downward: schema ← io ← solvers/env ← models/training;
audit/report consume public interfaces only; the service layer is imported by nothing.

## Layout

| Path | Responsibility |
|---|---|
| `dnr/schema/` | GraphData/NetworkMeta, canonical CSV schema + aliases, physical validation (ALG 1–3) |
| `dnr/io/` | Source readers (CSV, pandapower, OpenDSS) and load profiles |
| `dnr/solvers/` | SolverBackend protocol, BFS sweep oracle, pandapower/DSS backends, parity gate (ALG 4–6) |
| `dnr/env/` | GraphDNREnv: actions, radiality, reward, voltage band (ALG 5, 7, 8) |
| `dnr/models/` | Encoders, loop-gated MoE policy, tie scorer, head re-init (ALG 9, 10, 22) |
| `dnr/training/` | PPO/GAE, replay, BC warm start, curriculum, frozen eval + archive (ALG 11–16) |
| `dnr/audit/` | MILP reference, SA reference, attribution fingerprints (ALG 17–19) |
| `dnr/report/` | Complexity profiler, report builder, plots (ALG 23) |
| `dnr/service/` | FastAPI job API, async worker, upload UI (ALG 20, 21, 24, 25) |
| `dnr/cli.py` | `dnr-validate` / `dnr-solve` / `dnr-train` / `dnr-bench` |
| `configs/arms/` | Ablation arms A1–A3, B1–B2, R0 (ALG 28) |
| `tests/` | Fixtures for 33/69-bus CSV and one DSS case |
| `data/` | Canonical datasets (ieee33, ieee69, …) |

## Quick start (local)

```
pip install -e .[dev]
pytest
dnr serve --host 0.0.0.0 --port 8000
```

## CLI

For Excel input, use one `.xlsx` workbook with sheets named `bus`, `branch`,
and `config`. The required columns match the canonical CSV schema. Download
`network_template.xlsx` from the web UI for a blank workbook template.

```
dnr-validate data/ieee33
dnr-solve data/ieee69 --checkpoint checkpoints/a3.pt
dnr-train --arm A3 --networks ieee33,ieee69
dnr-bench --scale 33,69,119,1000
```

## Environment variables

- `DNR_DEVICE` — `cpu` (default) or `cuda`: where the service runs policy inference. `cuda` fails at startup if PyTorch cannot see a GPU. Training runs on CPU.

The voltage band is fixed at 0.95–1.05 pu (`V_BAND` in `dnr/schema/contract.py`), and the solver is the BFS sweep. Neither is configurable, so results stay comparable across runs.
