# Datasets

## Canonical (in-repo, ready to load via ALG 1)

- `ieee33/` - IEEE 33-bus (Baran-Wu), generated from `pandapower.networks.case33bw()`
  via `scripts/generate_ieee33.py`. 33 buses, 37 branches (32 closed, 5 ties), 12.66 kV.
- `ieee69/` - IEEE 69-bus radial (Das et al.); to be populated next.

## Raw sources (external formats; converted to canonical via dnr/io readers)

`raw/` holds source-format downloads. It is excluded from the Docker image and
from the installed package. Converters (once implemented) turn each into
canonical CSV under `data/<name>/`:

| Path | What it is | Format | Reader |
|---|---|---|---|
| `raw/ieee_pes/8500node/` | IEEE 8500-node feeder (2010 scale test) | CSV in `IEEE-8500Node-CSV-R2b.zip`, OpenDSS-style | `dss_io` / csv |
| `raw/ieee_pes/feeder123/` | IEEE 123-node unbalanced 3-phase | XLS tables (line/load/switch/regulator data) | converter |
| `raw/ieee_pes/feeder34/` | IEEE 34-bus (Arizona, 24.9 kV) | XLS | converter |
| `raw/ieee_pes/feeder37/` | IEEE 37-bus (California, delta, underground) | XLS | converter |
| `raw/ieee_pes/nev_test_feeder/` | Neutral-Earth-Voltage detailed model | GridLAB-D/OpenDSS | `dss_io` |
| `raw/ieee_pes/European_LV_Test_Feeder_v2/` | European LV feeder, quasi-static profiles | CSV (Buscoords, Lines, LineCodes, Loads, LoadShapes, Source, Transformer) + reference solutions (GridLAB-D, OpenDSS) | csv converter + profile reader |
| `raw/ieee_comp/` | 1991/2010 comprehensive test feeder data | XLS | converter |
| `raw/epri/EPRITestCircuits/` | EPRI Ckt5 / Ckt7 / Ckt24 (utility-grade) | OpenDSS scripts (`master_*.dss` + component dss) | `dss_io` (needs `dss-python`) |

## Notes

- The PES and EPRI feeders are **unbalanced, phase-aware** systems: they map to
  schema `v2_phase_aware` and exercise the pandapower/OpenDSS backends and the
  parity gate (ALG 6), not the balanced sweep oracle (ALG 4).
- The balanced training curriculum (ALG 15) uses `ieee33`, `ieee69`, CIGRE MV
  and SimBench grids; the PES/EPRI sets are validation and scale material.
- The European LV feeder also ships `Load Profiles/` and time-series reference
  solutions - fuel for `dnr/io/profiles.py`.
