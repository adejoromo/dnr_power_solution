"""SimBench LV/MV grid converter — PLACEHOLDER (not yet implemented).

This script will convert SimBench benchmark grids to canonical CSV format
when the SimBench pipeline is ready. See configs/datasets.yaml for the
planned catalog entry.

Usage (once implemented):
    python scripts/convert_simbench.py --grid 1-LV-semiurb4--0-sw \
        --out data/simbench_lv

Requirements:
    pip install simbench
    
Reference: github.com/e2nIEE/simbench, ODbL license (requires attribution).
"""
raise NotImplementedError(
    "SimBench converter not yet implemented. "
    "See configs/datasets.yaml for the pipeline placeholder. "
    "Install simbench (pip install simbench) and implement the conversion "
    "following the same pattern as dnr/io/pandapower_io.py."
)
