# Platonic Projection Structures for Nonlinear Observations (PPS-NL)

Companion code for *State-Dependent Observability and the Limits of Local Linearization*. PPS-NL combines a constrained second-order residual with uniform Taylor remainder bounds to identify finite perturbation scales at which a nonlinear readout reaches a prescribed change threshold.

## Run the examples

From the repository root, using Python 3:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_analytic_examples.py
python reproduce_baseline.py
python verify_extensions.py
python reproduce_ndvi.py
```

| Script | Outputs |
| --- | --- |
| `check_analytic_examples.py` | `analytic_example_checks.json`, covering the vector-valued residual, dual optimization and cubic cancellation |
| `reproduce_baseline.py` | `E1.csv` through `E4.csv`, `baseline_results.json`, and Figure 2 as PDF and PNG |
| `verify_extensions.py` | `extension_checks.json`, covering constrained least squares and approximate-kernel bounds |
| `reproduce_ndvi.py` | Synthetic NDVI figures, response and threshold tables, arrays and `results.json` |

## Reproduce the four-date UAV analysis

From the repository root, with the same Python environment:

```bash
python uav/run_all.py
```

The four date folders contain extracted spectral band inputs and source metadata. The runner regenerates the per-date CSV tables, verification summaries and figures, plus the four-date aggregate results and figure in `uav/`. The bundled product and DSM PDFs document the field context. The workflow starts from extracted inputs. Raw TIFFs and upstream flight, calibration and raster reconstruction workflows are outside this package. The study did not calibrate operational detection thresholds or sensor noise.
