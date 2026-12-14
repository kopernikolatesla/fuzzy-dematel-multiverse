# Fuzzy DEMATEL multiverse

Code, results and a browser tool for the study:

> Çakır, M. (in preparation). *How much do computational choices change fuzzy DEMATEL results? A Monte Carlo multiverse analysis and a pipeline-agreement tool for decision support.*

The study runs every simulated expert panel through six fuzzy DEMATEL computation pipelines and measures how often the cause/effect labels change. It also re-analyses four published applications and provides a browser tool that flags fragile labels.

## Contents

| Path | What it is |
| --- | --- |
| `src/sim.py` | Main Monte Carlo design: 3 scales × 4 n × 4 K × 2 structures × 2 σ = 192 conditions; pipelines P0–P5 and the leave-one-expert-out yardstick |
| `src/truth_and_check.py` | Truth recovery against the latent matrix, precision/recall of the pipeline-agreement check, cut-off sensitivity |
| `src/generator_sensitivity.py` | Appendix B: alternative slope and noise of the hierarchical generator |
| `src/check_precision_recall_n10.py` | The single-setting check used in early drafts (n = 10, K = 10) |
| `src/case_bafail2025.py` | Reproduction of Bafail & Alamoudi (2025) from their printed aggregated matrix |
| `src/case_maddeh2023.py` | One expert's matrix from Maddeh et al. (2023): invalid fuzzy numbers under separate normalization |
| `src/case_selerio.py` | Social-media (K = 15) and urban-water (K = 4) cases with leave-one-expert-out |
| `src/case_selerio_socmed_v3.py` | Social-media case, data version 3, under three linguistic scales |
| `src/load_ext.py` | Readers for the third-party data files |
| `src/figures.py` | Figure 1 |
| `tool/index.html` | Self-contained browser tool (no server, no upload); `tool/core.js` is the same computation as a Node module |
| `results/` | Raw results used in the manuscript (JSON) |
| `figures/` | Figure 1 (PNG, PDF) and Figure 2 (tool screenshot) |
| `data/` | Third-party data used in the published cases (see below) |

## Reproduce

Python 3.10+ with the packages in `requirements.txt`.

```
pip install -r requirements.txt
python src/sim.py 5000                 # main results, about 3.5 min on two cores
python src/truth_and_check.py 1000     # truth recovery and check precision/recall, about 2.5 min
python src/generator_sensitivity.py    # Appendix B
python src/case_bafail2025.py
python src/case_maddeh2023.py
python src/case_selerio.py
python src/case_selerio_socmed_v3.py
python src/figures.py
node tool/test_core.js                 # browser core smoke test
```

Seeds are fixed in each script (2027, 2028, 2029), so results are reproducible.

## The browser tool

Open `tool/index.html` in any browser. Paste one rating matrix per expert (codes 0–4, experts separated by a blank line) or one aggregated matrix with cells `(l,m,u)`, choose a scale and press *Run check*. Each criterion is reported as a stable cause, a stable effect or borderline. A flag is strong evidence of a fragile label; the absence of a flag from an aggregated matrix alone is weak evidence of stability.

## Data and licences

The code is released under the MIT licence (`LICENSE`). The files in `data/` are third-party data published under CC BY 4.0 and are redistributed unchanged with attribution:

- `data/urban_water/` — Selerio, E. (2020). *Fuzzy DEMATEL datasets on the interdependence of barriers to sustainable urban water management* (Version 2). Mendeley Data. https://doi.org/10.17632/frv6nwf5zr.2
- `data/socmed_v2/`, `data/socmed_v3/` — Selerio, E., Capinpin, E. M., Catamco, M. R., & Caladcad, J. A. (2020, 2021). *Fuzzy DEMATEL-ANP datasets on the analysis of social media roles in emergency preparedness against COVID-19* (Versions 2 and 3). Mendeley Data. https://doi.org/10.17632/nw4vgm6v55.3

The matrices of Bafail & Alamoudi (2025, *Systems*, CC BY 4.0) and Maddeh et al. (2023, *Applied Sciences*, CC BY 4.0) are transcribed from the published articles inside the case scripts.

## Citation

See `CITATION.cff`. Please cite the article once published.
