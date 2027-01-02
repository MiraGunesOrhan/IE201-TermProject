# IE 201 — Probability Term Project

## Project Description

Experimental verification of the **Strong Law of Large Numbers (SLLN)** and the **Central Limit Theorem (CLT)**, investigation of their convergence rates on the standard uniform distribution $U[0, 1]$, geometric verification via **Monte Carlo $\pi$ estimation**, and exploration of the limits of both theorems across five qualitatively different probability distributions (including heavy-tailed and pathological cases).

## Team Members

- **Esma Kaynak** ([@esmakaynak](https://github.com/esmakaynak)) — Student ID: `[Student ID]`
- **Hatice Kahriman** ([@haticekahriman](https://github.com/haticekahriman)) — Student ID: `[Student ID]`
- **Mira Güneş Orhan** ([@MiraGunesOrhan](https://github.com/MiraGunesOrhan)) — Student ID: `[Student ID]`
- **Tuana Çağla Çetinkaya** ([@TuanaCaglaCetinkaya](https://github.com/TuanaCaglaCetinkaya)) — Student ID: `[Student ID]`

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/MiraGunesOrhan/IE201-TermProject.git
   cd IE201-TermProject
   ```

2. Create and activate a virtual environment (recommended):

   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

All scripts use deterministic random seeds (documented inside each script) so figures and numerical summaries are fully reproducible. Run them from the repository root:

- **Task 2 — SLLN Simulation ($U[0, 1]$):**

  ```bash
  python src/slln_simulation.py
  ```

  *Optional flags:* `--n 50000 --seed 202702`  
  *Outputs:* `results/figures/slln_uniform.png`, `results/data/slln_uniform_summary.json`  
  *Example summary:* At $n = 50{,}000$, $\bar{X}_n = 0.499847$ ($|\text{error}| = 0.000153$); last exit beyond $\varepsilon = 0.01$ occurs at $n = 557$.

- **Task 3 — CLT Simulation ($U[0, 1]$):**

  ```bash
  python src/clt_simulation.py
  ```

  *Optional flags:* `--m 1000 --seed 202703`  
  *Outputs:* `results/figures/clt_uniform_hist.png`, `results/figures/clt_uniform_qq.png`, `results/data/clt_uniform_summary.json`  
  *Example summary:* Excess kurtosis decreases from $-0.618$ at $n = 2$ (Shapiro–Wilk $p < 0.001$) to $-0.097$ at $n = 50$ ($p = 0.434$, KS $D = 0.020$).

- **Task 4 — Monte Carlo $\pi$ Estimation:**

  ```bash
  python src/monte_carlo_pi.py
  ```

  *Optional flags:* `--n 100000 --seed 202704`  
  *Outputs:* `results/figures/pi_estimation.png`, `results/data/pi_estimation_summary.json`  
  *Example summary:* At $n = 100{,}000$, $\hat{\pi}_n = 3.138880$ ($|\text{error}| = 0.002713$, $0.086\%$).

- **Task 5 — Five-Distribution Comparison (upcoming):**

  ```bash
  python src/distributions_study.py
  ```

  *Outputs:* figures under `results/figures/distributions/` and summary statistics under `results/data/`.

## Project Structure

```text
IE201-TermProject/
├── src/
│   ├── slln_simulation.py      # Task 2: SLLN simulation for U[0, 1]
│   ├── clt_simulation.py       # Task 3: CLT simulation (histograms & Q-Q plots) for U[0, 1]
│   ├── monte_carlo_pi.py       # Task 4: Monte Carlo estimation of pi
│   ├── distributions_study.py  # Task 5: SLLN & CLT comparison across five distributions
│   └── utils.py                # Shared RNG, plotting style, and file I/O helpers
├── results/
│   ├── figures/                # Publication-quality PNG figures (300 DPI)
│   │   └── distributions/      # Per-distribution figures from Task 5
│   └── data/                   # Reproducible JSON/CSV numerical summaries
├── reports/
│   └── TermProject_Report.pdf  # Final technical report (Task 7)
├── README.md                   # Project overview, setup, and usage guide
├── requirements.txt            # Python package dependencies
└── .gitignore                  # Ignored virtualenvs, caches, and build artifacts
```
