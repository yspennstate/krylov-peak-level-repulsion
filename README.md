# Level repulsion forces a peak in Krylov complexity

Paper: [krylov-peak-level-repulsion.pdf](krylov-peak-level-repulsion.pdf)

The paper (`krylov-peak-level-repulsion.pdf`, source `krylov-peak-level-repulsion.tex` and `body_*.tex`) by Yitzchak Shmalo, with the programs behind its figures
and numbers.

## Running

Python 3 with numpy, scipy and matplotlib. Seeds are fixed in the programs.

| run | from | makes |
|---|---|---|
| `python figures1.py` ... `python figures4.py` | this folder | the figures in `figs/` and the matching `.out` files |
| `python check_lemmas.py`, `check_repulsion.py`, `check_real.py`, `check_deformed.py` | this folder | numerical checks of the statements |
| `python linear_growth/fig_growth.py` | this folder | `figs/growth.pdf` |
| `python nuclear/fig_nuclear.py` | this folder | `figs/nuclear.pdf`, from `nuclear/measured.json` |

The neutron resonance levels come from the public ENDF/B library. `nuclear/fetch_endf.py` downloads the files,
`parse_endf.py` reads them, and `analyze_levels.py` writes `measured.json`.
