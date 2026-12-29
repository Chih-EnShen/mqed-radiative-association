# Dimmer light, faster reaction

Macroscopic quantum electrodynamics (MQED) of radiative association near absorbing media.

**Manuscript:** [`paper/main.pdf`](paper/main.pdf) (REVTeX 4.2, J. Chem. Phys. style). This is a draft that has not been peer reviewed.

## Main result

For a bimolecular reaction whose product is stabilized by losing one photon,

```
k(T; r0) = integral dw  s0(w, T) F(r0, w),      F = (2 pi c / w) Tr Im G(r0, r0, w)
```

`F` splits into a far-field part and an absorbed part. Both form product, so near an absorbing body the far-field photon count is only a lower bound on the reaction rate, and the two can change in opposite directions.

## Contents

| Folder | Holds |
|---|---|
| `paper/` | LaTeX source, bibliography, figures, compiled PDF |
| `code/` | `sio_model.py` (SiO collision and spectra), `layered_sphere.py` (Mie series for bare and coated spheres), `make_results.py`, `make_figures.py` |
| `data/` | SiO potentials and transition dipole, optical constants |
| `results/` | Numbers behind every figure and table |

## Reproduce

```
pip install -r requirements.txt
cd code
python make_results.py     # about 6 min on 2 cores
python make_figures.py
cd ../paper && latexmk -pdf main.tex
```

## Data sources

- SiO curves: read from the vector graphics of Fig. 1 of M. Cairnie *et al.*, Mon. Not. R. Astron. Soc. **471**, 2481 (2017), https://doi.org/10.1093/mnras/stx1715. Please cite that paper when you use them.
- Optical constants: refractiveindex.info database (CC0). The original papers are named in each file.