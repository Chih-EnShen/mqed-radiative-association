# Absorption as a product channel

Macroscopic quantum electrodynamics (MQED) of radiative association near lossy media.

**Manuscript:** [`paper/main.pdf`](paper/main.pdf) (REVTeX 4.2, J. Chem. Phys. style). This is a draft that has not been peer reviewed.

## Main result

For a bimolecular reaction whose product is stabilized by the loss of one quantum,

```
k(T; r0) = 1/(h Qr) * integral dE exp(-E/kT) Tr[ Gamma_r G(E)^+ Gamma_B(E) G(E) ]
G(E)     = [E - H_M - Sigma(E) + i Gamma_r/2]^-1
```

`Sigma` and `Gamma_B` are fixed by the Green's function of the surroundings, and `Gamma_B` splits into far-field emission and absorption. Both form product.

- **Weak coupling:** `k = integral dw s0(w,T) F(r0,w)` with `F = (2 pi c/w) Tr Im G`. Near-field absorption adds product and takes no photons.
- **Isolated resonance** (tunneling rate `g`, emission rate `Gamma0 F`): product `g Gamma0 F/(g + Gamma0 F)`, photons `g Gamma0 Frad/(g + Gamma0 F)`. For `Gamma0 F >> g` this is fluorescence quenching.

## Contents

| Folder | Holds |
|---|---|
| `paper/` | LaTeX source, bibliography, figures, compiled PDF |
| `code/` | `model_test.py` (one-dimensional test of the trace formula), `sio_model.py` (SiO collision and emission), `layered_sphere.py` (Mie series for bare and coated spheres), `make_results.py`, `make_figures.py` |
| `data/` | SiO potentials and transition dipole, optical constants |
| `results/` | Numbers behind every figure and table |

## Reproduce

```
pip install -r requirements.txt
cd code
python model_test.py       # under 1 min
python make_results.py     # about 8 min on 2 cores
python make_figures.py
cd ../paper && latexmk -pdf main.tex
```

## Data sources

- SiO curves: read from the vector graphics of Fig. 1 of M. Cairnie *et al.*, Mon. Not. R. Astron. Soc. **471**, 2481 (2017), https://doi.org/10.1093/mnras/stx1715. Please cite that paper when you use them.
- Optical constants: refractiveindex.info database (CC0). The original papers are named in each file.

## Use of AI tools

The derivation, code, literature search, and text of this draft were prepared with the assistance of Claude (Anthropic) under the direction of the author.
