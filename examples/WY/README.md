# Observed 95% confidence region in W and Y

The thick black contour is the fit to all seven default analyses (421 bins). The light curves show each analysis alone. Every fit uses the `PDF4LHC21_40` prior, profiles the PDF and experimental nuisances, and includes the SM interference and the dimension-six square in the down basis. The combination profiles one 40-component proton PDF vector and 265 dataset-specific nuisance coordinates (20 + 84 + 55 + 24 + 12 + 52 + 18). [Likelihood and dataset definitions](../../docs/likelihood.md)

![Observed W and Y contours for each analysis and the combination of all seven](wy_95cl.png)

[Vector PDF](wy_95cl.pdf) · [ATLAS ll Run 2](ATLAS_ll_Run2_profiled.json) · [ATLAS lnu Run 2](ATLAS_lnu_Run2_profiled.json) · [ATLAS tautau Run 2](ATLAS_tautau_Run2_profiled.json) · [CMS ll Run 2](CMS_ll_Run2_profiled.json) · [CMS lnu Run 2](CMS_lnu_Run2_profiled.json) · [CMS taunu Run 2](CMS_taunu_Run2_profiled.json) · [CMS ll Run 3](CMS_ll_Run3_profiled.json) · [ATLAS](ATLAS_ll_Run2__ATLAS_lnu_Run2__ATLAS_tautau_Run2_profiled.json) · [CMS](CMS_ll_Run2__CMS_lnu_Run2__CMS_taunu_Run2__CMS_ll_Run3_profiled.json) · [All seven](ATLAS_ll_Run2__ATLAS_lnu_Run2__ATLAS_tautau_Run2__CMS_ll_Run2__CMS_lnu_Run2__CMS_taunu_Run2__CMS_ll_Run3_profiled.json)

| Selection | Bins | Best $W \times 10^4$ | Best $Y \times 10^4$ | $\chi^2$ minimum | $\Delta\chi^2$ at the SM | 95% region, area in plotted units |
|---|---:|---:|---:|---:|---:|---|
| ATLAS ll Run 2 | 130 | −0.141 | +7.099 | 124.7998 | 4.2677 | closed, area 179.90 |
| ATLAS lnu Run 2 | 48 | +1.138 | flat | 22.4515 | 2.2449 | open band, $W \times 10^4 \in [−0.819, +2.753]$ for any $Y$ |
| ATLAS tautau Run 2 | 13 | −4.541 | +0.433 | 8.5638 | 0.3149 | not enclosed by the plotted rectangle (2 boundary arcs) |
| CMS ll Run 2 | 24 | +1.561 | −3.764 | 15.3457 | 0.6309 | closed, area 158.80 |
| CMS lnu Run 2 | 38 | −0.676 | flat | 27.2411 | 0.7399 | open band, $W \times 10^4 \in [−2.845, +1.149]$ for any $Y$ |
| CMS taunu Run 2 | 52 | −2.004 | flat | 27.3842 | 0.9043 | open band, $W \times 10^4 \in [−7.600, +3.036]$ for any $Y$ |
| CMS ll Run 3 | 116 | −3.244 | +9.807 | 121.2016 | 4.6890 | closed, area 115.47 |
| ATLAS (three analyses) | 191 | +1.129 | +3.926 | 157.1986 | 5.5181 | closed, area 41.08 |
| CMS (four analyses) | 230 | −0.638 | +0.075 | 196.4904 | 0.9823 | closed, area 26.46 |
| **All seven analyses** | **421** | **+0.225** | **−0.056** | **362.3762** | **0.1656** | **closed, area 15.25** |

Every boundary uses the two-parameter threshold $\Delta\chi^2 = 5.99146$ from the minimum of its own fit. The table also gives the ATLAS-only and CMS-only fits, which are not drawn.

- **All seven analyses.** One connected region of area 15.25, with the SM inside it ($\Delta\chi^2 = 0.17$).
- **Per experiment.** ATLAS alone gives area 41.08 with the SM inside its 95% region ($\Delta\chi^2 = 5.52$); CMS alone gives area 26.46 with the SM inside ($\Delta\chi^2 = 0.98$).
- **Charged currents.** $Y$ multiplies only neutral-current hypercharge operators, so the three charged-current analyses are exactly flat along $Y$ and give open vertical bands. $W$ enters them through `Clq3` with the matching lepton index, including τ for CMS taunu Run 2.
- **τ pairs.** ATLAS tautau Run 2 alone is weak in this plane: its 95% boundary crosses the plotted rectangle in two arcs and the allowed region extends beyond it.

## From W and Y to the likelihood

The arguments of `wy_coefficients(w, y)` are the dimensionless W and Y; `wy_coefficients(1e-4, -2e-4)` is the point (1, −2) of the plot. The example keeps the high-energy semileptonic contact terms. With the packaged electroweak inputs and $m_W$ in TeV:

```text
C_lq^(3) = -g² W / (4 mW²)
C_ff'    = -g'² Y h_f h_f' / mW²
```

The second line applies to `Clq1`, `Clu`, `Cld`, `Cqe`, `Ceu` and `Ced`, with hypercharges $h_\ell = -1/2$, $h_e = -1$, $h_q = 1/6$, $h_u = 2/3$ and $h_d = -1/3$. Each current is diagonal and universal in the three generations. Because each axis moves many coefficients together, the scan uses `fit.scan_plane` with the function `plane_point(x, y)`, which returns the coefficients at the plotted coordinates. [Matching reference, §4.1](https://arxiv.org/html/2607.07791v2#S4.SS1) · [Scanning directions](../../docs/likelihood.md#scanning-directions-that-move-several-coefficients)

A single point can be evaluated from this folder:

```python
import dysmeft as dy
from scan_wy import wy_coefficients

fit = dy.Likelihood(dy.Card(basis="down"))
result = fit.profile(wy_coefficients(1e-4, -2e-4))
print(result["chi2"])
```

## Reproduce

From the public package directory:

```sh
python -m pip install ".[plots]"
python examples/WY/scan_wy.py
python examples/WY/plot_wy.py
```

The scan script runs the fits and writes one JSON file per selection beside the example; the plot script draws the figure from those files without refitting. Both accept `--output-dir DIR`. `--profile-ckm NAME [NAME ...]` leaves the named CKM parameters floating with their PDG priors; the saved scans keep all four fixed. The default uses profiled PDFs and 41 points per axis over $W \times 10^4 \in [-9.896, 16.238]$ and $Y \times 10^4 \in [-15.285, 21.695]$; the rectangle is enlarged when a closed region reaches its edge. Pass `--selection ID [ID ...]` for one selection, `--grid-points N` for another grid, or `--pdf fixed` for fixed central PDFs. [Scan](scan_wy.py) · [Plot](plot_wy.py)

Each saved scan holds the grid, every confidence boundary, the minimum, Δχ² at the SM, the coefficients at the origin and at one unit along each axis, and the hashes of the inputs. Boundary vertices are solved on the likelihood, and segments are subdivided until the midpoint Δχ² is within 0.015 of the threshold. `fit.scan_plane` then recomputes the minimum and eight vertices per boundary component from the Warsaw coefficients with fresh nuisance fits: the largest difference is 1.2e-08 in Δχ² at a vertex and 4.6e-11 at a minimum. The regression test compares every saved scan with the installed inputs and reprofiles the SM and one point per boundary. [Regression test](../../tests/test_examples.py)
