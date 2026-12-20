# Lepton-flavour-universal singlet and triplet contacts

The fits vary two independent real Warsaw coefficients in the down basis: the horizontal coordinate is the common value of $[C_{\ell q}^{(1)}]_{\ell\ell11}$ and the vertical coordinate the common value of $[C_{\ell q}^{(3)}]_{\ell\ell11}$, in TeV⁻² at 2 TeV. For each operator the electron, muon and τ diagonal entries all equal the plotted value, with no normalisation factor; all other coefficients are zero. The fits include the SM interference and the dimension-six square. [Scan script](scan_lfu.py)

The first pair of figures shows each of the seven default analyses alone and the combination of all of them (421 bins, thick black). The second pair shows the neutral-current analyses together, the charged-current analyses together and the combination. Every boundary uses the two-parameter threshold $\Delta\chi^2 = 5.99146$ from the minimum of its own fit. With fixed PDFs the 40 `PDF4LHC21_40` directions stay at their central values; with profiled PDFs they are profiled with one Gaussian prior shared by all analyses of the fit. The dataset-specific nuisance coordinates (265 for the seven analyses) are profiled in both treatments. [Likelihood conventions](../../docs/likelihood.md)

![Observed 95% LFU contours with PDFs fixed](lfu_95cl_fixed.png)

[Fixed-PDF vector figure](lfu_95cl_fixed.pdf)

![Observed 95% LFU contours with PDFs profiled](lfu_95cl_profiled.png)

[Profiled-PDF vector figure](lfu_95cl_profiled.pdf)

## Neutral against charged currents

![LFU NC against CC with PDFs fixed](lfu_95cl_nc_cc_fixed.png)

[Fixed-PDF vector figure](lfu_95cl_nc_cc_fixed.pdf)

![LFU NC against CC with PDFs profiled](lfu_95cl_nc_cc_profiled.png)

[Profiled-PDF vector figure](lfu_95cl_nc_cc_profiled.pdf)

Down-type neutral currents depend on $C^{(1)} + C^{(3)}$ and up-type ones on $C^{(1)} - C^{(3)}$ on the CKM-rotated projector, so neutral-current data constrain both coordinates and leave an elongated region. Charged currents depend on the triplet alone: each charged-current analysis is exactly flat along the singlet and gives an open horizontal band that cuts across the neutral-current region. [Basis and flavour conventions](../../docs/theory.md)

## Results

Best fits are (singlet, triplet) in TeV⁻². Areas are in units of $10^{-4}$ TeV⁻⁴. Each $\Delta\chi^2$ at the SM is measured from the minimum of that selection and PDF treatment.

| Selection | Best fit, fixed PDFs | Best fit, profiled PDFs | Δχ² at SM, fixed / profiled | 95% region, fixed / profiled | Scans |
|---|---:|---:|---:|---|---|
| ATLAS ll Run 2 | (−0.00467, −0.00883) | (−0.00491, −0.00897) | 5.056 / 4.271 | area 4.821 / area 5.766 | [Fixed](ATLAS_ll_Run2_fixed.json) · [Profiled](ATLAS_ll_Run2_profiled.json) |
| ATLAS lnu Run 2 | (flat, −0.00193) | (flat, −0.00200) | 3.033 / 2.306 | band, $C^{(3)} \in [−0.00418, +0.00085]$ / band, $C^{(3)} \in [−0.00480, +0.00139]$ | [Fixed](ATLAS_lnu_Run2_fixed.json) · [Profiled](ATLAS_lnu_Run2_profiled.json) |
| ATLAS tautau Run 2 | (+0.00110, +0.00793) | (+0.00121, +0.00794) | 0.324 / 0.315 | not enclosed (1 boundary arc) / no boundary in the rectangle | [Fixed](ATLAS_tautau_Run2_fixed.json) · [Profiled](ATLAS_tautau_Run2_profiled.json) |
| CMS ll Run 2 | (+0.00809, +0.00373) | (+0.01072, +0.00414) | 0.938 / 0.674 | area 3.765 / area 5.301 | [Fixed](CMS_ll_Run2_fixed.json) · [Profiled](CMS_ll_Run2_profiled.json) |
| CMS lnu Run 2 | (flat, +0.00108) | (flat, +0.00119) | 0.864 / 0.768 | band, $C^{(3)} \in [−0.00169, +0.00412]$ / band, $C^{(3)} \in [−0.00196, +0.00495]$ | [Fixed](CMS_lnu_Run2_fixed.json) · [Profiled](CMS_lnu_Run2_profiled.json) |
| CMS taunu Run 2 | (flat, +0.00346) | (flat, +0.00346) | 0.966 / 0.894 | band, $C^{(3)} \in [−0.00508, +0.01251]$ / band, $C^{(3)} \in [−0.00531, +0.01316]$ | [Fixed](CMS_taunu_Run2_fixed.json) · [Profiled](CMS_taunu_Run2_profiled.json) |
| CMS ll Run 3 | (+0.01560, +0.00063) | (+0.01558, +0.00052) | 5.515 / 4.790 | area 2.898 / area 3.742 | [Fixed](CMS_ll_Run3_fixed.json) · [Profiled](CMS_ll_Run3_profiled.json) |
| NC only (four analyses) | (+0.01333, +0.00144) | (+0.01425, +0.00120) | 4.598 / 4.040 | area 1.591 / area 2.464 | [Fixed](ATLAS_ll_Run2__ATLAS_tautau_Run2__CMS_ll_Run2__CMS_ll_Run3_fixed.json) · [Profiled](ATLAS_ll_Run2__ATLAS_tautau_Run2__CMS_ll_Run2__CMS_ll_Run3_profiled.json) |
| CC only (three analyses) | (flat, −0.00018) | (flat, −0.00016) | 0.057 / 0.022 | band, $C^{(3)} \in [−0.00214, +0.00174]$ / band, $C^{(3)} \in [−0.00255, +0.00260]$ | [Fixed](ATLAS_lnu_Run2__CMS_lnu_Run2__CMS_taunu_Run2_fixed.json) · [Profiled](ATLAS_lnu_Run2__CMS_lnu_Run2__CMS_taunu_Run2_profiled.json) |
| **All seven analyses** | (+0.01381, +0.00022) | (+0.01452, +0.00013) | 3.533 / 3.331 | area 0.608 / area 0.922 | [Fixed](ATLAS_ll_Run2__ATLAS_lnu_Run2__ATLAS_tautau_Run2__CMS_ll_Run2__CMS_lnu_Run2__CMS_taunu_Run2__CMS_ll_Run3_fixed.json) · [Profiled](ATLAS_ll_Run2__ATLAS_lnu_Run2__ATLAS_tautau_Run2__CMS_ll_Run2__CMS_lnu_Run2__CMS_taunu_Run2__CMS_ll_Run3_profiled.json) |

- **All seven analyses.** The SM is inside the 95% region with fixed PDFs ($\Delta\chi^2 = 3.533$) and inside it with profiled PDFs ($\Delta\chi^2 = 3.331$). Profiling the PDFs enlarges the area by +51.5% (+54.9% for the neutral-current analyses alone).
- **Adding charged currents.** Relative to the neutral-current analyses alone, the combination has an area smaller by 62.6% with profiled PDFs and 61.8% with fixed PDFs.
- **Charged currents alone.** The three analyses together give $C^{(3)} \in [−0.00214, +0.00174]$ TeV⁻² with fixed PDFs and $[−0.00255, +0.00260]$ with profiled PDFs, for any singlet. These are extents at the two-parameter threshold, not one-parameter intervals.
- **τ pairs.** ATLAS tautau Run 2 alone is weak in this plane. With profiled PDFs it has no boundary inside the plotted rectangle ($\Delta\chi^2$ stays below 5.62 everywhere in it) and its legend entry is marked accordingly; with fixed PDFs 1 boundary arc cuts the edge of the rectangle. Electron and muon data do not depend on the τ entries, and τ data do not depend on the electron and muon entries; the common value links them.

## Reproduce

From the public package directory:

```sh
python -m pip install ".[plots]"
python examples/LFU/scan_lfu.py
python examples/LFU/plot_lfu.py
```

The scan script runs the fits and writes one JSON file per selection beside the example; the plot script draws the figure from those files without refitting. Both accept `--output-dir DIR`. `--profile-ckm NAME [NAME ...]` leaves the named CKM parameters floating with their PDG priors; the saved scans keep all four fixed. The default runs the ten selections with fixed and with profiled PDFs on 41 points per axis over $C^{(1)} \in [-0.030, 0.033]$ and $C^{(3)} \in [-0.028, 0.019]$ TeV⁻²; the rectangle is enlarged when a closed region reaches its edge. Pass `--selection ID [ID ...]` for one selection, `--pdf fixed` or `--pdf profiled` for one treatment, or `--grid-points N` for another grid. [Scan](scan_lfu.py) · [Plot](plot_lfu.py)

Each saved scan holds the grid, every confidence boundary, the minimum, Δχ² at the SM, the coefficients at the origin and at one unit along each axis, and the hashes of the inputs. Boundary vertices are solved on the likelihood, and segments are subdivided until the midpoint Δχ² is within 0.015 of the threshold. `fit.scan_plane` then recomputes the minimum and eight vertices per boundary component from the Warsaw coefficients with fresh nuisance fits: the largest difference is 2.0e-09 in Δχ² at a vertex and 4.4e-11 at a minimum. The regression test compares every saved scan with the installed inputs and reprofiles the SM and one point per boundary. [Regression test](../../tests/test_examples.py)
