# Observed 95% confidence region for the muon–bottom singlet and triplet

This example fits the real coefficients $[C_{\ell q}^{(1)}]_{2233}$ and $[C_{\ell q}^{(3)}]_{2233}$ (muons and the third quark doublet) in the down basis, with all other coefficients zero. It uses the five default analyses without τ leptons, each alone and together (356 bins, 158 dataset-specific nuisance coordinates). All fits use the `PDF4LHC21_40` prior, profile the PDF and dataset nuisances, and include the SM interference and the dimension-six square. [Likelihood and dataset definitions](../../docs/likelihood.md)

![Observed muon–bottom singlet–triplet contours for the five analyses without τ leptons and their combination](mu_bottom_95cl.png)

[Vector PDF](mu_bottom_95cl.pdf) · [ATLAS ll Run 2](ATLAS_ll_Run2_profiled.json) · [ATLAS lnu Run 2](ATLAS_lnu_Run2_profiled.json) · [CMS ll Run 2](CMS_ll_Run2_profiled.json) · [CMS lnu Run 2](CMS_lnu_Run2_profiled.json) · [CMS ll Run 3](CMS_ll_Run3_profiled.json) · [All five](ATLAS_ll_Run2__ATLAS_lnu_Run2__CMS_ll_Run2__CMS_lnu_Run2__CMS_ll_Run3_profiled.json)

| Observed selection | Bins | Best ($C^{(1)}$, $C^{(3)}$) | $\chi^2$ minimum | $\Delta\chi^2$ at the SM | 95% region [TeV⁻²] |
|---|---:|---:|---:|---:|---|
| ATLAS ll Run 2 | 130 | on the band | 128.9892 | 0.0782 | open band along $C^{(1)} = -C^{(3)}$, $C^{(1)} + C^{(3)} \in [−0.372, +0.378]$ |
| ATLAS lnu Run 2 | 48 | (flat, +0.82) | 24.6635 | 0.0330 | open band, $C^{(3)} \in [−3.91, +3.85]$ for any $C^{(1)}$ |
| CMS ll Run 2 | 24 | on the band | 15.7161 | 0.2605 | open band along $C^{(1)} = -C^{(3)}$, $C^{(1)} + C^{(3)} \in [−0.330, +0.272]$ |
| CMS lnu Run 2 | 38 | — | 27.9539 | 0.0271 | no boundary in the rectangle ($\Delta\chi^2 \le 4.87$ everywhere) |
| CMS ll Run 3 | 116 | on the band | 124.9780 | 0.9126 | open band along $C^{(1)} = -C^{(3)}$, $C^{(1)} + C^{(3)} \in [−0.378, +0.369]$ |
| **All five analyses** | **356** | **(+0.72, −0.72)** | **324.9251** | **0.0416** | **closed, $C^{(1)} \in [−3.36, +3.44]$, $C^{(3)} \in [−3.40, +3.34]$, area 3.00 TeV⁻⁴** |

Coefficients are in TeV⁻² at 2 TeV. Every boundary uses the two-parameter threshold $\Delta\chi^2 = 5.99146$ from the minimum of its own fit, and the ranges quoted are the extents of that region, not one-parameter intervals.

- **Neutral currents.** In the down basis the third quark doublet contains the bottom quark and the CKM-rotated up-type quarks. $b\,\bar b \to \mu\mu$ depends on $C^{(1)} + C^{(3)}$ and dominates, so each dilepton analysis gives a narrow diagonal band. The up-type terms depend on $C^{(1)} - C^{(3)}$ but are suppressed by $V_{cb}$ and $V_{ub}$, so the band stays open across the rectangle (its edges vary by at most 0.02 TeV⁻² in $C^{(1)} + C^{(3)}$ along it). The best-fit point of a band lies at the edge of the rectangle and has no significance.
- **Charged currents.** $b\,c \to \mu\nu$ and $b\,u \to \mu\nu$ depend on the triplet alone, through $V_{cb}$ and $V_{ub}$, and are much weaker: a horizontal band for ATLAS lnu Run 2 and no boundary inside the rectangle for CMS lnu Run 2.
- **Combination.** Only neutral and charged currents together close the region: a thin needle along $C^{(1)} = -C^{(3)}$, with $C^{(1)} + C^{(3)} \in [−0.263, +0.243]$ and $C^{(1)} - C^{(3)} \in [−6.7, +6.8]$ TeV⁻². The SM is inside it ($\Delta\chi^2 = 0.04$). The long direction is about 27 times less constrained than the short one.
- **Validity.** Along the long direction the boundary lies at coefficients of a few TeV⁻². For coefficients this large at TeV energies the EFT interpretation needs care; read that extent as the reach of the data.

## Reproduce

From the public package directory:

```sh
python -m pip install ".[plots]"
python examples/Mu_Bottom/scan_mu_bottom.py
python examples/Mu_Bottom/plot_mu_bottom.py
```

The scan script runs the fits and writes one JSON file per selection beside the example; the plot script draws the figure from those files without refitting. Both accept `--output-dir DIR`. `--profile-ckm NAME [NAME ...]` leaves the named CKM parameters floating with their PDG priors; the saved scans keep all four fixed. The default uses profiled PDFs and 81 points per axis over $[-4, 4]$ TeV⁻² on both axes; the fine grid resolves the narrow bands. Pass `--selection ID [ID ...]` for one selection, `--grid-points N` for another grid, or `--pdf fixed` for fixed central PDFs. [Scan](scan_mu_bottom.py) · [Plot](plot_mu_bottom.py)

Each saved scan holds the grid, every confidence boundary, the minimum, Δχ² at the SM, the coefficients at the origin and at one unit along each axis, and the hashes of the inputs. Boundary vertices are solved on the likelihood, and segments are subdivided until the midpoint Δχ² is within 0.015 of the threshold. `fit.scan_plane` then recomputes the minimum and eight vertices per boundary component from the Warsaw coefficients with fresh nuisance fits: the largest difference is 4.7e-11 in Δχ² at a vertex and 1.4e-11 at a minimum. The regression test compares every saved scan with the installed inputs and reprofiles the SM and one point per boundary. [Regression test](../../tests/test_examples.py)
