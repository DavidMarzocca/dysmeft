# Observed 95% confidence region for the scalar and tensor τ τ c b coefficients

This example fits the real coefficients $[C_{\ell equ}^{(1)}]_{3332}$ (scalar) and $[C_{\ell equ}^{(3)}]_{3332}$ (tensor) in the down basis, with all other coefficients zero. They couple τ leptons to the third quark doublet and right-handed charm, the structure discussed for the $R(D^{(*)})$ measurements. The likelihood uses the two τ analyses only. All fits use the `PDF4LHC21_40` prior, profile the PDF and dataset nuisances, and include the dimension-six square. [Likelihood and dataset definitions](../../docs/likelihood.md)

![Observed scalar–tensor contours for the two τ analyses and their combination](rd_st_95cl.png)

[Vector PDF](rd_st_95cl.pdf) · [ATLAS tautau Run 2 scan](ATLAS_tautau_Run2_profiled.json) · [CMS taunu Run 2 vertices](CMS_taunu_Run2_profiled.json) · [Combination vertices](ATLAS_tautau_Run2__CMS_taunu_Run2_profiled.json)

| Observed selection | Bins | Best $C^{(1)}$ | Best $C^{(3)}$ | $\chi^2$ minimum | $\Delta\chi^2$ at the SM | 95% region [TeV⁻²] |
|---|---:|---:|---:|---:|---:|---|
| ATLAS tautau Run 2 (`ATLAS_tautau_Run2`) | 13 | — | — | 8.8278 | 0.0509 | no boundary in the rectangle ($\Delta\chi^2 \le 0.05$ everywhere) |
| CMS taunu Run 2 (`CMS_taunu_Run2`) | 52 | −0.008 | +0.162 | 27.7001 | 0.5884 | closed, $C^{(1)} \in [−0.709, +0.709]$, $C^{(3)} \in [−0.459, +0.459]$, area 1.03 TeV⁻⁴ |
| **ATLAS tautau Run 2 + CMS taunu Run 2** | **65** | **+0.007** | **−0.164** | **36.5493** | **0.5916** | **closed, $C^{(1)} \in [−0.718, +0.718]$, $C^{(3)} \in [−0.464, +0.464]$, area 1.05 TeV⁻⁴** |

Coefficients are in TeV⁻² at 2 TeV. Every boundary uses the two-parameter threshold $\Delta\chi^2 = 5.99146$ from the minimum of its own fit, and the ranges quoted are the extents of that region, not one-parameter intervals.

- **Charged current.** In the down basis these coefficients induce $b\bar c \to \tau^-\bar\nu_\tau$ and its charge conjugate without CKM suppression. CMS taunu Run 2 alone gives a closed region around the SM, with $\Delta\chi^2 = 0.59$ at the SM.
- **Neutral current.** ATLAS tautau Run 2 sees these coefficients only through $c\,\bar c \to \tau\tau$ and $u\,\bar c \to \tau\tau$, suppressed by $V_{cb}$ and $V_{ub}$. Alone it has no boundary inside the plotted rectangle, and its legend entry is marked accordingly.
- **Combination.** Adding ATLAS tautau Run 2 changes the region by +2.5% in area. The two curves nearly coincide in the figure.
- **Symmetry.** The scalar and tensor amplitudes do not interfere with the SM for massless fermions, so the likelihood is the same at $(C^{(1)}, C^{(3)})$ and $(-C^{(1)}, -C^{(3)})$. The best-fit point therefore has a mirror image with the same $\chi^2$; the fit reports one of the two.
- **Scale.** The bounds are on the Warsaw coefficients at the scale of the data, without running. CMS and low-energy $b \to c\,\tau^-\bar\nu_\tau$ analyses quote coefficients at $\mu = m_b$; QCD running gives $\epsilon(m_b)/\epsilon(1\ \text{TeV}) = 1.73$ for the scalar and 0.82 for the tensor.

## Reproduce

From the public package directory:

```sh
python -m pip install ".[plots]"
python examples/RD_ST/scan_rd_st.py
python examples/RD_ST/plot_rd_st.py
```

The scan script runs the fits and writes one JSON file per selection beside the example; the plot script draws the figure from those files without refitting. Both accept `--output-dir DIR`. `--profile-ckm NAME [NAME ...]` leaves the named CKM parameters floating with their PDG priors; the saved scans keep all four fixed. The default uses profiled PDFs and 41 points per axis over $C^{(1)} \in [-0.9, 0.9]$ and $C^{(3)} \in [-0.6, 0.6]$ TeV⁻². Pass `--selection ID [ID ...]` for one selection, `--grid-points N` for another grid, or `--pdf fixed` for fixed central PDFs. [Scan](scan_rd_st.py) · [Plot](plot_rd_st.py)

Each saved scan holds the grid, every confidence boundary, the minimum, Δχ² at the SM, the coefficients at the origin and at one unit along each axis, and the hashes of the inputs. Boundary vertices are solved on the likelihood, and segments are subdivided until the midpoint Δχ² is within 0.015 of the threshold. `fit.scan_plane` then recomputes the minimum and eight vertices per boundary component from the Warsaw coefficients with fresh nuisance fits: the largest difference is 4.3e-12 in Δχ² at a vertex and 1.8e-12 at a minimum. The regression test compares every saved scan with the installed inputs and reprofiles the SM and one point per boundary. [Regression test](../../tests/test_examples.py)
