# Working with the public likelihood

Use an explicit Warsaw quark basis and express Wilson coefficients in TeV⁻². The README shows how to install this distribution, select or combine searches, and obtain a nuisance-profiled Wilson-coefficient bound. [Installation and first fit](README.md) · [Likelihood guide](docs/likelihood.md) · [CLI guide](docs/dysmeft_CLI.md) · [Worked examples](README.md#worked-examples) · [Theory, contact couplings and templates](docs/theory.md)

Start with the [installation check](README.md#check-the-installation). Save the result metadata with each fit, including the version, source fingerprint and input hashes. When preparing a coefficient point, pass the complete mapping to `dy.Coefficients(basis=..., values=...)` so that inconsistent Hermitian pairs fail before fitting. Specify each CLI key once.

Each example folder is self-contained and states its analyses and coefficients at the top of its scan script. Adapt the closest example to the requested selection and flavour hypothesis. To scan a direction that moves several coefficients together, pass a function from the scan coordinates to the coefficients to `fit.scan_line` or `fit.scan_plane`. Use `dysmeft.plots` to draw the saved results. The CKM parameters are fixed by default. The card option `profile_ckm` floats any of `s12`, `s13`, `s23`, `delta_rad` with PDG priors, and every example scan script accepts `--profile-ckm`. [Floating CKM parameters](docs/likelihood.md#floating-ckm-parameters)

- All seven analyses: universal W and Y, with the ATLAS-only and CMS-only fits tabulated. [W,Y](examples/WY/README.md)
- All seven analyses: lepton-flavour-universal singlet and triplet with first-generation quarks, PDFs fixed and profiled, with the NC-only and CC-only comparison. [LFU](examples/LFU/README.md)
- The two τ analyses: singlet and triplet with τ and first-generation quarks; shows how to select a subset. [TAU](examples/TAU/README.md)
- The five analyses without τ leptons: singlet and triplet with muons and the third quark doublet. [Mu_Bottom](examples/Mu_Bottom/README.md)
- The two τ analyses: scalar and tensor τ τ c b coefficients. [RD_ST](examples/RD_ST/README.md)
- The electron example compares the CMS ll Run 2 dielectron excess with ATLAS ll Run 2 and CMS ll Run 3 across 26 one-coefficient profiles. The combined fit uses all five light-lepton datasets. [Electron-operator profiles](examples/ee_operators/README.md)

Each dataset has its own guide to the public sources, bin and array ordering, uncertainty model, templates, approximations and a runnable check of the installed inputs. [CMS ll Run 2](data/CMS_ll_Run2/README.md) · [CMS ll Run 3](data/CMS_ll_Run3/README.md) · [ATLAS ll Run 2](data/ATLAS_ll_Run2/README.md) · [ATLAS tautau Run 2](data/ATLAS_tautau_Run2/README.md) · [ATLAS lnu Run 2](data/ATLAS_lnu_Run2/README.md) · [CMS lnu Run 2](data/CMS_lnu_Run2/README.md) · [CMS taunu Run 2](data/CMS_taunu_Run2/README.md)

For publication, cite [DYSMEFT](CITATION.cff), the selected analyses and the PDF set used. Preserve the applicable [licences and source credits](NOTICE.md) when sharing material.
