# DYSMEFT attribution and terms of use

Copyright © 2026 David Marzocca (INFN Trieste).

The [MIT licence](LICENSE) covers the DYSMEFT software, including the example scripts and tests. Retain the copyright and permission notice in copies or substantial portions of the software.

The original DYSMEFT documentation, figures, numerical templates and example results are available under [Creative Commons Attribution 4.0 International](LICENSE-CC-BY-4.0) (CC BY 4.0) to the extent that the author holds rights in them. When sharing these materials, credit David Marzocca, identify DYSMEFT, link to the [licence](https://creativecommons.org/licenses/by/4.0/) and indicate any changes. Both licences allow commercial use.

## Experimental inputs

ATLAS and CMS retain their respective rights in their releases. The DYSMEFT licences apply only to the author's contributions. The source records and the terms attached to the individual tables, figures and other resources continue to apply. Please retain the experimental credits and references when reusing processed inputs. The guide and card for each dataset identify the individual sources, units and transformations.

| Collaboration and analysis | Source | Processing in DYSMEFT |
|---|---|---|
| ATLAS EXOT-2019-16 | [HEPData 94786 v1](https://doi.org/10.17182/hepdata.94786.v1), [ATLAS auxiliary figures](https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/EXOT-2019-16/index.php), [response inputs](https://doi.org/10.17182/hepdata.88425.v3) | Selected mass bins, digitised backgrounds and folded detector response |
| ATLAS STDM-2018-41 | [HEPData 157918 v3](https://doi.org/10.17182/hepdata.157918.v3) | Integrated differential spectra and converted nuisance responses |
| ATLAS EXOT-2022-42 | [HEPData 155470 v2](https://doi.org/10.17182/hepdata.155470.v2), [Figure 6](https://arxiv.org/abs/2503.19836) | Integrated visible-mass spectra, extracted DY fractions and assembled uncertainties |
| CMS EXO-19-019 | [HEPData 101186 v2](https://doi.org/10.17182/hepdata.101186.v2), [Figure 3](https://arxiv.org/abs/2103.02708) | Merged counts, propagated the covariance and estimated DY fractions |
| CMS EXO-19-017 | [HEPData 106058 v1](https://doi.org/10.17182/hepdata.106058.v1), [Figure 4](https://arxiv.org/abs/2202.06075) | Merged counts and digitised background components |
| CMS EXO-21-009 | [HEPData 135472 v1](https://doi.org/10.17182/hepdata.135472.v1) | Combined year-specific totals and covariance with year-summed process fractions |
| CMS PAS EXO-25-021 | [Figure 1 and auxiliary material](https://cms-results.web.cern.ch/cms-results/public-results/preliminary-results/EXO-25-021/index.html) | Extracted counts and background components and reconstructed the detector response |

The ATLAS EXOT-2019-16 [auxiliary release](https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/EXOT-2019-16/index.php) specifies CC BY 4.0. The HEPData records for the observed counts in [Table 6](https://doi.org/10.17182/hepdata.94786.v1/t6) and [Table 7](https://doi.org/10.17182/hepdata.94786.v1/t7) separately list “GPL 2” with a placeholder licence URL. DYSMEFT makes no independent licence grant for these tables.

## Theory inputs

The numerical kernels use [PDF4LHC21](https://arxiv.org/abs/2203.05506) and [CT18](https://arxiv.org/abs/1912.10053) through [LHAPDF](https://arxiv.org/abs/1412.7420). The distribution contains derived predictions and no PDF grids. Please cite the PDF set used in your fit.
