# Command-line interface

Installing DYSMEFT registers the `dysmeft` command (also runnable as `python -m dysmeft.cli`). It exposes the core inspection, evaluation, profiling and single- or two-coefficient scanning operations from the shell. Every subcommand writes JSON to standard output.

For the underlying physics conventions, card options and Python API, see the [likelihood guide](likelihood.md) and the [coefficient conventions](theory.md).

## Subcommands

| Subcommand | Purpose | Key options |
|---|---|---|
| `capabilities` | Print package version, source hash, analyses, PDF sets, EFT modes, CKM parameters and statistical routines | `--json` |
| `list-analyses` | List the installed analyses with summary metadata | `--json` |
| `describe <analysis>` | Print the full metadata card of one analysis | `--json` |
| `list-coefficients` | List independent Warsaw-basis coefficient keys | `--relevant`, `--json` |
| `evaluate` | Evaluate the likelihood at fixed nuisances | `--card`, `--basis`, `--set`, `--pdf`, `--experimental`, `--json` |
| `profile` | Profile the nuisances enabled by the card at a coefficient point | `--card`, `--basis`, `--set`, `--json` |
| `scan` | Run a 1D or 2D profile-likelihood scan over one or two coefficients | `--card`, `--basis`, `--set`, `--axis`, `--confidence`, `--json` |

Run `dysmeft --help` or `dysmeft <subcommand> --help` for a usage summary. Errors (invalid options, unknown keys, inconsistent Hermitian pairs, or runtime failures) are written to standard error and exit with status `2`.

## Common options

### Output formatting (`--json`)

Every subcommand prints JSON to standard output (strict JSON without `NaN` or `Infinity`). Without `--json`, the output is indented with two spaces for readability. Passing `--json` switches to compact single-line JSON for scripting and piping.

### Likelihood configuration (`--card`, `--basis`)

`evaluate`, `profile` and `scan` accept:

- `--card PATH`: path to a YAML likelihood card (for example `config/likelihood_card.yaml`), which sets `analyses`, `basis`, `pdf_set`, `eft_terms`, `profile_pdf`, `profile_experimental`, `experimental_model`, `ckm`, `profile_ckm` and `ckm_uncertainty`. See [Card options](likelihood.md#card-options).
- `--basis {up,down}`: quark-doublet alignment in the Warsaw basis. Required unless `--card` supplies `basis`. If both `--card` and `--basis` are given, `--basis` overrides the card's `basis`.

When `--card` is omitted, all other settings take the default `Card` values: all seven analyses, `PDF4LHC21_40`, quadratic EFT terms, multiplicative experimental systematics, profiled PDF and experimental nuisances, and fixed PDG CKM parameters.

### Setting Wilson coefficients (`--set`)

`evaluate`, `profile` and `scan` accept `--set KEY=NUMBER` (repeatable) to assign Wilson coefficients in TeV⁻². Unspecified coefficients default to zero. Values accept real numbers or Python complex notation (such as `0.005`, `-0.01`, or `0.01+0.02j`).

Each `--set` key may appear only once. The CLI validates all assignments together before loading any templates, matching `dy.Coefficients(basis=..., values=...)`:

- Diagonal entries of the seven vector operator classes must be real.
- Off-diagonal Hermitian pairs of the seven vector classes must agree (`C[prst] = C[rpts]*`). For example, `Clq1_1112=0.01+0.02j` implies `Clq1_1121=0.01-0.02j`; passing a conflicting value stops the command with exit status `2`.
- Scalar and tensor entries (`Cledq`, `Clequ1`, `Clequ3`) are independent complex numbers.
- Non-finite values (`nan`, `inf`) are rejected.

## Inspection commands

### `capabilities`

Prints build identity (`package_version`, `source_sha256`), installed `analyses`, `PDF_sets`, `EFT_terms`, `CKM_parameters` and the package's statistical entry points.

```sh
dysmeft capabilities --json
```

### `list-analyses`

Returns a JSON array with one summary entry per installed analysis (`analysis_id`, `label`, `title`, `arXiv`, `energy_TeV`, `kind`, `default`).

```sh
dysmeft list-analyses --json
```

### `describe`

Prints the full `card.yaml` metadata dictionary of one installed analysis (`ATLAS_ll_Run2`, `ATLAS_lnu_Run2`, `ATLAS_tautau_Run2`, `CMS_ll_Run2`, `CMS_lnu_Run2`, `CMS_taunu_Run2`, or `CMS_ll_Run3`), including references, bin labels, template archives, approximations and file checksums.

```sh
dysmeft describe CMS_ll_Run2 --json
```

### `list-coefficients`

Returns a JSON array of the independent Warsaw-basis entries. Each item has `key`, `real` (whether the entry is self-conjugate and real), and `five_flavour_DY` (whether it enters five-flavour Drell–Yan production). Pass `--relevant` to retain only entries with `five_flavour_DY: true`.

```sh
dysmeft list-coefficients --relevant --json
```

## Evaluating and profiling a point

### `evaluate`

Evaluates the likelihood at fixed nuisance coordinates without running a fit (calling `Likelihood.evaluate`).

```sh
dysmeft evaluate --basis down --set Clu_1111=.005 --json
```

Optional fixed-nuisance flags:

- `--pdf JSON_ARRAY`: PDF nuisance vector as a JSON array (length 40 for `PDF4LHC21_40`, 29 for `CT18NNLO_sym`; defaults to all zeros).
- `--experimental JSON_ARRAY`: experimental nuisance vector as a JSON array matching the selected datasets (265 entries for the default seven-analysis combination, ordered as in `experimental_nuisance_labels`; defaults to all zeros).

Example with a single-analysis card and an explicit PDF shift:

```sh
dysmeft evaluate --card my_card.yaml --set Clq3_1111=-0.002 \
  --pdf '[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]' --json
```

The JSON output contains `valid`, `chi2` (`null` when invalid or infinite), `labels`, `raw_dy_fb`, `dy_fb`, `reference_fb`, `ratio`, `mean`, `clipped_bins`, `invalid_bins`, `pdf_nuisance`, `experimental_nuisance`, `experimental_nuisance_labels`, `profiled` (`[]`) and `metadata`.

### `profile`

Minimises $\chi^2$ over the nuisance groups enabled by the card (`profile_pdf`, `profile_experimental`, and any CKM parameters listed in `profile_ckm`, calling `Likelihood.profile`).

```sh
dysmeft profile --card config/likelihood_card.yaml --json
dysmeft profile --basis down --set Clu_1111=.005 --set Clq1_1112=.01+.02j --json
```

To select a subset of analyses, switch to `CT18NNLO_sym`, use linear-only EFT terms, or float CKM parameters (for example `profile_ckm: [s12]`), pass a YAML card via `--card`.

The JSON output includes all fields of `evaluate` with `profiled` listing the fitted groups (`"PDF"`, `"experimental"`, `"CKM"`), plus `gradient_norm` and `starts`. When `profile_ckm` is non-empty, it also includes `ckm`, `ckm_pulls` and `ckm_penalty`.

## One- and two-dimensional scans

### `scan`

Runs a profile-likelihood scan over one or two individual Warsaw coefficients (calling `Likelihood.scan_1d` or `Likelihood.scan_2d`).

- `--axis KEY LOW HIGH N` (required): supply once for a 1D scan or twice with distinct keys for a 2D scan.
  - `KEY` is an independent coefficient key. A bare key (or `KEY.re`) scans the real part; `KEY.im` scans an independent imaginary part.
  - `LOW` and `HIGH` are the scan interval endpoints in TeV⁻².
  - `N` is the integer number of grid points along that axis (`np.linspace(LOW, HIGH, N)`).
- `--confidence FLOAT`: asymptotic confidence level (default `0.95`, giving $\Delta\chi^2 = 3.84146$ in 1D and $5.99146$ in 2D).

Any additional coefficients given via `--set` are held fixed at those values throughout the scan (if `--set` fixes one component of a complex coefficient, scanning its other component preserves the fixed component). To scan at fixed central nuisances, set `profile_pdf: false` and `profile_experimental: false` in the YAML card passed with `--card`.

Examples:

```sh
# 1D scan of a real coefficient
dysmeft scan --basis down --axis Clu_1111 -.06 .06 31 --json

# 1D scan of an imaginary part at 68% CL
dysmeft scan --card my_card.yaml --axis Clq1_1112.im -.05 .05 21 --confidence 0.68 --json

# 2D scan of two coefficients
dysmeft scan --basis down --axis Clu_1111 -.05 .05 13 --axis Ced_2211 -.1 .1 13 --json
```

Key JSON fields returned:

- **1D scan:** `coefficient`, `best`, `chi2_min`, `confidence`, `threshold`, `intervals`, `touches_bounds`, `x`, `delta_chi2`, `construction`, `profile_checks` (when nuisances are profiled) and `metadata`.
- **2D scan:** `coefficients`, `best`, `chi2_min`, `confidence`, `threshold`, `contours`, `touches_bounds`, `x`, `y`, `delta_chi2`, `refined`, `support_boundary_vertices`, `max_contour_midpoint_delta_chi2_error`, `max_contour_vertex_delta_chi2_error`, `construction` and `metadata`.

> **Correlated multi-coefficient directions.** The `scan` subcommand varies one or two individual Warsaw coefficients. To scan an affine direction that moves several coefficients together (such as universal $W$ and $Y$ parameters or lepton-flavour-universal combinations), use `fit.scan_line` or `fit.scan_plane` in Python; see [Scanning directions that move several coefficients](likelihood.md#scanning-directions-that-move-several-coefficients).

## Result metadata

Every `evaluate`, `profile` and `scan` result includes a `metadata` dictionary recording the package version, `source_sha256`, the full likelihood card, input data and template SHA-256 checksums, dataset references, PDF basis, input coefficients, units and declared modelling approximations. See [Result metadata](likelihood.md#result-metadata) for details.
