# Coefficient conventions, mass-basis contact couplings and templates

This guide defines the Warsaw-basis semileptonic operators, the mass-basis four-fermion contact interactions in which all DYSMEFT templates are stored, their tree-level matching and SM interference sign anchors, and the common layout of the neutral- and charged-current cross-section templates. It also shows how to use `dysmeft` directly in terms of mass-basis contact couplings without going through the SMEFT matching.

## Electroweak inputs and CKM matrix

Tree-level hard amplitudes are evaluated in the $G_\mu$ scheme with fixed gauge-boson widths and the central PDG 2026 inputs stored in [`config/sm_inputs.yaml`](../config/sm_inputs.yaml):

- $G_F = 1.1663785 \times 10^{-5}~\mathrm{GeV}^{-2}$,
- $m_Z = 91.1879~\mathrm{GeV}$, $\Gamma_Z = 2.4955~\mathrm{GeV}$,
- $m_W = 80.3625~\mathrm{GeV}$, $\Gamma_W = 2.14~\mathrm{GeV}$.

These fix $v = (\sqrt{2} G_F)^{-1/2}$, $s_W^2 = 1 - m_W^2/m_Z^2$, $g = 2 m_W / v$, and $e_{\mathrm{em}}^2 = 4\pi \alpha_{G_\mu} = g^2 s_W^2$.

The unitary CKM matrix $V$ uses the standard PDG parametrisation with up-type rows and down-type columns, built from $s_{12} = 0.22517$, $s_{13} = 0.003763$, $s_{23} = 0.04189$, and $\delta = 1.154~\mathrm{rad}$ (`s12`, `s13`, `s23`, `delta_rad`). By default these are fixed; see [Floating CKM parameters](likelihood.md#floating-ckm-parameters) for overrides and profiling.

## Warsaw-basis operators and conventions

Assuming lepton-number conservation, the dimension-six semileptonic Lagrangian in the Warsaw basis is

$$
\mathcal{L}_{\mathrm{SMEFT}} = \mathcal{L}_{\mathrm{SM}} + \sum_{x,p,r,s,t} C_x^{[prst]} O_x^{[prst]} ,
$$

with an implicit Hermitian conjugate for the three non-Hermitian classes. The inverse squared heavy scale is absorbed into the Wilson coefficients $C_x^{[prst]}$, which are expressed in $\mathrm{TeV}^{-2}$ at the nominal reference scale $\mu_0 = 2~\mathrm{TeV}$. In code, each key is the operator name followed by four 1-based flavour indices `prst` in field order, for example `Clq3_2211`.

| Name | Operator | Index order `prst` |
| --- | --- | --- |
| `Clq1` | $(\bar\ell_p \gamma_\mu \ell_r)(\bar q_s \gamma^\mu q_t)$ | lepton pair, quark pair |
| `Clq3` | $(\bar\ell_p \gamma_\mu \tau^I \ell_r)(\bar q_s \gamma^\mu \tau^I q_t)$ | lepton pair, quark pair |
| `Clu` | $(\bar\ell_p \gamma_\mu \ell_r)(\bar u_s \gamma^\mu u_t)$ | lepton pair, quark pair |
| `Cld` | $(\bar\ell_p \gamma_\mu \ell_r)(\bar d_s \gamma^\mu d_t)$ | lepton pair, quark pair |
| `Cqe` | $(\bar q_p \gamma_\mu q_r)(\bar e_s \gamma^\mu e_t)$ | **quark pair, lepton pair** |
| `Ceu` | $(\bar e_p \gamma_\mu e_r)(\bar u_s \gamma^\mu u_t)$ | lepton pair, quark pair |
| `Ced` | $(\bar e_p \gamma_\mu e_r)(\bar d_s \gamma^\mu d_t)$ | lepton pair, quark pair |
| `Cledq` | $(\bar\ell_p^a e_r)(\bar d_s q_t^a)$ | lepton pair, quark pair |
| `Clequ1` | $(\bar\ell_p^a e_r)\,\epsilon_{ab}\,(\bar q_s^b u_t)$ | lepton pair, quark pair |
| `Clequ3` | $(\bar\ell_p^a \sigma_{\mu\nu} e_r)\,\epsilon_{ab}\,(\bar q_s^b \sigma^{\mu\nu} u_t)$ | lepton pair, quark pair |

Conventions:

- $\ell, q$ are left-handed $\mathrm{SU}(2)_L$ doublets and $e, u, d$ are right-handed singlets; colour is contracted within each quark bilinear; $\tau^I$ are the Pauli matrices, $\epsilon_{12} = +1$, $\sigma_{\mu\nu} = \frac{i}{2}[\gamma_\mu, \gamma_\nu]$, and $P_{L,R} = (1 \mp \gamma_5)/2$.
- Charged leptons and right-handed quarks are in their mass eigenstates, with three massless left-handed neutrinos.
- The seven vector classes satisfy Hermiticity, $C_x^{[prst]} = (C_x^{[rpts]})^*$, giving $81$ real parameters each. The three scalar and tensor classes have $81$ independent complex ($162$ real) entries each. Of the $1053$ real parameters, $855$ contain no right-handed top quark, $846$ enter five-flavour Drell–Yan across all lepton flavours, and $546$ enter the flavour-conserving NC and inclusive CC final states.
- `Cqe` carries its quark indices first and lepton indices second, matching the field order of the operator.
- **Quark-doublet basis.** Every SMEFT input requires an explicit basis (`"down"` or `"up"`). Left-handed quark doublets expand into mass eigenstates $u_{Lj}, d_{Li}$ via two unitary matrices $U_u, U_d$:

$$
q_s = \begin{pmatrix} (U_u)_{sj}\, u_{Lj} \\ (U_d)_{si}\, d_{Li} \end{pmatrix}, \qquad U_u^\dagger U_d = V .
$$

The down-aligned basis sets $(U_u, U_d) = (V^\dagger, \mathbf{1})$ and the up-aligned basis sets $(U_u, U_d) = (\mathbf{1}, V)$. All three weak generations are summed during the rotation before restricting the initial-state quarks to the five active flavours $u, c$ and $d, s, b$.
- **WCxf exchange.** DYSMEFT maps `basis="down"` to WCxf `"Warsaw"` and `basis="up"` to `"Warsaw up"`, converting between $\mathrm{GeV}^{-2}$ (WCxf) and $\mathrm{TeV}^{-2}$ (`dysmeft`) while preserving the scale as metadata. Any running to $2~\mathrm{TeV}$ must be performed externally (for instance with `wilson`).

## Mass-basis contact interactions and tree-level matching

All cross-section templates in DYSMEFT are computed in terms of complex mass-basis four-fermion contact couplings $\varepsilon$ in $\mathrm{TeV}^{-2}$, expressed with mass-eigenstate Dirac spinors $u, d, e, \nu$ and explicit chiral projectors $P_{L,R}$. Because these couplings are defined in the mass basis, the templates are completely independent of the weak quark basis and of the CKM matrix.

In the matching formulas below, for fixed lepton indices $p, r \in \{1,2,3\}$ we write $C_x$ for the $3 \times 3$ quark-flavour matrix $(C_x)_{st} = C_x^{[prst]}$, except that $(C_{qe})_{st} = C_{qe}^{[stpr]}$. Each matching relation is a matrix equation whose $(i,j)$ element multiplies the indicated mass-basis current, with $i,j \in \{u,c\}$ for up-type quarks and $i,j \in \{d,s,b\}$ for down-type quarks.

### Neutral currents

For $q_j \bar q_i \to e_p^- e_r^+$ ($q = u, d$), the vector, scalar and tensor contact Lagrangians (with implicit flavour sums over $p, r, i, j$) are

$$
\mathcal{L}_{\mathrm{NC}}^{V} = \sum_{q=u,d} \sum_{X,Y=L,R} \varepsilon_{XY}^{q,prij}\, (\bar e_p \gamma_\mu P_Y e_r)(\bar q_i \gamma^\mu P_X q_j) ,
$$

$$
\mathcal{L}_{\mathrm{NC}}^{S,T} = (\bar e_p P_R e_r) \Big[ \varepsilon_S^{d,prij}\, (\bar d_i P_L d_j) + \varepsilon_S^{u,prij}\, (\bar u_i P_R u_j) \Big] + \varepsilon_T^{u,prij}\, (\bar e_p \sigma_{\mu\nu} P_R e_r)(\bar u_i \sigma^{\mu\nu} P_R u_j) + \mathrm{h.c.}
$$

In $\varepsilon_{XY}^{q}$, the **first** chirality index $X$ refers to the quark current and the **second** index $Y$ refers to the lepton current. Hermiticity of $\mathcal{L}_{\mathrm{NC}}^{V}$ requires $(\varepsilon_{XY}^{q,prij})^* = \varepsilon_{XY}^{q,rpji}$ (in particular, flavour-diagonal entries $\varepsilon_{XY}^{q,ppii}$ are real). The conjugate scalar and tensor currents exchange the two flavour labels in each bilinear, reverse both chiral projectors, and carry the complex-conjugated coupling.

| Contact coupling | Mass-basis current | Up-type ($q = u$) | Down-type ($q = d$) |
| --- | --- | --- | --- |
| $\varepsilon_{LL}^{q}$ | $(\bar e_p \gamma_\mu P_L e_r)(\bar q_i \gamma^\mu P_L q_j)$ | $U_u^\dagger \big(C_{\ell q}^{(1)} - C_{\ell q}^{(3)}\big) U_u$ | $U_d^\dagger \big(C_{\ell q}^{(1)} + C_{\ell q}^{(3)}\big) U_d$ |
| $\varepsilon_{LR}^{q}$ | $(\bar e_p \gamma_\mu P_R e_r)(\bar q_i \gamma^\mu P_L q_j)$ | $U_u^\dagger C_{qe} U_u$ | $U_d^\dagger C_{qe} U_d$ |
| $\varepsilon_{RL}^{q}$ | $(\bar e_p \gamma_\mu P_L e_r)(\bar q_i \gamma^\mu P_R q_j)$ | $C_{\ell u}$ | $C_{\ell d}$ |
| $\varepsilon_{RR}^{q}$ | $(\bar e_p \gamma_\mu P_R e_r)(\bar q_i \gamma^\mu P_R q_j)$ | $C_{eu}$ | $C_{ed}$ |
| $\varepsilon_S^{q}$ | $(\bar e_p P_R e_r)(\bar u_i P_R u_j)$ or $(\bar e_p P_R e_r)(\bar d_i P_L d_j)$ | $-U_u^\dagger C_{\ell equ}^{(1)}$ | $C_{\ell edq} U_d$ |
| $\varepsilon_T^{q}$ | $(\bar e_p \sigma_{\mu\nu} P_R e_r)(\bar u_i \sigma^{\mu\nu} P_R u_j)$ | $-U_u^\dagger C_{\ell equ}^{(3)}$ | $0$ |

The minus signs in $\varepsilon_S^{u}$ and $\varepsilon_T^{u}$ come from $\epsilon_{21} = -1$ when expanding the $\mathrm{SU}(2)_L$ contraction in $O_{\ell equ}^{(1,3)}$. There is no down-type tensor contact at dimension six.

**SM interference sign anchor.** For flavour-diagonal transitions ($p = r$, $i = j$), the tree-level $\gamma$ and $Z$ exchange adds

$$
F_{XY}^{q,\mathrm{SM}}(\hat s) = \frac{e_{\mathrm{em}}^2 Q_q Q_e}{\hat s} + \frac{g_{ZX}^q g_{ZY}^e}{\hat s - m_Z^2 + i m_Z \Gamma_Z} , \qquad g_{ZX}^f = \frac{2 m_Z}{v}\big(T^3_{fX} - Q_f s_W^2\big)
$$

directly to $\varepsilon_{XY}^{q,ppii}$ (with $Q_e = -1$, $Q_u = +2/3$, $Q_d = -1/3$, $T^3_{eL} = T^3_{dL} = -1/2$, $T^3_{uL} = +1/2$, and $T^3_{fR} = 0$). This fixes the sign of SM–contact interference unambiguously for the $+C_x O_x$ and $+\varepsilon O_{\mathrm{contact}}$ conventions (for instance, in $u \bar u \to \ell^- \ell^+$ at $\hat s \gg m_Z^2$, both $Q_u Q_e < 0$ and $g_{ZL}^u g_{ZL}^e < 0$, so a negative $\varepsilon_{LL}^{u}$ interferes constructively with the SM amplitude).

### Charged currents

For $u_j \bar d_i \to \nu_p e_r^+$ (with $i \in \{d,s,b\}$ and $j \in \{u,c\}$, and implicit flavour sums over $p, r, i, j$), the contact Lagrangian is

$$
\mathcal{L}_{\mathrm{CC}} = \varepsilon_V^{prij}\, (\bar\nu_p \gamma_\mu P_L e_r)(\bar d_i \gamma^\mu P_L u_j) + (\bar\nu_p P_R e_r)\Big[ \varepsilon_{S_L}^{prij}\, (\bar d_i P_L u_j) + \varepsilon_{S_R}^{prij}\, (\bar d_i P_R u_j) \Big] + \varepsilon_T^{prij}\, (\bar\nu_p \sigma_{\mu\nu} P_R e_r)(\bar d_i \sigma^{\mu\nu} P_R u_j) + \mathrm{h.c.}
$$

Expanding the left-handed quark doublets gives:

| Contact coupling | Mass-basis current | General matching | Down basis ($U_u = V^\dagger, U_d = \mathbf{1}$) | Up basis ($U_u = \mathbf{1}, U_d = V$) |
| --- | --- | --- | --- | --- |
| $\varepsilon_V$ | $(\bar\nu_p \gamma_\mu P_L e_r)(\bar d_i \gamma^\mu P_L u_j)$ | $2\, U_d^\dagger C_{\ell q}^{(3)} U_u$ | $2\, C_{\ell q}^{(3)} V^\dagger$ | $2\, V^\dagger C_{\ell q}^{(3)}$ |
| $\varepsilon_{S_L}$ | $(\bar\nu_p P_R e_r)(\bar d_i P_L u_j)$ | $C_{\ell edq} U_u$ | $C_{\ell edq} V^\dagger$ | $C_{\ell edq}$ |
| $\varepsilon_{S_R}$ | $(\bar\nu_p P_R e_r)(\bar d_i P_R u_j)$ | $U_d^\dagger C_{\ell equ}^{(1)}$ | $C_{\ell equ}^{(1)}$ | $V^\dagger C_{\ell equ}^{(1)}$ |
| $\varepsilon_T$ | $(\bar\nu_p \sigma_{\mu\nu} P_R e_r)(\bar d_i \sigma^{\mu\nu} P_R u_j)$ | $U_d^\dagger C_{\ell equ}^{(3)}$ | $C_{\ell equ}^{(3)}$ | $V^\dagger C_{\ell equ}^{(3)}$ |

**SM interference sign anchor.** For $u_j \bar d_i \to \nu_p e_r^+$, tree-level $W^+$ exchange adds

$$
F^{\mathrm{SM},prij}_{\mathrm{CC}}(\hat s) = \delta_{pr}\, \frac{g^2 V_{ji}^*}{2(\hat s - m_W^2 + i m_W \Gamma_W)}
$$

to $\varepsilon_V^{prij}$. For the charge-conjugate process $d_i \bar u_j \to e_r^- \bar\nu_p$, both the contact couplings $\varepsilon$ and the CKM factor $V_{ji}^*$ are complex-conjugated, while the $+i m_W \Gamma_W$ width term keeps its sign. Charged-current observables sum the squared amplitudes incoherently over the three unobserved massless neutrino flavours $p \in \{1,2,3\}$; lepton-flavour-violating entries ($p \neq r$) therefore contribute at quadratic order without interfering with the SM, and the PMNS matrix cancels identically.

### Interference selection rules

In the massless-fermion limit, squaring $\mathcal{A}_{\mathrm{SM}} + \mathcal{A}_{\mathrm{contact}}$ yields a quadratic form in $\boldsymbol{\varepsilon}$ with three structural properties that govern the template layout:

1. **SM–contact interference (linear in $\boldsymbol{\varepsilon}$)** arises only for vector couplings with the same external flavours and chiralities as SM gauge exchange:
   - In NC, only the $20$ real flavour-diagonal couplings $\varepsilon_{XY}^{q,ppii}$ ($5$ active quarks $\times 4$ chiralities) interfere with $\gamma/Z$ exchange, independently of $V$.
   - In CC, only the lepton-diagonal couplings $\varepsilon_V^{rrij}$ interfere with $W$ exchange. Because both $V_{ji}$ and the $W$ propagator are complex, the interference depends on both $\operatorname{Re}(V_{ji} \varepsilon_V^{rrij})$ (dispersive part) and $\operatorname{Im}(V_{ji} \varepsilon_V^{rrij})$ (absorptive $\Gamma_W$ part, with opposite signs for $\ell^+ \nu$ and $\ell^- \bar\nu$).
2. **Contact–contact interference (quadratic off-diagonal terms)** vanishes between distinct external flavours and distinct chiralities, except for scalar–tensor pairs sharing the same external chiralities: $\operatorname{Re}\big[\varepsilon_S^{u,prij} (\varepsilon_T^{u,prij})^*\big]$ in up-type NC and $\operatorname{Re}\big[\varepsilon_{S_R}^{prij} (\varepsilon_T^{prij})^*\big]$ in CC. These terms are odd in $\cos\theta^*$ and survive forward–backward binning (such as the Collins–Soper hemispheres in `CMS_ll_Run2`); they are retained in every template.
3. **Finite $\tau$ mass and polarisation.** In `ATLAS_tautau_Run2`, keeping the physical $\tau$ mass and helicity-resolved hadronic $\tau$ decays separates the acceptances of opposite lepton chiralities (`VLL` vs `VRR`, `VLR` vs `VRL`) and introduces small $\mathcal{O}(m_\tau^2/\hat s)$ same-helicity `VLL`–`VLR` and `VRL`–`VRR` cross terms, all retained in its quadratic slot map.

## Cross-section templates

Every dataset ships two template archives, `PDF4LHC21_40.npz` and `CT18NNLO_sym.npz`, storing precomputed leading-order five-flavour cross-section kernels (in $\mathrm{fb}$ for SM terms, $\mathrm{fb}\,\mathrm{TeV}^2$ for linear terms, and $\mathrm{fb}\,\mathrm{TeV}^4$ for quadratic terms) at factorisation scale $\mu_F = \sqrt{\hat s}$.

### Bilinear Hessian PDF packing

For each active parton species $p$, the Hessian PDF set expands linearly around its central density $f_p^{(0)}$ in terms of $N_{\mathrm{eig}}$ nuisance parameters $\boldsymbol{\lambda}$ ($N_{\mathrm{eig}} = 40$ for `PDF4LHC21_40`, $N_{\mathrm{eig}} = 29$ for `CT18NNLO_sym`):

$$
f_p(x, \mu_F; \boldsymbol{\lambda}) = f_p^{(0)}(x, \mu_F) + \sum_{\alpha=1}^{N_{\mathrm{eig}}} \lambda_\alpha\, \delta f_p^{(\alpha)}(x, \mu_F) .
$$

Because a hadronic cross section convolves two beam densities, every bin cross section is an exact bilinear form in $u = (1, \lambda_1, \dots, \lambda_{N_{\mathrm{eig}}})$:

$$
\sigma_{\mathrm{DY}}^{I}(\boldsymbol{\varepsilon}, \boldsymbol{\lambda}, V) = \sum_{A,B=0}^{N_{\mathrm{eig}}} u_A u_B\, K_{AB}^{I}(\boldsymbol{\varepsilon}, V) .
$$

The symmetric matrix $K_{AB}^{I}$ retains both the quadratic SM PDF shifts and all mixed PDF–contact terms. Its off-diagonal entries ($A < B$) are computed from the symmetrised two-beam product $\frac{1}{2}\big(f_1^{(A)} f_2^{(B)} + f_1^{(B)} f_2^{(A)}\big)$ and stored in each archive as the packed upper triangle $0 \le A \le B \le N_{\mathrm{eig}}$ indexed by `pdf_a` and `pdf_b` ($861$ entries for `PDF4LHC21_40`, $465$ for `CT18NNLO_sym`). At runtime, `bin_kernel` sums the SM, linear and (optionally) quadratic contact kernels and expands the packed triangle back to the symmetric $(N_{\mathrm{bin}}, N_{\mathrm{eig}} + 1, N_{\mathrm{eig}} + 1)$ array $K_{AB}^{I}$.

### Offline construction across the seven analyses

The templates are computed offline once per analysis and PDF set, using two methods depending on the final state:

- **Light-lepton datasets** (`ATLAS_ll_Run2`, `CMS_ll_Run2`, `CMS_ll_Run3`, `ATLAS_lnu_Run2`, `CMS_lnu_Run2`): direct Gauss–Legendre numerical integration of the analytic LO partonic differential cross sections against the two-beam Hessian PDF products over each bin's kinematic acceptance, folded with the published detector efficiency and mass resolution for `ATLAS_ll_Run2` and `CMS_ll_Run3`.
- **Hadronic-$\tau$ datasets** (`ATLAS_tautau_Run2`, `CMS_taunu_Run2`): LO five-flavour events generated with MadGraph5 + Pythia8 with helicity-resolved hadronic $\tau$ decays, analytically reweighted to every mass-basis contact structure and two-beam Hessian PDF product $(A, B)$, and normalised to the analytic LO differential cross section in phase-space strata.

Regardless of how the kernels were produced offline, every dataset uses one of two uniform archive layouts and reader classes: `NCTemplates` or `CCTemplates`.

### Neutral-current archive layout (`NCTemplates`)

Used by `ATLAS_ll_Run2`, `CMS_ll_Run2`, `CMS_ll_Run3` and `ATLAS_tautau_Run2`. For each bin $I$ (with charged-lepton flavour $p \in \{1,2,3\}$), the reader extracts $86$ real mass-basis contact coordinates $\varepsilon_x$ listed in the archive's `coordinates` array (shape `(86, 5)`, rows `(family, current, i, j, part)` with 0-based quark indices):

- **Up-type ($32$ coordinates):** $4$ real diagonal vector entries (`VLL`, `VLR`, `VRL`, `VRR`) for $(i,j) = (0,0)$ and $(1,1)$, $8$ real/imaginary off-diagonal vector entries for $(i,j) = (0,1)$, plus real and imaginary parts of `S` and `T` for all four pairs $(0,0),(0,1),(1,0),(1,1)$.
- **Down-type ($54$ coordinates):** $12$ real diagonal vector entries for $(0,0),(1,1),(2,2)$, $24$ real/imaginary off-diagonal vector entries for $(0,1),(0,2),(1,2)$, plus real and imaginary parts of `S` for all nine pairs $(i,j) \in \{0,1,2\}^2$.

Notice that for NC vector couplings, the archive indexes only the upper quark triangle $i \le j$: Hermiticity $\varepsilon_{XY}^{q,ppji} = (\varepsilon_{XY}^{q,ppij})^*$ is assumed and both $q_j\bar q_i$ and $q_i\bar q_j$ initial states are already summed into the $i < j$ kernel. Down-type tensor entries are absent.

The packed upper-triangle PDF kernel in bin $I$ is assembled from `S`, `L`, `Q`, `linear_x` and `quadratic_terms`:

$$
K_{\mathrm{packed}}^{I} = S^{I} + \sum_{k=0}^{19} \varepsilon_{x_k}\, L^{I}_{k} + \sum_{(x,y,s)\,\in\,\mathtt{quadratic\_terms}} \varepsilon_x \varepsilon_y\, Q^{I}_{s} ,
$$

where `linear_x` selects the $20$ diagonal vector coordinates, and `quadratic_terms` maps monomials $\varepsilon_x \varepsilon_y$ onto compressed kernel slots `s` in `Q` ($33$ slots for the $94$ light-lepton monomials, where chiralities with identical unpolarised squared acceptances share a kernel; $75$ slots for the $120$ helicity-resolved monomials in `ATLAS_tautau_Run2`). Setting `quadratic=False` drops the `Q` sum.

### Charged-current archive layout (`CCTemplates`)

Used by `ATLAS_lnu_Run2`, `CMS_lnu_Run2` and `CMS_taunu_Run2`. All CC templates are CKM-free and stored separately for the six mass-basis quark pairs `quark_pairs` = `[(0,0), (0,1), (1,0), (1,1), (2,0), (2,1)]`, corresponding to `pair_labels` = `(du, dc, su, sc, bu, bc)` with $i \in \{0,1,2\}$ for $(d,s,b)$ and $j \in \{0,1\}$ for $(u,c)$. Any electric-charge selection (`+1`, `-1`, or `0` for charge-summed bins) is already encoded inside the stored per-bin kernels.

For a bin $I$ with charged-lepton flavour $r$ and CKM matrix $V$:

- **`S`** has shape `(n_bins, 6, n_pack)` and is weighted by $|V_{ji}|^2$ per pair $k = (i,j)$.
- **`L`** has shape `(n_bins, 12, n_pack)` (six pairs $\times$ `["re", "im"]`) and is weighted by $\operatorname{Re}(V_{ji} \varepsilon_V^{rrij})$ and $\operatorname{Im}(V_{ji} \varepsilon_V^{rrij})$ (diagonal neutrino flavour $p = r$).
- **`Q`** has shape `(n_bins, 24, n_pack)` (six pairs $\times$ `["V", "S", "T", "ST"]`) and sums incoherently over all three unobserved neutrino flavours $p \in \{1,2,3\}$:
  - `V`: $\sum_p |\varepsilon_V^{prij}|^2$,
  - `S`: $\sum_p \big(|\varepsilon_{S_L}^{prij}|^2 + |\varepsilon_{S_R}^{prij}|^2\big)$,
  - `T`: $\sum_p |\varepsilon_T^{prij}|^2$,
  - `ST`: $\sum_p \operatorname{Re}\big(\varepsilon_{S_R}^{prij} (\varepsilon_T^{prij})^*\big)$.

The fixed central SM denominator `templates.reference` is always computed from `S[:, :, 0]` with the packaged reference CKM matrix $V_{\mathrm{ref}}$, even when a card overrides `ckm` or profiles CKM parameters.

After `bin_kernel` constructs $K_{AB}^{I}$, the statistical model contracts it with $u_A u_B$, applies final-bin clipping, and forms the rescaling ratio $R_I$ as described in the [likelihood guide](likelihood.md#prediction).

## Python entry points

### Warsaw-basis SMEFT workflow

```python
import dysmeft as dy

c = dy.Coefficients(basis="down", values={"Clu_2212": {"re": 0.2, "im": -0.1}})
eps = dy.contacts(c)
record = c.to_wcxf()
restored = dy.Coefficients.from_wcxf(record)
project_values = c.to_mapping()  # JSON/YAML coefficient values in TeV^-2
```

Project input enforces real self-conjugate entries exactly. WCxf import also accepts the rounding residue from an external unitary rotation when the imaginary part is within eight units in the last place of the real part; larger imaginary parts raise an error.

The flavour maps and CKM construction use JAX `complex128`/`float64`. The lowest-level SMEFT map `dy.mass_couplings(tensors, basis, vckm)` takes a `(10, 3, 3, 3, 3)` array in the order of `dy.OPERATORS`, and `dy.rotate_basis(tensors, source, target, vckm)` converts Warsaw tensors between `"down"` and `"up"`.

### Working directly in mass-basis contact couplings

You can evaluate or profile the likelihood directly at arbitrary mass-basis contact couplings without imposing SMEFT matching relations, by constructing a `Contacts` container and passing it to each template block's `bin_kernel` method.

The container `dy.Contacts(up, down, cc)` holds three named tuples with **0-based** axes in $\mathrm{TeV}^{-2}$ (`complex128`):

| Field | Shape | Axis meaning |
| --- | --- | --- |
| `up.vector` | `(2, 2, 3, 3, 2, 2)` | `(quark L/R, lepton L/R, p, r, i, j)` with $i,j \in \{u,c\}$ |
| `up.scalar`, `up.tensor` | `(3, 3, 2, 2)` | `(p, r, i, j)` with $i,j \in \{u,c\}$ |
| `down.vector` | `(2, 2, 3, 3, 3, 3)` | `(quark L/R, lepton L/R, p, r, i, j)` with $i,j \in \{d,s,b\}$ |
| `down.scalar`, `down.tensor` | `(3, 3, 3, 3)` | `(p, r, i, j)` with $i,j \in \{d,s,b\}$ (`down.tensor` is unused) |
| `cc.vector`, `cc.scalar_ledq`, `cc.scalar_lequ`, `cc.tensor` | `(3, 3, 3, 2)` | `(neutrino p, charged lepton r, down i, up j)` |

When populating `Contacts` by hand, keep four constraints in mind:

1. **NC vector Hermiticity:** `NCTemplates` reads only the upper quark triangle $i \le j$ of `up.vector` and `down.vector`, and only the real part on the diagonal $i = j$. Always write off-diagonal NC vector couplings into $(i, j)$ with $i < j$ (and set $(j, i)$ to their complex conjugate for consistency); writing only into $i > j$ has no effect.
2. **Supported Lorentz structures:** the bundled templates cover the contact terms in $\mathcal{L}_{\mathrm{NC}}$ and $\mathcal{L}_{\mathrm{CC}}$ above. In particular, `down.tensor` is ignored, and right-handed quark CC vector currents $(\bar\nu P_L e)(\bar d \gamma^\mu P_R u)$ are not represented in `CCTemplates`.
3. **Lepton flavours:** the seven default NC datasets read only flavour-diagonal entries $p = r$ (`0` for $e$, `1` for $\mu$, `2` for $\tau$), whereas CC datasets sum over all three neutrino flavours $p \in \{0, 1, 2\}$ for the bin's charged lepton $r$.
4. **Linear vs quadratic mode:** pass `quadratic=True` (default) or `quadratic=False` to `bin_kernel`. The card's `basis` field is unused when supplying `Contacts` directly, while `fit.vckm` supplies the SM CKM matrix for CC channels.

Example: switch on a single flavour-diagonal up-quark NC contact $\varepsilon_{LL}^{u,1111} = -0.02~\mathrm{TeV}^{-2}$ (without touching the down-quark or CC couplings, which SMEFT's $\mathrm{SU}(2)_L$ invariance would otherwise correlate) and profile all PDF and experimental nuisances across the default seven-analysis likelihood:

```python
import dysmeft as dy
import jax.numpy as jnp
from dysmeft.flavour import Charged

fit = dy.Likelihood(dy.Card(basis="down"))

# Start from zeroed mass-basis contact tensors (in TeV^-2).
up_vector = jnp.zeros((2, 2, 3, 3, 2, 2), dtype=jnp.complex128)
up_vector = up_vector.at[0, 0, 0, 0, 0, 0].set(-0.02)  # (q=L, l=L, e, e, u, u)

couplings = dy.Contacts(
    up=dy.Neutral(
        vector=up_vector,
        scalar=jnp.zeros((3, 3, 2, 2), dtype=jnp.complex128),
        tensor=jnp.zeros((3, 3, 2, 2), dtype=jnp.complex128),
    ),
    down=dy.Neutral(
        vector=jnp.zeros((2, 2, 3, 3, 3, 3), dtype=jnp.complex128),
        scalar=jnp.zeros((3, 3, 3, 3), dtype=jnp.complex128),
        tensor=jnp.zeros((3, 3, 3, 3), dtype=jnp.complex128),
    ),
    cc=Charged(
        vector=jnp.zeros((3, 3, 3, 2), dtype=jnp.complex128),
        scalar_ledq=jnp.zeros((3, 3, 3, 2), dtype=jnp.complex128),
        scalar_lequ=jnp.zeros((3, 3, 3, 2), dtype=jnp.complex128),
        tensor=jnp.zeros((3, 3, 3, 2), dtype=jnp.complex128),
    ),
)

# Assemble the signed bin-by-PDF kernels (in fb) directly from Contacts.
blocks = [
    t.bin_kernel(couplings, fit.vckm, quadratic=(fit.card.eft_terms == "quadratic"))
    for t in fit.template_blocks
]
kernel = blocks[0] if len(blocks) == 1 else jnp.concatenate(blocks, axis=0)

# Fixed-nuisance evaluation and full nuisance profile:
raw_fb, expected_mean, chi2_fixed = fit.model.values(
    kernel,
    jnp.zeros(kernel.shape[-1] - 1),
    jnp.zeros(fit.model.n_experimental),
)
profiled = fit.fit_kernel(kernel)
print(float(chi2_fixed), profiled.chi2)
```

For a 1D scan along an arbitrary direction in contact space, pass a function `x -> kernel(x)` to `result, _ = fit.model.scan_profile_line(kernel_fn, bounds, points=..., pdf_free=..., exp_free=...)`.

## References

- [Warsaw basis definitions](https://arxiv.org/abs/1008.4884)
- [WCxf standard](https://arxiv.org/abs/1712.05298)
- [PDG 2026 CKM review](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-ckm-matrix.pdf)
- [Likelihood, rescaling and nuisance models](likelihood.md)
- [Command-line interface](dysmeft_CLI.md)
