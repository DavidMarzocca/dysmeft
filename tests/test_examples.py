"""Every saved example scan matches the installed inputs and its boundaries reprofile correctly."""

import json
import runpy
from functools import cache
from pathlib import Path

import dysmeft as dy
import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
# Folder, scan script, function mapping the two scan coordinates to coefficients, PDF modes.
PLANES = {
    "WY": ("scan_wy.py", "plane_point", ("profiled",)),
    "LFU": ("scan_lfu.py", "lfu_coefficients", ("fixed", "profiled")),
    "TAU": ("scan_tau.py", "tau_coefficients", ("profiled",)),
    "Mu_Bottom": ("scan_mu_bottom.py", "mu_bottom_coefficients", ("profiled",)),
    "RD_ST": ("scan_rd_st.py", "rd_st_coefficients", ("profiled",)),
}
SCRIPTS = {
    name: runpy.run_path(str(EXAMPLES / name / script)) for name, (script, *_) in PLANES.items()
}
CASES = [
    pytest.param(name, members, mode, id=f"{name}-{'+'.join(members)}-{mode}")
    for name, (_, _, modes) in PLANES.items()
    for members in SCRIPTS[name]["SELECTIONS"]
    for mode in modes
]
ELECTRONS = EXAMPLES / "ee_operators"
ELECTRON_SCRIPT = runpy.run_path(str(ELECTRONS / "scan_profiles.py"))
ELECTRON_SCAN = json.loads((ELECTRONS / "profiles.json").read_text())
DILEPTON = ("ATLAS_ll_Run2", "CMS_ll_Run2", "CMS_ll_Run3")
LEPTON_NEUTRINO = ("ATLAS_lnu_Run2", "CMS_lnu_Run2")


@cache
def likelihood(members, profile_pdf, pdf_set="PDF4LHC21_40"):
    return dy.Likelihood(
        dy.Card(basis="down", analyses=members, profile_pdf=profile_pdf, pdf_set=pdf_set)
    )


def assert_current(scan, fit, origin):
    """Check the recorded build separately from the numerical inputs and fit results."""
    current = fit.metadata(origin)
    saved = scan["metadata"]
    assert saved["package_version"] == current["package_version"]
    assert saved["source_sha256"] == current["source_sha256"]
    for key in ("card", "input_sha256", "approximations"):
        assert saved[key] == json.loads(json.dumps(current[key]))
    assert "validation" not in saved


def test_examples_are_self_contained():
    """Each example folder holds its own scripts; nothing is shared between folders."""
    assert not list(EXAMPLES.glob("*.py"))
    folders = sorted(p.name for p in EXAMPLES.iterdir() if p.is_dir())
    assert folders == sorted([*PLANES, "ee_operators"])
    for folder in folders:
        text = "".join(p.read_text() for p in (EXAMPLES / folder).glob("*.py"))
        assert "sys.path" not in text and (EXAMPLES / folder / "README.md").is_file()


@pytest.mark.parametrize(("name", "members", "mode"), CASES)
def test_saved_plane_scan(name, members, mode):
    example, point = SCRIPTS[name], SCRIPTS[name][PLANES[name][1]]
    scan = json.loads((EXAMPLES / name / example["scan_name"](members, mode)).read_text())
    fit = likelihood(members, mode == "profiled")
    assert_current(scan, fit, point(0.0, 0.0))
    assert scan["confidence"] == 0.95
    assert scan["threshold"] == pytest.approx(5.991464547107979)
    assert scan["points_TeV_m2"] == {
        "origin": point(0.0, 0.0).to_mapping(),
        "x": point(1.0, 0.0).to_mapping(),
        "y": point(0.0, 1.0).to_mapping(),
    }
    checks, paths = scan["checks"], scan["contours"]
    assert checks["closed_components"] + checks["open_components"] == len(paths)
    assert checks["direct_vertices_per_component"] == 8
    if example["is_open_expected"](members):
        # A flat or weakly constrained direction: the region reaches the scanned rectangle.
        assert scan["touches_bounds"] and checks["closed_components"] == 0
    else:
        assert not scan["touches_bounds"] and checks["open_components"] == 0 and paths
        assert scan["refined"] and not any(scan["support_boundary_vertices"])
    if paths:
        assert scan["max_contour_midpoint_delta_chi2_error"] <= 0.015
        assert checks["max_direct_vertex_delta_chi2_error"] <= 1e-3
    sm = fit.profile_point(point(0.0, 0.0)).chi2
    assert sm - scan["chi2_min"] == pytest.approx(scan["delta_chi2_SM"], abs=1e-4)
    for path in paths:
        x, y = path[len(path) // 2]
        q = fit.profile_point(point(x, y)).chi2 - scan["chi2_min"]
        assert q == pytest.approx(scan["threshold"], abs=1e-3)


def test_electron_scan_inputs_and_figures():
    members = tuple(ELECTRON_SCAN["global_analyses"])
    assert members == ELECTRON_SCRIPT["ANALYSES"] == DILEPTON + LEPTON_NEUTRINO
    fit = likelihood(members, True)
    assert_current(ELECTRON_SCAN, fit, dy.Coefficients(basis="down"))
    card = ELECTRON_SCAN["metadata"]["card"]
    settings = ("basis", "pdf_set", "eft_terms", "profile_ckm", "profile_pdf", "profile_experimental")
    for key in settings:
        assert ELECTRON_SCAN[key] == card[key]
    assert ELECTRON_SCAN["confidence_thresholds"] == pytest.approx(
        {"68": 0.988946481478023, "95": 3.841458820694124}
    )
    names = [entry["name"] for entry in ELECTRON_SCAN["coefficients"]]
    assert tuple(names) == ELECTRON_SCRIPT["COEFFICIENTS"]
    assert len(set(names)) == 26
    assert {p.stem for p in ELECTRONS.glob("*.pdf")} == {*names, "summary"}
    for name in ("Ced_1111", "Ced_1122"):
        assert (ELECTRONS / f"{name}.png").is_file()


@cache
def electron_sm(members):
    return likelihood(members, True).profile_point(dy.Coefficients(basis="down")).chi2


@pytest.mark.parametrize("entry", ELECTRON_SCAN["coefficients"], ids=lambda entry: entry["name"])
def test_saved_electron_profiles(entry):
    name = entry["name"]
    expected = {"Global", *DILEPTON}
    if name.split("_")[0] in {"Clq3", "Cledq", "Clequ1", "Clequ3"}:
        expected.update(LEPTON_NEUTRINO)
    assert set(entry["profiles"]) == expected

    for selection, profile in entry["profiles"].items():
        members = tuple(ELECTRON_SCAN["global_analyses"]) if selection == "Global" else (selection,)
        fit = likelihood(members, True)
        minimum = profile["chi2_min"]
        assert electron_sm(members) - minimum == pytest.approx(profile["delta_chi2_sm"], abs=3e-4)
        best = dy.Coefficients(basis="down", values={name: profile["best_fit"]})
        assert fit.profile_point(best).chi2 == pytest.approx(minimum, abs=3e-4)

        assert np.all(np.diff(profile["x"]) > 0)
        curve = dict(zip(profile["x"], profile["delta_chi2"], strict=True))
        assert curve[0.0] == pytest.approx(profile["delta_chi2_sm"], abs=3e-4)
        assert curve[profile["best_fit"]] == pytest.approx(0.0, abs=3e-4)
        for level, threshold in ELECTRON_SCAN["confidence_thresholds"].items():
            assert profile["intervals"][level]
            for lower, upper in profile["intervals"][level]:
                assert profile["x"][0] < lower < upper < profile["x"][-1]
                for end in (lower, upper):
                    assert curve[end] == pytest.approx(threshold, abs=3e-4)
                    point = dy.Coefficients(basis="down", values={name: end})
                    delta_chi2 = fit.profile_point(point).chi2 - minimum
                    assert delta_chi2 == pytest.approx(threshold, abs=3e-4)
