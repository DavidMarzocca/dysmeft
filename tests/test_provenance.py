"""Installed source identity and shared proton directions across all seven datasets."""

import hashlib
import json
import tomllib
from importlib.resources import files
from pathlib import Path

import dysmeft as dy
import numpy as np
import pytest
from dysmeft import likelihood
from dysmeft.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_installed_build_matches_the_source_tree(capsys):
    manifest = {}
    for package, folder, pattern in (
        ("dysmeft", "src/dysmeft", "*.py"),
        ("dysmeft.config", "config", "*.py"),
        ("dysmeft.config", "config", "*.yaml"),
        ("dysmeft.data", "data", "*.py"),
        ("dysmeft.data", "data", "*/card.yaml"),
    ):
        base = ROOT / folder
        for path in base.glob(pattern):
            key = f"{package}/{path.relative_to(base).as_posix()}"
            manifest[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    info = dy.build_info()
    assert info == {"package_version": project["version"], "source_sha256": digest}
    main(["capabilities", "--json"])
    capabilities = json.loads(capsys.readouterr().out)
    fit = dy.Likelihood(dy.Card(basis="down", analyses=("CMS_ll_Run3",)))
    metadata = fit.metadata(dy.Coefficients(basis="down"))
    for key, value in info.items():
        assert metadata[key] == capabilities[key] == value
    pas = metadata["datasets"]["CMS_ll_Run3"]
    assert pas["report"] == "CMS-PAS-EXO-25-021" and "Figure 1" in pas["spectrum"]


@pytest.mark.parametrize(
    "fault, message",
    [
        ("missing", "fingerprints"),
        ("permuted", "fingerprints disagree"),
        ("confidence", "ErrorConfLevel"),
        ("wrong_set", "does not match"),
    ],
)
def test_wrong_grid_rejected_before_combination(monkeypatch, fault, message):
    original = likelihood.NCTemplates

    def altered_template(*args):
        template = original(*args)
        if template.metadata["analysis_id"] == "CMS_ll_Run2":
            pdf = template.metadata["pdf"]
            if fault == "missing":
                del pdf["file_sha256"]
            elif fault == "permuted":
                # Reverse one CT18 pair while retaining every grid file hash.
                hashes = pdf["file_sha256"]
                a, b = "CT18NNLO_0001.dat", "CT18NNLO_0002.dat"
                hashes[a], hashes[b] = hashes[b], hashes[a]
            elif fault == "confidence":
                pdf["ErrorConfLevel"] = 68
            else:
                template.metadata["set"] = "PDF4LHC21_40"
        return template

    monkeypatch.setattr(likelihood, "NCTemplates", altered_template)
    card = dy.Card(
        basis="down",
        analyses=("CMS_ll_Run2", "ATLAS_tautau_Run2"),
        pdf_set="CT18NNLO_sym",
    )
    with pytest.raises(ValueError, match=message):
        dy.Likelihood(card)


@pytest.mark.parametrize(
    "name, reference",
    [
        (
            "PDF4LHC21_40",
            "75bd5b820dcdf2061c35942b560a73a6e81fc3021813c42d50407cffab08e176",
        ),
        (
            "CT18NNLO_sym",
            "da38d8e2c724ef861df2c08f089bc7f845bd029330e965bb78eac5a9b3152634",
        ),
    ],
)
def test_signed_hessian_columns(name, reference):
    # Pin the actual (0,k) response of every SM, interference and square kernel.
    # This catches a silent column permutation even if a new archive and its card
    # have matching checksums and the original grid metadata is unchanged.
    basis = likelihood.pdf_basis(name)
    if name == "PDF4LHC21_40":
        assert basis["directions"] == [[i, 0] for i in range(1, 41)]
        assert basis["divisor"] == 1
    else:
        assert basis["directions"] == [[2 * i - 1, 2 * i] for i in range(1, 30)]
        assert basis["divisor"] == 2 * 1.645
    digest = hashlib.sha256()
    swapped = hashlib.sha256()
    for dataset in likelihood.available_analyses():
        path = files("dysmeft.data").joinpath(dataset, f"{name}.npz")
        with path.open("rb") as stream, np.load(stream, allow_pickle=False) as archive:
            indices = (archive["pdf_a"] == 0) & (archive["pdf_b"] > 0)
            np.testing.assert_array_equal(
                archive["pdf_b"][indices], np.arange(1, len(basis["directions"]) + 1)
            )
            for key in ("S", "L", "Q"):
                columns = archive[key][..., indices].astype("<f8")
                digest.update(columns.tobytes())
                if dataset == "CMS_ll_Run2":
                    columns[..., [0, 1]] = columns[..., [1, 0]]
                swapped.update(columns.tobytes())
    assert digest.hexdigest() == reference
    assert swapped.hexdigest() != reference
