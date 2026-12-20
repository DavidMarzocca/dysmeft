"""The totals quoted in the public documents agree with the installed inputs."""

from pathlib import Path

import dysmeft as dy
import numpy as np
import pytest
from dysmeft.likelihood import available_analyses

ROOT = Path(__file__).resolve().parents[1]
CMS = ("CMS_ll_Run2", "CMS_ll_Run3", "CMS_lnu_Run2", "CMS_taunu_Run2")


@pytest.fixture(scope="module")
def sizes():
    """Bins and dataset-specific nuisance coordinates of every default dataset, in card order."""
    out = {}
    for name in dy.Card(basis="down").analyses:
        fit = dy.Likelihood(dy.Card(basis="down", analyses=(name,)))
        info = fit.datasets[name]
        counts = None
        if info["likelihood_type"] == "poisson":
            counts = np.asarray(fit.model.counts)
        out[name] = {
            "bins": len(fit.labels),
            "nuisances": fit.model.n_experimental,
            "empty": 0 if counts is None else int(np.sum(counts == 0)),
            "channel": info["channel_type"],
            "likelihood": info["likelihood_type"],
        }
    return out


def test_default_combination_matches_its_parts(sizes):
    fit = dy.Likelihood(dy.Card(basis="down"))
    assert len(fit.labels) == sum(s["bins"] for s in sizes.values())
    assert fit.model.n_experimental == sum(s["nuisances"] for s in sizes.values())


def test_documented_totals(sizes):
    bins = sum(s["bins"] for s in sizes.values())
    nuisances = sum(s["nuisances"] for s in sizes.values())
    empty = sum(s["empty"] for s in sizes.values())
    counting_cc = sum(
        s["bins"] for s in sizes.values() if (s["channel"], s["likelihood"]) == ("cc", "poisson")
    )
    unfolded_cc = sum(
        s["bins"] for s in sizes.values() if (s["channel"], s["likelihood"]) == ("cc", "gaussian")
    )
    readme = (ROOT / "README.md").read_text()
    guide = (ROOT / "docs/likelihood.md").read_text()

    assert f"The default combination contains {bins} bins" in readme
    assert f"The **{bins} bins**" in guide
    assert f"**{nuisances} dataset-specific nuisance coordinates**" in guide
    assert "(" + " + ".join(str(s["nuisances"]) for s in sizes.values()) + ")" in guide
    assert f"All {bins} central SM references" in guide
    assert f"{counting_cc} CC counting bins and {unfolded_cc} CC unfolded bins" in guide
    assert f"the {empty} counting bins with zero observations" in guide
    cms_bins = sum(sizes[name]["bins"] for name in CMS)
    cms_nuisances = sum(sizes[name]["nuisances"] for name in CMS)
    assert f"{cms_bins} bins and {cms_nuisances} experimental coordinates" in guide


def test_display_names_and_references():
    """Documents name each analysis by its identifier written with spaces and cite its arXiv number."""
    assert dy.analysis_label("CMS_ll_Run2") == "CMS ll Run 2"
    assert dy.analysis_label("ATLAS_tautau_Run2") == "ATLAS tautau Run 2"
    typeset = {name: dy.analysis_label(name, typeset=True) for name in available_analyses()}
    assert typeset["ATLAS_ll_Run2"] == r"ATLAS $\ell\ell$ Run 2"
    assert typeset["CMS_lnu_Run2"] == r"CMS $\ell\nu$ Run 2"
    assert typeset["ATLAS_tautau_Run2"] == r"ATLAS $\tau\tau$ Run 2"
    assert typeset["CMS_taunu_Run2"] == r"CMS $\tau\nu$ Run 2"
    assert len(set(typeset.values())) == len(typeset)
    rows = (ROOT / "README.md").read_text().splitlines()
    guide = (ROOT / "docs/likelihood.md").read_text()
    for name in available_analyses():
        label = dy.analysis_label(name)
        assert label.replace(" ", "") == name.replace("_", "")
        (row,) = [line for line in rows if line.startswith(f"| {label} |")]
        assert f"### {label} (`{name}`)" in guide
        arxiv = dy.describe_analysis(name)["arXiv"]
        dataset_guide = (ROOT / "data" / name / "README.md").read_text()
        if arxiv is None:
            assert "arxiv.org" not in row and "not on arXiv" in row
        else:
            number = str(arxiv).split("v")[0]
            for text in (row, guide, dataset_guide):
                assert f"arxiv.org/abs/{number}" in text or f"arXiv:{number}" in text


def test_every_card_declares_its_reader():
    for name in available_analyses():
        card = dy.describe_analysis(name)
        assert card["analysis_id"] == name
        assert card["channel_type"] in ("nc", "cc")
        assert card["likelihood_type"] in ("poisson", "gaussian")
        assert "validation" not in card
        assert card["approximations"]


def test_reader_refuses_incomplete_inputs(monkeypatch):
    import dysmeft.likelihood as module

    monkeypatch.setattr(
        module, "_REQUIRED_CARD_KEYS", module._REQUIRED_CARD_KEYS | {"not_a_card_entry"}
    )
    with pytest.raises(ValueError, match="not_a_card_entry"):
        dy.describe_analysis("CMS_ll_Run2")
