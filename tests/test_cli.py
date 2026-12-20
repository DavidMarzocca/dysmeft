"""The CLI accepts one consistent Wilson-coefficient point per invocation."""

import json

import pytest
from dysmeft import cli


@pytest.mark.parametrize(
    "items, message",
    [
        (["Clq1_1112=.01+.02j", "Clq1_1121=.04"], "Inconsistent Hermitian pair"),
        (["Clq1_1121=.04", "Clq1_1112=.01+.02j"], "Inconsistent Hermitian pair"),
        (["Clq1_1112=0", "Clq1_1121=.04"], "Inconsistent Hermitian pair"),
        (["Clq1_1112=.01", "Clq1_1112=.02"], "Duplicate --set for Clq1_1112"),
        (["Clq1_1112=.01", "Clq1_1112=.01"], "Duplicate --set for Clq1_1112"),
        (["Clq1_1111=.01j"], "must be real"),
        (["Clequ1_1112=nan"], "must be finite"),
        (["Clequ1_1112"], "Expected --set"),
        (["Clequ1_1112=invalid"], "Invalid number for --set Clequ1_1112"),
    ],
)
def test_invalid_assignments_fail_before_loading_templates(
    items, message, monkeypatch, capsys
):
    def unexpected_fit(card):
        pytest.fail("Invalid coefficients reached the likelihood")

    monkeypatch.setattr(cli, "Likelihood", unexpected_fit)
    args = [arg for item in items for arg in ("--set", item)]
    with pytest.raises(SystemExit) as exc:
        cli.main(["evaluate", "--basis", "down", *args, "--json"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert message in captured.err
    assert not captured.out


@pytest.mark.parametrize("reverse", [False, True])
def test_conjugate_vectors_and_independent_scalars(reverse, tmp_path, capsys):
    card = tmp_path / "card.yaml"
    card.write_text("basis: down\nanalyses: [CMS_ll_Run2]\n")
    items = [
        "Clq1_1112=.01+.02j",
        "Clq1_1121=.01-.02j",
        "Clequ1_1112=.01+.02j",
        "Clequ1_1121=.04",
    ]
    if reverse:
        items.reverse()
    args = [arg for item in items for arg in ("--set", item)]
    assert cli.main(["evaluate", "--card", str(card), *args, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["valid"]
    assert result["metadata"]["coefficients_TeV_m2"] == {
        "Clq1_1112": {"re": 0.01, "im": 0.02},
        "Clequ1_1112": {"re": 0.01, "im": 0.02},
        "Clequ1_1121": 0.04,
    }
