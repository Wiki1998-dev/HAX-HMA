import pytest
from scripts.timing_report import summarize


@pytest.mark.parametrize("bad", ["", "class", "missing", "diff", "duplicate", "other"])
def test_timing(tmp_path, bad):
    for name in ("inference", "gemmx", "ig_n16", "shap_n16"):
        log = f"[E2E] {100 if name == 'inference' else 110} cycles\ncheck class OK (got 4 expected 4)\n"
        for check in ("logits", "add3", "cam", "attr"):
            log += f"check {check}   OK (0/128 bytes differ)\n"
        if name == "ig_n16":
            if bad == "class":
                log = log.replace("expected 4", "expected 5")
            if bad == "missing":
                log = log.replace("check attr", "missing")
            if bad == "diff":
                log = log.replace("0/128", "1/128")
            if bad == "duplicate":
                log += log
            if bad == "other":
                log = log.replace("4", "2")
        (tmp_path / f"resnet8_{name}_s1.log").write_text(log)
    if bad:
        with pytest.raises(ValueError):
            summarize(tmp_path)
    else:
        assert summarize(tmp_path)["runs"]["gemmx"]["overhead_pct"] == pytest.approx(10)
