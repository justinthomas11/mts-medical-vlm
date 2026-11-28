import pandas as pd

from src.evaluation.findings_only_eval import findings_references, findings_section


def test_findings_section_strips_headers_and_impression():
    assert findings_section("FINDINGS: Clear lungs.\nIMPRESSION: Normal.") == "Clear lungs."
    assert findings_section("findings: a. Impression: b") == "a."
    assert findings_section("Heart is normal. No effusion.") == "Heart is normal. No effusion."
    assert findings_section("IMPRESSION: Normal chest.") == ""
    assert findings_section(None) == ""


def test_findings_references_drop_patients_without_findings():
    df = pd.DataFrame({"uid": [1, 2, 3], "clean_findings": ["Clear.", None, "  "]})
    assert findings_references(df, [1, 2, 3]) == {1: "Clear."}
