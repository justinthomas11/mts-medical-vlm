import pandas as pd
import pytest

from src.evaluation.external_encoder_stats import paired_boxes


def _df(hits_hidden, hits_prior, images=("a.png", "b.png")):
    rows = []
    for method, hits in (("gradcam_hidden", hits_hidden), ("center_prior", hits_prior)):
        for im, h in zip(images, hits):
            rows.append({"image": im, "nih_label": "Effusion", "mask_area_fraction": 0.1, "method": method, "hit": h})
    return pd.DataFrame(rows)


def test_paired_boxes_aligns_encoders_and_prior():
    w = paired_boxes(_df([True, False], [False, False]), _df([True, True], [False, False]))
    assert list(w.columns) == ["image", "nih_label", "clip", "raddino", "prior"]
    assert w["clip"].tolist() == [1.0, 0.0]
    assert w["raddino"].tolist() == [1.0, 1.0]
    assert w["prior"].tolist() == [0.0, 0.0]


def test_paired_boxes_rejects_mismatched_boxes():
    with pytest.raises(ValueError):
        paired_boxes(_df([True, False], [False, False]), _df([True, True], [False, False], images=("a.png", "c.png")))
