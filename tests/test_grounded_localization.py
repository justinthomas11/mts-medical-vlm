import pandas as pd
import pytest

from src.evaluation.grounded_localization import attach_heatmap_hits, mentions, per_box_table, score_box, to_pixels


def test_mentions_respects_negation():
    assert mentions("Small right pleural effusion.", "Effusion")
    assert not mentions("No pleural effusion or pneumothorax.", "Effusion")
    assert mentions("Patchy opacity in the left lower lobe.", "Infiltrate")
    assert mentions("The heart is enlarged.", "Cardiomegaly")
    assert not mentions("There is no focal consolidation.", "Pneumonia")


def test_to_pixels_scales_normalised_boxes_only():
    assert to_pixels((0.1, 0.2, 0.3, 0.4), 1000, 500) == (100.0, 100.0, 300.0, 200.0)
    assert to_pixels((10, 20, 30, 40), 1000, 500) == (10, 20, 30, 40)


def test_score_box_needs_a_mentioning_sentence_with_a_box_on_target():
    gt = (100, 100, 200, 200)            # x, y, w, h -> spans 100..300
    sents = [("Right pleural effusion.", [(0.15, 0.15, 0.25, 0.25)]),   # centre (200, 200) in pixels at 1000 px
             ("Atelectasis at the left base.", [(0.8, 0.8, 0.9, 0.9)])]
    r = score_box(sents, gt, "Effusion", 1000, 1000)
    assert r["mentioned"] and r["hit"] and r["hit_any_sentence"] and r["n_report_boxes"] == 2
    r = score_box(sents, gt, "Atelectasis", 1000, 1000)
    assert r["mentioned"] and not r["hit"] and r["hit_any_sentence"]
    r = score_box([("No effusion.", None)], gt, "Effusion", 1000, 1000)
    assert not r["mentioned"] and not r["hit"]


def test_per_box_table_and_alignment():
    boxes = pd.DataFrame({"image": ["b.png", "a.png"], "label": ["Effusion", "Mass"],
                          "x": [0, 0], "y": [0, 0], "w": [500, 500], "h": [500, 500]})
    reports = {"a.png": {"width": 1000, "height": 1000, "sentences": [["A mass.", [[0.1, 0.1, 0.2, 0.2]]]]}}
    t = per_box_table(boxes, reports)
    assert t["image"].tolist() == ["a.png", "b.png"]
    assert t.loc[0, "hit"] and t.loc[1, "missing_report"] and not t.loc[1, "hit"]
    rad = pd.DataFrame({"image": ["a.png", "b.png"] * 2, "nih_label": ["Mass", "Effusion"] * 2,
                        "method": ["gradcam_hidden"] * 2 + ["center_prior"] * 2, "hit": [True, False, False, True]})
    w = attach_heatmap_hits(t, rad)
    assert w["raddino_gradcam"].tolist() == [True, False] and w["center_prior"].tolist() == [False, True]
    with pytest.raises(ValueError):
        attach_heatmap_hits(t, rad.iloc[::-1])


def test_parse_status_from_stored_or_text():
    from src.evaluation.grounded_localization import parse_status

    assert parse_status({"parse_status": "trimmed"}) == "trimmed"
    assert parse_status({"text": "<obj>A.</obj>", "sentences": [["A.", []]]}) == "ok"
    assert parse_status({"text": "<obj>A.</obj><obj>B", "sentences": [["A.", []]]}) == "trimmed"
    assert parse_status({"text": "<obj>B", "sentences": []}) == "failed"
