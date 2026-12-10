import json
import re

import pytest
from PIL import Image

from diagnostics import review
from diagnostics.common import read_csv


def signed(rows):
    return {
        "version": review.fingerprint(rows),
        "human_confirmed": True,
        "answers": {
            r["image_id"]: {"tag": "판단 유보", "note": "테스트 전용 관찰"}
            for r in rows
        },
    }


def test_sample_is_real_and_matches_html():
    rows = read_csv(review.OUT / "cases.csv")
    model = json.loads((review.VISION / "selection.json").read_text())["selected"]
    source = read_csv(review.VISION / "predictions.csv")
    assert rows == review.sample_errors(source, model)
    html = (review.OUT / "review.html").read_text()
    payload = json.loads(
        re.search(r'id="dataset" type="application/json">(.*?)</script>', html).group(1)
    )
    assert payload["version"] == review.fingerprint(rows)
    assert [x["image_id"] for x in payload["rows"]] == [r["image_id"] for r in rows]
    for r in rows:
        with Image.open(review.OUT / "images" / (r["image_id"] + ".png")) as im:
            assert im.size == (28, 28)
    assert len(rows) == len({r["image_id"] for r in rows}) == 30


@pytest.mark.parametrize("issue", ["partial", "confirmation", "version", "tag", "note"])
def test_partial_or_unconfirmed_review_rejected(issue):
    rows = read_csv(review.OUT / "cases.csv")
    payload = signed(rows)
    k = rows[0]["image_id"]
    if issue == "partial":
        del payload["answers"][k]
    if issue == "confirmation":
        payload["human_confirmed"] = False
    if issue == "version":
        payload["version"] = "earlier run"
    if issue == "tag":
        payload["answers"][k]["tag"] = "unknown"
    if issue == "note":
        payload["answers"][k]["note"] = "  "
    with pytest.raises(ValueError):
        review.validate(rows, payload)


def test_import_builds_human_table_counts_and_gallery_in_temp_folder(
    tmp_path, monkeypatch
):
    known = review.OUT
    rows = read_csv(known / "cases.csv")
    monkeypatch.setattr(review, "OUT", tmp_path)
    # 가상의 응답은 임시 폴더에서만 사용한다. 제출 파일에 쓰지 않는다.
    (tmp_path / "cases.csv").write_bytes((known / "cases.csv").read_bytes())
    (tmp_path / "images").symlink_to(known / "images", target_is_directory=True)
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps(signed(rows)))
    review.finalize(answers)
    records = read_csv(tmp_path / "human/error_analysis.csv")
    assert len(records) == 30 and all(
        r["review_status"] == "human_confirmed" for r in records
    )
    assert sum(int(r["n"]) for r in read_csv(tmp_path / "human/tag_counts.csv")) == 30
    epoch_rows = read_csv(tmp_path / "human/tag_epoch_metrics.csv")
    assert {r["source"] for r in epoch_rows} == {"human_confirmed"}
    assert {int(r["epoch"]) for r in epoch_rows} == set(range(1, 9))
    with Image.open(tmp_path / "human/tag_epoch.png") as image:
        image.verify()
    with Image.open(tmp_path / "human/tag_gallery.png") as image:
        image.verify()


def test_observation_choices_are_shared_and_do_not_change_review_version():
    html = (review.OUT / "review.html").read_text()
    data = json.loads(
        re.search(r'id="dataset" type="application/json">(.*?)</script>', html).group(1)
    )
    assert set(data["observations"]) == set(review.TAGS)
    phrases = [s for options in data["observations"].values() for s in options]
    assert len(phrases) == len(set(phrases))
    assert all(s.strip() for s in phrases)
    # 공통 관찰 문구는 제공하되 특정 사진의 사람 태그나 근거가 미리 채워지지 않았는지 검사한다.
    assert all("note" not in row and "tag" not in row for row in data["rows"])
    assert data["version"] == review.fingerprint(read_csv(review.OUT / "cases.csv"))
