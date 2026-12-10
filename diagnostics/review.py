"""실제 오분류를 표본 추출하고, 사람의 관찰을 검증해 태그별 결과를 만든다."""

import argparse
import base64
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .common import RESULTS, ROOT, read_csv, write_csv
from .fashion import SEED, read_idx

OUT = RESULTS / "review"
VISION = RESULTS / "vision"
TAGS = (
    "클래스 유사성",
    "데이터 품질",
    "배경/잡음",
    "라벨 오류 의심",
    "모델 한계",
    "판단 유보",
)


# 모든 이미지에 같은 선택지를 제공한다. 사진별 추천이나 기본 응답은 없다.
OBSERVATIONS = {
    "클래스 유사성": [
        "소매 길이와 몸통 윤곽이 두 종류의 옷에서 비슷하게 보인다.",
        "목선과 앞여밈 형태만으로 두 종류를 구분하기 어렵다.",
        "옷자락의 길이와 폭이 예측된 종류의 옷과 비슷하다.",
    ],
    "데이터 품질": [
        "옷과 배경의 명암 차이가 작아 바깥 윤곽이 흐리다.",
        "깃이나 단추 위치가 몇 픽셀뿐이라 세부 형태를 식별하기 어렵다.",
    ],
    "배경/잡음": [
        "복잡한 무늬가 옷의 경계나 앞여밈을 가린다.",
        "옷의 일부가 가려지거나 잘려서 전체 형태를 확인하기 어렵다.",
    ],
    "라벨 오류 의심": [
        "보이는 소매와 몸통 모양이 원본 라벨과 어긋나 보여 재검토가 필요하다.",
    ],
    "모델 한계": [
        "구분에 쓸 목선이나 소매 모양이 보이는데도 모델이 다른 종류를 선택했다.",
    ],
    "판단 유보": [
        "윤곽은 보이지만 사진 한 장에서 어느 단서 때문에 틀렸는지 판단하기 어렵다.",
    ],
}


def sample_errors(rows, model, n=30):
    # 대표 모델의 실제 Validation 오답만 후보로 삼고 같은 이미지가 두 번 뽑히지 않게 한다.
    errors = [
        r
        for r in rows
        if r["model"] == model
        and r["split"] == "Validation"
        and r["actual"] != r["predicted"]
    ]
    if len({r["image_id"] for r in errors}) != len(errors) or len(errors) < n:
        raise ValueError("중복 없는 실제 오분류 이미지가 충분하지 않습니다.")
    indices = np.random.default_rng(SEED).choice(len(errors), n, replace=False)
    return [dict(case=f"{i:02}", **errors[k]) for i, k in enumerate(indices, 1)]


def pixels(rows):
    # Validation ID의 숫자 부분은 원본 Train 인덱스다. 모델 입력으로 확대하기 전의 픽셀을 읽는다.
    raw = read_idx("train-images-idx3-ubyte.gz")
    return {
        r["image_id"]: Image.fromarray(raw[int(r["image_id"].split("-")[1])])
        for r in rows
    }


def gallery(rows, images, path, group_key=None):
    # ASCII로 표시할 수 있는 영문 범례를 쓰고 한국어 태그는 통계표에서 대응시킨다.
    group_names = dict(
        zip(
            TAGS,
            (
                "Similar classes",
                "Image quality",
                "Background / occlusion",
                "Possible label issue",
                "Model limitation",
                "Inconclusive",
            ),
        )
    )
    # 태그가 주어지면 같은 원인끼리 묶고, 태그가 없는 원본 갤러리는 표본 전체를 한 그룹으로 그린다.
    groups = {}
    for row in rows:
        key = (
            group_names[row[group_key]]
            if group_key
            else "Validation errors | random sample"
        )
        groups.setdefault(key, []).append(row)
    cell_w, cell_h, cols = 174, 124, 5
    height = sum(
        30 + ((len(members) + cols - 1) // cols) * cell_h for members in groups.values()
    )
    canvas = Image.new("RGB", (cols * cell_w, height), "#f7f6f0")
    d = ImageDraw.Draw(canvas)
    top = 0
    for key, members in groups.items():
        d.rectangle((0, top, canvas.width, top + 26), fill="#1f4953")
        d.text((8, top + 6), key, fill="white")
        top += 30
        # 정답·예측·확률을 원본 이미지 옆에 표시한다. 같은 행의 ID로 CSV의 사례를 찾을 수 있다.
        for i, r in enumerate(members):
            x, y = (i % cols) * cell_w, top + (i // cols) * cell_h
            im = images[r["image_id"]].resize((70, 70), Image.Resampling.NEAREST)
            canvas.paste(im, (x + 5, y + 2))
            d.text((x + 82, y + 13), "#" + r["case"], fill="#0c4449")
            d.text((x + 82, y + 31), f"p={float(r['confidence']):.2f}", fill="#364b50")
            d.text(
                (x + 5, y + 76), r["actual"] + " > " + r["predicted"], fill="#1c3338"
            )
            d.text((x + 5, y + 94), r["image_id"], fill="#596361")
        top += ((len(members) + cols - 1) // cols) * cell_h
    canvas.save(path)


def build():
    selected = json.loads((VISION / "selection.json").read_text())["selected"]
    rows = sample_errors(read_csv(VISION / "predictions.csv"), selected)
    images = pixels(rows)
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    for key, img in images.items():
        img.save(OUT / "images" / f"{key}.png")
    write_csv(OUT / "cases.csv", rows)
    gallery(rows, images, OUT / "gallery.png")
    # 검토 화면 하나만 내려받아도 모든 원본이 보이도록 이미지와 예측 정보를 HTML에 함께 넣는다.
    records = []
    for r in rows:
        buf = io.BytesIO()
        images[r["image_id"]].save(buf, format="PNG")
        records.append(dict(**r, image=base64.b64encode(buf.getvalue()).decode()))
    data = json.dumps(
        {
            "rows": records,
            "tags": TAGS,
            "observations": OBSERVATIONS,
            "version": fingerprint(rows),
        },
        ensure_ascii=False,
    )
    template = (ROOT / "diagnostics/templates/review.html").read_text()
    (OUT / "review.html").write_text(template.replace("__REVIEW_DATA__", data))


def fingerprint(rows):
    # 같은 사례 목록은 같은 식별값을 갖는다. 다른 실험에서 내려받은 응답을 잘못 합치는 일을 막는다.
    blob = json.dumps(rows, ensure_ascii=True, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:20]


def validate(rows, payload):
    if (
        payload.get("version") != fingerprint(rows)
        or payload.get("human_confirmed") is not True
    ):
        raise ValueError(
            "현재 실험과 일치하고 본인이 직접 확인한 검토 파일이 필요합니다."
        )
    # 개수만 같아도 다른 사진을 검토했을 수 있으므로, 응답 ID 전체가 현재 표본과 일치하는지 확인한다.
    answers = payload.get("answers", {})
    if (
        len(rows) < 30
        or len({r["image_id"] for r in rows}) != len(rows)
        or set(answers) != {r["image_id"] for r in rows}
    ):
        raise ValueError("선정된 모든 고유 이미지에 대한 기록이 필요합니다.")
    checked = []
    for r in rows:
        answer = answers[r["image_id"]]
        tag, note = answer.get("tag"), answer.get("note", "")
        if (
            r["actual"] == r["predicted"]
            or tag not in TAGS
            or not isinstance(note, str)
            or not note.strip()
        ):
            raise ValueError(f"{r['case']}번 태그 또는 관찰 근거가 비어 있습니다.")
        checked.append(
            dict(
                **r,
                filename=r["image_id"] + ".png",
                tag=tag,
                note=note.strip(),
                review_status="human_confirmed",
            )
        )
    return checked


def saved_images(rows):
    images = {}
    for r in rows:
        with Image.open(OUT / "images" / (r["image_id"] + ".png")) as im:
            images[r["image_id"]] = im.copy()
    return images


def ai_preview():
    # AI의 별도 관찰 메모는 사람의 입력 화면에 미리 채우지 않는다.
    rows = read_csv(OUT / "cases.csv")
    notes = {r["image_id"]: r for r in read_csv(ROOT / "docs/ai_observations.csv")}
    if set(notes) != {r["image_id"] for r in rows}:
        raise ValueError("AI 메모가 현재 모델의 오분류 표본과 다릅니다.")
    annotated = [
        dict(
            **r,
            filename=r["image_id"] + ".png",
            tag=notes[r["image_id"]]["tag"],
            note=notes[r["image_id"]]["note"],
            review_status="AI draft",
        )
        for r in rows
    ]
    target = OUT / "ai_draft"
    write_csv(target / "error_analysis.csv", annotated)
    counts = Counter(r["tag"] for r in annotated)
    write_csv(
        target / "tag_counts.csv",
        [
            {"tag": t, "n": counts[t], "percent": round(100 * counts[t] / len(rows), 2)}
            for t in TAGS
        ],
    )
    gallery(annotated, saved_images(rows), target / "tag_gallery.png", "tag")


def finalize(path):
    rows = validate(read_csv(OUT / "cases.csv"), json.loads(path.read_text()))
    target = OUT / "human"
    images = saved_images(rows)
    target.mkdir(exist_ok=True)
    from .tag_history import build as build_tag_history

    # 실험·이미지·선택 epoch의 예측이 모두 일치한 뒤 사람 검토 표를 저장한다.
    build_tag_history(rows, target, VISION, "human_confirmed")
    write_csv(target / "error_analysis.csv", rows)
    counts = Counter(r["tag"] for r in rows)
    write_csv(
        target / "tag_counts.csv",
        [
            {"tag": t, "n": counts[t], "percent": round(100 * counts[t] / len(rows), 2)}
            for t in TAGS
        ],
    )
    gallery(rows, images, target / "tag_gallery.png", "tag")
    print(f"{len(rows)}건 확인 완료 · {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import-file", type=Path)
    parser.add_argument("--ai-preview", action="store_true")
    args = parser.parse_args()
    if args.import_file:
        finalize(args.import_file)
    elif args.ai_preview:
        ai_preview()
    else:
        build()
