import base64
import json
from datetime import UTC, datetime

import cv2
import streamlit as st

from .config import COLORS, DISCLAIMER, GRADES, GUIDANCE


def kpis(*items: tuple) -> None:
    for col, (title, value, detail) in zip(st.columns(len(items)), items):
        col.html(
            f'<div class="tile"><small>{title}</small><strong>{value}</strong>{detail}</div>'
        )


def stepper(grade: int | None) -> None:
    stages = "".join(
        f'<div style="color:{c if grade == i else "#94A3B8"};border-top:3px solid {c if grade == i else "#26344A"}"><b>{i}</b> {g}</div>'
        for i, (c, g) in enumerate(zip(COLORS, GRADES))
    )
    st.html(f'<div class="steps">{stages}</div>')
    if grade is not None:
        color = COLORS[grade] if grade < 3 else COLORS[4]
        st.html(
            f'<div class="alert" style="color:{color};background:{color}12">Grade {grade} · {GRADES[grade]} &nbsp; / &nbsp; {GUIDANCE[grade]}</div>'
        )
        if grade == 0:
            st.caption(
                "Lesion localization is most informative for DR-positive grades 1–4."
            )


def report(
    name: str,
    result: dict,
    threshold: float,
    images: list,
    bit: int,
    cmap: str,
    opacity: float,
) -> str:
    def encode(im):
        return (
            "data:image/png;base64,"
            + base64.b64encode(cv2.imencode(".png", im[:, :, ::-1])[1]).decode()
        )

    return json.dumps(
        dict(
            timestamp=datetime.now(UTC).isoformat(),
            model=name,
            **result,
            threshold=threshold,
            grade_label=GRADES[result["grade"]],
            triage=GUIDANCE[result["grade"]],
            target_bit=bit,
            colormap=cmap,
            opacity=opacity,
            images=dict(zip(["cropped", "enhanced", "gradcam"], map(encode, images))),
            disclaimer=DISCLAIMER,
        ),
        indent=2,
    )


def placeholder(index: int) -> None:
    color = ["#58cfff", "#c0cddd", "#49dfc1"][index]
    patterns = [
        '<path d="M68 114 Q91 58 149 76 T205 89 M68 114 Q94 178 166 144 M111 77 Q120 49 161 32 M127 151 L160 184 M68 114 Q75 66 36 55 M68 114 L27 151 M68 114 Q80 164 56 187 M150 76 L186 49 M162 145 L194 117 M89 92 L55 31 M99 142 L112 203"/><circle cx="68" cy="114" r="9"/>',
        "".join(
            f'<path d="M28 {y} Q74 {y - 65} 116 {y} T212 {y}"/>'
            for y in range(60, 191, 9)
        ),
        "".join(
            f'<ellipse cx="{x}" cy="{y}" rx="{r}" ry="{r * 0.74}" transform="rotate(-38 {x} {y})"/>'
            for x, y in [(87, 133), (153, 80)]
            for r in range(7, 53, 9)
        ),
    ]
    st.html(f"""<div class="scan"><svg viewBox="0 0 240 240" width="75%" fill="none" stroke="{color}">
 <defs><radialGradient id="glow{index}"><stop stop-color="{color}" stop-opacity=".04"/><stop offset="1" stop-color="{color}" stop-opacity=".15"/></radialGradient><clipPath id="disc{index}"><circle cx="120" cy="120" r="93"/></clipPath></defs>
 <circle cx="120" cy="120" r="107" stroke-dasharray="1 6" opacity=".58"/>
 <circle cx="120" cy="120" r="93" fill="url(#glow{index})" opacity=".65"/>
 <g clip-path="url(#disc{index})" opacity=".44">{patterns[index]}</g>
 <path d="M13 36V13H36 M204 13H227V36 M13 204V227H36 M204 227H227V204 M112 120h16 M120 112v16"/></svg></div>""")


def stretch() -> dict:
    """Use native sizing when available and legacy sizing on older installations."""
    version = tuple(int(v) for v in st.__version__.split(".")[:2])
    return {"width": "stretch"} if version >= (1, 51) else {"use_container_width": True}
