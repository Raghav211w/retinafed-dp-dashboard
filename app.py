import numpy as np
import pandas as pd
import streamlit as st

from src import charts
from src import preprocessing as prep
from src.config import ASSETS, CENTRAL, DISCLAIMER, FILES, GRADES, MED, MODELS
from src.gradcam import MAPS, compute_cam_alignment, gradcam, overlay
from src.metrics_data import FAITH, epsilon, metrics
from src.model_engine import DEVICE, infer, load_model
from src.ui_components import kpis, placeholder, report, stepper, stretch

st.set_page_config(
    page_title="RetinaFed-DP | Clinical AI Workstation",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.html("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
.stApp,h1,h2,h3,h4,p,label,li,input,textarea{font-family:'Plus Jakarta Sans',sans-serif}
[data-testid="stIconMaterial"],[data-testid="stExpanderToggleIcon"],[data-testid="stSidebarCollapseButton"] span,[data-testid="collapsedControl"] span,.material-symbols-rounded,.material-icons{font-family:'Material Symbols Rounded','Material Icons'!important;font-weight:normal!important;font-style:normal!important;letter-spacing:normal!important;text-transform:none!important;white-space:nowrap!important}
header[data-testid=stHeader]{background:transparent;height:2rem;pointer-events:none}
header button{pointer-events:auto}
#MainMenu,.stAppDeployButton,[data-testid=stToolbarActions]{display:none}
.stMainBlockContainer{padding:2.2rem 3.5% 4rem;max-width:1600px}
[data-testid=stSidebarUserContent]{padding:2.5rem 1.4rem}
[data-testid=stSidebar]{border-right:1px solid #94a3b824}
[data-testid=stVerticalBlockBorderWrapper],.tile,[data-testid=stLayoutWrapper] > [data-testid=stVerticalBlock][style*="border:"]{background:#101829;border:1px solid #94a3b824!important;border-radius:15px}
.tile:hover,.scan:hover{box-shadow:0 0 0 1px #38bdf859}
.command,.steps,.flow{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.brand{font-weight:800;font-size:25px;letter-spacing:-1px;margin-right:auto}
.brand span,.eyebrow,.tile strong,.accent{color:#38BDF8}
.eyebrow,.pill,.tile strong,.steps b,.file{font-family:'JetBrains Mono',monospace}
.eyebrow{font-size:11px;letter-spacing:1.6px;text-transform:uppercase}
.pill{display:inline-block;padding:6px 10px;background:#162033;border:1px solid #94a3b824;border-radius:30px;font-size:11px}
.tile{display:flex;flex-direction:column;justify-content:space-between;padding:18px;color:#94a3b8;font-size:12px;min-height:138px;height:100%}
.tile small{font-size:13px;color:#cbd5e1}
.tile strong{display:block;font-size:clamp(18px,1.65vw,28px);margin:10px 0}
.steps div,.flow div{flex:1;padding:12px 6px;background:#162033;border-radius:6px;text-align:center;font-size:13px}
.steps b{font-size:20px;margin-right:5px}
.alert{padding:15px;border-left:3px solid;border-radius:6px;font-weight:600}
.scan{background-color:#080d18;background-image:linear-gradient(#24385144 1px,transparent 1px),linear-gradient(90deg,#24385144 1px,transparent 1px);background-size:24px 24px;border-radius:10px;text-align:center;min-height:220px;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:24px 12px}
.file{font-size:11px;color:#94a3b8;overflow-wrap:anywhere;padding:6px 0}
[data-testid=stButtonGroup]{width:100%}
[data-testid=stButtonGroup] > div{width:100%;display:flex;flex-wrap:wrap}
[data-testid=stButtonGroup] button{flex:1;min-height:44px}
h2{font-size:1.55rem!important;letter-spacing:-.6px}h3{font-size:1.07rem!important}
@media(max-width:700px){.steps div{min-width:76px}.brand{width:100%}}
</style>""")
paths = {n: MODELS / f for n, f in FILES.items()}
models = {n: p for n, p in paths.items() if p.is_file()}
errors = {}


def get_model(name: str):
    path = models[name]
    return load_model(path, path.stat().st_mtime_ns)

def label(n: str) -> str:
    return n + (
        " (Stage 1)"
        if n == CENTRAL
        else " (Stage 3)"
        if n.startswith("Fed")
        else " (Stage 6 · Recommended)"
        if n == MED
        else " (Stage 6)"
    )


bits = [
    "Auto · Predicted grade",
    "Bit 0 · ≥ 0",
    "Bit 1 · ≥ 1",
    "Bit 2 · Referable",
    "Bit 3 · Severe",
    "Bit 4 · PDR",
]
with st.sidebar:
    st.html('<div class="eyebrow">◉ &nbsp; Imaging console</div>')
    st.subheader("Model & imaging")
    active = st.selectbox(
        "Active checkpoint",
        list(models),
        index=list(models).index(MED) if MED in models else 0 if models else None,
        format_func=label,
        placeholder="Awaiting checkpoint",
    )
    target = st.selectbox("Grad-CAM target", bits)
    cmap = st.selectbox("Colormap", list(MAPS))
    opacity = st.slider("Overlay opacity", 0.2, 0.8, 0.48, 0.01)
    with st.expander("Hospital calibration"):
        threshold = st.slider("Ordinal cutoff", 0.2, 0.8, 0.5, 0.01)
        st.caption(
            "Lower cutoffs count more ordinal bits. Scores and model weights stay fixed."
        )
    st.html(
        f'<span class="pill accent">{"Default" if threshold == 0.5 else "Custom"} · T = {threshold:.2f}</span>'
    )
    with st.expander(f"Checkpoints · {len(models)} / 8", expanded=not models):
        for n, f in FILES.items():
            st.html(
                f'<div class="file">{"●" if n in models else "×" if n in errors else "○"} {f}</div>'
            )
            if n in errors:
                st.error(errors[n])
        st.caption("○ Missing · × Invalid · Add files to models/")
    st.caption(DISCLAIMER)
st.html(
    f"""<div class="command"><svg width="44" height="44" viewBox="0 0 44 44" stroke="#38bdf8" fill="none" stroke-width="2"><rect width="42" height="42" x="1" y="1" rx="13" fill="#10263b"/><path d="M6 22Q22 1 38 22Q22 43 6 22Z"/><circle cx="22" cy="22" r="7"/><circle cx="22" cy="22" r="2" fill="#38bdf8"/></svg><div class="brand">RetinaFed<span>-DP</span><div class="eyebrow">Clinical AI workstation</div></div><span class="pill">● {"CUDA GPU" if DEVICE.type == "cuda" else "CPU"}</span><span class="pill">{len(models)} models loaded</span><span class="pill accent">★ DP-IID-Med · IDRiD AUROC 0.953</span></div>"""
)
pages = ["Retinal screening", "Model arena", "FL & DP lab", "External validation"]
page = (
    st.segmented_control(
        "Workspace",
        pages,
        default=pages[0],
        selection_mode="single",
        label_visibility="collapsed",
        width="stretch",
    )
    or pages[0]
)


def scan_input() -> tuple[np.ndarray | None, np.ndarray | None]:
    samples = {
        p.name: p
        for p in (ASSETS / "samples").iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    }
    a, b = st.columns([2, 1])

    def upload():
        file = st.session_state.upload
        st.session_state.scan = file.getvalue() if file else None
        st.session_state.sample = None

    def sample():
        name = st.session_state.sample
        st.session_state.scan = samples[name].read_bytes() if name else None

    with a:
        st.file_uploader(
            "Fundus image", type=["png", "jpg", "jpeg"], key="upload", on_change=upload
        )
    with b:
        if samples:
            st.selectbox(
                "Sample image",
                sorted(samples),
                index=None,
                key="sample",
                on_change=sample,
            )
        else:
            st.html(
                '<div class="tile" style="min-height:0"><div class="eyebrow">Sample library</div><br>Add PNG or JPEG scans to <code>assets/samples/</code></div>'
            )
        if st.session_state.get("scan") and st.button("Clear scan"):
            st.session_state.scan = None
            for key in ("upload", "sample"):
                st.session_state.pop(key, None)
            st.rerun()
    data = st.session_state.get("scan")
    if data:
        try:
            raw = prep.rgb(data)
            return prep.load_cropped_rgb(raw), prep.ben_graham_preprocess(raw)
        except Exception:  # noqa: BLE001 - isolate image decoder failures
            st.error(
                "Unable to decode this scan. Choose a valid PNG or JPEG up to 32 MP."
            )
    return None, None


def screening(arena: bool) -> None:
    st.header("Multi-model arena" if arena else "Retinal screening")
    st.caption(
        "Compare ordinal scores and attention on one scan."
        if arena
        else "Diabetic retinopathy grading  /  DenseNet-121  /  Grad-CAM"
    )
    cropped, enhanced = scan_input()
    if not models:
        st.info(
            "Awaiting model weights. Add a checkpoint to models/ to enable predictions. Research views are ready."
        )
    if arena:
        selected = st.multiselect(
            "Compare up to four checkpoints",
            list(models),
            default=[n for n in list(FILES)[:4] if n in models],
            max_selections=4,
        )
        aligned = "Centralized predicted grade"
        mode = st.selectbox(
            "Comparison target", bits + ([aligned] if CENTRAL in selected else [])
        )
        if mode == bits[0]:
            st.caption(
                "Each model targets its own grade. Choose a fixed bit to compare the same outcome."
            )
    else:
        selected = [active] if active else []
        mode = target
    results = {}
    maps = {}
    layers = {}
    targets = {}
    if cropped is not None and selected:
            x = prep.tensor(enhanced).to(DEVICE)
            loaded = {}
            with st.spinner("Loading model & computing ordinal scores…"):
                for n in selected:
                    try:
                        loaded[n] = get_model(n)
                    except Exception as exc:  # noqa: BLE001 - isolate untrusted checkpoint formats
                        errors[n] = str(exc)[:200]
                        st.error(f"{n}: {errors[n]}")
                for n, mdl in loaded.items():
                    results[n] = infer(mdl, x, threshold)
                for n, mdl in loaded.items():
                    bit = (
                        results[CENTRAL]["grade"]
                        if arena and mode == aligned and CENTRAL in results
                        else results[n]["grade"]
                        if mode == bits[0]
                        else bits.index(mode) - 1
                    )
                    targets[n] = bit
                    maps[n] = gradcam(mdl, x, results[n]["grade"], bit)
                    layers[n] = overlay(cropped, maps[n], cmap, opacity)
    if arena:
        if not results:
            return
        for col, (n, res) in zip(st.columns(len(results)), results.items()):
            with col.container(border=True):
                st.write("**" + n + "**")
                st.image(layers[n], **stretch())
                g = res["grade"]
                st.badge(f"Grade {g} · {GRADES[g]}  /  Bit {targets[n]}")
                st.caption(
                    f"Referable {res['probs'][2]:.2%} · PDR {res['probs'][4]:.2%}"
                )
                if CENTRAL in maps:
                    values = compute_cam_alignment(maps[CENTRAL], maps[n])
                    st.caption(
                        "vs Centralized · "
                        + " · ".join(
                            k + (" —" if np.isnan(v) else f" {v:.3f}")
                            for k, v in zip(["Cos", "r", "IoU20"], values)
                        )
                    )
        st.subheader("Ordinal probability comparison")
        charts.bars(
            pd.DataFrame(
                {n: v["probs"] for n, v in results.items()},
                index=[f"≥ {i}" for i in range(5)],
            )
        )
        return
    images = [cropped, enhanced, layers.get(active)]
    note = (
        f"Bit {targets[active]} · {'Active peak' if maps[active].any() else 'Flat map'} · Masked"
        if results
        else "Masked overlay · Awaiting inference"
    )
    for i, (col, title, desc) in enumerate(
        zip(
            st.columns(3),
            ["Cropped fundus", "Ben Graham enhanced", "Grad-CAM attention"],
            ["Natural RGB · Square crop", "256 × 256 · Model input", note],
        )
    ):
        with col.container(border=True):
            st.html(f'<b><span class="accent">0{i + 1}</span> &nbsp; {title}</b>')
            if images[i] is None:
                placeholder(i)
            else:
                st.image(images[i], **stretch())
            st.caption(desc if images[i] is not None else "Illustration · " + desc)
    with st.container(border=True):
        st.subheader("Clinical triage")
        stepper(results[active]["grade"] if results else None)
        if results:
            res = results[active]
            p = res["probs"]
            kpis(
                ("Referable risk", f"{p[2]:.2%}", "P(grade ≥ 2)"),
                ("Severe+ risk", f"{p[3]:.2%}", "P(grade ≥ 3)"),
                ("Inference", f"{res['latency_ms']:.1f} ms", active),
            )
            st.subheader("Ordinal probabilities")
            charts.ladder(p, threshold)
            st.download_button(
                "Download case report",
                report(active, res, threshold, images, targets[active], cmap, opacity),
                "retinafed-case.json",
                "application/json",
            )
        else:
            st.caption(
                "No prediction available. A scan and a loaded checkpoint are required."
            )


def lab(internal: pd.DataFrame, alignment: pd.DataFrame) -> None:
    st.header("Federated learning & differential privacy")
    kpis(
        ("FedAvg-IID QWK", "0.8924", "+0.0098 vs mean local · 99.1% of centralized"),
        ("DP-IID-Med utility", "0.8872", "QWK · −0.0052 vs no DP"),
        ("Update cosine", "−87.8%", "0.623 → 0.076 · SNR 0.116"),
        ("Grad-CAM faithfulness", "85–95%", "Hotspot > random · p < 0.0001"),
    )
    st.caption("Project reference KPIs · APTOS validation · n = 733")
    with st.container(border=True):
        st.subheader("01   Siloed training vs federated learning")
        charts.bars(
            internal.loc[
                [
                    CENTRAL,
                    "Mean IID Local",
                    "FedAvg-IID",
                    "Mean Non-IID Local",
                    "FedAvg-NonIID",
                ],
                ["QWK", "Accuracy", "Macro F1"],
            ]
        )
    with st.container(border=True):
        st.subheader("02   Privacy and utility")
        options = [
            "QWK",
            "Accuracy",
            "Macro F1",
            "Severe Recall",
            "PDR Recall",
            "Update Cosine",
        ]
        left, right = st.columns(2)
        first = left.selectbox("Left axis", options)
        second = right.selectbox(
            "Right axis", [o for o in options if o != first], index=4
        )
        frame = internal.loc[
            ["FedAvg-IID", "DP-IID-ClipOnly", "DP-IID-Low", MED, "DP-IID-High"],
            [first, second],
        ]
        frame.index = [
            "No DP",
            "ClipOnly · 0",
            "Low · .001",
            "Med · .003",
            "High · .010",
        ]
        charts.trade(frame)
        st.caption(
            "Noise multiplier z · Lower update cosine indicates less directional alignment. No-DP cosine was not reported."
        )
    with st.container(border=True):
        st.subheader("03   Hospital consortium scaling")
        a, b = st.columns(2)
        k = a.slider("Participating hospitals K", 3, 10000, 2032)
        r = b.slider("Communication rounds R", 1, 200, 15)
        d = a.select_slider(
            "Failure probability δ",
            [0.001, 0.0001, 0.00001],
            value=0.0001,
            format_func=lambda v: f"{v:.0e}",
        )
        s = b.select_slider(
            "Noise regime",
            [0.0005, 0.0015],
            value=0.0015,
            format_func=lambda v: "Low · σ 0.0005" if v == 0.0005 else "Med · σ 0.0015",
        )
        root = np.sqrt(np.log(1 / d))
        minimum = int(
            np.ceil(1.5 / s * np.sqrt(r / 2) / (np.sqrt(root**2 + 10) - root))
        )
        st.write(
            f"**ε = {epsilon(k, r, d, s):,.4f}**  ·  Minimum K for ε ≤ 10 is **{minimum:,}**  ·  Clip norm 1.5"
        )
        charts.scaling(k, r, d, s)
        st.caption(
            "Full participation with sensitivity C/K and Gaussian noise σ per coordinate. ε = A + 2√(A ln(1/δ)), A = R / (2(Kσ/C)²). Unequal client weights require separate sensitivity analysis. Three hospitals give a very large ε."
        )
    with st.container(border=True):
        st.subheader("04   Attention alignment vs Centralized")
        metric = st.radio(
            "Alignment metric", ["Cosine", "Pearson r", "IoU20"], horizontal=True
        )
        charts.bars(
            alignment.pivot(index="Grade", columns="Model", values=metric).loc[
                GRADES[1:] + ["All"]
            ]
        )
        st.caption(
            "372 DR-positive scans · Top 20% IoU. Hotspot > random on 60 scans, Wilcoxon p < 0.0001"
        )
        st.write(" · ".join(f"{n} {v}%" for n, v in FAITH.items()))
    figures = sorted((ASSETS / "figures").glob("*.png"))
    if figures:
        st.subheader("Thesis figures")
        for tab, path in zip(st.tabs([p.stem for p in figures]), figures):
            tab.image(str(path), caption=path.stem.replace("_", " "), **stretch())


def validation(master: pd.DataFrame, internal: pd.DataFrame) -> None:
    st.header("Unseen hospital validation")
    kpis(
        ("Best external model", MED, "0.7583 QWK · +0.0104 vs centralized"),
        ("Best accuracy", "55.43%", "DP-IID-Med vs 53.49% centralized"),
        ("Referable AUROC", "0.9533", "FedAvg-IID · DP-IID-Med 0.9528"),
        ("Catastrophic errors", "0 / 516", "FedAvg-IID · Severe/PDR ↔ No DR"),
    )
    st.caption("Reference KPIs · Full IDRiD cohort")
    cohort = st.radio(
        "External cohort",
        ["IDRiD-516", "IDRiD-103"],
        format_func=lambda v: (
            "Full unseen · n = 516" if v.endswith("516") else "Official test · n = 103"
        ),
        horizontal=True,
    )
    external = master[master.Cohort == cohort].set_index("Model")

    def compare(col):
        return pd.DataFrame(
            {"APTOS": internal.loc[external.index, col], cohort: external[col]}
        )

    with st.container(border=True):
        st.subheader("Domain shift · APTOS vs IDRiD")
        metric = st.selectbox(
            "Performance metric", ["QWK", "Accuracy", "Macro F1", "AUROC"]
        )
        charts.bars(compare(metric))
        if internal[metric].isna().all():
            st.caption("APTOS values unavailable for this metric.")
    a, b = st.columns(2)
    with a.container(border=True):
        st.subheader("Per-class recall")
        model = st.selectbox(
            "Checkpoint", external.index.tolist(), index=external.index.get_loc(MED)
        )
        frame = pd.DataFrame({g: compare(g + " Recall").loc[model] for g in GRADES}).T
        charts.bars(frame)
        st.caption("Missing bars indicate unreported values. Hover for exact scores.")
        st.dataframe(frame, **stretch())
    with b.container(border=True):
        st.subheader("Prevalence shift")
        st.caption("Full cohorts · Approximate shares")
        charts.bars(
            pd.DataFrame(
                {"APTOS": [0.49, 0.13], "IDRiD": [0.33, 0.30]},
                index=["No DR", "Severe + PDR"],
            )
        )
        st.caption(
            "The external cohort contains a larger proportion of advanced disease. Verify grade-specific sensitivity before considering deployment."
        )
    st.subheader("Master thesis benchmarks")
    st.caption(
        "Stage identifies training. IDRiD columns reflect Stage 7 evaluation. Stage 5 spatial metrics appear in the lab. No separate Stage 4 table was supplied."
    )
    query = st.text_input(
        "Search all cohorts", placeholder="Filter by model, cohort or score"
    )
    text_blob = (
        master.fillna("")
        .map(str)
        .agg(" ".join, axis=1)
    )
    if query.strip():
        filtered = master[
            text_blob.str.contains(query, regex=False, case=False)
        ]
    else:
        filtered = master
    st.dataframe(filtered, hide_index=True, **stretch())
    st.download_button(
        "Download filtered CSV",
        filtered.to_csv(index=False),
        "benchmarks.csv",
        "text/csv",
    )
    with st.container(border=True):
        st.subheader("System architecture")
        steps = [
            "3 siloed hospitals",
            "Local ordinal DenseNet-121",
            "L2 clip · C 1.5 + Gaussian noise",
            "Weighted FedAvg server",
            "Grad-CAM explanation",
            "Unseen IDRiD evaluation",
        ]
        st.html(
            '<div class="flow">'
            + '<span class="accent">→</span>'.join(
                f"<div>{step}</div>" for step in steps
            )
            + "</div>"
        )
        st.write(
            "DP-IID-Med achieved the highest full-cohort QWK, yet detected only 19.36% of severe cases and 24.19% of PDR cases. Strong referable discrimination alone cannot establish safe grading. Attention maps require independent clinical review."
        )
        st.caption(DISCLAIMER)


if page in pages[:2]:
    screening(page == pages[1])
else:
    master, alignment, issues = metrics()
    if issues:
        st.warning("Ignored incompatible CSV files · " + ", ".join(issues))
    internal = master[master.Cohort == "APTOS"].set_index("Model")
    if page == pages[2]:
        lab(internal, alignment)
    else:
        validation(master, internal)
