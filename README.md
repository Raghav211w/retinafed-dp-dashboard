---
title: RetinaFed-DP
sdk: docker
app_port: 7860
---

# RetinaFed-DP

Privacy-preserving federated learning for multi-hospital diabetic retinopathy detection. This Streamlit workstation runs local inference and visualizes recorded experiments. It does not train models or coordinate hospitals.

**Research prototype for academic evaluation only — not cleared for standalone clinical diagnosis.**

## Run locally

Use Python 3.12 from the project directory. For Linux CPU installations run the following commands.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
streamlit run app.py --server.headless true
```

Open http://localhost:8501. On Windows activate with .venv\Scripts\activate. For NVIDIA systems install the same two PyTorch packages from a matching official CUDA wheel index first, for example cu126 for a compatible driver. The engine selects CUDA when available. Streamlit 1.56 is pinned for the navigation and sizing APIs.

## Inputs and outputs

- Place trusted checkpoints in [models](models/README.md). Without weights, preprocessing and all research tools remain available. Empty image slots show illustrations. There are no trained weights or patient images in this bundle.
- Put de-identified PNG or JPEG examples in assets/samples/ and PNG thesis figures in assets/figures/. Uploaded images are decoded on the server with a 32 MP limit. Only use appropriate fundus images. The app has no modality or image-quality gate.
- Screening and the arena share the active scan in session memory. Clear it after use. Downloaded JSON includes all three images as PNG data URLs. Protect reports like the original scans. Avoid identifiable data, especially on shared services. The UI requests Google Fonts.
- Probabilities are five sigmoid outputs in order from grade ≥ 0 to ≥ 4. The decoder counts scores strictly above T, subtracts one and clamps to 0–4. Threshold changes affect the grade, not the scores. The network can produce non-monotone scores. Latency measures inference and decoding only.
- Grad-CAM uses post-ReLU features. The mask affects only visualization. Alignment uses all pixels, with up to the highest 20% positive pixels per map and stable raster-order tie breaking. Undefined metrics display a dash. A fixed target bit makes cross-model comparisons easier to interpret.

## Research data

The supplied project benchmarks are embedded in src/metrics_data.py. The master table has 26 rows and the alignment table has 10. No missing recalls or AUROCs are imputed. Static KPI strips, interpretations and prevalence summarize the original reference cohorts. The prevalence chart stays on full cohorts when switching to the official test set. No separate Stage 4 data was provided.

Place UTF-8 CSV patches under assets/data/ with any lowercase .csv filename. Files apply in alphabetical order. Use exact case, unique existing row keys and numeric values expressed as fractions for scores. Blank cells preserve defaults. Export the full benchmark table for a template. Examples for two separate files follow.

```csv
Model,Cohort,QWK,Accuracy,Macro F1
DP-IID-Med,IDRiD-516,0.7583,0.5543,0.4447
```

```csv
Model,Grade,Cosine,Pearson r,IoU20
FedAvg-IID,Mild,0.923,0.830,0.574
```

Cohorts are APTOS, IDRiD-516 and IDRiD-103. Alignment grades are Mild, Moderate, Severe, PDR and All. Incompatible schemas are flagged. Verify source values before use.

The calculator assumes full participation, sensitivity 1.5/K and independent Gaussian noise. At 15 rounds and δ = 0.0001 the first integer K meeting ε ≤ 10 is 2032 for Med and 6095 for Low. Obfuscation alone does not prove privacy. Reassess adjacency, clipping, sampling and aggregation weights for actual deployment.

## Hugging Face Spaces

Create a private Docker Space. Copy the repository contents including hidden configuration and the README metadata to its root. Add the following Dockerfile at that root.

```dockerfile
FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY --chown=user:user . .
USER user
ENV HOME=/home/user
CMD ["streamlit","run","app.py","--server.address=0.0.0.0","--server.port=7860","--server.headless=true"]
```

Use Git LFS for large authorized weights. Check the build log and checkpoint panel after startup. Keep sensitive files out of version control. This prototype provides no application authentication, clinical audit trail or regulated hosting controls.
