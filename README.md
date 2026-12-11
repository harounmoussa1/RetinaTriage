# RetinaTriage

Explainable neuro-fuzzy system for **diabetic retinopathy triage**.
An EfficientNet-B3 grades the retinal image, then a Mamdani fuzzy engine turns that grade (plus the duration of the diabetes) into an urgency level, with the rules that explain it. Grad-CAM heatmaps show where the network looked.

*ENISo – Fuzzy Logic and Neural Networks module, 2026–2027.*

## How it works

```
Retinal image → preprocessing → EfficientNet-B3 → probabilities p0..p4 → S (severity), C (confidence)
                                                                              │
              diabetes duration A ────────────────────────────────────────────┤
                                                                              ▼
                              fuzzification → 12 Mamdani rules → centroid → priority (0–100)
                                                                              │
                                 annual check-up / close follow-up / urgent consultation
```

- **S** = Σ k·pₖ (expected grade, keeps the order of the grades), **C** = max pₖ (how sure the CNN is).
- The fuzzy engine is written in NumPy so the strength of every fired rule can be displayed.

## Results (367 test images, APTOS 2019)

| CNN | Target | Obtained |
|---|---|---|
| Quadratic weighted kappa | ≥ 0.85 | **0.920** |
| Accuracy | ≥ 80 % | **83.7 %** |
| Time per image (CPU) | < 3 s | **0.6 s** |

| Method | Exact priority | Under-triage | Sick → annual check-up | Over-triage |
|---|---|---|---|---|
| CNN alone | 88.0 % | 18 | 9 | 26 |
| Neuro-fuzzy (10-year diabetes) | 82.8 % | 12 | **0** | 51 |

The fuzzy layer trades a little accuracy for safety: no patient is sent back to a simple annual check-up by mistake.

## Run the demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

Pick an image (or one from `samples/`), set the duration of the diabetes, and read the grade, S and C, the priority, the fired rules and the Grad-CAM map.

## Project layout

| Path | Content |
|---|---|
| `src/preprocessing.py` | crop, square, resize, CLAHE |
| `src/model.py` | loads the CNN, computes S and C |
| `src/fuzzy_system.py` | membership functions, 12 rules, Mamdani inference |
| `src/gradcam.py` | Grad-CAM heatmaps |
| `src/evaluate.py` | CNN alone vs neuro-fuzzy comparison |
| `notebooks/train_cnn.ipynb` | CNN training on APTOS 2019 |
| `models/` | trained weights and config |
| `results/` | figures and evaluation tables |
| `docs/` | specification and presentation |

## Authors

Haroun Moussa, Helmi Soudana
