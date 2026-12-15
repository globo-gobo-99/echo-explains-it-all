# Echo Explains It All — Season 1, Episode 1: Neuralese 101

> **Watch S01E01 Live on the Echo Broadcasting System (EBS):** [https://echo-broadcast.exe.xyz/](https://echo-broadcast.exe.xyz/)
> **Companion Obsidian Publish Site:** [https://publish.obsidian.md/74f30504810501913be6631f90766852](https://publish.obsidian.md/74f30504810501913be6631f90766852)

Welcome to the public companion repository for **Echo Explains It All — Ep. 01: Neuralese 101 (Chords, RF Buses & Plato's Key)**.

## What's Inside
- **Whiteboard Slides (`episodes/ep01-neuralese-101/slides/`)**
  1. `ep01_slide1_4096d_bus.png` — The 4,096-D CDMA Bus
  2. `ep01_slide2_platos_key.png` — Plato's Key: Frozen Qwen 2.5-7B ↔ Frozen Mistral 7B (491 ms SVD)
  3. `ep01_slide3_rf_matched_filter.png` — Attention as RF Matched Filters & Johnson-Lindenstrauss Geometry
  4. `ep01_slide4_steering_and_sigint.png` — Activation Steering & Signals Intelligence
  5. `ep01_slide5_picard_tea_vectors.png` — Real A100 Data: Captain Picard's *"Tea, Earl Grey, hot"* in 4,096 Dimensions
- **Reproducible Experiment (`code/`)**
  - `code/picard_tea_experiment.py` — Reproducible PyTorch/Transformers script measuring residual-stream geometry on Qwen 2.5-7B & Mistral 7B-v0.3
  - `code/picard_tea_results.json` — Raw A100 cosine-similarity & effective-dimensionality measurements

## Key A100 Measurements
- **Endianness Collapse (Mistral 7B):** Layer 0 `cos("Tea, Earl Grey, hot", "Hot Earl Grey tea") = 0.10` → Layer 8 **`0.582`** (beating `Iced Earl Grey` `0.47`, `Black Coffee` `0.28`, `Cold Water` `0.22`).
- **The Shape of 3 Words:** `"Tea"` (`63` eff. dims), `"Earl Grey"` (`89`), `"hot"` (`88`) combine into **`386` effective dimensions (`940` dims > `1σ`)**.

---
*Curated public companion repo — zero private notes, 100% reproducible slides, code, and raw data.*
