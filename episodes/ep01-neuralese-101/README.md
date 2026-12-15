# Ep. 01 — Neuralese 101: Chords, RF Buses & Plato's Key

## 1. The 4,096-D CDMA Bus
![The 4,096-D CDMA Bus](slides/ep01_slide1_4096d_bus.png)

## 2. Real A100 Data: Captain Picard's `"Tea, Earl Grey, hot"` in 4,096 Dimensions
- **Endianness Collapse (Mistral 7B):** Layer 0 `cos("Tea, Earl Grey, hot", "Hot Earl Grey tea") = 0.10` → Layer 8 **`0.582`** (beating `Iced Earl Grey` `0.47`, `Black Coffee` `0.28`, `Cold Water` `0.22`).
- **The Shape of 3 Words:** `"Tea"` (`63` eff. dims), `"Earl Grey"` (`89`), `"hot"` (`88`) combine into **`386` effective dimensions (`940` dims > `1σ`)**.
- **Source script & raw JSON:** [`code/picard_tea_experiment.py`](../../code/picard_tea_experiment.py) · [`code/picard_tea_results.json`](../../code/picard_tea_results.json)

![Picard Tea Vectors](slides/ep01_slide5_picard_tea_vectors.png)

## 3. Attention as RF Matched Filters & Johnson-Lindenstrauss Geometry
![RF Matched Filters](slides/ep01_slide3_rf_matched_filter.png)

## 4. Plato's Key: Frozen Qwen 2.5-7B ↔ Frozen Mistral 7B (`491 ms` SVD)
![Plato's Key](slides/ep01_slide2_platos_key.png)

## 5. Activation Steering & Signals Intelligence
![Steering and SIGINT](slides/ep01_slide4_steering_and_sigint.png)
