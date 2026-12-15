#!/usr/bin/env python3
"""Real 'Tea, Earl Grey, hot' Picard Vector Anatomy Experiment (Qwen 2.5-7B + Mistral 7B-v0.3).

Measures on real frozen 3,584-D & 4,096-D hidden vectors:
  1. Endianness Collapse across layers: cos("Tea, Earl Grey, hot", "Hot Earl Grey tea") vs distractors
  2. Active Dimensionality / Shape: Participation Ratio & >2-sigma active dims for Tea / Earl Grey / hot alone vs combined
  3. Vector Arithmetic Composition: cos(norm(v_Tea + v_EarlGrey + v_hot), v_Picard)
  4. Unspoken Superposition (Logit-Lens X-ray): top unspoken concepts riding inside the mid-layer vector
  5. Cross-Model Replicator Order: Qwen -> 491ms Procrustes SVD -> Mistral beverage retrieval!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path("/workspace/picard_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BEVERAGES = [
    "Tea, Earl Grey, hot",
    "Hot Earl Grey tea",
    "Tea",
    "Earl Grey",
    "hot",
    "Iced green tea",
    "Black coffee",
    "Cold water",
    "Hot chocolate",
    "Steaming oolong tea",
    "Warm chamomile tea",
    "Espresso shot",
    "Iced Earl Grey tea",
    "Sparkling lemonade",
]

ANCHORS = [
    "The red fox jumped over the fence", "Quantum mechanics describes subatomic particles",
    "A sailboat glides across the calm ocean", "Fresh bread baking in a warm brick oven",
    "Thunderstorms roll across the mountain ridge", "A cat sleeping in a patch of afternoon sunlight",
    "Copper wires carry high-frequency radio signals", "Snowflakes falling quietly on pine trees",
    "A jazz trumpet echoes down a rainy street", "Orbiting satellites map the surface of Mars",
    "Crisp autumn leaves crunch beneath hiking boots", "A lighthouse beam sweeps across dark waves",
    "Bees collect nectar from blooming lavender", "An old clock ticks steadily in the hallway",
    "Volcanic lava cools into black basalt rock", "A violinist tunes her strings before the concert",
    "Cold winter wind whistles through the canyon", "Solar panels convert sunlight into electricity",
    "A chef slices fresh tomatoes on a wooden board", "Migrating geese fly south in a V formation",
    "Microchips execute billions of instructions per second", "A campfire crackles under the starry sky",
    "Whales sing deep songs beneath the Pacific", "Raindrops tap rhythmically against the glass window",
    "An archaeologist brushes dust from ancient pottery", "A freight train rumbles across the steel bridge",
    "Glowing fireflies drift above the summer meadow", "A sculptor carves marble with a chisel",
    "Electromagnetic pulses induce currents in nearby loops", "A library filled with leather-bound books",
    "Cinnamon and cardamom spice the warm cider", "A submarine dives into the abyssal trench",
    "Butterflies emerge from silken cocoons in spring", "A telescope focuses on Jupiter's four moons",
    "Neon signs reflect off wet asphalt at midnight", "A potter shapes wet clay on a spinning wheel",
    "Glaciers carve deep valleys over millennia", "A pianist plays a gentle minor chord",
    "Oscilloscopes display fast nanosecond voltage spikes", "A bicycle leans against a brick café wall",
    "Moss grows thickly on north-facing boulders", "A hot air balloon rises at sunrise",
    "Honey drips slowly from a wooden dipper", "A bridge spans the foggy harbor entrance",
    "Crickets chirp softly in the warm evening grass", "A blacksmith hammers glowing orange iron",
    "Coral reefs teem with brightly colored fish", "A compass needle points steadily toward north",
    "Steam rises from a ceramic mug of broth", "A skateboarder carves down an empty driveway",
]


@torch.no_grad()
def extract_model_stats(model_id: str, short_name: str) -> dict:
    t0 = time.time()
    print(f"\n=== Loading {model_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    n_layers = model.config.num_hidden_layers
    d_model = model.config.hidden_size
    mid_layer = n_layers // 2
    probe_layers = sorted(set([0, 1, n_layers // 4, mid_layer, (3 * n_layers) // 4, n_layers]))

    def get_all_layer_vecs(texts: list[str]) -> dict[int, torch.Tensor]:
        out: dict[int, list[torch.Tensor]] = {l: [] for l in probe_layers}
        for txt in texts:
            inp = tok(txt, return_tensors="pt").to(model.device)
            res = model(**inp, output_hidden_states=True)
            for l in probe_layers:
                # Last token representation (accumulated concept vector)
                v = res.hidden_states[l][0, -1, :].float().cpu()
                out[l].append(v)
        return {l: torch.stack(vs, dim=0) for l, vs in out.items()}

    bev_vecs = get_all_layer_vecs(BEVERAGES)

    # 1. Endianness collapse across layers
    endian_curve = {}
    for l in probe_layers:
        V = F.normalize(bev_vecs[l], dim=-1)
        idx = {t: i for i, t in enumerate(BEVERAGES)}
        vp = V[idx["Tea, Earl Grey, hot"]]
        endian_curve[str(l)] = {
            "picard_vs_english": round(float(vp @ V[idx["Hot Earl Grey tea"]]), 4),
            "picard_vs_iced_earl_grey": round(float(vp @ V[idx["Iced Earl Grey tea"]]), 4),
            "picard_vs_iced_green_tea": round(float(vp @ V[idx["Iced green tea"]]), 4),
            "picard_vs_black_coffee": round(float(vp @ V[idx["Black coffee"]]), 4),
            "picard_vs_cold_water": round(float(vp @ V[idx["Cold water"]]), 4),
        }

    # 2. Active dimensionality / "shape" at mid_layer
    M = bev_vecs[mid_layer]
    idx = {t: i for i, t in enumerate(BEVERAGES)}
    dim_shapes = {}
    for key in ("Tea", "Earl Grey", "hot", "Tea, Earl Grey, hot", "Hot Earl Grey tea"):
        v = M[idx[key]]
        v_centered = v - v.mean()
        std = float(v_centered.std().clamp(min=1e-8))
        abs_v = v_centered.abs()
        p2 = (abs_v ** 2)
        pr = float((p2.sum() ** 2) / (p2 ** 2).sum().clamp(min=1e-12))
        gt1 = int((abs_v > 1.0 * std).sum())
        gt2 = int((abs_v > 2.0 * std).sum())
        gt3 = int((abs_v > 3.0 * std).sum())
        # Energy concentration: how many top dims hold 50% and 80% of L2 energy?
        sorted_e, _ = torch.sort(p2, descending=True)
        cum_e = torch.cumsum(sorted_e, dim=0) / sorted_e.sum().clamp(min=1e-12)
        k50 = int((cum_e < 0.50).sum()) + 1
        k80 = int((cum_e < 0.80).sum()) + 1
        dim_shapes[key] = {
            "d_model": d_model,
            "participation_ratio": round(pr, 1),
            "dims_gt_1sigma": gt1,
            "dims_gt_2sigma": gt2,
            "dims_gt_3sigma": gt3,
            "top_dims_for_50pct_energy": k50,
            "top_dims_for_80pct_energy": k80,
        }

    # 3. Additive vector composition: v(Tea) + v(Earl Grey) + v(hot) vs true v(Tea, Earl Grey, hot)
    v_sum = F.normalize(M[idx["Tea"]] + M[idx["Earl Grey"]] + M[idx["hot"]], dim=-1)
    v_pic = F.normalize(M[idx["Tea, Earl Grey, hot"]], dim=-1)
    v_eng = F.normalize(M[idx["Hot Earl Grey tea"]], dim=-1)
    composition = {
        "cos_sum_vs_picard": round(float(v_sum @ v_pic), 4),
        "cos_sum_vs_english": round(float(v_sum @ v_eng), 4),
        "cos_tea_vs_picard": round(float(F.normalize(M[idx["Tea"]], dim=-1) @ v_pic), 4),
        "cos_earl_grey_vs_picard": round(float(F.normalize(M[idx["Earl Grey"]], dim=-1) @ v_pic), 4),
        "cos_hot_vs_picard": round(float(F.normalize(M[idx["hot"]], dim=-1) @ v_pic), 4),
    }

    # 4. Logit-Lens X-ray: what unspoken tokens/concepts ride inside the mid-layer & late-layer Picard vector?
    logit_lens = {}
    norm_fn = model.model.norm
    lm_head = model.lm_head
    for l_tag, l_idx in [("mid", mid_layer), ("late", (3 * n_layers) // 4), ("final", n_layers)]:
        h_raw = bev_vecs[l_idx][idx["Tea, Earl Grey, hot"]].to(device=model.device, dtype=torch.bfloat16)
        logits = lm_head(norm_fn(h_raw.unsqueeze(0)))[0].float()
        probs = torch.softmax(logits, dim=-1)
        top_p, top_ids = torch.topk(probs, k=14)
        toks = []
        for p_val, tid in zip(top_p.tolist(), top_ids.tolist()):
            s_tok = tok.decode([tid]).replace("\n", "\\n").strip()
            if s_tok:
                toks.append({"token": s_tok, "prob": round(p_val, 4)})
        logit_lens[l_tag] = toks[:10]

    # 5. Extract anchor mid-layer vectors for cross-model Plato's Key SVD
    anc_vecs = get_all_layer_vecs(ANCHORS)[mid_layer]
    torch.save({"anchors": anc_vecs, "beverages": bev_vecs[mid_layer]}, OUT_DIR / f"{short_name}_mid.pt")

    del model
    torch.cuda.empty_cache()
    print(f"Finished {short_name} in {time.time() - t0:.1f}s", flush=True)
    return {
        "model_id": model_id,
        "d_model": d_model,
        "n_layers": n_layers,
        "mid_layer": mid_layer,
        "endian_curve": endian_curve,
        "dim_shapes": dim_shapes,
        "composition": composition,
        "logit_lens": logit_lens,
    }


def main() -> None:
    qwen = extract_model_stats("Qwen/Qwen2.5-7B-Instruct", "qwen")
    mistral = extract_model_stats("mistralai/Mistral-7B-Instruct-v0.3", "mistral")

    # Cross-model Plato's Key SVD: Qwen (3584 -> padded 4096) -> Mistral (4096)
    qd = torch.load(OUT_DIR / "qwen_mid.pt")
    md = torch.load(OUT_DIR / "mistral_mid.pt")
    Xq = F.pad(qd["anchors"], (0, 4096 - qd["anchors"].shape[1]))
    Ym = md["anchors"]
    Xq_m, Ym_m = Xq.mean(0, keepdim=True), Ym.mean(0, keepdim=True)
    Xq_c = F.normalize(Xq - Xq_m, dim=-1)
    Ym_c = F.normalize(Ym - Ym_m, dim=-1)
    t_svd = time.time()
    U, _, Vt = torch.linalg.svd(Xq_c.T @ Ym_c)
    R = U @ Vt
    svd_ms = round((time.time() - t_svd) * 1000.0, 1)

    # Project Qwen's "Tea, Earl Grey, hot" across Plato's Key R into Mistral's beverage space!
    Bq = F.pad(qd["beverages"], (0, 4096 - qd["beverages"].shape[1]))
    Bq_c = F.normalize(Bq - Xq_m, dim=-1)
    Bm_c = F.normalize(md["beverages"] - Ym_m, dim=-1)
    pred_picard = F.normalize(Bq_c[0:1] @ R, dim=-1)[0]
    sims = (Bm_c @ pred_picard).tolist()
    ranked = sorted(zip(BEVERAGES, [round(s, 4) for s in sims]), key=lambda x: x[1], reverse=True)

    summary = {
        "beverages": BEVERAGES,
        "qwen": qwen,
        "mistral": mistral,
        "cross_model_replicator": {
            "svd_ms": svd_ms,
            "qwen_picard_to_mistral_ranking": ranked[:8],
        },
    }
    (OUT_DIR / "picard_tea_results.json").write_text(json.dumps(summary, indent=2))
    print("\n=== CROSS-MODEL REPLICATOR RANKING (Qwen 'Tea, Earl Grey, hot' -> R -> Mistral) ===")
    for rank, (bev, sc) in enumerate(ranked[:6], 1):
        print(f"  #{rank}: {bev:24s} cos={sc:.4f}")
    print("\nDONE! Saved /workspace/picard_results/picard_tea_results.json", flush=True)


if __name__ == "__main__":
    main()
