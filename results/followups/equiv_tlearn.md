# T-LEARN's gain as equivalent data, with RAND at 0.5F as an anchor (fresh sets)

**cluster-balanced loss, balanced set (primary).** Anchors: RAND at 0.5F 1.0006 (seeds 0–2), RAND at F 0.9841 (seeds 0–9, sd 0.0008), FULL at 5F 0.9440. Change per doubling: b_high 0.0173 (F→5F), b_low 0.0165 (0.5F→F, paired seeds 0–2), b_fit 0.0170 (line through the three anchors).

| Seeds | Gap (T-LEARN − RAND) | Per seed | Equivalent data, b_high | b_low | b_fit | Seed range (b_high) |
|---|---|---|---|---|---|---|
| 5–9 (confirmation) | -0.0040 | -0.0038, -0.0022, -0.0052, -0.0035, -0.0052 | 1.17×F | 1.18×F | 1.18×F | 1.09–1.23×F |
| 0–4 (already seen) | -0.0032 | -0.0035, -0.0058, -0.0026, -0.0028, -0.0013 | 1.14×F | 1.14×F | 1.14×F | 1.05–1.26×F |
| 0–9 | -0.0036 | -0.0035, -0.0058, -0.0026, -0.0028, -0.0013, -0.0038, -0.0022, -0.0052, -0.0035, -0.0052 | 1.15×F | 1.16×F | 1.16×F | 1.05–1.26×F |

**main loss, fresh natural-mix set (primary).** Anchors: RAND at 0.5F 0.8846 (seeds 0–2), RAND at F 0.8715 (seeds 0–9, sd 0.0005), FULL at 5F 0.8379. Change per doubling: b_high 0.0145 (F→5F), b_low 0.0130 (0.5F→F, paired seeds 0–2), b_fit 0.0140 (line through the three anchors).

| Seeds | Gap (T-LEARN − RAND) | Per seed | Equivalent data, b_high | b_low | b_fit | Seed range (b_high) |
|---|---|---|---|---|---|---|
| 5–9 (confirmation) | -0.0000 | -0.0002, +0.0014, -0.0008, +0.0003, -0.0009 | 1.00×F | 1.00×F | 1.00×F | 0.93–1.04×F |
| 0–4 (already seen) | +0.0000 | -0.0001, -0.0017, -0.0000, +0.0005, +0.0015 | 1.00×F | 1.00×F | 1.00×F | 0.93–1.09×F |
| 0–9 | -0.0000 | -0.0001, -0.0017, -0.0000, +0.0005, +0.0015, -0.0002, +0.0014, -0.0008, +0.0003, -0.0009 | 1.00×F | 1.00×F | 1.00×F | 0.93–1.09×F |

