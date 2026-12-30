"""GGUF format-family label tables for lattice and K-quant exact-wire specs."""

from __future__ import annotations

# Wire-fixed lattice format IDs <-> GGUF labels.
LATTICE_LABELS: dict[int, str] = {
    1: "IQ2_XXS",
    2: "IQ2_XS",
    3: "IQ2_S",
    4: "IQ3_XXS",
    5: "IQ3_S",
    6: "IQ1_S",
    7: "IQ1_M",
}
KQUANT_LABELS: dict[int, str] = {2: "Q2_K", 3: "Q3_K", 4: "Q4_K", 5: "Q5_K", 6: "Q6_K"}
