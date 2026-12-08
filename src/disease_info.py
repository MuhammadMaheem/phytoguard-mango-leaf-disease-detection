"""Botanical and agronomic metadata for the MangoLeafBD (8-class) plant dataset."""

from __future__ import annotations

from typing import Dict, Any

DISEASE_METADATA: Dict[str, Dict[str, Any]] = {
    "Anthracnose": {
        "scientific_agent": "Colletotrichum gloeosporioides (Fungal)",
        "severity": "High",
        "color": "#ef4444",
        "symptoms": (
            "Irregular dark brown to black necrotic spots on leaf margins and tips "
            "that coalesce under humid conditions, causing leaf blight and premature drop."
        ),
        "treatment": (
            "Prune and destroy infected foliage; apply copper oxychloride or "
            "azoxystrobin fungicide during flush and pre-bloom stages; improve canopy airflow."
        ),
    },
    "Bacterial Canker": {
        "scientific_agent": "Xanthomonas citri pv. mangiferaeindicae (Bacterial)",
        "severity": "High",
        "color": "#f97316",
        "symptoms": (
            "Angular, water-soaked dark lesions bounded by leaf veins, often surrounded "
            "by a distinct yellow chlorotic halo; raised corky cankers on older leaves."
        ),
        "treatment": (
            "Apply copper-based bactericides (e.g., copper hydroxide) after rain events; "
            "sanitize pruning tools and avoid overhead irrigation."
        ),
    },
    "Cutting Weevil": {
        "scientific_agent": "Deporaus marginatus (Insect Pest)",
        "severity": "Moderate",
        "color": "#eab308",
        "symptoms": (
            "Clean, straight mechanical cuts across tender young leaf blades where "
            "weevils oviposit and sever shoots, leaving characteristic truncated leaf edges."
        ),
        "treatment": (
            "Collect and destroy fallen severed leaves containing larvae; apply neem oil "
            "or targeted biological pest control during new leaf flush periods."
        ),
    },
    "Die Back": {
        "scientific_agent": "Lasiodiplodia theobromae (Fungal)",
        "severity": "Critical",
        "color": "#dc2626",
        "symptoms": (
            "Progressive drying and browning of leaves from the tip downward accompanied "
            "by twig desiccation, vascular discoloration, and defoliation."
        ),
        "treatment": (
            "Prune affected branches at least 10 cm below visible necrosis; seal cut "
            "surfaces with Bordeaux paste and apply systemic carbendazim/thiophanate-methyl."
        ),
    },
    "Gall Midge": {
        "scientific_agent": "Procontarinia matteiana (Insect Pest)",
        "severity": "Moderate",
        "color": "#a855f7",
        "symptoms": (
            "Small raised wart-like galls or blister swellings scattered across the leaf "
            "lamina, which eventually turn brown and leave shot-hole perforations."
        ),
        "treatment": (
            "Remove heavily galled leaves; use yellow sticky traps and encourage natural "
            "parasitoid wasps; apply insecticidal soap on early flush if infestation is heavy."
        ),
    },
    "Healthy": {
        "scientific_agent": "None — Optimal Leaf Physiology",
        "severity": "Healthy",
        "color": "#10b981",
        "symptoms": (
            "Uniform vibrant chlorophyll-rich green lamina, intact smooth margins, "
            "clear venation, and absence of necrotic lesions, fungal spores, or pest galls."
        ),
        "treatment": (
            "No intervention required. Maintain balanced NPK fertilization, regular "
            "drip irrigation, and periodic scouting during humid seasons."
        ),
    },
    "Powdery Mildew": {
        "scientific_agent": "Oidium mangiferae (Fungal)",
        "severity": "High",
        "color": "#38bdf8",
        "symptoms": (
            "Superficial white-to-grayish powdery fungal mycelium coating leaf surfaces, "
            "causing curling, distortion, and chlorosis on young foliage."
        ),
        "treatment": (
            "Spray wettable sulfur or potassium bicarbonate at first sign of white mildew; "
            "rotate with triazole fungicides if humidity remains elevated."
        ),
    },
    "Sooty Mould": {
        "scientific_agent": "Capnodium mangiferae (Fungal / Honeydew-Associated)",
        "severity": "Moderate",
        "color": "#64748b",
        "symptoms": (
            "Velvety black charcoal-like fungal coating across the upper leaf surface "
            "growing on honeydew secreted by sap-sucking insects, blocking photosynthesis."
        ),
        "treatment": (
            "Control underlying sap-sucking pests (hoppers, mealybugs, scales) with neem "
            "or horticultural oil; wash foliage with mild starch/soap spray to peel mould."
        ),
    },
}


def get_disease_info(class_name: str) -> Dict[str, Any]:
    """Return botanical metadata for a predicted class name."""
    return DISEASE_METADATA.get(
        class_name,
        {
            "scientific_agent": "Unknown",
            "severity": "Unknown",
            "color": "#94a3b8",
            "symptoms": "No botanical description available.",
            "treatment": "Consult a local plant pathologist.",
        },
    )
