"""Canonical label set. Every other module imports classes from here.

Two heads:
  * fine   - amber, blue, brown, gray, green, hazel (best effort)
  * coarse - dark, intermediate, light (reliable)

A sample may carry a coarse label without a fine one (fine = None) when a
human could not decide between neighbouring fine colours.
"""

from __future__ import annotations

FINE_CLASSES: tuple[str, ...] = ("amber", "blue", "brown", "gray", "green", "hazel")
COARSE_CLASSES: tuple[str, ...] = ("dark", "intermediate", "light")

FINE_TO_COARSE: dict[str, str] = {
    "brown": "dark",
    "amber": "intermediate",
    "hazel": "intermediate",
    "green": "intermediate",
    "blue": "light",
    "gray": "light",
}

# Label status values used in the manifest.
STATUS_SOURCE = "source"            # label came from the dataset, not reviewed
STATUS_VERIFIED = "verified"        # a human confirmed or corrected the fine label
STATUS_COARSE_ONLY = "coarse_only"  # a human set only the coarse label
STATUS_REJECTED = "rejected"        # unusable crop, excluded from training
STATUS_UNSURE = "unsure"            # source label could not be mapped

# Common spellings found in public datasets.
_ALIASES: dict[str, str] = {
    "grey": "gray",
    "dark_brown": "brown",
    "light_brown": "amber",
    "darkbrown": "brown",
    "lightbrown": "amber",
    "honey": "amber",
    "black": "brown",
}


def label_key(raw: str) -> str:
    """Case/spacing-insensitive form of a class name."""
    return raw.strip().lower().replace("-", "_").replace(" ", "_")


def is_dropped(raw: str, mapping: dict[str, str | None] | None) -> bool:
    """True if sources.yaml maps this class to null (exclude it entirely)."""
    return bool(mapping) and label_key(raw) in {label_key(k) for k, v in mapping.items() if v is None}


def normalize_label(raw: str, mapping: dict[str, str | None] | None = None) -> str | None:
    """Map a dataset's raw class name to a canonical fine class, or None.

    ``mapping`` (from sources.yaml) wins over the built-in aliases. A mapping
    value may also be a coarse class name; use :func:`split_label` to tell
    the two apart.
    """
    key = label_key(raw)
    if mapping:
        lowered = {label_key(k): v for k, v in mapping.items()}
        if key in lowered:
            return lowered[key]
    key = _ALIASES.get(key, key)
    if key in FINE_CLASSES or key in COARSE_CLASSES:
        return key
    return None


def split_label(label: str | None) -> tuple[str | None, str | None]:
    """Return (fine, coarse) for a canonical fine or coarse label."""
    if label is None:
        return None, None
    if label in FINE_CLASSES:
        return label, FINE_TO_COARSE[label]
    if label in COARSE_CLASSES:
        return None, label
    raise ValueError(f"not a canonical label: {label!r}")
