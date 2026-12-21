import pytest

from eyecolor.labels import COARSE_CLASSES, FINE_CLASSES, FINE_TO_COARSE, is_dropped, normalize_label, split_label


def test_every_fine_class_has_a_coarse_class():
    assert set(FINE_TO_COARSE) == set(FINE_CLASSES)
    assert set(FINE_TO_COARSE.values()) == set(COARSE_CLASSES)


@pytest.mark.parametrize("raw,expected", [
    ("Blue", "blue"), ("GREY", "gray"), ("light-brown", "amber"), (" Hazel ", "hazel"),
    ("dark", "dark"), ("purple", None),
])
def test_normalize_label_aliases(raw, expected):
    assert normalize_label(raw) == expected


def test_mapping_wins_over_aliases():
    mapping = {"Grey": "blue", "Brown-Green": "intermediate", "other": None}
    assert normalize_label("grey", mapping) == "blue"
    assert normalize_label("brown green", mapping) == "intermediate"
    assert normalize_label("other", mapping) is None
    assert is_dropped("OTHER", mapping)
    assert not is_dropped("purple", mapping)


def test_split_label():
    assert split_label("hazel") == ("hazel", "intermediate")
    assert split_label("light") == (None, "light")
    assert split_label(None) == (None, None)
    with pytest.raises(ValueError):
        split_label("purple")
