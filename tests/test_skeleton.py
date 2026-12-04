"""Rasm skeleton: Rust must match the pure-Python reference, plus known cases."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import arabic_norm as rs
from arabic_norm import reference as py

MODES = [
    {},
    {"keep_final_forms": True},
    {"strip_tashkeel": False},
    {"strip_tashkeel": False, "keep_final_forms": True},
]

SAMPLES = [
    "",
    "plain ascii",
    "latin-1 «café» only",
    "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ",
    "النيات النبات تلتي ثلثي الصخرا الصحرا العلم الحلم",
    "من مب فوق فوف علي على شيء سائل مؤمن مدرسة",
    "نـــور قـــلب يـ نـ",
    "مِنْ فَوْقِ عَلِيٍّ",
    "ٮ ٯ ڡ ں ىب ںا ٯل",  # already-dotless letters, also in non-final position
    "قَالَ: «الْعِلْمُ نُورٌ»، وَ... ؟ ؛ ﴿الحمد لله﴾",
    "ن\u0621 ي\u0674 ق\u200dا ن1 ق😀",  # non-joining followers
    "😀 مرحبا 🌙",
    "lone surrogate \ud800 ن\udfff ق",
]


@pytest.mark.parametrize("text", SAMPLES)
@pytest.mark.parametrize("mode", MODES, ids=lambda m: ",".join(m) or "default")
def test_matches_reference(text: str, mode: dict[str, bool]) -> None:
    assert rs.skeleton(text, **mode) == py.skeleton(text, **mode)
    assert rs.skeleton_batch([text], **mode) == [py.skeleton(text, **mode)]


@pytest.mark.parametrize("mode", MODES[:2], ids=["default", "keep_final_forms"])
@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("النيات", "النبات"),  # ي/ب medial
        ("تلتي", "ثلثي"),  # ت/ث
        ("الصخرا", "الصحرا"),  # خ/ح
        ("حَمَلَ", "جمل"),  # ج/ح, harakat ignored
        ("زرع", "ررع"),
        ("أحمد", "احمد"),
        ("مدرسة", "مدرسه"),
    ],
)
def test_same_skeleton(a: str, b: str, mode: dict[str, bool]) -> None:
    assert rs.skeleton(a, **mode) == rs.skeleton(b, **mode)


@pytest.mark.parametrize("mode", MODES[:2], ids=["default", "keep_final_forms"])
@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("العلم", "الحلم"),  # ع and ح have different shapes
        ("كتب", "لتب"),  # ك/ل are not a dot pair
        ("سد", "سر"),
    ],
)
def test_different_skeleton(a: str, b: str, mode: dict[str, bool]) -> None:
    assert rs.skeleton(a, **mode) != rs.skeleton(b, **mode)


def test_final_forms_option() -> None:
    # Position-free (default): final ن/ي look like ب, final ق like ف.
    assert rs.skeleton("من") == rs.skeleton("مب")
    assert rs.skeleton("فوق") == rs.skeleton("فوف")
    # keep_final_forms: those finals keep their own shape.
    k = {"keep_final_forms": True}
    assert rs.skeleton("من", **k) == "مں"
    assert rs.skeleton("من", **k) != rs.skeleton("مب", **k)
    assert rs.skeleton("فوق", **k) == "ڡوٯ"
    assert rs.skeleton("فوق", **k) != rs.skeleton("فوف", **k)
    assert rs.skeleton("على", **k) == rs.skeleton("علي", **k) == "على"
    assert rs.skeleton("مِنْ", **k) == "مں"  # harakat do not break finality
    assert rs.skeleton("نـ", **k) == "ٮ"  # tatweel keeps the connected shape
    assert rs.skeleton("نبات", **k) == "ٮٮاٮ"


def test_known_outputs() -> None:
    assert rs.skeleton("بِسْمِ اللَّهِ") == "ٮسم الله"
    assert rs.skeleton("النيات") == "الٮٮاٮ"
    assert rs.skeleton("قلب") == "ڡلٮ"
    assert rs.skeleton("مؤمن شيء") == "مومٮ سٮء"
    assert rs.skeleton("العـــلم") == "العلم"
    assert rs.skeleton("بِسْمِ", strip_tashkeel=False) == "ٮِسْمِ"


def test_unchanged_input_is_returned_as_is() -> None:
    s = "الله لا اله الا هو"
    assert rs.skeleton(s) is s


def test_groups_match_ocr_prototype() -> None:
    """Default mode merges exactly the dot groups used by the OCR corrector."""
    groups = ["بتثنيئ", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "فق", "هة"]
    letters = "".join(groups)
    for a in letters:
        for b in letters:
            same = any(a in g and b in g for g in groups)
            assert (rs.skeleton(a) == rs.skeleton(b)) is same, (a, b)


def test_batch_matches_single() -> None:
    texts = SAMPLES * 50
    for mode in MODES:
        assert rs.skeleton_batch(texts, **mode) == [rs.skeleton(t, **mode) for t in texts]


arabic = st.characters(min_codepoint=0x0600, max_codepoint=0x06FF)
specials = st.sampled_from(list("بتثنيىئقفٮٯڡںـءٴ \u200d\u064e\u0652\u0670"))
anything = st.characters()  # includes lone surrogates
text_strategy = st.text(st.one_of(arabic, specials, anything), max_size=200)
mode_strategy = st.fixed_dictionaries(
    {"strip_tashkeel": st.booleans(), "keep_final_forms": st.booleans()}
)


@settings(max_examples=2000, deadline=None)
@given(text=text_strategy, mode=mode_strategy)
def test_property_skeleton(text: str, mode: dict[str, bool]) -> None:
    out = rs.skeleton(text, **mode)
    assert out == py.skeleton(text, **mode)
    assert rs.skeleton(out, **mode) == out  # idempotent


@settings(max_examples=200, deadline=None)
@given(texts=st.lists(text_strategy, max_size=30), mode=mode_strategy)
def test_property_batch(texts: list[str], mode: dict[str, bool]) -> None:
    assert rs.skeleton_batch(texts, **mode) == py.skeleton_batch(texts, **mode)
