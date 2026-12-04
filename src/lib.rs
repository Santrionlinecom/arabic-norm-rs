//! Fast Arabic text normalization for retrieval (RAG) preprocessing.
//!
//! Every rule is a pure per-character mapping, so the Rust implementation and
//! the pure-Python reference in `python/arabic_norm/reference.py` can be
//! checked against each other character by character.

use pyo3::prelude::*;

mod ucs;

/// Normalization switches. Mirrors the keyword arguments of the Python API.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub strip_tashkeel: bool,
    pub strip_tatweel: bool,
    pub normalize_alif: bool,
    pub normalize_ya: bool,
    pub ta_marbuta: bool,
    pub remove_punct: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            strip_tashkeel: true,
            strip_tatweel: true,
            normalize_alif: true,
            normalize_ya: true,
            ta_marbuta: false,
            remove_punct: false,
        }
    }
}

/// Harakat, tanwin, shadda, sukun, Quranic annotation marks and superscript alif.
#[inline]
pub fn is_tashkeel(c: char) -> bool {
    matches!(c,
        '\u{0610}'..='\u{061A}'
        | '\u{064B}'..='\u{065F}'
        | '\u{0670}'
        | '\u{06D6}'..='\u{06DC}'
        | '\u{06DF}'..='\u{06E8}'
        | '\u{06EA}'..='\u{06ED}')
}

/// ASCII punctuation plus common Arabic / typographic punctuation.
#[inline]
pub fn is_punct(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(
            c,
            '\u{060C}' // ، comma
            | '\u{061B}' // ؛ semicolon
            | '\u{061F}' // ؟ question mark
            | '\u{066A}'..='\u{066D}' // ٪ ٫ ٬ ٭
            | '\u{06D4}' // ۔ full stop
            | '\u{00AB}' | '\u{00BB}' // « »
            | '\u{2010}'..='\u{2027}' // dashes, quotes, bullets, ellipsis
            | '\u{2030}'..='\u{205E}' // per-mille, primes, misc punctuation
            | '\u{FD3E}' | '\u{FD3F}' // ﴾ ﴿ ornate parentheses
        )
}

/// Same definition of whitespace as Python's `str.isspace()`.
#[inline]
pub fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{001C}'..='\u{001F}').contains(&c)
}

/// What happens to one character.
pub(crate) enum Edit {
    Keep,
    Drop,
    Replace(char),
}

#[inline(always)]
pub(crate) fn edit(c: char, o: &Options) -> Edit {
    if c.is_ascii() {
        // ASCII is never Arabic; only punctuation may change.
        return if o.remove_punct && c.is_ascii_punctuation() {
            Edit::Replace(' ')
        } else {
            Edit::Keep
        };
    }
    if o.strip_tashkeel && is_tashkeel(c) {
        return Edit::Drop;
    }
    if o.strip_tatweel && c == '\u{0640}' {
        return Edit::Drop;
    }
    match c {
        '\u{0623}' | '\u{0625}' | '\u{0622}' | '\u{0671}' if o.normalize_alif => {
            Edit::Replace('\u{0627}')
        }
        '\u{0649}' if o.normalize_ya => Edit::Replace('\u{064A}'),
        '\u{0629}' if o.ta_marbuta => Edit::Replace('\u{0647}'),
        _ if o.remove_punct && is_punct(c) => Edit::Replace(' '),
        _ => Edit::Keep,
    }
}

/// Normalize one string. Allocates once; unchanged runs are copied with a
/// single `memcpy` instead of being re-encoded character by character.
pub fn normalize_str(text: &str, o: &Options) -> String {
    let mut out = String::with_capacity(text.len());
    let mut run = 0; // start of the pending unchanged run
    for (i, c) in text.char_indices() {
        match edit(c, o) {
            Edit::Keep => {}
            Edit::Drop => {
                out.push_str(&text[run..i]);
                run = i + c.len_utf8();
            }
            Edit::Replace(r) => {
                out.push_str(&text[run..i]);
                out.push(r);
                run = i + c.len_utf8();
            }
        }
    }
    out.push_str(&text[run..]);
    out
}

/// Split an already-normalized string on Python-compatible whitespace.
pub fn split_tokens(normalized: &str) -> impl Iterator<Item = &str> {
    normalized.split(is_py_space).filter(|t| !t.is_empty())
}

/// UTF-8 equivalent of the Python `tokenize_batch_joined` for one string.
pub fn tokens_joined(text: &str, o: &Options) -> String {
    let norm = normalize_str(text, o);
    let mut out = String::with_capacity(norm.len());
    for (i, tok) in split_tokens(&norm).enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(tok);
    }
    out
}

/// Options for [`skeleton_str`]. Mirrors the keyword arguments of the Python API.
#[derive(Clone, Copy, Debug)]
pub struct SkeletonOptions {
    pub strip_tashkeel: bool,
    pub keep_final_forms: bool,
}

impl Default for SkeletonOptions {
    fn default() -> Self {
        Self {
            strip_tashkeel: true,
            keep_final_forms: false,
        }
    }
}

/// ٮ ARABIC LETTER DOTLESS BEH: skeleton of ب ت ث ن ي (and of ى ئ in the
/// position-free mode), i.e. the "tooth" shape.
pub const DOTLESS_BEH: char = '\u{066E}';
/// ڡ ARABIC LETTER DOTLESS FEH: skeleton of ف and of non-final ق.
pub const DOTLESS_FEH: char = '\u{06A1}';
/// ٯ ARABIC LETTER DOTLESS QAF: skeleton of word-final ق (`keep_final_forms`).
pub const DOTLESS_QAF: char = '\u{066F}';
/// ں ARABIC LETTER NOON GHUNNA (dotless noon): skeleton of word-final ن
/// (`keep_final_forms`).
pub const DOTLESS_NOON: char = '\u{06BA}';
/// ى ALIF MAQSURA: skeleton of word-final ي ى ئ (`keep_final_forms`).
pub const DOTLESS_YA: char = '\u{0649}';

/// Characters that make the preceding letter take a connected (non-final)
/// shape: Arabic letters except the non-joining hamzas (ء U+0621, ٴ U+0674),
/// plus tatweel.
#[inline]
pub fn is_joining_letter(c: char) -> bool {
    matches!(c,
        '\u{0620}'
        | '\u{0622}'..='\u{064A}'
        | '\u{066E}'..='\u{066F}'
        | '\u{0671}'..='\u{0673}'
        | '\u{0675}'..='\u{06D3}'
        | '\u{06D5}')
}

/// Skeleton of a letter in initial / medial position, or of any letter when
/// position is ignored. Letters without dots map to themselves.
#[inline]
pub fn skeleton_base(c: char) -> char {
    match c {
        'ب' | 'ت' | 'ث' | 'ن' | 'ي' | 'ى' | 'ئ' | DOTLESS_NOON => DOTLESS_BEH,
        'ج' | 'خ' => 'ح',
        'ذ' => 'د',
        'ز' => 'ر',
        'ش' => 'س',
        'ض' => 'ص',
        'ظ' => 'ط',
        'غ' => 'ع',
        'ف' | 'ق' | DOTLESS_QAF => DOTLESS_FEH,
        'ة' => 'ه',
        'أ' | 'إ' | 'آ' | 'ٱ' => 'ا',
        'ؤ' => 'و',
        _ => c,
    }
}

/// Letters whose word-final shape differs from their medial skeleton.
#[inline]
fn skeleton_final(c: char) -> Option<char> {
    match c {
        'ن' | DOTLESS_NOON => Some(DOTLESS_NOON),
        'ي' | 'ى' | 'ئ' => Some(DOTLESS_YA),
        'ق' | DOTLESS_QAF => Some(DOTLESS_QAF),
        _ => None,
    }
}

/// What happens to one character in [`skeleton_str`]. `next_joins` is only
/// called (lazily) when the answer depends on the following character.
#[inline(always)]
pub(crate) fn skeleton_edit(
    c: char,
    o: &SkeletonOptions,
    next_joins: impl FnOnce() -> bool,
) -> Edit {
    if c.is_ascii() {
        return Edit::Keep;
    }
    if c == '\u{0640}' {
        return Edit::Drop; // tatweel is never part of the skeleton
    }
    if is_tashkeel(c) {
        return if o.strip_tashkeel {
            Edit::Drop
        } else {
            Edit::Keep
        };
    }
    let r = match skeleton_final(c) {
        Some(f) if o.keep_final_forms && !next_joins() => f,
        _ => skeleton_base(c),
    };
    if r == c { Edit::Keep } else { Edit::Replace(r) }
}

/// Is the character after index `i` (skipping tashkeel) a joining letter?
fn next_joins_chars(chars: &[char], i: usize) -> bool {
    chars[i + 1..]
        .iter()
        .find(|&&c| !is_tashkeel(c))
        .is_some_and(|&c| is_joining_letter(c))
}

/// Rasm skeleton: every dotted letter becomes the dotless shape it shares
/// with other letters, so words that differ only in dots compare equal.
pub fn skeleton_str(text: &str, o: &SkeletonOptions) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    for (i, &c) in chars.iter().enumerate() {
        match skeleton_edit(c, o, || next_joins_chars(&chars, i)) {
            Edit::Keep => out.push(c),
            Edit::Drop => {}
            Edit::Replace(r) => out.push(r),
        }
    }
    out
}

#[pymodule]
mod _core {
    use super::*;
    use pyo3::types::{PyList, PyString};

    fn opts(flags: [bool; 6]) -> Options {
        let [
            strip_tashkeel,
            strip_tatweel,
            normalize_alif,
            normalize_ya,
            ta_marbuta,
            remove_punct,
        ] = flags;
        Options {
            strip_tashkeel,
            strip_tatweel,
            normalize_alif,
            normalize_ya,
            ta_marbuta,
            remove_punct,
        }
    }

    /// Normalize a single string.
    #[pyfunction]
    #[pyo3(signature = (text, *, strip_tashkeel=true, strip_tatweel=true, normalize_alif=true,
                        normalize_ya=true, ta_marbuta=false, remove_punct=false))]
    #[allow(clippy::too_many_arguments)]
    fn normalize<'py>(
        py: Python<'py>,
        text: &Bound<'py, PyString>,
        strip_tashkeel: bool,
        strip_tatweel: bool,
        normalize_alif: bool,
        normalize_ya: bool,
        ta_marbuta: bool,
        remove_punct: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let o = opts([
            strip_tashkeel,
            strip_tatweel,
            normalize_alif,
            normalize_ya,
            ta_marbuta,
            remove_punct,
        ]);
        ucs::transform_one(py, text, &o)
    }

    /// Normalize a list of strings in parallel (rayon) with the GIL released.
    #[pyfunction]
    #[pyo3(signature = (texts, *, strip_tashkeel=true, strip_tatweel=true, normalize_alif=true,
                        normalize_ya=true, ta_marbuta=false, remove_punct=false))]
    #[allow(clippy::too_many_arguments)]
    fn normalize_batch<'py>(
        py: Python<'py>,
        texts: Vec<Bound<'py, PyString>>,
        strip_tashkeel: bool,
        strip_tatweel: bool,
        normalize_alif: bool,
        normalize_ya: bool,
        ta_marbuta: bool,
        remove_punct: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let o = opts([
            strip_tashkeel,
            strip_tatweel,
            normalize_alif,
            normalize_ya,
            ta_marbuta,
            remove_punct,
        ]);
        ucs::transform_many(py, &texts, &o)
    }

    /// Normalize (punctuation always removed) and split into tokens.
    #[pyfunction]
    #[pyo3(signature = (text, *, strip_tashkeel=true, strip_tatweel=true, normalize_alif=true,
                        normalize_ya=true, ta_marbuta=false))]
    fn tokenize<'py>(
        py: Python<'py>,
        text: &Bound<'py, PyString>,
        strip_tashkeel: bool,
        strip_tatweel: bool,
        normalize_alif: bool,
        normalize_ya: bool,
        ta_marbuta: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let o = opts([
            strip_tashkeel,
            strip_tatweel,
            normalize_alif,
            normalize_ya,
            ta_marbuta,
            true,
        ]);
        ucs::tokenize_one(py, text, &o)
    }

    /// Tokenize many strings in parallel with the GIL released. Returns one
    /// space-joined token string per input, which pandas / Polars can split
    /// with a plain `str.split(" ")`.
    #[pyfunction]
    #[pyo3(signature = (texts, *, strip_tashkeel=true, strip_tatweel=true, normalize_alif=true,
                        normalize_ya=true, ta_marbuta=false))]
    fn tokenize_batch_joined<'py>(
        py: Python<'py>,
        texts: Vec<Bound<'py, PyString>>,
        strip_tashkeel: bool,
        strip_tatweel: bool,
        normalize_alif: bool,
        normalize_ya: bool,
        ta_marbuta: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let o = opts([
            strip_tashkeel,
            strip_tatweel,
            normalize_alif,
            normalize_ya,
            ta_marbuta,
            true,
        ]);
        ucs::tokenize_many_joined(py, &texts, &o)
    }

    /// Rasm skeleton of a single string (dots removed, see README).
    #[pyfunction]
    #[pyo3(signature = (text, *, strip_tashkeel=true, keep_final_forms=false))]
    fn skeleton<'py>(
        py: Python<'py>,
        text: &Bound<'py, PyString>,
        strip_tashkeel: bool,
        keep_final_forms: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let o = SkeletonOptions {
            strip_tashkeel,
            keep_final_forms,
        };
        ucs::transform_one(py, text, &o)
    }

    /// Rasm skeleton of many strings in parallel (rayon) with the GIL released.
    #[pyfunction]
    #[pyo3(signature = (texts, *, strip_tashkeel=true, keep_final_forms=false))]
    fn skeleton_batch<'py>(
        py: Python<'py>,
        texts: Vec<Bound<'py, PyString>>,
        strip_tashkeel: bool,
        keep_final_forms: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let o = SkeletonOptions {
            strip_tashkeel,
            keep_final_forms,
        };
        ucs::transform_many(py, &texts, &o)
    }

    /// Number of rayon worker threads (set `RAYON_NUM_THREADS` to change).
    #[pyfunction]
    fn num_threads() -> usize {
        rayon::current_num_threads()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_harakat_and_unifies_alif() {
        let o = Options::default();
        assert_eq!(normalize_str("إِمَامٌ", &o), "امام");
        assert_eq!(normalize_str("مُوسَى", &o), "موسي");
        assert_eq!(normalize_str("العـــلم", &o), "العلم");
    }

    #[test]
    fn tokenizes() {
        let o = Options {
            remove_punct: true,
            ..Options::default()
        };
        assert_eq!(
            tokens_joined("قَالَ: «الْعِلْمُ نُورٌ»، وَ...", &o),
            "قال العلم نور و"
        );
    }

    #[test]
    fn skeleton_merges_dot_variants() {
        let o = SkeletonOptions::default();
        let k = |s: &str| skeleton_str(s, &o);
        assert_eq!(k("النيات"), k("النبات"));
        assert_eq!(k("تلتي"), k("ثلثي"));
        assert_eq!(k("الصخرا"), k("الصحرا"));
        assert_ne!(k("العلم"), k("الحلم"));
        assert_eq!(k("بِسْمِ"), "ٮسم");
        assert_eq!(k("فوق"), k("فوف"));
    }

    #[test]
    fn skeleton_final_forms() {
        let o = SkeletonOptions {
            keep_final_forms: true,
            ..SkeletonOptions::default()
        };
        let k = |s: &str| skeleton_str(s, &o);
        assert_eq!(k("من"), "مں");
        assert_ne!(k("من"), k("مب"));
        assert_eq!(k("فوق"), "ڡوٯ");
        assert_ne!(k("فوق"), k("فوف"));
        assert_eq!(k("علي"), k("على"));
        assert_eq!(k("نـ"), "ٮ"); // tatweel keeps the connected shape
        assert_eq!(k("مِنْ"), "مں"); // harakat do not break finality
    }
}
