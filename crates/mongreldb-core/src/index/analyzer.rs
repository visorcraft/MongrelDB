//! Configurable text analyzer for built-in BM25 retrieval.
//!
//! The default English analyzer lowercases, drops a standard stopword list,
//! and applies the Porter stemmer. Callers can disable any of those stages.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::OnceLock;

/// Analyzer knobs stored with a BM25 index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalyzerConfig {
    #[serde(default = "default_true")]
    pub lowercase: bool,
    #[serde(default = "default_true")]
    pub stopwords: bool,
    #[serde(default = "default_true")]
    pub stemming: bool,
}

fn default_true() -> bool {
    true
}

impl Default for AnalyzerConfig {
    fn default() -> Self {
        Self {
            lowercase: true,
            stopwords: true,
            stemming: true,
        }
    }
}

/// Tokenize `text` with `config` and return the analyzed terms in order.
pub fn analyze_text(text: &str, config: &AnalyzerConfig) -> Vec<String> {
    let mut terms = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            if config.lowercase {
                current.extend(ch.to_lowercase());
            } else {
                current.push(ch);
            }
        } else if !current.is_empty() {
            push_term(&mut terms, std::mem::take(&mut current), config);
        }
    }
    if !current.is_empty() {
        push_term(&mut terms, current, config);
    }
    terms
}

fn push_term(terms: &mut Vec<String>, mut token: String, config: &AnalyzerConfig) {
    if token.is_empty() {
        return;
    }
    if config.stopwords && english_stopwords().contains(token.as_str()) {
        return;
    }
    if config.stemming {
        token = porter_stem(&token);
    }
    if !token.is_empty() {
        terms.push(token);
    }
}

fn english_stopwords() -> &'static HashSet<&'static str> {
    static STOPWORDS: OnceLock<HashSet<&'static str>> = OnceLock::new();
    STOPWORDS.get_or_init(|| {
        [
            "a",
            "about",
            "above",
            "after",
            "again",
            "against",
            "all",
            "am",
            "an",
            "and",
            "any",
            "are",
            "as",
            "at",
            "be",
            "because",
            "been",
            "before",
            "being",
            "below",
            "between",
            "both",
            "but",
            "by",
            "can",
            "did",
            "do",
            "does",
            "doing",
            "down",
            "during",
            "each",
            "few",
            "for",
            "from",
            "further",
            "had",
            "has",
            "have",
            "having",
            "he",
            "her",
            "here",
            "hers",
            "herself",
            "him",
            "himself",
            "his",
            "how",
            "i",
            "if",
            "in",
            "into",
            "is",
            "it",
            "its",
            "itself",
            "just",
            "me",
            "more",
            "most",
            "my",
            "myself",
            "no",
            "nor",
            "not",
            "now",
            "of",
            "off",
            "on",
            "once",
            "only",
            "or",
            "other",
            "our",
            "ours",
            "ourselves",
            "out",
            "over",
            "own",
            "same",
            "she",
            "should",
            "so",
            "some",
            "such",
            "than",
            "that",
            "the",
            "their",
            "theirs",
            "them",
            "themselves",
            "then",
            "there",
            "these",
            "they",
            "this",
            "those",
            "through",
            "to",
            "too",
            "under",
            "until",
            "up",
            "very",
            "was",
            "we",
            "were",
            "what",
            "when",
            "where",
            "which",
            "while",
            "who",
            "whom",
            "why",
            "will",
            "with",
            "you",
            "your",
            "yours",
            "yourself",
            "yourselves",
        ]
        .into_iter()
        .collect()
    })
}

/// Classic Porter stemmer for English ASCII tokens. Non-ASCII tokens pass
/// through unchanged so the analyzer stays deterministic on mixed text.
/// Preserves ASCII casing when the input contains uppercase letters so
/// `lowercase: false, stemming: true` retains case distinctions.
pub fn porter_stem(token: &str) -> String {
    if !token.is_ascii() || token.len() <= 2 {
        return token.to_string();
    }
    let has_upper = token.bytes().any(|b| b.is_ascii_uppercase());
    let mut word = token.to_ascii_lowercase();
    step1a(&mut word);
    step1b(&mut word);
    step1c(&mut word);
    step2(&mut word);
    step3(&mut word);
    step4(&mut word);
    step5(&mut word);
    if !has_upper {
        return word;
    }
    restore_ascii_case(token, &word)
}

fn restore_ascii_case(original: &str, stemmed: &str) -> String {
    let orig = original.as_bytes();
    let mut saw_alpha = false;
    let mut all_upper = true;
    for b in orig {
        if b.is_ascii_alphabetic() {
            saw_alpha = true;
            if !b.is_ascii_uppercase() {
                all_upper = false;
                break;
            }
        }
    }
    if saw_alpha && all_upper {
        return stemmed.to_ascii_uppercase();
    }
    let mut out = String::with_capacity(stemmed.len());
    for (idx, b) in stemmed.bytes().enumerate() {
        let ch = if orig.get(idx).is_some_and(|c| c.is_ascii_uppercase()) {
            b.to_ascii_uppercase()
        } else {
            b
        };
        out.push(ch as char);
    }
    out
}

fn is_consonant(bytes: &[u8], i: usize) -> bool {
    match bytes[i] {
        b'a' | b'e' | b'i' | b'o' | b'u' => false,
        b'y' => i == 0 || !is_consonant(bytes, i - 1),
        _ => true,
    }
}

fn measure(word: &str) -> usize {
    let bytes = word.as_bytes();
    let mut n = 0;
    let mut i = 0;
    while i < bytes.len() && is_consonant(bytes, i) {
        i += 1;
    }
    while i < bytes.len() {
        while i < bytes.len() && !is_consonant(bytes, i) {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        n += 1;
        while i < bytes.len() && is_consonant(bytes, i) {
            i += 1;
        }
    }
    n
}

fn has_vowel(word: &str) -> bool {
    let bytes = word.as_bytes();
    (0..bytes.len()).any(|i| !is_consonant(bytes, i))
}

fn ends_double_consonant(word: &str) -> bool {
    let bytes = word.as_bytes();
    bytes.len() >= 2
        && bytes[bytes.len() - 1] == bytes[bytes.len() - 2]
        && is_consonant(bytes, bytes.len() - 1)
}

fn cvc(word: &str) -> bool {
    let bytes = word.as_bytes();
    if bytes.len() < 3 {
        return false;
    }
    let i = bytes.len() - 1;
    is_consonant(bytes, i - 2)
        && !is_consonant(bytes, i - 1)
        && is_consonant(bytes, i)
        && !matches!(bytes[i], b'w' | b'x' | b'y')
}

fn replace_suffix(word: &mut String, suffix: &str, replacement: &str) -> bool {
    if word.ends_with(suffix) {
        word.truncate(word.len() - suffix.len());
        word.push_str(replacement);
        true
    } else {
        false
    }
}

fn step1a(word: &mut String) {
    if replace_suffix(word, "sses", "ss") {
        return;
    }
    if replace_suffix(word, "ies", "i") {
        return;
    }
    if word.ends_with("ss") {
        return;
    }
    if word.ends_with('s') {
        word.pop();
    }
}

fn step1b(word: &mut String) {
    if replace_suffix(word, "eed", "ee") {
        if measure(&word[..word.len() - 2]) == 0 {
            word.push('d');
        }
        return;
    }
    let mut stripped = false;
    if word.ends_with("ed") && has_vowel(&word[..word.len() - 2]) {
        word.truncate(word.len() - 2);
        stripped = true;
    } else if word.ends_with("ing") && has_vowel(&word[..word.len() - 3]) {
        word.truncate(word.len() - 3);
        stripped = true;
    }
    if stripped {
        if word.ends_with("at") || word.ends_with("bl") || word.ends_with("iz") {
            word.push('e');
        } else if ends_double_consonant(word)
            && !word.ends_with('l')
            && !word.ends_with('s')
            && !word.ends_with('z')
        {
            word.pop();
        } else if measure(word) == 1 && cvc(word) {
            word.push('e');
        }
    }
}

fn step1c(word: &mut String) {
    if word.ends_with('y') && has_vowel(&word[..word.len() - 1]) {
        word.pop();
        word.push('i');
    }
}

fn step2(word: &mut String) {
    const RULES: &[(&str, &str)] = &[
        ("ational", "ate"),
        ("tional", "tion"),
        ("enci", "ence"),
        ("anci", "ance"),
        ("izer", "ize"),
        ("abli", "able"),
        ("alli", "al"),
        ("entli", "ent"),
        ("eli", "e"),
        ("ousli", "ous"),
        ("ization", "ize"),
        ("ation", "ate"),
        ("ator", "ate"),
        ("alism", "al"),
        ("iveness", "ive"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("aliti", "al"),
        ("iviti", "ive"),
        ("biliti", "ble"),
    ];
    for (suffix, replacement) in RULES {
        if word.ends_with(suffix) {
            let stem = &word[..word.len() - suffix.len()];
            if measure(stem) > 0 {
                word.truncate(stem.len());
                word.push_str(replacement);
            }
            return;
        }
    }
}

fn step3(word: &mut String) {
    const RULES: &[(&str, &str)] = &[
        ("icate", "ic"),
        ("ative", ""),
        ("alize", "al"),
        ("iciti", "ic"),
        ("ical", "ic"),
        ("ful", ""),
        ("ness", ""),
    ];
    for (suffix, replacement) in RULES {
        if word.ends_with(suffix) {
            let stem = &word[..word.len() - suffix.len()];
            if measure(stem) > 0 {
                word.truncate(stem.len());
                word.push_str(replacement);
            }
            return;
        }
    }
}

fn step4(word: &mut String) {
    const SUFFIXES: &[&str] = &[
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ou",
        "ism", "ate", "iti", "ous", "ive", "ize",
    ];
    for suffix in SUFFIXES {
        if word.ends_with(suffix) {
            let stem = &word[..word.len() - suffix.len()];
            if measure(stem) > 1 {
                word.truncate(stem.len());
            }
            return;
        }
    }
    if word.ends_with("ion") {
        let stem = &word[..word.len() - 3];
        if measure(stem) > 1 && (stem.ends_with('s') || stem.ends_with('t')) {
            word.truncate(stem.len());
        }
    }
}

fn step5(word: &mut String) {
    if word.ends_with('e') {
        let stem = &word[..word.len() - 1];
        let m = measure(stem);
        if m > 1 || (m == 1 && !cvc(stem)) {
            word.pop();
        }
    }
    if measure(word) > 1 && ends_double_consonant(word) && word.ends_with('l') {
        word.pop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_analyzer_stems_and_drops_stopwords() {
        let terms = analyze_text("The running stocks were valued", &AnalyzerConfig::default());
        assert!(terms.contains(&"run".to_string()));
        assert!(terms.contains(&"stock".to_string()));
        assert!(terms.contains(&"valu".to_string()));
        assert!(!terms.iter().any(|term| term == "the" || term == "were"));
    }

    #[test]
    fn porter_matches_canonical_examples() {
        assert_eq!(porter_stem("caresses"), "caress");
        assert_eq!(porter_stem("ponies"), "poni");
        assert_eq!(porter_stem("cats"), "cat");
        assert_eq!(porter_stem("agreed"), "agre");
        assert_eq!(porter_stem("disabled"), "disabl");
    }

    #[test]
    fn disabled_lowercasing_preserves_case_with_stemming() {
        let config = AnalyzerConfig {
            lowercase: false,
            stopwords: true,
            stemming: true,
        };
        let terms = analyze_text("Running running RUNNING Stocks stocks", &config);
        assert_eq!(terms, vec!["Run", "run", "RUN", "Stock", "stock"]);
        assert_eq!(porter_stem("Hoping"), "Hope");
        assert_eq!(porter_stem("HOPING"), "HOPE");
        assert_eq!(porter_stem("iPhones"), "iPhon");
    }
}
