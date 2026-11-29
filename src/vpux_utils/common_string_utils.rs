//! core/common_string_utils.{hpp,cpp}
//! (common_string_utils.hpp:17-26, common_string_utils.cpp:12-44).

/// common_string_utils.cpp:12-29 — splitRangeAndApply: splits [begin,end)
/// on delim, invoking the callback for each piece (empty pieces included,
/// matching the C++ loop shape).
pub fn split_range_and_apply(input: &str, delim: char, callback: impl FnMut(&str)) {
    let mut cb = callback;
    let bytes = input.as_bytes();
    let mut cur_begin = 0usize;
    let mut cur_end = 0usize;
    while cur_end < bytes.len() {
        while cur_end < bytes.len() && bytes[cur_end] as char != delim {
            cur_end += 1;
        }
        cb(&input[cur_begin..cur_end]);
        if cur_end < bytes.len() {
            cur_end += 1;
            cur_begin = cur_end;
        }
    }
}

/// common_string_utils.cpp:31-44 — sanitizeFilename: replace characters
/// outside [a-zA-Z0-9_.-] with '_', truncate to maxLen, default "model"
/// for empty input.
pub fn sanitize_filename(input: &str, max_len: usize) -> String {
    let mut s: String = input.chars().take(max_len).collect();
    // NOTE: the C++ truncates by BYTES (substr(0, maxLen)); the char-boundary
    // form here never panics and is byte-compatible for ASCII inputs, which
    // is the only use in the compiler (model names).
    let sanitized: String = s
        .chars()
        .map(|c| {
            if !c.is_ascii_alphanumeric() && c != '_' && c != '-' && c != '.' {
                '_'
            } else {
                c
            }
        })
        .collect();
    s = sanitized;
    if s.is_empty() {
        s = "model".to_string();
    }
    s
}

/// default maxLen = 200 (common_string_utils.hpp:24)
pub fn sanitize_filename_default(input: &str) -> String {
    sanitize_filename(input, 200)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_basic() {
        let mut parts = Vec::new();
        split_range_and_apply("a,b,c", ',', |p| parts.push(p.to_string()));
        assert_eq!(parts, vec!["a", "b", "c"]);
    }

    #[test]
    fn split_keeps_empty_pieces() {
        // C++ emits an empty piece for "a,,b" and for a trailing delim
        let mut parts = Vec::new();
        split_range_and_apply("a,,b", ',', |p| parts.push(p.to_string()));
        assert_eq!(parts, vec!["a", "", "b"]);
        // a trailing delimiter does NOT emit a trailing empty piece (the
        // C++ loop exits when curEnd reaches end, common_string_utils.cpp:22)
        let mut parts = Vec::new();
        split_range_and_apply("a,", ',', |p| parts.push(p.to_string()));
        assert_eq!(parts, vec!["a"]);
        let mut parts = Vec::new();
        split_range_and_apply("", ',', |p| parts.push(p.to_string()));
        assert!(parts.is_empty());
    }

    #[test]
    fn sanitize() {
        assert_eq!(sanitize_filename("model.xml", 200), "model.xml");
        assert_eq!(sanitize_filename("a b/c", 200), "a_b_c");
        assert_eq!(sanitize_filename("", 200), "model");
        assert_eq!(sanitize_filename("x", 0), "model"); // truncated to empty
        let long = "a".repeat(300);
        assert_eq!(sanitize_filename(&long, 200).len(), 200);
    }
}
