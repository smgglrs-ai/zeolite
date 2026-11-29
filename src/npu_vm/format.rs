//! format.hpp + format.cpp — formatString (format.hpp:16-18,
//! format.cpp:14-43).
//!
//! Replaces "{}" placeholders with the provided arguments; extra arguments
//! are appended separated by a space; extra placeholders stay as-is.

/// format.cpp:14-43
pub fn format_string(format: &str, args: &[String]) -> String {
    use std::fmt::Write;
    let mut stream = String::new();
    let mut format_offset = 0usize;
    let mut arg_index = 0usize;

    loop {
        // format.find("{}", formatOffset) (format.cpp:21)
        let placeholder_pos = format[format_offset..]
            .find("{}")
            .map(|p| p + format_offset);
        let Some(placeholder_pos) = placeholder_pos else {
            stream.push_str(&format[format_offset..]);
            break;
        };
        stream.push_str(&format[format_offset..placeholder_pos]);
        if arg_index < args.len() {
            let _ = write!(stream, "{}", args[arg_index]);
            arg_index += 1;
        } else {
            stream.push_str("{}"); // format.cpp:33-35
        }
        format_offset = placeholder_pos + 2;
    }

    // format.cpp:38-40 — extra args appended, space-separated
    while arg_index < args.len() {
        stream.push(' ');
        stream.push_str(&args[arg_index]);
        arg_index += 1;
    }

    stream
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_substitution() {
        assert_eq!(format_string("a {} c", &["b".into()]), "a b c");
        assert_eq!(format_string("{} {}", &["1".into(), "2".into()]), "1 2");
    }

    #[test]
    fn more_placeholders_than_args() {
        // format.cpp:33-35 — extra placeholders left as-is
        assert_eq!(format_string("{} {}", &["x".into()]), "x {}");
    }

    #[test]
    fn more_args_than_placeholders() {
        // format.cpp:38-40 — extra args appended space-separated
        assert_eq!(format_string("a", &["1".into(), "2".into()]), "a 1 2");
    }

    #[test]
    fn no_placeholders() {
        assert_eq!(format_string("plain", &[]), "plain");
        assert_eq!(format_string("", &[]), "");
    }
}
