//! The FileCheck-subset matcher — the CHECK-directive engine of the lit
//! test port (stage39-lit).
//!
//! Translated from the LLVM FileCheck semantics
//! (llvm-project llvm/lib/FileCheck/FileCheck.cpp; the user-facing
//! contract is https://llvm.org/docs/CommandGuide/FileCheck.html) at the
//! DIRECTIVE level: the subset the npu_compiler lit tree actually uses
//! (machine-audited: `grep -oh 'CHECK[A-Z-]*' tests/lit -r | sort | uniq
//! -c` — CHECK, CHECK-NEXT, CHECK-SAME, CHECK-NOT, CHECK-LABEL,
//! CHECK-COUNT-<N>, CHECK-DAG, and the `{LITERAL}` modifier).
//!
//! Pattern language (FileCheck.cpp's Pattern class, the subset):
//!   - literal text; a whitespace RUN in the pattern matches any
//!     whitespace run in the output (docs §"FileCheck String Matching
//!     Rules": "matching is case-sensitive... whitespace matches
//!     whitespace")
//!   - `[[NAME:REGEX]]` — variable definition (the regex is the
//!     mini-regex below)
//!   - `[[NAME]]` — variable use (matches the captured text)
//!   - `{{REGEX}}` — an inline regex block
//!   - with the `{LITERAL}` modifier the whole pattern is literal
//!     (no regex/variable processing)
//!
//! The REGEX subset (the forms the vpux tests use, e.g. `%.+`,
//! `%[^:]+`, `[a-z]+`): single chars `.`, character classes `[...]`
//! with `^` negation and ranges, `+`/`*`/`?` quantifiers on the
//! preceding atom, and concatenation. Alternation/anchors are NOT
//! supported — a test needing them is recorded, not weakened
//! (parse_form / match_form return the unsupported-form error).

use std::collections::HashMap;
use std::fmt;

// ---------------------------------------------------------------------------
// Directives
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DirectiveKind {
    /// CHECK — match the pattern on the first line from the cursor.
    Check,
    /// CHECK-NEXT — match on the line immediately after the previous
    /// match (docs: "the directive must match the line immediately
    /// following the one containing the previous match").
    Next,
    /// CHECK-SAME — match on the SAME line as the previous match
    /// (continuation lines).
    Same,
    /// CHECK-NOT — the pattern must NOT match between the previous
    /// positive match and the next positive match.
    Not,
    /// CHECK-LABEL — like CHECK, but the match splits the input into
    /// blocks (the cursor may not cross a label without matching).
    Label,
    /// CHECK-COUNT-<N>: match the pattern N times.
    Count(usize),
    /// CHECK-DAG — all consecutive DAG directives match in any order
    /// after the cursor; the cursor advances past the last of them.
    Dag,
}

#[derive(Clone, Debug)]
pub struct Directive {
    pub kind: DirectiveKind,
    /// The raw pattern text after the `:` (whitespace-trimmed left).
    pub pattern: String,
    /// The `{LITERAL}` modifier.
    pub literal: bool,
    /// 1-based line number in the source .mlir file (error reporting).
    pub line: usize,
}

/// Extract the CHECK directives from a test file's text (the `//`
/// comment form the mlir lit tests use; the `;` form is not used in the
/// npu_compiler tree).
pub fn extract_directives(text: &str) -> Vec<Directive> {
    let mut out = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let line = raw.trim_start();
        let Some(rest) = line.strip_prefix("//") else {
            continue;
        };
        // optional spaces, then the directive keyword
        let rest = rest.trim_start();
        let Some(d) = parse_directive(rest, i + 1) else {
            continue;
        };
        out.push(d);
    }
    out
}

fn parse_directive(rest: &str, line: usize) -> Option<Directive> {
    // CHECK{LITERAL} / CHECK-NEXT{LITERAL} / CHECK-COUNT-N / ...
    let (word, after_word) = split_word(rest);
    let mut literal = false;
    let mut word = word.to_string();
    let mut after = after_word;
    if after.starts_with("{LITERAL}") {
        literal = true;
        after = &after["{LITERAL}".len()..];
        word.push_str("{LITERAL}");
    }
    let kind = if word == "CHECK" {
        DirectiveKind::Check
    } else if word == "CHECK{LITERAL}" {
        literal = true;
        DirectiveKind::Check
    } else if word == "CHECK-NEXT" {
        DirectiveKind::Next
    } else if word == "CHECK-SAME" {
        DirectiveKind::Same
    } else if word == "CHECK-NOT" {
        DirectiveKind::Not
    } else if word == "CHECK-LABEL" {
        DirectiveKind::Label
    } else if word == "CHECK-DAG" {
        DirectiveKind::Dag
    } else if let Some(n) = word.strip_prefix("CHECK-COUNT-") {
        DirectiveKind::Count(n.parse().ok()?)
    } else {
        return None;
    };
    let after = after.strip_prefix(':')?;
    // FileCheck strips leading whitespace of the pattern only.
    Some(Directive {
        kind,
        pattern: after.trim_start_matches(' ').to_string(),
        literal,
        line,
    })
}

fn split_word(s: &str) -> (&str, &str) {
    let end = s
        .find(|c: char| {
            !(c.is_ascii_alphanumeric() || c == '-' || c == '{' || c == '}' || c == '_')
        })
        .unwrap_or(s.len());
    (&s[..end], &s[end..])
}

// ---------------------------------------------------------------------------
// The pattern language
// ---------------------------------------------------------------------------

/// One compiled pattern: a sequence of segments.
#[derive(Clone, Debug)]
enum Segment {
    /// Literal text (whitespace runs pre-collapsed).
    Lit(String),
    /// Inline regex block `{{...}}` or the regex half of a var def
    /// (carrying the defined variable's name, if any).
    Regex(MiniRegex, Option<String>),
    /// Variable use.
    Use(String),
}

pub struct CompiledPattern {
    segments: Vec<Segment>,
    /// Names of variables defined by this pattern, in order.
    defines: Vec<String>,
    pub source: String,
    pub line: usize,
}

#[derive(Debug)]
pub enum CompileError {
    UnsupportedForm(String),
    BadRegex(String),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompileError::UnsupportedForm(s) => {
                write!(f, "unsupported FileCheck form: {s}")
            }
            CompileError::BadRegex(s) => write!(f, "bad regex: {s}"),
        }
    }
}

/// Compile a pattern (FileCheck.cpp Pattern::compilePattern).
pub fn compile(pattern: &str, literal: bool, line: usize) -> Result<CompiledPattern, CompileError> {
    if literal {
        return Ok(CompiledPattern {
            segments: vec![Segment::Lit(collapse_ws(pattern))],
            defines: Vec::new(),
            source: pattern.to_string(),
            line,
        });
    }
    let mut segments = Vec::new();
    let mut defines = Vec::new();
    let bytes: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    let mut lit = String::new();
    while i < bytes.len() {
        let c = bytes[i];
        if c == '[' && i + 1 < bytes.len() && bytes[i + 1] == '[' {
            // [[NAME:REGEX]] or [[NAME]]. The terminating `]]` scan
            // SKIPS a `]` that closes an open regex character class —
            // FileCheck's own form `[[NAME:%arg[0-9]]]` defines the
            // regex `%arg[0-9]` (the class's `]` is not a terminator)
            let Some(close) = find_subst_close(&bytes, i) else {
                return Err(CompileError::UnsupportedForm("unterminated [[".into()));
            };
            let inner: String = bytes[i + 2..close].iter().collect();
            flush_lit(&mut segments, &mut lit);
            if let Some((name, regex)) = inner.split_once(':') {
                let mr = MiniRegex::parse(regex)
                    .map_err(|e| CompileError::BadRegex(format!("{regex}: {e}")))?;
                segments.push(Segment::Regex(mr, Some(name.to_string())));
                defines.push(name.to_string());
            } else {
                segments.push(Segment::Use(inner));
            }
            i = close + 2;
        } else if c == '{' && i + 1 < bytes.len() && bytes[i + 1] == '{' {
            let Some(close) = find_str(&bytes, i, "}}") else {
                return Err(CompileError::UnsupportedForm("unterminated {{".into()));
            };
            let regex: String = bytes[i + 2..close].iter().collect();
            flush_lit(&mut segments, &mut lit);
            segments.push(Segment::Regex(
                MiniRegex::parse(&regex)
                    .map_err(|e| CompileError::BadRegex(format!("{regex}: {e}")))?,
                None,
            ));
            i = close + 2;
        } else if c.is_whitespace() {
            // collapse the run; matched flexibly against output ws
            while i < bytes.len() && bytes[i].is_whitespace() {
                i += 1;
            }
            lit.push(' ');
        } else {
            lit.push(c);
            i += 1;
        }
    }
    flush_lit(&mut segments, &mut lit);
    Ok(CompiledPattern {
        segments,
        defines,
        source: pattern.to_string(),
        line,
    })
}

fn flush_lit(segments: &mut Vec<Segment>, lit: &mut String) {
    if !lit.is_empty() {
        segments.push(Segment::Lit(std::mem::take(lit)));
    }
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn find_str(chars: &[char], from: usize, needle: &str) -> Option<usize> {
    let n: Vec<char> = needle.chars().collect();
    let mut i = from;
    while i + n.len() <= chars.len() {
        if chars[i..i + n.len()] == n[..] {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// The index of the `]]` closing the `[[` at `open` — skipping `]`
/// characters that close a regex character class opened inside the
/// substitution (FileCheck.cpp's pattern parser: `[[X:%arg[0-9]]]`
/// defines `%arg[0-9]`).
fn find_subst_close(chars: &[char], open: usize) -> Option<usize> {
    let mut i = open + 2;
    let mut class_depth = 0i32;
    while i < chars.len() {
        match chars[i] {
            '[' if class_depth > 0 || i + 1 < chars.len() && chars[i + 1] != '[' => {
                class_depth += 1
            }
            ']' if class_depth > 0 => class_depth -= 1,
            ']' => {
                if i + 1 < chars.len() && chars[i + 1] == ']' {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

// ---------------------------------------------------------------------------
// The mini-regex: concatenation, '.', classes, + * ? quantifiers
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Atom {
    Any,
    Class { neg: bool, items: Vec<(char, char)> },
    Char(char),
}

#[derive(Clone, Debug)]
enum Piece {
    Atom(Atom),
    Repeat(Atom, u32, Option<u32>), // min, max
}

#[derive(Clone, Debug)]
pub struct MiniRegex {
    pieces: Vec<Piece>,
}

impl MiniRegex {
    /// The ANCHORED capture form (`%.+` — FileCheck's `[[NAME:%.+]]`
    /// regex bodies): a run of fixed chars followed by ONE any-char
    /// repeat. Some((prefix, min, max)) — the prefix matches
    /// literally, the remainder window is the repeat; no per-end
    /// re-match needed.
    fn anchored_any_repeat(&self) -> Option<(Vec<char>, u32, Option<u32>)> {
        let mut prefix = Vec::new();
        for p in &self.pieces[..self.pieces.len().saturating_sub(1)] {
            match p {
                Piece::Atom(Atom::Char(c)) => prefix.push(*c),
                _ => return None,
            }
        }
        match self.pieces.last()? {
            Piece::Repeat(Atom::Any, min, max) => Some((prefix, *min, *max)),
            _ => None,
        }
    }

    pub fn parse(s: &str) -> Result<MiniRegex, String> {
        let chars: Vec<char> = s.chars().collect();
        let (pieces, i) = Self::parse_seq(&chars, 0)?;
        if i != chars.len() {
            return Err(format!(
                "trailing input at {}",
                &chars[i..].iter().collect::<String>()
            ));
        }
        Ok(MiniRegex { pieces })
    }

    fn parse_seq(chars: &[char], mut i: usize) -> Result<(Vec<Piece>, usize), String> {
        let mut pieces = Vec::new();
        while i < chars.len() {
            let c = chars[i];
            if c == ')' {
                break;
            }
            let atom = match c {
                '.' => {
                    i += 1;
                    Atom::Any
                }
                '[' => {
                    // class
                    let mut j = i + 1;
                    let neg = j < chars.len() && chars[j] == '^';
                    if neg {
                        j += 1;
                    }
                    let mut items = Vec::new();
                    let mut first = true;
                    while j < chars.len() && (chars[j] != ']' || first) {
                        first = false;
                        let lo = chars[j];
                        if j + 2 < chars.len() && chars[j + 1] == '-' && chars[j + 2] != ']' {
                            items.push((lo, chars[j + 2]));
                            j += 3;
                        } else {
                            items.push((lo, lo));
                            j += 1;
                        }
                    }
                    if j >= chars.len() {
                        return Err("unterminated class".into());
                    }
                    i = j + 1;
                    Atom::Class { neg, items }
                }
                '\\' => {
                    if i + 1 >= chars.len() {
                        return Err("dangling backslash".into());
                    }
                    i += 2;
                    Atom::Char(chars[i - 1])
                }
                c => {
                    i += 1;
                    Atom::Char(c)
                }
            };
            // quantifier
            if i < chars.len() {
                let q = chars[i];
                let piece = match q {
                    '+' => {
                        i += 1;
                        Piece::Repeat(atom, 1, None)
                    }
                    '*' => {
                        i += 1;
                        Piece::Repeat(atom, 0, None)
                    }
                    '?' => {
                        i += 1;
                        Piece::Repeat(atom, 0, Some(1))
                    }
                    _ => Piece::Atom(atom),
                };
                pieces.push(piece);
            } else {
                pieces.push(Piece::Atom(atom));
            }
        }
        Ok((pieces, i))
    }

    /// Match against `text`, anchored at 0; returns the matched LENGTH on
    /// success. Greedy with backtracking (the inputs are single lines —
    /// worst case is bounded and small).
    fn match_prefix(&self, text: &[char]) -> Option<usize> {
        Self::match_seq(&self.pieces, text, 0)
    }

    fn match_seq(pieces: &[Piece], text: &[char], pos: usize) -> Option<usize> {
        if pieces.is_empty() {
            return Some(pos);
        }
        match &pieces[0] {
            Piece::Atom(a) => {
                if pos < text.len() && atom_matches(a, text[pos]) {
                    Self::match_seq(&pieces[1..], text, pos + 1)
                } else {
                    None
                }
            }
            Piece::Repeat(a, min, max) => {
                let min = *min as usize;
                // count how many consecutive matches
                let mut n = 0usize;
                let mut p = pos;
                while max.map(|m| n < m as usize).unwrap_or(true)
                    && p < text.len()
                    && atom_matches(a, text[p])
                {
                    p += 1;
                    n += 1;
                }
                // backtracking: try longest first
                let mut k = n;
                loop {
                    if k >= min {
                        if let Some(end) = Self::match_seq(&pieces[1..], text, pos + k) {
                            return Some(end);
                        }
                    }
                    if k <= min {
                        return None;
                    }
                    k -= 1;
                }
            }
        }
    }
}

fn atom_matches(a: &Atom, c: char) -> bool {
    match a {
        Atom::Any => true,
        Atom::Char(x) => *x == c,
        Atom::Class { neg, items } => {
            let hit = items.iter().any(|(lo, hi)| c >= *lo && c <= *hi);
            hit != *neg
        }
    }
}

// ---------------------------------------------------------------------------
// Matching a compiled pattern against a line
// ---------------------------------------------------------------------------

/// Try to match `pat` anchored at the start of `line`; returns
/// (chars consumed, new variables). Partial (prefix) matching is NOT
/// FileCheck semantics — the pattern must consume up to its end, but
/// may stop before the line's end (FileCheck matches a prefix of the
/// line; CHECK-SAME continuation relies on this).
fn match_at(
    pat: &CompiledPattern,
    line: &[char],
    vars: &HashMap<String, String>,
) -> Option<(usize, Vec<(String, String)>)> {
    fn rec(
        segs: &[Segment],
        line: &[char],
        pos: usize,
        vars: &HashMap<String, String>,
        out: &mut Vec<(String, String)>,
    ) -> Option<usize> {
        if segs.is_empty() {
            return Some(pos);
        }
        match &segs[0] {
            Segment::Lit(lit) => {
                // the lit is ws-collapsed; match its words flexibly
                let mut p = pos;
                for (wi, word) in lit.split(' ').enumerate() {
                    if wi > 0 {
                        // one or more whitespace in the line
                        if p < line.len() && line[p].is_whitespace() {
                            while p < line.len() && line[p].is_whitespace() {
                                p += 1;
                            }
                        } else {
                            return None;
                        }
                    }
                    let w: Vec<char> = word.chars().collect();
                    if line.len() >= p + w.len() && line[p..p + w.len()] == w[..] {
                        p += w.len();
                    } else {
                        return None;
                    }
                }
                rec(&segs[1..], line, p, vars, out)
            }
            Segment::Regex(r, name) => {
                // fast path: the ANCHORED capture form (`%.+` —
                // FileCheck's `[[NAME:%.+]]` bodies): the char prefix
                // matches literally, the remainder window is the
                // Any-repeat — no re-match per end (the general loop
                // below is quadratic on the huge single-line dense
                // literals the reference's own mlir prints — a
                // 64x64x4x4 f16 const is one ~800 KB line)
                if let Some((prefix, min, max)) = r.anchored_any_repeat() {
                    let min = min as usize;
                    if line.len() >= pos + prefix.len()
                        && line[pos..pos + prefix.len()] == prefix[..]
                    {
                        let body = pos + prefix.len();
                        for end in (body..=line.len()).rev() {
                            let n = end - body;
                            if n < min {
                                break;
                            }
                            if max.map(|m| n > m as usize).unwrap_or(false) {
                                continue;
                            }
                            if let Some(next) = rec(&segs[1..], line, end, vars, out) {
                                if let Some(name) = name {
                                    let text: String = line[pos..end].iter().collect();
                                    out.push((name.clone(), text));
                                }
                                return Some(next);
                            }
                        }
                    }
                    return None;
                }
                // greedy backtracking over the regex prefix match
                // (bounded: try the longest match first up to line end)
                for end in (pos..=line.len()).rev() {
                    if let Some(len) = r.match_prefix(&line[pos..end]) {
                        if pos + len == end {
                            if let Some(next) = rec(&segs[1..], line, end, vars, out) {
                                if let Some(name) = name {
                                    let text: String = line[pos..end].iter().collect();
                                    out.push((name.clone(), text));
                                }
                                return Some(next);
                            }
                        }
                    }
                }
                None
            }
            Segment::Use(name) => {
                let v = vars.get(name)?;
                let w: Vec<char> = v.chars().collect();
                if line.len() >= pos + w.len() && line[pos..pos + w.len()] == w[..] {
                    rec(&segs[1..], line, pos + w.len(), vars, out)
                } else {
                    None
                }
            }
        }
    }
    let mut out = Vec::new();
    rec(&pat.segments, line, 0, vars, &mut out).map(|end| (end, out))
}

/// Substring search: find the first position >= from where the pattern
/// matches (FileCheck searches within the line, not anchored).
fn search_in_line(
    pat: &CompiledPattern,
    line: &[char],
    vars: &HashMap<String, String>,
) -> Option<(usize, usize, Vec<(String, String)>)> {
    search_in_line_from(pat, line, 0, vars)
}

fn search_in_line_from(
    pat: &CompiledPattern,
    line: &[char],
    from: usize,
    vars: &HashMap<String, String>,
) -> Option<(usize, usize, Vec<(String, String)>)> {
    // a LEADING anchored capture (`%.+` — the `[[NAME:%.+]]` bodies)
    // only needs trying at the columns its char PREFIX matches: any
    // later match position is subsumed by an earlier prefix
    // occurrence (the Any-repeat window absorbs the gap), and every
    // candidate attempt is linear in the line — the per-column
    // rescan is quadratic on the reference's own ~800 KB dense
    // lines.
    if let Some(Segment::Regex(r, _)) = pat.segments.first() {
        if let Some((prefix, min, _)) = r.anchored_any_repeat() {
            if min >= 1 && !prefix.is_empty() && from + prefix.len() <= line.len() {
                let mut start = from;
                while start + prefix.len() <= line.len() {
                    if line[start..start + prefix.len()] == prefix[..] {
                        if let Some((end, new_vars)) = match_at(pat, &line[start..], vars) {
                            return Some((start, start + end, new_vars));
                        }
                    }
                    start += 1;
                }
                return None;
            }
            if min >= 1 && prefix.is_empty() {
                // a bare leading `.+` subsumes every later start
                // column (the leftmost match IS at `from`)
                if from <= line.len() {
                    return match_at(pat, &line[from..], vars)
                        .map(|(end, new_vars)| (from, from + end, new_vars));
                }
                return None;
            }
        }
    }
    for start in from..=line.len() {
        if let Some(r) = match_at(pat, &line[start..], vars) {
            return Some((start, start + r.0, r.1));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// The checker
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct CheckFailure {
    pub line: usize,
    pub directive: String,
    pub message: String,
}

impl fmt::Display for CheckFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "line {}: {}: {}",
            self.line, self.directive, self.message
        )
    }
}

/// Run the directives against the output text (FileCheck.cpp
/// checkInput). Returns every failure (FileCheck stops at the first;
/// we collect all for the report).
pub fn check(output: &str, directives: &[Directive]) -> Result<(), Vec<CheckFailure>> {
    let lines: Vec<Vec<char>> = output.lines().map(|l| l.chars().collect()).collect();
    let mut vars: HashMap<String, String> = HashMap::new();
    let mut failures = Vec::new();

    let mut compiled: Vec<(usize, CompiledPattern)> = Vec::new();
    for d in directives {
        match compile(&d.pattern, d.literal, d.line) {
            Ok(c) => compiled.push((0, c)),
            Err(e) => {
                failures.push(CheckFailure {
                    line: d.line,
                    directive: format!("{:?}", d.kind),
                    message: format!("compile: {e} (pattern {:?})", d.pattern),
                });
                // keep indices aligned with `directives`
                compiled.push((
                    0,
                    CompiledPattern {
                        segments: vec![],
                        defines: vec![],
                        source: String::new(),
                        line: d.line,
                    },
                ));
            }
        }
    }

    // cursor: line index of the next line to consider
    let mut cursor = 0usize;
    // the line the previous positive directive matched (CHECK-NEXT/
    // CHECK-SAME anchor to it) + the END COLUMN of its match (the
    // FileCheck cursor — CHECK-SAME continues AFTER it, docs:
    // "CHECK-SAME ... matches on the same line as the previous match")
    let mut prev_end_line: Option<usize> = None;
    let mut prev_end_col: usize = 0;
    // CHECK-NOT window: patterns that must not appear before the next
    // positive match (checked when the window closes)
    let mut pending_not: Vec<(usize, CompiledPattern)> = Vec::new();
    // CHECK-DAG group in flight
    let mut dag_group: Vec<(usize, CompiledPattern)> = Vec::new();

    let mut i = 0;
    while i < directives.len() {
        let d = &directives[i];
        match d.kind {
            DirectiveKind::Not => {
                if !dag_group.is_empty() {
                    failures.push(fail(d, "CHECK-NOT inside a CHECK-DAG group"));
                }
                if let Some((_, c)) = compiled.get(i) {
                    pending_not.push((i, clone_pat(c)));
                }
                i += 1;
            }
            DirectiveKind::Dag => {
                if let Some((_, c)) = compiled.get(i) {
                    dag_group.push((i, clone_pat(c)));
                }
                i += 1;
                // a non-DAG directive closes the group
                if i >= directives.len() || directives[i].kind != DirectiveKind::Dag {
                    if !dag_group.is_empty() {
                        match run_dag(&dag_group, &lines, cursor, &vars) {
                            Ok((new_cursor, new_vars, anchor)) => {
                                if let Some((al, ac)) = anchor {
                                    prev_end_line = Some(al);
                                    prev_end_col = ac;
                                }
                                close_not_window(
                                    &mut pending_not,
                                    &lines,
                                    cursor,
                                    new_cursor,
                                    &vars,
                                    &mut failures,
                                    directives,
                                );
                                cursor = new_cursor.max(cursor);
                                vars.extend(new_vars);
                            }
                            Err(e) => failures.push(e),
                        }
                        dag_group.clear();
                    }
                }
            }
            DirectiveKind::Check
            | DirectiveKind::Label
            | DirectiveKind::Next
            | DirectiveKind::Same
            | DirectiveKind::Count(_) => {
                if !dag_group.is_empty() {
                    failures.push(fail(
                        d,
                        "positive directive directly after CHECK-DAG without closing",
                    ));
                    dag_group.clear();
                }
                let Some((_, c)) = compiled.get(i) else {
                    i += 1;
                    continue;
                };
                let c = clone_pat(c);
                let start = match d.kind {
                    DirectiveKind::Next => prev_end_line.map(|l| l + 1).unwrap_or(0),
                    DirectiveKind::Same => prev_end_line.unwrap_or(0),
                    _ => cursor,
                };
                // CHECK-NEXT/CHECK-SAME match EXACTLY the anchored line
                // (FileCheck.cpp's matchNext/matchSame) — no forward
                // search.
                let anchored = matches!(d.kind, DirectiveKind::Next | DirectiveKind::Same);
                let mut count = 1usize;
                if let DirectiveKind::Count(n) = d.kind {
                    count = n;
                }
                let mut ok = true;
                for _ in 0..count {
                    let found = if anchored {
                        let from_col = if d.kind == DirectiveKind::Same {
                            prev_end_col
                        } else {
                            0
                        };
                        lines
                            .get(start)
                            .and_then(|l| search_in_line_from(&c, l, from_col, &vars))
                            .map(|(_s, end, new_vars)| (start, end, new_vars))
                    } else if let (Some(pl), pc) = (prev_end_line, prev_end_col) {
                        // FileCheck's plain CHECK continues right after
                        // the previous match (same line allowed)
                        find_from_pos(&c, &lines, pl, pc, &vars)
                    } else {
                        find_from(&c, &lines, cursor, &vars)
                    };
                    match found {
                        Some((li, end, new_vars)) => {
                            vars.extend(new_vars);
                            prev_end_line = Some(li);
                            prev_end_col = end;
                            // close the NOT window at the match point
                            close_not_window(
                                &mut pending_not,
                                &lines,
                                cursor,
                                li,
                                &vars,
                                &mut failures,
                                directives,
                            );
                            cursor = li + 1;
                            let _ = end;
                        }
                        None => {
                            let mut resolved = d.pattern.clone();
                            for (k, v) in &vars {
                                resolved = resolved.replace(&format!("[[{k}]]"), v);
                            }
                            failures.push(CheckFailure {
                                line: d.line,
                                directive: format!("{:?}", d.kind),
                                message: format!(
                                    "pattern {:?} (resolved {:?}) not found from line {} (output has {} lines)",
                                    d.pattern,
                                    resolved,
                                    start + 1,
                                    lines.len()
                                ),
                            });
                            ok = false;
                            break;
                        }
                    }
                }
                let _ = ok;
                i += 1;
            }
        }
    }

    // trailing CHECK-NOT window: until end of output
    if !pending_not.is_empty() {
        close_not_window(
            &mut pending_not,
            &lines,
            cursor,
            lines.len(),
            &vars,
            &mut failures,
            directives,
        );
    }
    if !dag_group.is_empty() {
        match run_dag(&dag_group, &lines, cursor, &vars) {
            Ok(_) => {}
            Err(e) => failures.push(e),
        }
    }

    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures)
    }
}

fn clone_pat(c: &CompiledPattern) -> CompiledPattern {
    CompiledPattern {
        segments: c.segments.clone(),
        defines: c.defines.clone(),
        source: c.source.clone(),
        line: c.line,
    }
}

fn fail(d: &Directive, msg: &str) -> CheckFailure {
    CheckFailure {
        line: d.line,
        directive: format!("{:?}", d.kind),
        message: msg.to_string(),
    }
}

fn find_from(
    pat: &CompiledPattern,
    lines: &[Vec<char>],
    from: usize,
    vars: &HashMap<String, String>,
) -> Option<(usize, usize, Vec<(String, String)>)> {
    for li in from..lines.len() {
        if let Some((_start, end, new_vars)) = search_in_line(pat, &lines[li], vars) {
            return Some((li, end, new_vars));
        }
    }
    None
}

/// find_from with the FileCheck DAG non-overlap rule: a CHECK-DAG
/// group's matches "may not overlap" (two identical DAG patterns bind
/// DISTINCT occurrences — the later one keeps scanning past the
/// earlier match's end). `consumed` carries the group's matched
/// (line, start, end) ranges so far.
fn find_from_excl(
    pat: &CompiledPattern,
    lines: &[Vec<char>],
    from: usize,
    vars: &HashMap<String, String>,
    consumed: &[(usize, usize, usize)],
) -> Option<(usize, usize, usize, Vec<(String, String)>)> {
    for li in from..lines.len() {
        let mut from_col = 0usize;
        loop {
            let line = &lines[li];
            let Some((start, end, new_vars)) = search_in_line_from(pat, line, from_col, vars)
            else {
                break;
            };
            let overlaps = consumed
                .iter()
                .any(|&(cl, cs, ce)| cl == li && start < ce && cs < end);
            if !overlaps {
                return Some((li, start, end, new_vars));
            }
            // the next candidate starts at/after the rejected match's
            // end (any earlier start overlaps it)
            from_col = end;
        }
    }
    None
}

/// FileCheck's cursor semantics for plain CHECK: the search continues
/// IMMEDIATELY AFTER the previous match's end position — the rest of
/// the matched line is searchable (FileCheck.cpp's CurPos advance;
/// docs: "CHECK: ... matches ... from the position after the previous
/// match").
fn find_from_pos(
    pat: &CompiledPattern,
    lines: &[Vec<char>],
    from_line: usize,
    from_col: usize,
    vars: &HashMap<String, String>,
) -> Option<(usize, usize, Vec<(String, String)>)> {
    if from_line < lines.len() {
        if let Some((_start, end, new_vars)) =
            search_in_line_from(pat, &lines[from_line], from_col, vars)
        {
            return Some((from_line, end, new_vars));
        }
    }
    for li in from_line + 1..lines.len() {
        if let Some((_start, end, new_vars)) = search_in_line(pat, &lines[li], vars) {
            return Some((li, end, new_vars));
        }
    }
    None
}

fn run_dag(
    group: &[(usize, CompiledPattern)],
    lines: &[Vec<char>],
    from: usize,
    vars: &HashMap<String, String>,
) -> Result<(usize, HashMap<String, String>, Option<(usize, usize)>), CheckFailure> {
    // every pattern matches somewhere >= from, in any order; the cursor
    // advances to the LAST match (FileCheck docs: "the CHECK-DAG
    // directive... the end of the matching sequence becomes the new
    // cursor"). The max-line match's (line, end col) is returned as
    // the previous-match anchor — a CHECK-SAME directly after the
    // group anchors to it (FileCheck's matchSame after a DAG block).
    let mut vars = vars.clone();
    let mut last = from;
    let mut anchor: Option<(usize, usize)> = None;
    // the group's matched ranges — FileCheck's DAG non-overlap rule
    let mut consumed: Vec<(usize, usize, usize)> = Vec::new();
    let mut remaining: Vec<(usize, CompiledPattern)> =
        group.iter().map(|(i, c)| (*i, clone_pat(c))).collect();
    while !remaining.is_empty() {
        let mut progressed = false;
        let mut next = Vec::new();
        for (idx, (di, pat)) in remaining.drain(..).enumerate() {
            let _ = idx;
            if let Some((li, _start, end, new_vars)) =
                find_from_excl(&pat, lines, from, &vars, &consumed)
            {
                vars.extend(new_vars);
                consumed.push((li, _start, end));
                last = last.max(li + 1);
                if anchor.map(|(al, _)| li >= al).unwrap_or(true) {
                    anchor = Some((li, end));
                }
                progressed = true;
            } else {
                next.push((di, pat));
            }
        }
        remaining = next;
        if !progressed {
            let (_di, pat) = &remaining[0];
            return Err(CheckFailure {
                line: pat.line,
                directive: "CHECK-DAG".into(),
                message: format!("pattern {:?} not found from line {}", pat.source, from + 1),
            });
        }
    }
    Ok((last, vars, anchor))
}

fn close_not_window(
    pending: &mut Vec<(usize, CompiledPattern)>,
    lines: &[Vec<char>],
    from: usize,
    to: usize,
    vars: &HashMap<String, String>,
    failures: &mut Vec<CheckFailure>,
    directives: &[Directive],
) {
    for (di, pat) in pending.drain(..) {
        for li in from..to.min(lines.len()) {
            if search_in_line(&pat, &lines[li], vars).is_some() {
                failures.push(CheckFailure {
                    line: directives[di].line,
                    directive: "CHECK-NOT".into(),
                    message: format!(
                        "excluded pattern {:?} FOUND at output line {}",
                        pat.source,
                        li + 1
                    ),
                });
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests (the FileCheck doc examples + the vpux forms)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn run(output: &str, pattern_lines: &[&str]) -> Result<(), Vec<CheckFailure>> {
        let text = pattern_lines
            .iter()
            .map(|l| format!("// {l}"))
            .collect::<Vec<_>>()
            .join("\n");
        let ds = extract_directives(&text);
        check(output, &ds)
    }

    #[test]
    fn basic_check() {
        assert!(run("hello world\n", &["CHECK: hello"]).is_ok());
        assert!(run("hello world\n", &["CHECK: goodbye"]).is_err());
    }

    #[test]
    fn whitespace_flexibility() {
        assert!(run("a   b\n", &["CHECK: a b"]).is_ok());
        assert!(run("a b\n", &["CHECK: a  b"]).is_ok());
        assert!(run("ab\n", &["CHECK: a b"]).is_err());
    }

    #[test]
    fn check_next_and_same() {
        assert!(run("one\ntwo\n", &["CHECK: one", "CHECK-NEXT: two"]).is_ok());
        assert!(run("one\nx\ntwo\n", &["CHECK: one", "CHECK-NEXT: two"]).is_err());
        assert!(run("a b\n", &["CHECK: a", "CHECK-SAME: b"]).is_ok());
        assert!(run("a\nb\n", &["CHECK: a", "CHECK-SAME: b"]).is_err());
    }

    #[test]
    fn variables() {
        assert!(run(
            "%0 = IE.Transpose(%arg0)\nreturn %0\n",
            &[
                "CHECK: [[V:%.+]] = IE.Transpose",
                "CHECK-NEXT: return [[V]]"
            ]
        )
        .is_ok());
        // var reuse with the wrong text fails
        assert!(run(
            "%0 = IE.Transpose(%arg0)\nreturn %1\n",
            &[
                "CHECK: [[V:%.+]] = IE.Transpose",
                "CHECK-NEXT: return [[V]]"
            ]
        )
        .is_err());
    }

    #[test]
    fn regex_blocks_and_classes() {
        assert!(run(
            "%arg0: tensor<1x16xf32>\n",
            &["CHECK: [[A:%[^:]+]]: tensor<"]
        )
        .is_ok());
        assert!(run("abc\n", &["CHECK: {{a[bc]+c}}"]).is_ok());
        assert!(run("abd\n", &["CHECK: {{a[bc]+c}}"]).is_err());
    }

    #[test]
    fn check_not_window() {
        assert!(run(
            "keep\nIE.Multiply\ngone\n",
            &["CHECK: keep", "CHECK-NOT: IE.Multiply"]
        )
        .is_err());
        assert!(run(
            "keep\nother\n",
            &["CHECK: keep", "CHECK-NOT: IE.Multiply", "CHECK: other"]
        )
        .is_ok());
        // NOT between two positives only
        assert!(run(
            "first\nIE.Multiply\nsecond\n",
            &["CHECK: first", "CHECK-NOT: IE.Multiply", "CHECK: second"]
        )
        .is_err());
        // NOT after the last positive extends to EOF
        assert!(run(
            "first\nsecond\nIE.Multiply\n",
            &["CHECK: first", "CHECK: second", "CHECK-NOT: IE.Multiply"]
        )
        .is_err());
    }

    #[test]
    fn check_count() {
        assert!(run("x\nx\nx\n", &["CHECK-COUNT-3: x"]).is_ok());
        assert!(run("x\nx\n", &["CHECK-COUNT-3: x"]).is_err());
    }

    #[test]
    fn check_dag_any_order() {
        assert!(run("b\na\nc\n", &["CHECK-DAG: a", "CHECK-DAG: b", "CHECK: c"]).is_ok());
        assert!(run("a\nb\nc\n", &["CHECK-DAG: b", "CHECK-DAG: a", "CHECK: c"]).is_ok());
        assert!(run("a\nz\nc\n", &["CHECK-DAG: b", "CHECK-DAG: a", "CHECK: c"]).is_err());
    }

    #[test]
    fn check_dag_no_overlap() {
        // FileCheck's DAG groups: matches may not overlap — two
        // identical patterns bind DISTINCT occurrences (the
        // convert-groupconv-to-conv family's per-axis FQ bound consts)
        assert!(run(
            "%1 = const\n%2 = const\n%3 = FQ(%2)\n",
            &[
                "CHECK-DAG: [[A:%.+]] = const",
                "CHECK-DAG: [[B:%.+]] = const",
                "CHECK: FQ([[B]])"
            ]
        )
        .is_ok());
        // the SECOND capture must be the distinct second const, not a
        // re-bind of the first
        assert!(run(
            "%1 = const\n%2 = const\n%3 = FQ(%1)\n",
            &[
                "CHECK-DAG: [[A:%.+]] = const",
                "CHECK-DAG: [[B:%.+]] = const",
                "CHECK: FQ([[B]])"
            ]
        )
        .is_err());
        // non-overlapping matches on ONE line stay legal
        assert!(run("a b a b\n", &["CHECK-DAG: a", "CHECK-DAG: a"]).is_ok());
    }

    #[test]
    fn literal_modifier() {
        // {{}} would be a regex block without {LITERAL}
        assert!(run("a{{b}}c\n", &["CHECK{LITERAL}: a{{b}}c"]).is_ok());
        assert!(run("abc\n", &["CHECK{LITERAL}: a{{b}}c"]).is_err());
    }

    #[test]
    fn label_resets_cursor() {
        assert!(run(
            "@f1\nfoo\n@f2\nfoo\n",
            &[
                "CHECK-LABEL: @f1",
                "CHECK: foo",
                "CHECK-LABEL: @f2",
                "CHECK: foo"
            ]
        )
        .is_ok());
        // the second foo search starts after @f2 — a missing one fails
        assert!(run("@f1\nfoo\n@f2\nbar\n", &["CHECK-LABEL: @f2", "CHECK: foo"]).is_err());
    }

    #[test]
    fn prefix_match_allows_trailing_text() {
        // FileCheck patterns match a PREFIX of the line
        assert!(run(
            "%x = IE.Add(%a, %b) {extra} : t\n",
            &["CHECK: IE.Add(%a, %b)"]
        )
        .is_ok());
    }
}
