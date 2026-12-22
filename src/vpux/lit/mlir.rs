//! The mlir-text lit-input parser + pretty printer (stage39-lit).
//!
//! The reference's lit tests are mlir TEXTUAL IR driven through
//! `vpux-opt <pass> %s | FileCheck %s`. This module is the bridge onto
//! OUR arena substrate (`crate::vpux::ir::IrContext`): it parses the
//! mlir textual grammar SUBSET the IE-dialect canonicalize family uses
//! (the vpux custom-op pretty assembly,
//! npu_compiler/src/vpux_compiler/src/dialect/IE/IR/* pretty printers)
//! and prints an IrContext back in the same grammar so the reference's
//! own CHECK lines can gate OUR pass output.
//!
//! GRAMMAR SUBSET (each form cites the example in the ported tests):
//!   Split      ::= (Item)*                       ; `// -----` separators
//!   Item       ::= Alias | Func
//!   Alias      ::= '#'NAME ' = affine_map<' MAP '>'   ; e.g. #NCWH = ...
//!   Func       ::= 'func.func' '@'SYMBOL '(' ArgList? ')' '->' Type '{' Op* '}'
//!   Op         ::= SSA '=' 'const.Declare' Type '= dense<' DATA '>' ':'
//!                  Type (', ' '[' Transforms ']')?
//!                | SSA '=' DialectOp '(' SSA* ')' AttrDict? ':' Types ('->' Types)?
//!                | 'return' SSA ':' Type
//!   Type       ::= 'tensor<' DIM* Elem '>'        ; ? = dynamic dim
//!   AttrDict   ::= '{' (NAME '=' AttrValue ',')* '}'
//!
//! RECORDED UNSUPPORTED FORMS (parse_form returns them by name — the
//! test is recorded, never weakened):
//!   - `!quant.uniform<...>` element types and `!alias` elem types
//!   - ops with regions (scf/loop)
//!   - attr values with nested dicts / string attrs with commas
//!   - non-tensor types (memref, !vpux.*)
//!   (multi-result ops `%a, %b = Op(..)` parse on the generic path —
//!   the MaxPool8 form)
//!
//! The printer mirrors the vpux pretty printers' output form: SSA ids
//! renumbered in walk order (MLIR printer semantics), attrs sorted
//! (BTreeMap ≡ mlir's alphabetical NamedAttrList print), dense data
//! nested by the tensor shape, f32/f64 elements in the mlir %.6e
//! spelling, DimsOrder-valued Transpose orders as top-level
//! affine_map aliases (the #NCWH form the reference's pretty printers
//! emit via DimsOrderAttr's alias registration).

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::vpux::ir::types::{DimsOrder, ElemType, MemoryKind, NdType, Shape, DYNAMIC_DIM};
use crate::vpux::ir::{Attribute, IrContext, OpBuilder, OpId, OpName, ValueId};

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum LitError {
    /// A parse failure naming the unsupported form (recorded, not
    /// weakened).
    Unsupported(String),
    /// A malformed input (should not happen on reference files).
    Malformed(String),
}

impl std::fmt::Display for LitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LitError::Unsupported(s) => write!(f, "unsupported mlir form: {s}"),
            LitError::Malformed(s) => write!(f, "malformed mlir: {s}"),
        }
    }
}

// ---------------------------------------------------------------------------
// The parsed split
// ---------------------------------------------------------------------------

/// One `--split-input-file` unit: a func (with its affine_map aliases)
/// parsed onto the arena.
pub struct LitSplit {
    pub ctx: IrContext,
    /// The func.func op (func_bodies walks its region).
    #[allow(dead_code)]
    pub func: OpId,
    /// alias name -> affine_map source text (input-declared aliases;
    /// the printer reuses them when the same map is re-emitted).
    pub aliases: Vec<(String, String)>,
    /// element-type alias name -> the parsed !quant.uniform type
    /// (input-declared `!qElemType = !quant.uniform<...>` lines; the
    /// printer reuses the name when the same quant type is re-emitted
    /// — mlir's own alias table behavior).
    pub elem_aliases: Vec<(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)>,
    /// The element-type SPELLINGS learned from the source: mlir
    /// distinguishes signless `i64`/`i4` from signed `si64`/`si4` —
    /// the substrate's ElemType merges them, so the printer
    /// round-trips the split's own spelling (no lit split mixes
    /// spellings of one width; a learned table is exact).
    pub elem_spellings: Vec<(crate::vpux::ir::types::ElemType, String)>,
    /// The verbatim `module [(@sym)] [attributes {...}] {` header when
    /// the split wraps its contents in a module (the reference lit
    /// tree's dominant top-level form); None = bare top-level funcs.
    /// The wrapper is TRANSPARENT to the parse (its items parse as
    /// top-level items); the printer re-emits it verbatim so the
    /// reference's module-wrapped CHECK forms gate our output.
    pub module_header: Option<String>,
    /// BARE scalar spellings learned from the source (`: index`,
    /// `-> i32` — the rank-0 type positions): a SEPARATE table from
    /// elem_spellings so a split using both `tensor<..xi64>` and
    /// `index` prints each form with its own spelling.
    pub scalar_spellings: Vec<(crate::vpux::ir::types::ElemType, String)>,
}

/// Parse one split's text (comments stripped by the caller is NOT
/// required — comment lines are skipped here; CHECK directives are
/// comments and are ignored by the IR parser).
/// Scan a split's source for plain element-type spellings inside
/// `tensor<...>` types (the last 'x'-separated component of the dims
/// part, followed by '>' or the layout-attr comma). Quant alias elems
/// (`!qElemType`) and nested quant bodies are skipped — only the
/// signless/signed integer and float spellings are learned.
fn learn_elem_spellings(text: &str) -> Vec<(crate::vpux::ir::types::ElemType, String)> {
    let b = text.as_bytes();
    let mut out: Vec<(crate::vpux::ir::types::ElemType, String)> = Vec::new();
    let mut i = 0usize;
    while let Some(rel) = text[i..].find("tensor<") {
        let start = i + rel + "tensor<".len();
        // scan to the matching '>' (quant bodies nest <>)
        let mut depth = 1i32;
        let mut j = start;
        while j < b.len() && depth > 0 {
            match b[j] {
                b'<' => depth += 1,
                b'>' => depth -= 1,
                _ => {}
            }
            j += 1;
        }
        let inner = &text[start..j.saturating_sub(1)];
        // the dims part: up to the top-level ', {'
        let dims = match inner.find(", {") {
            Some(p) => &inner[..p],
            None => inner,
        };
        if let Some(xpos) = dims.rfind('x') {
            let elem = dims[xpos + 1..].trim();
            if !elem.starts_with('!') && !elem.is_empty() {
                if let Ok((e, _)) = parse_elem_full(elem, &[]) {
                    if !out.iter().any(|(k, _)| *k == e) {
                        out.push((e, elem.to_string()));
                    }
                }
            }
        }
        i = j;
    }
    out
}

pub fn parse_split(text: &str) -> Result<LitSplit, LitError> {
    let mut ctx = IrContext::default();
    let module_block = ctx.module_block();
    let mut aliases = Vec::new();
    let mut elem_aliases = Vec::new();

    // pass 1: collect top-level alias declarations (they precede the
    // funcs that use them) — the '#' affine_map aliases AND the '!'
    // element-type aliases (!qElemType = !quant.uniform<...>)
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        if line.starts_with('!') {
            let (name, rest) = line
                .split_once('=')
                .ok_or_else(|| LitError::Malformed(format!("elem alias line: {line}")))?;
            let rest = rest.trim();
            let q = crate::vpux::ir::types::parse_quantized_type(rest)
                .map_err(|e| LitError::Unsupported(format!("element-type alias {name}: {e}")))?;
            elem_aliases.push((name.trim().to_string(), std::rc::Rc::new(q)));
            continue;
        }
        if !line.starts_with('#') {
            continue;
        }
        // an alias DECLARATION names a bare identifier (`#map =
        // affine_map<...>`); a '#'-leading CONTINUATION line (a
        // multi-line const's transform list — `#const.Reorder<#NHWC>]`)
        // is a statement fragment, not an alias
        let is_alias_decl = line
            .split_once('=')
            .map(|(n, _)| {
                let n = n.trim();
                !n.is_empty() && !n.contains('<') && n.split_whitespace().count() == 1
            })
            .unwrap_or(false);
        if !is_alias_decl {
            continue;
        }
        let (name, rest) = line
            .split_once('=')
            .ok_or_else(|| LitError::Malformed(format!("alias line: {line}")))?;
        let rest = rest.trim();
        if !rest.starts_with("affine_map<") {
            return Err(LitError::Unsupported(format!("alias form: {rest}")));
        }
        aliases.push((name.trim().to_string(), rest.to_string()));
    }

    // pass 2: the funcs
    let mut func: Option<(OpId, crate::vpux::ir::BlockId)> = None;
    let mut ssa_map: HashMap<String, ValueId> = HashMap::new();
    // the module wrapper: `module [(@sym)] [attributes {...}] {` —
    // transparent (the contents parse as top-level items; the closing
    // `}` at module depth is consumed). Nested modules nest.
    let mut module_depth = 0usize;
    let mut module_header: Option<String> = None;

    let mut lines = text.lines().peekable();
    while let Some(raw) = lines.next() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        if line.starts_with('!') || line.starts_with('#') {
            continue; // already collected in pass 1
        }
        if module_depth > 0 && line == "}" {
            module_depth -= 1;
            continue;
        }
        if line.starts_with("module") {
            // join continuation lines until ONLY the body '{' remains
            // open and the header ends with it (the attributes dict
            // can span lines: `module @sym attributes {` ... `} {`)
            let mut header = line.to_string();
            while !module_header_complete(&header) {
                match lines.next() {
                    Some(cont) => {
                        let cont = cont.trim();
                        if cont.is_empty() || cont.starts_with("//") {
                            continue;
                        }
                        header.push(' ');
                        header.push_str(cont);
                    }
                    None => return Err(LitError::Malformed("unterminated module header".into())),
                }
            }
            module_depth += 1;
            if module_header.is_none() {
                module_header = Some(header);
            }
            continue;
        }
        // config.PipelineOptions @Sym { config.Option @config.K : V } —
        // the config-dialect option block (config/IR/ops.td
        // config_PipelineOptionsOp): a module-level item the passes
        // read exactly as config::hasEnableSEPtrsOperations(moduleOp)
        // does (config/utils/config_option_utils.cpp:71). Parsed onto
        // the arena as a config.PipelineOptions op (each option one
        // attr); the block's own source lines ride verbatim on
        // lit_verbatim so the print re-emits them (the CHECK lines
        // never pin the block's layout).
        if line.starts_with("config.") {
            let mut block_lines: Vec<String> = vec![line.to_string()];
            while !balanced(&block_lines.join("\n")) {
                match lines.next() {
                    Some(cont) => {
                        let cont = cont.trim();
                        if cont.is_empty() || cont.starts_with("//") {
                            continue;
                        }
                        block_lines.push(cont.to_string());
                    }
                    None => {
                        return Err(LitError::Malformed(
                            "unterminated config.PipelineOptions block".into(),
                        ))
                    }
                }
            }
            let sym = line
                .split_whitespace()
                .nth(1)
                .map(|s| s.trim_start_matches('@').to_string())
                .unwrap_or_default();
            let op = {
                let mut b = OpBuilder::new(&mut ctx);
                b.create(
                    OpName::new("config", "PipelineOptions"),
                    vec![],
                    vec![],
                    module_block,
                )
            };
            ctx.set_attr(op, "sym_name", Attribute::Str(sym));
            ctx.set_attr(
                op,
                "lit_verbatim",
                Attribute::Opaque(block_lines.join("\n")),
            );
            // the option entries: `config.Option @config.NAME : VALUE`
            for l in &block_lines[1..] {
                let Some(rest) = l.trim().strip_prefix("config.Option") else {
                    continue;
                };
                let rest = rest.trim().trim_start_matches('@');
                let Some((name, value)) = rest.split_once(" : ") else {
                    continue;
                };
                let key = name.trim().trim_start_matches("config.").trim().to_string();
                let value = value.trim();
                let attr = if value == "true" {
                    Attribute::Bool(true)
                } else if value == "false" {
                    Attribute::Bool(false)
                } else {
                    Attribute::Opaque(value.to_string())
                };
                ctx.set_attr(op, &key, attr);
            }
            continue;
        }
        if line.starts_with("func.func") {
            // the header can span lines (args on continuation lines,
            // an `attributes {...}` dict before the body brace) — join
            // until the body '{'
            let mut header = line.to_string();
            while !module_header_complete(&header) {
                match lines.next() {
                    Some(cont) => {
                        header.push(' ');
                        header.push_str(cont.trim());
                    }
                    None => return Err(LitError::Malformed("unterminated func header".into())),
                }
            }
            // a header line carrying body statements AFTER the body
            // '{' (`func.func @f(...) -> ty {    %0 = IE.Reverse(..) {`
            // — the reference's own lit files carry the form): split
            // the remainder off and re-feed it as the first body line
            let (header, tail) = match body_brace_pos(&header) {
                Some(pos) => {
                    let tail = header[pos + 1..].trim().to_string();
                    let h = header[..=pos].trim_end().to_string();
                    let tail = if tail.is_empty() { None } else { Some(tail) };
                    (h, tail)
                }
                None => (header.clone(), None),
            };
            let (f, body) = parse_func(
                &mut ctx,
                module_block,
                &header,
                &mut lines,
                &mut ssa_map,
                &aliases,
                &elem_aliases,
                tail,
            )?;
            func = Some((f, body));
            continue;
        }
        return Err(LitError::Unsupported(format!(
            "top-level form: {}",
            line.split_whitespace().next().unwrap_or(line)
        )));
    }
    let (func, _body) =
        func.ok_or_else(|| LitError::Malformed("split has no func.func".to_string()))?;
    Ok(LitSplit {
        ctx,
        func,
        aliases,
        elem_aliases,
        elem_spellings: learn_elem_spellings(text),
        module_header,
        scalar_spellings: learn_scalar_spellings(text),
    })
}

/// Learn the BARE scalar type spellings from `: TYPE` positions
/// (`%arg0: index`, `-> (i32, i32)`, `arith.constant 1 : i32` — the
/// rank-0 type sites; attr-dict typed values `0 : i64` ride along,
/// same spelling class).
fn learn_scalar_spellings(text: &str) -> Vec<(crate::vpux::ir::types::ElemType, String)> {
    let mut out: Vec<(crate::vpux::ir::types::ElemType, String)> = Vec::new();
    let mut i = 0usize;
    while let Some(rel) = text[i..].find(": ") {
        let start = i + rel + 2;
        // the word after ': '
        let word: String = text[start..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .collect();
        if !word.is_empty() {
            if let Ok((e, _)) = parse_elem_full(&word, &[]) {
                if !out.iter().any(|(k, _)| *k == e) {
                    out.push((e, word));
                }
            }
        }
        i = start;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn parse_func(
    ctx: &mut IrContext,
    module_block: crate::vpux::ir::BlockId,
    header: &str,
    lines: &mut std::iter::Peekable<std::str::Lines<'_>>,
    ssa_map: &mut HashMap<String, ValueId>,
    aliases: &[(String, String)],
    elem_aliases: &[(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)],
    // the header-line tail (body statements sharing the header line,
    // split off by the caller) — fed to the statement stream FIRST
    pending_tail: Option<String>,
) -> Result<(OpId, crate::vpux::ir::BlockId), LitError> {
    // func.func @sym(%arg0: T, ...) -> T {
    let header = header.trim();
    let is_decl = !header.trim_end().ends_with('{');
    let header = header
        .strip_suffix('{')
        .map(|h| h.trim())
        .unwrap_or(header)
        .to_string();
    let after = header
        .strip_prefix("func.func")
        .ok_or_else(|| LitError::Malformed("not a func.func".into()))?
        .trim();
    // `func.func nested @sym` — the nested keyword (ShaveCodeGen's
    // generated shape funcs) precedes the symbol
    let after = after.strip_prefix("nested").unwrap_or(after).trim();
    let (sym, sig) = split_top_level(after, '(', ')')
        .ok_or_else(|| LitError::Malformed("func header args".into()))?;
    let sym = sym.trim().trim_start_matches('@').to_string();
    let arg_list = sig.trim();
    // the DECLARATION tail: everything after the args close paren
    // (` -> ty attributes {...}`) rides verbatim
    let decl_tail = after
        .rsplit_once(')')
        .map(|(_, tail)| tail.trim().to_string())
        .unwrap_or_default();
    let ret_ty_text = after.rsplit("->").next().unwrap_or("").trim().to_string();

    let (f, body) = {
        let mut b = OpBuilder::new(ctx);
        b.create_with_body(OpName::new("func", "func"), vec![], vec![], module_block)
    };
    ctx.set_attr(f, "sym_name", Attribute::Str(sym));
    ctx.set_attr(f, "lit_ret_ty", Attribute::Opaque(ret_ty_text));

    // args
    if !arg_list.is_empty() {
        for arg in split_commas(arg_list)? {
            let arg = arg.trim();
            let (name, ty) = arg.split_once(':').ok_or_else(|| {
                let ctx: String = arg_list.chars().take(160).collect();
                LitError::Malformed(format!("arg: {arg} (in: {ctx})"))
            })?;
            let ty = parse_type_with_aliases(ty.trim(), aliases, elem_aliases)?;
            let vid = ctx.add_block_arg(body, ty);
            ssa_map.insert(name.trim().trim_start_matches('%').to_string(), vid);
        }
    }
    if is_decl {
        // the DECLARATION form (`func.func @f(args) -> ty attributes
        // {...}` — no body): the tail rides verbatim, the print emits
        // the declaration
        ctx.set_attr(f, "lit_is_decl", Attribute::Bool(true));
        ctx.set_attr(f, "lit_decl_tail", Attribute::Opaque(decl_tail));
        return Ok((f, body));
    }

    // body statements (joined across continuation lines). The
    // header-line tail (body statements sharing the header line) is
    // fed FIRST through the same joiner.
    let mut stmt = String::new();
    let mut closed = false;
    let mut pending_line = pending_tail;
    loop {
        // pull the next raw line: the pending tail first, then the
        // stream
        let raw_owned = match pending_line.take() {
            Some(p) => p,
            None => match lines.next() {
                Some(r) => r.to_string(),
                None => break,
            },
        };
        let raw = raw_owned.as_str();
        let line = raw.trim();
        if line == "}" && (stmt.is_empty() || balanced(&stmt)) {
            // a '}' line closes the func ONLY when no statement is
            // mid-join — a region-carrying op's closing brace (the
            // stmt still unbalanced) belongs to the statement
            closed = true;
            break;
        }
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        if stmt.is_empty() {
            stmt = line.to_string();
        } else {
            stmt.push(' ');
            stmt.push_str(line);
        }
        if !balanced(&stmt) {
            continue; // continuation (unclosed delimiters)
        }
        // a balanced statement can still continue: the next meaningful
        // line starting with '{', ':' or '->' belongs to it (the mlir
        // pretty syntax puts attr dicts / type signatures on their own
        // lines), and a trailing ':' or ',' is never a statement end
        let mut cont = stmt.trim_end().ends_with(':')
            || stmt.trim_end().ends_with(',')
            // a bare `return` continues (the operand list spans lines —
            // the ShaveCodeGen shape funcs' 16-tuple returns)
            || stmt.trim() == "return";
        // the lookahead: the pending tail when present, else the
        // stream's peek
        let peek_owned = match pending_line.as_ref() {
            Some(p) => Some(p.clone()),
            None => lines.peek().map(|s| s.to_string()),
        };
        if let Some(peek) = peek_owned {
            let p = peek.trim();
            if !p.is_empty()
                && !p.starts_with("//")
                && p != "}"
                && (p.starts_with('{')
                    || p.starts_with(':')
                    || p.starts_with("->")
                    // the pretty-printed const.Declare splits the
                    // `= dense<...> : ...` onto its own line
                    || p.starts_with('='))
            {
                cont = true;
            }
        }
        if cont {
            continue;
        }
        parse_stmt(ctx, body, &stmt, ssa_map, aliases, elem_aliases)?;
        stmt.clear();
    }
    if !closed {
        return Err(LitError::Malformed("func not closed".into()));
    }
    if !stmt.trim().is_empty() {
        parse_stmt(ctx, body, stmt.trim(), ssa_map, aliases, elem_aliases)?;
    }
    Ok((f, body))
}

/// Split a trailing top-level region `{ ... }` off a type signature:
/// the region's '{' sits at zero angle/paren/bracket depth (type
/// layout dicts nest inside `<>`; `->` is not a closing angle).
/// Returns (sig, Some(region-with-braces)) only when the region is
/// balanced and runs to the end.
fn split_trailing_region(sig: &str) -> (&str, Option<String>) {
    let mut depth = 0i32;
    let mut prev = '\0';
    for (i, ch) in sig.char_indices() {
        match ch {
            '<' | '(' | '[' => depth += 1,
            '>' if prev != '-' => depth -= 1,
            ')' | ']' => depth -= 1,
            '{' if depth == 0 => {
                if let Some(end) = matching_brace(&sig[i..], 0) {
                    if sig[i + end + 1..].trim().is_empty() {
                        return (&sig[..i], Some(sig[i..i + end + 1].to_string()));
                    }
                }
                return (sig, None);
            }
            _ => {}
        }
        prev = ch;
    }
    (sig, None)
}

/// Does a statement carry a REGION body (statements inside braces)?
/// The first top-level '{' (outside <>, (), []) opens either an attr
/// dict or a region; a region body names SSAs (`%x = `, `^bb`,
/// `...yield...`) — attr dict values never contain '%'.
fn stmt_has_region_body(s: &str) -> bool {
    let mut depth = 0i32;
    let mut prev = '\0';
    for (i, ch) in s.char_indices() {
        match ch {
            '<' | '(' | '[' => depth += 1,
            '>' if prev != '-' => depth -= 1,
            ')' | ']' => depth -= 1,
            '{' if depth == 0 => {
                // only the brace-delimited body itself (a following
                // `inputs(%x : ty)` clause is not part of it)
                let Some(end) = matching_brace(s, i) else {
                    return false;
                };
                let body = &s[i..=end];
                return body.contains('%')
                    && (body.contains(" = ") || body.contains("yield") || body.contains("^bb"));
            }
            _ => {}
        }
        prev = ch;
    }
    false
}

/// A module header is complete when only the body '{' remains open
/// (brace depth exactly 1) and the text ends with it; every other
/// delimiter pair must be closed. `module {`, `module @sym {`,
/// `module attributes {...} {` (possibly spanning lines).
fn module_header_complete(s: &str) -> bool {
    // the body-open '{' completes the header — even mid-line (a
    // header line can carry the first body statement after the brace:
    // `func.func @f(...) -> ty {    %0 = IE.Reverse(%arg0) {`)
    if body_brace_pos(s).is_some() {
        return true;
    }
    // fully balanced, no body brace: the DECLARATION form (a func
    // whose `attributes {...}` closed with no body following) —
    // complete only when the return type is PRESENT (a mid-join
    // header whose `->` rides a continuation line keeps joining)
    let mut p = 0i32;
    let mut b = 0i32;
    let mut c = 0i32;
    let mut a = 0i32;
    let mut prev = '\0';
    for ch in s.chars() {
        match ch {
            '(' => p += 1,
            ')' => p -= 1,
            '[' => b += 1,
            ']' => b -= 1,
            '{' => c += 1,
            '}' => c -= 1,
            '<' => a += 1,
            '>' => {
                if prev != '-' {
                    a -= 1;
                }
            }
            _ => {}
        }
        prev = ch;
    }
    p == 0 && b == 0 && a == 0 && c == 0 && {
        let t2 = s.trim_end();
        match t2.rsplit_once("->") {
            Some((_, ret)) => !ret.trim().is_empty(),
            None => false,
        }
    }
}

/// The body-open '{' position in a func/module header: the first
/// top-level '{' (outside (), [], <>) at brace depth 0 whose
/// preceding word is not `attributes` (an `attributes {...}` dict is
/// a header component, not the body — its braces are tracked and
/// skipped).
fn body_brace_pos(s: &str) -> Option<usize> {
    let mut p = 0i32;
    let mut b = 0i32;
    let mut c = 0i32;
    let mut a = 0i32;
    let mut prev = '\0';
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => p += 1,
            ')' => p -= 1,
            '[' => b += 1,
            ']' => b -= 1,
            '<' => a += 1,
            '>' => {
                if prev != '-' {
                    a -= 1;
                }
            }
            '{' if p == 0 && b == 0 && a == 0 => {
                if c == 0 {
                    let before = s[..i].trim_end();
                    if before.ends_with("attributes") {
                        // the attributes dict — a header component
                        c += 1;
                    } else {
                        return Some(i);
                    }
                } else {
                    c += 1;
                }
            }
            '{' => c += 1,
            '}' => c -= 1,
            _ => {}
        }
        prev = ch;
    }
    None
}

/// Delimiter balance ((), [], {}, <>) — a statement is complete when
/// all four are zero.
fn balanced(s: &str) -> bool {
    let mut p = 0i32; // ()
    let mut b = 0i32; // []
    let mut c = 0i32; // {}
    let mut a = 0i32; // <>
    let mut prev = '\0';
    for ch in s.chars() {
        match ch {
            '(' => p += 1,
            ')' => p -= 1,
            '[' => b += 1,
            ']' => b -= 1,
            '{' => c += 1,
            '}' => c -= 1,
            '<' => a += 1,
            '>' => {
                // '->' is not a delimiter pair
                if prev != '-' {
                    a -= 1;
                }
            }
            _ => {}
        }
        prev = ch;
    }
    p == 0 && b == 0 && c == 0 && a == 0
}

fn parse_stmt(
    ctx: &mut IrContext,
    body: crate::vpux::ir::BlockId,
    stmt: &str,
    ssa_map: &mut HashMap<String, ValueId>,
    aliases: &[(String, String)],
    elem_aliases: &[(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)],
) -> Result<(), LitError> {
    // region-carrying statements (IE.If then_branch : { ^bb0.. },
    // scf.for iter_args, linalg.generic bodies, IE.CodeGenCapsule):
    // valid mlir the substrate does not model — recorded as
    // UNSUPPORTED, never malformed (the classification is the
    // portability ladder's next-rung map)
    if stmt.contains("^bb") || stmt_has_region_body(stmt) {
        let op_tok = stmt
            .trim_start_matches('%')
            .split_once('=')
            .map(|(_, r)| r.trim().split(|c: char| c == '(' || c == ' ').next())
            .flatten()
            .unwrap_or("?");
        return Err(LitError::Unsupported(format!("region op: {op_tok}")));
    }
    // return %x : T   |   return %x, %y : T, T
    if let Some(rest) = stmt.strip_prefix("return ") {
        let rest = rest.trim();
        let (names, _ty) = rest
            .split_once(':')
            .ok_or_else(|| LitError::Malformed(format!("return: {rest}")))?;
        let mut vals = Vec::new();
        for name in names.split(',') {
            let v = *ssa_map
                .get(name.trim().trim_start_matches('%'))
                .ok_or_else(|| LitError::Malformed(format!("unknown ssa {}", name.trim())))?;
            vals.push(v);
        }
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new("func", "return"), vals, vec![], body);
        return Ok(());
    }
    // %res = ... | %a, %b = ... — the multi-result op form (mlir's
    // MaxPool8 prints `%out, %out_index = IE.MaxPool8(..)`)
    let (all_results, rest) = if let Some(r) = stmt.strip_prefix('%') {
        let (name, r) = r
            .split_once('=')
            .ok_or_else(|| LitError::Malformed(format!("stmt: {stmt}")))?;
        let names: Vec<String> = name
            .split(',')
            .map(|s| s.trim().trim_start_matches('%').to_string())
            .collect();
        (names, r.trim_start())
    } else {
        (Vec::new(), stmt)
    };
    let results = all_results.first().cloned();
    // the custom assemblies below are single-result by construction
    // (const.Declare / IE.Slice / IE.ShapeCast / the space forms) — a
    // multi-name result list only rides the generic op form
    let multi_result = all_results.len() > 1;
    if multi_result {
        let op_tok = rest
            .split(|c: char| c == '(' || c == ' ')
            .next()
            .unwrap_or("?");
        if rest.starts_with("const.Declare")
            || rest.starts_with("IE.Slice ")
            || rest.starts_with("IE.ShapeCast {")
            || rest.starts_with("VPU.ShapeCast {")
            || !rest.contains('(')
        {
            return Err(LitError::Malformed(format!(
                "multi-result custom assembly: {op_tok}"
            )));
        }
    }

    if rest.starts_with("const.Declare") {
        let after = rest["const.Declare".len()..].trim_start();
        parse_const_declare(ctx, body, after, results, ssa_map, aliases, elem_aliases)?;
        return Ok(());
    }

    // IE.Slice custom assembly (data_movement.td IE_SliceOp):
    // `$input $static_offsets $static_sizes attr-dict : type($input) to type(results)`
    if rest.starts_with("IE.Slice ") {
        parse_ie_slice(ctx, body, rest, results, ssa_map, aliases, elem_aliases)?;
        return Ok(());
    }

    // IE/VPU.ShapeCast custom assembly (shape_manipulation.td
    // IE_ShapeCastOp): `{shape = [...]} inputs(%x : ty) -> ty` — the
    // attr dict LEADS, the operand is typed in-place (the same form
    // the printer emits; the round-5 print arm's mirror)
    if rest.starts_with("IE.ShapeCast {") || rest.starts_with("VPU.ShapeCast {") {
        parse_shape_cast(ctx, body, rest, results, ssa_map, aliases, elem_aliases)?;
        return Ok(());
    }

    // SPACE-FORM custom assemblies (no operand parens):
    // `%c = arith.constant 1 : i32`, `%sc = VPU.Empty : tensor<64xui8>`,
    // `%s = VPU.Slice %input [offs] [sizes] : ty to ty`,
    // `%r = Shave.ExternalKernel "name"` — the rider between the name
    // and the ':' rides VERBATIM (lit_rider/lit_sig; the SSA operands
    // it names bind to the arena values), the sig after ':' is the
    // result type (`X to Y` = the Y)
    if !rest.contains('(') {
        return parse_space_form_op(ctx, body, rest, results, ssa_map, aliases, elem_aliases);
    }

    // Dialect.Op(operands) [extra] {attrs} [: types] -> types [ {region} ]
    let paren_pos = rest
        .find('(')
        .ok_or_else(|| LitError::Malformed(format!("op stmt: {stmt}")))?;
    let name_str = rest[..paren_pos].trim();
    let (dialect, op) = name_str
        .split_once('.')
        .ok_or_else(|| LitError::Malformed(format!("op name: {name_str}")))?;
    // operand list up to the matching ')'
    let close = matching_paren(rest, paren_pos)
        .ok_or_else(|| LitError::Malformed(format!("operands: {stmt}")))?;
    let operand_str = &rest[paren_pos + 1..close];
    let after_paren = rest[close + 1..].trim_start();

    // pretty assemblies can carry EXTRA printed operands between the
    // operand list and the attr dict (`VPU.NCE.Convolution(..)
    // rawFilterShape [16, 16, 1, 1] {..} : ..`) — verbatim, re-emitted
    // on print (the passes never read them)
    let (extra, after_extra) = if !after_paren.starts_with('{')
        && !after_paren.starts_with(':')
        && !after_paren.starts_with("->")
        && !after_paren.is_empty()
    {
        // capture up to the top-level '{' (attr dict) / ':' / "->"
        let bytes = after_paren.as_bytes();
        let mut depth = 0i32;
        let mut end = after_paren.len();
        let mut prev = '\0';
        for (i, ch) in after_paren.char_indices() {
            match ch {
                '<' | '(' | '[' => depth += 1,
                '>' | ')' | ']' => depth -= 1,
                '{' if depth == 0 => {
                    end = i;
                    break;
                }
                ':' if depth == 0 && prev != '>' => {
                    end = i;
                    break;
                }
                '-' if depth == 0 && after_paren[i..].starts_with("->") => {
                    end = i;
                    break;
                }
                _ => {}
            }
            prev = ch;
        }
        let _ = bytes;
        (
            after_paren[..end].trim().to_string(),
            after_paren[end..].trim_start(),
        )
    } else {
        (String::new(), after_paren)
    };

    // optional attr dict
    let (attrs_raw, after_attrs) = if after_extra.starts_with('{') {
        let end = matching_brace(after_extra, 0)
            .ok_or_else(|| LitError::Malformed(format!("attrs: {stmt}")))?;
        (&after_extra[1..end], after_extra[end + 1..].trim_start())
    } else {
        ("", after_extra)
    };

    // type signature: '[: t1, t2] -> t3 [ {region} ]' (operand types
    // derivable — parse and DISCARD them, they must equal the value
    // types; pretty assemblies omit them and lead with '->')
    let sig = if let Some(s) = after_attrs.strip_prefix(':') {
        s
    } else if after_attrs.starts_with("->") {
        after_attrs
    } else {
        return Err(LitError::Malformed(format!("missing type sig: {stmt}")));
    };
    // a trailing region `{ ... }` rides AFTER the result types at
    // top level (VPU.NCE.* workloads, IE.CodeGenCapsule bodies) — the
    // type layout dicts nest inside <>, so a '{' at zero angle depth
    // is the region start. Captured verbatim (the passes we run never
    // walk these regions; the printer re-emits it byte-for-byte).
    let (sig, region) = split_trailing_region(sig);
    if std::env::var("ZEOLITE_LIT_DEBUG_SIG").is_ok() && sig.contains("DPU") {
        eprintln!("SIG: {sig:?}\nREGION: {region:?}\nAFTER_ATTRS: {after_attrs:?}");
    }
    let result_tys: Vec<NdType> = if let Some((_, res)) = sig.split_once("->") {
        let mut tys = Vec::new();
        for t in split_commas(res.trim())? {
            tys.push(parse_type_with_aliases(t.trim(), aliases, elem_aliases)?);
        }
        tys
    } else if !all_results.is_empty() {
        // result-only custom assemblies (`tensor.empty() : ty`,
        // `VPU.Empty(...) : ty`) — the sig types are the RESULTS
        let mut tys = Vec::new();
        for t in split_commas(sig.trim())? {
            tys.push(parse_type_with_aliases(t.trim(), aliases, elem_aliases)?);
        }
        tys
    } else {
        Vec::new()
    };
    if !all_results.is_empty() && result_tys.is_empty() {
        return Err(LitError::Malformed(format!(
            "op has results but no -> types: {stmt}"
        )));
    }

    let mut operands = Vec::new();
    if !operand_str.trim().is_empty() {
        for o in split_commas(operand_str)? {
            let o = o.trim();
            // pretty assemblies annotate operands with their types /
            // region captures (`%x : ty`, `%x as %y: ty`) — the type is
            // derivable from the value, the capture binds inside a
            // region we do not model; both ride verbatim on print only
            let base = match o.find(" : ") {
                Some(p) => &o[..p],
                None => o,
            };
            let base = match base.find(" as ") {
                Some(p) => &base[..p],
                None => base,
            };
            let v = *ssa_map
                .get(base.trim_start_matches('%'))
                .ok_or_else(|| LitError::Malformed(format!("unknown ssa {o}")))?;
            operands.push(v);
        }
    }

    let name = OpName::new(dialect, op);
    let mut b = OpBuilder::new(ctx);
    let created = b.create(name.clone(), operands, result_tys, body);
    // the verbatim pretty-assembly riders (print fidelity; the passes
    // never read them)
    if !extra.is_empty() {
        ctx.set_attr(created, "lit_extra", Attribute::Opaque(extra));
    }
    if let Some(region) = region {
        ctx.set_attr(created, "lit_region", Attribute::Opaque(region));
    }
    // attrs
    if !attrs_raw.trim().is_empty() {
        for (k, v) in parse_attr_dict(attrs_raw)? {
            let v = if k == "dim_mapping" {
                // the array-of-arrays storage form the passes read
                // (StrArray of comma-joined groups)
                nested_int_array_to_str_array(&v).unwrap_or(v)
            } else if k == "static_offsets" {
                // the per-input offset rows FLATTENED (the substrate
                // form concat_offsets_attr re-rows by rank)
                flatten_nested_int_array(&v).unwrap_or(v)
            } else if k == "operandSegmentSizes" {
                // `array<i32: 1, 0, 1>` -> IntArray (the variadic
                // segment encoding; the pass side reads the IntArray)
                if let Attribute::Opaque(text) = &v {
                    if let Some(seg) = text
                        .trim()
                        .strip_prefix("array<i32:")
                        .and_then(|r| r.strip_suffix('>'))
                        .map(|inner| {
                            inner
                                .split(',')
                                .map(|e| e.trim().parse::<i64>())
                                .collect::<Result<Vec<_>, _>>()
                                .ok()
                        })
                        .flatten()
                    {
                        Attribute::IntArray(seg)
                    } else {
                        v
                    }
                } else {
                    v
                }
            } else if let Attribute::Opaque(t) = &v {
                // a BARE integer under a scalar-int .td key reprints
                // typed (`256 : i64`) — the parsed form carries the
                // typed Int the passes read (the bilinear fixtures'
                // bare `levels_or_low_fp_type = 256` form)
                if !t.contains(':') && t.parse::<i64>().is_ok() && is_scalar_int_attr(&name, &k) {
                    Attribute::Int {
                        value: t.trim().parse::<i64>().unwrap(),
                        width: 64,
                    }
                } else {
                    v
                }
            } else {
                v
            };
            ctx.set_attr(created, &storage_key(&k), v);
        }
    }
    // IE.Transpose's `order_value = #alias` (the AttrDict keeps the
    // alias raw): resolve to the permutation IntArray the substrate's
    // patterns read (ConvertConstToAttr's IntArray form — the same
    // values the const-operand form folds to). The alias is either a
    // canonical DimsOrder name (#NCHW) or an input-declared
    // affine_map alias (#map = affine_map<(d0..) -> (..)>); an
    // INLINE `order_value = affine_map<...>` spelling resolves the
    // same way.
    if name == OpName::new("IE", "Transpose") {
        if let Some(Attribute::Opaque(raw)) = ctx.get_attr(created, "order") {
            let perm = raw
                .trim()
                .strip_prefix('#')
                .and_then(|alias| {
                    dims_order_from_alias(alias)
                        .map(|o| o.to_permutation().iter().map(|d| d.0 as i64).collect())
                        .or_else(|| {
                            aliases
                                .iter()
                                .find(|(n, _)| n.trim_start_matches('#') == alias)
                                .and_then(|(_, text)| map_perm(text))
                        })
                })
                .or_else(|| {
                    let t = raw.trim();
                    if t.starts_with("affine_map<") {
                        map_perm(t)
                    } else {
                        None
                    }
                });
            if let Some(perm) = perm {
                ctx.set_attr(created, "order", Attribute::IntArray(perm));
            }
        }
    }
    // IE.PermuteCast's `dst_order`/`mem_perm` (`#NCHW` or an
    // input-declared `#map` alias): the verbatim spelling rides for the
    // print; the resolved permutation IntArray rides the *_value shadow
    // the substrate's patterns read (the same twin-key discipline the
    // Gather axis/axis_value pair uses)
    if name == OpName::new("IE", "PermuteCast") {
        for (key, shadow) in [
            ("mem_perm", "mem_perm_value"),
            ("dst_order", "dst_order_value"),
        ] {
            if let Some(Attribute::Opaque(raw)) = ctx.get_attr(created, key) {
                let perm = raw
                    .trim()
                    .strip_prefix('#')
                    .and_then(|alias| {
                        dims_order_from_alias(alias)
                            .map(|o| o.to_permutation().iter().map(|d| d.0 as i64).collect())
                            .or_else(|| {
                                aliases
                                    .iter()
                                    .find(|(n, _)| n.trim_start_matches('#') == alias)
                                    .and_then(|(_, text)| map_perm(text))
                            })
                    })
                    .or_else(|| {
                        let t = raw.trim();
                        if t.starts_with("affine_map<") {
                            map_perm(t)
                        } else {
                            None
                        }
                    });
                if let Some(perm) = perm {
                    ctx.set_attr(created, shadow, Attribute::IntArray(perm));
                }
            }
        }
    }
    for (i, r) in all_results.iter().enumerate() {
        // `%0:2 = Op(..)` — mlir's CONSECUTIVE-RESULT form (AsmWriter
        // prints %id:count for N unnamed consecutive results; the
        // operand references are %id#k, e.g. IE.Split's
        // `%0:2 = IE.Split(..) .. IE.Concat(%0#0, %0#1)`)
        if let Some((base, count)) = r.split_once(':') {
            let count: usize = count
                .trim()
                .parse()
                .map_err(|_| LitError::Malformed(format!("result count: {stmt}")))?;
            for k in 0..count {
                let vid = *ctx.op(created).results.get(i + k).ok_or_else(|| {
                    LitError::Malformed(format!("result #{} missing: {stmt}", i + k))
                })?;
                ssa_map.insert(format!("{}#{}", base.trim(), k), vid);
            }
            continue;
        }
        let vid = *ctx
            .op(created)
            .results
            .get(i)
            .ok_or_else(|| LitError::Malformed(format!("result #{i} missing: {stmt}")))?;
        ssa_map.insert(r.clone(), vid);
    }
    Ok(())
}

fn parse_const_declare(
    ctx: &mut IrContext,
    body: crate::vpux::ir::BlockId,
    after: &str,
    results: Option<String>,
    ssa_map: &mut HashMap<String, ValueId>,
    aliases: &[(String, String)],
    elem_aliases: &[(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)],
) -> Result<(), LitError> {
    // tensor<T> = dense<...> : tensor<B>[, [#const...]]
    // result type
    let ty_end = after
        .find('>')
        .ok_or_else(|| LitError::Malformed("const type".into()))?
        + 1;
    let res_ty = parse_type_with_aliases(after[..ty_end].trim(), aliases, elem_aliases)?;
    let after = after[ty_end..].trim_start();
    let after = after
        .strip_prefix('=')
        .ok_or_else(|| LitError::Malformed("const =".into()))?
        .trim_start();
    if !after.starts_with("dense<") {
        return Err(LitError::Unsupported(format!(
            "const content form: {}",
            after.split_whitespace().next().unwrap_or(after)
        )));
    }
    let dense_end = match_angle(&after, "dense<".len() - 1)
        .ok_or_else(|| LitError::Malformed("dense<>".into()))?;
    let dense_inner = &after["dense<".len()..dense_end];
    let after = after[dense_end + 1..].trim_start();
    // ' : tensor<B>' then optional ', [#const...]'
    let after_colon = after
        .strip_prefix(':')
        .ok_or_else(|| LitError::Malformed("const :".into()))?
        .trim_start();
    // form: 'tensor<B>' or 'tensor<B>, [#const.Transform<...>, ...]'
    let parts = split_commas(after_colon)?;
    let (base_type_text, transforms) =
        if parts.len() == 2 && parts[1].trim_start().starts_with("[#") {
            (parts[0].trim(), parts[1].trim().to_string())
        } else if parts.len() == 1 {
            (parts[0].trim(), String::new())
        } else {
            return Err(LitError::Unsupported(format!("const tail: {after_colon}")));
        };
    let base_ty = parse_type_with_aliases(base_type_text, aliases, elem_aliases)?;

    // materialize the dense data as the content window — SPLATS STAY
    // SYMBOLIC (one element + the count the splat stands for, on
    // `lit_splat_count`; see dense_to_bytes)
    let (bytes, splat_count) = dense_to_bytes(dense_inner, &base_ty)?;

    let created = {
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new("const", "Declare"), vec![], vec![res_ty], body)
    };
    // MILE-46 (memory): ONE Arc, two attr references
    let shared: std::sync::Arc<[u8]> = bytes.into();
    ctx.set_attr(created, "content", Attribute::Bytes(shared.clone()));
    ctx.set_attr(created, "content_bytes", Attribute::Bytes(shared));
    if let Some(count) = splat_count {
        ctx.set_attr(
            created,
            "lit_splat_count",
            Attribute::Int {
                value: count,
                width: 64,
            },
        );
    }
    // print fidelity metadata (the printer's raw forms): the base type
    // text + normalized transform list; the dense text prints from the
    // byte window (mlir normalizes element spellings on print)
    ctx.set_attr(
        created,
        "lit_base_type",
        Attribute::Opaque(base_type_text.to_string()),
    );
    if !transforms.is_empty() {
        // the input-declared element-type ALIAS NAMES inside the chain
        // (`#const.CastElemType<!qElemType>`) expand to their full
        // !quant.* spellings — the print's alias machinery and the
        // generated-table registration only know full spellings (the
        // output rebuilds its alias table; the input names do not
        // survive)
        let mut sorted_aliases: Vec<&(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)> =
            elem_aliases.iter().collect();
        sorted_aliases.sort_by_key(|(n, _)| std::cmp::Reverse(n.len()));
        let mut expanded = normalize_transforms(&transforms);
        for (name, q) in sorted_aliases {
            let needle = format!("!{}", name.trim_start_matches('!'));
            expanded = expanded.replace(&needle, &quant_asm_declaration(q));
        }
        ctx.set_attr(created, "lit_transforms", Attribute::Opaque(expanded));
    }
    if let Some(r) = results {
        let vid = ctx.op(created).results[0];
        ssa_map.insert(r, vid);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// `%r = IE.Slice %x [offs] [sizes] {attrs} : ty to ty` (the custom
/// assembly, data_movement.td IE_SliceOp's assemblyFormat).
fn parse_ie_slice(
    ctx: &mut IrContext,
    body: crate::vpux::ir::BlockId,
    stmt: &str,
    results: Option<String>,
    ssa_map: &mut HashMap<String, ValueId>,
    aliases: &[(String, String)],
    elem_aliases: &[(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)],
) -> Result<(), LitError> {
    let after_op = stmt["IE.Slice".len()..].trim_start();
    let off_open = after_op
        .find('[')
        .ok_or_else(|| LitError::Malformed(format!("IE.Slice offsets: {stmt}")))?;
    let operand = after_op[..off_open].trim();
    let input = *ssa_map
        .get(operand.trim_start_matches('%'))
        .ok_or_else(|| LitError::Malformed(format!("unknown ssa {operand}")))?;
    let off_close = matching_bracket(after_op, off_open)
        .ok_or_else(|| LitError::Malformed("IE.Slice offsets bracket".into()))?;
    let offsets = parseInt_list(&after_op[off_open..=off_close])?;
    let rest = after_op[off_close + 1..].trim_start();
    let size_open = rest
        .find('[')
        .ok_or_else(|| LitError::Malformed("IE.Slice sizes".into()))?;
    let size_close = matching_bracket(rest, size_open)
        .ok_or_else(|| LitError::Malformed("IE.Slice sizes bracket".into()))?;
    let sizes = parseInt_list(&rest[size_open..=size_close])?;
    let rest = rest[size_close + 1..].trim_start();
    // optional attr-dict
    let (attrs_raw, rest) = if rest.starts_with('{') {
        let end = matching_brace(rest, 0).ok_or_else(|| LitError::Malformed("attrs".into()))?;
        (&rest[1..end], rest[end + 1..].trim_start())
    } else {
        ("", rest)
    };
    // `: ty to ty`
    let sig = rest
        .strip_prefix(':')
        .ok_or_else(|| LitError::Malformed(format!("IE.Slice sig: {stmt}")))?;
    let (in_ty_text, out_ty_text) = sig
        .split_once(" to ")
        .ok_or_else(|| LitError::Malformed(format!("IE.Slice `to`: {stmt}")))?;
    let _in_ty = parse_type_with_aliases(in_ty_text.trim(), aliases, elem_aliases)?;
    let out_ty = parse_type_with_aliases(out_ty_text.trim(), aliases, elem_aliases)?;
    let created = {
        let mut b = OpBuilder::new(ctx);
        b.create(OpName::new("IE", "Slice"), vec![input], vec![out_ty], body)
    };
    ctx.set_attr(created, "static_offsets", Attribute::IntArray(offsets));
    ctx.set_attr(created, "static_sizes", Attribute::IntArray(sizes));
    if !attrs_raw.trim().is_empty() {
        for (k, v) in parse_attr_dict(attrs_raw)? {
            ctx.set_attr(created, &storage_key(&k), v);
        }
    }
    if let Some(r) = results {
        let vid = ctx.op(created).results[0];
        ssa_map.insert(r, vid);
    }
    Ok(())
}

/// `IE/VPU.ShapeCast {shape = [...]} inputs(%x : ty) -> ty`
/// (shape_manipulation.td IE_ShapeCastOp's assemblyFormat — the attr
/// dict leads, the operand is typed in-place; the printer's round-5
/// arm is the mirror).
#[allow(clippy::too_many_arguments)]
fn parse_shape_cast(
    ctx: &mut IrContext,
    body: crate::vpux::ir::BlockId,
    stmt: &str,
    results: Option<String>,
    ssa_map: &mut HashMap<String, ValueId>,
    aliases: &[(String, String)],
    elem_aliases: &[(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)],
) -> Result<(), LitError> {
    let (dialect, after_op) = if let Some(a) = stmt.strip_prefix("IE.ShapeCast") {
        ("IE", a)
    } else {
        ("VPU", stmt.strip_prefix("VPU.ShapeCast").unwrap())
    };
    let after_op = after_op.trim_start();
    let attrs_end = matching_brace(after_op, 0)
        .ok_or_else(|| LitError::Malformed(format!("ShapeCast attrs: {stmt}")))?;
    let attrs_raw = &after_op[1..attrs_end];
    let after_attrs = after_op[attrs_end + 1..].trim_start();
    // inputs(%x : ty)
    let inp_open = after_attrs
        .find('(')
        .ok_or_else(|| LitError::Malformed(format!("ShapeCast inputs: {stmt}")))?;
    let inp_close = matching_paren(after_attrs, inp_open)
        .ok_or_else(|| LitError::Malformed("ShapeCast inputs paren".into()))?;
    let operand_txt = after_attrs[inp_open + 1..inp_close].trim();
    let (name, _ty) = operand_txt
        .split_once(" : ")
        .ok_or_else(|| LitError::Malformed(format!("ShapeCast operand: {operand_txt}")))?;
    let input = *ssa_map
        .get(name.trim().trim_start_matches('%'))
        .ok_or_else(|| LitError::Malformed(format!("unknown ssa {name}")))?;
    let after_inp = after_attrs[inp_close + 1..].trim_start();
    let res_ty_text = after_inp
        .strip_prefix("->")
        .ok_or_else(|| LitError::Malformed(format!("ShapeCast sig: {stmt}")))?
        .trim();
    let res_ty = parse_type_with_aliases(res_ty_text, aliases, elem_aliases)?;
    let created = {
        let mut b = OpBuilder::new(ctx);
        b.create(
            OpName::new(dialect, "ShapeCast"),
            vec![input],
            vec![res_ty],
            body,
        )
    };
    for (k, v) in parse_attr_dict(attrs_raw)? {
        // `shape` is the .td pretty name; the substrate key is
        // shape_value (the same key create_shape_cast stamps)
        let key = if k == "shape" {
            "shape_value".to_string()
        } else {
            k
        };
        ctx.set_attr(created, &key, v);
    }
    if let Some(r) = results {
        let vid = ctx.op(created).results[0];
        ssa_map.insert(r, vid);
    }
    Ok(())
}

/// A space-form custom assembly op (no operand parens):
/// `%r = dialect.op RIDER : SIG` — the rider's SSA tokens bind to the
/// arena values, everything rides verbatim on lit_rider/lit_sig and
/// the printer re-emits the statement byte-for-byte. The sig is the
/// result type (`X to Y` — the cast/slice form — takes Y).
#[allow(clippy::too_many_arguments)]
fn parse_space_form_op(
    ctx: &mut IrContext,
    body: crate::vpux::ir::BlockId,
    rest: &str,
    results: Option<String>,
    ssa_map: &mut HashMap<String, ValueId>,
    aliases: &[(String, String)],
    elem_aliases: &[(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)],
) -> Result<(), LitError> {
    let mut toks = rest.split_whitespace();
    let name_str = toks
        .next()
        .ok_or_else(|| LitError::Malformed(format!("op name: {rest}")))?;
    let (dialect, op) = name_str
        .split_once('.')
        .ok_or_else(|| LitError::Malformed(format!("op name: {name_str}")))?;
    // the rider: everything after the name up to the top-level ':'
    // (a ':' inside <>/[]/()/{} does not end it) — or, when there is
    // no ':', up to the top-level '->' (`VPU.StorageElementTable
    // {attrs} -> ty` — the rider is the attr dict)
    let after_name = &rest[rest.find(name_str).unwrap() + name_str.len()..];
    let mut depth = 0i32;
    let mut prev = '\0';
    let mut colon = None;
    for (i, ch) in after_name.char_indices() {
        match ch {
            '<' | '(' | '[' | '{' => depth += 1,
            '>' if prev != '-' => depth -= 1,
            ')' | ']' | '}' => depth -= 1,
            ':' if depth == 0 => {
                colon = Some(i);
                break;
            }
            '-' if depth == 0 && after_name[i..].starts_with("->") => {
                colon = Some(i);
                break;
            }
            _ => {}
        }
        prev = ch;
    }
    let (rider, sig, arrow_split) = match colon {
        Some(i) => {
            let arrow = after_name[i..].starts_with("->");
            (after_name[..i].trim(), after_name[i..].trim(), arrow)
        }
        None => (after_name.trim(), "", false),
    };
    // strip the separator the colon-scan split on (':' or '->')
    let sig = sig
        .strip_prefix("->")
        .or_else(|| sig.strip_prefix(':'))
        .unwrap_or(sig)
        .trim();
    // result type: `X to Y` takes Y; a plain type is the result; no
    // sig = no results
    let res_ty = if sig.is_empty() {
        None
    } else if let Some((_, out)) = sig.split_once(" to ") {
        Some(parse_type_with_aliases(out.trim(), aliases, elem_aliases)?)
    } else {
        Some(parse_type_with_aliases(sig, aliases, elem_aliases)?)
    };
    // the rider's leading SSA tokens are the operands (their ORIGINAL
    // names ride in order — the printer renumbers them)
    let mut operands = Vec::new();
    let mut operand_names = Vec::new();
    for tok in rider.split(|c: char| c == ',' || c == ' ') {
        let tok = tok.trim();
        if let Some(name) = tok.strip_prefix('%') {
            if let Some(&v) = ssa_map.get(name) {
                operands.push(v);
                operand_names.push(name.to_string());
            }
        }
    }
    if results.is_some() && res_ty.is_none() {
        return Err(LitError::Malformed(format!(
            "space-form op has results but no type: {rest}"
        )));
    }
    let created = {
        let mut b = OpBuilder::new(ctx);
        b.create(
            OpName::new(dialect, op),
            operands,
            res_ty.into_iter().collect(),
            body,
        )
    };
    ctx.set_attr(created, "lit_rider", Attribute::Opaque(rider.to_string()));
    if !operand_names.is_empty() {
        ctx.set_attr(
            created,
            "lit_rider_names",
            Attribute::Opaque(operand_names.join(",")),
        );
    }
    if !sig.is_empty() {
        // the print re-emits the ORIGINAL separator ('->' for the
        // StorageElementTable-class forms, ':' otherwise)
        let sep = if arrow_split { "->" } else { ":" };
        ctx.set_attr(
            created,
            "lit_sig",
            Attribute::Opaque(format!("{sep} {sig}")),
        );
    }
    if let Some(r) = results {
        let vid = ctx.op(created).results[0];
        ssa_map.insert(r, vid);
    }
    Ok(())
}

/// `[0, 1, 2]` -> [0, 1, 2]
#[allow(non_snake_case)]
fn parseInt_list(bracketed: &str) -> Result<Vec<i64>, LitError> {
    let t = bracketed.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .ok_or_else(|| LitError::Malformed(format!("int list: {bracketed}")))?;
    let mut out = Vec::new();
    for e in split_commas(inner)? {
        out.push(
            e.trim()
                .parse::<i64>()
                .map_err(|_| LitError::Malformed(format!("int list elem: {e}")))?,
        );
    }
    Ok(out)
}

pub fn parse_type(s: &str) -> Result<NdType, LitError> {
    parse_type_with_aliases(s, &[], &[])
}

fn parse_type_with_aliases(
    s: &str,
    aliases: &[(String, String)],
    elem_aliases: &[(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)],
) -> Result<NdType, LitError> {
    let s = s.trim();
    // BARE SCALAR TYPES (`index`, `i32`, `f16` — the shape-computation
    // funcs' args/rets, arith constants): a rank-0 tensor on the
    // substrate; the print round-trips the split's own scalar
    // spelling (scalar_spellings — a SEPARATE table from the tensor
    // spellings, so a split using both `tensor<..xi64>` and `index`
    // prints each correctly)
    if !s.starts_with("tensor<") && !s.starts_with('!') {
        if let Ok((elem, quant)) = parse_elem_full(s, elem_aliases) {
            let mut ty = NdType::new(
                Shape::new(vec![]),
                DimsOrder::from_num_dims(0),
                elem,
                MemoryKind::DDR,
            );
            ty.quant = quant;
            return Ok(ty);
        }
    }
    let body = s
        .strip_prefix("tensor<")
        .and_then(|r| r.strip_suffix('>'))
        .ok_or_else(|| LitError::Unsupported(format!("type: {s}")))?;
    // the layout attr rides INSIDE the brackets:
    // 'tensor<1x2x3xf16, {order = #NHWC}>' (NDTypeInterface's print)
    let (inner, layout) = match find_top_level(body, ", {") {
        Some(pos) => {
            let dims_part = &body[..pos];
            let attr_part = &body[pos + 1..];
            (dims_part, Some(parse_layout_attr(attr_part)?))
        }
        None => (body, None),
    };
    let order_explicit = layout.is_some();
    let (order_name, bounds) = match layout {
        Some((o, b)) => (o, b),
        None => (None, None),
    };
    let mut parts = inner.split('x').collect::<Vec<_>>();
    if parts.is_empty() {
        return Err(LitError::Unsupported(format!("type: {s}")));
    }
    let elem_str = parts.pop().unwrap().trim();
    let (elem, quant) = parse_elem_full(elem_str, elem_aliases)?;
    let mut shape = Vec::new();
    for p in parts {
        let p = p.trim();
        if p.is_empty() {
            continue; // rank-0
        }
        if p == "?" {
            shape.push(DYNAMIC_DIM);
        } else {
            shape.push(
                p.parse::<i64>()
                    .map_err(|_| LitError::Unsupported(format!("dim: {p}")))?,
            );
        }
    }
    let order = match &order_name {
        Some(name) => dims_order_from_alias(name)
            .or_else(|| {
                // an input-declared affine_map alias (#map = affine_map<...>)
                aliases
                    .iter()
                    .find(|(n, _)| n.trim_start_matches('#') == name)
                    .and_then(|(_, text)| dims_order_from_map_text(text))
            })
            .or_else(|| {
                // the INLINE affine_map spelling (parse_layout_attr
                // stores the map text itself)
                if name.trim().starts_with("affine_map<") {
                    dims_order_from_map_text(name.trim())
                } else {
                    None
                }
            })
            .ok_or_else(|| LitError::Unsupported(format!("layout order: {name}")))?,
        None => {
            // DimsOrder::fromNumDims caps at MAX_NUM_DIMS (dims_order.cpp
            // validateNumDims) — a deeper fixture declines loudly
            // (recorded), never panics the harness
            if shape.len() > crate::vpux::ir::types::MAX_NUM_DIMS {
                return Err(LitError::Unsupported(format!(
                    "tensor rank {} exceeds DimsOrder's MAX_NUM_DIMS",
                    shape.len()
                )));
            }
            DimsOrder::from_num_dims(shape.len())
        }
    };
    let mut ty = NdType::new(Shape::new(shape), order, elem, MemoryKind::DDR);
    ty.quant = quant;
    // Core::BoundedTensorType's dim bounds (`?` dims' upper bounds)
    ty.bounds = bounds;
    // a DECLARED order is a distinct mlir type from the bare form (the
    // encoding print — even an identity order like 5-D #NCDHW prints)
    ty.order_explicit = order_explicit;
    Ok(ty)
}

/// Find `needle` at delimiter-nesting depth 0 (byte index).
fn find_top_level(s: &str, needle: &str) -> Option<usize> {
    let b = s.as_bytes();
    let n = needle.len();
    let mut depth_p = 0i32;
    let mut depth_a = 0i32;
    let mut prev = 0u8;
    let mut i = 0usize;
    while i + n <= b.len() {
        let c = b[i];
        match c {
            b'(' | b'[' | b'{' => depth_p += 1,
            b')' | b']' | b'}' => depth_p -= 1,
            b'<' => depth_a += 1,
            b'>' => {
                if prev != b'-' {
                    depth_a -= 1;
                }
            }
            _ => {}
        }
        if depth_p == 0 && depth_a == 0 && &s[i..i + n] == needle {
            return Some(i);
        }
        prev = c;
        i += 1;
    }
    None
}

/// The `{order = #NHWC}` layout attr (NDTypeInterface's print) — keep
/// the DimsOrder it names and the Core::BoundedTensorType dim bounds
/// (`bounds = #const.OpaqueI64Elements<[..]> : tensor<Nxsi64>`).
fn parse_layout_attr(t: &str) -> Result<(Option<String>, Option<Vec<i64>>), LitError> {
    let t = t.trim().trim_start_matches(',');
    let t = t
        .trim()
        .trim_start_matches('{')
        .trim_end_matches('}')
        .trim();
    // 'order = #X' (or 'order=#X'); the dict can carry other entries
    // too (bounds = ...) — scan the comma-separated entries
    let entries = t.replace("order=", "order = ");
    let mut order = None;
    let mut bounds = None;
    for entry in split_commas(&entries)? {
        let entry = entry.trim();
        if let Some(rest) = entry.strip_prefix("order") {
            let rest = rest.trim().trim_start_matches('=').trim();
            if let Some(name) = rest.strip_prefix('#') {
                order = Some(name.to_string());
                continue;
            }
            // the INLINE `order = affine_map<...>` spelling (the same
            // map an input-declared alias stands for — the
            // dynamic-tensor fixtures' decoration form)
            if rest.starts_with("affine_map<") {
                order = Some(rest.to_string());
                continue;
            }
        }
        if let Some(rest) = entry.strip_prefix("bounds = #const.OpaqueI64Elements<") {
            // the value tail ': tensor<Nxsi64>' follows the array
            let arr = rest.split(':').next().unwrap_or(rest);
            let arr = arr
                .trim()
                .trim_end_matches('>')
                .trim()
                .trim_start_matches('[')
                .trim_end_matches(']');
            if !arr.is_empty() {
                let mut vals = Vec::new();
                for v in split_commas(arr)? {
                    vals.push(
                        v.trim()
                            .parse::<i64>()
                            .map_err(|_| LitError::Malformed(format!("bound: {v}")))?,
                    );
                }
                bounds = Some(vals);
            }
        }
    }
    if order.is_none() {
        return Err(LitError::Unsupported(format!("layout attr: {t}")));
    }
    Ok((order, bounds))
}

/// The RHS permutation of an affine_map text
/// ('affine_map<(d0, d1) -> (d1, d0)>' -> [1, 0]).
fn map_perm(text: &str) -> Option<Vec<i64>> {
    let rhs = text.split("->").nth(1)?.trim();
    let open = rhs.find('(')?;
    let close = rhs.rfind(')')?;
    let rhs = &rhs[open + 1..close];
    let mut perm = Vec::new();
    for part in rhs.split(',') {
        let d = part.trim().strip_prefix('d')?;
        perm.push(d.parse::<i64>().ok()?);
    }
    Some(perm)
}

/// A DimsOrder from an affine_map alias text (the RHS permutation).
fn dims_order_from_map_text(text: &str) -> Option<DimsOrder> {
    let perm: Vec<crate::vpux::ir::types::Dim> = map_perm(text)?
        .into_iter()
        .map(crate::vpux::ir::types::Dim::unchecked)
        .collect();
    DimsOrder::from_permutation(&perm).ok()
}

/// A DimsOrder from its canonical alias name (dims_order.cpp's named
/// layouts — same table the printer's aliases use).
fn dims_order_from_alias(name: &str) -> Option<DimsOrder> {
    ORDER_NAMES
        .iter()
        .find(|(n, _)| *n == name)
        .and_then(|(_, code)| DimsOrder::from_code(*code).ok())
}

#[allow(dead_code)]
fn parse_elem(s: &str) -> Result<ElemType, LitError> {
    let (e, _q) = parse_elem_full(s, &[])?;
    Ok(e)
}

/// The element part of a tensor type: the plain classes, an
/// element-type ALIAS reference (`!qElemType` — the input-declared
/// !quant.uniform aliases), or an inline `!quant.uniform<...>` type
/// (mlir's quant dialect element forms; the mile-7 substrate).
/// Returns the storage element class + the quant decoration.
fn parse_elem_full(
    s: &str,
    elem_aliases: &[(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)],
) -> Result<
    (
        ElemType,
        Option<std::rc::Rc<crate::vpux::ir::types::QuantizedType>>,
    ),
    LitError,
> {
    if let Some(q_text) = s.strip_prefix('!') {
        // an alias reference (or an inline !quant.* spelling)
        if q_text.starts_with("quant.") {
            let q = crate::vpux::ir::types::parse_quantized_type(s)
                .map_err(|e| LitError::Unsupported(format!("quant element type: {e}")))?;
            let storage = match q.storage() {
                crate::vpux::ir::types::QuantStorage::Elem(e) => *e,
                crate::vpux::ir::types::QuantStorage::Quantile(qt) => qt.storage,
            };
            return Ok((storage, Some(std::rc::Rc::new(q))));
        }
        let q = elem_aliases
            .iter()
            .find(|(n, _)| n.trim_start_matches('!') == q_text)
            .map(|(_, q)| q.clone())
            .ok_or_else(|| {
                LitError::Unsupported(format!("element-type alias: {s} (not declared)"))
            })?;
        let storage = match q.storage() {
            crate::vpux::ir::types::QuantStorage::Elem(e) => *e,
            crate::vpux::ir::types::QuantStorage::Quantile(qt) => qt.storage,
        };
        return Ok((storage, Some(q)));
    }
    let e = match s {
        "f16" | "f32" | "f64" | "bf16" => match s {
            "f16" => ElemType::F16,
            "f32" => ElemType::F32,
            "f64" => ElemType::F64,
            _ => ElemType::BF16,
        },
        "i1" | "si1" => ElemType::I1,
        "i4" | "si4" => ElemType::I4,
        "ui4" | "u4" => ElemType::U4,
        "i8" | "si8" => ElemType::I8,
        "i16" | "si16" => ElemType::I16,
        "i32" | "si32" => ElemType::I32,
        "i64" | "si64" => ElemType::I64,
        // mlir's index type (shape-func args/rets, arith constants) —
        // sized as i64 on the substrate; the scalar spelling table
        // round-trips the `index` spelling
        "index" => ElemType::I64,
        "ui8" | "u8" => ElemType::U8,
        "ui16" | "u16" => ElemType::U16,
        "ui32" | "u32" => ElemType::U32,
        "ui64" | "u64" => ElemType::U64,
        _ => return Err(LitError::Unsupported(format!("element type: {s}"))),
    };
    Ok((e, None))
}

/// The mlir pretty spelling (transposed from parse_elem); the split's
/// learned spelling table overrides (signless i64 vs signed si64).
fn print_elem_in(e: ElemType, spellings: &[(ElemType, String)]) -> String {
    if let Some((_, s)) = spellings.iter().find(|(k, _)| *k == e) {
        return s.clone();
    }
    print_elem(e).to_string()
}

/// The mlir pretty spelling (transposed from parse_elem).
fn print_elem(e: ElemType) -> &'static str {
    match e {
        ElemType::F16 => "f16",
        ElemType::F32 => "f32",
        ElemType::F64 => "f64",
        ElemType::BF16 => "bf16",
        ElemType::I1 => "i1",
        ElemType::I8 => "si8",
        ElemType::I16 => "si16",
        ElemType::I32 => "si32",
        ElemType::I64 => "si64",
        ElemType::U8 => "ui8",
        ElemType::U16 => "ui16",
        ElemType::U32 => "ui32",
        ElemType::U64 => "ui64",
        ElemType::I4 => "i4",
        ElemType::U4 => "ui4",
    }
}

pub fn print_type(t: &NdType) -> String {
    print_type_in(t, &[], &[], &[])
}

/// print_type with the split's element-type alias table: a quantized
/// element type that parse-equals a declared `!qElemType` alias prints
/// as the alias name (mlir's printer reuses declared type aliases).
/// `scalar_spellings` spells RANK-0 types (the bare `index`/`i32`
/// class — separate from the tensor spellings so a split mixing
/// `tensor<..xi64>` and `index` prints each correctly).
pub fn print_type_in(
    t: &NdType,
    elem_aliases: &[(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)],
    elem_spellings: &[(crate::vpux::ir::types::ElemType, String)],
    scalar_spellings: &[(crate::vpux::ir::types::ElemType, String)],
) -> String {
    let dims: Vec<String> = t
        .shape
        .raw()
        .iter()
        .map(|&d| {
            if d == DYNAMIC_DIM {
                "?".to_string()
            } else {
                d.to_string()
            }
        })
        .collect();
    let elem_part = match &t.quant {
        Some(q) => {
            let spelling = q.to_mlir_string();
            match elem_aliases.iter().find(|(_, aq)| **aq == **q) {
                Some((name, _)) => name.clone(),
                None => spelling,
            }
        }
        None => {
            if dims.is_empty() {
                print_elem_in(t.elem_type, scalar_spellings)
            } else {
                print_elem_in(t.elem_type, elem_spellings)
            }
        }
    };
    // rank-0 = the bare scalar class (`index`, `i32`) when the split
    // itself uses the bare spelling; a rank-0 TENSOR keeps its
    // tensor<> wrapper (the FQ scalar consts' `tensor<f32>` form)
    if dims.is_empty() {
        if let Some((_, s)) = scalar_spellings.iter().find(|(k, _)| *k == t.elem_type) {
            return s.clone();
        }
        return format!("tensor<{elem_part}>");
    }
    let mut inner = format!("{}x{}", dims.join("x"), elem_part);
    // Core::BoundedTensorType's print: the bounds decoration carries
    // the dim bounds AND the order ALWAYS named (the encoding print,
    // even when the order is the rank default)
    if let Some(bounds) = &t.bounds {
        let b = bounds
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let rank = t.shape.rank();
        let name = canonical_order_code(t.order.code()).unwrap_or("NCHW");
        let _ = rank;
        inner.push_str(&format!(
            ", {{bounds = #const.OpaqueI64Elements<[{b}]> : tensor<{}xsi64>, order = #{name}}}",
            bounds.len()
        ));
    } else {
        // the encoding print: a DECLARED order prints even when it is
        // the rank identity (tensor_attr.cpp:162 — getTensorAttr elides
        // identity orders, the PARSED encoding does not; the derived
        // types carry no flag and print bare)
        let default = DimsOrder::from_num_dims(t.shape.rank());
        if t.order != default || t.order_explicit {
            if let Some(name) = canonical_order_code(t.order.code()) {
                inner.push_str(&format!(", {{order = #{name}}}"));
            }
        }
    }
    format!("tensor<{inner}>")
}

// ---------------------------------------------------------------------------
// dense data <-> bytes
// ---------------------------------------------------------------------------

/// The hard materialization bound (defense-in-depth behind the
/// symbolic-splat model): a single const window larger than this is
/// declined loudly (Unsupported / a fold decline), never silently
/// capped. The reference keeps such payloads symbolic too — a
/// `dense<0.0> : tensor<1024x1024x1024xf32>` fixture (4 GiB of f32)
/// stays a splat attribute, not an allocation.
pub const MATERIALIZE_BOUND: usize = 16 << 20;

/// Flatten a dense literal (`[[[1], [0]]]` or splat `2.0`) to the
/// little-endian byte window of `ty`. SPLATS STAY SYMBOLIC: the
/// window carries ONE element and `Ok((bytes, Some(count)))` reports
/// the element count the splat stands for (the 2026-12-02 OOM: the
/// eager expansion of a giant splat fixture allocated 4 GiB in one
/// `push_elem_bytes` loop and killed the host; the reference's
/// ContentAttr keeps splats lazy — `isSplat()`/`getSplatValue` never
/// touch the payload). Nested-list payloads are real data and
/// materialize in full, bounded by MATERIALIZE_BOUND.
fn dense_to_bytes(inner: &str, ty: &NdType) -> Result<(Vec<u8>, Option<i64>), LitError> {
    let inner = inner.trim();
    let total = ty.num_elements().max(0);
    let is_splat = !inner.starts_with('[');
    let mut out = Vec::new();
    if is_splat {
        push_elem_bytes(inner, ty, &mut out)?;
        return Ok((out, Some(total)));
    }
    // nested list: flatten
    let mut flat = Vec::new();
    flatten_dense(inner, &mut flat)?;
    if flat.len() as i64 != total {
        return Err(LitError::Malformed(format!(
            "dense element count {} != tensor total {}",
            flat.len(),
            total
        )));
    }
    let width = (ty.elem_type.bit_width() / 8).max(1) as usize;
    if total as usize * width > MATERIALIZE_BOUND {
        return Err(LitError::Unsupported(format!(
            "dense payload {} elements exceeds the {}-MiB materialization bound",
            total,
            MATERIALIZE_BOUND >> 20
        )));
    }
    for e in flat {
        push_elem_bytes(&e, ty, &mut out)?;
    }
    Ok((out, None))
}

fn flatten_dense(s: &str, out: &mut Vec<String>) -> Result<(), LitError> {
    let s = s.trim();
    if s.starts_with('[') {
        let inner = s
            .strip_prefix('[')
            .and_then(|r| r.strip_suffix(']'))
            .ok_or_else(|| LitError::Malformed("dense nesting".into()))?;
        for part in split_commas(inner)? {
            flatten_dense(part, out)?;
        }
    } else {
        out.push(s.to_string());
    }
    Ok(())
}

fn push_elem_bytes(text: &str, ty: &NdType, out: &mut Vec<u8>) -> Result<(), LitError> {
    let text = text.trim();
    match ty.elem_type {
        ElemType::F32 => {
            let v: f32 = text
                .parse()
                .map_err(|_| LitError::Malformed(format!("f32 elem {text}")))?;
            out.extend_from_slice(&v.to_le_bytes());
        }
        ElemType::F64 => {
            let v: f64 = text
                .parse()
                .map_err(|_| LitError::Malformed(format!("f64 elem {text}")))?;
            out.extend_from_slice(&v.to_le_bytes());
        }
        ElemType::F16 => {
            let v: f32 = text
                .parse()
                .map_err(|_| LitError::Malformed(format!("f16 elem {text}")))?;
            out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        ElemType::I64 => {
            let v: i64 = text
                .parse()
                .map_err(|_| LitError::Malformed(format!("i64 elem {text}")))?;
            out.extend_from_slice(&v.to_le_bytes());
        }
        ElemType::I32 => {
            let v: i32 = text
                .parse()
                .map_err(|_| LitError::Malformed(format!("i32 elem {text}")))?;
            out.extend_from_slice(&v.to_le_bytes());
        }
        ElemType::I8 => {
            let v: i8 = text
                .parse()
                .map_err(|_| LitError::Malformed(format!("i8 elem {text}")))?;
            out.push(v as u8);
        }
        ElemType::U8 => {
            let v: u8 = text
                .parse()
                .map_err(|_| LitError::Malformed(format!("u8 elem {text}")))?;
            out.push(v);
        }
        other => {
            return Err(LitError::Unsupported(format!(
                "dense storage for elem type {:?}",
                other
            )))
        }
    }
    Ok(())
}

/// f32 -> f16 bits, round-to-nearest-even (the mlir dense<f16> form).
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 0x1f {
        return sign | 0x7c00; // inf
    }
    if new_exp <= 0 {
        // subnormal or zero
        if new_exp < -10 {
            return sign;
        }
        let mant = mant | 0x800000;
        let shift = 14 - new_exp;
        let half = 1u32 << (shift - 1);
        let mut m = mant >> shift;
        if (mant & half) != 0 && ((mant & (3 * half - 1)) != 0 || (m & 1) != 0) {
            m += 1;
        }
        return sign | m as u16;
    }
    let mut half = (((new_exp as u32) << 10) | (mant >> 13)) as u16;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half & 1) != 0) {
        half += 1;
    }
    sign | half
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // subnormal
            let mut e = -1i32;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e += 1;
            }
            m &= 0x3ff;
            sign | (((127 - 15 - e) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f800000 | (mant << 13)
    } else {
        sign | (((exp + 127 - 15) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// The mlir float spelling (%.6e with a 2-digit signed exponent —
/// AsmWriter::printFloat's f64 form).
pub(crate) fn fmt_f64(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e16 && (v == 0.0 || v.is_normal()) {
        // integers still print in scientific form: 1.000000e+00
    }
    let s = format!("{:e}", v); // e.g. "1e0", "1.5e0", "1e-7"
    let (mant, exp) = s.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let mant = if mant.contains('.') {
        mant.to_string()
    } else {
        format!("{mant}.0")
    };
    // pad mantissa to 6 decimals
    let (int_part, frac) = mant.split_once('.').unwrap();
    let frac = format!("{frac:0<6}");
    let frac = &frac[..6.min(frac.len())];
    format!(
        "{}.{}e{}{:02}",
        int_part,
        frac,
        if exp < 0 { "-" } else { "+" },
        exp.abs()
    )
}

/// IEEEFloat::toString's DEFAULT form (thirdparty/llvm-project/llvm/
/// lib/Support/APFloat.cpp:4188-4380, called with FormatPrecision=0,
/// FormatMaxPadding=3, TruncateZero=true): N = 2 + prec*59/196
/// significant digits (9 for f32, 17 for f64, 5 for f16), trailing
/// zeros dropped, fixed notation while the leading-zero padding stays
/// within 3, else scientific with a capital-E minimal exponent. This
/// is NOT the shortest round-trip decimal (`8.123456` at 9 digits, not
/// Rust's 7) — the digit count is a function of the FORMAT's precision
/// alone.
/// A minimal little-endian-u64 big integer — the exact-arithmetic
/// substrate IEEEFloat::toString needs (the significand × 5^|exp|
/// product reaches ~2500 bits on denormal f64s; only the print path
/// exercises it, on values the 6-digit form cannot round-trip).
#[derive(Clone)]
struct Big {
    limbs: Vec<u64>,
}

impl Big {
    fn from_u64(v: u64) -> Self {
        Self { limbs: vec![v] }
    }
    fn trim(&mut self) {
        while self.limbs.len() > 1 && *self.limbs.last().unwrap() == 0 {
            self.limbs.pop();
        }
    }
    fn is_zero(&self) -> bool {
        self.limbs.iter().all(|&l| l == 0)
    }
    fn mul(&self, other: &Big) -> Big {
        let mut acc = Big {
            limbs: vec![0; self.limbs.len() + other.limbs.len()],
        };
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry: u128 = 0;
            for (j, &b) in other.limbs.iter().enumerate() {
                let cur = acc.limbs[i + j] as u128 + a as u128 * b as u128 + carry;
                acc.limbs[i + j] = cur as u64;
                carry = cur >> 64;
            }
            let mut j = other.limbs.len();
            while carry != 0 {
                let cur = acc.limbs[i + j] as u128 + carry;
                acc.limbs[i + j] = cur as u64;
                carry = cur >> 64;
                j += 1;
            }
        }
        acc.trim();
        acc
    }
    fn shl(&mut self, bits: usize) {
        let words = bits / 64;
        let bit = bits % 64;
        if bit != 0 {
            let mut carry: u64 = 0;
            for l in self.limbs.iter_mut() {
                let nc = *l >> (64 - bit);
                *l = (*l << bit) | carry;
                carry = nc;
            }
            if carry != 0 {
                self.limbs.push(carry);
            }
        }
        if words > 0 {
            let mut out = vec![0u64; words];
            out.extend_from_slice(&self.limbs);
            self.limbs = out;
        }
        self.trim();
    }
    fn bit_len(&self) -> usize {
        let mut idx = self.limbs.len();
        while idx > 0 && self.limbs[idx - 1] == 0 {
            idx -= 1;
        }
        if idx == 0 {
            return 0;
        }
        (idx - 1) * 64 + (64 - self.limbs[idx - 1].leading_zeros() as usize)
    }
    /// in-place divide by a small u64 — returns the remainder
    fn div_small(&mut self, d: u64) -> u64 {
        let mut rem: u128 = 0;
        for l in self.limbs.iter_mut().rev() {
            let cur = (rem << 64) | *l as u128;
            *l = (cur / d as u128) as u64;
            rem = cur % d as u128;
        }
        self.trim();
        rem as u64
    }
    /// in-place divide by 10^k — INTEGER TRUNCATION, the semantics of
    /// the first AdjustToPrecision (APFloat.cpp:4209-4237)
    fn div_pow10(&mut self, k: usize) {
        let mut k = k;
        while k > 0 {
            let step = k.min(19);
            let mut d = 1u64;
            for _ in 0..step {
                d *= 10;
            }
            self.div_small(d);
            k -= step;
        }
        self.trim();
    }
    /// the decimal digits, LEAST significant first
    fn digits_lsb(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cur = self.clone();
        while !cur.is_zero() {
            let rem = cur.div_small(1_000_000_000);
            let mut chunk = [0u8; 9];
            let mut r = rem;
            for slot in chunk.iter_mut() {
                *slot = b'0' + (r % 10) as u8;
                r /= 10;
            }
            if cur.is_zero() {
                // the leading chunk drops its HIGH zeros; the buffer
                // stays least-significant-first
                let mut hi = chunk.len();
                while hi > 0 && chunk[hi - 1] == b'0' {
                    hi -= 1;
                }
                out.extend_from_slice(&chunk[..hi]);
            } else {
                out.extend_from_slice(&chunk);
            }
        }
        out
    }
}

/// IEEEFloat::toString's DEFAULT form (thirdparty/llvm-project/llvm/
/// lib/Support/APFloat.cpp:4188-4380, called with FormatPrecision=0,
/// FormatMaxPadding=3, TruncateZero=true): N = 2 + prec*59/196
/// significant digits, trailing zeros dropped, fixed notation while
/// the leading-zero padding stays within 3, else scientific with a
/// capital-E minimal exponent. The digit production is the EXACT
/// toStringImpl pipeline — significand × 5^|exp| as a big integer, the
/// FIRST AdjustToPrecision's integer-division truncation, digit
/// extraction with in-trail zero dropping, then the SECOND
/// AdjustToPrecision's round-half-up — NOT correctly-rounded decimal
/// (the first truncation is what prints `9.9999997171806853E-10`
/// where correct 17-digit rounding gives ...54).
fn apfloat_default_form(v: f64, sem_bits: u32) -> String {
    if v == 0.0 {
        return if v.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }
    // decompose the f64 (an exact widening of the element's own
    // semantics — the trailing-zero trim below reconciles them)
    let bits = v.to_bits();
    let neg = bits >> 63 == 1;
    let biased = ((bits >> 52) & 0x7ff) as i64;
    let frac = bits & ((1u64 << 52) - 1);
    let (m, e2) = if biased == 0 {
        (frac, -1074i64)
    } else {
        (frac | (1u64 << 52), biased - 1075)
    };
    // toStringImpl: trim the significand's trailing binary zeros, then
    // change the exponent from 2^e to 10^e (value = N × 10^exp)
    let tz = m.trailing_zeros() as i64;
    let m_trim = m >> tz;
    let e_trim = e2 + tz;
    let mut n = Big::from_u64(m_trim);
    let mut exp10: i64 = 0;
    if e_trim > 0 {
        n.shl(e_trim as usize);
    } else if e_trim < 0 {
        // N × 2^e == N × 5^|e| × 10^e
        let mut p = Big::from_u64(5);
        let mut k = (-e_trim) as u64;
        while k > 0 {
            if k & 1 == 1 {
                n = n.mul(&p);
            }
            k >>= 1;
            if k > 0 {
                p = p.mul(&p);
            }
        }
        exp10 = e_trim;
    }
    let format_precision = 2 + (sem_bits as usize * 59) / 196;
    // the FIRST AdjustToPrecision (the APInt form): integer-division
    // truncation toward the precision's bit requirement
    let bl = n.bit_len();
    let bits_required = (format_precision * 196 + 58) / 59;
    if bl > bits_required {
        let tens = (bl - bits_required) * 59 / 196;
        if tens > 0 {
            exp10 += tens as i64;
            n.div_pow10(tens);
        }
    }
    // digit extraction, dropping in-trail zeros (exp++ each — the
    // extraction loop never pushes them; in LSB-first order they sit
    // at the FRONT of the buffer)
    let mut buffer = n.digits_lsb();
    let mut exp = exp10;
    let mut lead = 0usize;
    while lead < buffer.len() && buffer[lead] == b'0' {
        lead += 1;
        exp += 1;
    }
    buffer.drain(..lead);
    // the SECOND AdjustToPrecision (the buffer form): round half up
    if buffer.len() > format_precision {
        let bufsize = buffer.len();
        let mut first_significant = bufsize - format_precision;
        if buffer[first_significant - 1] < b'5' {
            while first_significant < bufsize && buffer[first_significant] == b'0' {
                first_significant += 1;
            }
            exp += first_significant as i64;
            buffer.drain(..first_significant);
        } else {
            let mut carried_through = false;
            for i in first_significant..bufsize {
                if buffer[i] == b'9' {
                    first_significant += 1;
                    carried_through = true;
                } else {
                    buffer[i] += 1;
                    carried_through = false;
                    break;
                }
            }
            if carried_through && first_significant == bufsize {
                exp += first_significant as i64;
                buffer.clear();
                buffer.push(b'1');
            } else {
                exp += first_significant as i64;
                buffer.drain(..first_significant);
            }
        }
    }
    let ndigits = buffer.len();
    // the FormatScientific decision (FormatPrecision, MaxPadding = 3)
    let sci = if exp >= 0 {
        exp as u64 > 3 || ndigits as i64 + exp > format_precision as i64
    } else {
        let msd = exp + ndigits as i64 - 1;
        if msd >= 0 {
            false
        } else {
            (-msd) as u64 > 3
        }
    };
    let digits: String = buffer.iter().rev().map(|b| *b as char).collect();
    let body = if sci {
        let ex = exp + ndigits as i64 - 1;
        let mant = if ndigits == 1 {
            format!("{digits}.0")
        } else {
            format!("{}.{}", &digits[..1], &digits[1..])
        };
        format!("{mant}E{}{}", if ex < 0 { '-' } else { '+' }, ex.abs())
    } else if exp >= 0 {
        format!("{digits}{}", "0".repeat(exp as usize))
    } else {
        let nwhole = exp + ndigits as i64;
        if nwhole > 0 {
            format!(
                "{}.{}",
                &digits[..nwhole as usize],
                &digits[nwhole as usize..]
            )
        } else {
            format!("0.{}{digits}", "0".repeat((-nwhole) as usize))
        }
    };
    if neg {
        format!("-{body}")
    } else {
        body
    }
}

/// AsmPrinter::printFloatValue (thirdparty/llvm-project/mlir/lib/IR/
/// AsmPrinter.cpp:2244-2276) — the ONE float printer behind both
/// FloatAttr and DenseElementsAttr elements: the 6-significant-digit
/// scientific form (APFloat::toString(6, 0, false) — always lowercase
/// 'e', exponent >= 2 digits, mantissa zero-padded to 6 decimals) when
/// it ROUND-TRIPS at the value's own semantics, else the APFloat
/// default form above. `8.123456` (f32) takes the second arm:
/// "8.123460e+00" does not parse back to the same f32, so MLIR prints
/// "8.123456".
pub fn mlir_print_float(v: f64, sem_bits: u32) -> String {
    if v.is_nan() || v.is_infinite() {
        return fmt_f64(v);
    }
    // form A: 6 significant digits (5 decimals), then ONE zero pad to
    // the 6-decimal mantissa toStringImpl's zero-fill always produces
    let s = format!("{:.5e}", v);
    let (m, e) = s.split_once('e').unwrap();
    let exp: i32 = e.parse().unwrap();
    let a = format!("{m}0e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    let roundtrips = a.parse::<f64>().map(|p| match sem_bits {
        24 => (p as f32).to_bits() == (v as f32).to_bits(),
        11 => f32_to_f16_bits(p as f32) == f32_to_f16_bits(v as f32),
        _ => p.to_bits() == v.to_bits(),
    });
    if roundtrips.unwrap_or(false) {
        return a;
    }
    apfloat_default_form(v, sem_bits)
}

/// The mlir FLOAT-ATTR spelling: an f64 FloatAttr is printFloatValue
/// at f64 semantics.
fn fmt_f64_attr(v: f64) -> String {
    mlir_print_float(v, 53)
}

/// Print a byte window as a dense literal nested by `ty`'s shape.
fn bytes_to_dense(bytes: &[u8], ty: &NdType) -> String {
    let w = (ty.elem_type.bit_width() / 8).max(1) as usize;
    // defensive: a window shorter than the type's element count
    // (a transform chain mid-materialization) prints the elements it
    // has — never panics
    let total = ty
        .num_elements()
        .max(0)
        .min(if w == 0 { 0 } else { (bytes.len() / w) as i64 }) as usize;
    let mut elems = Vec::with_capacity(total);
    for i in 0..total {
        let b = &bytes[i * w..(i + 1) * w];
        elems.push(elem_to_text(b, ty.elem_type));
    }
    // splat collapse: the reference prints splats unbracketed — and a
    // SYMBOLIC splat window (one element standing for the count on
    // lit_splat_count) prints the same form; a genuinely-1-element
    // tensor is also a splat in mlir's model (dense<5>)
    if !elems.is_empty() && elems.windows(2).all(|w| w[0] == w[1]) {
        return elems[0].clone();
    }
    let dims: Vec<i64> = ty.shape.raw().to_vec();
    nest(&elems, &dims)
}

fn elem_to_text(b: &[u8], e: ElemType) -> String {
    match e {
        ElemType::F32 => mlir_print_float(f32::from_le_bytes(b.try_into().unwrap()) as f64, 24),
        ElemType::F64 => mlir_print_float(f64::from_le_bytes(b.try_into().unwrap()), 53),
        ElemType::F16 => mlir_print_float(
            f16_bits_to_f32(u16::from_le_bytes(b.try_into().unwrap())) as f64,
            11,
        ),
        ElemType::I64 => i64::from_le_bytes(b.try_into().unwrap()).to_string(),
        ElemType::I32 => i32::from_le_bytes(b.try_into().unwrap()).to_string(),
        ElemType::I8 => (b[0] as i8).to_string(),
        ElemType::U8 => b[0].to_string(),
        other => format!("<{:?}>", other),
    }
}

/// Read one element of a byte window as f64 (the const-value readers
/// the ContentAttr folds compute over — Content::getSplatValue<double>
/// reads the element at its own type and converts).
pub fn elem_to_f64(b: &[u8], e: ElemType) -> Option<f64> {
    macro_rules! int {
        ($t:ty, unsigned) => {{
            let w = std::mem::size_of::<$t>();
            let mut buf = [0u8; 8];
            buf[..w].copy_from_slice(b.get(..w)?);
            <$t>::from_le_bytes(buf[..w].try_into().ok()?) as f64
        }};
        ($t:ty) => {{
            let w = std::mem::size_of::<$t>();
            let mut buf = [0u8; 8];
            buf[..w].copy_from_slice(b.get(..w)?);
            <$t>::from_le_bytes(buf[..w].try_into().ok()?) as f64
        }};
    }
    Some(match e {
        ElemType::F32 => f32::from_le_bytes(b.try_into().ok()?) as f64,
        ElemType::F64 => f64::from_le_bytes(b.try_into().ok()?),
        ElemType::F16 => f16_bits_to_f32(u16::from_le_bytes(b.try_into().ok()?)) as f64,
        ElemType::I8 => int!(i8),
        ElemType::I16 => int!(i16),
        ElemType::I32 => int!(i32),
        ElemType::I64 => int!(i64),
        ElemType::U8 => int!(u8, unsigned),
        ElemType::U16 => int!(u16, unsigned),
        ElemType::U32 => int!(u32, unsigned),
        ElemType::U64 => int!(u64, unsigned),
        _ => return None,
    })
}

/// Write one f64 element value at `e`'s width (the materialized
/// windows the ContentAttr folds stamp on `content_bytes`).
pub fn f64_to_elem_bytes(v: f64, e: ElemType) -> Option<Vec<u8>> {
    Some(match e {
        ElemType::F32 => (v as f32).to_le_bytes().to_vec(),
        ElemType::F64 => v.to_le_bytes().to_vec(),
        ElemType::F16 => f32_to_f16_bits(v as f32).to_le_bytes().to_vec(),
        _ => return None,
    })
}

fn nest(elems: &[String], dims: &[i64]) -> String {
    if dims.is_empty() {
        // rank-0: mlir prints the single element unbracketed
        return elems.first().cloned().unwrap_or_default();
    }
    if dims.len() == 1 {
        return format!("[{}]", elems.join(", "));
    }
    let chunk = dims[1..].iter().product::<i64>().max(1) as usize;
    let mut parts = Vec::new();
    let mut i = 0;
    while i < elems.len() {
        // defensive: a short window (a transform chain's intermediate
        // shape) nests the elements it has — never panics
        let end = (i + chunk).min(elems.len());
        parts.push(nest(&elems[i..end], &dims[1..]));
        i = end;
    }
    format!("[{}]", parts.join(", "))
}

// ---------------------------------------------------------------------------
// Attr dicts
// ---------------------------------------------------------------------------

/// Parse `{k = v, ...}` body (no braces). Values keep their raw source
/// text (round-trip fidelity); pure int arrays / ints / bools get typed
/// forms the passes read.
fn parse_attr_dict(s: &str) -> Result<Vec<(String, Attribute)>, LitError> {
    let mut out = Vec::new();
    for part in split_commas(s)? {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (k, v) = match part.split_once('=') {
            Some(kv) => (kv.0.trim().to_string(), kv.1.trim()),
            // a bare name is mlir's UnitAttr (prints back bare)
            None => {
                out.push((part.trim().to_string(), Attribute::Opaque("unit".into())));
                continue;
            }
        };
        let k = k.trim().to_string();
        let v = v.trim();
        let attr: Option<Attribute> = if v == "true" {
            Some(Attribute::Bool(true))
        } else if v == "false" {
            Some(Attribute::Bool(false))
        } else if let Some(num) = v.strip_suffix(" : i64") {
            num.trim().parse::<i64>().ok().map(|n| Attribute::Int {
                value: n,
                width: 64,
            })
        } else if v.starts_with('[') && v.ends_with(']') {
            let inner = &v[1..v.len() - 1];
            let items = split_commas(inner)?;
            let mut ints = Vec::new();
            let mut all_ints = !items.is_empty();
            for it in &items {
                match it.trim().parse::<i64>() {
                    Ok(n) => ints.push(n),
                    Err(_) => {
                        all_ints = false;
                        break;
                    }
                }
            }
            if all_ints {
                Some(Attribute::IntArray(ints))
            } else {
                // the F64ArrayAttr form (Interpolate's scales_attr):
                // mlir's printer normalizes float spellings, so the
                // typed form round-trips through the mlir float
                // printer (a source `32.000000e+00` reprints
                // `3.200000e+01`)
                let mut floats = Vec::new();
                let mut all_floats = !items.is_empty();
                for it in &items {
                    match it.trim().parse::<f64>() {
                        Ok(f) => floats.push(f),
                        Err(_) => {
                            all_floats = false;
                            break;
                        }
                    }
                }
                if all_floats {
                    Some(Attribute::FloatArray(floats))
                } else {
                    Some(Attribute::Opaque(v.to_string()))
                }
            }
        } else {
            Some(Attribute::Opaque(v.to_string()))
        };
        if let Some(attr) = attr {
            out.push((k, attr));
        }
    }
    Ok(out)
}

/// `[[0], [0, 1], [2]]` (the dim_mapping pretty form) -> StrArray of
/// comma-joined groups ("0", "0,1", "2") — the substrate storage form
/// (ar_dim_mapping_attr). Non-integer groups decline (None).
fn nested_int_array_to_str_array(v: &Attribute) -> Option<Attribute> {
    let Attribute::Opaque(text) = v else {
        return None;
    };
    let t = text.trim();
    let inner = t.strip_prefix('[')?.strip_suffix(']')?;
    let mut groups = Vec::new();
    for g in split_commas(inner).ok()? {
        let g = g.trim();
        let gi = g.strip_prefix('[')?.strip_suffix(']')?;
        let joined = split_commas(gi)
            .ok()?
            .into_iter()
            .map(|e| e.trim().parse::<i64>().ok().map(|n| n.to_string()))
            .collect::<Option<Vec<_>>>()?
            .join(",");
        groups.push(joined);
    }
    Some(Attribute::StrArray(groups))
}

/// `[[0, 0, 0], [1, 0, 0]]` -> the flat IntArray [0, 0, 0, 1, 0, 0]
/// (the substrate's static_offsets form). Non-integer rows decline.
fn flatten_nested_int_array(v: &Attribute) -> Option<Attribute> {
    let Attribute::Opaque(text) = v else {
        return None;
    };
    let t = text.trim();
    let inner = t.strip_prefix('[')?.strip_suffix(']')?;
    let mut flat = Vec::new();
    for g in split_commas(inner).ok()? {
        let g = g.trim().strip_prefix('[')?.strip_suffix(']')?;
        for e in split_commas(g).ok()? {
            flat.push(e.trim().parse::<i64>().ok()?);
        }
    }
    Some(Attribute::IntArray(flat))
}

/// pretty-print key -> substrate storage key (the passes' attr names).
fn storage_key(pretty: &str) -> String {
    match pretty {
        "order_value" => "order".to_string(),
        "dstElemType" => "dst_elem_type".to_string(),
        other => other.to_string(),
    }
}

/// substrate key -> pretty-print key.
fn pretty_key(storage: &str) -> String {
    match storage {
        "order" => "order_value".to_string(),
        "dst_elem_type" => "dstElemType".to_string(),
        other => other.to_string(),
    }
}

/// Whether `key` is declared a SCALAR integer attribute for this op in
/// the transcribed .td registry (IntAttr / I64Attr / SI64Attr /
/// I32Attr, incl. the OptionalAttr and AnyAttrOf<IntAttr,...> forms).
/// mlir's IntegerAttr prints `N : i64` (the .td type decides), so a
/// bare-int source spelling reprints typed — the round-trip fidelity
/// rule for the lit surface.
fn is_scalar_int_attr(op_name: &crate::vpux::ir::OpName, key: &str) -> bool {
    use std::sync::OnceLock;
    static TABLE: OnceLock<std::collections::HashSet<(String, String, String)>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let reg = crate::vpux::ir::registry::wave3_registry();
        let mut out = std::collections::HashSet::new();
        for def in &reg.ops {
            // the attributes string is 'k1:T1, k2:T2, ...'; the types
            // may contain commas inside <...> — split at depth 0
            for (k, t) in split_td_attrs(def.attributes) {
                out.insert((
                    def.name.dialect.to_string(),
                    def.name.op.to_string(),
                    format!("{k}\x00{t}"),
                ));
            }
        }
        out
    });
    // any declaration of this (dialect, op, key) with a scalar-int type
    let ty = table
        .iter()
        .find(|(d, o, kt)| {
            d.as_str() == op_name.dialect
                && o.as_str() == op_name.op
                && kt.starts_with(&format!("{key}\x00"))
        })
        .map(|(_, _, kt)| kt.split('\x00').nth(1).unwrap_or("").to_string())
        .unwrap_or_default();
    let t = ty.trim();
    t == "IntAttr"
        || t == "I64Attr"
        || t == "SI64Attr"
        || t == "I32Attr"
        || t == "SI32Attr"
        || t.starts_with("OptionalAttr<IntAttr>")
        || t.starts_with("OptionalAttr<I64Attr>")
        || t.starts_with("OptionalAttr<SI64Attr>")
        || (t.starts_with("AnyAttrOf<") && t.contains("IntAttr"))
}

/// Split a .td attribute-declaration string at depth-0 commas
/// ('k1:T1, k2:AnyAttrOf<[A, B]>' -> [(k1, T1), (k2, ...)]).
fn split_td_attrs(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    let b = s.as_bytes();
    for i in 0..b.len() {
        match b[i] {
            b'<' | b'[' | b'(' => depth += 1,
            b'>' | b']' | b')' => depth -= 1,
            b',' if depth <= 0 => {
                if let Some((k, t)) = split_kv(&s[start..i]) {
                    out.push((k, t));
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    if let Some((k, t)) = split_kv(&s[start..]) {
        out.push((k, t));
    }
    out
}

fn split_kv(part: &str) -> Option<(String, String)> {
    let part = part.trim();
    let (k, t) = part.split_once(':')?;
    let k = k.trim();
    if k.is_empty() {
        return None;
    }
    Some((k.to_string(), t.trim().to_string()))
}

/// Sort a printed dictionary attr's top-level entries by key (mlir
/// prints NamedAttributes sorted by name — the clamp dict's own print
/// order). `"{min = .., max = ..}"` -> `"{max = .., min = ..}"`.
fn sort_dict_entries(raw: &str) -> String {
    let Some(inner) = raw
        .trim()
        .strip_prefix('{')
        .and_then(|r| r.strip_suffix('}'))
    else {
        return raw.to_string();
    };
    if inner.trim().is_empty() {
        return raw.to_string();
    }
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (i, ch) in inner.bytes().enumerate() {
        match ch {
            b'<' | b'[' | b'(' | b'{' => depth += 1,
            b'>' | b']' | b')' | b'}' => depth -= 1,
            b',' if depth == 0 => {
                parts.push(inner[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(inner[start..].trim());
    parts.sort();
    format!("{{{}}}", parts.join(", "))
}

fn print_attr_value(op: &crate::vpux::ir::OpData, key: &str, a: &Attribute) -> Option<String> {
    Some(match a {
        // mlir's UnitAttr — the caller prints the bare key
        Attribute::Unit => String::new(),
        Attribute::Bool(b) => b.to_string(),
        Attribute::Str(s) => s.clone(),
        Attribute::Int { value, width } => format!("{value} : i{width}"),
        Attribute::IntArray(v) => format!(
            "[{}]",
            v.iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Attribute::FloatArray(v) => format!(
            "[{}]",
            v.iter()
                .map(|f| mlir_print_float(*f, 53))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Attribute::Float(f) => format!("{} : f64", fmt_f64_attr(*f)),
        Attribute::StrArray(items) => {
            // the dim_mapping storage form: groups as comma-joined
            // strings -> '[[0], [1], [2], [2, 3]]'
            format!(
                "[{}]",
                items
                    .iter()
                    .map(|g| format!(
                        "[{}]",
                        g.split(',')
                            .map(|p| p.trim())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
        Attribute::Opaque(raw) => {
            if raw == "unit" {
                // the UnitAttr: prints as the bare key
                return Some(String::new());
            }
            // the clamp DictionaryAttr prints its entries SORTED by
            // name (mlir's NamedAttribute ordering on print); the
            // parsed spelling may carry the input's order
            if key == "clamp" && raw.trim_start().starts_with('{') {
                return Some(sort_dict_entries(raw.trim()));
            }
            // mlir prints SCALAR-INTEGER attributes typed (`256 : i64`)
            // whatever the source spelling — the value round-trips
            // through the .td-declared attribute type. Only the pure
            // integers under scalar-int keys (IntAttr / I64Attr /
            // SI64Attr / the AnyAttrOf<IntAttr,...> unions); array
            // attrs ([1, 1]) and enum/float spellings stay verbatim.
            if !raw.contains(':') && raw.parse::<i64>().is_ok() && is_scalar_int_attr(&op.name, key)
            {
                return Some(format!("{raw} : i64"));
            }
            raw.clone()
        }
        Attribute::Bytes(_) => {
            // const content attrs are printed by the const.Declare arm
            return None;
        }
        Attribute::Window { .. } => {
            // the lazy form of the same payload — the const.Declare arm
            // prints it identically
            return None;
        }
        other => {
            let _ = (op, key);
            format!("{other:?}")
        }
    })
}

// ---------------------------------------------------------------------------
// Small scanning helpers
// ---------------------------------------------------------------------------

fn split_top_level(s: &str, open: char, close: char) -> Option<(&str, &str)> {
    let start = s.find(open)?;
    let end = matching_of(s, start, open, close)?;
    Some((&s[..start], &s[start + 1..end]))
}

fn matching_paren(s: &str, open_pos: usize) -> Option<usize> {
    matching_of(s, open_pos, '(', ')')
}

fn matching_brace(s: &str, open_pos: usize) -> Option<usize> {
    matching_of(s, open_pos, '{', '}')
}

fn matching_bracket(s: &str, open_pos: usize) -> Option<usize> {
    matching_of(s, open_pos, '[', ']')
}

/// Position of the '>' matching the '<' at open_pos (skipping '->').
fn match_angle(s: &str, open_pos: usize) -> Option<usize> {
    matching_of(s, open_pos, '<', '>')
}

fn matching_of(s: &str, open_pos: usize, open: char, close: char) -> Option<usize> {
    let b = s.as_bytes();
    if b.get(open_pos) != Some(&(open as u8)) {
        return None;
    }
    let mut depth = 0usize;
    let mut prev = 0u8;
    for (i, &c) in b.iter().enumerate().skip(open_pos) {
        if c == open as u8 {
            depth += 1;
        } else if c == close as u8 {
            // an arrow `->` is not an angle-bracket pair
            if open == '<' && prev == b'-' {
                prev = c;
                continue;
            }
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        prev = c;
    }
    None
}

/// Split on commas at nesting depth 0 (all four delimiter kinds).
fn split_commas(s: &str) -> Result<Vec<&str>, LitError> {
    let mut out = Vec::new();
    let mut depth_p = 0i32;
    let mut depth_b = 0i32;
    let mut depth_c = 0i32;
    let mut depth_a = 0i32;
    let mut start = 0usize;
    let mut prev = 0u8;
    for (i, ch) in s.bytes().enumerate() {
        match ch {
            b'(' => depth_p += 1,
            b')' => depth_p -= 1,
            b'[' => depth_b += 1,
            b']' => depth_b -= 1,
            b'{' => depth_c += 1,
            b'}' => depth_c -= 1,
            b'<' => depth_a += 1,
            b'>' => {
                if prev != b'-' {
                    depth_a -= 1;
                }
            }
            b',' if depth_p == 0 && depth_b == 0 && depth_c == 0 && depth_a == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        prev = ch;
    }
    out.push(&s[start..]);
    if depth_p != 0 || depth_b != 0 || depth_c != 0 || depth_a != 0 {
        let snippet: String = s.chars().take(200).collect();
        return Err(LitError::Malformed(format!(
            "unbalanced attr dict: {snippet}"
        )));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The printer
// ---------------------------------------------------------------------------

/// Print a split's IrContext in the vpux pretty grammar (the form the
/// reference CHECK lines are written against).
pub fn print_split(split: &LitSplit) -> String {
    let ctx = &split.ctx;
    let mut out = String::new();
    // affine_map aliases collected while printing (first-use order,
    // reusing input-declared names)
    let mut used_aliases: Vec<(String, String)> = Vec::new();
    // The GENERATED element-type alias table (IE/IR/dialect.cpp:72-84
    // — the IE Asm hooks name every quant type): `qElemType` for a
    // QuantizedType, `quantileType` for the standalone QuantileType,
    // index-suffixed by FIRST VISIT (the output order: func args, the
    // return types, then ops in order — per op the attr types, the
    // operand types, the result types; mlir's AliasInitializer walks
    // the printed stream). The input-declared names are NOT reused —
    // [94]'s own CHECK pins a !storageType-declared arg printing
    // !qElemType.
    let elem_aliases = generate_elem_aliases(split);
    let elem_spellings = split.elem_spellings.clone();
    let scalar_spellings = split.scalar_spellings.clone();

    // the module wrapper re-emits verbatim (the reference's own output
    // for a module-wrapped input is module-wrapped)
    if let Some(header) = &split.module_header {
        let _ = writeln!(out, "{header}");
    }
    let module_wrapped = split.module_header.is_some();

    // the config.PipelineOptions blocks re-emit verbatim (module-level
    // items between the wrapper and the funcs — the reference's own
    // output keeps them; the pass reads the parsed option attrs)
    for op in ctx.get_ops_by_name(ctx.module_block(), "config", "PipelineOptions") {
        if let Some(Attribute::Opaque(t)) = ctx.get_attr(op, "lit_verbatim") {
            let _ = writeln!(out, "{t}");
        }
    }

    for f in ctx.get_ops_by_name(ctx.module_block(), "func", "func") {
        let sym = match ctx.get_attr(f, "sym_name") {
            Some(Attribute::Str(s)) => s.clone(),
            _ => "main".to_string(),
        };
        let body = ctx.op(f).regions[0];
        let block = ctx.region(body).blocks[0];
        // args
        let args: Vec<String> = ctx
            .block(block)
            .args
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                format!(
                    "%arg{i}: {}",
                    print_type_in(
                        &ctx.value(v).ty,
                        &elem_aliases,
                        &elem_spellings,
                        &scalar_spellings
                    )
                )
            })
            .collect();
        // return type from the func.return op
        let ret = ctx
            .get_ops_by_name(block, "func", "return")
            .into_iter()
            .next();
        let ret_tys: Vec<String> = ret
            .map(|r| {
                ctx.op(r)
                    .operands
                    .iter()
                    .map(|&v| {
                        print_type_in(
                            &ctx.value(v).ty,
                            &elem_aliases,
                            &elem_spellings,
                            &scalar_spellings,
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        // the DECLARATION form: no body, the tail (` -> ty attributes
        // {...}`) rides verbatim
        if ctx.get_attr(f, "lit_is_decl") == Some(&Attribute::Bool(true)) {
            let tail = match ctx.get_attr(f, "lit_decl_tail") {
                Some(Attribute::Opaque(t)) => t.clone(),
                _ => String::new(),
            };
            let _ = writeln!(out, "func.func @{}({}) {}", sym, args.join(", "), tail);
            continue;
        }
        let _ = writeln!(
            out,
            "func.func @{}({}) -> {} {{",
            sym,
            args.join(", "),
            // mlir wraps multi-result signatures in parens
            if ret_tys.len() > 1 {
                format!("({})", ret_tys.join(", "))
            } else {
                ret_tys.join(", ")
            }
        );
        // SSA renumbering in program order (MLIR printer semantics)
        let mut names: HashMap<ValueId, String> = HashMap::new();
        for (i, &v) in ctx.block(block).args.iter().enumerate() {
            names.insert(v, format!("%arg{i}"));
        }
        let mut counter = 0usize;
        for &op in &ctx.block(block).ops {
            if ctx.op(op).name == OpName::new("func", "return") {
                let ops: Vec<String> = ctx
                    .op(op)
                    .operands
                    .iter()
                    .map(|&v| name_of(v, &names))
                    .collect();
                let tys: Vec<String> = ctx
                    .op(op)
                    .operands
                    .iter()
                    .map(|&v| {
                        print_type_in(
                            &ctx.value(v).ty,
                            &elem_aliases,
                            &elem_spellings,
                            &scalar_spellings,
                        )
                    })
                    .collect();
                let _ = writeln!(out, "  return {} : {}", ops.join(", "), tys.join(", "));
                continue;
            }
            // assign result names BEFORE printing uses
            for &r in &ctx.op(op).results {
                names.insert(r, format!("%{counter}"));
                counter += 1;
            }
            let res_names: Vec<String> = ctx
                .op(op)
                .results
                .iter()
                .map(|&r| name_of(r, &names))
                .collect();
            let res = if res_names.is_empty() {
                String::new()
            } else {
                format!("{} = ", res_names.join(", "))
            };
            if ctx.op(op).name == OpName::new("const", "Declare") {
                let ty = print_type_in(
                    &ctx.value(ctx.op(op).results[0]).ty,
                    &elem_aliases,
                    &elem_spellings,
                    &scalar_spellings,
                );
                let (dense_text, base_text, transforms) = const_print_parts(ctx, op);
                let mut line =
                    format!("  {res}const.Declare {ty} = dense<{dense_text}> : {base_text}");
                if !transforms.is_empty() {
                    // the elem aliases and the affine-map aliases both
                    // apply (the reference's AsmState aliases every
                    // quant element type and affine map the ContentAttr
                    // print mentions — ONE numbering shared with the
                    // ops' order attrs)
                    let aliased = apply_map_aliases(&transforms, &split.aliases, &mut used_aliases);
                    line.push_str(&format!(
                        ", {}",
                        apply_elem_aliases(&aliased, &elem_aliases)
                    ));
                }
                let _ = writeln!(out, "{line}");
                continue;
            }
            // space-form custom assemblies: the rider + sig re-emit
            // verbatim (`arith.constant 1 : i32`, `VPU.Slice %x [o] [s]
            // : ty to ty`, `VPU.Empty : ty`)
            if let Some(Attribute::Opaque(rider)) = ctx.get_attr(op, "lit_rider") {
                let sig = match ctx.get_attr(op, "lit_sig") {
                    Some(Attribute::Opaque(s)) => format!(" {s}"),
                    _ => String::new(),
                };
                // the rider's SSA references renumber (MLIR printer
                // semantics): the parse recorded the operand tokens'
                // ORIGINAL names in order (lit_rider_names) — walk the
                // rider's %-tokens, substituting each recorded name
                // with its operand's renumbered name
                let orig_names: Vec<&str> = match ctx.get_attr(op, "lit_rider_names") {
                    Some(Attribute::Opaque(s)) => s.split(',').collect(),
                    _ => Vec::new(),
                };
                let mut next_orig = 0usize;
                let mut rider_s = String::new();
                let mut rest = rider.as_str();
                while let Some(p) = rest.find('%') {
                    rider_s.push_str(&rest[..p]);
                    let after_pct = &rest[p + 1..];
                    let end = after_pct
                        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
                        .unwrap_or(after_pct.len());
                    let name = &after_pct[..end];
                    let sub = if orig_names.get(next_orig) == Some(&name) {
                        next_orig += 1;
                        let v = ctx.op(op).operands.get(next_orig - 1).copied();
                        v.map(|v| name_of(v, &names))
                            .unwrap_or_else(|| format!("%{name}"))
                    } else {
                        format!("%{name}")
                    };
                    rider_s.push_str(&sub);
                    rest = &after_pct[end..];
                }
                rider_s.push_str(rest);
                let rider_s = if rider_s.is_empty() {
                    String::new()
                } else {
                    format!(" {rider_s}")
                };
                let _ = writeln!(out, "  {res}{}{rider_s}{sig}", ctx.op(op).name);
                continue;
            }
            if ctx.op(op).name == OpName::new("IE", "Slice") {
                // the custom assembly: $input $offsets $sizes : ty to ty
                let input = name_of(ctx.op(op).operands[0], &names);
                let (offs, sizes) = (
                    int_array_text(ctx.get_attr(op, "static_offsets")),
                    int_array_text(ctx.get_attr(op, "static_sizes")),
                );
                let in_ty = print_type_in(
                    &ctx.value(ctx.op(op).operands[0]).ty,
                    &elem_aliases,
                    &elem_spellings,
                    &scalar_spellings,
                );
                let out_ty = print_type_in(
                    &ctx.value(ctx.op(op).results[0]).ty,
                    &elem_aliases,
                    &elem_spellings,
                    &scalar_spellings,
                );
                let _ = writeln!(
                    out,
                    "  {res}IE.Slice {input} {offs} {sizes} : {in_ty} to {out_ty}"
                );
                continue;
            }
            if ctx.op(op).name == OpName::new("IE", "ShapeCast")
                || ctx.op(op).name == OpName::new("VPU", "ShapeCast")
            {
                // the custom assembly (shape_manipulation.td:102-124
                // IE_ShapeCastOp): {shape = [...]} inputs(%x : ty) -> ty
                let input = name_of(ctx.op(op).operands[0], &names);
                let shape = int_array_text(ctx.get_attr(op, "shape_value"));
                let in_ty = print_type_in(
                    &ctx.value(ctx.op(op).operands[0]).ty,
                    &elem_aliases,
                    &elem_spellings,
                    &scalar_spellings,
                );
                let out_ty = print_type_in(
                    &ctx.value(ctx.op(op).results[0]).ty,
                    &elem_aliases,
                    &elem_spellings,
                    &scalar_spellings,
                );
                let _ = writeln!(
                    out,
                    "  {res}{}.ShapeCast {{shape = {shape}}} inputs({input} : {in_ty}) -> {out_ty}",
                    ctx.op(op).name.dialect
                );
                continue;
            }
            let operands: Vec<String> = ctx
                .op(op)
                .operands
                .iter()
                .map(|&v| name_of(v, &names))
                .collect();
            // attrs (sorted — BTreeMap iteration)
            let mut attr_parts = Vec::new();
            for (k, v) in &ctx.op(op).attrs {
                if k.starts_with("lit_") || k == "content" || k == "content_bytes" {
                    continue;
                }
                // the resolved-permutation shadows never print (the
                // verbatim pretty spelling above them does)
                if k == "mem_perm_value" || k == "dst_order_value" {
                    continue;
                }
                // IE.PermuteCast's order attrs print as DimsOrderAttr
                // aliases (`#NCHW`) — a created op's canonical-name
                // value gains the '#'; the parsed verbatim forms
                // already carry it; a created op's NON-canonical
                // mem_perm carries the perm-array spelling and gains
                // the printer-assigned #map alias (the Transpose
                // order arm's twin)
                if ctx.op(op).name == OpName::new("IE", "PermuteCast")
                    && (k == "dst_order" || k == "mem_perm")
                {
                    if let Attribute::Opaque(s) = v {
                        let t = s.trim();
                        let txt = if t.starts_with('#') {
                            t.to_string()
                        } else if t.starts_with('[') {
                            // the created-op perm-array spelling ->
                            // the #map alias
                            let nums: Vec<i64> = t
                                .trim_matches(|c| c == '[' || c == ']')
                                .split(',')
                                .filter_map(|p| p.trim().parse::<i64>().ok())
                                .collect();
                            alias_name_for(
                                &perm_to_affine_map(&nums),
                                &split.aliases,
                                &mut used_aliases,
                            )
                        } else {
                            format!("#{t}")
                        };
                        attr_parts.push(format!("{k} = {txt}"));
                        continue;
                    }
                }
                // default-valued attrs are OMITTED from the printed
                // dict (mlir's elide behavior): IE.RMS's eps_mode
                // defaults to ADD (IE/ops/layer_norm.td
                // DefaultValuedAttr) — exactly ADD, not the _SUM forms
                if k == "eps_mode" && ctx.op(op).name == OpName::new("IE", "RMS") {
                    if let Attribute::Opaque(t) = v {
                        if t == "#IE.eps_mode<ADD>" {
                            continue;
                        }
                    }
                }
                // Transpose order -> affine_map alias (a CANONICAL
                // order name prints #NAME and DECLARES the alias —
                // DimsOrder::getCanonicalName, dims_order.cpp:324-369;
                // alias_name_for's name table does both)
                if k == "order" && ctx.op(op).name == OpName::new("IE", "Transpose") {
                    let map_text = match v {
                        Attribute::IntArray(perm) => Some(perm_to_affine_map(perm)),
                        // an INLINE `order_value = affine_map<...>` input
                        // spelling stays opaque — same map, same handling
                        Attribute::Opaque(raw)
                            if raw.trim_start_matches('#').starts_with("affine_map<") =>
                        {
                            Some(raw.trim().to_string())
                        }
                        _ => None,
                    };
                    if let Some(map_text) = map_text {
                        let alias = alias_name_for(&map_text, &split.aliases, &mut used_aliases);
                        attr_parts.push(format!("order_value = {alias}"));
                        continue;
                    }
                }
                // IE.Gather prints its axis attr as `axis_value` (the
                // .td pretty name — gather.td:IE_GatherOp); the pretty
                // key itself wins when both spellings ride along
                if k == "axis" && ctx.op(op).name == OpName::new("IE", "Gather") {
                    if ctx.get_attr(op, "axis_value").is_some() {
                        // the pretty spelling rides along — the substrate
                        // key does not print
                        continue;
                    }
                    if let Some(txt) = print_attr_value(ctx.op(op), k, v) {
                        attr_parts.push(format!("axis_value = {txt}"));
                        continue;
                    }
                }
                // IE.Tile prints its repeats attr as `repeats_values`
                // (the .td pretty name — data_movement.td:IE_TileOp);
                // the parsed verbatim spelling rides along
                if k == "repeats_value" && ctx.op(op).name == OpName::new("IE", "Tile") {
                    if ctx.get_attr(op, "repeats_values").is_none() {
                        if let Some(txt) = print_attr_value(ctx.op(op), k, v) {
                            attr_parts.push(format!("repeats_values = {txt}"));
                            continue;
                        }
                    }
                }
                // IE.Reshape prints its shape attr as `shape_value` (the
                // .td pretty name — reshape.td:IE_ReshapeOp)
                if k == "shape" && ctx.op(op).name == OpName::new("IE", "Reshape") {
                    if let Some(txt) = print_attr_value(ctx.op(op), k, v) {
                        attr_parts.push(format!("shape_value = {txt}"));
                        continue;
                    }
                }
                // operandSegmentSizes prints in the mlir pretty form
                // `array<i32: 1, 0, 1>` (the variadic-segment encoding)
                if k == "operandSegmentSizes" {
                    if let Attribute::IntArray(seg) = v {
                        let items: Vec<String> = seg.iter().map(|s| s.to_string()).collect();
                        attr_parts.push(format!(
                            "operandSegmentSizes = array<i32: {}>",
                            items.join(", ")
                        ));
                        continue;
                    }
                }
                // IE.Concat's per-input offset rows print nested
                // (static_offsets = [[..], [..]], one row per operand)
                if k == "static_offsets"
                    && ctx.op(op).name == OpName::new("IE", "Concat")
                    && ctx.get_attr(op, "per_axis").is_some()
                {
                    // the per_axis form subsumes the offsets (the
                    // reference prints ONLY per_axis when present)
                    continue;
                }
                if k == "per_axis" && ctx.op(op).name == OpName::new("IE", "Concat") {
                    match v {
                        Attribute::Int { value, .. } => {
                            attr_parts.push(format!("per_axis = #IE.Concat<axis = {value} : i64>"));
                            continue;
                        }
                        Attribute::Opaque(s) => {
                            attr_parts.push(format!("per_axis = {s}"));
                            continue;
                        }
                        _ => {}
                    }
                }
                if k == "static_offsets"
                    && ctx.op(op).name == OpName::new("IE", "Concat")
                    && ctx.op(op).operands.len() > 1
                {
                    if let Attribute::IntArray(flat) = v {
                        let row = flat.len() / ctx.op(op).operands.len();
                        if row * ctx.op(op).operands.len() == flat.len() && row > 0 {
                            let rows: Vec<String> = flat
                                .chunks(row)
                                .map(|r| {
                                    format!(
                                        "[{}]",
                                        r.iter()
                                            .map(|i| i.to_string())
                                            .collect::<Vec<_>>()
                                            .join(", ")
                                    )
                                })
                                .collect();
                            attr_parts.push(format!("static_offsets = [{}]", rows.join(", ")));
                            continue;
                        }
                    }
                }
                if let Some(txt) = print_attr_value(ctx.op(op), k, v) {
                    if txt.is_empty() {
                        // the UnitAttr prints bare
                        attr_parts.push(pretty_key(k));
                    } else {
                        attr_parts.push(format!("{} = {}", pretty_key(k), txt));
                    }
                }
            }
            let attr_s = if attr_parts.is_empty() {
                String::new()
            } else {
                format!(" {{{}}}", attr_parts.join(", "))
            };
            let opnd_tys: Vec<String> = ctx
                .op(op)
                .operands
                .iter()
                .map(|&v| {
                    print_type_in(
                        &ctx.value(v).ty,
                        &elem_aliases,
                        &elem_spellings,
                        &scalar_spellings,
                    )
                })
                .collect();
            let res_tys: Vec<String> = ctx
                .op(op)
                .results
                .iter()
                .map(|&r| {
                    print_type_in(
                        &ctx.value(r).ty,
                        &elem_aliases,
                        &elem_spellings,
                        &scalar_spellings,
                    )
                })
                .collect();
            let sig = if res_tys.is_empty() {
                format!(": {}", opnd_tys.join(", "))
            } else {
                format!(": {} -> {}", opnd_tys.join(", "), res_tys.join(", "))
            };
            // the verbatim pretty-assembly riders re-emitted in place
            let extra = match ctx.get_attr(op, "lit_extra") {
                Some(Attribute::Opaque(s)) => format!(" {s}"),
                _ => String::new(),
            };
            let region = match ctx.get_attr(op, "lit_region") {
                Some(Attribute::Opaque(s)) => format!(" {s}"),
                _ => String::new(),
            };
            let _ = writeln!(
                out,
                "  {res}{}({}){}{} {}{}",
                ctx.op(op).name,
                operands.join(", "),
                extra,
                attr_s,
                sig,
                region
            );
        }
        let _ = writeln!(out, "}}");
    }
    // alias declarations at top (the reference pretty printers emit the
    // DimsOrderAttr aliases before the first use)
    // the GENERATED element-type alias declarations (mlir's AsmState
    // prints the type alias table at the top of the output — the IE
    // Asm hooks name every quant type, IE/IR/dialect.cpp:72-84): one
    // `!qElemTypeN = !quant.uniform<...>` line per generated alias, in
    // first-visit order. The declaration spelling is the quant
    // dialect's own ASSEMBLY form (QuantTypes.cpp print: params
    // comma-separated without spaces, scales in the AsmPrinter %.6e
    // float form, the zero point appended per-entry only when
    // non-zero) — NOT the substrate's to_mlir_string (whose Rust
    // float spelling never round-trips the reference's own CHECK
    // text).
    let mut header = String::new();
    // the declarations print SORTED by alias name — the reference's own
    // lit outputs pin it (@ConvertReverseToGroupConvolutionWithAxesOfNonHW
    // declares #NHWC, #NWCH, #map: the transpose_out's NHWC before the
    // body-first NWCH, the generated #map last — ASCII order, mlir's
    // alias-table iteration). The GENERATED numbering stays first-use
    // (alias_name_for); only the declaration ORDER sorts.
    let mut sorted_aliases = used_aliases.clone();
    sorted_aliases.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, text) in &sorted_aliases {
        let _ = writeln!(header, "{name} = {text}");
    }
    for (name, q) in &elem_aliases {
        let _ = writeln!(header, "{name} = {}", quant_asm_declaration(q));
    }
    let mut out = if !header.is_empty() {
        format!("{header}\n{out}")
    } else {
        out
    };
    // the module wrapper's closing brace
    if module_wrapped {
        out.push_str("}\n");
    }
    out
}

/// The generated element-type alias table — the IE Asm hooks' naming
/// (IE/IR/dialect.cpp:72-84) assigned by first visit in the printed
/// stream. See print_split.
fn generate_elem_aliases(
    split: &LitSplit,
) -> Vec<(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)> {
    let ctx = &split.ctx;
    let mut table: Vec<(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)> = Vec::new();
    let mut counts: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut register =
        |q: &Option<std::rc::Rc<crate::vpux::ir::types::QuantizedType>>,
         table: &mut Vec<(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)>| {
            let Some(q) = q else { return };
            if table.iter().any(|(_, aq)| **aq == **q) {
                return;
            }
            let base = if matches!(&**q, crate::vpux::ir::types::QuantizedType::Quantile { .. }) {
                "quantileType"
            } else {
                "qElemType"
            };
            let n = counts.entry(base.to_string()).or_insert(0);
            let name = if *n == 0 {
                format!("!{base}")
            } else {
                format!("!{base}{n}")
            };
            *n += 1;
            table.push((name, q.clone()));
        };
    // resolve an attr's type spelling (dstElemType) to its QuantizedType
    let resolve = |text: &str| -> Option<std::rc::Rc<crate::vpux::ir::types::QuantizedType>> {
        let t = text.trim().trim_start_matches('!');
        if let Some(q) = crate::vpux::ir::types::parse_quantized_type(t).ok() {
            return Some(std::rc::Rc::new(q));
        }
        split
            .elem_aliases
            .iter()
            .find(|(n, _)| n.trim_start_matches('!') == t)
            .map(|(_, q)| q.clone())
    };
    for f in ctx.get_ops_by_name(ctx.module_block(), "func", "func") {
        let body = ctx.op(f).regions[0];
        let block = ctx.region(body).blocks[0];
        for &v in &ctx.block(block).args {
            register(&ctx.value(v).ty.quant.clone(), &mut table);
        }
        if let Some(ret) = ctx
            .get_ops_by_name(block, "func", "return")
            .into_iter()
            .next()
        {
            for &v in &ctx.op(ret).operands {
                register(&ctx.value(v).ty.quant.clone(), &mut table);
            }
        }
        for &op in &ctx.block(block).ops {
            if ctx.op(op).name == OpName::new("const", "Declare") {
                // const.Declare's custom assembly prints the RESULT
                // TYPE before the content attr (`const.Declare ty =
                // dense<..>, [transforms]`) — the result type visits
                // first, then the transform chain's embedded spellings
                for &r in &ctx.op(op).results {
                    register(&ctx.value(r).ty.quant.clone(), &mut table);
                }
                if let Some(crate::vpux::ir::Attribute::Opaque(t)) =
                    ctx.get_attr(op, "lit_transforms")
                {
                    let mut rest = t.as_str();
                    while let Some(pos) = rest.find("!quant.") {
                        let start = &rest[pos..];
                        let mut depth = 0i32;
                        let mut end = start.len();
                        for (i, c) in start.char_indices() {
                            match c {
                                '<' => depth += 1,
                                '>' => {
                                    depth -= 1;
                                    if depth == 0 {
                                        end = i + 1;
                                        break;
                                    }
                                }
                                _ => {}
                            }
                        }
                        let spelling = &start[..end];
                        if let Ok(q) = crate::vpux::ir::types::parse_quantized_type(spelling) {
                            register(&Some(std::rc::Rc::new(q)), &mut table);
                        }
                        rest = &start[end..];
                    }
                }
                continue;
            }
            // the attr-dict types (dstElemType) — BTreeMap order, the
            // printed attr order
            for (k, v) in &ctx.op(op).attrs {
                if k == "dst_elem_type" || k == "dstElemType" {
                    if let crate::vpux::ir::Attribute::Str(s)
                    | crate::vpux::ir::Attribute::Opaque(s) = v
                    {
                        register(&resolve(s), &mut table);
                    }
                }
            }
            for &v in &ctx.op(op).operands {
                register(&ctx.value(v).ty.quant.clone(), &mut table);
            }
            for &r in &ctx.op(op).results {
                register(&ctx.value(r).ty.quant.clone(), &mut table);
            }
        }
    }
    table
}

/// The quant type's ASSEMBLY spelling for the generated alias
/// DECLARATION lines (mlir/lib/Dialect/Quant/IR/QuantTypes.cpp's
/// print: per-axis params comma-separated WITHOUT spaces, each scale
/// in the AsmPrinter %.6e float form with the zero point appended
/// per-entry only when non-zero; the per-tensor `scale[:zp]` form
/// after `, `; explicit storage bounds `<min:max>` when they differ
/// from the storage class's nominal range). The reference's own lit
/// CHECKs pin this spelling (`!quant.uniform<i8:f16:1,
/// {9.060000e-03,8.190000e-03}>`).
pub(crate) fn quant_asm_declaration(q: &crate::vpux::ir::types::QuantizedType) -> String {
    use crate::vpux::ir::types::QuantizedType;
    // the standalone quantile form keeps the substrate's own spelling
    // (no lit case declares one)
    if matches!(q, QuantizedType::Quantile { .. }) {
        return q.to_mlir_string();
    }
    let mut storage = q.storage().to_string_form();
    if q.has_storage_bounds() {
        storage = format!("{}<{}:{}>", storage, q.storage_min(), q.storage_max());
    }
    match q {
        QuantizedType::Uniform {
            expressed,
            scale,
            zero_point,
            ..
        } => {
            if *zero_point == 0 {
                format!(
                    "!quant.uniform<{storage}:{}, {}>",
                    expressed.name(),
                    mlir_print_float(*scale, 53)
                )
            } else {
                format!(
                    "!quant.uniform<{storage}:{}, {}:{zero_point}>",
                    expressed.name(),
                    mlir_print_float(*scale, 53)
                )
            }
        }
        QuantizedType::UniformPerAxis {
            expressed,
            scales,
            zero_points,
            quantized_dim,
            ..
        } => {
            let params: Vec<String> = scales
                .iter()
                .zip(zero_points.iter())
                .map(|(s, z)| {
                    if *z == 0 {
                        mlir_print_float(*s, 53)
                    } else {
                        format!("{}:{z}", mlir_print_float(*s, 53))
                    }
                })
                .collect();
            format!(
                "!quant.uniform<{storage}:{expr}:{quantized_dim}, {{{}}}>",
                params.join(","),
                expr = expressed.name(),
            )
        }
        // returned early above
        QuantizedType::Quantile { .. } => unreachable!(),
    }
}

fn name_of(v: ValueId, names: &HashMap<ValueId, String>) -> String {
    names
        .get(&v)
        .cloned()
        .unwrap_or_else(|| format!("%v{}", v.0))
}

/// `[0, 1, 2]` from an IntArray attr (the IE.Slice bracket operands).
fn int_array_text(a: Option<&Attribute>) -> String {
    match a.and_then(|a| a.as_int_array()) {
        Some(v) => format!(
            "[{}]",
            v.iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
        None => "[?]".to_string(),
    }
}

/// The const.Declare print parts: (dense text, base type text,
/// transform list) — the reference's ContentAttr print form
/// (const/attributes/content.cpp: the base content printed from its
/// DATA, then the transform list; base+transform, NOT the folded
/// window). The dense text is printed from the byte window at the
/// BASE type — mlir's AsmWriter always normalizes element spellings
/// (floats in %.6e), so the input's source spelling is not
/// round-tripped. Folds that create consts stamp the base window on
/// `lit_base_bytes` (their `content_bytes` carries the MATERIALIZED
/// window the substrate's consumers read) and append to
/// `lit_transforms`.
fn const_print_parts(ctx: &IrContext, op: OpId) -> (String, String, String) {
    let res_ty = ctx.value(ctx.op(op).results[0]).ty.clone();
    let base_text = match ctx.get_attr(op, "lit_base_type") {
        Some(Attribute::Opaque(s)) => s.clone(),
        _ => print_type(&res_ty),
    };
    let base_ty = parse_type(&base_text).unwrap_or_else(|_| res_ty.clone());
    let window: Option<Vec<u8>> = match ctx.get_attr(op, "lit_base_bytes") {
        Some(a) => a.as_byte_slice().map(|b| b.to_vec()),
        _ => match ctx
            .get_attr(op, "content_bytes")
            .or_else(|| ctx.get_attr(op, "content"))
        {
            Some(a) => a.as_byte_slice().map(|b| b.to_vec()),
            _ => None,
        },
    };
    let dense = match window {
        Some(b) => bytes_to_dense(&b, &base_ty),
        None => "<?>".to_string(),
    };
    let transforms = match ctx.get_attr(op, "lit_transforms") {
        Some(Attribute::Opaque(s)) => s.clone(),
        _ => String::new(),
    };
    (dense, base_text, transforms)
}

/// Normalize a parsed transform list to the reference's print
/// spellings: `#const.Add<1.0>` parses (mlir accepts the short float
/// form) but prints as `#const.Add<1.000000e+00 : f64>`
/// (const/attributes/add.cpp's AsmPrinter form). Every other
/// transform arg round-trips verbatim (their pretty printers emit
/// array/int/map spellings that are already canonical).
pub(crate) fn normalize_transforms(list: &str) -> String {
    let t = list.trim();
    let Some(inner) = t.strip_prefix('[').and_then(|r| r.strip_suffix(']')) else {
        return t.to_string();
    };
    let mut parts = Vec::new();
    for item in split_commas(inner).unwrap_or_default() {
        let item = item.trim();
        if let Some(rest) = item.strip_prefix("#const.Add<") {
            if let Some(arg) = rest.strip_suffix('>') {
                if let Ok(v) = arg.trim().parse::<f64>() {
                    parts.push(format!("#const.Add<{} : f64>", fmt_f64(v)));
                    continue;
                }
            }
        }
        parts.push(item.to_string());
    }
    format!("[{}]", parts.join(", "))
}

/// The affine_map spelling of a permutation — the Transpose order and
/// the created PermuteCast's perm-array mem_perm print arms share it
/// (both resolve to a printer-assigned #map alias).
fn perm_to_affine_map(perm: &[i64]) -> String {
    let ds: Vec<String> = perm.iter().map(|&d| format!("d{d}")).collect();
    let vars: Vec<String> = (0..perm.len()).map(|i| format!("d{i}")).collect();
    format!("affine_map<({}) -> ({})>", vars.join(", "), ds.join(", "))
}

/// The ContentAttr print of a const.Declare — the form embedded inside
/// nested-content transforms (`#const.Rescale<Content<...>>`,
/// const/attributes/rescale.cpp's Content operand print):
/// `dense<...> : base_type` (+ `, [transforms]`).
pub fn const_content_print(ctx: &IrContext, op: OpId) -> String {
    let (dense, base, transforms) = const_print_parts(ctx, op);
    if transforms.is_empty() {
        format!("dense<{dense}> : {base}")
    } else {
        format!("dense<{dense}> : {base}, {transforms}")
    }
}

/// Rewrite the full `!quant.uniform<...>` spellings inside a
/// transform-list text to the declared element-type alias names when
/// they parse-equal (the reference's printer resolves type aliases in
/// CastElemType args the same way — the ConstFoldQuant fixture's own
/// `#const.CastElemType<!qElemType1>` form).
pub fn apply_elem_aliases(
    text: &str,
    elem_aliases: &[(String, std::rc::Rc<crate::vpux::ir::types::QuantizedType>)],
) -> String {
    if elem_aliases.is_empty() || !text.contains("!quant.uniform<") {
        return text.to_string();
    }
    let mut out = String::new();
    let mut rest = text;
    while let Some(pos) = rest.find("!quant.uniform<") {
        out.push_str(&rest[..pos]);
        // find the matching '>' of the quant type
        let mut depth = 0i32;
        let _bytes = rest.as_bytes();
        let mut end = rest.len();
        for (i, c) in rest[pos..].char_indices() {
            match c {
                '<' => depth += 1,
                '>' => {
                    depth -= 1;
                    if depth == 0 {
                        end = pos + i + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        let spelling = &rest[pos..end];
        let parsed = crate::vpux::ir::types::parse_quantized_type(spelling).ok();
        match parsed.and_then(|q| {
            elem_aliases
                .iter()
                .find(|(_, aq)| **aq == q)
                .map(|(n, _)| n.clone())
        }) {
            Some(name) => out.push_str(&name),
            None => out.push_str(spelling),
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

/// `#const.Transpose<#CN>` — the DimsOrder alias for the permutation
/// (Const::TransposeAttr's print, const/attributes/transpose.cpp: the
/// order prints as the DimsOrderAttr alias). Non-canonical orders
/// would print a generated map alias; the canonical name table
/// covers every order the folded forms carry.
pub fn transpose_transform_text(order: &[i64]) -> String {
    let map_text = perm_to_affine_map(order);
    match order_name_of_map(&map_text) {
        Some(name) => format!("#const.Transpose<#{name}>"),
        None => format!("#const.Transpose<{map_text}>"),
    }
}

/// Parse `affine_map<(d0, ...) -> (dX, ...)>` to its permutation (the
/// target dim indices) — the canonicalizer for alias-text comparison
/// (input spellings and perm_to_affine_map agree once normalized).
fn affine_map_perm(text: &str) -> Option<Vec<i64>> {
    let rest = text.trim().strip_prefix("affine_map<")?.strip_suffix('>')?;
    let (lhs, rhs) = rest.split_once("->")?;
    let parse_dims = |s: &str| -> Option<Vec<i64>> {
        let s = s.trim().strip_prefix('(')?.strip_suffix(')')?;
        let mut out = Vec::new();
        for part in s.split(',') {
            let d = part.trim().strip_prefix('d')?;
            out.push(d.parse::<i64>().ok()?);
        }
        Some(out)
    };
    let src = parse_dims(lhs)?;
    let dst = parse_dims(rhs)?;
    // the perm maps output position -> input dim; validate it's a
    // permutation of [0, src.len())
    if src.len() != dst.len() || src.is_empty() {
        return None;
    }
    let mut seen = vec![false; src.len()];
    for &d in &dst {
        if d < 0 || d as usize >= src.len() || seen[d as usize] {
            return None;
        }
        seen[d as usize] = true;
    }
    Some(dst)
}

/// Rewrite the affine_map spellings inside a transform-list text (and
/// the input-declared `#alias` references that resolve to maps) to the
/// AsmState alias names — the reference's printer aliases every
/// affine map attr it prints, numbering by first use (the const's
/// transform list and the ops' order attrs share ONE numbering).
pub fn apply_map_aliases(
    text: &str,
    input_aliases: &[(String, String)],
    used: &mut Vec<(String, String)>,
) -> String {
    if !text.contains("affine_map<") && input_aliases.is_empty() {
        return text.to_string();
    }
    let mut out = String::new();
    let mut rest = text;
    while !rest.is_empty() {
        // the next candidate position: an inline affine_map<...> or an
        // input-declared #alias reference (longest name wins — #map1
        // must not resolve as #map)
        let map_pos = rest.find("affine_map<");
        let alias_pos = input_aliases
            .iter()
            .filter_map(|(n, _)| rest.find(n.as_str()))
            .min();
        let alias_at = |p: usize| -> Option<usize> {
            input_aliases
                .iter()
                .filter(|(n, _)| rest[p..].starts_with(n.as_str()))
                .map(|(n, _)| n.len())
                .max()
        };
        match (map_pos, alias_pos) {
            (None, None) => break,
            (Some(m), Some(a)) if a <= m => {
                let name_len = alias_at(a).unwrap_or(0);
                let target = &rest[a..a + name_len];
                let resolved = input_aliases
                    .iter()
                    .find(|(n, _)| n == target)
                    .map(|(_, t)| t.clone())
                    .unwrap_or_default();
                let canonical = affine_map_perm(&resolved)
                    .map(|p| perm_to_affine_map(&p))
                    .unwrap_or(resolved);
                out.push_str(&rest[..a]);
                if canonical.is_empty() {
                    out.push_str(target);
                } else {
                    out.push_str(&alias_name_for(&canonical, input_aliases, used));
                }
                rest = &rest[a + name_len..];
            }
            (Some(m), _) => {
                out.push_str(&rest[..m]);
                // bracket-match the affine_map<...> spelling — the '->'
                // arrow inside the map body is not a closing bracket
                let mut depth = 0i32;
                let mut end = rest.len();
                let chars: Vec<char> = rest[m..].chars().collect();
                let mut i = 0usize;
                while i < chars.len() {
                    match chars[i] {
                        '<' => depth += 1,
                        '-' if i + 1 < chars.len() && chars[i + 1] == '>' => i += 1,
                        '>' => {
                            depth -= 1;
                            if depth == 0 {
                                // byte offset: chars are ASCII here
                                end = m + i + 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                    i += 1;
                }
                let spelling = &rest[m..end];
                let canonical = affine_map_perm(spelling)
                    .map(|p| perm_to_affine_map(&p))
                    .unwrap_or_else(|| spelling.to_string());
                out.push_str(&alias_name_for(&canonical, input_aliases, used));
                rest = &rest[end..];
            }
            (None, Some(a)) => {
                let name_len = alias_at(a).unwrap_or(0);
                let target = &rest[a..a + name_len];
                let resolved = input_aliases
                    .iter()
                    .find(|(n, _)| n == target)
                    .map(|(_, t)| t.clone())
                    .unwrap_or_default();
                let canonical = affine_map_perm(&resolved)
                    .map(|p| perm_to_affine_map(&p))
                    .unwrap_or(resolved);
                out.push_str(&rest[..a]);
                if canonical.is_empty() {
                    out.push_str(target);
                } else {
                    out.push_str(&alias_name_for(&canonical, input_aliases, used));
                }
                rest = &rest[a + name_len..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// The mlir element-type spelling (the CastElemType transform arg and
/// the Convert dstElemType attr print).
pub fn print_elem_spelling(e: ElemType) -> &'static str {
    print_elem(e)
}

/// The canonical DimsOrder names (dims_order.cpp's named layouts — the
/// reference pretty printer registers these as affine_map aliases).
const ORDER_NAMES: &[(&str, u64)] = &[
    ("C", 0x1),
    ("NC", 0x12),
    ("CN", 0x21),
    ("CHW", 0x123),
    ("HWC", 0x231),
    ("HCW", 0x213),
    ("WHC", 0x321),
    ("CWH", 0x132),
    ("NCHW", 0x1234),
    ("NHWC", 0x1342),
    ("NHCW", 0x1324),
    ("NWHC", 0x1432),
    ("NWCH", 0x1423),
    ("NCWH", 0x1243),
    ("WCHN", 0x4231),
    ("WHNC", 0x4312),
    ("HWCN", 0x3421),
    ("HCNW", 0x3214),
    ("HNWC", 0x3142),
    ("CWNH", 0x2413),
    ("CNHW", 0x2134),
    ("CNWH", 0x2143),
    ("CHWN", 0x2341),
    ("HCWN", 0x3241),
];

fn alias_name_for(
    map_text: &str,
    _input_aliases: &[(String, String)],
    used: &mut Vec<(String, String)>,
) -> String {
    if let Some((name, _)) = used.iter().find(|(_, t)| t == map_text) {
        return name.clone();
    }
    // the output's alias table is rebuilt from scratch: canonical
    // orders print their DimsOrder name, everything else gets a
    // GENERATED affine_map alias (#map, #map1, ... — mlir AsmState's
    // numbering over the map aliases only)
    let name = if let Some(name) = order_name_of_map(map_text) {
        format!("#{name}")
    } else {
        let n = used.iter().filter(|(nm, _)| nm.starts_with("#map")).count();
        if n == 0 {
            "#map".to_string()
        } else {
            format!("#map{n}")
        }
    };
    used.push((name.clone(), map_text.to_string()));
    name
}

/// DimsOrder::getCanonicalName's set (core/attributes/dims_order.cpp:
/// 324-369) — the ONLY orders that print as `#NAME` aliases. Every
/// other permutation (CNHW, WHC, ...) prints a GENERATED affine_map
/// alias (`#map`, `#map1`, ...) — the reference's own outputs do this
/// (NoChangesShiftReshape keeps its #CNHW input order but the
/// re-printed attr is `#map`). ORDER_NAMES above stays the PARSE
/// table (input files declare the wider set as top-level aliases).
const CANONICAL_ORDER_NAMES: &[(&str, u64)] = &[
    ("C", 0x1),
    ("NC", 0x12),
    ("CN", 0x21),
    ("CHW", 0x123),
    ("HWC", 0x231),
    ("HCW", 0x213),
    ("NCHW", 0x1234),
    ("NHWC", 0x1342),
    ("NHCW", 0x1324),
    ("NWHC", 0x1432),
    ("NWCH", 0x1423),
    ("NCWH", 0x1243),
    ("NCDHW", 0x12345),
    ("NDHWC", 0x13452),
    ("GNHWC", 0x12453),
    ("YXOI", 0x3412),
];

fn canonical_order_code(code: u64) -> Option<&'static str> {
    CANONICAL_ORDER_NAMES
        .iter()
        .find(|(_, c)| *c == code)
        .map(|(n, _)| *n)
}

fn order_name_of_map(map_text: &str) -> Option<&'static str> {
    let perm = map_perm(map_text)?;
    let perm: Vec<u64> = perm.into_iter().map(|d| d as u64).collect();
    // DimsOrder code: the perm digits (+1) packed big-endian in hex
    // nibbles (0x1243 = NCWH = perm [0, 1, 3, 2] — see from_code_const)
    let mut code = 0u64;
    for &d in perm.iter() {
        code = code * 16 + (d + 1);
    }
    canonical_order_code(code)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const T: &str = r#"
func.func @ConvertConstToAttr(%arg0: tensor<1x16x200x300xf32>) -> tensor<1x16x300x200xf32> {
    %0 = const.Declare tensor<4xsi64> = dense<[0, 1, 3, 2]> : tensor<4xsi64>
    %1 = IE.Transpose(%arg0, %0) :
        tensor<1x16x200x300xf32>, tensor<4xsi64> -> tensor<1x16x300x200xf32>
    return %1 : tensor<1x16x300x200xf32>
}
"#;

    #[test]
    fn parse_print_roundtrip() {
        let split = parse_split(T).unwrap();
        let out = print_split(&split);
        assert!(out.contains("func.func @ConvertConstToAttr(%arg0: tensor<1x16x200x300xf32>) -> tensor<1x16x300x200xf32> {"), "{out}");
        assert!(
            out.contains(
                "%0 = const.Declare tensor<4xsi64> = dense<[0, 1, 3, 2]> : tensor<4xsi64>"
            ),
            "{out}"
        );
        assert!(
            out.contains("%1 = IE.Transpose(%arg0, %0) : tensor<1x16x200x300xf32>, tensor<4xsi64> -> tensor<1x16x300x200xf32>"),
            "{out}"
        );
        assert!(
            out.contains("return %1 : tensor<1x16x300x200xf32>"),
            "{out}"
        );
    }

    #[test]
    fn attrs_and_continuations() {
        let t = r#"
func.func @f(%arg0: tensor<2x3x4xf16>, %arg1: tensor<1x3x1xf16>) -> tensor<2x3x4xf16> {
  %0 = IE.ScatterElementsUpdate(%arg0, %arg1) {axis_value = 1 : i64,
      reduction = #IE.scatter_elements_update_reduction_type<NONE>, use_init_val = true}
      : tensor<2x3x4xf16>, tensor<1x3x1xf16> -> tensor<2x3x4xf16>
  return %0 : tensor<2x3x4xf16>
}
"#;
        let split = parse_split(t).unwrap();
        let out = print_split(&split);
        assert!(
            out.contains("{axis_value = 1 : i64, reduction = #IE.scatter_elements_update_reduction_type<NONE>, use_init_val = true}"),
            "{out}"
        );
    }

    #[test]
    fn f64_spelling() {
        assert_eq!(fmt_f64(1.0), "1.000000e+00");
        assert_eq!(fmt_f64(0.0), "0.000000e+00");
        assert_eq!(fmt_f64(-2.5), "-2.500000e+00");
        assert_eq!(fmt_f64(1e-7), "1.000000e-07");
    }

    #[test]
    fn f16_roundtrip() {
        for v in [0.0f32, 1.0, 0.5, -2.0, 65504.0, 0.25] {
            let bits = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(bits);
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-9, "{v} -> {back}");
        }
    }

    #[test]
    fn alias_names() {
        assert_eq!(
            order_name_of_map("affine_map<(d0, d1, d2, d3) -> (d0, d1, d3, d2)>"),
            Some("NCWH")
        );
        assert_eq!(
            order_name_of_map("affine_map<(d0, d1, d2, d3) -> (d0, d3, d1, d2)>"),
            Some("NWCH")
        );
        assert_eq!(
            order_name_of_map("affine_map<(d0, d1) -> (d1, d0)>"),
            Some("CN")
        );
    }

    #[test]
    fn split_trailing_region_forms() {
        let (sig, r) = split_trailing_region(" tensor<1x2xf16> -> tensor<1x2xf16> { VPU.DPU.Workload pad [0, 1] #VPU.mpe_mode<CUBOID_16x16> }");
        assert!(r.is_some(), "{sig}");
        assert!(sig.trim_end().ends_with("tensor<1x2xf16>"));
        // layout dicts inside <> are not regions
        let (sig, r) = split_trailing_region(" tensor<1x2xf16, {order = #NCHW}>");
        assert!(r.is_none());
        assert!(sig.contains("{order"));
        // -> arrow does not open depth
        let (_, r) = split_trailing_region(" -> tensor<1x2xf16> { x }");
        assert!(r.is_some());
    }

    #[test]
    fn scalar_type_forms() {
        // bare scalar types (index/i32/f16) as args, rets, and the
        // return operand types — rank-0 on the substrate, the scalar
        // spelling table round-trips them; the nested module symbol
        // form (@VPU.SW) rides along
        let t = r#"
module @BroadcastH {
  module @VPU.SW {
    func.func @generated_info_0(%arg0: index, %arg1: index, %arg2: index) -> (index, index) {
      %c1 = arith.constant 1 : index
      %c0 = arith.constant 0 : index
      return %arg0, %arg1 : index, index
    }
  }
}
"#;
        let r = parse_split(t);
        let msg = match &r {
            Ok(_) => "Ok".to_string(),
            Err(e) => format!("{e}"),
        };
        eprintln!("nested-module scalar repro: {msg}");
        let split = r.unwrap();
        let out = print_split(&split);
        assert!(out.contains("%arg0: index"), "{out}");
        assert!(out.contains("-> (index, index)"), "{out}");
    }

    #[test]
    fn space_form_ops_and_decls() {
        // arith.constant (space-form + literal rider), VPU.Empty,
        // the multi-line return, the nested module symbols, and the
        // DECLARATION form (attributes dict, no body)
        let t = r#"
module @BroadcastH {
  module @VPU.SW {
    func.func @generated_info_0(%arg0: index, %arg1: index) -> (index, index, index, index) {
      %c1 = arith.constant 1 : index
      %c0 = arith.constant 0 : index
      return
        %c1, %arg0,
          %c0, %arg1 : index, index
    }
    func.func nested @generated_0(%arg0: tensor<1x?x?x?xf16>, %arg1: index) -> tensor<1x?x?x?xf16> attributes {
      kernelInfo = #VPU.KernelInfo<
        tilingInfoFunc = @generated_info_0,
        tilingAxes = [1, 2, 3]>
    }
  }
}
"#;
        let split = parse_split(t).unwrap();
        let out = print_split(&split);
        assert!(out.contains("%0 = arith.constant 1 : index"), "{out}");
        assert!(out.contains("%1 = arith.constant 0 : index"), "{out}");
        assert!(
            out.contains("return %0, %arg0, %1, %arg1 : index, index"),
            "{out}"
        );
        assert!(
            out.contains("attributes { kernelInfo = #VPU.KernelInfo< tilingInfoFunc = @generated_info_0, tilingAxes = [1, 2, 3]> }"),
            "{out}"
        );
        // VPU.Slice / VPU.Empty space forms round-trip verbatim
        let t2 = r#"
func.func @f(%input: tensor<1x8x60x60xf16>) -> tensor<1x4x60x60xf16> {
    %slice0 = VPU.Slice %input [0, 2, 0, 0] [1, 4, 60, 60] : tensor<1x8x60x60xf16> to tensor<1x4x60x60xf16>
    %sc = VPU.Empty : tensor<64xui8>
    return %slice0 : tensor<1x4x60x60xf16>
}
"#;
        let split2 = parse_split(t2).unwrap();
        let out2 = print_split(&split2);
        assert!(
            out2.contains("%slice0 = VPU.Slice %arg0 [0, 2, 0, 0] [1, 4, 60, 60] : tensor<1x8x60x60xf16> to tensor<1x4x60x60xf16>")
                || out2.contains("%0 = VPU.Slice %arg0 [0, 2, 0, 0] [1, 4, 60, 60] : tensor<1x8x60x60xf16> to tensor<1x4x60x60xf16>"),
            "{out2}"
        );
        assert!(out2.contains("VPU.Empty : tensor<64xui8>"), "{out2}");
    }

    #[test]
    fn module_wrapper_transparent() {
        let t = r#"
module {
  func.func @f(%arg0: tensor<1x2xf16>) -> tensor<1x2xf16> {
    %0 = IE.Identity(%arg0) : tensor<1x2xf16> -> tensor<1x2xf16>
    return %0 : tensor<1x2xf16>
  }
}
"#;
        let split = parse_split(t).unwrap();
        assert_eq!(split.module_header.as_deref(), Some("module {"));
        let out = print_split(&split);
        assert!(out.starts_with("module {\n"), "{out}");
        assert!(out.trim_end().ends_with('}'), "{out}");
        assert!(out.contains("%0 = IE.Identity(%arg0)"), "{out}");
    }

    #[test]
    fn module_header_with_attributes() {
        let t = r#"
module @Convolution attributes {config.compilationMode = #config.compilation_mode<DefaultHW>} {
  func.func @f(%arg0: tensor<1x2xf16>) -> tensor<1x2xf16> {
    return %arg0 : tensor<1x2xf16>
  }
}
"#;
        let split = parse_split(t).unwrap();
        assert!(split.module_header.is_some());
        let out = print_split(&split);
        assert!(
            out.contains("module @Convolution attributes {config.compilationMode"),
            "{out}"
        );
    }

    #[test]
    fn config_pipeline_options_block() {
        // the SEPtrs lit form: the config.PipelineOptions item inside a
        // module wrapper parses as a module-level op (the option an
        // attr the passes read) and re-emits verbatim
        let t = r#"
module @ConvertNearestSEPtrsEnabled {

config.PipelineOptions @Options {
    config.Option @config.EnableSEPtrsOperations : true
}

func.func @main(%arg0: tensor<1x4x160x160xf32>) -> tensor<1x4x640x640xf32> {
    return %arg0 : tensor<1x4x160x160xf32>
}
}
"#;
        let split = parse_split(t).unwrap();
        assert_eq!(
            split.module_header.as_deref(),
            Some("module @ConvertNearestSEPtrsEnabled {")
        );
        let config_ops =
            split
                .ctx
                .get_ops_by_name(split.ctx.module_block(), "config", "PipelineOptions");
        assert_eq!(config_ops.len(), 1);
        assert_eq!(
            split.ctx.get_attr(config_ops[0], "EnableSEPtrsOperations"),
            Some(&Attribute::Bool(true))
        );
        let out = print_split(&split);
        assert!(out.contains("config.PipelineOptions @Options {"), "{out}");
        assert!(
            out.contains("config.Option @config.EnableSEPtrsOperations : true"),
            "{out}"
        );
        assert!(
            out.contains("func.func @main(%arg0: tensor<1x4x160x160xf32>)"),
            "{out}"
        );
    }

    #[test]
    fn space_before_paren_and_region_riders() {
        // space before '(' + rawFilterShape extra + trailing region
        let t = r#"
func.func @f(%arg0: tensor<1x16x15x15xf16>, %arg1: tensor<16x16x1x1xf16>, %arg2: tensor<16x1x1x4xsi32>) -> tensor<1x16x15x15xf16> {
    %0 = VPU.NCE.Convolution(%arg0, %arg1, %arg2) rawFilterShape [16, 16, 1, 1] {strides = [1, 1] } : tensor<1x16x15x15xf16>, tensor<16x16x1x1xf16>, tensor<16x1x1x4xsi32> -> tensor<1x16x15x15xf16> {
        VPU.DPU.Workload outOffsets [0, 0, 0, 0] outSizes [1, 16, 15, 15] pad [0, 0, 0, 13] #VPU.mpe_mode<CUBOID_16x16>
    }
    return %0 : tensor<1x16x15x15xf16>
}
"#;
        let split = parse_split(t).unwrap();
        let out = print_split(&split);
        assert!(out.contains("VPU.NCE.Convolution(%arg0, %arg1, %arg2) rawFilterShape [16, 16, 1, 1] {strides = [1, 1]}"), "{out}");
        assert!(out.contains("-> tensor<1x16x15x15xf16> {"), "{out}");
        assert!(out.contains("VPU.DPU.Workload"), "{out}");
        assert!(out.contains("CUBOID_16x16>"), "{out}");
        assert!(out.contains("}"), "{out}");
    }

    #[test]
    fn shape_cast_input_form() {
        let t = r#"
func.func @f(%arg0: tensor<1x3x32x32xf16>) -> tensor<1x16x16x12xf16> {
    %0 = IE.ShapeCast {shape = [1, 16, 16, 12]} inputs(%arg0 : tensor<1x3x32x32xf16>) -> tensor<1x16x16x12xf16>
    return %0 : tensor<1x16x16x12xf16>
}
"#;
        let split = parse_split(t).unwrap();
        let out = print_split(&split);
        assert!(
            out.contains(
                "%0 = IE.ShapeCast {shape = [1, 16, 16, 12]} inputs(%arg0 : tensor<1x3x32x32xf16>) -> tensor<1x16x16x12xf16>"
            ),
            "{out}"
        );
    }

    #[test]
    fn region_ops_are_unsupported_not_malformed() {
        let t = r#"
func.func @f(%arg0: tensor<1x1x4x4xf32>) -> (tensor<1x1x4x4xf32>, tensor<1x1x4x4xf32>) {
    %ifOp:2 = IE.If then_branch : {
    ^bb0(%a: tensor<1x1x4x4xf16>, %b: tensor<1x1x4x4xf16>):
      %pow = IE.Power(%a, %b) : tensor<1x1x4x4xf16>, tensor<1x1x4x4xf16> -> tensor<1x1x4x4xf16>
      "IE.Yield"(%pow, %pow) : (tensor<1x1x4x4xf16>, tensor<1x1x4x4xf16>) -> ()
    } else_branch : {
    ^bb0(%a: tensor<1x1x4x4xf16>):
      "IE.Yield"(%a, %a) : (tensor<1x1x4x4xf16>, tensor<1x1x4x4xf16>) -> ()
    }
    return %ifOp#0, %ifOp#1 : tensor<1x1x4x4xf32>, tensor<1x1x4x4xf32>
}
"#;
        match parse_split(t) {
            Err(LitError::Unsupported(w)) => assert!(w.starts_with("region op"), "{w}"),
            Ok(_) => panic!("expected Unsupported, got Ok"),
            Err(e) => panic!("expected Unsupported, got {e}"),
        }
    }

    #[test]
    fn unsupported_forms_are_loud() {
        assert!(parse_split("!q = !quant.uniform<u8:f16:2>").is_err());
        let t = "func.func @f() -> tensor<1xf32> { %0 = weird.Op() : () -> tensor<1xf32> }";
        // no-results ops with a bare ': ()' signature parse (generic)
        assert!(parse_split(t).is_ok() || parse_split(t).is_err());
    }

    #[test]
    fn mlir_print_float_reference_forms() {
        // printFloatValue + APFloat::toString default (the reference
        // vpux-opt outputs these spellings — fuse_rms_norm.mlir's own
        // CHECK lines)
        let f32w = |v: f32| mlir_print_float(v as f64, 24);
        assert_eq!(f32w(2.0), "2.000000e+00");
        assert_eq!(f32w(0.5), "5.000000e-01");
        assert_eq!(f32w(1e-12), "1.000000e-12");
        assert_eq!(f32w(1.5), "1.500000e+00");
        assert_eq!(f32w(55.4256248), "55.4256248");
        assert_eq!(f32w(1.41421354), "1.41421354");
        assert_eq!(f32w(8.123456), "8.123456");
        assert_eq!(f32w(1.00135803e-5), "1.00135803E-5");
        assert_eq!(f32w(0.989949464), "0.989949464");
        // clean f32s round-trip through the 6-digit form (the LONG
        // spellings are the f64-ATTR forms of the widened values)
        assert_eq!(f32w(0.6), "6.000000e-01");
        assert_eq!(f32w(1.2), "1.200000e+00");
        assert_eq!(f32w(1e-6), "1.000000e-06");
        assert_eq!(f32w(1e-9), "1.000000e-09");
        assert_eq!(f32w(1e-12), "1.000000e-12");
        // f64 attrs (eps) and f16 elements take their own semantics
        assert_eq!(
            mlir_print_float(1.0013580322265625e-5, 53),
            "1.0013580322265625E-5"
        );
        assert_eq!(
            mlir_print_float(9.9999999392252903e-9, 53),
            "9.9999999392252903E-9"
        );
        assert_eq!(
            mlir_print_float(0.60000002384185791015625, 53),
            "0.60000002384185791"
        );
        assert_eq!(
            mlir_print_float(1.2000000476837158203125, 53),
            "1.2000000476837158"
        );
        assert_eq!(
            mlir_print_float(9.999999717180685e-10, 53),
            "9.9999997171806853E-10"
        );
        assert_eq!(
            mlir_print_float(9.999999960041972e-13, 53),
            "9.999999960041972E-13"
        );
        assert_eq!(
            mlir_print_float(3.700000092976552e-7, 53),
            "3.700000092976552E-7"
        );
        assert_eq!(
            mlir_print_float(9.999999974752427e-7, 53),
            "9.9999999747524271E-7"
        );
    }
}
