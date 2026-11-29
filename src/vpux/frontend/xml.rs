//! A minimal XML parser for the OV IR `.xml` documents (wave 2).
//!
//! The reference parses the model XML with **pugixml** (`parse_default`,
//! utf-8) on both sides of the wire:
//! - the compiler-side reader: `npu_compiler/src/vpux_compiler/src/frontend/
//!   xml_deserializer.cpp:223-227` (`pugi::xml_document::load_buffer`,
//!   `parse_default`, `encoding_utf8`) and
//! - the OV-core IR reader it delegates to: `ov::util::XmlDeserializer`
//!   (ov-src `src/core/xml_util/src/xml_deserialize_util.cpp`, pugixml
//!   throughout).
//!
//! pugixml is third-party infrastructure (like rustc/libc in the plan's
//! trusted-infrastructure rule), NOT part of npu_compiler — so it is not
//! 1:1-translated; this module provides the subset of its DOM the IR format
//! exercises: elements with ordered attributes, nested children, and text
//! content (`<dim>4</dim>`). XML declarations (`<?xml ...?>`), comments and
//! CDATA-free text are handled; entity decoding covers the five predefined
//! XML entities (pugixml decode_default).

use std::fmt;

/// A pugixml `xml_node` subset: element name, ordered attributes, children,
/// and accumulated text content.
#[derive(Clone, Debug, Default)]
pub struct XmlNode {
    pub name: String,
    pub attrs: Vec<(String, String)>,
    pub children: Vec<XmlNode>,
    pub text: String,
}

impl XmlNode {
    /// pugixml `node.attribute(name).value()` — empty string when absent.
    pub fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    /// pugixml `node.child(name)` — first matching child element.
    pub fn child(&self, name: &str) -> Option<&XmlNode> {
        self.children.iter().find(|c| c.name == name)
    }

    /// pugixml node iteration filtered by name (`FOREACH_CHILD(node, parent,
    /// "layer")` in xml_deserialize_util.cpp — document order).
    pub fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a XmlNode> {
        self.children.iter().filter(move |c| c.name == name)
    }

    /// `pugixml::get_str_attr` equivalent (xml_parse_utils.hpp): attribute
    /// or default.
    pub fn str_attr_or<'a>(&'a self, name: &str, default: &'a str) -> &'a str {
        self.attr(name).unwrap_or(default)
    }
}

#[derive(Debug)]
pub struct XmlError(pub String);

impl fmt::Display for XmlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "xml parse error: {}", self.0)
    }
}

fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn err(&self, msg: &str) -> XmlError {
        XmlError(format!("{msg} at byte {}", self.i))
    }

    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn starts_with(&self, s: &str) -> bool {
        self.b[self.i..].starts_with(s.as_bytes())
    }

    /// Read until `stop`; returns the raw slice (attributes may contain
    /// quoted `>`? no — the IR format never does; '>' is a safe terminator).
    fn read_until(&mut self, stop: u8) -> Result<&'a [u8], XmlError> {
        let start = self.i;
        while self.i < self.b.len() && self.b[self.i] != stop {
            self.i += 1;
        }
        if self.i >= self.b.len() {
            return Err(self.err("unterminated"));
        }
        Ok(&self.b[start..self.i])
    }

    fn parse_name(&mut self) -> Result<&'a [u8], XmlError> {
        let start = self.i;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c.is_ascii_alphanumeric() || c == b'_' || c == b'-' || c == b'.' || c == b':' {
                self.i += 1;
            } else {
                break;
            }
        }
        if self.i == start {
            return Err(self.err("expected a name"));
        }
        Ok(&self.b[start..self.i])
    }

    fn parse_attributes(&mut self) -> Result<Vec<(String, String)>, XmlError> {
        let mut attrs = Vec::new();
        loop {
            self.skip_ws();
            if self.i < self.b.len() && (self.b[self.i] == b'?' || self.b[self.i] == b'/') {
                return Ok(attrs);
            }
            if self.i < self.b.len() && self.b[self.i] == b'>' {
                return Ok(attrs);
            }
            let name = self.parse_name()?;
            self.skip_ws();
            if self.i >= self.b.len() || self.b[self.i] != b'=' {
                return Err(self.err("expected '=' in attribute"));
            }
            self.i += 1;
            self.skip_ws();
            if self.i >= self.b.len() || (self.b[self.i] != b'"' && self.b[self.i] != b'\'') {
                return Err(self.err("expected quoted attribute value"));
            }
            let quote = self.b[self.i];
            self.i += 1;
            let value = self.read_until(quote)?;
            self.i += 1; // closing quote
            attrs.push((
                String::from_utf8_lossy(name).into_owned(),
                decode_entities(&String::from_utf8_lossy(value)),
            ));
        }
    }

    fn parse_element(&mut self, parent: &mut XmlNode) -> Result<(), XmlError> {
        // '<' already consumed by the caller; handle declarations, comments
        // and CDATA before treating as an element.
        if self.starts_with("?") {
            // <?xml ... ?> — pugixml parse_default keeps the declaration out
            // of the tree.
            self.i += 1;
            self.read_until(b'?')?;
            self.i += 1; // '?'
            if self.i >= self.b.len() || self.b[self.i] != b'>' {
                return Err(self.err("expected '?>'"));
            }
            self.i += 1;
            return Ok(());
        }
        if self.starts_with("!--") {
            self.i += 3;
            while self.i < self.b.len() && !self.starts_with("-->") {
                self.i += 1;
            }
            if self.i >= self.b.len() {
                return Err(self.err("unterminated comment"));
            }
            self.i += 3;
            return Ok(());
        }
        if self.starts_with("![CDATA[") {
            self.i += 8;
            let text = self.read_until_discard(&[b']', b']', b'>'])?;
            parent.text.push_str(&text);
            return Ok(());
        }
        if self.starts_with("!") {
            // DOCTYPE and friends — not present in the IR format; skip to
            // the matching '>'.
            self.i += 1;
            self.read_until(b'>')?;
            self.i += 1;
            return Ok(());
        }

        let name = self.parse_name()?;
        let attrs = self.parse_attributes()?;
        let mut node = XmlNode {
            name: String::from_utf8_lossy(name).into_owned(),
            attrs,
            ..Default::default()
        };

        self.skip_ws();
        if self.i < self.b.len() && self.b[self.i] == b'/' {
            // self-closing <tag ... />
            self.i += 1;
            if self.i >= self.b.len() || self.b[self.i] != b'>' {
                return Err(self.err("expected '>' after '/'"));
            }
            self.i += 1;
            parent.children.push(node);
            return Ok(());
        }
        if self.i >= self.b.len() || self.b[self.i] != b'>' {
            return Err(self.err("expected '>'"));
        }
        self.i += 1;

        // content: text + children until the matching close tag
        let close = format!("</{}", String::from_utf8_lossy(name));
        loop {
            if self.i >= self.b.len() {
                return Err(self.err("unterminated element"));
            }
            if self.starts_with(&close) {
                // skip to '>'
                self.read_until(b'>')?;
                self.i += 1;
                break;
            }
            if self.b[self.i] == b'<' {
                self.i += 1;
                self.parse_element(&mut node)?;
            } else {
                let text = self.read_until_text_boundary();
                node.text
                    .push_str(&decode_entities(&String::from_utf8_lossy(text)));
            }
        }
        // pugixml keeps whitespace-only text; the IR reader trims when
        // converting dims (stringstream >>), so store raw and trim at use.
        parent.children.push(node);
        Ok(())
    }

    fn read_until_discard(&mut self, pat: &[u8]) -> Result<String, XmlError> {
        let start = self.i;
        while self.i < self.b.len() && !self.b[self.i..].starts_with(pat) {
            self.i += 1;
        }
        if self.i >= self.b.len() {
            return Err(self.err("unterminated section"));
        }
        let s = String::from_utf8_lossy(&self.b[start..self.i]).into_owned();
        self.i += pat.len();
        Ok(s)
    }

    fn read_until_text_boundary(&mut self) -> &'a [u8] {
        let start = self.i;
        while self.i < self.b.len() && self.b[self.i] != b'<' {
            self.i += 1;
        }
        &self.b[start..self.i]
    }
}

/// Parse a document and return the root element (`doc.document_element()`,
/// xml_deserializer.cpp:227).
pub fn parse_document(bytes: &[u8]) -> Result<XmlNode, XmlError> {
    let mut root = XmlNode::default();
    let mut p = Parser { b: bytes, i: 0 };
    loop {
        p.skip_ws();
        if p.i >= p.b.len() {
            break;
        }
        if p.b[p.i] == b'<' {
            p.i += 1;
            p.parse_element(&mut root)?;
        } else {
            // pugixml allows a single top-level text run; the IR has none.
            let text = p.read_until_text_boundary();
            if !text.iter().all(|c| c.is_ascii_whitespace()) {
                return Err(p.err("unexpected text outside the root element"));
            }
        }
    }
    root.children
        .into_iter()
        .next()
        .ok_or_else(|| XmlError("empty document".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_ir_shape() {
        // The zattn-m4 corpus xml, reduced to its skeleton.
        let doc = br#"<?xml version="1.0"?>
<net name="Model0" version="11">
	<layers>
		<layer id="1" name="Constant_2" type="Const" version="opset1">
			<data element_type="f16" shape="128, 8" offset="0" size="2048" />
			<output>
				<port id="0" precision="FP16">
					<dim>128</dim>
					<dim>8</dim>
				</port>
			</output>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="2" to-port="0" />
	</edges>
	<rt_info />
</net>
"#;
        let root = parse_document(doc).unwrap();
        assert_eq!(root.name, "net");
        assert_eq!(root.attr("name"), Some("Model0"));
        assert_eq!(root.attr("version"), Some("11"));
        let layer = root
            .child("layers")
            .unwrap()
            .children_named("layer")
            .next()
            .unwrap();
        assert_eq!(layer.attr("type"), Some("Const"));
        let data = layer.child("data").unwrap();
        assert_eq!(data.attr("element_type"), Some("f16"));
        assert_eq!(data.attr("shape"), Some("128, 8"));
        let port = layer.child("output").unwrap().child("port").unwrap();
        assert_eq!(port.attr("precision"), Some("FP16"));
        let dims: Vec<&str> = port.children_named("dim").map(|d| d.text.trim()).collect();
        assert_eq!(dims, vec!["128", "8"]);
        // attribute order is preserved (document order)
        let data_attr_names: Vec<&str> = data.attrs.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(
            data_attr_names,
            vec!["element_type", "shape", "offset", "size"]
        );
    }

    #[test]
    fn entities_and_comments() {
        let doc = b"<net><!-- c --><a v=\"x&amp;y\"/></net>";
        let root = parse_document(doc).unwrap();
        let a = root.children[0].clone();
        assert_eq!(a.attr("v"), Some("x&y"));
    }
}
