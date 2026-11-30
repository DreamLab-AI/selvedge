//! Canonical JSON: sorted keys, two-space indent, trailing newline.
//!
//! Keys are sorted here explicitly, by byte order of their UTF-8, rather than
//! relying on `serde_json::Map`, whose order depends on whether some other
//! crate in the build enabled `serde_json/preserve_order`.
//!
//! Strings have exactly one encoding, independent of any Unicode table:
//! `"` and `\` are escaped with a backslash, every other code point in
//! U+0020 to U+007E is written as itself, and every other code point is
//! written as `\u` and four lowercase hex digits per UTF-16 code unit, with
//! a surrogate pair above the Basic Multilingual Plane. There are no short
//! escapes such as `\n`. The text is therefore printable ASCII, safe to show
//! on a terminal, the same whichever compiler built this crate, and still
//! parses back to the same strings.

use serde_json::Value;

/// The canonical text would exceed its cap; it had reached at least this
/// many bytes when measuring stopped.
#[derive(Debug)]
pub(crate) struct Exceeded(pub(crate) usize);

/// Renders `value` canonically, without a size cap.
pub(crate) fn to_string(value: &Value) -> String {
    to_string_capped(value, u64::MAX).unwrap_or_default()
}

/// Renders `value` canonically, failing if the text would exceed `cap`
/// bytes. A first pass measures the text, stopping as soon as it passes
/// the cap, so the output is allocated once at its exact size and nothing
/// is allocated for text that would be refused.
pub(crate) fn to_string_capped(value: &Value, cap: u64) -> Result<String, Exceeded> {
    let cap = usize::try_from(cap).unwrap_or(usize::MAX);
    let mut measure = Writer { out: Count(0), cap };
    measure.value(value, 0)?;
    measure.out.push('\n');
    measure.check()?;
    let mut writer = Writer {
        out: String::with_capacity(measure.out.0),
        cap,
    };
    writer.value(value, 0)?;
    writer.out.push('\n');
    Ok(writer.out)
}

/// Where canonical text goes: a string, or a byte count.
trait Out {
    fn push(&mut self, c: char);
    fn push_str(&mut self, text: &str);
    fn len(&self) -> usize;
}

impl Out for String {
    fn push(&mut self, c: char) {
        String::push(self, c);
    }
    fn push_str(&mut self, text: &str) {
        String::push_str(self, text);
    }
    fn len(&self) -> usize {
        String::len(self)
    }
}

/// Counts the bytes that would be written.
struct Count(usize);

impl Out for Count {
    fn push(&mut self, c: char) {
        self.0 = self.0.saturating_add(c.len_utf8());
    }
    fn push_str(&mut self, text: &str) {
        self.0 = self.0.saturating_add(text.len());
    }
    fn len(&self) -> usize {
        self.0
    }
}

const HEX: &[u8; 16] = b"0123456789abcdef";

struct Writer<O> {
    out: O,
    cap: usize,
}

impl<O: Out> Writer<O> {
    fn check(&self) -> Result<(), Exceeded> {
        if self.out.len() > self.cap {
            Err(Exceeded(self.out.len()))
        } else {
            Ok(())
        }
    }

    fn indent(&mut self, depth: usize) {
        for _ in 0..depth {
            self.out.push_str("  ");
        }
    }

    /// Writes a `\uXXXX` escape for one UTF-16 code unit.
    fn unit(&mut self, unit: u16) {
        self.out.push_str("\\u");
        for shift in [12u16, 8, 4, 0] {
            let nibble = usize::from(unit.checked_shr(u32::from(shift)).unwrap_or(0) & 0xf);
            self.out
                .push(char::from(HEX.get(nibble).copied().unwrap_or(b'0')));
        }
    }

    fn string(&mut self, text: &str) -> Result<(), Exceeded> {
        self.out.push('"');
        for c in text.chars() {
            match c {
                '"' => self.out.push_str("\\\""),
                '\\' => self.out.push_str("\\\\"),
                ' '..='~' => self.out.push(c),
                c => {
                    let mut units = [0u16; 2];
                    for &mut unit in c.encode_utf16(&mut units) {
                        self.unit(unit);
                    }
                }
            }
        }
        self.out.push('"');
        self.check()
    }

    fn value(&mut self, value: &Value, depth: usize) -> Result<(), Exceeded> {
        let inner = depth.saturating_add(1);
        match value {
            Value::Null => self.out.push_str("null"),
            Value::Bool(b) => self.out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => self.out.push_str(&n.to_string()),
            Value::String(s) => self.string(s)?,
            Value::Array(items) if items.is_empty() => self.out.push_str("[]"),
            Value::Array(items) => {
                self.out.push_str("[\n");
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(",\n");
                    }
                    self.indent(inner);
                    self.value(item, inner)?;
                }
                self.out.push('\n');
                self.indent(depth);
                self.out.push(']');
            }
            Value::Object(map) if map.is_empty() => self.out.push_str("{}"),
            Value::Object(map) => {
                let mut entries: Vec<(&String, &Value)> = map.iter().collect();
                entries.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
                self.out.push_str("{\n");
                for (i, (key, item)) in entries.into_iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(",\n");
                    }
                    self.indent(inner);
                    self.string(key)?;
                    self.out.push_str(": ");
                    self.value(item, inner)?;
                }
                self.out.push('\n');
                self.indent(depth);
                self.out.push('}');
            }
        }
        self.check()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorts_keys_and_escapes_controls() {
        let value = serde_json::json!({"b": [1, {"z": null, "a": "q\"\\\u{1}\n"}], "a": {}});
        let text = to_string(&value);
        assert_eq!(
            text,
            "{\n  \"a\": {},\n  \"b\": [\n    1,\n    {\n      \"a\": \"q\\\"\\\\\\u0001\\u000a\",\n      \"z\": null\n    }\n  ]\n}\n"
        );
        let back: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        assert_eq!(back, value);
    }

    #[test]
    fn every_code_point_outside_printable_ascii_has_one_escape() {
        let hostile = "a\u{0}\t\u{1b}[2J\u{7f}\u{9b}\u{e9}\u{202e}\u{378}\u{e000}\u{1f600}~ ";
        let value = Value::String(hostile.to_string());
        let text = to_string(&value);
        assert_eq!(
            text,
            "\"a\\u0000\\u0009\\u001b[2J\\u007f\\u009b\\u00e9\\u202e\\u0378\\ue000\\ud83d\\ude00~ \"\n"
        );
        assert!(text
            .bytes()
            .all(|b| b == b'\n' || (b' '..=b'~').contains(&b)));
        let back: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        assert_eq!(back, value);
    }

    fn full_len(len: u64) -> usize {
        usize::try_from(len).unwrap_or(usize::MAX)
    }

    #[test]
    fn the_capped_writer_stops_at_its_cap() {
        let value = serde_json::json!({"k": "x".repeat(100)});
        let full = to_string(&value);
        let len = u64::try_from(full.len()).unwrap_or(u64::MAX);
        assert_eq!(to_string_capped(&value, len).ok(), Some(full));
        let short = to_string_capped(&value, len.saturating_sub(1)).err();
        assert_eq!(short.map(|e| e.0), Some(full_len(len)));
        let early = to_string_capped(&value, 10).err().map(|e| e.0);
        assert!(
            early.is_some_and(|n| n > 10 && n < full_len(len)),
            "{early:?}"
        );
    }
}
