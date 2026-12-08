//! The YAML subset profile files are written in: block mappings, block sequences, one-line `[..]` lists of scalars,
//! and plain or quoted scalars. Anchors, aliases, tags, block scalars, flow mappings and further documents are
//! refused, so a shared file cannot expand into more than it says.

use serde_json::{Map, Number, Value};

const MAX_BYTES: usize = 64 * 1024;
const MAX_DEPTH: usize = 6;

struct Line<'a> {
    number: usize,
    indent: usize,
    text: &'a str,
}

pub(crate) fn parse(source: &str) -> Result<Value, String> {
    if source.len() > MAX_BYTES {
        return Err(format!("a profile is at most {MAX_BYTES} bytes"));
    }
    let lines = lines(source)?;
    let mut at = 0;
    let value = block(&lines, &mut at, 0)?;
    match lines.get(at) {
        Some(line) => Err(refused(line, "unexpected indentation")),
        None => Ok(value),
    }
}

fn refused(line: &Line<'_>, why: &str) -> String {
    format!("line {}: {why}", line.number)
}

/// The significant lines; `- key: value` becomes a `-` line and the entry two columns further in.
fn lines(source: &str) -> Result<Vec<Line<'_>>, String> {
    let mut out = Vec::new();
    for (index, raw) in source.lines().enumerate() {
        let number = index + 1;
        let body = raw.trim_start_matches(' ');
        let indent = raw.len() - body.len();
        let text = without_comment(body).trim_end();
        if text.is_empty() {
            continue;
        }
        if text.starts_with('\t') {
            return Err(format!("line {number}: tabs cannot indent"));
        }
        match text.strip_prefix("- ").filter(|item| split_entry(item).is_some()) {
            Some(item) => {
                out.push(Line { number, indent, text: "-" });
                out.push(Line { number, indent: indent + 2, text: item });
            }
            None => out.push(Line { number, indent, text }),
        }
    }
    Ok(out)
}

fn without_comment(text: &str) -> &str {
    let mut quote = None;
    let mut previous = ' ';
    for (at, c) in text.char_indices() {
        if quote.is_none() && c == '#' && previous == ' ' {
            return &text[..at];
        }
        quote = match quote {
            Some(open) => (c != open).then_some(open),
            None => ['"', '\''].contains(&c).then_some(c),
        };
        previous = c;
    }
    text
}

fn block(lines: &[Line<'_>], at: &mut usize, depth: usize) -> Result<Value, String> {
    let first = lines.get(*at).ok_or("the profile is empty")?;
    if depth > MAX_DEPTH {
        return Err(refused(first, "nested too deeply"));
    }
    if first.text == "-" || first.text.starts_with("- ") {
        sequence(lines, at, depth)
    } else {
        mapping(lines, at, depth)
    }
}

fn sequence(lines: &[Line<'_>], at: &mut usize, depth: usize) -> Result<Value, String> {
    let indent = lines[*at].indent;
    let mut items = Vec::new();
    while let Some(line) = lines.get(*at).filter(|line| line.indent == indent && line.text.starts_with('-')) {
        *at += 1;
        match line.text.strip_prefix("- ") {
            Some(item) => items.push(inline(item).map_err(|why| refused(line, why))?),
            None if line.text == "-" => items.push(nested(lines, at, (indent, depth))?),
            None => return Err(refused(line, "a list item is `- value`")),
        }
    }
    Ok(Value::Array(items))
}

fn mapping(lines: &[Line<'_>], at: &mut usize, depth: usize) -> Result<Value, String> {
    let indent = lines[*at].indent;
    let mut map = Map::new();
    while let Some(line) = lines.get(*at).filter(|line| line.indent == indent) {
        let (key, rest) = split_entry(line.text).ok_or_else(|| refused(line, "expected `key: value`"))?;
        *at += 1;
        let value = match rest {
            "" => nested(lines, at, (indent, depth))?,
            scalar => inline(scalar).map_err(|why| refused(line, why))?,
        };
        if map.insert(key.to_owned(), value).is_some() {
            return Err(refused(line, "duplicate key"));
        }
    }
    Ok(Value::Object(map))
}

/// The block under a key or a `-`, which must be indented further than it.
fn nested(lines: &[Line<'_>], at: &mut usize, (indent, depth): (usize, usize)) -> Result<Value, String> {
    match lines.get(*at) {
        Some(line) if line.indent > indent => block(lines, at, depth + 1),
        Some(line) => Err(refused(line, "expected an indented block above this line")),
        None => Err("a key at the end of the profile has no value".to_owned()),
    }
}

fn split_entry(text: &str) -> Option<(&str, &str)> {
    let (key, rest) = text.split_once(':')?;
    let named = !key.is_empty() && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    (named && (rest.is_empty() || rest.starts_with(' '))).then(|| (key, rest.trim()))
}

fn inline(text: &str) -> Result<Value, &'static str> {
    match text.strip_prefix('[') {
        Some(rest) => {
            let body = rest.strip_suffix(']').ok_or("a `[` list ends on its own line")?.trim();
            if body.is_empty() {
                return Ok(Value::Array(Vec::new()));
            }
            body.split(',').map(|item| scalar(item.trim())).collect::<Result<_, _>>().map(Value::Array)
        }
        None => scalar(text),
    }
}

fn quoted(text: &str, quote: char) -> Result<Value, &'static str> {
    let body = text[1..].strip_suffix(quote).ok_or("unterminated quote")?;
    let plain = !body.contains(quote) && !body.contains('\\');
    plain.then(|| Value::String(body.to_owned())).ok_or("quotes and escapes inside a string")
}

fn scalar(text: &str) -> Result<Value, &'static str> {
    if let Some(quote) = text.chars().next().filter(|c| ['"', '\''].contains(c)) {
        return quoted(text, quote);
    }
    match text {
        "" => Err("empty value"),
        "true" => Ok(Value::Bool(true)),
        "false" => Ok(Value::Bool(false)),
        "null" | "~" => Ok(Value::Null),
        _ if text.starts_with(['&', '*', '!', '|', '>', '{', '[', '%', '@', '`']) => Err("unsupported YAML syntax"),
        _ => Ok(number(text).unwrap_or_else(|| Value::String(text.to_owned()))),
    }
}

fn number(text: &str) -> Option<Value> {
    if let Ok(whole) = text.parse::<u64>() {
        return Some(Value::Number(whole.into()));
    }
    if let Ok(whole) = text.parse::<i64>() {
        return Some(Value::Number(whole.into()));
    }
    let digits = text.bytes().all(|b| b.is_ascii_digit() || b"+-.eE".contains(&b));
    digits.then(|| text.parse::<f64>().ok().and_then(Number::from_f64).map(Value::Number)).flatten()
}

#[cfg(test)]
mod tests {
    use super::parse;
    use serde_json::json;

    #[test]
    fn mappings_lists_comments_and_scalars_read_as_yaml_reads_them() {
        let text = "# head\nid: a-b # tail\nn: 7\nf: 0.5\non: true\nnone: null\nq: \"x # y\"\n\
                    list:\n  - name: one\n    n: 1\n  - name: two\n    n: 2\nflat: [1, 2]\nplain:\n  - 3\n";
        let want = json!({"id": "a-b", "n": 7, "f": 0.5, "on": true, "none": null, "q": "x # y",
            "list": [{"name": "one", "n": 1}, {"name": "two", "n": 2}], "flat": [1, 2], "plain": [3]});
        assert_eq!(parse(text).unwrap(), want);
    }

    #[test]
    fn anything_that_expands_or_is_ambiguous_is_refused() {
        for text in [
            "a: &x 1\n",
            "a: *x\n",
            "a: !!str 1\n",
            "a: |\n  text\n",
            "a: {b: 1}\n",
            "---\na: 1\n",
            "a: 1\na: 2\n",
            "a:\n",
            "a: 1\n  b: 2\n",
            "a: \"x\\n\"\n",
            "",
        ] {
            assert!(parse(text).is_err(), "{text:?}");
        }
        assert!(parse(&"#\n".repeat(40_000)).is_err());
    }
}
