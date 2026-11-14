//! `Json`, the JSON value of the prompt that keeps the client's key order (with JSON Schema keyword order for tool
//! schemas), its serde reading and writing, and the Python string and float rules the template filters need
//! (`isspace`, `strip`, `repr(float)`).

use super::{
    Deserialize, Json, MapAccess, Plain, SeqAccess, Serialize, SerializeMap, SerializeSeq, Serializer, Value, Visitor,
    fmt,
};

impl Json {
    pub fn object<const N: usize>(fields: [(&str, Json); N]) -> Self {
        Self::Object(fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
    }

    pub fn str(value: &str) -> Self {
        Self::String(value.to_owned())
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Self::Object(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// From a `serde_json::Value`: keys come out in the order the value holds them (insertion order with
    /// `preserve_order`, which this crate declares; sorted otherwise).
    pub fn from_value(value: &Plain) -> Self {
        match value {
            Plain::Null => Self::Null,
            Plain::Bool(b) => Self::Bool(*b),
            Plain::Number(n) => Self::Number(n.clone()),
            Plain::String(s) => Self::String(s.clone()),
            Plain::Array(items) => Self::Array(items.iter().map(Self::from_value).collect()),
            Plain::Object(fields) => Self::Object(
                fields
                    .iter()
                    .map(|(k, v)| (k.clone(), Self::from_value(v)))
                    .collect(),
            ),
        }
    }

    /// Like [`Json::from_value`], but every object that has a `"type"` key is ordered the way JSON Schema is
    /// conventionally written (see [`schema_order`]). It was written for a `serde_json::Value` that had sorted the
    /// client's keys away; the value now keeps them, so this only differs from the client's order for a schema object
    /// that was not written in that convention (none of the 281 schemas in the repository's fixtures: Codex, Claude
    /// Code and the tool corpus). Objects without a `"type"` (`properties`, `definitions`) keep the client's order.
    pub fn from_schema_value(value: &Plain) -> Self {
        match value {
            Plain::Array(items) => Self::Array(items.iter().map(Self::from_schema_value).collect()),
            Plain::Object(fields) => {
                let mut keys: Vec<&String> = fields.keys().collect();
                if fields.contains_key("type") {
                    keys.sort_by_key(|key| (schema_order(key), key.as_str()));
                }
                Self::Object(
                    keys.into_iter()
                        .map(|k| (k.clone(), Self::from_schema_value(&fields[k])))
                        .collect(),
                )
            }
            other => Self::from_value(other),
        }
    }
}

/// Position of a JSON Schema keyword in the conventional writing order.
pub fn schema_order(key: &str) -> u8 {
    match key {
        "type" => 0,
        "properties" => 1,
        "required" => 2,
        "items" => 3,
        "enum" => 4,
        "description" => 5,
        "additionalProperties" => 6,
        _ => 7,
    }
}

impl Serialize for Json {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Null => serializer.serialize_unit(),
            Self::Bool(b) => serializer.serialize_bool(*b),
            Self::Number(n) => n.serialize(serializer),
            Self::String(s) => serializer.serialize_str(s),
            Self::Array(items) => serialize_array(items, serializer),
            Self::Object(fields) => serialize_object(fields, serializer),
        }
    }
}

fn serialize_array<S: Serializer>(items: &[Json], serializer: S) -> Result<S::Ok, S::Error> {
    let mut seq = serializer.serialize_seq(Some(items.len()))?;
    for item in items {
        seq.serialize_element(item)?;
    }
    seq.end()
}

fn serialize_object<S: Serializer>(
    fields: &[(String, Json)],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let mut map = serializer.serialize_map(Some(fields.len()))?;
    for (k, v) in fields {
        map.serialize_entry(k, v)?;
    }
    map.end()
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(JsonVisitor)
    }
}

/// Reads any JSON value; a repeated object key keeps its first position and takes the last value.
struct JsonVisitor;
impl<'de> Visitor<'de> for JsonVisitor {
    type Value = Json;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_unit<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }

    fn visit_none<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }

    fn visit_some<D: serde::Deserializer<'de>>(self, d: D) -> Result<Json, D::Error> {
        Json::deserialize(d)
    }

    fn visit_bool<E>(self, v: bool) -> Result<Json, E> {
        Ok(Json::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Json, E> {
        Ok(Json::Number(v.into()))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Json, E> {
        Ok(Json::Number(v.into()))
    }

    fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Json, E> {
        serde_json::Number::from_f64(v)
            .map(Json::Number)
            .ok_or_else(|| E::custom("non-finite number"))
    }

    fn visit_str<E>(self, v: &str) -> Result<Json, E> {
        Ok(Json::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Json, E> {
        Ok(Json::String(v))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element()? {
            items.push(item);
        }
        Ok(Json::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
        let mut fields: Vec<(String, Json)> = Vec::new();
        while let Some((key, value)) = map.next_entry::<String, Json>()? {
            // a repeated key keeps its first position and takes the last value, as a Python dict does
            match fields.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = value,
                None => fields.push((key, value)),
            }
        }
        Ok(Json::Object(fields))
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Python-compatible filters

/// `str.isspace()` for one character: Unicode White_Space plus the four separator controls U+001C-U+001F.
pub(super) fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Jinja's `trim` filter is `str.strip(chars)`.
pub(super) fn trim(value: Value, chars: Option<String>) -> String {
    let text = if value.is_undefined() {
        String::new()
    } else {
        value.to_string()
    };
    match chars {
        None => text.trim_matches(py_space).to_owned(),
        Some(set) => text.trim_matches(|c| set.contains(c)).to_owned(),
    }
}

/// Python's `repr(float)` as `json.dumps` writes it: shortest round-trip digits, exponent form outside 1e-4..1e16.
pub(super) fn python_float(value: f64) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .to_owned();
    }
    let scientific = format!("{value:e}"); // shortest digits: "-1.2345e-5"
    let (mantissa, exponent) = scientific.split_once('e').expect("exponent");
    let exponent: i32 = exponent.parse().expect("exponent digits");
    let (sign, digits) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits: String = digits.chars().filter(|c| *c != '.').collect();
    if (-4..16).contains(&exponent) {
        positional(sign, &digits, exponent)
    } else {
        scientific_form(sign, &digits, exponent)
    }
}

/// The digits of a float between 1e-4 and 1e16 written without an exponent.
fn positional(sign: &str, digits: &str, exponent: i32) -> String {
    if exponent < 0 {
        return format!("{sign}0.{}{digits}", "0".repeat((-exponent - 1) as usize));
    }
    let point = exponent as usize + 1;
    if digits.len() <= point {
        format!("{sign}{digits}{}.0", "0".repeat(point - digits.len()))
    } else {
        format!("{sign}{}.{}", &digits[..point], &digits[point..])
    }
}

/// The digits of a float outside 1e-4..1e16 written as `d.ddde+XX`.
fn scientific_form(sign: &str, digits: &str, exponent: i32) -> String {
    let mut out = format!("{sign}{}", &digits[..1]);
    if digits.len() > 1 {
        out.push('.');
        out.push_str(&digits[1..]);
    }
    format!(
        "{out}e{}{:02}",
        if exponent < 0 { '-' } else { '+' },
        exponent.abs()
    )
}
