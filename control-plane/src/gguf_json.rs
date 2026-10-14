//! JSON rendering of GGUF metadata for `model inspect-metadata` and the header differential tests.
use serde_json::{Map, Number, Value};

use crate::gguf::MetadataValue;

/// Non-finite floats have no JSON number form; they become the strings "nan", "inf" and "-inf".
fn float(value: f64) -> Value {
    Number::from_f64(value).map_or_else(
        || {
            if value.is_nan() {
                "nan"
            } else if value > 0.0 {
                "inf"
            } else {
                "-inf"
            }
            .into()
        },
        Into::into,
    )
}

pub fn metadata_json(entries: Vec<(String, MetadataValue)>) -> Value {
    use MetadataValue::*;
    let mut object = Map::new();
    for (key, value) in entries {
        object.insert(
            key,
            match value {
                Unsigned(v) => v.into(),
                Signed(v) => v.into(),
                Boolean(v) => v.into(),
                Float(v) => float(v),
                Text(v) => v.into(),
                BooleanArray(v) => v.into(),
                UnsignedArray(v) => v.into(),
                SignedArray(v) => v.into(),
                FloatArray(v) => v.into_iter().map(float).collect::<Vec<_>>().into(),
                TextArray(v) => v.into(),
            },
        );
    }
    Value::Object(object)
}
