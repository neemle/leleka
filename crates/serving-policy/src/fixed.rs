//! Sampling fields in the forms the in-process runtime protocol carries them: JSON request
//! fields -> [`RequestSampling`] -> fixed point ([`FixedPoint`], thousandths / millionths).
//!
//! The runtime gRPC contract (`runtime.proto` `GenerateRequest`) and `backend-api`
//! `SamplingOptions` keep requests `Eq` by using integers. A float that a client wrote with more
//! fractional digits than the field carries is *refused*, never rounded: rounding would silently
//! change the distribution the client asked for.

use leleka_sampler_ref::params::{FixedPoint, RequestSampling, SamplingError};
use serde_json::{Map, Value};

/// JSON keys of the sampling fields.
pub const SAMPLING_KEYS: [&str; 9] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
    "penalty_last_n",
    "seed",
];

fn err(field: &'static str, expected: &'static str) -> SamplingError {
    SamplingError { field, expected }
}

/// `round(value * scale)` when `result / scale` is exactly `value` again.
fn exact(value: f64, scale: f64) -> Option<i64> {
    let scaled = (value * scale).round();
    if !scaled.is_finite() || scaled.abs() > 9.0e15 {
        return None;
    }
    let candidate = scaled as i64;
    (candidate as f64 / scale == value).then_some(candidate)
}

const PRECISION_MILLI: &str = "a decimal with at most 3 fractional digits";
const PRECISION_MICRO: &str = "a decimal with at most 6 fractional digits";

/// A micro-unit field: exact to 6 fractional digits and in range of `T`.
fn micro<T: TryFrom<i64>>(field: &'static str, value: Option<f64>) -> Result<Option<T>, SamplingError> {
    value
        .map(|v| {
            exact(v, 1_000_000.0)
                .and_then(|n| T::try_from(n).ok())
                .ok_or_else(|| err(field, PRECISION_MICRO))
        })
        .transpose()
}

/// `temperature` in thousandths (unset = 0).
fn temperature_milli(temperature: Option<f64>) -> Result<u32, SamplingError> {
    match temperature {
        None => Ok(0),
        Some(t) => exact(t, 1000.0)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| err("temperature", PRECISION_MILLI)),
    }
}

fn penalty_last_n(value: Option<i64>) -> Result<Option<u32>, SamplingError> {
    value
        .map(|n| u32::try_from(n).map_err(|_| err("penalty_last_n", "an integer in 0..=2147483647")))
        .transpose()
}

/// Validate and convert. Order of checks: the request contract first
/// ([`RequestSampling::validate`]), then representability.
pub fn to_fixed_point(sampling: &RequestSampling) -> Result<FixedPoint, SamplingError> {
    sampling.validate()?;
    let temperature_milli = temperature_milli(sampling.temperature)?;
    Ok(FixedPoint {
        temperature_milli,
        top_p_micro: micro("top_p", sampling.top_p)?,
        top_k: sampling.top_k.map(|k| u32::try_from(k).unwrap_or(u32::MAX)),
        min_p_micro: micro("min_p", sampling.min_p)?,
        repetition_penalty_micro: micro("repetition_penalty", sampling.repetition_penalty)?,
        frequency_penalty_micro: micro("frequency_penalty", sampling.frequency_penalty)?,
        presence_penalty_micro: micro("presence_penalty", sampling.presence_penalty)?,
        penalty_last_n: penalty_last_n(sampling.penalty_last_n)?,
        seed: sampling.seed,
    })
}

fn number(object: &Map<String, Value>, key: &'static str) -> Result<Option<f64>, SamplingError> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_f64()
            .map(Some)
            .ok_or_else(|| err(key, "a finite number")),
        Some(_) => Err(err(key, "a number")),
    }
}

fn integer(object: &Map<String, Value>, key: &'static str) -> Result<Option<i64>, SamplingError> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n.as_i64().map(Some).ok_or_else(|| err(key, "an integer")),
        Some(_) => Err(err(key, "an integer")),
    }
}

fn seed(object: &Map<String, Value>) -> Result<Option<u64>, SamplingError> {
    match object.get("seed") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => Ok(Some(n.as_u64().ok_or_else(|| err("seed", "an unsigned integer"))?)),
        Some(_) => Err(err("seed", "an unsigned integer")),
    }
}

/// The nine fields in the order the contract checks their types.
fn read_fields(object: &Map<String, Value>) -> Result<RequestSampling, SamplingError> {
    let seed = seed(object)?;
    Ok(RequestSampling {
        temperature: number(object, "temperature")?,
        top_p: number(object, "top_p")?,
        top_k: integer(object, "top_k")?,
        min_p: number(object, "min_p")?,
        repetition_penalty: number(object, "repetition_penalty")?,
        frequency_penalty: number(object, "frequency_penalty")?,
        presence_penalty: number(object, "presence_penalty")?,
        penalty_last_n: integer(object, "penalty_last_n")?,
        seed,
    })
}

/// Read the sampling fields of a JSON request object (unrelated keys are ignored here; the caller
/// owns the allow-list of the rest of its request). Types are strict: `top_k` must be an integer,
/// `seed` an unsigned integer. Ranges are checked by [`RequestSampling::validate`].
pub fn sampling_from_object(object: &Map<String, Value>) -> Result<RequestSampling, SamplingError> {
    let sampling = read_fields(object)?;
    sampling.validate()?;
    Ok(sampling)
}

/// A short stable error code for a rejected field (gateway error bodies carry codes, not prose).
pub fn error_code(error: &SamplingError) -> &'static str {
    match error.field {
        "temperature" => "invalid_temperature",
        "top_p" => "invalid_top_p",
        "top_k" => "invalid_top_k",
        "min_p" => "invalid_min_p",
        "repetition_penalty" => "invalid_repetition_penalty",
        "frequency_penalty" => "invalid_frequency_penalty",
        "presence_penalty" => "invalid_presence_penalty",
        "penalty_last_n" => "invalid_penalty_last_n",
        "seed" => "invalid_seed",
        _ => "invalid_sampling",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn obj(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn decimals_round_trip_through_fixed_point() {
        for t in [0.0, 0.1, 0.7, 0.8, 1.0, 1.5, 2.0, 0.123, 0.001] {
            let s = RequestSampling {
                temperature: Some(t),
                ..Default::default()
            };
            let f = to_fixed_point(&s).unwrap();
            assert_eq!(
                RequestSampling::from_fixed_point(&f).temperature,
                Some(t),
                "{t}"
            );
        }
        let s = RequestSampling {
            temperature: Some(0.6),
            top_p: Some(0.95),
            top_k: Some(20),
            min_p: Some(0.05),
            repetition_penalty: Some(1.05),
            frequency_penalty: Some(-0.5),
            presence_penalty: Some(0.25),
            penalty_last_n: Some(256),
            seed: Some(99),
        };
        assert_eq!(
            RequestSampling::from_fixed_point(&to_fixed_point(&s).unwrap()),
            s
        );
    }

    #[test]
    fn values_finer_than_the_wire_are_refused_not_rounded() {
        for s in [
            RequestSampling {
                temperature: Some(0.1234),
                ..Default::default()
            },
            RequestSampling {
                top_p: Some(0.9999999),
                ..Default::default()
            },
            RequestSampling {
                frequency_penalty: Some(0.0000001),
                ..Default::default()
            },
        ] {
            assert!(to_fixed_point(&s).is_err(), "{s:?}");
        }
    }

    #[test]
    fn out_of_contract_values_are_refused() {
        for s in [
            RequestSampling {
                temperature: Some(2.001),
                ..Default::default()
            },
            RequestSampling {
                top_p: Some(1.5),
                ..Default::default()
            },
            RequestSampling {
                penalty_last_n: Some(-1),
                ..Default::default()
            },
        ] {
            assert!(to_fixed_point(&s).is_err());
        }
    }

    #[test]
    fn json_fields_are_read_strictly() {
        let s = sampling_from_object(&obj(json!({
            "temperature": 0.7, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "repetition_penalty": 1.1,
            "frequency_penalty": 0.5, "presence_penalty": 0.5, "penalty_last_n": 64, "seed": 7,
            "model": "ignored", "temperature_null": null
        })))
        .unwrap();
        assert_eq!(s.top_k, Some(40));
        assert_eq!(s.seed, Some(7));
        for bad in [
            json!({"top_k": 1.5}),
            json!({"top_k": "5"}),
            json!({"seed": -1}),
            json!({"seed": 1.5}),
            json!({"temperature": "hot"}),
            json!({"temperature": 3}),
            json!({"min_p": 2}),
        ] {
            assert!(sampling_from_object(&obj(bad.clone())).is_err(), "{bad}");
        }
        assert_eq!(
            sampling_from_object(&obj(json!({"temperature": null}))).unwrap(),
            RequestSampling::default()
        );
    }
}
