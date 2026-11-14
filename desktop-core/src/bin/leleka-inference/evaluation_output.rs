//! The public evaluation output pair.

use super::{EXECUTION_FLAGS, PUBLIC_EVALUATION_OUTPUT_FLAG, PathBuf, source_tuple};

/// Extract only the explicit fixture output pair. Existing source/profile pairs
/// remain opaque four-item tuples; no operand can be interpreted as a flag.
pub(super) fn operator_public_evaluation_output(
    args: &[String],
) -> Result<(Option<PathBuf>, Vec<String>), &'static str> {
    let mut output = None;
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0usize;
    while offset < args.len() {
        if args[offset] == PUBLIC_EVALUATION_OUTPUT_FLAG {
            if output.is_some() {
                return Err("duplicate_public_evaluation_output");
            }
            let path = args
                .get(offset + 1)
                .ok_or("public_evaluation_output_required")?;
            output = Some(PathBuf::from(path));
            offset += 2;
        } else if EXECUTION_FLAGS.contains(&args[offset].as_str()) {
            ordinary.push(args[offset].clone());
            offset += 1;
        } else {
            ordinary.extend_from_slice(source_tuple(args, offset)?);
            offset += 4;
        }
    }
    Ok((output, ordinary))
}
