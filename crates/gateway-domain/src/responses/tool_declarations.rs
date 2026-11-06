//! The tool declarations of a request in the form the answer readers take.

use crate::responses::request::CreateRequest;
use leleka_gateway_text::response_tools::Catalog;
use serde_json::Value;

/// The request's tool declarations in the form the parser reads; none when the request declares no tools.
pub fn flat_tools(request: &CreateRequest) -> Vec<Value> {
    Catalog::new(&request.tools)
        .map(|catalog| catalog.flat)
        .unwrap_or_default()
}
