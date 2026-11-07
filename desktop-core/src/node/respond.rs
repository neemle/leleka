//! The answer side of `Node::respond`: admission checks, response headers, and the framed body stream.
use super::{
    Active, Agent, RpcStream,
    proto::{Empty, ResponseFrame, ResponseHeaders, ResponseRequest, response_frame},
};
use futures_util::StreamExt;
use tonic::{Request, Status};

/// Readiness, request size and gateway presence: the refusals that need no resources.
impl Agent {
    pub(super) fn check_respond_admission(
        &self,
        r: &Request<ResponseRequest>,
    ) -> Result<(), Status> {
        if self
            .0
            .manager
            .as_ref()
            .is_some_and(|m| m.state().phase != "ready")
        {
            return Err(Status::unavailable("managed worker is not ready"));
        }
        if r.get_ref().json.len() > 2 * 1024 * 1024 {
            return Err(Status::resource_exhausted("request exceeds 2 MiB"));
        }
        if self.0.router.is_none() {
            return Err(Status::failed_precondition(
                "no inference gateway configured",
            ));
        }
        Ok(())
    }
}

pub(super) fn response_headers(response: &axum::response::Response) -> ResponseHeaders {
    let text = |name: &str| -> String {
        response
            .headers()
            .get(name)
            .and_then(|s| s.to_str().ok())
            .unwrap_or("")
            .into()
    };
    ResponseHeaders {
        status: response.status().as_u16() as u32,
        content_type: text("content-type"),
        retry_after: text("retry-after"),
    }
}

/// Headers first, then the body in chunks of at most 64 KiB, then the end marker.
/// The permit and the active guard are held until the stream ends.
pub(super) fn response_frames(
    header: ResponseHeaders,
    mut body: axum::body::BodyDataStream,
    permit: tokio::sync::OwnedSemaphorePermit,
    active: Active,
) -> RpcStream<ResponseFrame> {
    let stream = async_stream::try_stream! {
        let (_permit,_active) = (permit,active);
        yield ResponseFrame{payload:Some(response_frame::Payload::Headers(header))};
        while let Some(data) = body.next().await {
            let data = data.map_err(|_|Status::aborted("response interrupted; do not replay"))?;
            for chunk in data.chunks(64*1024) {
                yield ResponseFrame{payload:Some(response_frame::Payload::Data(chunk.to_vec()))};
            }
        }
        yield ResponseFrame{payload:Some(response_frame::Payload::End(Empty{}))};
    };
    Box::pin(stream)
}
