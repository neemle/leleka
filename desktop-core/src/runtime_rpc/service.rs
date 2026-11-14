//! The gRPC `Runtime` service: each RPC delegates to its handler in `session_rpc`, `model_rpc` or `generate_rpc`.

use super::{Request, Response, RuntimeServer, Status, WireStream, proto};

#[tonic::async_trait]
impl proto::runtime_server::Runtime for RuntimeServer {
    async fn handshake(
        &self,
        request: Request<proto::Hello>,
    ) -> Result<Response<proto::Snapshot>, Status> {
        self.handle_handshake(request).await
    }
    async fn snapshot(
        &self,
        request: Request<proto::Empty>,
    ) -> Result<Response<proto::Snapshot>, Status> {
        self.handle_snapshot(request).await
    }
    type WatchStream = WireStream<proto::Snapshot>;
    async fn watch(
        &self,
        request: Request<proto::Cursor>,
    ) -> Result<Response<Self::WatchStream>, Status> {
        self.handle_watch(request).await
    }
    async fn load(
        &self,
        request: Request<proto::LoadRequest>,
    ) -> Result<Response<proto::OperationResult>, Status> {
        self.handle_load(request).await
    }
    async fn unload(
        &self,
        request: Request<proto::UnloadRequest>,
    ) -> Result<Response<proto::OperationResult>, Status> {
        self.handle_unload(request).await
    }
    async fn operation(
        &self,
        request: Request<proto::OperationQuery>,
    ) -> Result<Response<proto::OperationResult>, Status> {
        self.handle_operation(request).await
    }
    type GenerateStream = WireStream<proto::GenerationFrame>;
    async fn generate(
        &self,
        request: Request<proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        self.handle_generate(request).await
    }
    async fn reconfigure(
        &self,
        request: Request<proto::ReconfigureRequest>,
    ) -> Result<Response<proto::ReconfigureReply>, Status> {
        self.handle_reconfigure(request).await
    }
    async fn cancel(
        &self,
        request: Request<proto::CancelRequest>,
    ) -> Result<Response<proto::CancelAck>, Status> {
        self.handle_cancel(request).await
    }
}
