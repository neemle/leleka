//! Moved out of the parent module by STRA-338: fn adapt, fn stream_response.

#[allow(unused_imports)]
use super::*;

pub(super) async fn adapt(
    body: &mut Body,
    sender: &mpsc::Sender<Event>,
) -> Result<(), &'static str> {
    let mut reader = NativeEvents::new(body);
    let mut index = 0;
    let mut active = false;
    loop {
        let e = tokio::select! {_=sender.closed()=>return Ok(()),e=reader.next()=>e?};
        match e["type"].as_str() {
            Some("response.created") => {
                send(
                    sender,
                    json!({"type":"message_start","message":message(&e["response"],true)?}),
                )
                .await?
            }
            Some("response.output_text.delta") => {
                if !active {
                    send(sender,json!({"type":"content_block_start","index":index,"content_block":{"type":"text","text":""}})).await?;
                    active = true;
                }
                send(sender,json!({"type":"content_block_delta","index":index,"delta":{"type":"text_delta","text":e["delta"]}})).await?;
            }
            Some("response.output_text.done") => {
                if !active && e["text"] == "" {
                    send(sender,json!({"type":"content_block_start","index":index,"content_block":{"type":"text","text":""}})).await?;
                    active = true;
                }
                close_text(sender, &mut active, &mut index).await?;
            }
            Some("response.output_item.done") if e["item"]["type"] == "function_call" => {
                close_text(sender, &mut active, &mut index).await?;
                let mut block = tool(&e["item"])?;
                block["input"] = json!({});
                send(
                    sender,
                    json!({"type":"content_block_start","index":index,"content_block":block}),
                )
                .await?;
                send(sender,json!({"type":"content_block_delta","index":index,"delta":{"type":"input_json_delta","partial_json":e["item"]["arguments"]}})).await?;
                send(sender, json!({"type":"content_block_stop","index":index})).await?;
                index += 1;
            }
            Some("response.completed" | "response.incomplete") => {
                close_text(sender, &mut active, &mut index).await?;
                send(sender,json!({"type":"message_delta","delta":{"stop_reason":stop(&e["response"]),"stop_sequence":null},"usage":usage(&e["response"])})).await?;
                send(sender, json!({"type":"message_stop"})).await?;
                return Ok(());
            }
            Some("response.failed") => {
                send(
                    sender,
                    error_value(
                        StatusCode::BAD_GATEWAY,
                        e["response"]["error"]["message"]
                            .as_str()
                            .unwrap_or("Generation failed"),
                    ),
                )
                .await?;
                return Ok(());
            }
            _ => {}
        }
    }
}
pub(super) fn stream_response(mut body: Body) -> Response {
    let (sender, receiver) = mpsc::channel(8);
    tokio::spawn(async move {
        let result = adapt(&mut body, &sender).await;
        drop(body);
        if let Err(message) = result {
            let _ = send(&sender, error_value(StatusCode::BAD_GATEWAY, message)).await;
        }
    });
    Sse::new(Events(receiver))
        .keep_alive(crate::native_events::keep_alive())
        .into_response()
}
