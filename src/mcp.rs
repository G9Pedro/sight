use crate::cli::{Ctx, VERSION};
use crate::json::{json, Value};
use crate::priors::Priors;
mod spec;
mod stdio;
mod tools;
use crate::error::Result as R;
use spec::{prompts_spec, resources_spec, tools_spec};
pub use stdio::serve_stdio;
use tools::call_tool;
pub fn handle_request(req: &Value, ctx: &Ctx) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notifications (no id) require no response
    if id.is_none() && (method.starts_with("notifications/") || method == "initialized") {
        return None;
    }
    let id = id.unwrap_or(Value::Null);

    let result: Result<Value, (i64, String)> = match method {
        "initialize" => {
            let proto = params.get("protocolVersion").and_then(Value::as_str).unwrap_or("2024-11-05");
            Ok(json!({
                "protocolVersion": proto,
                "capabilities": {
                    "tools": { "listChanged": false },
                    "resources": { "subscribe": false, "listChanged": false },
                    "prompts": { "listChanged": false }
                },
                "serverInfo": {
                    "name": "sight",
                    "version": VERSION
                },
                "instructions": "Sight is a deterministic pure-Rust 3D photogrammetry, metrology, scan-to-CAD, zero-GPU 3D rendering, and spatial query engine. Start with sight_doctor or sight_inspect on any path."
            }))
        }
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tools_spec() })),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let value = call_tool(name, &args, ctx).unwrap_or_else(|err| err.response());
            let failed = crate::cli::Outcome::from_result(&value, false) != crate::cli::Outcome::Completed;
            let text = crate::json::to_string_pretty(&value).unwrap_or_else(|_| value.to_string());
            Ok(json!({
                "content": [{ "type": "text", "text": text }],
                "structuredContent": value,
                "isError": failed
            }))
        }
        "resources/list" => Ok(json!({ "resources": resources_spec() })),
        "resources/read" => {
            let uri = params.get("uri").and_then(Value::as_str).unwrap_or("");
            match uri {
                "sight://guide" => {
                    let g = crate::inspect::guide(None, true);
                    Ok(json!({
                        "contents": [{
                            "uri": uri,
                            "mimeType": "text/markdown",
                            "text": g["markdown"].as_str().unwrap_or("")
                        }]
                    }))
                }
                "sight://schema" => {
                    let s = crate::inspect::schema_json(None).unwrap_or_else(|_| json!({}));
                    Ok(json!({
                        "contents": [{
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": crate::json::to_string_pretty(&s).unwrap_or_default()
                        }]
                    }))
                }
                "sight://priors" => {
                    let list: Vec<Value> = ctx
                        .priors
                        .objects
                        .iter()
                        .map(|(id, o)| json!({ "id": id, "category": o.category, "name": o.name, "dims": o.all_dims(), "sigma": o.sigma }))
                        .collect();
                    Ok(json!({
                        "contents": [{
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": crate::json::to_string_pretty(&json!({ "count": list.len(), "priors": list })).unwrap_or_default()
                        }]
                    }))
                }
                _ => Err((-32602, format!("unknown resource uri \"{uri}\""))),
            }
        }
        "prompts/list" => Ok(json!({ "prompts": prompts_spec() })),
        "prompts/get" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let a = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match name {
                "reconstruct-and-inspect" => {
                    let inp = a["input"].as_str().unwrap_or("<capture-dir>");
                    let out = a["out"].as_str().unwrap_or("<out-dir>");
                    Ok(json!({
                        "description": "End-to-end 3D reconstruction, CAD extraction, visual verification, and interactive showcase",
                        "messages": [{
                            "role": "user",
                            "content": {
                                "type": "text",
                                "text": format!("Use sight_inspect on '{inp}', then run sight_auto with input='{inp}', out='{out}', mesh=true, cad=true, tiles=true, render=true, report=true. Inspect the rendered PNG contact sheets and run sight_query stats to report exact dimensions, primitives, and quality metrics.")
                            }
                        }]
                    }))
                }
                "scan-to-cad" => {
                    let inp = a["input"].as_str().unwrap_or("<cloud.ply>");
                    Ok(json!({
                        "description": "Scan-to-CAD extraction and clearance audit",
                        "messages": [{
                            "role": "user",
                            "content": {
                                "type": "text",
                                "text": format!("Run sight_inspect on '{inp}', extract primitives with sight_cad (step=true, dxf=true), render CAD overlays with sight_render (views='modes'), and measure key clearances with sight_query.")
                            }
                        }]
                    }))
                }
                "cloud-diff-audit" => {
                    let q = a["query"].as_str().unwrap_or("<candidate.ply>");
                    let r = a["reference"].as_str().unwrap_or("<reference.ply>");
                    Ok(json!({
                        "description": "Metrology point cloud comparison",
                        "messages": [{
                            "role": "user",
                            "content": {
                                "type": "text",
                                "text": format!("Run sight_query diff comparing '{q}' against '{r}' with an out-heatmap PLY, then render the deviation heatmap with sight_render and summarize accuracy, completeness, Chamfer, and F1.")
                            }
                        }]
                    }))
                }
                _ => Err((-32602, format!("unknown prompt \"{name}\""))),
            }
        }
        _ => Err((-32601, format!("method not found: {method}"))),
    };

    Some(match result {
        Ok(res) => json!({ "jsonrpc": "2.0", "id": id, "result": res }),
        Err((code, msg)) => json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": msg } }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_handshake_tools_resources_and_calls_work() {
        let ctx = Ctx { priors: Priors::load(&[]).unwrap(), no_solve: false, pretty: false, full: false };
        let init = handle_request(
            &json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": "2025-03-26" } }),
            &ctx,
        )
        .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "sight");
        assert_eq!(init["result"]["protocolVersion"], "2025-03-26");

        let notif = handle_request(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }), &ctx);
        assert!(notif.is_none());

        let tools =
            handle_request(&json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }), &ctx).unwrap();
        assert_eq!(tools["result"]["tools"].as_array().unwrap().len(), 23);

        let doc = handle_request(
            &json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": { "name": "sight_doctor", "arguments": {} } }),
            &ctx,
        )
        .unwrap();
        assert_eq!(doc["result"]["isError"], false);
        assert_eq!(doc["result"]["structuredContent"]["capabilities"]["mcpServer"], true);

        let res = handle_request(
            &json!({ "jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": { "uri": "sight://guide" } }),
            &ctx,
        )
        .unwrap();
        assert!(res["result"]["contents"][0]["text"].as_str().unwrap().contains("sight doctor"));

        let pr = handle_request(
            &json!({ "jsonrpc": "2.0", "id": 5, "method": "prompts/get", "params": { "name": "scan-to-cad", "arguments": { "input": "dense.ply" } } }),
            &ctx,
        )
        .unwrap();
        assert!(pr["result"]["messages"][0]["content"]["text"].as_str().unwrap().contains("dense.ply"));
    }
}
