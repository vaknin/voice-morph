use crate::worker::WorkerHandle;
use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Path as AxumPath, State,
    },
    http::{header, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use std::net::SocketAddr;
use tokio::sync::mpsc;

pub enum UiCommand {
    Raise,
    Quit,
}

#[derive(Clone)]
pub struct AppState {
    pub worker: WorkerHandle,
    pub ui_tx: mpsc::UnboundedSender<UiCommand>,
}

const INDEX_HTML: &str = include_str!("../../ui/index.html");
const TOKENS_CSS: &str = include_str!("../../ui/tokens.css");
const APP_CSS: &str = include_str!("../../ui/app.css");
const APP_JS: &str = include_str!("../../ui/app.js");
const ICON_SVG: &str = include_str!("../../ui/voicemorph.svg");
const FONT_RUBIK: &[u8] = include_bytes!("../../ui/fonts/Rubik[wght].ttf");
const FONT_MONO: &[u8] = include_bytes!("../../ui/fonts/GeistMono[wght].ttf");

pub async fn start_server(
    worker: WorkerHandle,
    ui_tx: mpsc::UnboundedSender<UiCommand>,
) -> std::io::Result<SocketAddr> {
    let app = Router::new()
        .route("/", get(|| async { Html(INDEX_HTML) }))
        .route("/tokens.css", get(|| async { typed("text/css; charset=utf-8", TOKENS_CSS) }))
        .route("/app.css", get(|| async { typed("text/css; charset=utf-8", APP_CSS) }))
        .route("/app.js", get(|| async { typed("application/javascript; charset=utf-8", APP_JS) }))
        .route("/voicemorph.svg", get(|| async { typed("image/svg+xml", ICON_SVG) }))
        .route("/fonts/{name}", get(serve_font))
        .route("/ws", get(ws_handler))
        .route("/api/state", get(get_state))
        .route("/api/raise", post(raise_window))
        .route("/api/quit", post(quit_app))
        .with_state(AppState { worker, ui_tx });

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            eprintln!("[server] error: {e}");
        }
    });
    Ok(addr)
}

fn typed(content_type: &'static str, body: &'static str) -> Response {
    ([(header::CONTENT_TYPE, content_type)], body).into_response()
}

async fn serve_font(AxumPath(name): AxumPath<String>) -> Response {
    let body = if name.contains("Rubik") {
        FONT_RUBIK
    } else if name.contains("GeistMono") {
        FONT_MONO
    } else {
        return StatusCode::NOT_FOUND.into_response();
    };
    ([(header::CONTENT_TYPE, "font/ttf")], body).into_response()
}

async fn get_state(State(st): State<AppState>) -> Json<Value> {
    Json(st.worker.state.read().await.clone())
}

async fn raise_window(State(st): State<AppState>) -> Json<Value> {
    let _ = st.ui_tx.send(UiCommand::Raise);
    Json(json!({ "ok": true }))
}

async fn quit_app(State(st): State<AppState>) -> Json<Value> {
    let _ = st.ui_tx.send(UiCommand::Quit);
    Json(json!({ "ok": true }))
}

async fn ws_handler(ws: WebSocketUpgrade, State(st): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| handle_ws(socket, st))
}

async fn handle_ws(socket: WebSocket, st: AppState) {
    let (mut sender, mut receiver) = socket.split();
    // Subscribe before reading the cached state so no event falls in between.
    let mut rx = st.worker.events_tx.subscribe();
    let init = st.worker.state.read().await.to_string();
    if sender.send(Message::Text(init.into())).await.is_err() {
        return;
    }

    let send_task = tokio::spawn(async move {
        loop {
            match rx.recv().await {
                Ok(msg) => {
                    if sender.send(Message::Text(msg.into())).await.is_err() {
                        break;
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => break,
            }
        }
    });

    while let Some(Ok(msg)) = receiver.next().await {
        if let Message::Text(txt) = msg {
            if let Ok(val) = serde_json::from_str::<Value>(&txt) {
                st.worker.send_ui_command(val);
            }
        }
    }
    send_task.abort();
}
