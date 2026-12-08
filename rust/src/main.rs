// No console window behind the app on Windows.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod config;
mod server;
mod worker;

#[cfg(target_os = "linux")]
use gtk::glib;
use server::UiCommand;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use tao::{
    dpi::LogicalSize,
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoopBuilder},
    window::WindowBuilder,
};
#[cfg(target_os = "linux")]
use tao::platform::unix::WindowExtUnix;
#[cfg(target_os = "linux")]
use webkit2gtk::WebViewExt;
use wry::WebViewBuilder;
#[cfg(target_os = "linux")]
use wry::{WebViewBuilderExtUnix, WebViewExtUnix};

fn send_http_post(addr: &str, path: &str) -> bool {
    let host_port = addr.strip_prefix("http://").unwrap_or(addr).trim();
    let Ok(mut stream) = TcpStream::connect(host_port) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(2)));
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 64];
    let n = stream.read(&mut buf).unwrap_or(0);
    std::str::from_utf8(&buf[..n])
        .map(|s| s.contains("200 OK"))
        .unwrap_or(false)
}

fn try_existing_instance(path: &str) -> bool {
    let addr_file = config::runtime_addr_path();
    let Ok(addr) = std::fs::read_to_string(&addr_file) else {
        return false;
    };
    if send_http_post(addr.trim(), path) {
        true
    } else {
        let _ = std::fs::remove_file(&addr_file);
        false
    }
}

fn wait_for_server(addr: SocketAddr) {
    for _ in 0..50 {
        if TcpStream::connect(addr).is_ok() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    eprintln!("[main] server did not accept connections on {addr}");
}

fn ensure_local_no_proxy() {
    for key in ["NO_PROXY", "no_proxy"] {
        let val = match std::env::var(key) {
            Ok(existing) if !existing.is_empty() => {
                if existing.contains("127.0.0.1") {
                    existing
                } else {
                    format!("{existing},127.0.0.1,localhost")
                }
            }
            _ => "127.0.0.1,localhost".to_string(),
        };
        // SAFETY: called single-threaded at the very start of main() before spawning threads.
        unsafe { std::env::set_var(key, val) };
    }
}

fn main() {
    // Must run single-threaded before GTK/WebKit or Tokio threads start.
    ensure_local_no_proxy();
    #[cfg(target_os = "linux")]
    {
        glib::set_prgname(Some("voicemorph"));
        glib::set_application_name("Voice Morph");
    }

    let args: Vec<String> = std::env::args().collect();
    let server_only = args.iter().any(|a| a == "--server-only");
    let want_quit = args.iter().any(|a| a == "--quit");

    if want_quit {
        if try_existing_instance("/api/quit") {
            std::process::exit(0);
        }
        eprintln!("voicemorph is not running.");
        std::process::exit(1);
    }

    if !server_only && try_existing_instance("/api/raise") {
        return;
    }

    let settings = config::load_settings();
    let addr_file = config::runtime_addr_path();

    if server_only {
        let (ui_tx, mut ui_rx) = tokio::sync::mpsc::unbounded_channel::<UiCommand>();
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        let worker = {
            let _guard = rt.enter();
            worker::WorkerHandle::spawn(settings)
        };
        let addr = rt
            .block_on(server::start_server(worker.clone(), ui_tx))
            .expect("start local server");
        let origin = format!("http://{addr}");
        let _ = std::fs::write(&addr_file, &origin);
        println!("{origin}");
        rt.block_on(async {
            loop {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => break,
                    cmd = ui_rx.recv() => {
                        if matches!(cmd, Some(UiCommand::Quit) | None) {
                            break;
                        }
                    }
                }
            }
        });
        worker.shutdown();
        let _ = std::fs::remove_file(&addr_file);
        std::thread::sleep(std::time::Duration::from_millis(200));
        return;
    }

    let event_loop = EventLoopBuilder::<UiCommand>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    // Run Tokio, Axum, and the Python worker supervisor on a dedicated background thread
    // so GTK owns the main thread cleanly.
    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<(SocketAddr, worker::WorkerHandle)>(1);
    let addr_file_bg = addr_file.clone();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        rt.block_on(async move {
            let (ui_tx, mut ui_rx) = tokio::sync::mpsc::unbounded_channel::<UiCommand>();
            let worker = worker::WorkerHandle::spawn(settings);
            let addr = server::start_server(worker.clone(), ui_tx)
                .await
                .expect("start local server");
            let origin = format!("http://{addr}");
            let _ = std::fs::write(&addr_file_bg, &origin);
            let _ = ready_tx.send((addr, worker));

            while let Some(cmd) = ui_rx.recv().await {
                if proxy.send_event(cmd).is_err() {
                    break;
                }
            }
            // Keep runtime alive until process exits.
            std::future::pending::<()>().await;
        });
    });

    let (addr, worker) = ready_rx.recv().expect("server thread started");
    wait_for_server(addr);
    let origin = format!("http://{addr}");

    let window = WindowBuilder::new()
        .with_title("Voice Morph")
        .with_inner_size(LogicalSize::new(420.0, 580.0))
        .with_min_inner_size(LogicalSize::new(360.0, 460.0))
        .build(&event_loop)
        .expect("window");

    let builder = WebViewBuilder::new()
        .with_url(&origin)
        .with_background_color((15, 17, 20, 255));

    #[cfg(target_os = "linux")]
    let _webview = {
        let webview = builder
            .build_gtk(window.default_vbox().expect("tao gtk vbox"))
            .expect("webview");
        let wv = webview.webview();
        wv.connect_web_process_terminated(|_, reason| {
            eprintln!("[webkit] web process terminated: {reason:?}");
        });
        wv.connect_load_failed(|_, event, uri, err| {
            eprintln!("[webkit] load failed ({event:?}) {uri}: {err}");
            false
        });
        for sig in [1, 2, 15] {
            let p = event_loop.create_proxy();
            glib::unix_signal_add(sig, move || {
                let _ = p.send_event(UiCommand::Quit);
                glib::ControlFlow::Continue
            });
        }
        webview
    };
    #[cfg(not(target_os = "linux"))]
    let _webview = builder.build(&window).expect("webview");

    let worker_for_exit = worker.clone();
    let addr_for_exit = addr_file.clone();

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        match event {
            Event::UserEvent(UiCommand::Raise) => {
                window.set_visible(true);
                window.set_minimized(false);
                window.set_focus();
            }
            Event::UserEvent(UiCommand::Quit)
            | Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                worker_for_exit.shutdown();
                let _ = std::fs::remove_file(&addr_for_exit);
                std::thread::sleep(std::time::Duration::from_millis(150));
                *control_flow = ControlFlow::Exit;
            }
            _ => {}
        }
    });
}
