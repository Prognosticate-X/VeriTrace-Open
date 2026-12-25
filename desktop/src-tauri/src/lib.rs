use std::fs;
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;
use tauri::{Manager, RunEvent, State};

const BACKEND_HOST: &str = "127.0.0.1";
const BACKEND_PORT: u16 = 3456;

struct BackendState {
    child: Mutex<Option<Child>>,
    url: String,
}

fn is_port_listening(host: &str, port: u16) -> bool {
    let addr = format!("{host}:{port}");
    TcpStream::connect_timeout(&addr.parse().unwrap(), Duration::from_millis(200)).is_ok()
}

fn resolve_backend_entry() -> Option<PathBuf> {
    let cwd = std::env::current_dir().ok()?;
    let candidates = [
        cwd.join("..").join("..").join("dist").join("cli.js"),
        cwd.join("..").join("dist").join("cli.js"),
        cwd.join("dist").join("cli.js"),
    ];
    candidates.into_iter().find(|p| p.exists())
}

fn spawn_local_backend() -> Option<Child> {
    if is_port_listening(BACKEND_HOST, BACKEND_PORT) {
        return None;
    }
    let entry = resolve_backend_entry()?;
    Command::new("node")
        .arg(entry)
        .arg("serve")
        .arg("--host")
        .arg(BACKEND_HOST)
        .arg("--port")
        .arg(BACKEND_PORT.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()
}

#[tauri::command]
fn get_backend_url(state: State<'_, BackendState>) -> String {
    state.url.clone()
}

#[tauri::command]
fn read_local_file_base64(path: String) -> Result<String, String> {
    let bytes = fs::read(&path).map_err(|e| format!("Failed to read file {path}: {e}"))?;
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((bytes.len() + 2) / 3 * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = if chunk.len() > 1 { chunk[1] as usize } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as usize } else { 0 };
        out.push(TABLE[b0 >> 2] as char);
        out.push(TABLE[((b0 & 0x03) << 4) | (b1 >> 4)] as char);
        out.push(if chunk.len() > 1 { TABLE[((b1 & 0x0f) << 2) | (b2 >> 6)] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[b2 & 0x3f] as char } else { '=' });
    }
    Ok(out)
}

#[tauri::command]
fn save_text_file(path: String, content: String) -> Result<(), String> {
    fs::write(&path, content.as_bytes()).map_err(|e| format!("Failed to write file {path}: {e}"))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let backend_url = format!("http://{BACKEND_HOST}:{BACKEND_PORT}");
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .manage(BackendState {
            child: Mutex::new(None),
            url: backend_url,
        })
        .setup(|app| {
            if let Some(child) = spawn_local_backend() {
                let state = app.state::<BackendState>();
                if let Ok(mut guard) = state.child.lock() {
                    *guard = Some(child);
                }
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_backend_url,
            read_local_file_base64,
            save_text_file
        ])
        .build(tauri::generate_context!())
        .expect("error while building VeriTrace Open desktop application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit) {
            let state = app_handle.state::<BackendState>();
            if let Ok(mut guard) = state.child.lock() {
                if let Some(mut child) = guard.take() {
                    let _ = child.kill();
                }
            }
        }
    });
}
