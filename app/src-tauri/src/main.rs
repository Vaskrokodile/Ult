#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use tauri::{Manager, Window};

struct BackendGuard(Mutex<Option<Child>>);

impl Drop for BackendGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.0.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
            }
        }
    }
}

#[tauri::command]
fn window_control(window: Window, action: String) -> bool {
    match action.as_str() {
        "minimize" => window.minimize().is_ok(),
        "maximize" => {
            if window.is_maximized().unwrap_or(false) {
                window.unmaximize().is_ok()
            } else {
                window.maximize().is_ok()
            }
        }
        "close" => window.close().is_ok(),
        _ => false,
    }
}

fn find_server_script() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("ULT_SERVER_SCRIPT") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            roots.push(anc.to_path_buf());
        }
    }
    for r in roots {
        let cand1 = r.join("app").join("server").join("ult_server.py");
        if cand1.is_file() {
            return Some(cand1);
        }
        let cand2 = r.join("server").join("ult_server.py");
        if cand2.is_file() {
            return Some(cand2);
        }
    }
    None
}

fn spawn_backend_if_needed(port: u16) -> Option<Child> {
    if TcpStream::connect(("127.0.0.1", port)).is_ok() {
        return None;
    }
    let script = find_server_script()?;
    let python = std::env::var("ULT_PYTHON").unwrap_or_else(|_| {
        if cfg!(target_os = "windows") {
            "python".to_string()
        } else {
            "python3".to_string()
        }
    });

    let mut cmd = Command::new(python);
    cmd.arg(&script)
        .env("ULT_PORT", port.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd.spawn().ok()
}

fn main() {
    let port: u16 = std::env::var("ULT_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8765);

    let child = spawn_backend_if_needed(port);

    tauri::Builder::default()
        .manage(BackendGuard(Mutex::new(child)))
        .invoke_handler(tauri::generate_handler![window_control])
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::Destroyed = event {
                if let Some(state) = window.try_state::<BackendGuard>() {
                    if let Ok(mut guard) = state.0.lock() {
                        if let Some(mut c) = guard.take() {
                            let _ = c.kill();
                        }
                    }
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("Failed to run ult native desktop app");
}
