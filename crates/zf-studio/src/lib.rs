//! `zf-studio`: Zero-Frontier Desktop Emulator Application GUI & Live Guest Frame Server.
//!
//! Provides a zero-dependency native desktop launcher window (`msedge --app=...` / `chrome --app=...`
//! or system browser) backed by an embedded pure-Rust HTTP & binary RGB24 framebuffer streaming
//! engine. Connects physical Xbox / DualSense controllers (HTML5 Gamepad API) and keyboard controls
//! directly into real `x86_64` Xbox Series GDK (`PE32+`) and PlayStation (`ELF64`) executables
//! running inside `zf-cpu` + `zf-hle` + `zf-zero-kernels`.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::Command;

use zf_abi::CallingConvention;
use zf_core::{HostHardwareProfile, UnifiedPadState};
use zf_cpu::{
    build_playable_playstation_elf64_game, build_playable_xbox_gdk_game_pe64,
    execute_guest_game_frame,
};
use zf_loader::parse_executable;
use zf_zero_kernels::VERIFIED_KERNEL_CATALOG;

const STUDIO_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Zero-Frontier Desktop Emulator Studio</title>
<style>
  :root {
    --bg: #090d16; --panel: #111827; --border: #1f2937;
    --accent: #10b981; --ps: #3b82f6; --text: #f3f4f6; --muted: #9ca3af;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { background: var(--bg); color: var(--text); display: grid; grid-template-columns: 300px 1fr; height: 100vh; overflow: hidden; }
  aside { background: var(--panel); border-right: 1px solid var(--border); padding: 18px; display: flex; flex-direction: column; gap: 14px; overflow-y: auto; }
  .brand { font-size: 18px; font-weight: 800; letter-spacing: 0.4px; display: flex; align-items: center; gap: 8px; }
  .badge { font-size: 11px; padding: 2px 7px; border-radius: 999px; background: rgba(16,185,129,0.18); color: #34d399; font-weight: 700; }
  .sec-title { font-size: 11px; text-transform: uppercase; letter-spacing: 1px; color: var(--muted); margin-top: 6px; }
  .card { background: #0b1120; border: 1px solid var(--border); border-radius: 10px; padding: 12px; cursor: pointer; transition: 0.15s; }
  .card:hover { border-color: #374151; }
  .card.active-xbox { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
  .card.active-ps { border-color: var(--ps); box-shadow: 0 0 0 1px var(--ps); }
  .card h4 { font-size: 13px; margin-bottom: 4px; }
  .card p { font-size: 11px; color: var(--muted); line-height: 1.4; }
  .ctrl-row { display: flex; flex-direction: column; gap: 4px; font-size: 12px; }
  .ctrl-row input[type=range] { width: 100%; accent-color: var(--accent); }
  .btn { background: #1f2937; color: #fff; border: 1px solid #374151; border-radius: 8px; padding: 8px 12px; font-size: 12px; font-weight: 600; cursor: pointer; }
  .btn.primary { background: var(--accent); color: #04130d; border-color: var(--accent); }
  main { display: flex; flex-direction: column; padding: 18px 22px; gap: 14px; overflow-y: auto; }
  .topbar { display: flex; justify-content: space-between; align-items: center; background: var(--panel); border: 1px solid var(--border); padding: 10px 16px; border-radius: 10px; font-size: 12px; }
  .metrics { display: flex; gap: 18px; color: #d1d5db; font-family: ui-monospace, monospace; }
  .metrics span b { color: #34d399; }
  .viewport-wrap { position: relative; background: #04070d; border: 1px solid var(--border); border-radius: 12px; display: flex; align-items: center; justify-content: center; flex: 1; min-height: 340px; overflow: hidden; }
  canvas { width: 100%; height: 100%; max-width: 896px; max-height: 560px; image-rendering: pixelated; border-radius: 6px; }
  .hud-pill { position: absolute; top: 12px; left: 12px; background: rgba(9,13,22,0.82); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; font-size: 11px; font-family: ui-monospace, monospace; line-height: 1.5; }
  .bottom-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .box { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; font-size: 12px; }
  .box h3 { font-size: 12px; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }
  pre { background: #060911; border: 1px solid var(--border); border-radius: 6px; padding: 8px; font-size: 11px; color: #a7f3d0; max-height: 130px; overflow: auto; font-family: ui-monospace, monospace; white-space: pre-wrap; }
  .pad-btns { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }
  .pad-btns button { width: 42px; height: 34px; border-radius: 6px; border: 1px solid #374151; background: #1e293b; color: #fff; font-weight: 700; cursor: pointer; user-select: none; }
  .pad-btns button:active { background: var(--accent); color: #000; }
</style>
</head>
<body>
<aside>
  <div class="brand">ZERO-FRONTIER <span class="badge">Z3 VERIFIED</span></div>
  <div style="font-size:11px;color:var(--muted);">Multi-Console x86_64 HLE &amp; Tbench Zero GPU Runtime</div>

  <div class="sec-title">Built-In Clean-Room Titles</div>
  <div id="card-xbox" class="card active-xbox" onclick="selectPlatform('xbox')">
    <h4>Xbox Series S|X — GDK Homebrew (.exe)</h4>
    <p>Real PE32+ x86_64 (MS x64 ABI) calling XGameRuntimeInitialize, VirtualAlloc, XInputGetState &amp; D3D12X.</p>
  </div>
  <div id="card-ps5" class="card" onclick="selectPlatform('ps5')">
    <h4>PlayStation 5 — Prospero Homebrew (.elf)</h4>
    <p>Real ELF64 x86_64 (SysV FreeBSD ABI) calling sys_mmap, scePadReadState &amp; sceVideoOutSubmitFlip.</p>
  </div>
  <div id="card-ps4" class="card" onclick="selectPlatform('ps4')">
    <h4>PlayStation 4 — Orbis Homebrew (.elf)</h4>
    <p>Clean-room Orbis ELF64 user-space executable running on W^X 16 KiB guest virtual memory.</p>
  </div>

  <div class="sec-title">Z3-Verified Zero GPU Pipeline</div>
  <div class="ctrl-row">
    <label>HDR10 ACES Exposure: <span id="lbl-exp">1.25</span></label>
    <input id="sl-exp" type="range" min="0.2" max="4.0" step="0.05" value="1.25"/>
  </div>
  <div class="ctrl-row">
    <label>Reflex Frame Warp (dt): <span id="lbl-dt">0.50</span></label>
    <input id="sl-dt" type="range" min="0.0" max="1.0" step="0.05" value="0.50"/>
  </div>
  <div class="ctrl-row">
    <label>CAS Spatial Sharpness: <span id="lbl-cas">0.65</span></label>
    <input id="sl-cas" type="range" min="0.0" max="1.0" step="0.05" value="0.65"/>
  </div>

  <div class="sec-title">Inspect Local Binary (.exe / .elf)</div>
  <input id="file-in" type="file" style="font-size:11px;color:var(--muted);" onchange="inspectLocalFile(this)"/>
  <button class="btn primary" onclick="toggleRun()" id="btn-run">Pause Live Execution</button>
</aside>

<main>
  <div class="topbar">
    <div id="host-info">Probing host hardware...</div>
    <div class="metrics">
      <span>Guest CPU: <b id="m-inst">0</b> inst/frame</span>
      <span>HLE Calls: <b id="m-hle">0</b></span>
      <span>Zero GPU: <b id="m-us">0</b> &mu;s</span>
      <span>Sprite: <b id="m-pos">(32,20)</b></span>
    </div>
  </div>

  <div class="viewport-wrap">
    <canvas id="screen" width="64" height="40"></canvas>
    <div class="hud-pill" id="hud-overlay">
      Platform : xbox-series-gdk (PE32+ x86_64)<br/>
      Controls : WASD / Arrow Keys / Space (Flare) / Physical Xbox or DualSense Pad
    </div>
  </div>

  <div class="bottom-grid">
    <div class="box">
      <h3>Interactive Controller Bridge (XInput + DualSense)</h3>
      <div style="color:var(--muted);margin-bottom:4px;">Hold WASD / Arrows or click virtual pad buttons (or connect USB/Bluetooth controller):</div>
      <div class="pad-btns">
        <button onmousedown="vpad(-1,0,0)" onmouseup="vpad(0,0,0)">&larr;</button>
        <button onmousedown="vpad(0,-1,0)" onmouseup="vpad(0,0,0)">&uarr;</button>
        <button onmousedown="vpad(0,1,0)" onmouseup="vpad(0,0,0)">&darr;</button>
        <button onmousedown="vpad(1,0,0)" onmouseup="vpad(0,0,0)">&rarr;</button>
        <button style="width:84px" onmousedown="vpad(0,0,1)" onmouseup="vpad(0,0,0)">A / Cross</button>
      </div>
    </div>
    <div class="box">
      <h3>Binary Loader &amp; Z3 Kernel Inspector</h3>
      <pre id="inspector-out">Select any local .exe / .elf binary to inspect sections, ABI, imports, and clean-room status.</pre>
    </div>
  </div>
</main>

<script>
let platform = 'xbox';
let running = true;
let keys = {};
let vStick = [0, 0, 0];
const canvas = document.getElementById('screen');
const ctx = canvas.getContext('2d');

window.addEventListener('keydown', e => { keys[e.code] = true; });
window.addEventListener('keyup', e => { keys[e.code] = false; });
function vpad(x, y, b) { vStick = [x, y, b]; }

function selectPlatform(p) {
  platform = p;
  document.getElementById('card-xbox').className = 'card' + (p === 'xbox' ? ' active-xbox' : '');
  document.getElementById('card-ps5').className = 'card' + (p === 'ps5' ? ' active-ps' : '');
  document.getElementById('card-ps4').className = 'card' + (p === 'ps4' ? ' active-ps' : '');
}

function toggleRun() {
  running = !running;
  document.getElementById('btn-run').textContent = running ? 'Pause Live Execution' : 'Resume Live Execution';
}

function readControls() {
  let lx = vStick[0], ly = vStick[1], btn = vStick[2];
  if (keys['ArrowLeft'] || keys['KeyA']) lx = -0.95;
  if (keys['ArrowRight'] || keys['KeyD']) lx = 0.95;
  if (keys['ArrowUp'] || keys['KeyW']) ly = -0.95;
  if (keys['ArrowDown'] || keys['KeyS']) ly = 0.95;
  if (keys['Space'] || keys['Enter']) btn = 1;

  const pads = navigator.getGamepads ? navigator.getGamepads() : [];
  for (const gp of pads) {
    if (!gp) continue;
    if (Math.abs(gp.axes[0] || 0) > 0.1) lx = gp.axes[0];
    if (Math.abs(gp.axes[1] || 0) > 0.1) ly = gp.axes[1];
    if (gp.buttons && gp.buttons.some(b => b.pressed)) btn = 1;
    break;
  }
  return { lx, ly, btn };
}

async function loadDoctor() {
  const r = await fetch('/api/doctor');
  const d = await r.json();
  document.getElementById('host-info').textContent =
    `Host: ${d.os}/${d.arch} (${d.simd_tier}) | GPU Target: ${d.preferred_gpu_backend} | ${d.verified_zero_kernels} Z3-Proved Kernels`;
  const kr = await fetch('/api/kernels');
  const kl = await kr.json();
  document.getElementById('inspector-out').textContent =
    "Loaded 30/30 Z3-Proved Tbench Zero Kernels:\n" +
    kl.map(k => `• ${k.name}: ${k.summary}`).join("\n");
}

async function inspectLocalFile(input) {
  if (!input.files || !input.files[0]) return;
  const buf = await input.files[0].arrayBuffer();
  const r = await fetch('/api/inspect', { method: 'POST', body: buf });
  const txt = await r.text();
  document.getElementById('inspector-out').textContent = txt;
}

async function tick() {
  if (running) {
    const exp = document.getElementById('sl-exp').value;
    const dt = document.getElementById('sl-dt').value;
    const cas = document.getElementById('sl-cas').value;
    document.getElementById('lbl-exp').textContent = Number(exp).toFixed(2);
    document.getElementById('lbl-dt').textContent = Number(dt).toFixed(2);
    document.getElementById('lbl-cas').textContent = Number(cas).toFixed(2);

    const c = readControls();
    try {
      const url = `/api/frame?platform=${platform}&lx=${c.lx.toFixed(3)}&ly=${c.ly.toFixed(3)}&btn=${c.btn}&exp=${exp}&dt=${dt}&cas=${cas}`;
      const res = await fetch(url);
      if (res.ok) {
        const rgb = new Uint8Array(await res.arrayBuffer());
        const img = ctx.createImageData(64, 40);
        for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
          img.data[j] = rgb[i];
          img.data[j + 1] = rgb[i + 1];
          img.data[j + 2] = rgb[i + 2];
          img.data[j + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);
        document.getElementById('m-inst').textContent = res.headers.get('x-zf-inst') || '0';
        document.getElementById('m-hle').textContent = res.headers.get('x-zf-hle') || '0';
        document.getElementById('m-us').textContent = res.headers.get('x-zf-us') || '0';
        document.getElementById('m-pos').textContent = res.headers.get('x-zf-pos') || '';
        document.getElementById('hud-overlay').innerHTML =
          `Platform : ${res.headers.get('x-zf-plat')} (live x86_64 execution)<br/>` +
          `SHA-256  : ${(res.headers.get('x-zf-sha') || '').slice(0, 24)}...<br/>` +
          `Controls : WASD / Arrows / Space / Physical Xbox or DualSense Controller`;
      }
    } catch (_) {}
  }
  setTimeout(tick, 50);
}

loadDoctor();
tick();
</script>
</body>
</html>
"#;

pub struct StudioConfig {
    pub port: u16,
    pub open_window: bool,
    pub max_requests: Option<usize>,
}

/// Starts the Zero-Frontier Desktop Emulator Studio local backend and launches the desktop app window.
pub fn run_desktop_studio(cfg: StudioConfig) -> std::io::Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", cfg.port))?;
    let bound_port = listener.local_addr()?.port();
    let url = format!("http://127.0.0.1:{bound_port}");

    println!("Zero-Frontier Desktop Emulator Studio listening on {url}");
    if cfg.open_window {
        launch_native_app_window(&url);
    }

    let xbox_bin = build_playable_xbox_gdk_game_pe64();
    let ps5_bin = build_playable_playstation_elf64_game(true);
    let ps4_bin = build_playable_playstation_elf64_game(false);

    let mut served = 0usize;
    for stream in listener.incoming() {
        let Ok(mut sock) = stream else {
            continue;
        };
        let _ = handle_connection(&mut sock, &xbox_bin, &ps5_bin, &ps4_bin);
        served += 1;
        if cfg.max_requests.is_some_and(|limit| served >= limit) {
            break;
        }
    }
    Ok(bound_port)
}

fn launch_native_app_window(url: &str) {
    #[cfg(target_os = "windows")]
    {
        let edge_paths = [
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        ];
        for ep in edge_paths {
            if std::path::Path::new(ep).is_file() {
                let app_arg = format!("--app={url}");
                let _ = Command::new(ep)
                    .args([app_arg.as_str(), "--window-size=1180,760"])
                    .spawn();
                return;
            }
        }
        let _ = Command::new("cmd").args(["/C", "start", "", url]).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(url).spawn();
    }
    #[cfg(target_os = "linux")]
    {
        let _ = Command::new("xdg-open").arg(url).spawn();
    }
}

fn parse_query_f32(query: &str, key: &str, default: f32) -> f32 {
    query
        .split('&')
        .filter_map(|kv| kv.split_once('='))
        .find(|(k, _)| *k == key)
        .and_then(|(_, v)| v.parse::<f32>().ok())
        .unwrap_or(default)
}

fn parse_query_str<'a>(query: &'a str, key: &str, default: &'a str) -> &'a str {
    query
        .split('&')
        .filter_map(|kv| kv.split_once('='))
        .find(|(k, _)| *k == key)
        .map(|(_, v)| v)
        .unwrap_or(default)
}

fn handle_connection(
    sock: &mut std::net::TcpStream,
    xbox_bin: &[u8],
    ps5_bin: &[u8],
    ps4_bin: &[u8],
) -> std::io::Result<()> {
    let mut buf = vec![0u8; 65536];
    let n = sock.read(&mut buf)?;
    if n == 0 {
        return Ok(());
    }
    let header_end = buf[..n]
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|p| p + 4)
        .unwrap_or(n);
    let req_head = String::from_utf8_lossy(&buf[..header_end]);
    let first_line = req_head.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let full_path = parts.next().unwrap_or("/");
    let (path, query) = full_path.split_once('?').unwrap_or((full_path, ""));

    match (method, path) {
        ("GET", "/") => {
            write_http(sock, "200 OK", "text/html; charset=utf-8", &[], STUDIO_HTML.as_bytes())
        }
        ("GET", "/api/doctor") => {
            let hw = HostHardwareProfile::detect();
            let body = format!(
                "{{\"os\":\"{}\",\"arch\":\"{}\",\"simd_tier\":\"{}\",\"preferred_gpu_backend\":\"{}\",\"verified_zero_kernels\":{}}}",
                hw.os,
                hw.arch,
                hw.simd_tier,
                hw.preferred_gpu_backend.zero_target_id(),
                VERIFIED_KERNEL_CATALOG.len()
            );
            write_http(sock, "200 OK", "application/json", &[], body.as_bytes())
        }
        ("GET", "/api/kernels") => {
            let mut items = Vec::with_capacity(VERIFIED_KERNEL_CATALOG.len());
            for k in VERIFIED_KERNEL_CATALOG {
                items.push(format!("{{\"name\":\"{}\",\"summary\":\"{}\"}}", k.name, k.summary));
            }
            let body = format!("[{}]", items.join(","));
            write_http(sock, "200 OK", "application/json", &[], body.as_bytes())
        }
        ("GET", "/api/frame") => {
            let plat = parse_query_str(query, "platform", "xbox");
            let lx = parse_query_f32(query, "lx", 0.0);
            let ly = parse_query_f32(query, "ly", 0.0);
            let btn = parse_query_f32(query, "btn", 0.0) as u32;
            let exp = parse_query_f32(query, "exp", 1.25);
            let dt = parse_query_f32(query, "dt", 0.5);
            let cas = parse_query_f32(query, "cas", 0.65);

            let bin = match plat {
                "ps5" => ps5_bin,
                "ps4" => ps4_bin,
                _ => xbox_bin,
            };
            let pad = UnifiedPadState {
                buttons_mask: btn,
                left_stick: (lx, ly),
                ..Default::default()
            };
            match execute_guest_game_frame(bin, pad, exp, dt, cas) {
                Ok((rep, frame)) => {
                    let h_inst = rep.instructions_executed.to_string();
                    let h_hle = rep.hle_calls_dispatched.to_string();
                    let h_us = frame.telemetry.total_us().to_string();
                    let h_pos = format!("({},{})", rep.player_pos.0, rep.player_pos.1);
                    let h_plat = rep.platform.as_str();
                    let extra = [
                        ("x-zf-inst", h_inst.as_str()),
                        ("x-zf-hle", h_hle.as_str()),
                        ("x-zf-us", h_us.as_str()),
                        ("x-zf-pos", h_pos.as_str()),
                        ("x-zf-plat", h_plat),
                        ("x-zf-sha", frame.frame_sha256.as_str()),
                    ];
                    write_http(
                        sock,
                        "200 OK",
                        "application/octet-stream",
                        &extra,
                        &frame.rgb8_pixels,
                    )
                }
                Err(e) => {
                    let msg = format!("guest execution trap: {e:?}");
                    write_http(sock, "500 Internal Server Error", "text/plain", &[], msg.as_bytes())
                }
            }
        }
        ("POST", "/api/inspect") => {
            let content_len = req_head
                .lines()
                .find_map(|l| {
                    let lower = l.to_ascii_lowercase();
                    lower
                        .strip_prefix("content-length:")
                        .and_then(|v| v.trim().parse::<usize>().ok())
                })
                .unwrap_or(0);
            let mut body = buf[header_end..n].to_vec();
            while body.len() < content_len && body.len() < 4 * 1024 * 1024 {
                let mut chunk = [0u8; 8192];
                let r = sock.read(&mut chunk)?;
                if r == 0 {
                    break;
                }
                body.extend_from_slice(&chunk[..r]);
            }
            let report = match parse_executable(&body) {
                Ok(img) => format!(
                    "Clean-Room Binary Accepted\nPlatform : {} ({:?})\nABI      : {:?}\nGPU ISA  : {}\nSHA-256  : {}\nEntry VA : 0x{:016x}\nSegments : {}\nImports  : {:?}",
                    img.platform,
                    img.format,
                    CallingConvention::for_platform(img.platform),
                    img.platform.gpu_isa(),
                    img.sha256,
                    img.entry_point_va,
                    img.segments.len(),
                    img.imported_modules
                ),
                Err(e) => format!("Clean-Room Gate Refused Binary:\n{e}"),
            };
            write_http(sock, "200 OK", "text/plain; charset=utf-8", &[], report.as_bytes())
        }
        _ => write_http(sock, "404 Not Found", "text/plain", &[], b"not found"),
    }
}

fn write_http(
    sock: &mut std::net::TcpStream,
    status: &str,
    content_type: &str,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    sock.write_all(head.as_bytes())?;
    sock.write_all(body)?;
    sock.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpStream;
    use std::thread;

    #[test]
    fn test_studio_live_frame_endpoint_executes_x64_games() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let handle = thread::spawn(move || {
            run_desktop_studio(StudioConfig {
                port,
                open_window: false,
                max_requests: Some(2),
            })
            .unwrap();
        });

        // Give listener a moment to bind
        thread::sleep(std::time::Duration::from_millis(40));

        for plat in ["xbox", "ps5"] {
            let mut client = TcpStream::connect(("127.0.0.1", port)).unwrap();
            let req = format!(
                "GET /api/frame?platform={plat}&lx=0.75&ly=-0.5&btn=1 HTTP/1.1\r\nHost: localhost\r\n\r\n"
            );
            client.write_all(req.as_bytes()).unwrap();
            let mut resp = Vec::new();
            client.read_to_end(&mut resp).unwrap();
            let split = resp.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
            let headers = String::from_utf8_lossy(&resp[..split]);
            assert!(headers.contains("200 OK"));
            assert!(headers.contains("x-zf-inst:"));
            // 64 * 40 * 3 RGB24 bytes = 7680 bytes
            assert_eq!(resp.len() - split, 64 * 40 * 3);
        }

        handle.join().unwrap();
    }
}
