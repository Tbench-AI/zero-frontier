//! `zf-studio`: Zero-Frontier v0.4.0 Desktop Emulator Studio GUI & Stateful Console VM Server.
//!
//! Provides a zero-dependency native desktop launcher window (`msedge --app=...` / `chrome --app=...`
//! or system browser) backed by an embedded pure-Rust HTTP & binary RGB24 framebuffer streaming
//! engine. Holds persistent multi-frame `ConsoleSession` virtual machines supporting:
//! - Widescreen `160x96` UV-textured 3D (`ZFTX`), near-plane clipped, depth-buffered (`Z-buffer`)
//!   Xbox Series GDK (`PE32+`) & PS5 (`ELF64`) titles
//! - 36/36 Z3-proved Tbench Zero GPU kernels including FSR2/PSSR-style `taa_resolve`
//! - Portable `.zfsave` binary Save-State file export/import + instant `F5` / `F9` RAM snapshots
//! - One-click PNG Screenshot capture directly from the live Studio viewport
//! - Loading & booting external unencrypted `.exe` / `.elf` ROM files directly in the GUI
//! - Live `x86_64` + `SSE2` (`XMM0..XMM15`), VFS I/O & 3D triangle rasterizer telemetry + WebAudio synth

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::Command;

use zf_abi::CallingConvention;
use zf_core::{HostHardwareProfile, UnifiedPadState};
use zf_cpu::{
    build_playable_playstation_elf64_game, build_playable_ps5_3d_game_elf64,
    build_playable_xbox_3d_game_pe64, build_playable_xbox_gdk_game_pe64, ConsoleSession,
    ConsoleStateSnapshot,
};
use zf_loader::parse_executable;
use zf_zero_kernels::VERIFIED_KERNEL_CATALOG;

const STUDIO_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Zero-Frontier v0.4.0 — Multi-Console 3D Desktop Emulator Studio</title>
<style>
  :root {
    --bg: #070b13; --panel: #0f172a; --border: #1e293b;
    --accent: #10b981; --ps: #3b82f6; --amber: #f59e0b; --text: #f3f4f6; --muted: #94a3b8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { background: var(--bg); color: var(--text); display: grid; grid-template-columns: 332px 1fr; height: 100vh; overflow: hidden; }
  aside { background: var(--panel); border-right: 1px solid var(--border); padding: 15px; display: flex; flex-direction: column; gap: 10px; overflow-y: auto; }
  .brand { font-size: 17px; font-weight: 800; letter-spacing: 0.4px; display: flex; align-items: center; gap: 8px; }
  .badge { font-size: 10px; padding: 2px 7px; border-radius: 999px; background: rgba(16,185,129,0.18); color: #34d399; font-weight: 700; }
  .sec-title { font-size: 10px; text-transform: uppercase; letter-spacing: 1px; color: var(--muted); margin-top: 3px; font-weight: 700; }
  .card { background: #090e1a; border: 1px solid var(--border); border-radius: 9px; padding: 9px 11px; cursor: pointer; transition: 0.14s; }
  .card:hover { border-color: #334155; }
  .card.active-xbox { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
  .card.active-ps { border-color: var(--ps); box-shadow: 0 0 0 1px var(--ps); }
  .card.active-custom { border-color: var(--amber); box-shadow: 0 0 0 1px var(--amber); }
  .card h4 { font-size: 12.5px; margin-bottom: 3px; display: flex; justify-content: space-between; align-items: center; }
  .tag3d { font-size: 9px; padding: 1px 5px; border-radius: 4px; background: rgba(16,185,129,0.2); color: #6ee7b7; }
  .tag3d.ps { background: rgba(59,130,246,0.22); color: #93c5fd; }
  .card p { font-size: 10.5px; color: var(--muted); line-height: 1.35; }
  .ctrl-row { display: flex; flex-direction: column; gap: 2px; font-size: 11px; }
  .ctrl-row input[type=range] { width: 100%; accent-color: var(--accent); }
  .btn { background: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 7px; padding: 6px 10px; font-size: 11.5px; font-weight: 600; cursor: pointer; transition: 0.12s; }
  .btn:hover { background: #334155; }
  .btn.primary { background: var(--accent); color: #04130d; border-color: var(--accent); }
  .btn.amber { background: rgba(245,158,11,0.18); color: #fcd34d; border-color: #d97706; }
  .rom-row { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  main { display: flex; flex-direction: column; padding: 13px 17px; gap: 10px; overflow-y: auto; }
  .topbar { display: flex; justify-content: space-between; align-items: center; background: var(--panel); border: 1px solid var(--border); padding: 8px 13px; border-radius: 10px; font-size: 11.5px; flex-wrap: wrap; gap: 8px; }
  .toolbar { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  .metrics { display: flex; gap: 13px; color: #cbd5e1; font-family: ui-monospace, monospace; font-size: 11.5px; }
  .metrics span b { color: #34d399; }
  .viewport-wrap { position: relative; background: #03060c; border: 1px solid var(--border); border-radius: 12px; display: flex; align-items: center; justify-content: center; flex: 1; min-height: 360px; overflow: hidden; }
  canvas { width: 100%; height: 100%; max-width: 980px; max-height: 588px; image-rendering: pixelated; border-radius: 6px; }
  .hud-pill { position: absolute; top: 10px; left: 10px; background: rgba(7,11,19,0.84); border: 1px solid var(--border); border-radius: 8px; padding: 7px 11px; font-size: 11px; font-family: ui-monospace, monospace; line-height: 1.45; }
  .toast-pill { position: absolute; top: 10px; right: 10px; background: rgba(16,185,129,0.18); border: 1px solid var(--accent); color: #6ee7b7; border-radius: 8px; padding: 6px 11px; font-size: 11px; font-family: ui-monospace, monospace; display: none; }
  .bottom-grid { display: grid; grid-template-columns: 1fr 1.25fr; gap: 12px; }
  .box { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px; font-size: 11.5px; }
  .box h3 { font-size: 11px; text-transform: uppercase; color: var(--muted); margin-bottom: 7px; letter-spacing: 0.6px; }
  pre { background: #050811; border: 1px solid var(--border); border-radius: 6px; padding: 8px; font-size: 11px; color: #a7f3d0; max-height: 124px; overflow: auto; font-family: ui-monospace, monospace; white-space: pre-wrap; }
  .pad-btns { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }
  .pad-btns button { width: 42px; height: 32px; border-radius: 6px; border: 1px solid #334155; background: #1e293b; color: #fff; font-weight: 700; cursor: pointer; user-select: none; }
  .pad-btns button:active { background: var(--accent); color: #000; }
  .dbg-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-bottom: 7px; font-family: ui-monospace, monospace; font-size: 10.5px; }
  .dbg-cell { background: #070b14; border: 1px solid var(--border); border-radius: 6px; padding: 5px 7px; }
  .dbg-cell span { color: var(--muted); display: block; font-size: 9.5px; }
  .dbg-cell b { color: #93c5fd; }
</style>
</head>
<body>
<aside>
  <div class="brand">ZERO-FRONTIER <span class="badge">v0.4.0 · 3D + TAA + 36/36 Z3</span></div>
  <div style="font-size:10.5px;color:var(--muted);">Clean-Room x86_64 + SSE2 Console VM &amp; Tbench Zero 3D Runtime</div>

  <div class="sec-title">Textured 3D Widescreen Titles (ZFTX + TAA + VFS)</div>
  <div id="card-xbox-3d" class="card active-xbox" onclick="selectPlatform('xbox-3d')">
    <h4>Xbox Series X|S — 3D Starfighter <span class="tag3d">ZFTX PE32+</span></h4>
    <p>160x96 UV-textured 3D runway &amp; portals, near-plane clipper, VFS manifest I/O &amp; TAA (D3D12Submit3DScene).</p>
  </div>
  <div id="card-ps5-3d" class="card" onclick="selectPlatform('ps5-3d')">
    <h4>PlayStation 5 — 3D Cyber Arena <span class="tag3d ps">ZFTX ELF64</span></h4>
    <p>Prospero ELF64 (SysV FreeBSD ABI) UV-textured 3D starfighter, /app0 VFS syscalls &amp; sceAgcSubmit3DScene.</p>
  </div>

  <div class="sec-title">2D Tiled Homebrew &amp; Custom ROM Slot</div>
  <div id="card-xbox" class="card" onclick="selectPlatform('xbox')">
    <h4>Xbox Series S|X — 2D GDK Homebrew (.exe)</h4>
    <p>PE32+ x86_64 calling XGameRuntimeInitialize, VirtualAlloc &amp; D3D12PresentTiledFrame.</p>
  </div>
  <div id="card-ps5" class="card" onclick="selectPlatform('ps5')">
    <h4>PS5 Prospero / PS4 Orbis — 2D Homebrew (.elf)</h4>
    <p>ELF64 x86_64 calling sys_mmap, scePadReadState &amp; sceVideoOutSubmitFlip.</p>
  </div>
  <div id="card-custom" class="card" style="display:none;" onclick="selectPlatform('custom')">
    <h4><span id="custom-title">Custom Loaded ROM</span> <span class="tag3d" style="color:#fcd34d;">USER ROM</span></h4>
    <p id="custom-desc">External unencrypted PE32+ / ELF64 executable running inside W^X sandbox.</p>
  </div>

  <div class="sec-title">Load External ROM (.exe / .elf) &amp; .zfsave Files</div>
  <input id="file-in" type="file" style="font-size:10.5px;color:var(--muted);"/>
  <div class="rom-row">
    <button class="btn amber" onclick="loadAndBootRom()">Boot ROM</button>
    <button class="btn" onclick="inspectSelectedFile()">Inspect ABI</button>
  </div>
  <input id="zfsave-in" type="file" accept=".zfsave" style="display:none;" onchange="uploadZfsaveFile(this)"/>
  <div class="rom-row">
    <button class="btn" onclick="exportZfsave()">Export .zfsave</button>
    <button class="btn" onclick="document.getElementById('zfsave-in').click()">Import .zfsave</button>
  </div>

  <div class="sec-title">36/36 Z3-Verified Zero GPU Post-Processing</div>
  <div class="ctrl-row">
    <label>HDR10 ACES Exposure: <span id="lbl-exp">1.25</span></label>
    <input id="sl-exp" type="range" min="0.2" max="4.0" step="0.05" value="1.25"/>
  </div>
  <div class="ctrl-row">
    <label>3D Motion Frame Warp (dt): <span id="lbl-dt">0.50</span></label>
    <input id="sl-dt" type="range" min="0.0" max="1.0" step="0.05" value="0.50"/>
  </div>
  <div class="ctrl-row">
    <label>TAA Temporal Resolve (&alpha;): <span id="lbl-taa">0.72</span></label>
    <input id="sl-taa" type="range" min="0.0" max="0.95" step="0.02" value="0.72"/>
  </div>
  <div class="ctrl-row">
    <label>CAS Spatial Sharpness: <span id="lbl-cas">0.65</span></label>
    <input id="sl-cas" type="range" min="0.0" max="1.0" step="0.05" value="0.65"/>
  </div>
</aside>

<main>
  <div class="topbar">
    <div class="toolbar">
      <button class="btn primary" onclick="toggleRun()" id="btn-run">Pause</button>
      <button class="btn" onclick="saveState()" title="Hotkey: F5">Save State (F5)</button>
      <button class="btn" onclick="loadState()" title="Hotkey: F9">Load State (F9)</button>
      <button class="btn" onclick="resetConsole()">Reset VM</button>
      <button class="btn" onclick="savePngScreenshot()">PNG Shot</button>
      <button class="btn" onclick="toggleAudio()" id="btn-audio">Audio: OFF</button>
      <button class="btn" onclick="toggleFullscreen()">Fullscreen</button>
    </div>
    <div class="metrics">
      <span>Frame: <b id="m-frame">0</b></span>
      <span>3D Tris: <b id="m-tris">0</b></span>
      <span>Score: <b id="m-score">0</b></span>
      <span>CPU: <b id="m-inst">0</b> inst</span>
      <span>Zero GPU: <b id="m-us">0</b> &mu;s</span>
    </div>
  </div>

  <div class="viewport-wrap" id="vp-wrap">
    <canvas id="screen" width="160" height="96"></canvas>
    <div class="hud-pill" id="hud-overlay">
      Booting clean-room x86_64 + SSE2 ZFTX 3D console VM...
    </div>
    <div class="toast-pill" id="toast"></div>
  </div>

  <div class="bottom-grid">
    <div class="box">
      <h3>Controller Bridge (XInput + DualSense + Keyboard)</h3>
      <div id="host-info" style="color:var(--muted);margin-bottom:5px;font-size:10.5px;">Probing host SIMD &amp; GPU backend...</div>
      <div style="color:var(--muted);margin-bottom:4px;">Fly with <b>WASD / Arrows</b>, hold <b>Space</b> for Plasma Afterburner, or connect Xbox / DualSense controller:</div>
      <div class="pad-btns">
        <button onmousedown="vpad(-1,0,0)" onmouseup="vpad(0,0,0)">&larr;</button>
        <button onmousedown="vpad(0,-1,0)" onmouseup="vpad(0,0,0)">&uarr;</button>
        <button onmousedown="vpad(0,1,0)" onmouseup="vpad(0,0,0)">&darr;</button>
        <button onmousedown="vpad(1,0,0)" onmouseup="vpad(0,0,0)">&rarr;</button>
        <button style="width:110px" onmousedown="vpad(0,0,1)" onmouseup="vpad(0,0,0)">Boost (A / Cross)</button>
      </div>
    </div>
    <div class="box">
      <h3>x86_64 + SSE2, Sandboxed VFS &amp; Z3 Kernel Telemetry</h3>
      <div class="dbg-grid">
        <div class="dbg-cell"><span>SSE2 XMM0[0..3]</span><b id="d-xmm">[0, 0, 0, 0]</b></div>
        <div class="dbg-cell"><span>HLE Calls / W^X</span><b id="d-hle">0 calls / 0</b></div>
        <div class="dbg-cell"><span>VFS File Ops</span><b id="d-vfs">0 ops</b></div>
        <div class="dbg-cell"><span>Spatial Audio</span><b id="d-freq">329.6 Hz</b></div>
      </div>
      <pre id="inspector-out">Loading 36/36 Z3-proved Tbench Zero GPU kernels...</pre>
    </div>
  </div>
</main>

<script>
let platform = 'xbox-3d';
let running = true;
let keys = {};
let vStick = [0, 0, 0];
let audioCtx = null;
let audioOsc = null;
let audioGain = null;
let audioEnabled = false;

const canvas = document.getElementById('screen');
const ctx = canvas.getContext('2d');

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.style.display = 'block';
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => { t.style.display = 'none'; }, 2400);
}

window.addEventListener('keydown', e => {
  keys[e.code] = true;
  if (e.code === 'F5') { e.preventDefault(); saveState(); }
  if (e.code === 'F9') { e.preventDefault(); loadState(); }
});
window.addEventListener('keyup', e => { keys[e.code] = false; });
function vpad(x, y, b) { vStick = [x, y, b]; }

function selectPlatform(p) {
  platform = p;
  const cards = ['xbox-3d', 'ps5-3d', 'xbox', 'ps5', 'custom'];
  for (const c of cards) {
    const el = document.getElementById('card-' + c);
    if (!el) continue;
    let cls = 'card';
    if (c === p) {
      cls += c.startsWith('ps') ? ' active-ps' : (c === 'custom' ? ' active-custom' : ' active-xbox');
    }
    el.className = cls;
  }
}

function toggleRun() {
  running = !running;
  document.getElementById('btn-run').textContent = running ? 'Pause' : 'Resume';
}

function toggleFullscreen() {
  const vp = document.getElementById('vp-wrap');
  if (!document.fullscreenElement) vp.requestFullscreen().catch(() => {});
  else document.exitFullscreen().catch(() => {});
}

function savePngScreenshot() {
  const link = document.createElement('a');
  link.download = `zero-frontier-${platform}-f${document.getElementById('m-frame').textContent}.png`;
  link.href = canvas.toDataURL('image/png');
  link.click();
  showToast('Saved PNG Screenshot');
}

function exportZfsave() {
  window.location.href = `/api/export-state?platform=${encodeURIComponent(platform)}`;
  showToast(`Exported ${platform}.zfsave`);
}

async function uploadZfsaveFile(input) {
  if (!input.files || !input.files[0]) return;
  const buf = await input.files[0].arrayBuffer();
  const r = await fetch(`/api/import-state?platform=${encodeURIComponent(platform)}`, { method: 'POST', body: buf });
  const d = await r.json();
  if (d.status === 'ok') showToast(`Imported .zfsave -> Frame #${d.restored_frame}`);
  else showToast(d.error || 'Invalid .zfsave file');
  input.value = '';
}

function toggleAudio() {
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    audioCtx = new AC();
    audioOsc = audioCtx.createOscillator();
    audioOsc.type = 'triangle';
    audioGain = audioCtx.createGain();
    audioGain.gain.value = 0.0;
    audioOsc.connect(audioGain);
    audioGain.connect(audioCtx.destination);
    audioOsc.start();
  }
  audioEnabled = !audioEnabled;
  if (audioCtx.state === 'suspended') audioCtx.resume();
  audioGain.gain.setTargetAtTime(audioEnabled ? 0.08 : 0.0, audioCtx.currentTime, 0.03);
  document.getElementById('btn-audio').textContent = audioEnabled ? 'Audio: ON' : 'Audio: OFF';
}

async function saveState() {
  const r = await fetch(`/api/save-state?platform=${platform}`, { method: 'POST' });
  const d = await r.json();
  if (d.status === 'ok') showToast(`Saved VM State @ Frame #${d.saved_frame}`);
}

async function loadState() {
  const r = await fetch(`/api/load-state?platform=${platform}`, { method: 'POST' });
  const d = await r.json();
  if (d.status === 'ok') showToast(`Restored VM State -> Frame #${d.restored_frame}`);
  else showToast(d.error || 'No saved state yet (press F5 first)');
}

async function resetConsole() {
  const r = await fetch(`/api/reset?platform=${platform}`, { method: 'POST' });
  const d = await r.json();
  if (d.status === 'ok') showToast(`Console VM Hard Reset (${platform})`);
}

async function inspectSelectedFile() {
  const input = document.getElementById('file-in');
  if (!input.files || !input.files[0]) { showToast('Choose a .exe or .elf file first'); return; }
  const buf = await input.files[0].arrayBuffer();
  const r = await fetch('/api/inspect', { method: 'POST', body: buf });
  document.getElementById('inspector-out').textContent = await r.text();
}

async function loadAndBootRom() {
  const input = document.getElementById('file-in');
  if (!input.files || !input.files[0]) { showToast('Choose a .exe or .elf ROM file first'); return; }
  const file = input.files[0];
  const buf = await file.arrayBuffer();
  const r = await fetch(`/api/load-rom?name=${encodeURIComponent(file.name)}`, { method: 'POST', body: buf });
  const d = await r.json();
  if (d.status === 'ok') {
    const card = document.getElementById('card-custom');
    card.style.display = 'block';
    document.getElementById('custom-title').textContent = file.name;
    document.getElementById('custom-desc').textContent = `${d.platform} | Entry ${d.entry_point_va} | ${d.segments} W^X segs`;
    document.getElementById('inspector-out').textContent =
      `Booted External ROM: ${file.name}\nPlatform : ${d.platform}\nEntry VA : ${d.entry_point_va}\nSHA-256  : ${d.sha256}`;
    selectPlatform('custom');
    showToast(`Booted ${file.name} (${d.platform})`);
  } else {
    document.getElementById('inspector-out').textContent = `ROM Boot Refused:\n${d.error}`;
    showToast('Clean-Room Loader Refused Binary');
  }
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
    `Host: ${d.os}/${d.arch} (${d.simd_tier}) | GPU Target: ${d.preferred_gpu_backend} | ${d.verified_zero_kernels} Z3 Kernels`;
  const kr = await fetch('/api/kernels');
  const kl = await kr.json();
  document.getElementById('inspector-out').textContent =
    "36/36 Z3-Proved Tbench Zero GPU Kernels Active:\n" +
    kl.map(k => `• ${k.name}: ${k.summary}`).join("\n");
}

async function tick() {
  if (running) {
    const exp = document.getElementById('sl-exp').value;
    const dt = document.getElementById('sl-dt').value;
    const taa = document.getElementById('sl-taa').value;
    const cas = document.getElementById('sl-cas').value;
    document.getElementById('lbl-exp').textContent = Number(exp).toFixed(2);
    document.getElementById('lbl-dt').textContent = Number(dt).toFixed(2);
    document.getElementById('lbl-taa').textContent = Number(taa).toFixed(2);
    document.getElementById('lbl-cas').textContent = Number(cas).toFixed(2);

    const c = readControls();
    try {
      const url = `/api/frame?platform=${platform}&lx=${c.lx.toFixed(3)}&ly=${c.ly.toFixed(3)}&btn=${c.btn}&exp=${exp}&dt=${dt}&taa=${taa}&cas=${cas}`;
      const res = await fetch(url);
      if (res.ok) {
        const w = parseInt(res.headers.get('x-zf-w') || '160', 10);
        const h = parseInt(res.headers.get('x-zf-h') || '96', 10);
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
        }
        const rgb = new Uint8Array(await res.arrayBuffer());
        const img = ctx.createImageData(w, h);
        for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
          img.data[j] = rgb[i];
          img.data[j + 1] = rgb[i + 1];
          img.data[j + 2] = rgb[i + 2];
          img.data[j + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);

        const freq = parseFloat(res.headers.get('x-zf-freq') || '329.6');
        if (audioEnabled && audioOsc && audioCtx) {
          audioOsc.frequency.setTargetAtTime(freq, audioCtx.currentTime, 0.025);
        }

        document.getElementById('m-frame').textContent = res.headers.get('x-zf-frame') || '0';
        document.getElementById('m-tris').textContent = res.headers.get('x-zf-tris') || '0';
        document.getElementById('m-score').textContent = res.headers.get('x-zf-score') || '0';
        document.getElementById('m-inst').textContent = res.headers.get('x-zf-inst') || '0';
        document.getElementById('m-us').textContent = res.headers.get('x-zf-us') || '0';
        document.getElementById('d-xmm').textContent = res.headers.get('x-zf-xmm0') || '[0,0,0,0]';
        document.getElementById('d-hle').textContent =
          `${res.headers.get('x-zf-hle') || '0'} calls / ${res.headers.get('x-zf-regions') || '0'} regs`;
        document.getElementById('d-vfs').textContent = `${res.headers.get('x-zf-vfs') || '0'} ops`;
        document.getElementById('d-freq').textContent = `${freq.toFixed(1)} Hz`;
        document.getElementById('hud-overlay').innerHTML =
          `Target   : ${res.headers.get('x-zf-plat')} (${w}x${h} ZFTX HDR + TAA -> Zero Pipeline)<br/>` +
          `Coords   : HUD ${res.headers.get('x-zf-pos')} | SHA ${(res.headers.get('x-zf-sha') || '').slice(0, 18)}...<br/>` +
          `Controls : WASD / Arrows (Steer 3D) · Space (Afterburner) · F5 Save · F9 Load`;
      }
    } catch (_) {}
  }
  setTimeout(tick, 45);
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

struct StudioVm {
    sessions: HashMap<String, ConsoleSession>,
    saved_states: HashMap<String, ConsoleStateSnapshot>,
    custom_rom_name: Option<String>,
}

impl StudioVm {
    fn new() -> Self {
        let mut sessions = HashMap::new();
        sessions.insert(
            "xbox-3d".to_string(),
            ConsoleSession::from_rom_bytes(build_playable_xbox_3d_game_pe64())
                .expect("valid built-in xbox-3d PE32+"),
        );
        sessions.insert(
            "ps5-3d".to_string(),
            ConsoleSession::from_rom_bytes(build_playable_ps5_3d_game_elf64())
                .expect("valid built-in ps5-3d ELF64"),
        );
        sessions.insert(
            "xbox".to_string(),
            ConsoleSession::from_rom_bytes(build_playable_xbox_gdk_game_pe64())
                .expect("valid built-in xbox 2D PE32+"),
        );
        sessions.insert(
            "ps5".to_string(),
            ConsoleSession::from_rom_bytes(build_playable_playstation_elf64_game(true))
                .expect("valid built-in ps5 2D ELF64"),
        );
        sessions.insert(
            "ps4".to_string(),
            ConsoleSession::from_rom_bytes(build_playable_playstation_elf64_game(false))
                .expect("valid built-in ps4 2D ELF64"),
        );
        Self {
            sessions,
            saved_states: HashMap::new(),
            custom_rom_name: None,
        }
    }
}

/// Starts the Zero-Frontier v0.4.0 Desktop Emulator Studio local backend and launches the desktop app window.
pub fn run_desktop_studio(cfg: StudioConfig) -> std::io::Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", cfg.port))?;
    let bound_port = listener.local_addr()?.port();
    let url = format!("http://127.0.0.1:{bound_port}");

    println!("Zero-Frontier v0.4.0 Desktop Emulator Studio listening on {url}");
    if cfg.open_window {
        launch_native_app_window(&url);
    }

    let mut vm = StudioVm::new();
    let mut served = 0usize;
    for stream in listener.incoming() {
        let Ok(mut sock) = stream else {
            continue;
        };
        let _ = handle_connection(&mut sock, &mut vm);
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
                    .args([app_arg.as_str(), "--window-size=1280,820"])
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

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn read_http_body(
    sock: &mut std::net::TcpStream,
    req_head: &str,
    initial: &[u8],
) -> std::io::Result<Vec<u8>> {
    let content_len = req_head
        .lines()
        .find_map(|l| {
            let lower = l.to_ascii_lowercase();
            lower
                .strip_prefix("content-length:")
                .and_then(|v| v.trim().parse::<usize>().ok())
        })
        .unwrap_or(0);
    let mut body = initial.to_vec();
    while body.len() < content_len && body.len() < 16 * 1024 * 1024 {
        let mut chunk = [0u8; 8192];
        let r = sock.read(&mut chunk)?;
        if r == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..r]);
    }
    if body.len() > content_len && content_len > 0 {
        body.truncate(content_len);
    }
    Ok(body)
}

fn handle_connection(sock: &mut std::net::TcpStream, vm: &mut StudioVm) -> std::io::Result<()> {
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
    let req_head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let first_line = req_head.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let full_path = parts.next().unwrap_or("/");
    let (path, query) = full_path.split_once('?').unwrap_or((full_path, ""));

    match (method, path) {
        ("GET", "/") => write_http(
            sock,
            "200 OK",
            "text/html; charset=utf-8",
            &[],
            STUDIO_HTML.as_bytes(),
        ),
        ("GET", "/api/doctor") => {
            let hw = HostHardwareProfile::detect();
            let custom_str = vm.custom_rom_name.as_deref().unwrap_or("");
            let body = format!(
                "{{\"version\":\"0.4.0\",\"os\":\"{}\",\"arch\":\"{}\",\"simd_tier\":\"{}\",\"preferred_gpu_backend\":\"{}\",\"verified_zero_kernels\":{},\"custom_rom\":\"{}\"}}",
                hw.os,
                hw.arch,
                hw.simd_tier,
                hw.preferred_gpu_backend.zero_target_id(),
                VERIFIED_KERNEL_CATALOG.len(),
                escape_json_str(custom_str)
            );
            write_http(sock, "200 OK", "application/json", &[], body.as_bytes())
        }
        ("GET", "/api/kernels") => {
            let mut items = Vec::with_capacity(VERIFIED_KERNEL_CATALOG.len());
            for k in VERIFIED_KERNEL_CATALOG {
                items.push(format!(
                    "{{\"name\":\"{}\",\"summary\":\"{}\"}}",
                    k.name, k.summary
                ));
            }
            let body = format!("[{}]", items.join(","));
            write_http(sock, "200 OK", "application/json", &[], body.as_bytes())
        }
        ("GET", "/api/frame") => {
            let plat = parse_query_str(query, "platform", "xbox-3d");
            let lx = parse_query_f32(query, "lx", 0.0);
            let ly = parse_query_f32(query, "ly", 0.0);
            let btn = parse_query_f32(query, "btn", 0.0) as u32;
            let exp = parse_query_f32(query, "exp", 1.25);
            let dt = parse_query_f32(query, "dt", 0.5);
            let taa = parse_query_f32(query, "taa", 0.72);
            let cas = parse_query_f32(query, "cas", 0.65);

            let slot_key = if vm.sessions.contains_key(plat) {
                plat
            } else if plat == "custom" {
                return write_http(
                    sock,
                    "400 Bad Request",
                    "text/plain",
                    &[],
                    b"no custom ROM loaded yet",
                );
            } else {
                "xbox-3d"
            };

            let pad = UnifiedPadState {
                buttons_mask: btn,
                left_stick: (lx, ly),
                ..Default::default()
            };

            let sess = vm.sessions.get_mut(slot_key).expect("session slot present");
            match sess.step_frame_with_options(pad, exp, dt, taa, cas) {
                Ok((rep, frame)) => {
                    let h_w = frame.width.to_string();
                    let h_h = frame.height.to_string();
                    let h_inst = rep.instructions_executed.to_string();
                    let h_hle = rep.hle_calls_dispatched.to_string();
                    let h_vfs = rep.vfs_ops_count.to_string();
                    let h_us = frame.telemetry.total_us().to_string();
                    let h_pos = format!("({},{})", rep.player_pos.0, rep.player_pos.1);
                    let h_frame = rep.frame_number.to_string();
                    let h_tris = rep.triangles_3d.to_string();
                    let h_score = rep.score.to_string();
                    let h_freq = format!("{:.1}", rep.audio_freq_hz);
                    let h_xmm0 = format!(
                        "[{:.2},{:.2},{:.2},{:.2}]",
                        rep.last_xmm0[0], rep.last_xmm0[1], rep.last_xmm0[2], rep.last_xmm0[3]
                    );
                    let h_regions = rep.mapped_regions.to_string();
                    let h_plat = rep.platform.as_str();
                    let extra = [
                        ("x-zf-w", h_w.as_str()),
                        ("x-zf-h", h_h.as_str()),
                        ("x-zf-inst", h_inst.as_str()),
                        ("x-zf-hle", h_hle.as_str()),
                        ("x-zf-vfs", h_vfs.as_str()),
                        ("x-zf-us", h_us.as_str()),
                        ("x-zf-pos", h_pos.as_str()),
                        ("x-zf-frame", h_frame.as_str()),
                        ("x-zf-tris", h_tris.as_str()),
                        ("x-zf-score", h_score.as_str()),
                        ("x-zf-freq", h_freq.as_str()),
                        ("x-zf-xmm0", h_xmm0.as_str()),
                        ("x-zf-regions", h_regions.as_str()),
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
                    write_http(
                        sock,
                        "500 Internal Server Error",
                        "text/plain",
                        &[],
                        msg.as_bytes(),
                    )
                }
            }
        }
        ("POST", "/api/save-state") => {
            let plat = parse_query_str(query, "platform", "xbox-3d");
            let Some(sess) = vm.sessions.get(plat) else {
                return write_http(
                    sock,
                    "404 Not Found",
                    "application/json",
                    &[],
                    b"{\"status\":\"error\",\"error\":\"unknown platform slot\"}",
                );
            };
            let snap = sess.save_state();
            let fnum = snap.frame_number;
            vm.saved_states.insert(plat.to_string(), snap);
            let body = format!(
                "{{\"status\":\"ok\",\"platform\":\"{}\",\"saved_frame\":{}}}",
                escape_json_str(plat),
                fnum
            );
            write_http(sock, "200 OK", "application/json", &[], body.as_bytes())
        }
        ("POST", "/api/load-state") => {
            let plat = parse_query_str(query, "platform", "xbox-3d");
            let Some(snap) = vm.saved_states.get(plat).cloned() else {
                return write_http(
                    sock,
                    "404 Not Found",
                    "application/json",
                    &[],
                    b"{\"status\":\"missing\",\"error\":\"no saved state for active title\"}",
                );
            };
            let Some(sess) = vm.sessions.get_mut(plat) else {
                return write_http(
                    sock,
                    "404 Not Found",
                    "application/json",
                    &[],
                    b"{\"status\":\"error\",\"error\":\"unknown platform slot\"}",
                );
            };
            sess.load_state(&snap);
            let body = format!(
                "{{\"status\":\"ok\",\"platform\":\"{}\",\"restored_frame\":{}}}",
                escape_json_str(plat),
                snap.frame_number
            );
            write_http(sock, "200 OK", "application/json", &[], body.as_bytes())
        }
        ("GET", "/api/export-state") => {
            let plat = parse_query_str(query, "platform", "xbox-3d");
            let Some(sess) = vm.sessions.get(plat) else {
                return write_http(
                    sock,
                    "404 Not Found",
                    "text/plain",
                    &[],
                    b"unknown platform slot",
                );
            };
            let snap = sess.save_state();
            let blob = snap.to_zfsave_bytes();
            let disp = format!("attachment; filename=\"{plat}-f{}.zfsave\"", snap.frame_number);
            let extra = [("Content-Disposition", disp.as_str())];
            write_http(sock, "200 OK", "application/octet-stream", &extra, &blob)
        }
        ("POST", "/api/import-state") => {
            let plat = parse_query_str(query, "platform", "xbox-3d");
            let body = read_http_body(sock, &req_head, &buf[header_end..n])?;
            let Some(sess) = vm.sessions.get_mut(plat) else {
                return write_http(
                    sock,
                    "404 Not Found",
                    "application/json",
                    &[],
                    b"{\"status\":\"error\",\"error\":\"unknown platform slot\"}",
                );
            };
            match ConsoleStateSnapshot::from_zfsave_bytes(&body) {
                Ok(snap) => {
                    let fnum = snap.frame_number;
                    sess.load_state(&snap);
                    vm.saved_states.insert(plat.to_string(), snap);
                    let resp = format!(
                        "{{\"status\":\"ok\",\"platform\":\"{}\",\"restored_frame\":{}}}",
                        escape_json_str(plat),
                        fnum
                    );
                    write_http(sock, "200 OK", "application/json", &[], resp.as_bytes())
                }
                Err(msg) => {
                    let resp = format!(
                        "{{\"status\":\"error\",\"error\":\"{}\"}}",
                        escape_json_str(msg)
                    );
                    write_http(
                        sock,
                        "400 Bad Request",
                        "application/json",
                        &[],
                        resp.as_bytes(),
                    )
                }
            }
        }
        ("POST", "/api/reset") => {
            let plat = parse_query_str(query, "platform", "xbox-3d");
            let Some(sess) = vm.sessions.get_mut(plat) else {
                return write_http(
                    sock,
                    "404 Not Found",
                    "application/json",
                    &[],
                    b"{\"status\":\"error\",\"error\":\"unknown platform slot\"}",
                );
            };
            match sess.reset() {
                Ok(()) => {
                    let body = format!(
                        "{{\"status\":\"ok\",\"platform\":\"{}\",\"frame_number\":0}}",
                        escape_json_str(plat)
                    );
                    write_http(sock, "200 OK", "application/json", &[], body.as_bytes())
                }
                Err(e) => {
                    let body = format!(
                        "{{\"status\":\"error\",\"error\":\"{}\"}}",
                        escape_json_str(&format!("{e:?}"))
                    );
                    write_http(
                        sock,
                        "500 Internal Server Error",
                        "application/json",
                        &[],
                        body.as_bytes(),
                    )
                }
            }
        }
        ("POST", "/api/load-rom") => {
            let rom_name = parse_query_str(query, "name", "uploaded_rom.bin");
            let body = read_http_body(sock, &req_head, &buf[header_end..n])?;
            match ConsoleSession::from_rom_bytes(body) {
                Ok(sess) => {
                    let resp = format!(
                        "{{\"status\":\"ok\",\"slot\":\"custom\",\"platform\":\"{}\",\"entry_point_va\":\"0x{:016x}\",\"sha256\":\"{}\",\"segments\":{}}}",
                        sess.image.platform,
                        sess.image.entry_point_va,
                        sess.image.sha256,
                        sess.image.segments.len()
                    );
                    vm.custom_rom_name = Some(rom_name.to_string());
                    vm.sessions.insert("custom".to_string(), sess);
                    write_http(sock, "200 OK", "application/json", &[], resp.as_bytes())
                }
                Err(e) => {
                    let resp = format!(
                        "{{\"status\":\"rejected\",\"error\":\"{}\"}}",
                        escape_json_str(&format!("{e:?}"))
                    );
                    write_http(
                        sock,
                        "400 Bad Request",
                        "application/json",
                        &[],
                        resp.as_bytes(),
                    )
                }
            }
        }
        ("POST", "/api/inspect") => {
            let body = read_http_body(sock, &req_head, &buf[header_end..n])?;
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
            write_http(
                sock,
                "200 OK",
                "text/plain; charset=utf-8",
                &[],
                report.as_bytes(),
            )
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

    fn send_raw_http(port: u16, req_head: &str, body: &[u8]) -> (String, Vec<u8>) {
        let mut client = TcpStream::connect(("127.0.0.1", port)).unwrap();
        client.write_all(req_head.as_bytes()).unwrap();
        if !body.is_empty() {
            client.write_all(body).unwrap();
        }
        let mut resp = Vec::new();
        client.read_to_end(&mut resp).unwrap();
        let split = resp.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        let headers = String::from_utf8_lossy(&resp[..split]).into_owned();
        (headers, resp[split..].to_vec())
    }

    #[test]
    fn test_studio_v04_zftx_taa_zfsave_export_import_and_custom_rom() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let handle = thread::spawn(move || {
            run_desktop_studio(StudioConfig {
                port,
                open_window: false,
                max_requests: Some(8),
            })
            .unwrap();
        });

        thread::sleep(std::time::Duration::from_millis(40));

        // 1. Frame 1 on widescreen 160x96 ZFTX Textured 3D Xbox Series X|S Starfighter
        let (h1, b1) = send_raw_http(
            port,
            "GET /api/frame?platform=xbox-3d&lx=0.85&ly=-0.5&btn=1&taa=0.75 HTTP/1.1\r\nHost: localhost\r\n\r\n",
            &[],
        );
        assert!(h1.contains("200 OK"));
        assert!(h1.contains("x-zf-w: 160"));
        assert!(h1.contains("x-zf-h: 96"));
        assert!(h1.contains("x-zf-vfs: 3"));
        assert_eq!(b1.len(), 160 * 96 * 3);

        // 2. Export binary `.zfsave` snapshot over HTTP after frame 1
        let (he, zfsave_bytes) = send_raw_http(
            port,
            "GET /api/export-state?platform=xbox-3d HTTP/1.1\r\nHost: localhost\r\n\r\n",
            &[],
        );
        assert!(he.contains("200 OK"));
        assert!(zfsave_bytes.starts_with(b"ZFSAVE04"));

        // 3. Step frame 2 and frame 3 (advancing 3D flight position + TAA temporal history)
        let (_h2, b2) = send_raw_http(
            port,
            "GET /api/frame?platform=xbox-3d&lx=0.85&ly=-0.5&btn=1&taa=0.75 HTTP/1.1\r\nHost: localhost\r\n\r\n",
            &[],
        );
        let (_h3, b3) = send_raw_http(
            port,
            "GET /api/frame?platform=xbox-3d&lx=0.85&ly=-0.5&btn=1&taa=0.75 HTTP/1.1\r\nHost: localhost\r\n\r\n",
            &[],
        );
        assert_ne!(b2, b3);

        // 4. Import `.zfsave` binary back -> next identical step must match frame 2 bit-for-bit!
        let imp_req = format!(
            "POST /api/import-state?platform=xbox-3d HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
            zfsave_bytes.len()
        );
        let (hi, _bi) = send_raw_http(port, &imp_req, &zfsave_bytes);
        assert!(hi.contains("200 OK"));
        let (h2_replay, b2_replay) = send_raw_http(
            port,
            "GET /api/frame?platform=xbox-3d&lx=0.85&ly=-0.5&btn=1&taa=0.75 HTTP/1.1\r\nHost: localhost\r\n\r\n",
            &[],
        );
        assert!(h2_replay.contains("x-zf-frame: 2"));
        assert_eq!(b2, b2_replay);

        // 5. Upload & boot an external PS5 3D ELF64 ROM via POST /api/load-rom and execute a frame!
        let custom_rom = build_playable_ps5_3d_game_elf64();
        let load_req = format!(
            "POST /api/load-rom?name=ps5_cyber.elf HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
            custom_rom.len()
        );
        let (hr, br) = send_raw_http(port, &load_req, &custom_rom);
        assert!(hr.contains("200 OK"));
        assert!(String::from_utf8_lossy(&br).contains("playstation-prospero-ps5"));

        let (hc, bc) = send_raw_http(
            port,
            "GET /api/frame?platform=custom&lx=-0.75&btn=1 HTTP/1.1\r\nHost: localhost\r\n\r\n",
            &[],
        );
        assert!(hc.contains("200 OK"));
        assert!(hc.contains("x-zf-plat: playstation-prospero-ps5"));
        assert_eq!(bc.len(), 160 * 96 * 3);

        handle.join().unwrap();
    }
}
