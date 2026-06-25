from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.responses import HTMLResponse
from fastapi.responses import StreamingResponse

from .config import DemoConfig
from .session import DigitalHumanSession
from .tts import save_synthesized_text
from .tts import stream_synthesized_text


app = FastAPI(title="Digital Human Demo")

TEST_AUDIO_DIR = Path(os.environ.get("DIGITAL_HUMAN_TEST_AUDIO_DIR", r"C:\Users\27719\Desktop\测试音频"))
TEST_SCENARIO = {
    "id": "ticket_child",
    "label": "门票价格，再补充儿童票",
    "turns": [
        {"turn": 1, "label": "你好你好", "filename": "你好你好.m4a"},
        {"turn": 2, "label": "我想问一下门票价格是多少", "filename": "我想问一下门票价格是多少.m4a"},
        {"turn": 3, "label": "重点是儿童票", "filename": "重点是儿童票.m4a"},
    ],
}
SESSIONS: dict[str, DigitalHumanSession] = {}


def _convert_audio_to_omni_wav(input_path: str | Path) -> str:
    output = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    output_path = output.name
    output.close()
    command = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        output_path,
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        Path(output_path).unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="ffmpeg not found; please upload WAV or install ffmpeg") from exc
    except subprocess.CalledProcessError as exc:
        Path(output_path).unlink(missing_ok=True)
        detail = (exc.stderr or str(exc)).strip()
        raise HTTPException(status_code=400, detail=f"audio conversion failed: {detail}") from exc
    return output_path


def _build_config(api_key: str) -> DemoConfig:
    return DemoConfig(
        dashscope_api_key=api_key,
        scenic_guide_base_url=os.environ.get("DIGITAL_HUMAN_SCENIC_GUIDE_URL", "http://127.0.0.1:8000"),
        deepseek_model=os.environ.get("DIGITAL_HUMAN_DEEPSEEK_MODEL", "deepseek-v4-flash"),
        omni_realtime_model=os.environ.get("DIGITAL_HUMAN_OMNI_MODEL", "qwen3.5-omni-flash-realtime"),
        omni_front_voice=os.environ.get("DIGITAL_HUMAN_OMNI_VOICE", "Serena"),
        enable_web_search_tool=os.environ.get("DIGITAL_HUMAN_ENABLE_WEB_SEARCH_TOOL", "0") == "1",
        tts_server_url=os.environ.get("DIGITAL_HUMAN_TTS_SERVER_URL", "http://127.0.0.1:9881"),
        tts_stream_backend=os.environ.get("DIGITAL_HUMAN_TTS_BACKEND", "thin"),
        tts_stream_mode=int(os.environ.get("DIGITAL_HUMAN_TTS_STREAM_MODE", "3")),
        tts_stream_seed=int(os.environ.get("DIGITAL_HUMAN_TTS_STREAM_SEED", "8110")),
    )


def _session_for(session_id: str, api_key: str) -> DigitalHumanSession:
    session = SESSIONS.get(session_id)
    if session is None:
        session = DigitalHumanSession(_build_config(api_key))
        SESSIONS[session_id] = session
    return session


def _scenario_payload() -> dict:
    return {
        "scenario": {
            "id": TEST_SCENARIO["id"],
            "label": TEST_SCENARIO["label"],
            "turns": [
                {
                    "turn": turn["turn"],
                    "label": turn["label"],
                    "filename": turn["filename"],
                    "audio_url": f"/test-audio/{turn['filename']}",
                }
                for turn in TEST_SCENARIO["turns"]
            ],
        }
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index():
    return """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Digital Human Demo</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f7f8f4;
      --ink: #1f2933;
      --muted: #5f6c76;
      --line: #d8ded4;
      --panel: #ffffff;
      --primary: #126c75;
      --primary-dark: #0c5259;
      --warn: #a84d22;
      --ok: #2b6b3f;
      --code: #101820;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--ink);
      font-family: Arial, "Microsoft YaHei", sans-serif;
    }
    main {
      width: min(1120px, calc(100% - 32px));
      margin: 0 auto;
      padding: 28px 0 36px;
    }
    header {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 18px;
    }
    h1 { font-size: 24px; margin: 0; line-height: 1.2; }
    h2 { font-size: 17px; margin: 0 0 12px; line-height: 1.25; }
    p { margin: 0; color: var(--muted); line-height: 1.6; }
    label { display: grid; gap: 6px; color: var(--muted); font-size: 13px; }
    input, button {
      width: 100%;
      min-height: 42px;
      border-radius: 6px;
      font-size: 15px;
    }
    input {
      border: 1px solid var(--line);
      background: #fff;
      color: var(--ink);
      padding: 9px 11px;
    }
    button {
      border: 0;
      background: var(--primary);
      color: #fff;
      padding: 10px 14px;
      cursor: pointer;
      font-weight: 700;
    }
    button:hover:not(:disabled) { background: var(--primary-dark); }
    button:disabled { cursor: not-allowed; opacity: 0.52; }
    .secondary {
      background: #fff;
      border: 1px solid var(--line);
      color: var(--ink);
    }
    .secondary:hover:not(:disabled) { background: #edf3ef; }
    .danger {
      background: var(--warn);
    }
    .danger:hover:not(:disabled) { background: #813715; }
    .layout {
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(340px, 420px);
      gap: 16px;
      align-items: start;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
    }
    .stack { display: grid; gap: 14px; }
    .actions {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }
    .status {
      min-height: 42px;
      display: flex;
      align-items: center;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #f9fbf7;
      color: var(--muted);
      padding: 10px 12px;
      line-height: 1.45;
    }
    .status.ok { color: var(--ok); }
    .status.warn { color: var(--warn); }
    pre {
      min-height: 168px;
      margin: 0;
      background: var(--code);
      border-radius: 8px;
      color: #e8eef2;
      padding: 14px;
      white-space: pre-wrap;
      overflow: auto;
      line-height: 1.5;
      font-size: 13px;
    }
    .turn {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      background: #fff;
    }
    .turn strong { display: block; margin-bottom: 8px; }
    .turn pre { min-height: auto; max-height: 260px; }
    audio { display: block; margin-top: 8px; width: 100%; }
    @media (max-width: 820px) {
      main { width: min(100% - 20px, 720px); padding-top: 18px; }
      header { align-items: flex-start; flex-direction: column; }
      .layout { grid-template-columns: 1fr; }
      .actions { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>Digital Human SDK Web Test</h1>
        <p>Omni front-channel + DeepSeek worker</p>
      </div>
      <p id="session-label">session: new</p>
    </header>

    <section class="layout">
      <div class="stack">
        <section class="panel">
          <h2>语音文件测试</h2>
          <form id="demo-form" class="stack">
            <label>
              百炼 API Key
              <input type="password" name="api_key" placeholder="sk-..." autocomplete="off" required />
            </label>
            <label>
              音频文件
              <input type="file" name="audio" accept=".wav,.m4a,.mp3,audio/*" required />
            </label>
            <div class="actions">
              <button type="submit">发送语音</button>
              <button id="run-three" class="secondary" type="button">自动跑三段音频</button>
            </div>
          </form>
        </section>

        <section class="panel">
          <h2>麦克风流式测试</h2>
          <div class="stack">
            <div class="actions">
              <button id="start-stream" type="button">开始录音</button>
              <button id="commit-stream" class="danger" type="button" disabled>停止并提交</button>
            </div>
            <div id="stream-status" class="status">未连接</div>
          </div>
        </section>

        <section class="panel">
          <h2>测试记录</h2>
          <div id="turns" class="stack"></div>
        </section>
      </div>

      <aside class="panel stack">
        <h2>最新结果</h2>
        <div id="request-status" class="status">等待输入</div>
        <div id="front-reply" class="status">前台即时回复：等待输入</div>
        <div id="omni-reply" class="status">回复：等待输入</div>
        <pre id="result">等待输入</pre>
      </aside>
    </section>
  </main>

  <script>
    const form = document.getElementById("demo-form");
    const result = document.getElementById("result");
    const turnsEl = document.getElementById("turns");
    const requestStatus = document.getElementById("request-status");
    const frontReplyEl = document.getElementById("front-reply");
    const omniReplyEl = document.getElementById("omni-reply");
    const streamStatus = document.getElementById("stream-status");
    const sessionLabel = document.getElementById("session-label");
    const startStreamButton = document.getElementById("start-stream");
    const commitStreamButton = document.getElementById("commit-stream");
    const TARGET_SAMPLE_RATE = 16000;
    const TARGET_CHUNK_SAMPLES = 1600;
    let streamSocket = null;
    let mediaStream = null;
    let audioContext = null;
    let audioSource = null;
    let audioProcessor = null;
    let pendingSamples = new Float32Array(0);
    let sentChunks = 0;
    let committedStream = false;

    function sessionId() {
      if (!window.__formalDemoSessionId) {
        window.__formalDemoSessionId = `formal-${Date.now()}-${Math.random().toString(16).slice(2)}`;
        sessionLabel.textContent = `session: ${window.__formalDemoSessionId}`;
      }
      return window.__formalDemoSessionId;
    }

    function apiKey() {
      return form.elements.api_key.value;
    }

    function appendTurn(title, payload) {
      const item = document.createElement("div");
      item.className = "turn";
      item.innerHTML = `<strong>${title}</strong><pre>${JSON.stringify(payload, null, 2)}</pre>`;
      turnsEl.appendChild(item);
      item.scrollIntoView({ block: "nearest" });
    }

    async function readPayload(response) {
      const text = await response.text();
      if (!text) {
        return {};
      }
      try {
        return JSON.parse(text);
      } catch (_error) {
        return { detail: text };
      }
    }

    function setRequestStatus(text, kind) {
      requestStatus.className = `status ${kind || ""}`;
      requestStatus.textContent = text;
    }

    function setStreamStatus(text, kind) {
      streamStatus.className = `status ${kind || ""}`;
      streamStatus.textContent = text;
    }

    function displayReply(payload) {
      if (Object.prototype.hasOwnProperty.call(payload, "front_reply")) {
        frontReplyEl.textContent = `前台即时回复：${payload.front_reply || "无"}`;
      }
      omniReplyEl.textContent = `回复：${payload.reply || ""}`;
      result.textContent = JSON.stringify(payload, null, 2);
    }

    function delay(ms) {
      return new Promise((resolve) => setTimeout(resolve, ms));
    }

    async function blobToPcmChunks(blob) {
      const arrayBuffer = await blob.arrayBuffer();
      const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
      const decodeContext = new AudioContextCtor();
      try {
        const audioBuffer = await decodeContext.decodeAudioData(arrayBuffer.slice(0));
        const mono = new Float32Array(audioBuffer.length);
        for (let channel = 0; channel < audioBuffer.numberOfChannels; channel += 1) {
          const data = audioBuffer.getChannelData(channel);
          for (let i = 0; i < mono.length; i += 1) {
            mono[i] += data[i] / audioBuffer.numberOfChannels;
          }
        }
        const resampled = resampleToTargetRate(mono, audioBuffer.sampleRate);
        const chunks = [];
        for (let offset = 0; offset < resampled.length; offset += TARGET_CHUNK_SAMPLES) {
          const chunk = resampled.slice(offset, offset + TARGET_CHUNK_SAMPLES);
          if (chunk.length) {
            chunks.push(encodePcm16Base64(chunk));
          }
        }
        return chunks;
      } finally {
        await decodeContext.close();
      }
    }

    async function sendBlobOverWebSocket(blob, title) {
      const chunks = await blobToPcmChunks(blob);
      return new Promise((resolve, reject) => {
        const ws = new WebSocket(websocketUrl());
        let done = false;
        ws.onmessage = async (event) => {
          const payload = JSON.parse(event.data);
          if (payload.type === "ready") {
            appendTurn(`${title} WebSocket ready`, payload);
            for (const chunk of chunks) {
              ws.send(JSON.stringify({ type: "audio_chunk", chunk }));
              await delay(100);
            }
            ws.send(JSON.stringify({ type: "audio_commit" }));
          } else if (payload.type === "audio_chunk_ack") {
            return;
          } else if (payload.type === "transcript") {
            appendTurn(`${title} 语音转写`, payload);
          } else if (payload.type === "front_reply") {
            frontReplyEl.textContent = `前台即时回复：${payload.reply || ""}`;
            appendTurn(`${title} 前台即时回复`, payload);
          } else if (payload.type === "worker_tool_call") {
            appendTurn(`${title} DeepSeek 调用工具`, payload);
          } else if (payload.type === "reply") {
            displayReply(payload);
            appendTurn(`${title} 回复`, payload);
            done = true;
            ws.close();
            resolve(payload);
          } else if (payload.type === "error") {
            done = true;
            ws.close();
            reject(new Error(payload.message || "WebSocket error"));
          } else {
            appendTurn(`${title} ${payload.type || "事件"}`, payload);
          }
        };
        ws.onerror = () => {
          if (!done) {
            reject(new Error("WebSocket 连接失败"));
          }
        };
        ws.onclose = () => {
          if (!done) {
            reject(new Error("WebSocket 提前关闭"));
          }
        };
      });
    }

    function websocketUrl() {
      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const params = new URLSearchParams({
        api_key: apiKey(),
        session_id: sessionId(),
      });
      return `${protocol}//${window.location.host}/chat/ws?${params.toString()}`;
    }

    function appendSamples(left, right) {
      if (!left.length) {
        return right;
      }
      const combined = new Float32Array(left.length + right.length);
      combined.set(left);
      combined.set(right, left.length);
      return combined;
    }

    function consumeSamples(count) {
      const head = pendingSamples.slice(0, count);
      pendingSamples = pendingSamples.slice(count);
      return head;
    }

    function resampleToTargetRate(input, sourceRate) {
      if (sourceRate === TARGET_SAMPLE_RATE) {
        return new Float32Array(input);
      }
      const ratio = sourceRate / TARGET_SAMPLE_RATE;
      const outputLength = Math.max(1, Math.floor(input.length / ratio));
      const output = new Float32Array(outputLength);
      for (let i = 0; i < outputLength; i += 1) {
        const sourceIndex = i * ratio;
        const before = Math.floor(sourceIndex);
        const after = Math.min(before + 1, input.length - 1);
        const weight = sourceIndex - before;
        output[i] = input[before] * (1 - weight) + input[after] * weight;
      }
      return output;
    }

    function arrayBufferToBase64(buffer) {
      const bytes = new Uint8Array(buffer);
      const chunkSize = 0x8000;
      let binary = "";
      for (let i = 0; i < bytes.length; i += chunkSize) {
        binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
      }
      return btoa(binary);
    }

    function encodePcm16Base64(samples) {
      const buffer = new ArrayBuffer(samples.length * 2);
      const view = new DataView(buffer);
      for (let i = 0; i < samples.length; i += 1) {
        const sample = Math.max(-1, Math.min(1, samples[i]));
        const value = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
        view.setInt16(i * 2, value, true);
      }
      return arrayBufferToBase64(buffer);
    }

    function sendAudioSamples(samples) {
      if (!streamSocket || streamSocket.readyState !== WebSocket.OPEN || !samples.length) {
        return;
      }
      streamSocket.send(JSON.stringify({
        type: "audio_chunk",
        chunk: encodePcm16Base64(samples),
      }));
      sentChunks += 1;
      setStreamStatus(`录音中，已发送 ${sentChunks} 个 PCM chunk`, "ok");
    }

    function flushAudioChunks(force) {
      while (pendingSamples.length >= TARGET_CHUNK_SAMPLES) {
        sendAudioSamples(consumeSamples(TARGET_CHUNK_SAMPLES));
      }
      if (force && pendingSamples.length) {
        sendAudioSamples(consumeSamples(pendingSamples.length));
      }
    }

    function stopMicrophoneCapture() {
      if (audioProcessor) {
        audioProcessor.disconnect();
        audioProcessor.onaudioprocess = null;
        audioProcessor = null;
      }
      if (audioSource) {
        audioSource.disconnect();
        audioSource = null;
      }
      if (mediaStream) {
        for (const track of mediaStream.getTracks()) {
          track.stop();
        }
        mediaStream = null;
      }
      if (audioContext) {
        audioContext.close();
        audioContext = null;
      }
    }

    async function startMicrophoneCapture() {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });
      const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
      audioContext = new AudioContextCtor();
      audioSource = audioContext.createMediaStreamSource(mediaStream);
      audioProcessor = audioContext.createScriptProcessor(4096, 1, 1);
      pendingSamples = new Float32Array(0);
      audioProcessor.onaudioprocess = (event) => {
        const output = event.outputBuffer.getChannelData(0);
        output.fill(0);
        if (!streamSocket || streamSocket.readyState !== WebSocket.OPEN || committedStream) {
          return;
        }
        const input = event.inputBuffer.getChannelData(0);
        const resampled = resampleToTargetRate(input, audioContext.sampleRate);
        pendingSamples = appendSamples(pendingSamples, resampled);
        flushAudioChunks(false);
      };
      audioSource.connect(audioProcessor);
      audioProcessor.connect(audioContext.destination);
      startStreamButton.disabled = true;
      commitStreamButton.disabled = false;
      setStreamStatus("录音中，浏览器正在推送 16000 Hz mono PCM16", "ok");
    }

    function closeStreamSocket() {
      if (streamSocket && streamSocket.readyState === WebSocket.OPEN) {
        streamSocket.send(JSON.stringify({ type: "close" }));
        streamSocket.close();
      }
      streamSocket = null;
    }

    async function startStreamingTurn() {
      if (!apiKey()) {
        setStreamStatus("请先填写本地百炼 API Key。", "warn");
        return;
      }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setStreamStatus("当前浏览器不支持麦克风采集。", "warn");
        return;
      }
      closeStreamSocket();
      stopMicrophoneCapture();
      sentChunks = 0;
      committedStream = false;
      startStreamButton.disabled = true;
      commitStreamButton.disabled = true;
      setStreamStatus("连接 WebSocket 中...");
      try {
        streamSocket = new WebSocket(websocketUrl());
        streamSocket.onmessage = async (event) => {
          const payload = JSON.parse(event.data);
          if (payload.type === "ready") {
            appendTurn("WebSocket ready", payload);
            setStreamStatus("WebSocket 已连接，正在打开麦克风...", "ok");
            try {
              await startMicrophoneCapture();
            } catch (error) {
              setStreamStatus(`麦克风启动失败：${error && error.message ? error.message : String(error)}`, "warn");
              startStreamButton.disabled = false;
              commitStreamButton.disabled = true;
              closeStreamSocket();
            }
          } else if (payload.type === "audio_chunk_ack") {
            setStreamStatus(`服务端已确认 chunk，累计发送 ${sentChunks} 个`, "ok");
          } else if (payload.type === "transcript") {
            appendTurn("语音转写", payload);
          } else if (payload.type === "front_reply") {
            frontReplyEl.textContent = `前台即时回复：${payload.reply || ""}`;
            setRequestStatus("前台已接话，后台处理中...", "ok");
            setStreamStatus("Omni 前台已回复，等待 DeepSeek 结果...", "ok");
            appendTurn("前台即时回复", payload);
          } else if (payload.type === "worker_tool_call") {
            setStreamStatus(`DeepSeek 调用工具：${payload.name || ""}`, "ok");
            appendTurn("DeepSeek 调用工具", payload);
          } else if (payload.type === "reply") {
            displayReply(payload);
            setRequestStatus("流式语音完成", "ok");
            setStreamStatus("已收到回复", "ok");
            appendTurn("流式语音", payload);
            startStreamButton.disabled = false;
            commitStreamButton.disabled = true;
            closeStreamSocket();
          } else if (payload.type === "error") {
            appendTurn("WebSocket error", payload);
            setStreamStatus(payload.message || "WebSocket 返回错误", "warn");
          } else {
            appendTurn(`WebSocket ${payload.type || "message"}`, payload);
          }
        };
        streamSocket.onclose = () => {
          stopMicrophoneCapture();
          startStreamButton.disabled = false;
          commitStreamButton.disabled = true;
          if (!committedStream) {
            setStreamStatus("WebSocket 已关闭");
          }
        };
        streamSocket.onerror = () => {
          stopMicrophoneCapture();
          startStreamButton.disabled = false;
          commitStreamButton.disabled = true;
          setStreamStatus("WebSocket 连接失败", "warn");
        };
      } catch (error) {
        stopMicrophoneCapture();
        startStreamButton.disabled = false;
        commitStreamButton.disabled = true;
        setStreamStatus(`流式测试启动失败：${error && error.message ? error.message : String(error)}`, "warn");
      }
    }

    function commitStreamingTurn() {
      if (!streamSocket || streamSocket.readyState !== WebSocket.OPEN) {
        setStreamStatus("WebSocket 未连接。", "warn");
        return;
      }
      committedStream = true;
      stopMicrophoneCapture();
      flushAudioChunks(true);
      streamSocket.send(JSON.stringify({ type: "audio_commit" }));
      setStreamStatus("已提交音频，等待 Omni/DeepSeek 回复...");
      startStreamButton.disabled = true;
      commitStreamButton.disabled = true;
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      setRequestStatus("处理中...");
      result.textContent = "处理中...";
      try {
        const formData = new FormData(form);
        formData.set("session_id", sessionId());
        const response = await fetch("/chat/audio", { method: "POST", body: formData });
        const payload = await readPayload(response);
        setRequestStatus(response.ok ? "语音文件完成" : "语音文件失败", response.ok ? "ok" : "warn");
        if (response.ok) {
          displayReply(payload);
        } else {
          result.textContent = JSON.stringify(payload, null, 2);
        }
        appendTurn(response.ok ? "手动语音" : "手动语音失败", payload);
      } catch (error) {
        const payload = { detail: error && error.message ? error.message : String(error) };
        setRequestStatus("语音文件异常", "warn");
        result.textContent = `请求失败：${payload.detail}`;
        appendTurn("手动语音异常", payload);
      }
    });

    document.getElementById("run-three").addEventListener("click", async () => {
      if (!apiKey()) {
        result.textContent = "请先填写本地百炼 API Key。";
        return;
      }
      turnsEl.textContent = "";
      setRequestStatus("自动测试中...");
      result.textContent = "自动测试中...";
      try {
        const scenarioResponse = await fetch("/api/test-scenarios");
        const scenarioPayload = await readPayload(scenarioResponse);
        if (!scenarioResponse.ok) {
          setRequestStatus("读取测试场景失败", "warn");
          result.textContent = JSON.stringify(scenarioPayload, null, 2);
          appendTurn("读取测试场景失败", scenarioPayload);
          return;
        }
        const turns = (scenarioPayload.scenario && scenarioPayload.scenario.turns) || [];
        const currentSessionId = sessionId();
        for (const turn of turns) {
          appendTurn(`播放游客音频 ${turn.turn}`, { label: turn.label, audio_url: turn.audio_url });
          const audioResponse = await fetch(turn.audio_url);
          if (!audioResponse.ok) {
            const payload = await readPayload(audioResponse);
            setRequestStatus(`读取游客音频 ${turn.turn} 失败`, "warn");
            result.textContent = JSON.stringify(payload, null, 2);
            appendTurn(`读取游客音频 ${turn.turn} 失败`, payload);
            return;
          }
          const blob = await audioResponse.blob();
          const audio = new Audio(turn.audio_url);
          const playbackDone = new Promise((resolve) => {
            audio.onended = resolve;
            audio.onerror = resolve;
          });
          await audio.play();
          await Promise.all([playbackDone, sendBlobOverWebSocket(blob, `第 ${turn.turn} 段`)]);
          setRequestStatus(`回复 ${turn.turn} 完成`, "ok");
        }
        setRequestStatus("三段音频测试完成", "ok");
        result.textContent = "三段音频测试完成。";
      } catch (error) {
        const payload = { detail: error && error.message ? error.message : String(error) };
        setRequestStatus("自动测试异常", "warn");
        result.textContent = `自动测试失败：${payload.detail}`;
        appendTurn("自动测试异常", payload);
      }
    });

    startStreamButton.addEventListener("click", startStreamingTurn);
    commitStreamButton.addEventListener("click", commitStreamingTurn);
    sessionId();
  </script>
</body>
</html>
"""


@app.get("/api/test-scenarios")
def test_scenarios():
    return _scenario_payload()


@app.get("/test-audio/{filename}")
def test_audio(filename: str):
    allowed = {turn["filename"] for turn in TEST_SCENARIO["turns"]}
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="unknown test audio")
    path = TEST_AUDIO_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"missing test audio: {path}")
    return FileResponse(path)


@app.post("/chat/audio")
def chat_audio(api_key: str = Form(...), audio: UploadFile = File(...), session_id: str = Form("")):
    suffix = Path(audio.filename or "input.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        temp.write(audio.file.read())
        temp_path = temp.name
    current_session_id = session_id.strip() or uuid.uuid4().hex
    session = _session_for(current_session_id, api_key)
    audio_path = temp_path
    cleanup_paths = [temp_path]
    try:
        if Path(temp_path).suffix.lower() != ".wav":
            audio_path = _convert_audio_to_omni_wav(temp_path)
            cleanup_paths.append(audio_path)
        result = session.respond_to_audio_file(audio_path)
    finally:
        for path in cleanup_paths:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                pass
    return {
        "session_id": current_session_id,
        "transcript": result._transcript,
        "reply": result.reply,
        "tool_results": result._tool_results,
        "deepseek_result": result._deepseek_result,
    }


@app.websocket("/chat/ws")
async def chat_websocket(websocket: WebSocket):
    await websocket.accept()
    api_key = str(websocket.query_params.get("api_key") or "").strip()
    if not api_key:
        await websocket.send_json({"type": "error", "message": "api_key is required"})
        await websocket.close(code=1008)
        return

    current_session_id = str(websocket.query_params.get("session_id") or "").strip() or uuid.uuid4().hex
    session = _session_for(current_session_id, api_key)
    await websocket.send_json({"type": "ready", "session_id": current_session_id})

    try:
        while True:
            payload = await websocket.receive_json()
            message_type = str(payload.get("type") or "").strip()
            if message_type == "audio_chunk":
                chunk = str(payload.get("chunk") or "").strip()
                if not chunk:
                    await websocket.send_json({"type": "error", "message": "chunk is required"})
                    continue
                await asyncio.to_thread(session.append_audio_chunk, chunk)
                await websocket.send_json({"type": "audio_chunk_ack", "session_id": current_session_id})
            elif message_type == "audio_commit":
                turn = await asyncio.to_thread(session.begin_streamed_audio)
                transcript = str(turn.get("transcript") or "").strip()
                await websocket.send_json(
                    {
                        "type": "transcript",
                        "session_id": current_session_id,
                        "transcript": transcript,
                    }
                )
                if turn.get("needs_worker") and turn.get("reply"):
                    await websocket.send_json(
                        {
                            "type": "front_reply",
                            "session_id": current_session_id,
                            "transcript": transcript,
                            "reply": turn.get("reply") or "",
                        }
                    )
                loop = asyncio.get_running_loop()
                worker_events: asyncio.Queue[dict | None] = asyncio.Queue()

                def publish_worker_event(event: dict) -> None:
                    loop.call_soon_threadsafe(worker_events.put_nowait, event)

                def finish_turn_with_events():
                    try:
                        return session.finish_front_turn(turn, event_sink=publish_worker_event)
                    finally:
                        loop.call_soon_threadsafe(worker_events.put_nowait, None)

                finish_task = asyncio.create_task(asyncio.to_thread(finish_turn_with_events))
                while True:
                    worker_event = await worker_events.get()
                    if worker_event is None:
                        break
                    if worker_event.get("type") == "worker_tool_call":
                        await websocket.send_json(
                            {
                                "type": "worker_tool_call",
                                "session_id": current_session_id,
                                "name": worker_event.get("name") or "",
                                "arguments": worker_event.get("arguments") or {},
                                "skipped": bool(worker_event.get("skipped")),
                            }
                        )
                result = await finish_task
                await websocket.send_json(
                    {
                        "type": "reply",
                        "session_id": current_session_id,
                        "transcript": result._transcript,
                        "reply": result.reply,
                        "tool_results": result._tool_results,
                        "deepseek_result": result._deepseek_result,
                    }
                )
            elif message_type == "close":
                await websocket.close()
                return
            else:
                await websocket.send_json({"type": "error", "message": f"unknown message type: {message_type}"})
    except WebSocketDisconnect:
        return


@app.post("/tts")
def synthesize(text: str = Form(...)):
    config = _build_config("")
    out_path = Path(tempfile.gettempdir()) / "digital-human-demo-tts.wav"
    try:
        save_synthesized_text(text, config, out_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return FileResponse(out_path, media_type="audio/wav", filename=out_path.name)


@app.post("/tts-stream")
def synthesize_stream(text: str = Form(...)):
    config = _build_config("")
    return StreamingResponse(stream_synthesized_text(text, config), media_type="audio/wav")
