# Digital Human Demo SDK

这是给上层验收用的最小交付包。

目标只有一个：

- 输入一段语音，支持音频文件或 WebSocket 流式音频 chunk
- SDK 内部完成 Omni 前台接话、DeepSeek 持续线程处理、Omni 交付回复
- 返回 Omni 对外说的话

中间的 Omni / DeepSeek / 工具流 / 调度细节仍不作为公开接口暴露。

当前内部链路：

```text
用户语音或文本
  -> Omni realtime 前台数字向导
  -> DeepSeek V4 Flash 持续 worker 线程
  -> Omni 前台整理交付口播
  -> SDK 返回 reply
```

## 公开能力

这个包只公开两个核心入口：

- `digital_human_demo.DemoConfig`
- `digital_human_demo.DigitalHumanSession`

上层只需要：

1. 本地填写百炼 `API Key`
2. 可选启动景区工具库服务
3. 可选启动 GPT-SoVITS TTS 服务
4. 调用语音文件接口或 WebSocket 流式接口

## 安装

```powershell
cd C:\Users\27719\Desktop\repo\digital-human-architecture\deliverables\digital-human-sdk
pip install -e .
```

## API Key

不要把密钥写进代码。

调用时由本地传入百炼 API Key：

## 音频文件输入示例

```python
from digital_human_demo import DemoConfig, DigitalHumanSession

config = DemoConfig(
    dashscope_api_key="在这里填写你本地的百炼 API Key",
)
session = DigitalHumanSession(config)
reply = session.respond_to_audio_file(r"C:\path\to\input.wav")
print(reply.reply)
print(reply._tool_results)
print(reply._deepseek_result)
```

## WebSocket 流式输入示例

Python SDK 可以直接追加 Omni realtime base64 PCM chunk，然后提交当前轮：

```python
from digital_human_demo import DemoConfig, DigitalHumanSession

config = DemoConfig(dashscope_api_key="在这里填写你本地的百炼 API Key")
session = DigitalHumanSession(config)

session.append_audio_chunk("base64_pcm16_chunk_1")
session.append_audio_chunk("base64_pcm16_chunk_2")
reply = session.commit_audio()

print(reply._transcript)
print(reply.reply)
print(reply._tool_results)
print(reply._deepseek_result)
session.close()
```

chunk 格式：

```text
PCM 16000Hz mono 16-bit little-endian 的 base64 字符串
```

## Demo 服务

包里带了一个最小 FastAPI demo：

```powershell
uvicorn digital_human_demo.demo_server:app --host 127.0.0.1 --port 8780
```

启动后打开：

```text
http://127.0.0.1:8780/
```

页面可以直接测试：

- 语音文件上传：浏览器提交到 `POST /chat/audio`
- 麦克风流式输入：浏览器把麦克风音频转成 `16000Hz mono PCM16` base64 chunk，推到 `WS /chat/ws`
- 三段音频自动测试：浏览器把验收音频解码成 PCM chunk，按同一个 `session_id` 走 `WS /chat/ws` 连续测试

说明：Omni 前台直接理解音频并输出 `action/front_reply/worker_text`，不依赖服务端 ASR 转写。响应里的 `transcript` 只是可展示的旁路转写字段，可能为空；业务链路以 Omni 的前台决策和 `worker_text` 为准。

接口：

- `GET /health`
- `POST /chat/audio`
- `WS /chat/ws`
- `POST /tts`
- `POST /tts-stream`

音频文件接口：

```text
POST /chat/audio
```

请求表单：

- `api_key`：本地百炼 API Key
- `audio`：语音文件，推荐 wav

SDK 会把文件音频转成 `16000Hz mono PCM16` chunk，并按真实流式节奏送入 Omni realtime。

响应：

```json
{
  "session_id": "...",
  "transcript": "Omni 听到的转写",
  "reply": "Omni 对外说的话",
  "tool_results": [
    {
      "name": "query_scenic_info",
      "arguments": {"kind": "ticket", "query": "游客原始诉求"},
      "result": {"tool 返回内容": "按工具实现而定"},
      "skipped": false
    }
  ],
  "deepseek_result": {
    "report_type": "final",
    "merged_request": "DeepSeek 合并后的当前理解",
    "worker_brief": "给 Omni 的最终内部事实简报",
    "facts": [],
    "uncertainty": [],
    "missing_info": [],
    "recommended_next_action": "answer"
  }
}
```

WebSocket 流式接口：

```text
WS /chat/ws?api_key=本地百炼APIKey&session_id=可选会话ID
```

服务端连接后先返回：

```json
{"type":"ready","session_id":"..."}
```

客户端持续发送：

```json
{"type":"audio_chunk","chunk":"base64_pcm16_chunk"}
```

真实麦克风输入会自然按采集节奏发送。用文件模拟 WebSocket 流式输入时，也建议按 chunk 时长节奏发送，例如 100ms 一个 chunk；不要一次性瞬间灌完所有 chunk。

服务端确认：

```json
{"type":"audio_chunk_ack","session_id":"..."}
```

客户端提交当前轮：

```json
{"type":"audio_commit"}
```

服务端先返回旁路转写事件：

```json
{
  "type": "transcript",
  "session_id": "...",
  "transcript": "Omni 听到的转写"
}
```

如果 Omni 判断需要 DeepSeek 继续处理，并生成了前台即时接话，服务端会立刻返回：

```json
{
  "type": "front_reply",
  "session_id": "...",
  "transcript": "Omni 听到的转写",
  "reply": "Omni 前台即时接话"
}
```

当 DeepSeek 决定调用工具时，服务端会在工具执行前立刻返回调用意图事件。这个事件只包含工具名和参数，不包含工具结果：

```json
{
  "type": "worker_tool_call",
  "session_id": "...",
  "name": "query_scenic_info",
  "arguments": {"kind": "ticket", "query": "游客原始诉求"},
  "skipped": false
}
```

DeepSeek 处理结束并交回 Omni 后，服务端返回交付回复：

```json
{
  "type": "reply",
  "session_id": "...",
  "transcript": "Omni 听到的转写",
  "reply": "Omni 对外说的话",
  "tool_results": [
    {
      "name": "query_scenic_info",
      "arguments": {"kind": "ticket", "query": "游客原始诉求"},
      "result": {"tool 返回内容": "按工具实现而定"},
      "skipped": false
    }
  ],
  "deepseek_result": {
    "report_type": "final",
    "merged_request": "DeepSeek 合并后的当前理解",
    "worker_brief": "给 Omni 的最终内部事实简报",
    "facts": [],
    "uncertainty": [],
    "missing_info": [],
    "recommended_next_action": "answer"
  }
}
```

## TTS 说明

默认按低延迟薄流式 TTS 服务连接：

- `http://127.0.0.1:9881`
- 默认流式模式为 `mode=3`

包内已经带了这些语音资产：

- 训练好的 `v2ProPlus` GPT 权重
- 训练好的 `v2ProPlus` SoVITS 权重
- 一条 `v4` 参考音频

推荐启动 SDK 自带的薄流式 worker：

```powershell
$env:DIGITAL_HUMAN_GPT_SOVITS_ROOT="D:\docker-services\gpt-sovits\integrated\GPT-SoVITS-v2pro-20250604-nvidia50"
python -m digital_human_demo.tts_streaming_server
```

该 worker 默认监听：

```text
http://127.0.0.1:9881
```

并暴露：

- `GET /health`
- `POST /stream`

Demo 服务的 `POST /tts-stream` 会代理到这个低延迟流式接口。`POST /tts` 仍然保留，用于一次性返回完整 wav。

如果仍然使用 GPT-SoVITS 官方 API 服务，可以这样切回：

```powershell
$env:DIGITAL_HUMAN_TTS_SERVER_URL="http://127.0.0.1:9880"
$env:DIGITAL_HUMAN_TTS_BACKEND="official"
```

## 依赖的外部服务

### 必需

- 百炼 DashScope API
- DashScope Python SDK `>=1.25.24`

默认模型：

- Omni 前台：`qwen3.5-omni-flash-realtime`
- DeepSeek worker：`deepseek-v4-flash`

### 可选

- `scenic-guide` 工具库服务，默认 `http://127.0.0.1:8000`
- GPT-SoVITS 安装目录，用于启动 SDK 薄流式 TTS worker
- GPT-SoVITS 官方 API 服务，兼容模式为 `http://127.0.0.1:9880`

如果不启动工具库，部分知识类回答会退化或失败。

如果不启动 TTS，文本对话仍然可以正常返回。

## 设计边界

这个交付包故意不暴露：

- Omni 前台决策事件
- DeepSeek worker 中间提示词和内部事实报告
- 工具编排细节
- 网页原型工作流
- 调试事件流

上层只拿到最终可消费结果。
