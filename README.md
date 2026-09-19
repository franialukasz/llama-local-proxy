# llama-proxy

Local OpenAI-compatible proxy for llama.cpp with dynamic model switching, llama.cpp auto-updates and optional MLflow tracking.

## Features

- OpenAI-compatible API (`/v1/chat/completions`, `/v1/models`) in front of llama-server
- Dynamic model loading/switching between requests (FIFO queue)
- llama.cpp auto-update from GitHub releases (progress + interactive prompt at startup)
- Optional MLflow tracking of every request (prompt, response, tokens, duration)
- MCP server exposing proxy status and updates as tools

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp example.config.json config.json   # then edit model_dir, ports, default model
python llama_proxy.py
```

Default ports: proxy `9999`, llama-server `9998`, MCP `9997`.

## Useful endpoints

| Endpoint | Description |
|---|---|
| `GET /proxy/status` | current model, server state, queue |
| `GET /proxy/llama-status?force=1` | installed vs latest llama.cpp |
| `POST /proxy/llama-update?force=1` | update llama.cpp |
| `GET /global/health` | health check |

## Files

- `llama_proxy.py` - main proxy
- `llama_updater.py` - llama.cpp updater
- `llama_mcp_server.py` - MCP server
- `mlflow_tracker.py` - MLflow tracking
- `example.config.json` - configuration template
