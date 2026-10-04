"""MLflow tracking for llama-proxy.

This module is fully isolated from the proxy:
- the proxy works normally when mlflow is not installed or the tracking server is disabled
- logging happens in a separate thread (queue), so it does not slow down responses
- the bool flag "mlflow.enabled" in config.json turns the whole thing on/off

Note: the proxy does not use the OpenAI client (raw HTTP only), so
mlflow.openai.autolog() will not work here - instead every
/v1/chat/completions request is logged manually (prompt, response, parameters,
tokens, time) as a Trace in MLflow 2.x (the "Traces" tab) or as a
classic run in older versions.
"""
import inspect
import json
import logging
import queue
import threading
import time

logger = logging.getLogger("MLflowTracker")

# Request parameters that we log
PARAM_KEYS = (
    "temperature", "top_p", "top_k", "min_p", "max_tokens", "stream",
    "stop", "repeat_penalty", "presence_penalty", "frequency_penalty", "seed",
)

USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


def _attr_value(v):
    """mlflow attributes must be scalar - the rest goes as JSON."""
    if isinstance(v, (str, int, float, bool)):
        return v
    return json.dumps(v, ensure_ascii=False)


class MLflowTracker:
    def __init__(self, cfg):
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", False))
        self.tracking_uri = cfg.get("tracking_uri", "http://127.0.0.1:5000")
        self.experiment = cfg.get("experiment", "llama_proxy")
        self.log_prompts = bool(cfg.get("log_prompts", True))

        self._mlflow = None
        self._exp_ready = False
        self._queue = queue.Queue(maxsize=200)
        self._worker = None
        self._last_warn = 0.0

        if not self.enabled:
            logger.info("MLflow tracking: DISABLED (mlflow.enabled=false in config.json)")
            return

        try:
            import mlflow
            self._mlflow = mlflow
        except ImportError as e:
            logger.warning(f"MLflow tracking DISABLED - module is not installed (pip install mlflow): {e}")
            return

        mlflow.set_tracking_uri(self.tracking_uri)
        self._worker = threading.Thread(target=self._work, name="mlflow-tracker", daemon=True)
        self._worker.start()
        logger.info(f"MLflow tracking: ENABLED (uri={self.tracking_uri}, exp={self.experiment})")

    # --- interface for the proxy ---

    def is_enabled(self):
        """True only when the flag is enabled AND the mlflow module is available."""
        return self.enabled and self._mlflow is not None

    def status(self):
        if not self.enabled:
            return "disabled"
        if self._mlflow is None:
            return "missing-module"
        return "on"

    def submit(self, path, model_name, request_data, result, duration_s, client_ip):
        """Puts the request on the queue (non-blocking). Call after every POST."""
        if not self.is_enabled():
            return
        if not (path.startswith("/v1/chat/completions") or path.startswith("/v1/completions")):
            return
        try:
            self._queue.put_nowait({
                "path": path,
                "model_name": model_name,
                "request_data": request_data,
                "result": result,
                "duration_s": duration_s,
                "client_ip": client_ip,
            })
        except queue.Full:
            self._warn("MLflow: logging queue full - request skipped")

    def shutdown(self, timeout=5):
        if self._worker is None:
            return
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            logger.warning("MLflow: queue full - shutdown sentinel dropped, pending items will be lost")
        self._worker.join(timeout=timeout)

    # --- internal ---

    def _warn(self, msg):
        now = time.time()
        if now - self._last_warn >= 30:
            logger.warning(msg)
            self._last_warn = now

    def _ensure_experiment(self):
        if self._exp_ready:
            return
        try:
            self._mlflow.set_experiment(self.experiment)
            self._exp_ready = True
        except Exception as e:
            self._warn(f"MLflow: no connection to the tracking server ({self.tracking_uri}): {e}")

    def _work(self):
        while True:
            item = self._queue.get()
            if item is None:
                break
            try:
                self._log_one(item)
            except Exception as e:
                self._warn(f"MLflow: logging errors: {e}")

    def _log_one(self, item):
        mlflow = self._mlflow
        self._ensure_experiment()

        request_data = item["request_data"] or {}
        result = item["result"] or {}
        status = result.get("status")
        body_text = (result.get("body") or b"").decode("utf-8", errors="replace")
        is_stream = "text/event-stream" in (result.get("content_type") or "")

        content, usage = None, {}
        if status == 200 and body_text:
            if is_stream:
                content, usage = self._parse_sse(body_text)
            else:
                content, usage = self._parse_json(body_text)

        model = item["model_name"] or request_data.get("model") or "unknown"
        run_name = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {model}"

        params = {k: _attr_value(request_data[k]) for k in PARAM_KEYS if k in request_data}
        metrics = {
            "duration_s": round(item["duration_s"], 3),
            "status_code": status if status is not None else -1,
        }
        metrics.update({k: usage[k] for k in USAGE_KEYS if k in usage})
        tags = {
            "model": model,
            "endpoint": item["path"].split("?")[0],
            "client_ip": item["client_ip"],
            "stream": str(is_stream),
            "aborted": str(bool(result.get("aborted"))),
        }

        if hasattr(mlflow, "start_span"):
            # MLflow 2.x/3.x - GenAI Tracing (the "Traces" tab in the UI)
            span_type = None
            try:
                from mlflow.entities.span import SpanType
                span_type = SpanType.CHAT_MODEL
            except Exception:
                pass
            try:
                kw = {"span_type": span_type} if span_type and "span_type" in inspect.signature(mlflow.start_span).parameters else {}
            except Exception:
                kw = {}
            with mlflow.start_run(run_name=run_name):
                with mlflow.start_span(name="llama_proxy", **kw) as span:
                    self._span_set_io(span, self._input_payload(request_data), {
                        "content": content,
                        "usage": usage,
                        "status_code": status,
                    })
                    for k, v in tags.items():
                        span.set_attribute(f"llama_proxy.{k}", v)
                    for k, v in params.items():
                        span.set_attribute(f"param.{k}", v)
                    for k, v in metrics.items():
                        span.set_attribute(f"metric.{k}", v)
                    self._span_set_model(span, model)
                    self._span_set_usage(span, usage)
                    if "messages" in request_data:
                        self._span_set_message_format(span)
        else:
            # older mlflow versions - classic runs
            with mlflow.start_run(run_name=run_name):
                mlflow.log_params(params)
                mlflow.log_metrics(metrics)
                mlflow.set_tags(tags)
                if self.log_prompts:
                    mlflow.log_text(
                        json.dumps(self._input_payload(request_data), ensure_ascii=False, indent=2),
                        "prompt.json",
                    )
                if content:
                    mlflow.log_text(content, "response.txt")

    @staticmethod
    def _span_set_io(span, inp, out):
        """Compatibility: MLflow 3.x (set_inputs/set_outputs) and 2.x (set_input/set_output)."""
        if hasattr(span, "set_inputs"):
            span.set_inputs(inp)
            span.set_outputs(out)
        else:
            span.set_input(inp)
            span.set_output(out)

    @staticmethod
    def _span_set_model(span, model):
        try:
            from mlflow.tracing.constant import SpanAttributeKey
            span.set_attribute(SpanAttributeKey.MODEL, model)
        except Exception:
            pass

    @staticmethod
    def _span_set_usage(span, usage):
        """Tokens in the format native to the UI (mlflow.chat.tokenUsage)."""
        try:
            from mlflow.tracing.constant import SpanAttributeKey, TokenUsageKey
        except Exception:
            return
        d = {}
        if "prompt_tokens" in usage:
            d[TokenUsageKey.INPUT_TOKENS] = usage["prompt_tokens"]
        if "completion_tokens" in usage:
            d[TokenUsageKey.OUTPUT_TOKENS] = usage["completion_tokens"]
        if "total_tokens" in usage:
            d[TokenUsageKey.TOTAL_TOKENS] = usage["total_tokens"]
        if d:
            span.set_attribute(SpanAttributeKey.CHAT_USAGE, d)

    @staticmethod
    def _span_set_message_format(span):
        """The UI then knows that messages are in OpenAI format and can render them nicely."""
        try:
            from mlflow.tracing.constant import SpanAttributeKey
            span.set_attribute(SpanAttributeKey.MESSAGE_FORMAT, "openai")
        except Exception:
            pass

    def _input_payload(self, request_data):
        if "messages" in request_data:
            if not self.log_prompts:
                return {"messages_count": len(request_data["messages"] or [])}
            return {"messages": request_data["messages"]}
        if "prompt" in request_data:
            if not self.log_prompts:
                return {"prompt_chars": len(request_data["prompt"] or "")}
            return {"prompt": request_data["prompt"]}
        return {k: v for k, v in request_data.items() if k != "model"}

    @staticmethod
    def _parse_json(body_text):
        """Non-streaming response: a single JSON."""
        try:
            data = json.loads(body_text)
        except Exception:
            return None, {}
        usage = data.get("usage") or {}
        choices = data.get("choices") or []
        if not choices:
            return None, usage
        ch = choices[0]
        if "message" in ch:
            return ch["message"].get("content"), usage
        if "text" in ch:
            return ch["text"], usage
        return None, usage

    @staticmethod
    def _parse_sse(body_text):
        """Streaming response (SSE): merge the deltas and extract usage."""
        parts = []
        usage = {}
        for line in body_text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                continue
            try:
                chunk = json.loads(payload)
            except Exception:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices") or []:
                delta = ch.get("delta") or ch.get("message") or {}
                piece = delta.get("content") or delta.get("text")
                if piece:
                    parts.append(piece)
        return ("".join(parts) if parts else None), usage
