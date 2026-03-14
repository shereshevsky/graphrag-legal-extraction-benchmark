"""
Extraction pipeline: sends prompts to local models via Ollama or vLLM.

Supports:
  - Synchronous (single-request) and async (concurrent) execution
  - Ollama and vLLM backends
  - Model warmup to exclude cold-start from latency measurements
  - GPU utilization monitoring via nvidia-smi
"""

import asyncio
import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

# Defaults — override via set_backend_urls() or CLI flags
OLLAMA_BASE_URL = "http://localhost:11434"
VLLM_BASE_URL = "http://localhost:8000"


def set_backend_urls(ollama_url: str = None, vllm_url: str = None):
    """Override backend URLs for remote server deployment."""
    global OLLAMA_BASE_URL, VLLM_BASE_URL
    if ollama_url:
        OLLAMA_BASE_URL = ollama_url.rstrip("/")
        logger.info(f"Ollama URL: {OLLAMA_BASE_URL}")
    if vllm_url:
        VLLM_BASE_URL = vllm_url.rstrip("/")
        logger.info(f"vLLM URL: {VLLM_BASE_URL}")


# Models to benchmark — edit based on what you have pulled
DEFAULT_MODELS = [
    "llama3.1:8b",
    "mistral:7b",
    "qwen2.5:7b",
    "gemma2:9b",
    "phi3.5:3.8b",
]


@dataclass
class ExtractionResult:
    """Result of a single extraction attempt."""

    model: str
    strategy: str
    sample_id: str
    raw_response: str = ""
    parsed_json: Optional[Dict[str, Any]] = None
    json_valid: bool = False
    schema_valid: bool = False
    entities: List[Dict[str, str]] = field(default_factory=list)
    triples: List[Dict[str, str]] = field(default_factory=list)
    latency_seconds: float = 0.0
    error: Optional[str] = None
    gpu_utilization: Optional[float] = None  # % during this request


@dataclass
class GPUSample:
    """A single GPU utilization reading."""

    timestamp: float
    gpu_util_pct: float
    mem_used_mb: float
    mem_total_mb: float


# ═══════════════════════════════════════════════════════════════════════
#  GPU Monitoring
# ═══════════════════════════════════════════════════════════════════════


def sample_gpu_utilization() -> Optional[GPUSample]:
    """Take a single GPU utilization reading via nvidia-smi."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            return None
        line = result.stdout.strip().split("\n")[0]  # first GPU
        parts = [p.strip() for p in line.split(",")]
        return GPUSample(
            timestamp=time.time(),
            gpu_util_pct=float(parts[0]),
            mem_used_mb=float(parts[1]),
            mem_total_mb=float(parts[2]),
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
        return None


class GPUMonitor:
    """
    Background GPU utilization monitor.
    Samples nvidia-smi at a fixed interval during experiment runs.
    """

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.samples: List[GPUSample] = []
        self._running = False
        self._task: Optional[asyncio.Task] = None

    async def _poll(self):
        while self._running:
            s = sample_gpu_utilization()
            if s:
                self.samples.append(s)
            await asyncio.sleep(self.interval)

    def start_sync(self):
        """Start monitoring in a background thread (for sync execution)."""
        import threading

        self._running = True
        self._thread = threading.Thread(target=self._poll_sync, daemon=True)
        self._thread.start()

    def _poll_sync(self):
        while self._running:
            s = sample_gpu_utilization()
            if s:
                self.samples.append(s)
            time.sleep(self.interval)

    async def start_async(self):
        """Start monitoring as an asyncio task."""
        self._running = True
        self._task = asyncio.create_task(self._poll())

    def stop(self):
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()

    def get_summary(self) -> Dict[str, float]:
        if not self.samples:
            return {"avg_gpu_util": 0, "max_gpu_util": 0, "avg_mem_used_mb": 0}
        return {
            "avg_gpu_util": sum(s.gpu_util_pct for s in self.samples)
            / len(self.samples),
            "max_gpu_util": max(s.gpu_util_pct for s in self.samples),
            "avg_mem_used_mb": sum(s.mem_used_mb for s in self.samples)
            / len(self.samples),
            "max_mem_used_mb": max(s.mem_used_mb for s in self.samples),
            "num_samples": len(self.samples),
        }

    def get_samples_in_window(self, start: float, end: float) -> List[GPUSample]:
        """Get GPU samples within a time window."""
        return [s for s in self.samples if start <= s.timestamp <= end]

    def avg_util_in_window(self, start: float, end: float) -> Optional[float]:
        window = self.get_samples_in_window(start, end)
        if not window:
            return None
        return sum(s.gpu_util_pct for s in window) / len(window)


class RemoteGPUMonitor(GPUMonitor):
    """
    GPU monitor for remote servers — polls nvidia-smi over SSH.
    Requires passwordless SSH (key-based auth) to the GPU server.

    Usage:
        monitor = RemoteGPUMonitor(ssh_host="user@gpu-server", interval=1.0)
        monitor.start_sync()
        ...
        monitor.stop()
    """

    def __init__(self, ssh_host: str, interval: float = 1.0):
        super().__init__(interval=interval)
        self.ssh_host = ssh_host
        # Verify SSH connectivity on init
        try:
            result = subprocess.run(
                [
                    "ssh",
                    "-o",
                    "ConnectTimeout=5",
                    "-o",
                    "BatchMode=yes",
                    self.ssh_host,
                    "echo ok",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                logger.info(f"SSH connection to {ssh_host}: OK")
            else:
                logger.warning(
                    f"SSH to {ssh_host} failed: {result.stderr.strip()}. "
                    f"GPU monitoring will be unavailable."
                )
        except Exception as e:
            logger.warning(f"SSH check failed: {e}")

    def _poll_sync(self):
        """Override: poll nvidia-smi on the remote host via SSH."""
        while self._running:
            try:
                result = subprocess.run(
                    [
                        "ssh",
                        "-o",
                        "ConnectTimeout=3",
                        "-o",
                        "BatchMode=yes",
                        self.ssh_host,
                        "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total "
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if result.returncode == 0 and result.stdout.strip():
                    line = result.stdout.strip().split("\n")[0]
                    parts = [p.strip() for p in line.split(",")]
                    sample = GPUSample(
                        timestamp=time.time(),
                        gpu_util_pct=float(parts[0]),
                        mem_used_mb=float(parts[1]),
                        mem_total_mb=float(parts[2]),
                    )
                    self.samples.append(sample)
            except Exception:
                pass  # SSH hiccup — skip this sample
            time.sleep(self.interval)


# ═══════════════════════════════════════════════════════════════════════
#  Ollama Backend
# ═══════════════════════════════════════════════════════════════════════


def check_ollama_available() -> bool:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return r.status_code == 200
    except requests.ConnectionError:
        return False


def list_available_models() -> List[str]:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception as e:
        logger.error(f"Failed to list Ollama models: {e}")
        return []


def filter_available_models(requested: List[str]) -> List[str]:
    available = list_available_models()
    result = []
    for req in requested:
        base = req.split(":")[0]
        for avail in available:
            if avail.startswith(base) or avail == req:
                result.append(avail)
                break
    return list(dict.fromkeys(result))


def warmup_model(model: str, backend: str = "ollama") -> None:
    """
    Send a short throwaway request to load the model into GPU memory.
    This prevents cold-start latency from contaminating benchmark measurements.
    """
    logger.info(f"  Warming up {model} on {backend}...")
    try:
        if backend == "ollama":
            requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": model,
                    "prompt": "Hello",
                    "stream": False,
                    "options": {"num_predict": 1},
                    "keep_alive": "10m",  # keep model loaded for 10 min
                },
                timeout=120,
            )
        elif backend == "vllm":
            requests.post(
                f"{VLLM_BASE_URL}/v1/completions",
                json={
                    "model": model,
                    "prompt": "Hello",
                    "max_tokens": 1,
                },
                timeout=120,
            )
        logger.info(f"  {model} warmed up and loaded in GPU memory")
    except Exception as e:
        logger.warning(f"  Warmup failed for {model}: {e}")


def call_ollama(
    model: str,
    prompt: str,
    format_schema: Optional[dict] = None,
    temperature: float = 0.0,
    timeout: int = 120,
) -> Tuple[str, float]:
    """Synchronous Ollama generate call. Returns (response, latency)."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 2048,
        },
        "keep_alive": "10m",
    }
    if format_schema is not None:
        payload["format"] = format_schema

    start = time.perf_counter()
    r = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=timeout)
    elapsed = time.perf_counter() - start
    r.raise_for_status()
    return r.json().get("response", ""), elapsed


async def call_ollama_async(
    session,  # aiohttp.ClientSession
    model: str,
    prompt: str,
    format_schema: Optional[dict] = None,
    temperature: float = 0.0,
    timeout: int = 120,
) -> Tuple[str, float]:
    """Async Ollama generate call for concurrent requests."""
    import aiohttp

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 2048,
        },
        "keep_alive": "10m",
    }
    if format_schema is not None:
        payload["format"] = format_schema

    start = time.perf_counter()
    async with session.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json=payload,
        timeout=aiohttp.ClientTimeout(total=timeout),
    ) as resp:
        data = await resp.json()
    elapsed = time.perf_counter() - start
    return data.get("response", ""), elapsed


# ═══════════════════════════════════════════════════════════════════════
#  vLLM Backend
# ═══════════════════════════════════════════════════════════════════════


def check_vllm_available() -> bool:
    try:
        r = requests.get(f"{VLLM_BASE_URL}/v1/models", timeout=5)
        return r.status_code == 200
    except requests.ConnectionError:
        return False


def list_vllm_models() -> List[str]:
    try:
        r = requests.get(f"{VLLM_BASE_URL}/v1/models", timeout=10)
        r.raise_for_status()
        return [m["id"] for m in r.json().get("data", [])]
    except Exception:
        return []


def call_vllm(
    model: str,
    prompt: str,
    format_schema: Optional[dict] = None,
    temperature: float = 0.0,
    timeout: int = 120,
) -> Tuple[str, float]:
    """Synchronous vLLM completions call."""
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 2048,
        "temperature": temperature,
    }
    # vLLM supports guided decoding via guided_json parameter
    if format_schema is not None:
        payload["extra_body"] = {"guided_json": json.dumps(format_schema)}

    start = time.perf_counter()
    r = requests.post(f"{VLLM_BASE_URL}/v1/completions", json=payload, timeout=timeout)
    elapsed = time.perf_counter() - start
    r.raise_for_status()
    choices = r.json().get("choices", [])
    text = choices[0]["text"] if choices else ""
    return text, elapsed


async def call_vllm_async(
    session,
    model: str,
    prompt: str,
    format_schema: Optional[dict] = None,
    temperature: float = 0.0,
    timeout: int = 120,
) -> Tuple[str, float]:
    """Async vLLM completions call for concurrent requests."""
    import aiohttp

    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 2048,
        "temperature": temperature,
    }
    if format_schema is not None:
        payload["extra_body"] = {"guided_json": json.dumps(format_schema)}

    start = time.perf_counter()
    async with session.post(
        f"{VLLM_BASE_URL}/v1/completions",
        json=payload,
        timeout=aiohttp.ClientTimeout(total=timeout),
    ) as resp:
        data = await resp.json()
    elapsed = time.perf_counter() - start
    choices = data.get("choices", [])
    text = choices[0]["text"] if choices else ""
    return text, elapsed


# ═══════════════════════════════════════════════════════════════════════
#  JSON Parsing & Validation
# ═══════════════════════════════════════════════════════════════════════


def _strip_thinking_tokens(text: str) -> str:
    """Remove <think>...</think> blocks produced by reasoning models (DeepSeek R1, Qwen3)."""
    import re

    # Handle both complete and incomplete thinking blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Handle unclosed <think> block (model cut off mid-thought)
    text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL)
    return text.strip()


def parse_extraction_response(raw: str) -> Optional[Dict[str, Any]]:
    text = raw.strip()
    # Strip thinking tokens from reasoning models (DeepSeek R1, Qwen3)
    text = _strip_thinking_tokens(text)
    # Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Markdown code block
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            candidate = part.strip()
            if candidate.startswith("json"):
                candidate = candidate[4:].strip()
            if candidate.startswith("{"):
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass
    # First { ... } block
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    return None


def validate_schema(data: Dict[str, Any]) -> bool:
    if not isinstance(data, dict):
        return False
    if "entities" not in data or "triples" not in data:
        return False
    if not isinstance(data["entities"], list) or not isinstance(data["triples"], list):
        return False
    for ent in data["entities"]:
        if not isinstance(ent, dict) or "name" not in ent:
            return False
    for tri in data["triples"]:
        if not isinstance(tri, dict):
            return False
        if not all(k in tri for k in ("subject", "predicate", "object")):
            return False
    return True


# ═══════════════════════════════════════════════════════════════════════
#  High-level extraction (sync + async)
# ═══════════════════════════════════════════════════════════════════════


def _build_result(
    model: str,
    strategy_name: str,
    sample_id: str,
    raw: str,
    latency: float,
    gpu_monitor: Optional[GPUMonitor] = None,
    req_start: Optional[float] = None,
    req_end: Optional[float] = None,
) -> ExtractionResult:
    """Parse a raw response into a structured ExtractionResult."""
    result = ExtractionResult(
        model=model,
        strategy=strategy_name,
        sample_id=sample_id,
        raw_response=raw,
        latency_seconds=latency,
    )
    parsed = parse_extraction_response(raw)
    if parsed is not None:
        result.json_valid = True
        result.parsed_json = parsed
        if validate_schema(parsed):
            result.schema_valid = True
            result.entities = parsed.get("entities", [])
            result.triples = parsed.get("triples", [])
    else:
        result.error = "JSON parse failed"

    # Attach GPU utilization for this specific request window
    if gpu_monitor and req_start and req_end:
        result.gpu_utilization = gpu_monitor.avg_util_in_window(req_start, req_end)

    return result


def extract(
    model: str,
    strategy_name: str,
    sample_id: str,
    prompt: str,
    format_schema: Optional[dict] = None,
    backend: str = "ollama",
    gpu_monitor: Optional[GPUMonitor] = None,
) -> ExtractionResult:
    """Synchronous single extraction."""
    try:
        req_start = time.time()
        if backend == "vllm":
            raw, latency = call_vllm(model, prompt, format_schema)
        else:
            raw, latency = call_ollama(model, prompt, format_schema)
        req_end = time.time()
        return _build_result(
            model,
            strategy_name,
            sample_id,
            raw,
            latency,
            gpu_monitor,
            req_start,
            req_end,
        )
    except requests.Timeout:
        r = ExtractionResult(model=model, strategy=strategy_name, sample_id=sample_id)
        r.error = "Request timed out"
        return r
    except requests.ConnectionError:
        r = ExtractionResult(model=model, strategy=strategy_name, sample_id=sample_id)
        r.error = f"{backend} not reachable"
        return r
    except Exception as e:
        r = ExtractionResult(model=model, strategy=strategy_name, sample_id=sample_id)
        r.error = str(e)
        return r


async def extract_batch_async(
    tasks: List[dict],  # each: {model, strategy, sample_id, prompt, format_schema}
    backend: str = "ollama",
    max_concurrent: int = 4,
    gpu_monitor: Optional[GPUMonitor] = None,
) -> List[ExtractionResult]:
    """
    Run a batch of extractions concurrently using asyncio + aiohttp.

    This is where the GPU utilization improvement comes from:
    while one request is being decoded, others can be prefilling,
    keeping the GPU busy instead of idle.

    Args:
        tasks: list of extraction task dicts
        backend: "ollama" or "vllm"
        max_concurrent: max simultaneous requests (tune to your GPU memory)
        gpu_monitor: optional GPU monitor for per-request utilization tracking
    """
    import aiohttp

    semaphore = asyncio.Semaphore(max_concurrent)
    results: List[Optional[ExtractionResult]] = [None] * len(tasks)

    async def _run_one(idx: int, task: dict):
        async with semaphore:
            try:
                async with aiohttp.ClientSession() as session:
                    req_start = time.time()
                    if backend == "vllm":
                        raw, latency = await call_vllm_async(
                            session,
                            task["model"],
                            task["prompt"],
                            task.get("format_schema"),
                        )
                    else:
                        raw, latency = await call_ollama_async(
                            session,
                            task["model"],
                            task["prompt"],
                            task.get("format_schema"),
                        )
                    req_end = time.time()
                    results[idx] = _build_result(
                        task["model"],
                        task["strategy"],
                        task["sample_id"],
                        raw,
                        latency,
                        gpu_monitor,
                        req_start,
                        req_end,
                    )
            except Exception as e:
                r = ExtractionResult(
                    model=task["model"],
                    strategy=task["strategy"],
                    sample_id=task["sample_id"],
                )
                r.error = str(e)
                results[idx] = r

    await asyncio.gather(*[_run_one(i, t) for i, t in enumerate(tasks)])
    return results
