import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "http://127.0.0.1:8080"
SCHEMA = {
    "type": "object",
    "properties": {
        "ok": {"type": "string", "maxLength": 40},
        "score": {"type": "integer", "enum": [1, 2, 3]}
    },
    "required": ["ok", "score"]
}

# Build mixed-length prompts (2K to 12K tokens, total ~205K KV across 32 streams — exact match to Kronika thinking mix!)
chunk = "Rozmowa testowa o kernelach CUDA, optymalizacji pamięci GDDR6 i analizie długich wątków Kroniki. " * 20  # ~400 tok

def run_stream(i):
    # Mix: 8 streams @ ~11.5K tok, 8 @ ~7.5K, 8 @ ~4.5K, 8 @ ~2.5K -> total ~208K KV!
    mult = [28, 18, 11, 6][i % 4]
    text = f"[Stream {i}] " + (chunk * mult)
    payload = {
        "messages": [{"role": "user", "content": text}],
        "enable_thinking": True,
        "temperature": 0.0,
        "max_tokens": 120,
        "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": SCHEMA}},
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode("utf-8"))
        return d["usage"]["prompt_tokens"], d["usage"]["completion_tokens"], d["timings"]["predicted_per_second"]

t0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=32) as ex:
    res = list(ex.map(run_stream, range(32)))
wall = time.perf_counter() - t0
tot_pp = sum(x[0] for x in res)
tot_gen = sum(x[1] for x in res)
print(f"Mixed 2K-12K B=32 (total KV={tot_pp+tot_gen}): wall={wall:.2f}s | tot_pp={tot_pp} | tot_gen={tot_gen}")
