import json
import urllib.request

BASE = "http://127.0.0.1:8080"

SCHEMA_OPT = {
    "type": "object",
    "properties": {
        "a": {"type": "string", "maxLength": 20},
        "b_opt": {"type": "integer"},
        "c": {"type": "string", "enum": ["tak", "nie"]},
    },
    "required": ["a", "c"]
}

def test_sse():
    payload = {
        "messages": [
            {"role": "system", "content": "Odpowiedz krótko w JSON."},
            {"role": "user", "content": "Czy 2+2=4? Odpowiedz krótko."}
        ],
        "enable_thinking": True,
        "temperature": 0.0,
        "max_tokens": 1200,
        "stream": True,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "opt_test", "schema": SCHEMA_OPT}
        }
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    reasoning = ""
    content = ""
    finish = None
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            d = line[6:]
            if d == "[DONE]":
                break
            chunk = json.loads(d)
            ch = chunk["choices"][0]
            delta = ch.get("delta", {})
            if "reasoning_content" in delta:
                reasoning += delta["reasoning_content"]
            if "content" in delta:
                content += delta["content"]
            if ch.get("finish_reason") is not None:
                finish = ch["finish_reason"]
    print("SSE finish:", finish, "| reasoning_len:", len(reasoning), "| content:", content)
    obj = json.loads(content)
    assert "a" in obj and "c" in obj and obj["c"] in ["tak", "nie"]
    assert len(obj["a"]) <= 20
    assert set(obj.keys()).issubset({"a", "b_opt", "c"})
    print("PASS SSE thinking + optional-props JSON Schema!")

if __name__ == "__main__":
    test_sse()
