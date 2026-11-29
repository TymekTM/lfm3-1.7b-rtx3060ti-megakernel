import json
import urllib.request

BASE = "http://127.0.0.1:8080"
SCHEMA = {
    "type": "object",
    "properties": {
        "podsumowanie": {"type": "string", "maxLength": 120},
        "ocena": {"type": "integer", "enum": [1, 2, 3, 5, 10]},
        "nastroj": {"type": "string", "enum": ["pozytywny", "neutralny", "negatywny"]},
        "wydarzenia": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "tytul": {"type": "string", "maxLength": 40},
                    "waga": {"type": "integer", "enum": [1, 2, 3]}
                },
                "required": ["tytul", "waga"]
            }
        }
    },
    "required": ["podsumowanie", "ocena", "nastroj", "wydarzenia"]
}

def post(payload):
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))

prompt = "Tymek: Zoptymalizowaliśmy prefill do 11.5K tok/s na RTX 3060 Ti i wrzuciliśmy JSON Schema.\nAnia: Super, a jutro jedziemy w góry na cały weekend, pamiętaj o kurtce przeciwdeszczowej i termosie!"

print("=== TEST A: Auto-close 768 tok before max_tokens (max_tokens=900 -> cap at 132) ===")
r1 = post({
    "messages": [
        {"role": "system", "content": "Przeanalizuj bardzo szczegółowo rozmowę i zwróć JSON."},
        {"role": "user", "content": prompt}
    ],
    "enable_thinking": True,
    "temperature": 0.0,
    "max_tokens": 900,
    "response_format": {"type": "json_schema", "json_schema": {"name": "k", "schema": SCHEMA}}
})
m1 = r1["choices"][0]["message"]
u1 = r1["usage"]
o1 = json.loads(m1["content"])
print(f"finish={r1['choices'][0]['finish_reason']} reasoning_tok={u1['completion_tokens_details']['reasoning_tokens']} total_comp={u1['completion_tokens']}")
print("JSON:", json.dumps(o1, ensure_ascii=False))
assert r1["choices"][0]["finish_reason"] == "stop"
assert u1["completion_tokens_details"]["reasoning_tokens"] <= 132

print("\n=== TEST B: Explicit max_thinking_tokens=80 (max_tokens=1500) ===")
r2 = post({
    "messages": [
        {"role": "system", "content": "Przeanalizuj bardzo szczegółowo rozmowę i zwróć JSON."},
        {"role": "user", "content": prompt}
    ],
    "enable_thinking": True,
    "max_thinking_tokens": 80,
    "temperature": 0.0,
    "max_tokens": 1500,
    "response_format": {"type": "json_schema", "json_schema": {"name": "k", "schema": SCHEMA}}
})
m2 = r2["choices"][0]["message"]
u2 = r2["usage"]
o2 = json.loads(m2["content"])
print(f"finish={r2['choices'][0]['finish_reason']} reasoning_tok={u2['completion_tokens_details']['reasoning_tokens']} total_comp={u2['completion_tokens']}")
print("JSON:", json.dumps(o2, ensure_ascii=False))
assert r2["choices"][0]["finish_reason"] == "stop"
assert u2["completion_tokens_details"]["reasoning_tokens"] <= 80
print("ALL THINK_CAP TESTS PASSED!")
