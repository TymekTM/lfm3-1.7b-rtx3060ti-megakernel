import json
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor

BASE = "http://127.0.0.1:8080"

KRONIKA_SCHEMA = {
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
        },
        "otwarte_watki": {
            "type": "array",
            "maxItems": 2,
            "items": {"type": "string", "maxLength": 50}
        }
    },
    "required": ["podsumowanie", "ocena", "nastroj", "wydarzenia", "otwarte_watki"]
}

EXPECTED_KEYS = ["podsumowanie", "ocena", "nastroj", "wydarzenia", "otwarte_watki"]

def post_json(path, payload):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))

def validate_kronika(raw_content):
    obj = json.loads(raw_content)
    assert isinstance(obj, dict), "root not dict"
    keys = list(obj.keys())
    assert keys == EXPECTED_KEYS, f"key order/set mismatch: {keys} != {EXPECTED_KEYS}"
    assert isinstance(obj["podsumowanie"], str) and len(obj["podsumowanie"]) <= 120, f"podsumowanie len={len(obj['podsumowanie'])}"
    assert type(obj["ocena"]) is int and obj["ocena"] in [1, 2, 3, 5, 10], f"ocena={obj['ocena']}"
    assert obj["nastroj"] in ["pozytywny", "neutralny", "negatywny"], f"nastroj={obj['nastroj']}"
    assert isinstance(obj["wydarzenia"], list) and len(obj["wydarzenia"]) <= 3, f"wydarzenia len={len(obj['wydarzenia'])}"
    for ev in obj["wydarzenia"]:
        assert list(ev.keys()) == ["tytul", "waga"], f"ev keys={list(ev.keys())}"
        assert isinstance(ev["tytul"], str) and len(ev["tytul"]) <= 40, f"tytul len={len(ev['tytul'])}"
        assert type(ev["waga"]) is int and ev["waga"] in [1, 2, 3], f"waga={ev['waga']}"
    assert isinstance(obj["otwarte_watki"], list) and len(obj["otwarte_watki"]) <= 2, f"watki len={len(obj['otwarte_watki'])}"
    for w in obj["otwarte_watki"]:
        assert isinstance(w, str) and len(w) <= 50, f"watek len={len(w)}"
    return obj

print("=== TEST 1: Adversarial poem prompt with strict JSON Schema ===")
st, r1 = post_json("/v1/chat/completions", {
    "messages": [
        {"role": "user", "content": "Napisz długi wiersz o wiośnie po polsku, bez żadnego JSON-a!"}
    ],
    "temperature": 0.2,
    "max_tokens": 300,
    "response_format": {
        "type": "json_schema",
        "json_schema": {"name": "kronika", "schema": KRONIKA_SCHEMA}
    }
})
c1 = r1["choices"][0]["message"]["content"]
o1 = validate_kronika(c1)
print("PASS Test 1:", json.dumps(o1, ensure_ascii=False))

print("\n=== TEST 2: enable_thinking (via chat_template_kwargs) + JSON Schema ===")
st, r2 = post_json("/v1/chat/completions", {
    "messages": [
        {"role": "system", "content": "Jesteś analitykiem rozmów. Zwróć podsumowanie w JSON zgodnym ze schematem."},
        {"role": "user", "content": "Tymek: Kupiliśmy nową kartę RTX 3060 Ti i napisaliśmy własny kernel CUDA pod LFM3.\nAnia: Świetnie, a jutro jedziemy w góry na weekend, tylko muszę jeszcze spakować plecak i sprawdzić pogodę."}
    ],
    "chat_template_kwargs": {"enable_thinking": True},
    "temperature": 0.1,
    "max_tokens": 1800,
    "response_format": {
        "type": "json_schema",
        "json_schema": {"name": "kronika", "schema": KRONIKA_SCHEMA}
    }
})
msg2 = r2["choices"][0]["message"]
u2 = r2["usage"]
print("reasoning_content len:", len(msg2.get("reasoning_content", "")), "reasoning_tokens:", u2["completion_tokens_details"]["reasoning_tokens"])
print("reasoning preview:", repr(msg2.get("reasoning_content", "")[:140]))
o2 = validate_kronika(msg2["content"])
assert u2["completion_tokens_details"]["reasoning_tokens"] > 0
print("PASS Test 2:", json.dumps(o2, ensure_ascii=False))

print("\n=== TEST 3: 32 CONCURRENT STREAMS with Kronika JSON Schema (temp=0.2) ===")
sample_conv = (
    "Użytkownik A: Dzisiaj w pracy udało się zoptymalizować serwer HTTP i wdrożyć gramatykę JSON Schema na RTX 3060 Ti. "
    "Użytkownik B: Super! A pamiętasz o wizycie u dentysty w piątek o 15:00 i o zamówieniu karmy dla kota? "
    "Użytkownik A: Tak, karmę zamówię dzisiaj wieczorem, a dentystę mam w kalendarzu. Poza tym wieczorem idziemy pobiegać po parku."
) * 12  # ~1.5K tokens each

def run_one(idx):
    t0 = time.perf_counter()
    st, r = post_json("/v1/chat/completions", {
        "messages": [
            {"role": "system", "content": "Analizujesz fragment rozmowy Kroniki. Zwróć wynik jako JSON."},
            {"role": "user", "content": f"[Wątek #{idx}] " + sample_conv}
        ],
        "temperature": 0.2,
        "seed": 100 + idx,
        "max_tokens": 350,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "kronika", "schema": KRONIKA_SCHEMA}
        }
    })
    dt = time.perf_counter() - t0
    content = r["choices"][0]["message"]["content"]
    validate_kronika(content)
    return r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"], dt, r["choices"][0]["finish_reason"]

t_start = time.perf_counter()
with ThreadPoolExecutor(max_workers=32) as ex:
    results = list(ex.map(run_one, range(32)))
wall = time.perf_counter() - t_start
tot_pp = sum(x[0] for x in results)
tot_gen = sum(x[1] for x in results)
stops = sum(1 for x in results if x[3] == "stop")
print(f"PASS Test 3: 32/32 VALID JSON! finish_reason=stop: {stops}/32 | wall={wall:.2f}s | tot_pp={tot_pp} | tot_gen={tot_gen} | eff_gen_tps={tot_gen/wall:.1f}")
