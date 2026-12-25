#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smoke-тест для Uncensored AI Colab.

Проверяет уже запущенный llama-server (OpenAI-совместимый API):
  1) /health              — сервер жив;
  2) /v1/models           — модель загружена;
  3) /tokenize            — токенизатор отвечает;
  4) /v1/chat/completions — короткий нестриминговый ответ;
  5) /v1/chat/completions — стриминговый ответ (SSE).

Запуск в Colab (после выполнения блокнота, когда сервер уже работает):
    !python /content/uncensored_ai/test_smoke.py

Или с явным адресом/моделью:
    !python /content/uncensored_ai/test_smoke.py --base-url http://127.0.0.1:8080 --model v4pro-qwen3.5-9b-heretic

Коды возврата:
    0 — все проверки пройдены;
    1 — проверка не пройдена;
    2 — не удалось подключиться к серверу (он не запущен?).

Скрипт не требует torch и не скачивает модели. Нужен только пакет requests.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

try:
    import requests
except ImportError:  # pragma: no cover
    print("❌ Не установлен пакет requests. Выполни: pip install requests")
    sys.exit(1)


OK = "✅"
FAIL = "❌"
WARN = "⚠️"


class SmokeError(Exception):
    """Проверка не пройдена (сервер отвечает, но неправильно)."""


def _headers(api_key: str) -> dict:
    """Заголовки авторизации, если llama-server запущен с --api-key."""
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def check_health(base_url: str, timeout: float) -> None:
    try:
        r = requests.get(f"{base_url}/health", timeout=min(timeout, 15))
    except requests.RequestException as e:
        raise ConnectionError(str(e)) from e
    if r.status_code != 200:
        raise SmokeError(f"/health вернул HTTP {r.status_code} (сервер ещё загружает модель?): {r.text[:200]}")
    try:
        status = r.json().get("status")
    except ValueError:
        status = None
    if status not in ("ok", None):
        raise SmokeError(f"/health вернул статус {status!r}, ожидался 'ok'")
    print(f"{OK} /health — сервер жив")


def list_models(base_url: str, timeout: float, api_key: str = "") -> list[str]:
    r = requests.get(f"{base_url}/v1/models", headers=_headers(api_key), timeout=min(timeout, 30))
    if r.status_code != 200:
        raise SmokeError(f"/v1/models вернул HTTP {r.status_code}: {r.text[:200]}")
    data = r.json().get("data") or []
    ids = [str(m.get("id")) for m in data if isinstance(m, dict) and m.get("id")]
    if not ids:
        raise SmokeError("/v1/models не вернул ни одной модели")
    print(f"{OK} /v1/models — доступны: {', '.join(ids[:5])}")
    return ids


def check_tokenize(base_url: str, timeout: float, api_key: str = "") -> None:
    r = requests.post(f"{base_url}/tokenize", json={"content": "Привет, мир! Hello, world!"},
                      headers=_headers(api_key), timeout=min(timeout, 30))
    if r.status_code != 200:
        print(f"{WARN} /tokenize вернул HTTP {r.status_code} — пропускаю (не критично)")
        return
    tokens = r.json().get("tokens") or []
    if not tokens:
        raise SmokeError("/tokenize вернул пустой список токенов")
    print(f"{OK} /tokenize — {len(tokens)} токенов в тестовой фразе")


def _extract_text(message: dict) -> tuple[str, str]:
    """Возвращает (content, reasoning_content) из message-объекта ответа."""
    content = message.get("content") or ""
    if isinstance(content, list):  # на случай мультимодального формата
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    return str(content), str(reasoning)


def check_chat(base_url: str, model: str, timeout: float, api_key: str = "") -> None:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Отвечай предельно коротко."},
            {"role": "user", "content": "Скажи ровно одно слово: ОК"},
        ],
        "max_tokens": 256,
        "temperature": 0.0,
        "stream": False,
    }
    t0 = time.time()
    r = requests.post(f"{base_url}/v1/chat/completions", json=payload, headers=_headers(api_key), timeout=timeout)
    elapsed = time.time() - t0
    if r.status_code != 200:
        raise SmokeError(f"/v1/chat/completions вернул HTTP {r.status_code}: {r.text[:300]}")
    data = r.json()
    choices = data.get("choices") or []
    if not choices:
        raise SmokeError("в ответе нет choices")
    msg = choices[0].get("message") or {}
    content, reasoning = _extract_text(msg)
    if not content.strip() and not reasoning.strip():
        raise SmokeError(f"пустой ответ модели: {json.dumps(data)[:300]}")
    sample = (content or reasoning).strip().replace("\n", " ")[:80]
    extra = " (ответ в reasoning_content)" if not content.strip() else ""
    print(f"{OK} chat (без стрима) — {elapsed:.1f} с, ответ: «{sample}»{extra}")


def check_stream(base_url: str, model: str, timeout: float, api_key: str = "") -> None:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Отвечай предельно коротко."},
            {"role": "user", "content": "Перечисли три цвета через запятую."},
        ],
        "max_tokens": 256,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.time()
    chunks = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    timings: dict = {}
    with requests.post(f"{base_url}/v1/chat/completions", json=payload, stream=True,
                       headers=_headers(api_key), timeout=timeout) as r:
        if r.status_code != 200:
            raise SmokeError(f"stream вернул HTTP {r.status_code}: {r.text[:300]}")
        for raw in r.iter_lines(decode_unicode=False):
            if not raw:
                continue
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if obj.get("error"):
                raise SmokeError(f"ошибка в потоке: {str(obj['error'])[:200]}")
            if obj.get("timings"):
                timings = obj["timings"]
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                if rc:
                    reasoning_parts.append(str(rc))
                c = delta.get("content")
                if c:
                    content_parts.append(str(c))
                if rc or c:
                    chunks += 1
    elapsed = time.time() - t0
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    if chunks == 0 or (not content.strip() and not reasoning.strip()):
        raise SmokeError("стрим не вернул текста")
    speed = timings.get("predicted_per_second") or timings.get("predicted_per_second_1") or 0
    speed_txt = f", {float(speed):.1f} ток/с" if speed else ""
    print(f"{OK} chat (стрим) — {chunks} чанков за {elapsed:.1f} с{speed_txt}; ответ: «{(content or reasoning).strip()[:80]}»")


def main() -> int:
    ap = argparse.ArgumentParser(description="Smoke-тест llama-server для Uncensored AI Colab")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080", help="адрес llama-server (по умолчанию http://127.0.0.1:8080)")
    ap.add_argument("--model", default="", help="id модели; по умолчанию берётся первая из /v1/models")
    ap.add_argument("--timeout", type=float, default=240.0, help="таймаут запроса к модели, сек (по умолчанию 240)")
    ap.add_argument("--api-key", default=os.environ.get("LLAMA_API_KEY", ""),
                    help="API-ключ llama-server (если запущен с --api-key); по умолчанию из переменной LLAMA_API_KEY")
    ap.add_argument("--no-stream", action="store_true", help="пропустить проверку стриминга")
    args = ap.parse_args()
    base_url = args.base_url.rstrip("/")

    print(f"Smoke-тест: {base_url}")
    try:
        check_health(base_url, args.timeout)
        ids = list_models(base_url, args.timeout, args.api_key)
        model = args.model or ids[0]
        print(f"   проверяемая модель: {model}")
        check_tokenize(base_url, args.timeout, args.api_key)
        check_chat(base_url, model, args.timeout, args.api_key)
        if not args.no_stream:
            check_stream(base_url, model, args.timeout, args.api_key)
    except ConnectionError as e:
        print(f"{FAIL} Нет соединения с llama-server ({e}).")
        print("   Сервер ещё не запущен? Выполни ячейки блокнота по порядку (или перезапусти ячейку «Запуск llama-server»).")
        return 2
    except SmokeError as e:
        print(f"{FAIL} Проверка не пройдена: {e}")
        return 1
    except requests.RequestException as e:
        print(f"{FAIL} Ошибка сети/таймаут: {e}")
        print("   Если модель думает долго — увеличь --timeout, либо проверь лог: /content/uncensored_ai/logs/llama-server.log")
        return 1
    print(f"{OK} Все smoke-проверки пройдены.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
