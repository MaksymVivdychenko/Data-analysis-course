"""Тонкий шар над LLM API зі структурованими (JSON) відповідями.

Ключові рішення:
* Кожен виклик повертає Pydantic-модель: відповідь моделі валідується схемою,
  а не парситься регулярками з тексту.
* Провайдер змінюється однією змінною середовища (gemini / anthropic / offline).
* Відповіді кешуються на диску за хешем (провайдер, модель, промпт, схема):
  повторний запуск ноутбука не витрачає квоту і дає той самий результат.
  Режим `offline` працює тільки з кешу, тож демо відтворюється без ключа.
* Кожен виклик пишеться в logs/llm_calls.jsonl: це основа для prompts.md.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Помилка виклику LLM (немає ключа, відмова моделі, невалідний JSON тощо)."""


class LLMClient:
    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        use_cache: bool = True,
        settings: Settings | None = None,
        max_attempts: int = 4,
    ):
        s = settings or get_settings()
        self.provider = (provider or s.provider).lower()
        self.model = model or (s.model if provider is None else _default_model(self.provider))
        self.language = s.language
        self.cache_dir = s.cache_dir
        self.log_path = s.log_path
        self.use_cache = use_cache
        self.max_attempts = max_attempts
        self._client = None
        self.stats = {"calls": 0, "cache_hits": 0}

    def __repr__(self) -> str:
        return f"LLMClient(provider={self.provider!r}, model={self.model!r})"

    # ------------------------------------------------------------------ public
    def structured(self, *, system: str, user: str, schema: type[T], task: str) -> T:
        """Викликати модель і отримати відповідь як екземпляр `schema`."""
        system = system.replace("{language}", self.language)
        schema_json = json.dumps(schema.model_json_schema(), sort_keys=True, ensure_ascii=False)
        # Ключ не залежить від провайдера: так режим offline може відтворити відповіді,
        # отримані раніше від Gemini/Claude. Щоб перепитати іншу модель, use_cache=False.
        key = _hash([system, user, schema_json])

        cached = self._cache_get(key)
        if cached is not None:
            self.stats["cache_hits"] += 1
            return schema.model_validate_json(cached)

        if self.provider == "offline":
            raise LLMError(
                f"[{task}] У кеші немає відповіді для цього запиту, а провайдер 'offline' "
                "не звертається до API. Задайте LLM_PROVIDER=gemini або anthropic і ключ у .env."
            )

        last_err: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            t0 = time.perf_counter()
            try:
                raw = self._call(system, user, schema)
                parsed = schema.model_validate_json(raw)
            except ValidationError as e:  # модель повернула JSON не за схемою
                last_err = e
                self._log(task, system, user, None, time.perf_counter() - t0, error=f"validation: {e}")
                continue
            except LLMError:
                raise
            except Exception as e:  # мережа, 429, 5xx: повторюємо з паузою
                last_err = e
                self._log(task, system, user, None, time.perf_counter() - t0, error=repr(e))
                if "PerDay" in str(e) or "per day" in str(e).lower():  # денний ліміт: повтори не допоможуть
                    raise LLMError(f"[{task}] Вичерпано денну квоту моделі {self.model}. Спробуйте завтра "
                                   "або іншу модель через LLM_MODEL (наприклад, gemini-2.5-flash-lite).") from e
                if attempt < self.max_attempts:
                    time.sleep(2 ** attempt)
                continue
            self.stats["calls"] += 1
            out = parsed.model_dump_json()
            self._cache_put(key, out)
            self._log(task, system, user, out, time.perf_counter() - t0)
            return parsed
        raise LLMError(f"[{task}] Не вдалося отримати валідну відповідь за {self.max_attempts} спроби: {last_err}")

    # --------------------------------------------------------------- providers
    def _call(self, system: str, user: str, schema: type[BaseModel]) -> str:
        if self.provider == "gemini":
            return self._call_gemini(system, user, schema)
        if self.provider == "anthropic":
            return self._call_anthropic(system, user, schema)
        raise LLMError(f"Невідомий провайдер: {self.provider}")

    def _call_gemini(self, system: str, user: str, schema: type[BaseModel]) -> str:
        from google import genai
        from google.genai import types

        if self._client is None:
            try:
                # v1beta: system_instruction і response_schema у v1 підтримуються не для всіх типів ключів
                self._client = genai.Client(http_options=types.HttpOptions(api_version="v1beta"))
            except Exception as e:
                raise LLMError(f"Не вдалося створити клієнт Gemini (чи задано GEMINI_API_KEY?): {e}") from e
        resp = self._client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.2,
            ),
        )
        if not resp.text:
            raise RuntimeError(f"Порожня відповідь Gemini: {resp.prompt_feedback or resp.candidates}")
        return resp.text

    def _call_anthropic(self, system: str, user: str, schema: type[BaseModel]) -> str:
        import anthropic

        if self._client is None:
            self._client = anthropic.Anthropic()  # ключ з ANTHROPIC_API_KEY
        try:
            resp = self._client.messages.parse(
                model=self.model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=schema,
            )
        except anthropic.AuthenticationError as e:
            raise LLMError(f"Невірний або відсутній ANTHROPIC_API_KEY: {e}") from e
        except anthropic.BadRequestError as e:
            raise LLMError(f"Запит відхилено API: {e}") from e
        if resp.stop_reason == "refusal":
            raise LLMError("Модель відмовилася відповідати на запит (stop_reason=refusal).")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("Відповідь обрізана по max_tokens")
        return resp.parsed_output.model_dump_json()

    # ------------------------------------------------------------ cache & log
    def _cache_get(self, key: str) -> str | None:
        if not self.use_cache:
            return None
        p = self.cache_dir / f"{key}.json"
        return p.read_text(encoding="utf-8") if p.exists() else None

    def _cache_put(self, key: str, value: str) -> None:
        if not self.use_cache:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / f"{key}.json").write_text(value, encoding="utf-8")

    def _log(self, task, system, user, response, latency, error=None) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "task": task,
            "provider": self.provider,
            "model": self.model,
            "latency_s": round(latency, 2),
            "system_chars": len(system),
            "user_chars": len(user),
            "response": json.loads(response) if response else None,
            "error": error,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _default_model(provider: str) -> str:
    from .config import DEFAULT_MODELS

    return DEFAULT_MODELS.get(provider, "")


def _hash(parts: list[str]) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]
