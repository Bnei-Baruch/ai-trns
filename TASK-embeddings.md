# Задача: сервис эмбеддингов (bge-m3) для семантического поиска archive-backend

Поставлено: 2026-12-01, от сессии archive-backend (одобрено пользователем). Ветка `feature/embeddings`, без push без пользователя.

## Зачем
archive-backend добавляет агенту поиска инструмент `semantic_search`: текст запроса → вектор → Qdrant → куски уроков.
Индексатор (куски уроков и источников) и backend должны кодировать **одним и тем же** сервисом, иначе индекс и запросы
несовместимы. Сервис только превращает текст в векторы: про Qdrant, архив и права доступа он не знает.

Проба на `stt` (2026-12-01, сделала archive-backend): 1000 частей уроков на иврите → 19 023 куска (медиана ~455 токенов),
sentence-transformers `BAAI/bge-m3`, fp16, пачка 32, normalize: ~98 кусков/с, ~43k токенов/с, пик 1,5 ГБ VRAM на RTX 3070;
запрос 15–25 мс на прогретой модели. Качество хорошее, в т.ч. ru/en запрос → иврит. Весь корпус ≈ 1 млн кусков ≈ 2,5–3 ч GPU.

## Состояние `stt` (проверено 2026-12-01)
- GPU: занято 4,5 из 8 ГБ (сервис абзацев ~2,1 ГБ + что-то ещё — проверить перед замером, не трогать чужие процессы).
- Порты: 8766 — абзацы, 6333 — Qdrant (на внутреннем IP). 8767 свободен.
- Веса `BAAI/bge-m3` в `/home/stt/.cache/huggingface`, ревизия `5617a9f61b028005a4858fdac845db406aefb181`.
- conda env `mdb-search` (torch 2.14+cu130, sentence-transformers 6.0.1, transformers 5.17) — есть всё нужное.

## Контракт (предложение)
Сервис `python -m ai_trns.embeddings.service`, порт `8767`, только внутренняя сеть.

**Авторизация** (все эндпоинты, кроме `/health`): `Authorization: Bearer <key>` или `X-API-Key: <key>`.
Ключи именованные: `EMBEDDINGS_KEYS=indexer:…,backend:…` (формат как `AI_TRNS_API_KEYS`); имя ключа пишется в журнал.
Нет/чужой ключ → 401.

**`POST /v1/embeddings`** (совместим с OpenAI):
```json
{"input": "текст" | ["текст", ...], "model": "bge-m3", "encoding_format": "float" | "base64"}
```
→
```json
{"object": "list",
 "data": [{"object": "embedding", "index": 0, "embedding": [0.01, ...]}],
 "model": "BAAI/bge-m3@5617a9f6",
 "usage": {"prompt_tokens": 455, "total_tokens": 455}}
```
- `model` в запросе: `bge-m3`, `BAAI/bge-m3` или полное `BAAI/bge-m3@<ревизия>`; другое → 400 `model_not_found`.
  В ответе — id и первые 8 знаков ревизии: индексатор записывает это рядом с индексом.
- Векторы плотные (dense), 1024 float32, нормированы (L2 = 1) → в Qdrant метрика Cosine или Dot.
  `base64` — float32 little-endian, как у OpenAI. `dimensions` — только 1024 или не задан, иначе 400.
- Порядок `data` = порядок `input`; внутри пачка сортируется по длине и считается частями по `EMBEDDINGS_BATCH_SIZE` (32).
- `usage` — токены по токенизатору модели (со спецтокенами).
- Не поддерживаются (→ 400): `input` из id токенов, пустая строка, не-строки.

**Ограничения** (→ 400, без молчаливой обрезки):
- элементов в запросе ≤ `EMBEDDINGS_MAX_ITEMS` (256);
- токенов в одном входе ≤ `EMBEDDINGS_MAX_TOKENS` (1024) — в ошибке номер входа и его длина;
- тело запроса ≤ `EMBEDDINGS_MAX_BODY_MB` (16) → иначе 413.
- Обрезка — только по явному `"truncate": true` (поле не из OpenAI; по умолчанию false).

**Ошибки** — в формате OpenAI, чтобы их понял обычный клиент (Go):
`{"error": {"message": "...", "type": "invalid_request_error" | "authentication_error" | "server_error", "code": "..."}}`.
Нехватка памяти GPU → 503 (можно повторить).

**`GET /health`** (без ключа): `{"status": "ok", "loaded": true, "model": "BAAI/bge-m3", "revision": "5617a9f6…",
"dtype": "float16", "device": "cuda", "dim": 1024, "max_tokens": 1024, "max_items": 256}`.

## Обёртки в API ai-trns (решение пользователя 2026-12-01)
backend archive ходит не на `stt`, а в API ai-trns (`ai-tools`, `:8766`, снаружи `https://ai-tools.kab.info/ai-trns/` —
Angie пропускает POST, буферизация выкл., проверено); API проксирует на `stt` (`ai-tools → stt` открыт: 22, 8766, 6333, 6334;
firewalld на `stt` выключен). Индексатор ходит на `stt` напрямую (`:8767` своим ключом, Qdrant своим ключом) — тот же сервис,
те же векторы.
- Доступ: только ключи сервисов (`AI_TRNS_API_KEYS`, `Bearer` или `X-API-Key`); токены пользователей Keycloak → 403.
- `POST /v1/embeddings` → `AI_TRNS_EMBEDDINGS_URL` + `/v1/embeddings` с `AI_TRNS_EMBEDDINGS_KEY`; тело и ответ как есть
  (включая 4xx). `GET /v1/models` — один элемент, для клиентов OpenAI.
- Qdrant, только чтение, тело и ответ как есть → `AI_TRNS_QDRANT_URL` с `api-key: AI_TRNS_QDRANT_KEY`:
  `POST /qdrant/collections/{name}/points/query/groups`, `POST /qdrant/collections/{name}/points/query`,
  `GET /qdrant/collections/{name}`. Остальные пути и методы → 404/405. `{name}` — из `AI_TRNS_QDRANT_COLLECTIONS` (можно алиас),
  иначе 403; то же для `lookup_from.collection` / `with_lookup.collection` в теле.
- Таймауты к `stt`: `AI_TRNS_EMBEDDINGS_TIMEOUT` (30 с), `AI_TRNS_QDRANT_TIMEOUT` (10 с); нет ответа → 504, нет соединения → 502
  (на `/qdrant/*` — `{"detail": ...}`; на `/v1/*` — в формате OpenAI `{"error": {...}}`, тип `server_error`,
  чтобы обычный клиент OpenAI их понял; это ошибка обёртки, не апстрима). Ответ не копится дольше нужного: тело читается целиком (оно небольшое).
  Если клиент оборвал запрос — запрос к `stt` дорабатывает до таймаута, ответ выбрасывается.
- Заголовок `Server-Timing: upstream;dur=<мс>, total;dur=<мс>`.
- Не настроено (`*_URL` пуст) → 503.

## Поведение
- Одно вычисление на GPU одновременно, но lock берётся **на каждую подпачку** (`EMBEDDINGS_BATCH_SIZE`, 16 ≈ 0,2 с; было 32 — см. замер), а не на
  запрос целиком. Короткие запросы (≤ `EMBEDDINGS_PRIORITY_ITEMS`, по умолчанию 4 входа) идут вне очереди: следующую
  подпачку получает ждущий короткий запрос, а не длинная пачка. Тогда запрос поиска во время переиндексации ждёт не
  ~3 с (пачка 256), а не дольше одной подпачки (~0,2 с). Токенизация и проверка лимитов — до lock, на CPU, у коротких
  запросов — свой токенизатор (иначе ждут подсчёта токенов пачки 256).
  Просьба archive-backend 2026-12-01.
- Модель грузится при старте (запросы сразу быстрые). Выгрузка по простою — `EMBEDDINGS_IDLE_UNLOAD_S`, по умолчанию 0 (выкл.):
  повторная загрузка 9–66 с.
- `EMBEDDINGS_DEVICE` (`cuda`/`cpu`), `EMBEDDINGS_DTYPE` (`float16` на cuda, `float32` на cpu) — один на все запросы.
- Модель и ревизия закреплены: `EMBEDDINGS_MODEL=BAAI/bge-m3`, `EMBEDDINGS_REVISION=<коммит HF>`; в unit `HF_HUB_OFFLINE=1` —
  сервис никогда не скачивает сам, обновление модели — осознанное действие (и переиндексация).
- Тяжёлые зависимости (torch, sentence-transformers) импортируются лениво; модуль — stdlib, как `ai_trns/paragraphs/service.py`.

## Шаги
1. `ai_trns/embeddings/service.py` (+ `__init__.py`): разбор запроса, ключи, лимиты, сортировка и обратный порядок,
   base64, ошибки OpenAI, `/health`.
2. `tests/test_embeddings.py` — с поддельной моделью (без GPU и скачиваний): оба заголовка ключа, именованные ключи, порядок
   при сортировке, лимиты → 400, base64, `model`, `/health`, 401/404.
2a. Обёртки в API (`ai_trns/api/semantic.py`) + тесты с поддельными апстримами; переменные в `ai-trns-api.env.example`.
3. `scripts/ai-trns-embeddings.service` + `scripts/ai-trns-embeddings.env.example` (без адресов и ключей).
4. Деплой на `stt`: код в `/home/stt/ai-trns-embeddings` (как абзацы), env `mdb-search`, пользователь `stt`.
5. Замер на `stt`: пропускная способность на пачках кусков ~500 токенов (пачки 64/256) и задержка одного запроса (p50/p95),
   пик VRAM. Записать сюда.
6. Отправить контракт в archive-backend-30; README/ARCHITECTURE/TODO обновить.

## Этап 2 (после индексации на `stt`): Qdrant в ai-trns
Стенд уже работает на `stt` (ставила archive-backend): Qdrant 1.20.2, статический musl-бинарник в `/opt/qdrant/bin`
(gnu-сборке нужна glibc ≥ 2.38, на Rocky 9 — 2.34), конфиг `/etc/qdrant/config.yaml` (api_key, внутренний IP, порты 6333/6334,
телеметрия выкл.), данные `/var/lib/qdrant`, systemd `qdrant.service` с MemoryHigh=5G / MemoryMax=6G и hardening,
системный пользователь `qdrant`. Задача: положить в `scripts/` unit, пример конфига и заметки по установке, повторяющие стенд.
Прод-хост не выбран (у `ai-tools` sm_75 и драйвер 535 — см. TODO). **Не сейчас.**

## Не делать
- Нарезку на куски, индексатор, изменения archive-backend (делает archive-backend).
- Адреса хостов и ключи в репозитории.
- Не трогать сервис абзацев, Qdrant и чужие процессы на `stt`.

## Открыто
- Окружение на `stt`: `mdb-search` используют только старый эксперимент `/home/mdb-search` (последнее 2026-09-22) и проба
  bge-m3; сервисов нет. Предложение: клон в отдельный env `embeddings` (`conda create --clone`, жёсткие ссылки).
- Деплой на `stt` и в API на `ai-tools` — с согласия пользователя.
- Доступ archive-backend (решение их пользователя 2026-12-01): только через публичный `https://ai-tools.kab.info/ai-trns`
  (`/v1`, `/qdrant/...`), сначала staging; ~0,4–0,5 с TLS/RTT на вызов снаружи. Ключи: `archive-backend` и отдельный
  `archive-backend-staging` в `AI_TRNS_API_KEYS` (передать вне репозитория).
- Имя прод-коллекции (предложение archive-backend: алиас `archive_chunks`); сейчас `archive_chunks_trial`.

## Результат (2026-12-01)

Сделано в ветке `feature/embeddings`: `ai_trns/embeddings/service.py`, `ai_trns/api/semantic.py`, `tests/test_embeddings.py`
(36 тестов, поддельная модель и поддельные апстримы), `scripts/ai-trns-embeddings.{service,env.example}`, переменные в
`scripts/ai-trns-api.env.example`, `docs/ARCHITECTURE.md`.

**На `stt`:** conda env `embeddings` (клон `mdb-search`, 7,4 ГБ: pip-пакеты скопированы, не связаны), `/home/stt/ai-trns-embeddings`
(`embeddings.env`, chmod 600, ключи `ai-trns-api` и `indexer`), systemd `ai-trns-embeddings` (enabled), порт 8767.
Загрузка модели 2 с (из кэша), ревизия `5617a9f6`, fp16.

**Замер на `stt`** (`bench_embeddings.py`: 2048 кусков из `semantic-trial/docs.jsonl`, медиана 526 токенов, макс. 887;
рядом работает сервис абзацев; клиент на том же хосте, keep-alive, пачки — base64):

| | подпачка 32 | подпачка 16 (+свой токенизатор запросов) |
|---|---|---|
| пачки по 64 | 72 куска/с, 37k токенов/с | 77 кусков/с, 40k токенов/с |
| пачки по 256 | 77 кусков/с, 40k токенов/с | **80 кусков/с, 41k токенов/с** |
| запрос в покое (p50 / p95) | 14 / 15 мс | **14 / 15 мс** |
| запрос во время пачек по 256 (p50 / p95 / макс.) | 390 / 780 / 789 мс | **175 / 217 / 295 мс** |
| пик VRAM сервиса | 3,0 ГБ | **2,15 ГБ** (1,2 ГБ в покое) |

С float в JSON вместо base64 пачки на ~4 % медленнее. Медленнее пробы (98 кусков/с) — куски длиннее (526 против 455 токенов
медианы) и GPU делится с сервисом абзацев. Весь корпус (~1 млн кусков) ≈ 3,5 ч. Первая версия грузила fp32 на GPU и держала
2,9 ГБ в покое — теперь приводится к fp16 на CPU.
