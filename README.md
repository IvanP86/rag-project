# Simple RAG

Приложение отвечает на вопросы по документам из `rag/docs/`: векторный поиск
в ChromaDB с cosine-метрикой, затем генерация ответа через OpenAI-совместимый
API Ollama. BM25 и реранкер не используются. Каждый запрос независим.

## Ollama и модели

1. Установите Ollama и запустите сервер с нужным контекстом и доступом из Docker.
   В Linux:

   ```sh
   OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_HOST=0.0.0.0 ollama serve
   ```

   В Windows/macOS задайте `OLLAMA_CONTEXT_LENGTH=16384` и
   `OLLAMA_HOST=0.0.0.0` в окружении Ollama перед запуском. Docker Compose
   обращается к хосту по адресу `host.docker.internal`.
2. Загрузите LLM, имя которой будет указано в `LLM_MODEL`:

   ```sh
   ollama pull <LLM_MODEL>
   ```

3. Импортируйте embedding-модель Giga-Embeddings. Скачайте GGUF-файл
   [`giga-embeddings-0826-480m-q8_0.gguf`](https://huggingface.co/ai-babai/giga-embeddings-0826-480m-gguf/blob/main/giga-embeddings-0826-480m-q8_0.gguf)
   из репозитория модели и
   положите его рядом с `Modelfile`. Если используемого `Modelfile` ещё нет,
   создайте его с содержимым:

   ```text
   FROM ./giga-embeddings-0826-480m-q8_0.gguf
   ```

   Скачать файл можно командой:

   ```sh
   curl -L "https://huggingface.co/ai-babai/giga-embeddings-0826-480m-gguf/resolve/main/giga-embeddings-0826-480m-q8_0.gguf" \
     -o giga-embeddings-0826-480m-q8_0.gguf
   ```

   Затем укажите имя импорта в `EMBED_MODEL` и выполните:

   ```sh
   ollama create <EMBED_MODEL> -f Modelfile
   ```

   `ollama pull` для embedding-модели не требуется: она создаётся из локального
   GGUF-файла.
4. Скопируйте `.env.example` в `.env` и проверьте `LLM_BASE_URL`, `LLM_MODEL` и
   `EMBED_MODEL`. Задайте реальные имена моделей из `ollama list`. Не заменяйте
   уже настроенный `.env` при обновлении проекта.

## Запуск

Из корня проекта выполните:

```sh
docker compose up --build
```

При старте приложение индексирует поддерживаемые файлы в `rag/docs/`
(`.md`, `.txt`, `.csv`, `.json`, `.yaml`, `.yml`) и сохраняет векторный индекс
в `chroma/`. Изменённые и новые документы переиндексируются при следующем
перезапуске приложения; удалённые документы удаляются из индекса. Журнал
запросов доступен на хосте в `logs/queries.jsonl`, история промптов и ответов —
в `HISTORY.md`.

Изменения документов видны после перезапуска:

```sh
docker compose restart app
```

## Запросы

Откройте веб-страницу [http://localhost:8000](http://localhost:8000), введите
вопрос и нажмите «Получить ответ». Та же страница отправляет `text/plain` запрос
к `POST /ask` и показывает текстовый ответ.

Тело запроса и ответ — `text/plain`:

```sh
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: text/plain; charset=utf-8" \
  --data-binary "Кто заведует архивом и библиотекой?"
```

```sh
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: text/plain; charset=utf-8" \
  --data-binary "Какие значения постоянных актуальны в редакции 2022 года?"
```

Вопросы длиннее лимита одного поискового запроса делятся на токенизированные
части; поиск и ответ выполняются для каждой части, а найденные чанки
объединяются. Это сохраняет смысл длинного запроса без передачи модели текста
длиннее её контекста. Генерация каждого ответа ограничена `MAX_TOKENS`.

Все параметры поиска задаются окружением (значения по умолчанию приведены в
`docker-compose.yml` и `.env.example`). Размер чанка по умолчанию — 384 токена,
overlap — 64 токена (около 16.7%), число результатов — 5.
