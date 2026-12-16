"""Агент для сравнения: ищет только через grep и чтение файлов."""
import json
import re
import urllib.request
from pathlib import Path

from scoring import REFUSAL, has

MAX_STEPS = 8
MIN_SEARCHES = 3  # раньше сдаваться нельзя: маленькая модель любит ответить «нет данных», не поискав
PROMPT = """Ты отвечаешь на вопросы по документам. Ищи через grep и read, не выдумывай.
Ищи по одному короткому корню слова: «библиотек», а не «кто заведует библиотекой». Не нашёл - возьми другое слово.
Нашёл подходящую строку - прочитай файл вокруг неё.
Если в документах ответа нет, так и скажи. Ответь по-русски, кратко, в конце укажи файлы-источники.

Файлы:
"""
TOOLS = [
    {"type": "function", "function": {
        "name": "grep", "description": "Найти строки по регулярному выражению во всех файлах, без учёта регистра",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "read", "description": "Прочитать 40 строк файла, начиная с указанной",
        "parameters": {"type": "object", "properties": {
            "file": {"type": "string"}, "line": {"type": "integer"}}, "required": ["file"]}}},
]


class Baseline:
    def __init__(self, docs, llm_url, model):
        self.url, self.model = llm_url, model
        self.files = {
            p.relative_to(docs).as_posix(): p.read_text(encoding="utf-8").splitlines()
            for p in sorted(Path(docs).rglob("*")) if p.is_file()
        }

    def grep(self, pattern):
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as error:
            return f"Ошибка в выражении: {error}"
        hits = [f"{name}:{i}: {line.strip()[:200]}" for name, lines in self.files.items()
                for i, line in enumerate(lines, 1) if regex.search(line)]
        more = f"\n... всего строк: {len(hits)}, уточните запрос" if len(hits) > 15 else ""
        return "\n".join(hits[:15]) + more if hits else "Ничего не найдено"

    def read(self, file, line=1):
        if file not in self.files:
            return "Нет такого файла"
        start = max(int(line), 1)
        return "\n".join(self.files[file][start - 1:start + 39])[:3000] or "Файл закончился"

    def call(self, name, arguments):
        try:
            args = json.loads(arguments or "{}")
            return {"grep": self.grep, "read": self.read}[name](**args)
        except (KeyError, TypeError, ValueError) as error:
            return f"Неверный вызов: {error}"

    def ask(self, question):
        messages = [{"role": "system", "content": PROMPT + "\n".join(self.files)},
                    {"role": "user", "content": question}]
        searches = 0
        for step in range(MAX_STEPS + 1):
            body = {"model": self.model, "messages": messages, "temperature": 0, "seed": 1, "max_tokens": 3000}
            if step < MAX_STEPS:
                body["tools"] = TOOLS
            else:
                messages.append({"role": "user", "content": "Больше искать нельзя. Ответь по тому, что нашёл."})
            request = urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=600) as response:
                message = json.load(response)["choices"][0]["message"]
            calls = message.get("tool_calls")
            if not calls:
                refused = not message.get("content") or has(message["content"], REFUSAL)
                if step < MAX_STEPS and searches < MIN_SEARCHES and refused:
                    messages += [{"role": "assistant", "content": message.get("content") or ""},
                                 {"role": "user", "content": "Ты мало искал. Вызови grep с другим коротким словом."}]
                    searches += 1
                    continue
                break
            searches += len(calls)
            messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
            for call in calls:
                result = self.call(call["function"]["name"], call["function"]["arguments"])
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        return re.sub(r"<think>.*?</think>", "", message.get("content") or "", flags=re.S).strip()
