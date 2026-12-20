"""Проверка RAG-приложения: качество поиска, верные ответы, время, токены.

python eval/run.py --name hybrid     проверить приложение
python eval/run.py --baseline        проверить агента с grep
"""
import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from baseline import Baseline
from proxy import make_server
from scoring import answer_ok, search_score

ROOT = Path(__file__).resolve().parent.parent


def get_stats(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stats", timeout=5) as response:
        return json.load(response)


def ask_app(url, question):
    request = urllib.request.Request(url, question.encode(), {"Content-Type": "text/plain; charset=utf-8"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read().decode("utf-8")


def read_found(log, offset, question):
    """Фрагменты из новых строк журнала. None, если записи нет."""
    if not log.exists():
        return None
    with log.open("rb") as file:
        file.seek(offset if offset <= log.stat().st_size else 0)
        lines = file.read().decode("utf-8", "replace").splitlines()
    for line in reversed(lines):
        try:
            entry = json.loads(line)
            if entry["question"].strip() == question:
                return entry["found"]
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return None


def percent(values):
    return round(100 * statistics.mean(values)) if values else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", help="название варианта, например hybrid")
    parser.add_argument("--baseline", action="store_true", help="проверить агента с grep вместо приложения")
    parser.add_argument("--only", help="только эти вопросы: Q1,Q5")
    parser.add_argument("--questions", type=Path, default=ROOT / "questions.jsonl")
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    parser.add_argument("--log", type=Path, default=ROOT.parent / "logs" / "queries.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "eval_results")
    parser.add_argument("--url", default="http://localhost:8000/ask")
    parser.add_argument("--ollama", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--port", type=int, default=11500, help="порт счётчика токенов")
    args = parser.parse_args()
    name = args.name or ("grep" if args.baseline else "app")

    questions = [json.loads(line) for line in args.questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.only:
        questions = [q for q in questions if q["id"] in args.only.split(",")]
    if not questions:
        sys.exit("Нет вопросов для проверки")

    try:
        before = get_stats(args.port)
    except OSError:
        server = make_server(args.ollama, args.model, args.port)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        before = get_stats(args.port)
    if before["model"] != args.model:
        sys.exit(f"Счётчик на порту {args.port} запущен с моделью {before['model']}, а нужна {args.model}")

    agent = Baseline(args.docs, f"http://127.0.0.1:{args.port}/v1", args.model) if args.baseline else None
    ask = agent.ask if agent else lambda question: ask_app(args.url, question)

    try:  # прогрев: загрузка модели не должна попасть в замер
        ask("Чем занимается институт?")
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Не отвечает: {error}")
    time.sleep(0.5)
    before = get_stats(args.port)

    rows = []
    for q in questions:
        offset = args.log.stat().st_size if args.log.exists() else 0
        start, error = time.perf_counter(), None
        try:
            answer = ask(q["question"])
        except (OSError, ValueError, KeyError) as problem:
            answer, error = "", str(problem)
        seconds = round(time.perf_counter() - start, 1)
        found = None if agent else read_found(args.log, offset, q["question"])
        search = None if agent else search_score(q, found or [])
        ok = answer_ok(q, answer)
        rows.append({"id": q["id"], "type": q["type"], "ok": ok, "search": search, "seconds": seconds,
                     "question": q["question"], "expected": q["answer"], "answer": answer,
                     "logged": found is not None, "error": error})
        mark = "" if search is None else f"  поиск {search:.0%}"
        print(f"{'+' if ok else '-'} {q['id']:<4}{seconds:>6} с{mark}  {(error or q['question'])[:150].splitlines()[0]}", flush=True)

    time.sleep(0.5)
    after = get_stats(args.port)
    tokens = after["input"] + after["output"] - before["input"] - before["output"]
    summary = {
        "correct": percent([r["ok"] for r in rows]),
        "search": percent([r["search"] for r in rows if r["search"] is not None]),
        "seconds": round(statistics.median(r["seconds"] for r in rows), 1),
        "tokens": round(tokens / len(rows)),
    }
    now = datetime.now()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{now:%Y-%m-%d_%H-%M-%S}_{name}.json"
    result = {"name": name, "date": f"{now:%Y-%m-%d %H:%M}", "model": args.model, "baseline": args.baseline,
              "questions": args.questions.name, "summary": summary, "rows": rows}
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n{name}: верных ответов {summary['correct']}%", end="")
    if summary["search"] is not None:
        print(f", поиск {summary['search']}%", end="")
    print(f", {summary['seconds']} с и {summary['tokens']} токенов на вопрос\nРезультат: {path}")
    if not agent and not all(r["logged"] for r in rows):
        print(f"! Не для всех вопросов есть запись в журнале {args.log}")
    if any(r["answer"].lstrip().startswith("{") for r in rows):
        print("! Ответ похож на JSON, а нужен обычный текст")
    if not tokens:
        print(f"! Токенов 0: приложение должно ходить к модели через LLM_BASE_URL с портом {args.port}")


if __name__ == "__main__":
    main()
