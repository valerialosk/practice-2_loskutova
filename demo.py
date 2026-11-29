"""Загрузка учебных Markdown-документов и поиск фрагментов в Qdrant."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


QDRANT_URL = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
COLLECTION = "/collections/practice2_docs"
DOCS = Path(__file__).resolve().parent / "docs"
VECTOR_SIZE = 2048

CHECKS = (
    ("Когда подать заявку на отпуск?", "otpusk.md", "Подача заявки"),
    ("Где бронировать билеты на поезд?", "komandirovki.md", "Бронирование билетов"),
)


def api(method, path, data=None):
    body = None if data is None else json.dumps(data).encode("utf-8")
    request = Request(
        QDRANT_URL + path,
        data=body,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def vectorize(text):
    # Тройки букв позволяют сопоставлять часть слов в разных формах.
    vector = [0.0] * VECTOR_SIZE
    for word in re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё", "е")):
        padded = f"^{word}$"
        for index in range(len(padded) - 2):
            trigram = padded[index:index + 3].encode("utf-8")
            bucket = int.from_bytes(hashlib.blake2s(trigram, digest_size=4).digest(), "big")
            vector[bucket % VECTOR_SIZE] += 1
    return vector


def read_documents():
    for source in sorted(DOCS.glob("*.md")):
        title, *sections = re.split(r"(?m)^## ", source.read_text(encoding="utf-8"))
        for section in sections:
            heading, _, text = section.strip().partition("\n")
            if text.strip():
                yield {
                    "source": source.name,
                    "title": title.strip().removeprefix("# "),
                    "section": heading.strip(),
                    "text": text.strip(),
                }


def load_documents():
    points = [
        {
            "id": point_id,
            "vector": vectorize(f"{record['section']} {record['text']}"),
            "payload": record,
        }
        for point_id, record in enumerate(read_documents(), start=1)
    ]
    if not points:
        raise ValueError("В папке docs нет документов с разделами ##.")

    if not api("GET", f"{COLLECTION}/exists")["result"]["exists"]:
        api("PUT", COLLECTION, {"vectors": {"size": VECTOR_SIZE, "distance": "Cosine"}})
    api("PUT", f"{COLLECTION}/points?wait=true", {"points": points})
    print(f"Документов: {len({point['payload']['source'] for point in points})}. "
          f"Фрагментов загружено: {len(points)}.")


def search(question, limit=2):
    vector = vectorize(question)
    if not any(vector):
        raise ValueError("Введи вопрос с буквами или цифрами.")
    result = api("POST", f"{COLLECTION}/points/query", {
        "query": vector,
        "limit": limit,
        "with_payload": True,
    })
    return result["result"]["points"]


def check():
    passed = 0
    for question, expected_file, expected_section in CHECKS:
        hits = search(question, limit=1)
        first = hits[0]["payload"] if hits else {}
        actual = (first.get("source"), first.get("section"))
        success = actual == (expected_file, expected_section)
        passed += success
        print(f"{'OK' if success else 'FAIL'}  {question} → {actual[0]} / {actual[1]}")
    print(f"Попаданий на первом месте (Hit@1): {passed}/{len(CHECKS)}.")
    return 0 if passed == len(CHECKS) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("load", help="загрузить документы из папки docs")
    commands.add_parser("check", help="проверить два контрольных вопроса")
    query = commands.add_parser("search", help="найти фрагменты по своему вопросу")
    query.add_argument("question")
    args = parser.parse_args()

    try:
        if args.command == "load":
            load_documents()
        elif args.command == "check":
            return check()
        else:
            hits = search(args.question)
            if not hits:
                print("Коллекция пуста. Сначала выполни python3 demo.py load.")
            for hit in hits:
                record = hit["payload"]
                print(f"{hit['score']:.3f}  {record['source']} → {record['section']}")
                print(f"       {record['text']}")
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        parser.exit(1, f"Qdrant вернул HTTP {error.code}: {detail}\n")
    except URLError as error:
        parser.exit(1, f"Qdrant недоступен по адресу {QDRANT_URL}: {error.reason}\n")
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
