"""Local screenshot crop collector. Run with the lab's Python and Pillow."""

import argparse
import base64
import binascii
import csv
import hashlib
import io
import json
import os
import sqlite3
import tempfile
import uuid
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

CLASSES = ("square", "other")
LEGACY_CLASS = {letter: ("square" if letter == "O" else "other") for letter in "IJLOSTZ"}
FIELDS = ("filename", "label", "session", "source")
MAX_FILE = 16 * 1024 * 1024
MAX_BODY = 4 * ((MAX_FILE + 2) // 3) + 8192
HTML = Path(__file__).with_name("collector.html")


def pixel_hash(image):
    digest = hashlib.sha256(f"{image.width}x{image.height}:RGB:".encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def decode_sample(payload):
    if not isinstance(payload, dict) or payload.get("label") not in CLASSES:
        raise ValueError("Выберите класс фигуры.")
    fields = [payload.get(key) for key in ("session", "source")]
    if any(not isinstance(s, str) or not 1 <= len(s.strip()) <= 200 or not s.isprintable() for s in fields):
        raise ValueError("Укажите игру и сессию, до 200 печатных символов в каждом поле.")
    box = payload.get("box")
    if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
        raise ValueError("Выделите прямоугольник вокруг активной фигуры.")
    try:
        data = base64.b64decode(payload["image"], validate=True)
        if len(data) > MAX_FILE:
            raise ValueError("Файл больше 16 МиБ.")
        with Image.open(io.BytesIO(data)) as original:
            if original.format not in ("PNG", "JPEG") or getattr(original, "n_frames", 1) != 1:
                raise ValueError("Нужен один неподвижный кадр в PNG или JPEG.")
            if original.width * original.height > 20_000_000:
                raise ValueError("Кадр больше 20 мегапикселей.")
            oriented = ImageOps.exif_transpose(original)
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                layer = oriented.convert("RGBA")
                pixels = Image.new("RGB", layer.size, "white")
                pixels.paste(layer, mask=layer.getchannel("A"))
            else:
                pixels = oriented.convert("RGB")
    except (KeyError, TypeError, binascii.Error, OSError, UnidentifiedImageError,
            Image.DecompressionBombError) as exc:
        raise ValueError("Не удалось прочитать кадр. Выберите PNG или JPEG.") from exc
    left, top, right, bottom = box
    if not (0 <= left < right <= pixels.width and 0 <= top < bottom <= pixels.height):
        raise ValueError("Выделение вышло за границы кадра.")
    if min(right - left, bottom - top) < 4:
        raise ValueError("Слишком маленькое выделение.")
    crop = pixels.crop(box)
    if all(lo == hi for lo, hi in crop.getextrema()):
        raise ValueError("Выделена однотонная область. Проверьте положение фигуры.")
    # Re-encode pixels without copying source metadata such as EXIF.
    clean = Image.frombytes("RGB", crop.size, crop.tobytes())
    output = io.BytesIO()
    clean.save(output, "PNG")
    return (payload["label"], *(s.strip() for s in fields), pixel_hash(pixels),
            pixel_hash(clean), json.dumps(box), output.getvalue())


class Collection:
    """The sibling journal stores crops and hashes. A pending export can be replayed."""

    def __init__(self, folder):
        self.root = Path(folder).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root.parent / f".{self.root.name}.collector.sqlite3"
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS samples (
                id INTEGER PRIMARY KEY, filename TEXT NOT NULL UNIQUE,
                label TEXT NOT NULL, session TEXT NOT NULL, source TEXT NOT NULL,
                frame_hash TEXT NOT NULL UNIQUE, crop_hash TEXT NOT NULL UNIQUE,
                box TEXT NOT NULL, png BLOB NOT NULL)""")
        self.export()

    def save(self, payload):
        sample = decode_sample(payload)
        with closing(sqlite3.connect(self.db, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._export(db)
            if db.execute("SELECT 1 FROM samples WHERE frame_hash=?", (sample[3],)).fetchone():
                raise ValueError("Этот скриншот уже использован. Сделайте кадр нового появления фигуры.")
            if db.execute("SELECT 1 FROM samples WHERE crop_hash=?", (sample[4],)).fetchone():
                raise ValueError("Идентичный фрагмент уже сохранён. Нужен другой пример.")
            filename = f"frame_{uuid.uuid4().hex[:16]}.png"
            db.execute("""INSERT INTO samples
                (filename,label,session,source,frame_hash,crop_hash,box,png) VALUES (?,?,?,?,?,?,?,?)""",
                       (filename, *sample))
        self.export()
        return filename

    def export(self):
        with closing(sqlite3.connect(self.db, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._export(db)

    def _export(self, db):
        entries = db.execute("SELECT filename,label,session,source FROM samples ORDER BY id").fetchall()
        names = {e[0] for e in entries}
        manifest = self.root / "labels.csv"
        extra = {p.name for p in self.root.iterdir()} - names - {"labels.csv", ".DS_Store"}
        if extra or manifest.is_symlink():
            raise ValueError("В папке есть посторонние файлы. Укажите отдельную пустую папку через --output.")
        if manifest.exists():
            with manifest.open(encoding="utf-8-sig", newline="") as f:
                try:
                    previous = list(csv.reader(f, strict=True))
                except csv.Error as exc:
                    raise ValueError("Не удалось прочитать существующую разметку.") from exc
            expected = [list(FIELDS)] + [list(e) for e in entries]
            if previous != expected[:len(previous)]:
                raise ValueError("labels.csv изменён вручную. Сверьте его с резервной копией перед продолжением.")
        else:
            previous = []
        for name, data in db.execute("SELECT filename,png FROM samples ORDER BY id"):
            target = self.root / name
            if target.is_symlink() or (target.exists() and target.read_bytes() != data):
                raise ValueError(f"Файл {name} изменён. Исходный фрагмент сохранён в журнале.")
            if not target.exists():
                # Link a fully written sibling temporary file without replacing an existing crop.
                with tempfile.NamedTemporaryFile(dir=self.root.parent) as tmp:
                    tmp.write(data)
                    tmp.flush()
                    os.link(tmp.name, target)
        if len(previous) != len(entries) + 1:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="",
                                             dir=self.root.parent, delete=False) as tmp:
                writer = csv.writer(tmp)
                writer.writerow(FIELDS)
                writer.writerows(entries)
            os.replace(tmp.name, manifest)

    def status(self):
        with closing(sqlite3.connect(self.db)) as db:
            counts = dict.fromkeys(CLASSES, 0)
            for label, count in db.execute("SELECT label,COUNT(*) FROM samples GROUP BY label"):
                # Existing CSV rows keep the original seven-class annotation.
                counts[LEGACY_CLASS.get(label, label)] += count
        total = sum(counts.values())
        return {"counts": counts, "total": total, "ready": total >= 50 and all(counts.values())}


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, mime="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def local_request(self):
        port = self.server.server_port
        local_hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        return (self.headers.get("Host") in local_hosts and
                self.headers.get("Origin") in (None, *(f"http://{h}" for h in local_hosts)))

    def do_GET(self):
        if not self.local_request():
            return self.reply(403, {"error": "Откройте страницу на локальном адресе."})
        if self.path == "/":
            return self.reply(200, HTML.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/status":
            return self.reply(200, self.server.collection.status())
        return self.reply(404, {})

    def do_POST(self):
        if not self.local_request():
            return self.reply(403, {"error": "Откройте страницу на локальном адресе."})
        if self.path != "/api/samples":
            return self.reply(404, {})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "Ожидается JSON."})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY:
                return self.reply(413, {"error": "Максимальный размер исходного файла — 16 МиБ."})
            payload = json.loads(self.rfile.read(length))
            name = self.server.collection.save(payload)
            self.reply(201, {"filename": name, **self.server.collection.status()})
        except (ValueError, RecursionError) as exc:
            self.reply(400, {"error": str(exc)})
        except (OSError, sqlite3.Error):
            self.reply(500, {"error": "Не удалось записать файлы. Проверьте свободное место и папку сбора."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "own_test")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        collection = Collection(args.output)
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.collection = collection
            print(f"Сборщик: http://127.0.0.1:{server.server_port}/\nФрагменты: {collection.root}", flush=True)
            server.serve_forever()
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
