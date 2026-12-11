"""Strict canonical CSV/XLSX intake and original input custody."""
import csv
from hashlib import sha256
from pathlib import Path
import shutil

from .schema import TABLES, VERSION, empty, row


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def preserve(path, custody):
    path = Path(path)
    hashed = digest(path)
    target = Path(custody) / hashed / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(path, target)

    if digest(target) != hashed:
        raise ValueError(f"Custody mismatch: {target}")

    return hashed


def csv_rows(path, *, delimiter=","):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        header = next(reader, [])
        if not header or any(not h for h in header) or len(set(header)) != len(header):
            raise ValueError(f"{path}: missing or duplicate header")

        rows = []
        for values in reader:
            if len(values) != len(header):
                raise ValueError(f"{path}:{reader.line_num}: unexpected column count")

            if any(values):
                rows.append(dict(zip(header, values, strict=True)))

    return header, rows


def write_csv(data, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    (path / "schema_version.txt").write_text(VERSION + "\n")
    for name, columns in TABLES.items():
        with (path / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(data[name])


def read_csv(path, *, custody=None):
    path = Path(path)
    if (path / "schema_version.txt").read_text().strip() != VERSION:
        raise ValueError("Unsupported schema version")

    if custody is not None:
        preserve(path / "schema_version.txt", custody)

    data = empty()
    for name, columns in TABLES.items():
        table = path / f"{name}.csv"
        if not table.exists():
            continue

        if custody is not None:
            preserve(table, custody)

        header, data[name] = csv_rows(table)
        if tuple(header) != columns:
            raise ValueError(f"{table}: unexpected canonical header")

    return data


def sheet_rows(path, sheet):
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=False)
    try:
        if sheet not in book.sheetnames:
            return None

        values = []
        for cells in book[sheet].iter_rows():
            line = []
            for cell in cells:
                if cell.data_type in {"f", "e"}:
                    raise ValueError(f"{sheet}!{cell.coordinate}: Excel formulas and errors are unsupported")

                value = cell.value
                if value is not None and type(value) not in {str, int, float}:
                    raise ValueError(f"{sheet}!{cell.coordinate}: expected text or numeric literal")

                line.append("" if value is None else str(value))

            values.append(line)

        return values

    finally:
        book.close()


def read_xlsx(path, *, custody=None):
    if custody is not None:
        preserve(path, custody)

    meta = sheet_rows(path, "Instructions")
    if not meta or meta[0][:2] != ["schema_version", VERSION]:
        raise ValueError("Unsupported or absent workbook schema version")

    data = empty()
    for name, columns in TABLES.items():
        values = sheet_rows(path, name)
        if values is None:
            continue

        if not values or tuple(values[0]) != columns:
            raise ValueError(f"{name}: unexpected canonical header")

        data[name] = [row(name, **dict(zip(columns, line, strict=True))) for line in values[1:] if any(line)]

    return data
