"""Explicit tabular mappings. Raw exports are retained verbatim in custody."""
import json
from pathlib import Path
import re

from .io import csv_rows, preserve, sheet_rows
from .schema import row

MAPPED_CHANNELS = {"size_scalar": {"D43", "D32", "DV10", "DV50", "DV90", "GSD", "span"},
                   "icp": {"Ni", "Mn", "Co"}, "ammonia": {"ammonia_N"},
                   "size_bins": {"PSD"}}


def mapped_import(path, *, kind, columns, constants, custody, sheet=None, delimiter=",", decimal="."):
    """Return one source and linked measurement/bin rows. Map source event IDs explicitly."""
    path = Path(path)
    if kind not in MAPPED_CHANNELS or decimal not in {".", ","}:
        raise ValueError("Unknown mapping kind or decimal separator")

    hashed = preserve(path, custody)
    src = row("sources", id="sha256:" + hashed, file=path.name, sha256=hashed,
              description=f"Explicit {kind} tabular mapping")
    if sheet is None:
        header, records = csv_rows(path, delimiter=delimiter)
        # Re-read with physical line numbers for sources with blank and multiline records.
        import csv
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.reader(stream, delimiter=delimiter, strict=True)
            next(reader)
            locations = [f"CSV record ending line {reader.line_num}" for values in reader if any(values)]

    else:
        if decimal != ".":
            raise ValueError("Workbook numeric cells use decimal point in exchange")

        matrix = sheet_rows(path, sheet)
        if not matrix:
            raise ValueError("Declared worksheet is missing or empty")

        header, *lines = matrix
        if not all(header) or len(set(header)) != len(header):
            raise ValueError("Missing or duplicate worksheet header")

        records = [dict(zip(header, values, strict=True)) for values in lines if any(values)]
        locations = [f"{sheet}!row {i}" for i, values in enumerate(lines, 2) if any(values)]

    overlap = set(columns) & set(constants)
    if overlap or set(columns.values()) - set(header):
        raise ValueError("Ambiguous mapping or missing source column")

    measurements, bins, psd_metadata = [], [], {}
    for raw, location in zip(records, locations, strict=True):
        vals = constants | {target: raw[col] for target, col in columns.items()}
        for name in {"value", "left", "right", "loq", "uncertainty", "temperature_K"} & vals.keys():
            token = str(vals[name])
            if token:
                sep = re.escape(decimal)
                if not re.fullmatch(rf"[+-]?(?:[0-9]+(?:{sep}[0-9]*)?|{sep}[0-9]+)(?:[eE][+-]?[0-9]+)?", token):
                    raise ValueError(f"{location}: malformed mapped numeric cell {name}")

                vals[name] = token.replace(decimal, ".")

        if str(vals.get("channel")) not in MAPPED_CHANNELS[kind]:
            raise ValueError(f"{location}: unsupported mapped channel")

        if not all(vals.get(k) for k in ("id", "event_id", "unit", "basis", "censor", "repeat_type")):
            raise ValueError(f"{location}: declare ID, event, unit, basis, censor and repeat type")

        lineage = dict(source_id=src["id"], locator=location, role="measurement")
        if kind == "size_bins":
            try:
                bin_columns = {c: vals.pop(c) for c in ("left", "right", "value", "bin_id")}

            except KeyError as exc:
                raise ValueError(f"{location}: missing PSD bin mapping {exc}") from exc

            mid = vals["id"]
            bins.append(row("psd", id=bin_columns.pop("bin_id"), measurement_id=mid, **bin_columns, **lineage))
            if mid in psd_metadata:
                if psd_metadata[mid] != vals:
                    raise ValueError(f"{location}: inconsistent PSD group metadata")

                continue

            psd_metadata[mid] = vals.copy()

        measurements.append(row("measurements", **vals, **lineage,
                                raw=json.dumps(raw, ensure_ascii=False, sort_keys=True)))

    seen = set()
    for r in measurements + bins:
        if r["id"] in seen:
            raise ValueError(f"{r['locator']}: duplicate mapped ID {r['id']}")

        seen.add(r["id"])

    return src, measurements, bins
