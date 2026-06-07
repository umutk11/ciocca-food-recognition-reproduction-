from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Any

MI_INT8 = 1
MI_UINT8 = 2
MI_INT16 = 3
MI_UINT16 = 4
MI_INT32 = 5
MI_UINT32 = 6
MI_SINGLE = 7
MI_DOUBLE = 9
MI_INT64 = 12
MI_UINT64 = 13
MI_MATRIX = 14
MI_COMPRESSED = 15
MI_UTF8 = 16
MI_UTF16 = 17
MI_UTF32 = 18

MX_CELL = 1
MX_STRUCT = 2
MX_CHAR = 4
MX_DOUBLE = 6
MX_SINGLE = 7
MX_INT8 = 8
MX_UINT8 = 9
MX_INT16 = 10
MX_UINT16 = 11
MX_INT32 = 12
MX_UINT32 = 13
MX_INT64 = 14
MX_UINT64 = 15

VALID_TYPES = {
    MI_INT8,
    MI_UINT8,
    MI_INT16,
    MI_UINT16,
    MI_INT32,
    MI_UINT32,
    MI_SINGLE,
    MI_DOUBLE,
    MI_INT64,
    MI_UINT64,
    MI_MATRIX,
    MI_COMPRESSED,
    MI_UTF8,
    MI_UTF16,
    MI_UTF32,
}

NUMERIC_FORMATS = {
    MI_INT8: "b",
    MI_UINT8: "B",
    MI_INT16: "h",
    MI_UINT16: "H",
    MI_INT32: "i",
    MI_UINT32: "I",
    MI_SINGLE: "f",
    MI_DOUBLE: "d",
    MI_INT64: "q",
    MI_UINT64: "Q",
}


def _pad8(size: int) -> int:
    return (8 - size % 8) % 8


def _read_tag(buf: bytes, offset: int) -> tuple[int, int, int, bool, bytes | None, int]:
    raw_type, raw_size = struct.unpack("<II", buf[offset : offset + 8])
    small_type = raw_type & 0xFFFF
    small_size = raw_type >> 16
    if small_type in VALID_TYPES and 0 < small_size <= 4:
        return small_type, small_size, offset + 4, True, buf[offset + 4 : offset + 4 + small_size], offset + 8
    data_offset = offset + 8
    return raw_type, raw_size, data_offset, False, None, data_offset + raw_size + _pad8(raw_size)


def _decode_numbers(data_type: int, data: bytes) -> tuple[int | float, ...]:
    fmt = NUMERIC_FORMATS.get(data_type)
    if fmt is None:
        return ()
    item_size = struct.calcsize("<" + fmt)
    count = len(data) // item_size
    return struct.unpack("<" + fmt * count, data[: count * item_size])


def _matrix_header(buf: bytes, offset: int) -> tuple[int, tuple[int, ...], int, int, int]:
    data_type, size, data_offset, _, _, _ = _read_tag(buf, offset)
    if data_type != MI_MATRIX:
        raise ValueError(f"Expected miMATRIX at offset {offset}, found type {data_type}.")
    pos = data_offset
    parts: list[tuple[int, bytes]] = []
    for _ in range(3):
        item_type, item_size, item_offset, is_small, small_data, next_pos = _read_tag(buf, pos)
        parts.append((item_type, small_data if is_small else buf[item_offset : item_offset + item_size]))
        pos = next_pos
    flags = _decode_numbers(parts[0][0], parts[0][1])
    dims = tuple(int(x) for x in _decode_numbers(parts[1][0], parts[1][1]))
    return int(flags[0]) & 0xFF, dims, pos, data_offset + size, offset + 8 + size + _pad8(size)


def parse_matrix(buf: bytes, offset: int = 0) -> tuple[Any, int]:
    mx_class, dims, pos, end, next_offset = _matrix_header(buf, offset)
    if mx_class == MX_CELL:
        values = []
        while pos < end:
            item_type, *_rest, next_pos = _read_tag(buf, pos)
            if item_type != MI_MATRIX:
                break
            value, _ = parse_matrix(buf, pos)
            values.append(value)
            pos = next_pos
        return {"type": "cell", "dims": dims, "values": values}, next_offset
    if mx_class == MX_STRUCT:
        item_type, item_size, item_offset, is_small, small_data, pos = _read_tag(buf, pos)
        field_len = int(_decode_numbers(item_type, small_data if is_small else buf[item_offset : item_offset + item_size])[0])
        _, item_size, item_offset, is_small, small_data, pos = _read_tag(buf, pos)
        raw_names = small_data if is_small else buf[item_offset : item_offset + item_size]
        names = [
            raw_names[i : i + field_len].split(b"\0")[0].decode("utf-8", "ignore")
            for i in range(0, len(raw_names), field_len)
        ]
        fields = {}
        for name in names:
            if pos >= end:
                break
            fields[name], _ = parse_matrix(buf, pos)
            *_, pos = _read_tag(buf, pos)
        return {"type": "struct", "dims": dims, "fields": fields}, next_offset
    if mx_class == MX_CHAR:
        if pos >= end:
            return "", next_offset
        item_type, item_size, item_offset, is_small, small_data, _ = _read_tag(buf, pos)
        data = small_data if is_small else buf[item_offset : item_offset + item_size]
        encoding = {MI_UTF16: "utf-16le", MI_UTF32: "utf-32le"}.get(item_type, "utf-8")
        return data.decode(encoding, "ignore").rstrip("\x00"), next_offset
    if mx_class in {MX_DOUBLE, MX_SINGLE, MX_INT8, MX_UINT8, MX_INT16, MX_UINT16, MX_INT32, MX_UINT32, MX_INT64, MX_UINT64}:
        if pos >= end:
            return [], next_offset
        item_type, item_size, item_offset, is_small, small_data, _ = _read_tag(buf, pos)
        data = small_data if is_small else buf[item_offset : item_offset + item_size]
        return list(_decode_numbers(item_type, data)), next_offset
    return {"type": f"mx_{mx_class}", "dims": dims}, next_offset


def parse_first_variable(path: str | Path) -> Any:
    data = Path(path).read_bytes()
    data_type, size, data_offset, *_ = _read_tag(data, 128)
    payload = zlib.decompress(data[data_offset : data_offset + size]) if data_type == MI_COMPRESSED else data[128:]
    value, _ = parse_matrix(payload, 0)
    return value


def collect_strings(value: Any) -> list[str]:
    strings: list[str] = []

    def walk(item: Any) -> None:
        if isinstance(item, str):
            strings.append(item)
        elif isinstance(item, list):
            for child in item:
                walk(child)
        elif isinstance(item, dict):
            if "values" in item:
                walk(item["values"])
            elif "fields" in item:
                walk(item["fields"])

    walk(value)
    return strings


def load_annotations_map(path: str | Path) -> tuple[list[str], list[dict[str, Any]]]:
    data = Path(path).read_bytes()
    first_type, first_size, *_ = _read_tag(data, 128)
    if first_type != MI_COMPRESSED:
        raise ValueError("Expected annotations.mat to start with a compressed MCOS wrapper.")
    second_offset = 128 + 8 + first_size
    second_type, second_size, second_data_offset, *_ = _read_tag(data, second_offset)
    if second_type != MI_COMPRESSED:
        raise ValueError("Expected annotations.mat to contain a second compressed MCOS payload.")
    decoded = zlib.decompress(data[second_data_offset : second_data_offset + second_size])
    payload = decoded[56:]
    map_struct, _ = parse_matrix(payload, 448)
    return map_struct["fields"]["keys"]["values"], map_struct["fields"]["values"]["values"]

