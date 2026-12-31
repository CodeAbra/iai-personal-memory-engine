from __future__ import annotations

import struct


def encode_varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1

    if value <= 0x7F:
        n = 1
    elif value <= 0x3FFF:
        n = 2
    elif value <= 0x1FFFFF:
        n = 3
    elif value <= 0xFFFFFFF:
        n = 4
    elif value <= 0x7FFFFFFFF:
        n = 5
    elif value <= 0x3FFFFFFFFFF:
        n = 6
    elif value <= 0x1FFFFFFFFFFFF:
        n = 7
    elif value <= 0xFFFFFFFFFFFFFF:
        n = 8
    else:
        n = 9

    buf = bytearray(n)
    if n < 9:
        for i in range(n - 1, -1, -1):
            buf[i] = (value & 0x7F) | (0x80 if i < n - 1 else 0)
            value >>= 7
    else:
        buf[8] = value & 0xFF
        value >>= 8
        for i in range(7, -1, -1):
            buf[i] = (value & 0x7F) | 0x80
            value >>= 7
    return bytes(buf)


def decode_varint(
    data: bytes | bytearray | memoryview,
    offset: int,
) -> tuple[int, int]:
    value = 0
    try:
        for i in range(9):
            byte = data[offset + i]
            if i < 8:
                value = (value << 7) | (byte & 0x7F)
                if not (byte & 0x80):
                    return value, i + 1
            else:
                value = (value << 8) | byte
                return value, 9
    except IndexError as exc:
        raise ValueError("varint: impossible state — buffer too short") from exc
    raise ValueError("varint: impossible state")


def _serial_type_for(value: object) -> int:
    if isinstance(value, bool):
        return 1
    if isinstance(value, (bytes, bytearray, memoryview)):
        n = len(value)
        return 13 + 2 * n
    if isinstance(value, float):
        return 7
    if isinstance(value, int):
        if value == 0:
            return 8
        if value == 1:
            return 9
        if -(1 << 7) <= value < (1 << 7):
            return 1
        if -(1 << 15) <= value < (1 << 15):
            return 2
        if -(1 << 31) <= value < (1 << 31):
            return 4
        return 6
    from iai_mcp.lillibrain.sql.types import SqlNull  # noqa: PLC0415
    if value is SqlNull:
        return 0
    if isinstance(value, str):
        n = len(value.encode())
        return 12 + 2 * n
    import datetime  # noqa: PLC0415
    if isinstance(value, datetime.datetime):
        iso = value.isoformat(sep=" ")
        n = len(iso.encode())
        return 12 + 2 * n
    if isinstance(value, datetime.date):
        iso = value.isoformat()
        n = len(iso.encode())
        return 12 + 2 * n
    raise ValueError(f"encode_record: unsupported value type {type(value).__name__!r}")


def _body_for(value: object, serial_type: int) -> bytes:
    if serial_type == 0:
        return b""
    if serial_type in (8, 9):
        return b""
    if serial_type == 7:
        assert isinstance(value, float)
        return struct.pack(">d", value)
    # The string MUST match the sizing site above.
    import datetime  # noqa: PLC0415
    if isinstance(value, datetime.datetime):
        return value.isoformat(sep=" ").encode()
    if isinstance(value, datetime.date):
        return value.isoformat().encode()
    if isinstance(value, str):
        return value.encode()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, bool):
        v = 1 if value else 0
        if serial_type == 1:
            return v.to_bytes(1, "big")
        if serial_type == 2:
            return v.to_bytes(2, "big")
        if serial_type == 4:
            return v.to_bytes(4, "big")
        return v.to_bytes(8, "big")
    assert isinstance(value, int)
    if serial_type == 1:
        return value.to_bytes(1, "big", signed=True)
    if serial_type == 2:
        return value.to_bytes(2, "big", signed=True)
    if serial_type == 4:
        return value.to_bytes(4, "big", signed=True)
    return value.to_bytes(8, "big", signed=True)


def _body_size(serial_type: int) -> int:
    if serial_type == 0:
        return 0
    if serial_type in (8, 9):
        return 0
    if serial_type == 1:
        return 1
    if serial_type == 2:
        return 2
    if serial_type == 4:
        return 4
    if serial_type in (6, 7):
        return 8
    if serial_type >= 13 and serial_type % 2 == 1:
        return (serial_type - 13) // 2
    if serial_type >= 12 and serial_type % 2 == 0:
        return (serial_type - 12) // 2
    raise ValueError(f"decode_record: unknown serial_type {serial_type}")


def encode_record(values: list) -> bytes:
    serial_types = [_serial_type_for(v) for v in values]

    type_bytes = b"".join(encode_varint(st) for st in serial_types)
    for _ in range(3):
        header_size_varint = encode_varint(len(encode_varint(0)) + len(type_bytes))
        candidate_size = len(header_size_varint) + len(type_bytes)
        header_size_varint = encode_varint(candidate_size)
        if len(header_size_varint) + len(type_bytes) == candidate_size:
            break

    header = header_size_varint + type_bytes
    body = b"".join(_body_for(v, st) for v, st in zip(values, serial_types))
    return header + body


def decode_record_views(
    data: bytes | bytearray | memoryview,
    offset: int,
) -> tuple[list, int]:
    start = offset

    header_size, n = decode_varint(data, offset)
    offset += n

    header_end = start + header_size
    serial_types: list[int] = []
    while offset < header_end:
        st, n = decode_varint(data, offset)
        offset += n
        serial_types.append(st)

    body_offset = header_end
    values: list = []
    is_mv = isinstance(data, memoryview)
    for st in serial_types:
        sz = _body_size(st)
        if st == 0:
            from iai_mcp.lillibrain.sql.types import SqlNull  # noqa: PLC0415
            values.append(SqlNull)
        elif st == 8:
            values.append(0)
        elif st == 9:
            values.append(1)
        elif st == 7:
            (fval,) = struct.unpack_from(">d", data, body_offset)
            values.append(fval)
        elif isinstance(st, int) and st >= 13 and st % 2 == 1:
            if is_mv:
                values.append(data[body_offset : body_offset + sz])
            else:
                values.append(bytes(data[body_offset : body_offset + sz]))
        elif isinstance(st, int) and st >= 12 and st % 2 == 0:
            raw = bytes(data[body_offset : body_offset + sz])
            values.append(raw.decode())
        else:
            raw = bytes(data[body_offset : body_offset + sz])
            values.append(int.from_bytes(raw, "big", signed=True))
        body_offset += sz

    total_consumed = body_offset - start
    return values, total_consumed


def decode_record_projected(
    data: bytes | bytearray | memoryview,
    offset: int,
    col_indices: "set[int] | frozenset[int]",
) -> tuple[dict[int, object], int]:
    start = offset

    header_size, n = decode_varint(data, offset)
    offset += n

    header_end = start + header_size
    serial_types: list[int] = []
    while offset < header_end:
        st, n = decode_varint(data, offset)
        offset += n
        serial_types.append(st)

    body_offset = header_end
    values: dict[int, object] = {}
    is_mv = isinstance(data, memoryview)
    for col_idx, st in enumerate(serial_types):
        sz = _body_size(st)
        if col_idx in col_indices:
            if st == 0:
                from iai_mcp.lillibrain.sql.types import SqlNull  # noqa: PLC0415
                values[col_idx] = SqlNull
            elif st == 8:
                values[col_idx] = 0
            elif st == 9:
                values[col_idx] = 1
            elif st == 7:
                (fval,) = struct.unpack_from(">d", data, body_offset)
                values[col_idx] = fval
            elif st >= 13 and st % 2 == 1:
                if is_mv:
                    values[col_idx] = data[body_offset : body_offset + sz]
                else:
                    values[col_idx] = bytes(data[body_offset : body_offset + sz])
            elif st >= 12 and st % 2 == 0:
                raw = bytes(data[body_offset : body_offset + sz])
                values[col_idx] = raw.decode()
            else:
                raw = bytes(data[body_offset : body_offset + sz])
                values[col_idx] = int.from_bytes(raw, "big", signed=True)
        body_offset += sz

    total_consumed = body_offset - start
    return values, total_consumed


def decode_record(
    data: bytes | bytearray | memoryview,
    offset: int,
) -> tuple[list, int]:
    start = offset

    header_size, n = decode_varint(data, offset)
    offset += n

    header_end = start + header_size
    serial_types: list[int] = []
    while offset < header_end:
        st, n = decode_varint(data, offset)
        offset += n
        serial_types.append(st)

    body_offset = header_end
    values: list = []
    for st in serial_types:
        sz = _body_size(st)
        if st == 0:
            from iai_mcp.lillibrain.sql.types import SqlNull  # noqa: PLC0415
            values.append(SqlNull)
            continue
        if st == 8:
            values.append(0)
        elif st == 9:
            values.append(1)
        elif st == 7:
            (fval,) = struct.unpack_from(">d", data, body_offset)
            values.append(fval)
        elif isinstance(st, int) and st >= 13 and st % 2 == 1:
            values.append(bytes(data[body_offset : body_offset + sz]))
        elif isinstance(st, int) and st >= 12 and st % 2 == 0:
            raw = bytes(data[body_offset : body_offset + sz])
            values.append(raw.decode())
        else:
            raw = bytes(data[body_offset : body_offset + sz])
            values.append(int.from_bytes(raw, "big", signed=True))
        body_offset += sz

    total_consumed = body_offset - start
    return values, total_consumed
