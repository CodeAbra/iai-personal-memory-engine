use crate::error::{Result, StoreError};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Int(i64),
    Float(f64),
    Text(String),
    Blob(Vec<u8>),
}

pub fn encode_varint(value: i64) -> Vec<u8> {
    let mut v = value as u64;

    let n = if v <= 0x7F {
        1
    } else if v <= 0x3FFF {
        2
    } else if v <= 0x1F_FFFF {
        3
    } else if v <= 0xFFF_FFFF {
        4
    } else if v <= 0x7_FFFF_FFFF {
        5
    } else if v <= 0x3FF_FFFF_FFFF {
        6
    } else if v <= 0x1_FFFF_FFFF_FFFF {
        7
    } else if v <= 0xFF_FFFF_FFFF_FFFF {
        8
    } else {
        9
    };

    let mut buf = vec![0u8; n];
    if n < 9 {
        for i in (0..n).rev() {
            buf[i] = ((v & 0x7F) as u8) | if i < n - 1 { 0x80 } else { 0 };
            v >>= 7;
        }
    } else {
        buf[8] = (v & 0xFF) as u8;
        v >>= 8;
        for i in (0..8).rev() {
            buf[i] = ((v & 0x7F) as u8) | 0x80;
            v >>= 7;
        }
    }
    buf
}

pub fn decode_varint(data: &[u8], offset: usize) -> Result<(i64, usize)> {
    let mut value: u64 = 0;
    for i in 0..9 {
        let byte = *data.get(offset + i).ok_or_else(|| StoreError::Integrity {
            detail: "varint: buffer too short".to_string(),
        })?;
        if i < 8 {
            value = (value << 7) | u64::from(byte & 0x7F);
            if byte & 0x80 == 0 {
                return Ok((value as i64, i + 1));
            }
        } else {
            value = (value << 8) | u64::from(byte);
            return Ok((value as i64, 9));
        }
    }
    Err(StoreError::Integrity {
        detail: "varint: malformed".to_string(),
    })
}

fn serial_type_for(value: &Value) -> i64 {
    match value {
        Value::Null => 0,
        Value::Blob(b) => 13 + 2 * b.len() as i64,
        Value::Float(_) => 7,
        Value::Text(s) => 12 + 2 * s.len() as i64,
        Value::Int(v) => {
            if *v == 0 {
                8
            } else if *v == 1 {
                9
            } else if (-(1i64 << 7)..(1i64 << 7)).contains(v) {
                1
            } else if (-(1i64 << 15)..(1i64 << 15)).contains(v) {
                2
            } else if (-(1i64 << 31)..(1i64 << 31)).contains(v) {
                4
            } else {
                6
            }
        }
    }
}

fn body_for(value: &Value, serial_type: i64) -> Vec<u8> {
    match value {
        Value::Null => Vec::new(),
        Value::Int(v) => match serial_type {
            8 | 9 => Vec::new(),
            1 => (*v as i8).to_be_bytes().to_vec(),
            2 => (*v as i16).to_be_bytes().to_vec(),
            4 => (*v as i32).to_be_bytes().to_vec(),
            _ => v.to_be_bytes().to_vec(),
        },
        Value::Float(f) => f.to_be_bytes().to_vec(),
        Value::Text(s) => s.as_bytes().to_vec(),
        Value::Blob(b) => b.clone(),
    }
}

fn body_size(serial_type: i64) -> Result<usize> {
    let sz = match serial_type {
        0 | 8 | 9 => 0,
        1 => 1,
        2 => 2,
        4 => 4,
        6 | 7 => 8,
        st if st >= 13 && st % 2 == 1 => ((st - 13) / 2) as usize,
        st if st >= 12 && st % 2 == 0 => ((st - 12) / 2) as usize,
        st => {
            return Err(StoreError::Integrity {
                detail: format!("record: unknown serial type {st}"),
            })
        }
    };
    Ok(sz)
}

pub fn encode_record(values: &[Value]) -> Vec<u8> {
    let serial_types: Vec<i64> = values.iter().map(serial_type_for).collect();

    let mut type_bytes = Vec::new();
    for st in &serial_types {
        type_bytes.extend_from_slice(&encode_varint(*st));
    }

    let mut header_size_varint = encode_varint((encode_varint(0).len() + type_bytes.len()) as i64);
    for _ in 0..3 {
        let candidate = (header_size_varint.len() + type_bytes.len()) as i64;
        let next = encode_varint(candidate);
        if next.len() + type_bytes.len() == candidate as usize {
            header_size_varint = next;
            break;
        }
        header_size_varint = next;
    }

    let mut out = Vec::with_capacity(header_size_varint.len() + type_bytes.len());
    out.extend_from_slice(&header_size_varint);
    out.extend_from_slice(&type_bytes);
    for (v, st) in values.iter().zip(&serial_types) {
        out.extend_from_slice(&body_for(v, *st));
    }
    out
}

pub fn decode_record(data: &[u8], offset: usize) -> Result<(Vec<Value>, usize)> {
    let start = offset;
    let (header_size, n) = decode_varint(data, offset)?;
    let mut pos = offset.checked_add(n).ok_or_else(|| StoreError::Integrity {
        detail: "record: header offset overflow".to_string(),
    })?;
    let header_end = checked_header_end(start, header_size, data.len())?;

    let mut serial_types: Vec<i64> = Vec::new();
    while pos < header_end {
        let (st, m) = decode_varint(data, pos)?;
        pos = pos.checked_add(m).ok_or_else(|| StoreError::Integrity {
            detail: "record: header offset overflow".to_string(),
        })?;
        serial_types.push(st);
    }

    let mut body_offset = header_end;
    let mut values: Vec<Value> = Vec::with_capacity(serial_types.len());
    for st in serial_types {
        let sz = body_size(st)?;
        values.push(decode_cell(st, sz, data, body_offset)?);
        body_offset = body_offset
            .checked_add(sz)
            .ok_or_else(|| StoreError::Integrity {
                detail: "record: body offset overflow".to_string(),
            })?;
    }

    Ok((values, body_offset - start))
}

fn checked_header_end(start: usize, header_size: i64, data_len: usize) -> Result<usize> {
    if header_size < 0 {
        return Err(StoreError::Integrity {
            detail: "record: negative header size".to_string(),
        });
    }
    let header_end =
        start
            .checked_add(header_size as usize)
            .ok_or_else(|| StoreError::Integrity {
                detail: "record: header end offset overflow".to_string(),
            })?;
    if header_end > data_len {
        return Err(StoreError::Integrity {
            detail: "record: header runs past buffer".to_string(),
        });
    }
    Ok(header_end)
}

/// A `Null` returned for an unwanted column is a placeholder, never a stored value; the caller
/// must not read unrequested positions.
pub fn decode_record_columns(data: &[u8], offset: usize, wanted: &[bool]) -> Result<Vec<Value>> {
    let start = offset;
    let (header_size, n) = decode_varint(data, offset)?;
    let mut pos = offset.checked_add(n).ok_or_else(|| StoreError::Integrity {
        detail: "record: header offset overflow".to_string(),
    })?;
    let header_end = checked_header_end(start, header_size, data.len())?;

    let mut serial_types: Vec<i64> = Vec::new();
    while pos < header_end {
        let (st, m) = decode_varint(data, pos)?;
        pos = pos.checked_add(m).ok_or_else(|| StoreError::Integrity {
            detail: "record: header offset overflow".to_string(),
        })?;
        serial_types.push(st);
    }

    let mut body_offset = header_end;
    let mut values: Vec<Value> = Vec::with_capacity(serial_types.len());
    for (i, st) in serial_types.into_iter().enumerate() {
        let sz = body_size(st)?;
        if wanted.get(i).copied().unwrap_or(false) {
            values.push(decode_cell(st, sz, data, body_offset)?);
        } else {
            values.push(Value::Null);
        }
        body_offset = body_offset
            .checked_add(sz)
            .ok_or_else(|| StoreError::Integrity {
                detail: "record: body offset overflow".to_string(),
            })?;
    }
    Ok(values)
}

fn decode_cell(st: i64, sz: usize, data: &[u8], body_offset: usize) -> Result<Value> {
    let body_end = |len: usize| -> Result<usize> {
        body_offset
            .checked_add(len)
            .ok_or_else(|| StoreError::Integrity {
                detail: "record: body end offset overflow".to_string(),
            })
    };
    let value = match st {
        0 => Value::Null,
        8 => Value::Int(0),
        9 => Value::Int(1),
        7 => {
            let raw = data
                .get(body_offset..body_end(8)?)
                .ok_or_else(|| StoreError::Integrity {
                    detail: "record: float body past end".to_string(),
                })?;
            Value::Float(f64::from_be_bytes(raw.try_into().unwrap()))
        }
        st if st >= 13 && st % 2 == 1 => {
            let raw =
                data.get(body_offset..body_end(sz)?)
                    .ok_or_else(|| StoreError::Integrity {
                        detail: "record: blob body past end".to_string(),
                    })?;
            Value::Blob(raw.to_vec())
        }
        st if st >= 12 && st % 2 == 0 => {
            let raw =
                data.get(body_offset..body_end(sz)?)
                    .ok_or_else(|| StoreError::Integrity {
                        detail: "record: text body past end".to_string(),
                    })?;
            let s = String::from_utf8(raw.to_vec()).map_err(|_| StoreError::Integrity {
                detail: "record: text column is not valid UTF-8".to_string(),
            })?;
            Value::Text(s)
        }
        _ => {
            let raw =
                data.get(body_offset..body_end(sz)?)
                    .ok_or_else(|| StoreError::Integrity {
                        detail: "record: integer body past end".to_string(),
                    })?;
            let mut acc: i64 = if raw.first().is_some_and(|b| b & 0x80 != 0) {
                -1
            } else {
                0
            };
            for &b in raw {
                acc = (acc << 8) | i64::from(b);
            }
            Value::Int(acc)
        }
    };
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_record_columns_matches_full_decode_for_wanted() {
        let row = vec![
            Value::Int(7),
            Value::Text("id-cafe".to_string()),
            Value::Blob(vec![0xab; 1500]),
            Value::Text("tail".to_string()),
            Value::Int(1),
        ];
        let bytes = encode_record(&row);
        let full = decode_record(&bytes, 0).unwrap().0;

        let wanted = [true, true, false, true, true];
        let proj = decode_record_columns(&bytes, 0, &wanted).unwrap();
        assert_eq!(proj.len(), full.len());
        assert_eq!(proj[0], full[0]);
        assert_eq!(proj[1], full[1]);
        assert_eq!(proj[2], Value::Null, "skipped blob is a Null placeholder");
        assert_eq!(
            proj[3], full[3],
            "a wanted column after a skipped blob still decodes"
        );
        assert_eq!(proj[4], full[4]);

        let want_blob = [false, false, true, false, false];
        let pb = decode_record_columns(&bytes, 0, &want_blob).unwrap();
        assert_eq!(pb[2], full[2]);
    }

    #[test]
    fn decode_record_columns_short_wanted_treats_tail_as_unwanted() {
        let row = vec![Value::Int(1), Value::Text("x".into()), Value::Int(2)];
        let bytes = encode_record(&row);
        let proj = decode_record_columns(&bytes, 0, &[true]).unwrap();
        assert_eq!(proj, vec![Value::Int(1), Value::Null, Value::Null]);
    }

    #[test]
    fn varint_roundtrips_one_to_nine_bytes() {
        let cases: &[(i64, usize)] = &[
            (0, 1),
            (0x7F, 1),
            (0x80, 2),
            (0x3FFF, 2),
            (0x4000, 3),
            (0x1F_FFFF, 3),
            (0x20_0000, 4),
            (0xFFF_FFFF, 4),
            (0x1000_0000, 5),
            (0x7_FFFF_FFFF, 5),
            (0x8_0000_0000, 6),
            (0x3FF_FFFF_FFFF, 6),
            (0x400_0000_0000, 7),
            (0x1_FFFF_FFFF_FFFF, 7),
            (0x2_0000_0000_0000, 8),
            (0xFF_FFFF_FFFF_FFFF, 8),
            (0x100_0000_0000_0000, 9),
            (i64::MAX, 9),
            (-1, 9),
            (i64::MIN, 9),
        ];
        for &(value, want_len) in cases {
            let enc = encode_varint(value);
            assert_eq!(enc.len(), want_len, "len mismatch for {value:#x}");
            let (dec, consumed) = decode_varint(&enc, 0).unwrap();
            assert_eq!(dec, value, "value mismatch for {value:#x}");
            assert_eq!(consumed, want_len, "consumed mismatch for {value:#x}");
        }
    }

    #[test]
    fn record_int_blob_roundtrip() {
        let values = vec![Value::Int(-42), Value::Blob(b"abc\x00def".to_vec())];
        let enc = encode_record(&values);
        let (dec, consumed) = decode_record(&enc, 0).unwrap();
        assert_eq!(dec, values);
        assert_eq!(consumed, enc.len());
    }

    #[test]
    fn record_all_serial_types_roundtrip() {
        let values = vec![
            Value::Null,
            Value::Int(0),
            Value::Int(1),
            Value::Int(-128),
            Value::Int(127),
            Value::Int(-32768),
            Value::Int(2_000_000_000),
            Value::Int(i64::MIN),
            Value::Int(i64::MAX),
            Value::Float(std::f64::consts::PI),
            Value::Float(-0.0),
            Value::Text("hello".to_string()),
            Value::Blob(vec![0, 1, 2, 255]),
        ];
        let enc = encode_record(&values);
        let (dec, consumed) = decode_record(&enc, 0).unwrap();
        assert_eq!(dec, values);
        assert_eq!(consumed, enc.len());
    }

    #[test]
    fn decode_varint_rejects_short_buffer() {
        let truncated = [0x80u8];
        assert!(decode_varint(&truncated, 0).is_err());
    }

    use proptest::prelude::*;

    fn any_value() -> impl Strategy<Value = Value> {
        prop_oneof![
            Just(Value::Null),
            any::<i64>().prop_map(Value::Int),
            any::<f64>()
                .prop_filter("finite", |f| f.is_finite())
                .prop_map(Value::Float),
            "\\PC*".prop_map(Value::Text),
            prop::collection::vec(any::<u8>(), 0..96).prop_map(Value::Blob),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(400))]

        #[test]
        fn projected_decode_agrees_with_full(
            row in prop::collection::vec(any_value(), 0..12),
            mask_seed in prop::collection::vec(any::<bool>(), 0..12),
        ) {
            let bytes = encode_record(&row);
            let full = decode_record(&bytes, 0).unwrap().0;
            let mut wanted: Vec<bool> = mask_seed;
            while wanted.len() < row.len() { wanted.push(false); }
            let proj = decode_record_columns(&bytes, 0, &wanted).unwrap();
            prop_assert_eq!(proj.len(), full.len());
            for i in 0..full.len() {
                if wanted.get(i).copied().unwrap_or(false) {
                    prop_assert_eq!(&proj[i], &full[i]);
                } else {
                    prop_assert_eq!(&proj[i], &Value::Null);
                }
            }
        }
    }
}
