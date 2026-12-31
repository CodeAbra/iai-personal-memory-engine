use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use lillibrain::Value;

#[derive(Debug, Default)]
pub struct RowSchema {
    names: Vec<String>,
    index: HashMap<String, usize>,
}

impl RowSchema {
    pub fn new(names: impl IntoIterator<Item = String>) -> Self {
        let mut schema = RowSchema {
            names: Vec::new(),
            index: HashMap::new(),
        };
        for name in names {
            if !schema.index.contains_key(&name) {
                schema.index.insert(name.clone(), schema.names.len());
                schema.names.push(name);
            }
        }
        schema
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}

fn empty_schema() -> Arc<RowSchema> {
    static EMPTY: OnceLock<Arc<RowSchema>> = OnceLock::new();
    EMPTY.get_or_init(|| Arc::new(RowSchema::default())).clone()
}

#[derive(Debug, Clone)]
pub struct Row {
    schema: Arc<RowSchema>,
    values: Vec<Value>,
    extras: Vec<(String, Value)>,
}

impl Row {
    pub fn new() -> Self {
        Row {
            schema: empty_schema(),
            values: Vec::new(),
            extras: Vec::new(),
        }
    }

    pub fn from_schema(schema: Arc<RowSchema>, values: Vec<Value>) -> Self {
        Row {
            schema,
            values,
            extras: Vec::new(),
        }
    }

    pub fn from_pairs(pairs: Vec<(String, Value)>) -> Self {
        let mut names: Vec<String> = Vec::with_capacity(pairs.len());
        let mut values: Vec<Value> = Vec::with_capacity(pairs.len());
        let mut index: HashMap<String, usize> = HashMap::with_capacity(pairs.len());
        for (name, value) in pairs {
            match index.get(&name) {
                Some(&i) => values[i] = value,
                None => {
                    index.insert(name.clone(), names.len());
                    names.push(name);
                    values.push(value);
                }
            }
        }
        Row {
            schema: Arc::new(RowSchema { names, index }),
            values,
            extras: Vec::new(),
        }
    }

    pub fn set(&mut self, name: impl Into<String>, value: Value) {
        let name = name.into();
        if let Some(&i) = self.schema.index.get(&name) {
            self.values[i] = value;
        } else if let Some(slot) = self.extras.iter_mut().find(|(n, _)| *n == name) {
            slot.1 = value;
        } else {
            self.extras.push((name, value));
        }
    }

    pub fn get(&self, name: &str) -> Option<&Value> {
        if let Some(&i) = self.schema.index.get(name) {
            Some(&self.values[i])
        } else {
            self.extras.iter().find(|(n, _)| n == name).map(|(_, v)| v)
        }
    }

    pub fn get_or_null(&self, name: &str) -> Value {
        self.get(name).cloned().unwrap_or(Value::Null)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.schema.index.contains_key(name) || self.extras.iter().any(|(n, _)| n == name)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum EvalVal {
    Val(Value),
    Bool(Option<bool>),
}

impl EvalVal {
    fn into_value(self) -> Value {
        match self {
            EvalVal::Val(v) => v,
            EvalVal::Bool(Some(true)) => Value::Int(1),
            EvalVal::Bool(Some(false)) => Value::Int(0),
            EvalVal::Bool(None) => Value::Null,
        }
    }

    fn truth(&self) -> Option<bool> {
        match self {
            EvalVal::Bool(b) => *b,
            EvalVal::Val(Value::Null) => None,
            EvalVal::Val(v) => Some(value_is_truthy(v)),
        }
    }
}

fn value_is_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Int(i) => *i != 0,
        Value::Float(f) => *f != 0.0,
        Value::Text(s) => !s.is_empty(),
        Value::Blob(b) => !b.is_empty(),
    }
}

fn coerce_for_compare(a: Value, b: Value) -> (Value, Value) {
    match (&a, &b) {
        (Value::Int(_), Value::Text(s)) => match s.parse::<i64>() {
            Ok(i) => (a, Value::Int(i)),
            Err(_) => (a, b),
        },
        (Value::Text(s), Value::Int(_)) => match s.parse::<i64>() {
            Ok(i) => (Value::Int(i), b),
            Err(_) => (a, b),
        },
        (Value::Float(_), Value::Text(s)) => match s.parse::<f64>() {
            Ok(f) => (a, Value::Float(f)),
            Err(_) => (a, b),
        },
        (Value::Text(s), Value::Float(_)) => match s.parse::<f64>() {
            Ok(f) => (Value::Float(f), b),
            Err(_) => (a, b),
        },
        _ => (a, b),
    }
}

fn order_compare(a: &Value, b: &Value) -> std::cmp::Ordering {
    let (ra, ka) = order_key(a);
    let (rb, kb) = order_key(b);
    match ra.cmp(&rb) {
        std::cmp::Ordering::Equal => ka.cmp(&kb),
        other => other,
    }
}

pub fn sql_compare(op: &str, a: Value, b: Value) -> Option<bool> {
    if matches!(a, Value::Null) || matches!(b, Value::Null) {
        return None;
    }
    let (a, b) = coerce_for_compare(a, b);
    let ord = order_compare(&a, &b);
    let result = match op {
        "=" | "==" => ord == std::cmp::Ordering::Equal,
        "!=" | "<>" => ord != std::cmp::Ordering::Equal,
        "<" => ord == std::cmp::Ordering::Less,
        "<=" => ord != std::cmp::Ordering::Greater,
        ">" => ord == std::cmp::Ordering::Greater,
        ">=" => ord != std::cmp::Ordering::Less,
        _ => return None,
    };
    Some(result)
}

pub fn sql_and(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    if a == Some(false) || b == Some(false) {
        return Some(false);
    }
    if a.is_none() || b.is_none() {
        return None;
    }
    Some(true)
}

pub fn sql_or(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    if a == Some(true) || b == Some(true) {
        return Some(true);
    }
    if a.is_none() || b.is_none() {
        return None;
    }
    Some(false)
}

pub fn sql_not(a: Option<bool>) -> Option<bool> {
    a.map(|x| !x)
}

pub fn like_match(value: &Value, pattern: &Value) -> Option<bool> {
    if matches!(value, Value::Null) || matches!(pattern, Value::Null) {
        return None;
    }
    let pat = match pattern {
        Value::Text(s) => s.clone(),
        _ => return Some(false),
    };
    let text = value_to_text(value);
    Some(like_ci(text.as_bytes(), pat.as_bytes()))
}

fn value_to_text(v: &Value) -> String {
    match v {
        Value::Text(s) => s.clone(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) => crate::catalog::render_float_text(*f),
        Value::Blob(b) => String::from_utf8_lossy(b).into_owned(),
        Value::Null => String::new(),
    }
}

fn like_ci(text: &[u8], pat: &[u8]) -> bool {
    let mut ti = 0usize;
    let mut pi = 0usize;
    let mut star_pat: Option<usize> = None;
    let mut star_text = 0usize;
    while ti < text.len() {
        if pi < pat.len() && pat[pi] == b'%' {
            star_pat = Some(pi);
            star_text = ti;
            pi += 1;
        } else if pi < pat.len() && (pat[pi] == b'_' || ascii_eq_ci(pat[pi], text[ti])) {
            ti += 1;
            pi += 1;
        } else if let Some(sp) = star_pat {
            pi = sp + 1;
            star_text += 1;
            ti = star_text;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == b'%' {
        pi += 1;
    }
    pi == pat.len()
}

fn ascii_eq_ci(a: u8, b: u8) -> bool {
    a.eq_ignore_ascii_case(&b)
}

pub fn datetime_scalar(value: &Value) -> Value {
    match value {
        Value::Null => Value::Null,
        Value::Text(s) if s.trim().eq_ignore_ascii_case("now") => Value::Text(now_utc_datetime()),
        Value::Text(s) => parse_datetime(s).map(Value::Text).unwrap_or(Value::Null),
        Value::Int(i) => parse_datetime(&i.to_string())
            .map(Value::Text)
            .unwrap_or(Value::Null),
        Value::Float(f) => parse_datetime(&crate::catalog::render_float_text(*f))
            .map(Value::Text)
            .unwrap_or(Value::Null),
        Value::Blob(_) => Value::Null,
    }
}

pub fn datetime_with_modifiers(value: &Value, modifiers: &[String]) -> Value {
    if modifiers.is_empty() {
        return datetime_scalar(value);
    }
    let mut base: Option<String> = match value {
        Value::Text(s) if s.trim().eq_ignore_ascii_case("now") => Some(now_utc_datetime()),
        _ => None,
    };
    let mut i = 0;
    while i < modifiers.len() {
        let m = modifiers[i].trim().to_ascii_lowercase();
        match m.as_str() {
            "unixepoch" => {
                let secs = match value {
                    Value::Int(n) => Some(*n),
                    Value::Float(f) => Some(*f as i64),
                    Value::Text(s) => s.trim().parse::<i64>().ok(),
                    _ => None,
                };
                base = secs.map(datetime_from_unix_epoch);
            }
            "utc" | "localtime" => {
                if base.is_none() {
                    base = text_of(datetime_scalar(value));
                }
            }
            _ => return Value::Null,
        }
        i += 1;
    }
    let resolved = base.or_else(|| text_of(datetime_scalar(value)));
    resolved.map(Value::Text).unwrap_or(Value::Null)
}

fn text_of(v: Value) -> Option<String> {
    match v {
        Value::Text(s) => Some(s),
        _ => None,
    }
}

fn now_utc_datetime() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    datetime_from_unix_epoch(secs)
}

fn datetime_from_unix_epoch(epoch_secs: i64) -> String {
    let days = epoch_secs.div_euclid(86_400);
    let rem = epoch_secs.rem_euclid(86_400);
    let (y, mo, d) = civil_from_days(days);
    let hh = (rem / 3600) as u32;
    let mi = ((rem % 3600) / 60) as u32;
    let ss = (rem % 60) as u32;
    format_dt((y, mo, d), hh, mi, ss)
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn parse_datetime(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let (body, offset_minutes) = split_offset(s)?;
    let (date_part, time_part) = if let Some(idx) = body.find(['T', 't', ' ']) {
        (&body[..idx], Some(&body[idx + 1..]))
    } else {
        (body.as_str(), None)
    };
    let (y, mo, d) = parse_date(date_part)?;
    let (mut hh, mut mi, ss) = match time_part {
        Some(t) if !t.is_empty() => parse_time(t)?,
        _ => (0, 0, 0),
    };
    if offset_minutes != 0 {
        let mut total = (hh as i64) * 60 + mi as i64 - offset_minutes as i64;
        let mut day_delta = 0i64;
        while total < 0 {
            total += 24 * 60;
            day_delta -= 1;
        }
        while total >= 24 * 60 {
            total -= 24 * 60;
            day_delta += 1;
        }
        hh = (total / 60) as u32;
        mi = (total % 60) as u32;
        return Some(format_dt(roll_date(y, mo, d, day_delta)?, hh, mi, ss));
    }
    Some(format_dt((y, mo, d), hh, mi, ss))
}

fn split_offset(s: &str) -> Option<(String, i32)> {
    if let Some(stripped) = s.strip_suffix('Z').or_else(|| s.strip_suffix('z')) {
        return Some((stripped.to_string(), 0));
    }
    let bytes = s.as_bytes();
    let sep = s.find(['T', 't', ' ']);
    if let Some(sep_idx) = sep {
        for i in (sep_idx + 1..bytes.len()).rev() {
            let c = bytes[i];
            if c == b'+' || c == b'-' {
                let body = &s[..i];
                let off = &s[i..];
                let minutes = parse_offset(off)?;
                return Some((body.to_string(), minutes));
            }
        }
    }
    Some((s.to_string(), 0))
}

fn parse_offset(off: &str) -> Option<i32> {
    let sign = match off.as_bytes().first()? {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let rest = &off[1..];
    let digits: String = rest.chars().filter(|c| c.is_ascii_digit()).collect();
    let (h, m) = match digits.len() {
        2 => (digits.parse::<i32>().ok()?, 0),
        4 => (
            digits[..2].parse::<i32>().ok()?,
            digits[2..].parse::<i32>().ok()?,
        ),
        _ => return None,
    };
    Some(sign * (h * 60 + m))
}

fn parse_date(s: &str) -> Option<(i64, u32, u32)> {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 3 {
        return None;
    }
    let y = parts[0].parse::<i64>().ok()?;
    let mo = parts[1].parse::<u32>().ok()?;
    let d = parts[2].parse::<u32>().ok()?;
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) {
        return None;
    }
    Some((y, mo, d))
}

fn parse_time(s: &str) -> Option<(u32, u32, u32)> {
    let core = s.split('.').next().unwrap_or(s);
    let parts: Vec<&str> = core.split(':').collect();
    if parts.len() < 2 || parts.len() > 3 {
        return None;
    }
    let hh = parts[0].parse::<u32>().ok()?;
    let mi = parts[1].parse::<u32>().ok()?;
    let ss = if parts.len() == 3 {
        parts[2].parse::<u32>().ok()?
    } else {
        0
    };
    if hh > 23 || mi > 59 || ss > 59 {
        return None;
    }
    Some((hh, mi, ss))
}

fn roll_date(y: i64, mo: u32, d: u32, delta: i64) -> Option<(i64, u32, u32)> {
    if delta == 0 {
        return Some((y, mo, d));
    }
    let mut day = d as i64 + delta;
    let mut month = mo as i64;
    let mut year = y;
    loop {
        if day < 1 {
            month -= 1;
            if month < 1 {
                month = 12;
                year -= 1;
            }
            day += days_in_month(year, month as u32) as i64;
        } else if day > days_in_month(year, month as u32) as i64 {
            day -= days_in_month(year, month as u32) as i64;
            month += 1;
            if month > 12 {
                month = 1;
                year += 1;
            }
        } else {
            break;
        }
    }
    Some((year, month as u32, day as u32))
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}

fn format_dt(date: (i64, u32, u32), hh: u32, mi: u32, ss: u32) -> String {
    let (y, mo, d) = date;
    format!("{y:04}-{mo:02}-{d:02} {hh:02}:{mi:02}:{ss:02}")
}

const CLASS_NULL: u8 = 0;
const CLASS_NUMBER: u8 = 1;
const CLASS_TEXT: u8 = 2;
const CLASS_BLOB: u8 = 3;

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum SortKey {
    Null,
    Int(i64),
    Float(f64),
    Text(String),
    Blob(Vec<u8>),
}

fn int_float_cmp(i: i64, f: f64) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    if f.is_nan() {
        return Ordering::Equal;
    }
    if f < -9_223_372_036_854_775_808.0 {
        return Ordering::Greater;
    }
    if f >= 9_223_372_036_854_775_808.0 {
        return Ordering::Less;
    }
    let t = f.trunc();
    let ft = t as i64;
    match i.cmp(&ft) {
        Ordering::Equal => {
            if f > t {
                Ordering::Less
            } else if f < t {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
        other => other,
    }
}

impl Eq for SortKey {}

impl PartialOrd for SortKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SortKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self, other) {
            (SortKey::Null, SortKey::Null) => std::cmp::Ordering::Equal,
            (SortKey::Int(a), SortKey::Int(b)) => a.cmp(b),
            (SortKey::Float(a), SortKey::Float(b)) => {
                a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
            }
            (SortKey::Int(a), SortKey::Float(b)) => int_float_cmp(*a, *b),
            (SortKey::Float(a), SortKey::Int(b)) => int_float_cmp(*b, *a).reverse(),
            (SortKey::Text(a), SortKey::Text(b)) => a.as_bytes().cmp(b.as_bytes()),
            (SortKey::Blob(a), SortKey::Blob(b)) => a.cmp(b),
            _ => std::cmp::Ordering::Equal,
        }
    }
}

#[cfg(test)]
mod int_float_cmp_tests {
    use super::{int_float_cmp, order_key, SortKey};
    use lillibrain::Value;
    use std::cmp::Ordering;

    #[test]
    fn adjacent_giants_do_not_collapse() {
        let a = -4_611_686_018_427_387_649_i64;
        let b = -4_611_686_018_427_387_648_i64;
        let (_, ka) = order_key(&Value::Int(a));
        let (_, kb) = order_key(&Value::Int(b));
        assert_ne!(ka.cmp(&kb), Ordering::Equal);
        assert_eq!(ka.cmp(&kb), Ordering::Less);
    }

    #[test]
    fn int_float_equality_and_fractions() {
        assert_eq!(int_float_cmp(1, 1.0), Ordering::Equal);
        assert_eq!(int_float_cmp(2, 2.5), Ordering::Less);
        assert_eq!(int_float_cmp(3, 2.5), Ordering::Greater);
        assert_eq!(int_float_cmp(-2, -2.5), Ordering::Greater);
        assert_eq!(int_float_cmp(-3, -2.5), Ordering::Less);
    }

    #[test]
    fn floats_beyond_i64_range_order_by_sign() {
        assert_eq!(int_float_cmp(i64::MAX, 1e19), Ordering::Less);
        assert_eq!(int_float_cmp(i64::MIN, -1e19), Ordering::Greater);
    }

    #[test]
    fn giant_int_vs_nearby_float() {
        let giant = (1_i64 << 62) + 1;
        let f = (1_i64 << 62) as f64;
        assert_eq!(int_float_cmp(giant, f), Ordering::Greater);
    }

    #[test]
    fn cross_variant_orderings_reverse_consistently() {
        let i = SortKey::Int(10);
        let f = SortKey::Float(9.5);
        assert_eq!(i.cmp(&f), Ordering::Greater);
        assert_eq!(f.cmp(&i), Ordering::Less);
    }
}

pub fn order_key(value: &Value) -> (u8, SortKey) {
    match value {
        Value::Null => (CLASS_NULL, SortKey::Null),
        Value::Int(i) => (CLASS_NUMBER, SortKey::Int(*i)),
        Value::Float(f) => (CLASS_NUMBER, SortKey::Float(*f)),
        Value::Text(s) => (CLASS_TEXT, SortKey::Text(s.clone())),
        Value::Blob(b) => (CLASS_BLOB, SortKey::Blob(b.clone())),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectedKey {
    pub key: (u8, SortKey),
    pub desc: bool,
}

impl PartialOrd for DirectedKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DirectedKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let base = self.key.cmp(&other.key);
        if self.desc {
            base.reverse()
        } else {
            base
        }
    }
}

pub fn sort_value(value: &Value, desc: bool, as_datetime: bool) -> DirectedKey {
    let v = if as_datetime {
        datetime_scalar(value)
    } else {
        value.clone()
    };
    DirectedKey {
        key: order_key(&v),
        desc,
    }
}

use crate::ast::Expr;

pub fn eval_expr(expr: &Expr, row: &Row) -> EvalVal {
    match expr {
        Expr::Literal(v) => EvalVal::Val(v.clone()),
        Expr::Placeholder => EvalVal::Val(Value::Null),
        Expr::NamedParam(_) => EvalVal::Val(Value::Null),
        Expr::Excluded(_) => EvalVal::Val(Value::Null),
        Expr::Column(name) => EvalVal::Val(match row.get(name) {
            Some(v) => v.clone(),
            None => match name.rsplit_once('.') {
                Some((_, col)) => row.get_or_null(col),
                None => Value::Null,
            },
        }),
        Expr::BinOp { op, left, right } => eval_binop(op, left, right, row),
        Expr::UnaryOp { op, operand } => {
            let v = eval_expr(operand, row);
            if op.eq_ignore_ascii_case("NOT") {
                EvalVal::Bool(sql_not(v.truth()))
            } else {
                EvalVal::Val(Value::Null)
            }
        }
        Expr::IsNull { operand, negated } => {
            let v = eval_expr(operand, row).into_value();
            let is_null = matches!(v, Value::Null);
            EvalVal::Bool(Some(if *negated { !is_null } else { is_null }))
        }
        Expr::InList {
            operand,
            items,
            text_set,
        } => eval_in_list(operand, items, text_set.as_deref(), row),
        Expr::Coalesce(args) => {
            for arg in args {
                let v = eval_expr(arg, row).into_value();
                if !matches!(v, Value::Null) {
                    return EvalVal::Val(v);
                }
            }
            EvalVal::Val(Value::Null)
        }
        Expr::FuncCall { name, args } => {
            if name == "datetime" && !args.is_empty() {
                let arg = eval_expr(&args[0], row).into_value();
                if args.len() == 1 {
                    EvalVal::Val(datetime_scalar(&arg))
                } else {
                    let modifiers: Vec<String> = args[1..]
                        .iter()
                        .map(|a| match eval_expr(a, row).into_value() {
                            Value::Text(s) => s,
                            _ => String::new(),
                        })
                        .collect();
                    EvalVal::Val(datetime_with_modifiers(&arg, &modifiers))
                }
            } else {
                EvalVal::Val(Value::Null)
            }
        }
    }
}

fn eval_binop(op: &str, left: &Expr, right: &Expr, row: &Row) -> EvalVal {
    let upper = op.to_ascii_uppercase();
    match upper.as_str() {
        "AND" => {
            let l = eval_expr(left, row).truth();
            let r = eval_expr(right, row).truth();
            EvalVal::Bool(sql_and(l, r))
        }
        "OR" => {
            let l = eval_expr(left, row).truth();
            let r = eval_expr(right, row).truth();
            EvalVal::Bool(sql_or(l, r))
        }
        "LIKE" => {
            let l = eval_expr(left, row).into_value();
            let r = eval_expr(right, row).into_value();
            EvalVal::Bool(like_match(&l, &r))
        }
        "NOT LIKE" => {
            let l = eval_expr(left, row).into_value();
            let r = eval_expr(right, row).into_value();
            EvalVal::Bool(sql_not(like_match(&l, &r)))
        }
        _ => {
            let l = eval_expr(left, row).into_value();
            let r = eval_expr(right, row).into_value();
            let (l, r) = apply_literal_text_affinity(left, right, l, r);
            EvalVal::Bool(sql_compare(&upper, l, r))
        }
    }
}

fn apply_literal_text_affinity(left: &Expr, right: &Expr, l: Value, r: Value) -> (Value, Value) {
    let is_col = |e: &Expr| matches!(e, Expr::Column(_));
    let is_lit = |e: &Expr| matches!(e, Expr::Literal(_));
    if is_col(left) && is_lit(right) {
        if let (Value::Text(_), num @ (Value::Int(_) | Value::Float(_))) = (&l, &r) {
            return (l, Value::Text(numeric_text(num)));
        }
    }
    if is_lit(left) && is_col(right) {
        if let (num @ (Value::Int(_) | Value::Float(_)), Value::Text(_)) = (&l, &r) {
            return (Value::Text(numeric_text(num)), r);
        }
    }
    (l, r)
}

fn numeric_text(v: &Value) -> String {
    match v {
        Value::Int(i) => i.to_string(),
        Value::Float(f) => crate::catalog::render_float_text(*f),
        _ => String::new(),
    }
}

fn eval_in_list(
    operand: &Expr,
    items: &[Expr],
    text_set: Option<&std::collections::HashSet<String>>,
    row: &Row,
) -> EvalVal {
    let lhs = eval_expr(operand, row).into_value();
    if matches!(lhs, Value::Null) {
        return EvalVal::Bool(None);
    }
    if let (Some(set), Value::Text(s)) = (text_set, &lhs) {
        return EvalVal::Bool(Some(set.contains(s)));
    }
    let mut found_null = false;
    for item in items {
        let iv = eval_expr(item, row).into_value();
        if matches!(iv, Value::Null) {
            found_null = true;
            continue;
        }
        if sql_compare("=", lhs.clone(), iv) == Some(true) {
            return EvalVal::Bool(Some(true));
        }
    }
    EvalVal::Bool(if found_null { None } else { Some(false) })
}

pub fn eval_predicate(expr: &Expr, row: &Row) -> Option<bool> {
    eval_expr(expr, row).truth()
}

pub fn eval_scalar(expr: &Expr, row: &Row) -> Value {
    eval_expr(expr, row).into_value()
}
