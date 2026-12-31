use crate::error::{EngineError, Result};

#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    Keyword(String),
    Ident(String),
    Integer(i64),
    Real(f64),
    Str(String),
    Blob(String),
    Placeholder,
    NamedParam(String),
    Op(String),
    Punct(char),
    Eof,
}

const KEYWORDS: &[&str] = &[
    "SELECT",
    "INSERT",
    "UPDATE",
    "DELETE",
    "FROM",
    "WHERE",
    "AND",
    "OR",
    "NOT",
    "IS",
    "NULL",
    "IN",
    "LIKE",
    "LIMIT",
    "INTO",
    "VALUES",
    "SET",
    "ON",
    "CONFLICT",
    "DO",
    "NOTHING",
    "EXCLUDED",
    "CREATE",
    "TABLE",
    "IF",
    "EXISTS",
    "INDEX",
    "ALTER",
    "ADD",
    "COLUMN",
    "PRAGMA",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
    "INTEGER",
    "TEXT",
    "REAL",
    "BLOB",
    "PRIMARY",
    "KEY",
    "AUTOINCREMENT",
    "UNIQUE",
    "DEFAULT",
    "ORDER",
    "BY",
    "ASC",
    "DESC",
    "COUNT",
    "SUM",
    "MIN",
    "MAX",
    "IGNORE",
    "REPLACE",
    "TRUE",
    "FALSE",
];

fn is_keyword(word: &str) -> bool {
    let upper = word.to_ascii_uppercase();
    KEYWORDS.iter().any(|k| *k == upper)
}

pub fn tokenize(sql: &str) -> Result<Vec<Token>> {
    let chars: Vec<char> = sql.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut out: Vec<Token> = Vec::new();

    while i < n {
        let c = chars[i];

        if c == '-' && i + 1 < n && chars[i + 1] == '-' {
            i += 2;
            while i < n && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }

        if c.is_whitespace() {
            i += 1;
            continue;
        }

        if let Some(len) = match_two_char_op(&chars, i) {
            let op: String = chars[i..i + len].iter().collect();
            let normalized = if op == "==" { "=".to_string() } else { op };
            out.push(Token::Op(normalized));
            i += len;
            continue;
        }
        if c == '=' || c == '<' || c == '>' {
            out.push(Token::Op(c.to_string()));
            i += 1;
            continue;
        }

        if c == '?' {
            out.push(Token::Placeholder);
            i += 1;
            continue;
        }

        if c == ':' && i + 1 < n && is_ident_start(chars[i + 1]) {
            let mut j = i + 1;
            while j < n && is_ident_continue(chars[j]) {
                j += 1;
            }
            let name: String = chars[i + 1..j].iter().collect();
            out.push(Token::NamedParam(name));
            i = j;
            continue;
        }

        if matches!(c, '(' | ')' | ',' | ';' | '.' | '*') {
            out.push(Token::Punct(c));
            i += 1;
            continue;
        }

        if c.is_ascii_digit() {
            let mut j = i;
            while j < n && chars[j].is_ascii_digit() {
                j += 1;
            }
            if j < n && chars[j] == '.' && j + 1 < n && chars[j + 1].is_ascii_digit() {
                let mut k = j + 1;
                while k < n && chars[k].is_ascii_digit() {
                    k += 1;
                }
                let text: String = chars[i..k].iter().collect();
                let f: f64 = text
                    .parse()
                    .map_err(|_| EngineError::parse(format!("invalid real literal: {text:?}")))?;
                out.push(Token::Real(f));
                i = k;
                continue;
            }
            let text: String = chars[i..j].iter().collect();
            let v: i64 = text
                .parse()
                .map_err(|_| EngineError::parse(format!("invalid integer literal: {text:?}")))?;
            out.push(Token::Integer(v));
            i = j;
            continue;
        }

        if c == '\'' {
            if let Some(end) = match_string(&chars, i) {
                let raw: String = chars[i..=end].iter().collect();
                out.push(Token::Str(raw));
                i = end + 1;
                continue;
            }
            return Err(EngineError::parse(format!(
                "unexpected token near: {:?}",
                remainder(&chars, i)
            )));
        }

        if (c == 'x' || c == 'X') && i + 1 < n && chars[i + 1] == '\'' {
            if let Some(end) = match_blob(&chars, i) {
                let raw: String = chars[i..=end].iter().collect();
                out.push(Token::Blob(raw));
                i = end + 1;
                continue;
            }
        }

        if c == '[' {
            if let Some(end) = chars[i + 1..n].iter().position(|&ch| ch == ']') {
                let close = i + 1 + end;
                if close > i + 1 {
                    let name: String = chars[i + 1..close].iter().collect();
                    out.push(Token::Ident(name));
                    i = close + 1;
                    continue;
                }
            }
            return Err(EngineError::parse(format!(
                "unexpected token near: {:?}",
                remainder(&chars, i)
            )));
        }

        if is_ident_start(c) {
            let mut j = i;
            while j < n && is_ident_continue(chars[j]) {
                j += 1;
            }
            let word: String = chars[i..j].iter().collect();
            if is_keyword(&word) {
                out.push(Token::Keyword(word));
            } else {
                out.push(Token::Ident(word));
            }
            i = j;
            continue;
        }

        return Err(EngineError::parse(format!(
            "unexpected token near: {:?}",
            remainder(&chars, i)
        )));
    }

    out.push(Token::Eof);
    Ok(out)
}

fn remainder(chars: &[char], start: usize) -> String {
    chars[start..(start + 20).min(chars.len())].iter().collect()
}

fn match_two_char_op(chars: &[char], i: usize) -> Option<usize> {
    if i + 1 >= chars.len() {
        return None;
    }
    let pair = (chars[i], chars[i + 1]);
    match pair {
        ('=', '=') | ('!', '=') | ('<', '>') | ('<', '=') | ('>', '=') => Some(2),
        _ => None,
    }
}

fn match_string(chars: &[char], i: usize) -> Option<usize> {
    let n = chars.len();
    let mut j = i + 1;
    while j < n {
        match chars[j] {
            '\\' => {
                j += 2;
            }
            '\'' => return Some(j),
            _ => j += 1,
        }
    }
    None
}

fn match_blob(chars: &[char], i: usize) -> Option<usize> {
    let n = chars.len();
    let mut j = i + 2;
    while j < n {
        match chars[j] {
            '\'' => return Some(j),
            c if c.is_ascii_hexdigit() => j += 1,
            _ => return None,
        }
    }
    None
}

fn is_ident_start(c: char) -> bool {
    c == '_' || c.is_ascii_alphabetic()
}

fn is_ident_continue(c: char) -> bool {
    c == '_' || c.is_ascii_alphanumeric()
}
