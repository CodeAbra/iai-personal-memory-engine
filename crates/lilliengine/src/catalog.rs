use std::collections::BTreeMap;

use lillibrain::Value;

use crate::ast::{DdlStmt, Stmt};
use crate::error::{EngineError, Result};
use crate::lexer::{tokenize, Token};

#[derive(Debug, Clone, PartialEq)]
pub struct ColumnMeta {
    pub name: String,
    pub affinity: String,
    pub nullable: bool,
    pub primary_key: bool,
    pub unique: bool,
    pub default: Option<Value>,
}

impl ColumnMeta {
    fn new(name: impl Into<String>, affinity: impl Into<String>) -> Self {
        ColumnMeta {
            name: name.into(),
            affinity: affinity.into(),
            nullable: true,
            primary_key: false,
            unique: false,
            default: None,
        }
    }
}

fn affinity_for(type_token: &str) -> String {
    const MAP: &[(&str, &str)] = &[
        ("INTEGER", "INTEGER"),
        ("INT", "INTEGER"),
        ("REAL", "REAL"),
        ("FLOAT", "REAL"),
        ("DOUBLE", "REAL"),
        ("BLOB", "BLOB"),
        ("NONE", "BLOB"),
        ("NUMERIC", "NUMERIC"),
        ("DECIMAL", "NUMERIC"),
        ("BOOLEAN", "NUMERIC"),
        ("DATE", "NUMERIC"),
        ("DATETIME", "NUMERIC"),
        ("TEXT", "TEXT"),
        ("CHAR", "TEXT"),
        ("CLOB", "TEXT"),
        ("VARCHAR", "TEXT"),
    ];
    let upper = type_token.to_ascii_uppercase();
    for (kw, aff) in MAP {
        if *kw == upper {
            return (*aff).to_string();
        }
    }
    for (kw, aff) in MAP {
        if upper.contains(kw) {
            return (*aff).to_string();
        }
    }
    "TEXT".to_string()
}

pub fn coerce_affinity(value: Value, affinity: &str) -> Value {
    match (affinity, &value) {
        (_, Value::Null) | (_, Value::Blob(_)) => value,
        ("BLOB", _) => value,
        ("INTEGER" | "NUMERIC", Value::Float(f)) if f.fract() == 0.0 && f.is_finite() => {
            Value::Int(*f as i64)
        }
        ("INTEGER" | "NUMERIC", Value::Text(s)) => coerce_numeric_text(s, affinity),
        ("INTEGER", _) => value,
        ("REAL", Value::Int(i)) => Value::Float(*i as f64),
        ("REAL", Value::Text(s)) => match s.parse::<f64>() {
            Ok(f) => Value::Float(f),
            Err(_) => value,
        },
        ("REAL", _) => value,
        ("TEXT", Value::Int(i)) => Value::Text(i.to_string()),
        ("TEXT", Value::Float(f)) => Value::Text(render_float_text(*f)),
        ("TEXT", _) => value,
        _ => value,
    }
}

pub fn render_float_text(f: f64) -> String {
    if f.is_nan() {
        return "0.0".to_string();
    }
    if f.is_infinite() {
        return if f < 0.0 {
            "-Inf".to_string()
        } else {
            "Inf".to_string()
        };
    }
    let s = format!("{f}");
    if s.contains('.') {
        s
    } else {
        format!("{s}.0")
    }
}

fn coerce_numeric_text(s: &str, affinity: &str) -> Value {
    if let Ok(i) = s.parse::<i64>() {
        return Value::Int(i);
    }
    if let Ok(f) = s.parse::<f64>() {
        if affinity == "INTEGER" && f.fract() == 0.0 && f.is_finite() {
            return Value::Int(f as i64);
        }
        return Value::Float(f);
    }
    Value::Text(s.to_string())
}

#[derive(Debug, Default, Clone)]
pub struct Catalog {
    tables: Vec<(String, Vec<ColumnMeta>)>,
    indexes: BTreeMap<String, Vec<(String, String, bool, bool)>>,
    ddl_sql: BTreeMap<String, String>,
    rootpage: BTreeMap<String, i64>,
}

pub struct CreateIndexDecl {
    pub table: String,
    pub index: String,
    pub column: String,
    pub if_not_exists: bool,
    pub is_partial: bool,
    pub is_unique: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SchemaRow {
    pub object_type: String,
    pub name: String,
    pub tbl_name: String,
    pub rootpage: i64,
    pub sql: Value,
}

impl Catalog {
    pub fn new() -> Self {
        Catalog::default()
    }

    fn table_index(&self, table: &str) -> Option<usize> {
        self.tables.iter().position(|(n, _)| n == table)
    }

    pub fn register(&mut self, table: impl Into<String>, columns: Vec<ColumnMeta>) {
        let table = table.into();
        match self.table_index(&table) {
            Some(i) => self.tables[i] = (table, columns),
            None => self.tables.push((table, columns)),
        }
    }

    pub fn column_names(&self, table: &str) -> Result<Vec<String>> {
        Ok(self.get(table)?.iter().map(|c| c.name.clone()).collect())
    }

    pub fn get(&self, table: &str) -> Result<&[ColumnMeta]> {
        self.table_index(table)
            .map(|i| self.tables[i].1.as_slice())
            .ok_or_else(|| EngineError::parse(format!("catalog: unknown table {table:?}")))
    }

    pub fn primary_key_columns(&self, table: &str) -> Result<Vec<String>> {
        Ok(self
            .get(table)?
            .iter()
            .filter(|c| c.primary_key)
            .map(|c| c.name.clone())
            .collect())
    }

    pub fn unique_keysets(&self, table: &str) -> Result<Vec<Vec<String>>> {
        let cols = self.get(table)?;
        let mut keysets: Vec<Vec<String>> = Vec::new();
        let pk: Vec<String> = cols
            .iter()
            .filter(|c| c.primary_key)
            .map(|c| c.name.clone())
            .collect();
        if !pk.is_empty() {
            keysets.push(pk);
        }
        for c in cols {
            if c.unique {
                let singleton = vec![c.name.clone()];
                if !keysets.contains(&singleton) {
                    keysets.push(singleton);
                }
            }
        }
        Ok(keysets)
    }

    #[allow(clippy::type_complexity)]
    pub fn table_info(&self, table: &str) -> Result<Vec<(i64, String, String, i64, Value, i64)>> {
        let cols = self.get(table)?;
        Ok(cols
            .iter()
            .enumerate()
            .map(|(cid, c)| {
                (
                    cid as i64,
                    c.name.clone(),
                    c.affinity.clone(),
                    i64::from(!c.nullable),
                    c.default.clone().unwrap_or(Value::Null),
                    i64::from(c.primary_key),
                )
            })
            .collect())
    }

    pub fn set_rootpage(&mut self, table: &str, root_page: i64) {
        self.rootpage.insert(table.to_string(), root_page);
    }

    pub fn table_names(&self) -> Vec<String> {
        self.tables
            .iter()
            .map(|(n, _)| n.clone())
            .filter(|n| !n.starts_with("sqlite_"))
            .collect()
    }

    pub fn sqlite_master_rows(&self) -> Vec<SchemaRow> {
        let mut rows: Vec<SchemaRow> = Vec::new();
        for (table, _) in &self.tables {
            if table.starts_with("sqlite_") {
                continue;
            }
            rows.push(SchemaRow {
                object_type: "table".to_string(),
                name: table.clone(),
                tbl_name: table.clone(),
                rootpage: self.rootpage.get(table).copied().unwrap_or(0),
                sql: match self.ddl_sql.get(table) {
                    Some(s) => Value::Text(s.clone()),
                    None => Value::Null,
                },
            });
        }
        for (table, idx_list) in &self.indexes {
            for (index_name, column, _is_partial, is_unique) in idx_list {
                let unique_kw = if *is_unique { "UNIQUE " } else { "" };
                rows.push(SchemaRow {
                    object_type: "index".to_string(),
                    name: index_name.clone(),
                    tbl_name: table.clone(),
                    rootpage: 0,
                    sql: Value::Text(format!(
                        "CREATE {unique_kw}INDEX {index_name} ON {table} ({column})"
                    )),
                });
            }
        }
        rows
    }

    pub fn apply_ddl(&mut self, stmt: &Stmt) -> Result<()> {
        let Stmt::Ddl(DdlStmt { kind, raw }) = stmt else {
            return Ok(());
        };
        match kind.as_str() {
            "create_table" => self.apply_create_table(raw),
            "alter_add_column" => self.apply_alter_add_column(raw),
            "alter_drop_column" => self.apply_alter_drop_column(raw),
            "alter_rename_table" => self.apply_alter_rename(raw),
            "drop_table" => self.apply_drop_table(raw),
            "create_index" => self.apply_create_index(raw),
            _ => Ok(()),
        }
    }

    fn apply_create_table(&mut self, raw: &str) -> Result<()> {
        let tokens = tokenize(raw)?;
        let mut w = Walker::new(&tokens);

        w.expect("CREATE")?;
        w.expect("TABLE")?;
        if w.peek_upper() == "IF" {
            w.advance();
            w.expect("NOT")?;
            w.expect("EXISTS")?;
        }
        let table_name = w.advance();
        w.expect("(")?;

        let mut columns: Vec<ColumnMeta> = Vec::new();
        while !matches!(w.peek_upper().as_str(), ")" | "") {
            let head = w.peek_upper();
            if matches!(
                head.as_str(),
                "PRIMARY" | "UNIQUE" | "CHECK" | "FOREIGN" | "CONSTRAINT"
            ) {
                let is_primary = head == "PRIMARY";
                let mut pk_cols: Vec<String> = Vec::new();
                while !w.at_end() && w.peek_raw() != "(" {
                    w.advance();
                }
                if !w.at_end() && w.peek_raw() == "(" {
                    w.advance();
                    let mut depth = 1;
                    while !w.at_end() && depth > 0 {
                        let v = w.peek_raw();
                        match v.as_str() {
                            "(" => {
                                depth += 1;
                                w.advance();
                            }
                            ")" => {
                                depth -= 1;
                                w.advance();
                                if depth == 0 {
                                    break;
                                }
                            }
                            "," => {
                                w.advance();
                            }
                            _ => {
                                if is_primary && depth == 1 {
                                    pk_cols.push(v);
                                }
                                w.advance();
                            }
                        }
                    }
                }
                if is_primary {
                    let pk_set: Vec<String> =
                        pk_cols.iter().map(|n| n.to_ascii_lowercase()).collect();
                    for cm in &mut columns {
                        if pk_set.contains(&cm.name.to_ascii_lowercase()) {
                            cm.primary_key = true;
                            cm.nullable = false;
                        }
                    }
                }
                if w.peek_upper() == "," {
                    w.advance();
                }
                continue;
            }

            let col_name = w.advance();
            let mut affinity = "TEXT".to_string();
            if w.peek_is_type_token() {
                affinity = affinity_for(&w.advance());
            }

            let mut nullable = true;
            let mut primary_key = false;
            let mut unique = false;
            let mut default: Option<Value> = None;
            while !matches!(w.peek_upper().as_str(), "," | ")" | "") {
                match w.peek_upper().as_str() {
                    "PRIMARY" => {
                        w.advance();
                        w.advance();
                        primary_key = true;
                    }
                    "NOT" => {
                        w.advance();
                        if w.peek_upper() == "NULL" {
                            w.advance();
                            nullable = false;
                        }
                    }
                    "AUTOINCREMENT" => {
                        w.advance();
                    }
                    "UNIQUE" => {
                        unique = true;
                        w.advance();
                    }
                    "DEFAULT" => {
                        w.advance();
                        default = Some(parse_default(&mut w));
                    }
                    "REFERENCES" => {
                        w.advance();
                        w.advance();
                        if w.peek_raw() == "(" {
                            w.advance();
                            w.advance();
                            w.advance();
                        }
                    }
                    _ => break,
                }
            }

            let mut col = ColumnMeta::new(col_name, affinity);
            col.nullable = nullable;
            col.primary_key = primary_key;
            col.unique = unique;
            col.default = default.map(|d| coerce_affinity(d, &col.affinity));
            if columns
                .iter()
                .any(|c| c.name.eq_ignore_ascii_case(&col.name))
            {
                return Err(EngineError::parse(format!(
                    "duplicate column name: {}",
                    col.name
                )));
            }
            columns.push(col);

            if w.peek_upper() == "," {
                w.advance();
            }
        }

        self.ddl_sql
            .insert(table_name.clone(), raw.trim().to_string());
        self.register(table_name, columns);
        Ok(())
    }

    fn apply_alter_add_column(&mut self, raw: &str) -> Result<()> {
        let tokens = tokenize(raw)?;
        let mut w = Walker::new(&tokens);
        w.expect("ALTER")?;
        w.expect("TABLE")?;
        let table_name = w.advance();
        w.expect("ADD")?;
        if w.peek_upper() == "COLUMN" {
            w.advance();
        }
        let col_name = w.advance();
        let mut affinity = "TEXT".to_string();
        if w.peek_is_type_token() {
            affinity = affinity_for(&w.advance());
        }
        let i = self.table_index(&table_name).ok_or_else(|| {
            EngineError::parse(format!(
                "catalog: unknown table {table_name:?} in ALTER TABLE"
            ))
        })?;
        if self.tables[i]
            .1
            .iter()
            .any(|c| c.name.eq_ignore_ascii_case(&col_name))
        {
            return Err(EngineError::parse(format!(
                "duplicate column name: {col_name}"
            )));
        }
        self.tables[i].1.push(ColumnMeta::new(col_name, affinity));
        Ok(())
    }

    fn apply_alter_drop_column(&mut self, raw: &str) -> Result<()> {
        let tokens = tokenize(raw)?;
        let mut w = Walker::new(&tokens);
        w.expect("ALTER")?;
        w.expect("TABLE")?;
        let table_name = w.advance();
        w.expect("DROP")?;
        if w.peek_upper() == "COLUMN" {
            w.advance();
        }
        let col_name = w.advance();
        if let Some(i) = self.table_index(&table_name) {
            self.tables[i].1.retain(|c| c.name != col_name);
        }
        Ok(())
    }

    fn apply_alter_rename(&mut self, raw: &str) -> Result<()> {
        let tokens = tokenize(raw)?;
        let mut w = Walker::new(&tokens);
        w.expect("ALTER")?;
        w.expect("TABLE")?;
        let old_name = w.advance();
        w.expect("RENAME")?;
        w.expect("TO")?;
        let new_name = w.advance();
        let i = self.table_index(&old_name).ok_or_else(|| {
            EngineError::parse(format!(
                "catalog: unknown table {old_name:?} in ALTER TABLE RENAME"
            ))
        })?;
        self.tables[i].0 = new_name.clone();
        if let Some(idx) = self.indexes.remove(&old_name) {
            self.indexes.insert(new_name.clone(), idx);
        }
        if let Some(page) = self.rootpage.remove(&old_name) {
            self.rootpage.insert(new_name.clone(), page);
        }
        if let Some(sql) = self.ddl_sql.remove(&old_name) {
            let rewritten = rewrite_ddl_table_name(&sql, &old_name, &new_name);
            self.ddl_sql.insert(new_name, rewritten);
        }
        Ok(())
    }

    fn apply_drop_table(&mut self, raw: &str) -> Result<()> {
        let tokens = tokenize(raw)?;
        let mut w = Walker::new(&tokens);
        w.expect("DROP")?;
        w.expect("TABLE")?;
        let mut if_exists = false;
        if w.peek_upper() == "IF" {
            w.advance();
            w.expect("EXISTS")?;
            if_exists = true;
        }
        let name = w.advance();
        match self.table_index(&name) {
            Some(i) => {
                self.tables.remove(i);
                self.indexes.remove(&name);
                self.ddl_sql.remove(&name);
                self.rootpage.remove(&name);
                Ok(())
            }
            None if if_exists => Ok(()),
            None => Err(EngineError::parse(format!(
                "catalog: unknown table {name:?} in DROP TABLE"
            ))),
        }
    }

    pub fn indexed_columns(&self, table: &str) -> Vec<(String, bool)> {
        let Some(entries) = self.indexes.get(table) else {
            return Vec::new();
        };
        let mut seen: std::collections::BTreeMap<String, bool> = std::collections::BTreeMap::new();
        for (_index_name, col, is_partial, _is_unique) in entries {
            seen.entry(col.clone())
                .and_modify(|existing| {
                    if !is_partial {
                        *existing = false;
                    }
                })
                .or_insert(*is_partial);
        }
        seen.into_iter().collect()
    }

    fn apply_create_index(&mut self, raw: &str) -> Result<()> {
        let decl = Catalog::parse_create_index(raw)?;
        let entries = self.indexes.entry(decl.table).or_default();
        // A bloated meta history replays the same CREATE INDEX many times; a repeated
        // registration must not multiply the registry. sqlite identifiers compare
        // case-insensitively.
        if entries
            .iter()
            .any(|(name, _, _, _)| name.eq_ignore_ascii_case(&decl.index))
        {
            return Ok(());
        }
        entries.push((decl.index, decl.column, decl.is_partial, decl.is_unique));
        Ok(())
    }

    pub fn parse_create_index(raw: &str) -> Result<CreateIndexDecl> {
        let tokens = tokenize(raw)?;
        let mut w = Walker::new(&tokens);
        w.advance();
        let is_unique = w.peek_upper() == "UNIQUE";
        if is_unique {
            w.advance();
        }
        w.advance();
        let if_not_exists = w.peek_upper() == "IF";
        if if_not_exists {
            w.advance();
            w.advance();
            w.advance();
        }
        let index = w.advance();
        w.advance();
        let table = w.advance();
        w.advance();
        let column = w.advance();
        w.advance();
        let is_partial = w.peek_upper() == "WHERE";
        Ok(CreateIndexDecl {
            table,
            index,
            column,
            if_not_exists,
            is_partial,
            is_unique,
        })
    }

    pub fn has_index(&self, table: &str, index: &str) -> bool {
        self.indexes
            .get(table)
            .map(|entries| {
                entries
                    .iter()
                    .any(|(name, _, _, _)| name.eq_ignore_ascii_case(index))
            })
            .unwrap_or(false)
    }

    pub fn index_list(&self, table: &str) -> Vec<(i64, String, bool, String, bool)> {
        let Some(entries) = self.indexes.get(table) else {
            return Vec::new();
        };
        entries
            .iter()
            .rev()
            .enumerate()
            .map(|(seq, (name, _col, is_partial, is_unique))| {
                (
                    seq as i64,
                    name.clone(),
                    *is_unique,
                    "c".to_string(),
                    *is_partial,
                )
            })
            .collect()
    }
}

fn parse_default(w: &mut Walker) -> Value {
    if w.peek_is_blob() {
        let blob_tok = w.advance();
        let inner = blob_tok
            .strip_prefix('x')
            .or_else(|| blob_tok.strip_prefix('X'))
            .unwrap_or(&blob_tok)
            .trim_matches('\'');
        return match decode_hex(inner) {
            Some(bytes) => Value::Blob(bytes),
            None => Value::Blob(Vec::new()),
        };
    }
    let first = w.advance();
    if first.eq_ignore_ascii_case("x") && w.peek_is_string() {
        let hex_str = w.advance();
        let inner = hex_str.trim_matches('\'');
        return match decode_hex(inner) {
            Some(bytes) => Value::Blob(bytes),
            None => Value::Blob(Vec::new()),
        };
    }
    if first.starts_with('\'') && first.ends_with('\'') && first.len() >= 2 {
        return Value::Text(first[1..first.len() - 1].to_string());
    }
    if first.eq_ignore_ascii_case("NULL") {
        return Value::Null;
    }
    if let Ok(i) = first.parse::<i64>() {
        return Value::Int(i);
    }
    if let Ok(f) = first.parse::<f64>() {
        return Value::Float(f);
    }
    Value::Text(first)
}

fn rewrite_ddl_table_name(sql: &str, old_name: &str, new_name: &str) -> String {
    let upper = sql.to_ascii_uppercase();
    let Some(kw_pos) = upper.find("CREATE TABLE") else {
        return sql.to_string();
    };
    let after = kw_pos + "CREATE TABLE".len();
    let head = &sql[..after];
    let tail = &sql[after..];
    let trimmed = tail.trim_start();
    let lead_ws = &tail[..tail.len() - trimmed.len()];
    let rest_upper = trimmed.to_ascii_uppercase();
    let (ine, body) = if let Some(stripped) = rest_upper.strip_prefix("IF NOT EXISTS") {
        let consumed = trimmed.len() - stripped.len();
        (&trimmed[..consumed], &trimmed[consumed..])
    } else {
        ("", trimmed)
    };
    let body_trimmed = body.trim_start();
    let body_ws = &body[..body.len() - body_trimmed.len()];
    if let Some((unwrapped, token_len)) = leading_name_token(body_trimmed) {
        if unwrapped.eq_ignore_ascii_case(old_name) {
            let suffix = &body_trimmed[token_len..];
            return format!("{head}{lead_ws}{ine}{body_ws}{new_name}{suffix}");
        }
    }
    sql.to_string()
}

fn leading_name_token(s: &str) -> Option<(String, usize)> {
    let mut chars = s.char_indices();
    match chars.next() {
        Some((_, '[')) => {
            let close_rel = s[1..].find(']')?;
            let close = 1 + close_rel;
            if close <= 1 {
                return None;
            }
            let name = s[1..close].to_string();
            Some((name, close + 1))
        }
        Some((_, c)) if c == '_' || c.is_ascii_alphabetic() => {
            let mut end = s.len();
            for (idx, ch) in s.char_indices() {
                if idx == 0 {
                    continue;
                }
                if !(ch == '_' || ch.is_ascii_alphanumeric()) {
                    end = idx;
                    break;
                }
            }
            Some((s[..end].to_string(), end))
        }
        _ => None,
    }
}

fn decode_hex(s: &str) -> Option<Vec<u8>> {
    if s.is_empty() {
        return Some(Vec::new());
    }
    if s.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    for pair in bytes.chunks(2) {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        out.push((hi * 16 + lo) as u8);
    }
    Some(out)
}

struct Walker<'t> {
    tokens: &'t [Token],
    pos: usize,
}

impl<'t> Walker<'t> {
    fn new(tokens: &'t [Token]) -> Self {
        Walker { tokens, pos: 0 }
    }

    fn at_end(&self) -> bool {
        self.pos >= self.tokens.len() || matches!(self.tokens.get(self.pos), Some(Token::Eof))
    }

    fn peek_raw(&self) -> String {
        match self.tokens.get(self.pos) {
            Some(t) => token_text(t),
            None => String::new(),
        }
    }

    fn peek_upper(&self) -> String {
        self.peek_raw().to_ascii_uppercase()
    }

    fn peek_is_string(&self) -> bool {
        matches!(self.tokens.get(self.pos), Some(Token::Str(_)))
    }

    fn peek_is_blob(&self) -> bool {
        matches!(self.tokens.get(self.pos), Some(Token::Blob(_)))
    }

    fn peek_is_type_token(&self) -> bool {
        match self.tokens.get(self.pos) {
            Some(Token::Keyword(_)) | Some(Token::Ident(_)) => !matches!(
                self.peek_upper().as_str(),
                "," | ")"
                    | "PRIMARY"
                    | "NOT"
                    | "UNIQUE"
                    | "DEFAULT"
                    | "REFERENCES"
                    | "CHECK"
                    | "CONSTRAINT"
                    | "AUTOINCREMENT"
            ),
            _ => false,
        }
    }

    fn advance(&mut self) -> String {
        let v = self.peek_raw();
        self.pos += 1;
        v
    }

    fn expect(&mut self, value: &str) -> Result<()> {
        let got = self.advance().to_ascii_uppercase();
        if got != value.to_ascii_uppercase() {
            return Err(EngineError::parse(format!(
                "DDL: expected {value:?}, got {got:?}"
            )));
        }
        Ok(())
    }
}

fn token_text(tok: &Token) -> String {
    match tok {
        Token::Keyword(s) | Token::Ident(s) | Token::Op(s) | Token::Str(s) | Token::Blob(s) => {
            s.clone()
        }
        Token::Integer(v) => v.to_string(),
        Token::Real(f) => f.to_string(),
        Token::Placeholder => "?".to_string(),
        Token::NamedParam(name) => format!(":{name}"),
        Token::Punct(c) => c.to_string(),
        Token::Eof => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply_ddl_str(cat: &mut Catalog, sql: &str) {
        let stmt = crate::parser::parse(sql).expect("parse failed");
        cat.apply_ddl(&stmt).expect("apply_ddl failed");
    }

    #[test]
    fn indexed_columns_non_partial_index() {
        let mut cat = Catalog::new();
        apply_ddl_str(&mut cat, "CREATE TABLE t (id TEXT, tier TEXT, n INTEGER)");
        apply_ddl_str(&mut cat, "CREATE INDEX idx_t_tier ON t(tier)");

        let cols = cat.indexed_columns("t");
        assert!(
            cols.iter().any(|(c, partial)| c == "tier" && !partial),
            "expected (\"tier\", false) in indexed_columns; got {cols:?}"
        );
    }

    #[test]
    fn indexed_columns_partial_index() {
        let mut cat = Catalog::new();
        apply_ddl_str(
            &mut cat,
            "CREATE TABLE t (id TEXT, embedding_pending INTEGER)",
        );
        apply_ddl_str(
            &mut cat,
            "CREATE INDEX idx_t_pending ON t(embedding_pending) WHERE embedding_pending=1",
        );

        let cols = cat.indexed_columns("t");
        assert!(
            cols.iter()
                .any(|(c, partial)| c == "embedding_pending" && *partial),
            "expected (\"embedding_pending\", true) for partial index; got {cols:?}"
        );
    }

    #[test]
    fn indexed_columns_multi_column_leading_only() {
        let mut cat = Catalog::new();
        apply_ddl_str(
            &mut cat,
            "CREATE TABLE budget_ledger (date TEXT, kind TEXT, amount INTEGER)",
        );
        apply_ddl_str(
            &mut cat,
            "CREATE INDEX idx_budget_date_kind ON budget_ledger(date, kind)",
        );

        let cols = cat.indexed_columns("budget_ledger");
        assert!(
            cols.iter().any(|(c, partial)| c == "date" && !partial),
            "expected leading column \"date\" as non-partial; got {cols:?}"
        );
        assert!(
            !cols.iter().any(|(c, _)| c == "kind"),
            "trailing column \"kind\" must not appear in indexed_columns; got {cols:?}"
        );
    }

    #[test]
    fn indexed_columns_unknown_table_returns_empty() {
        let cat = Catalog::new();
        let cols = cat.indexed_columns("no_such_table");
        assert!(
            cols.is_empty(),
            "expected empty Vec for unknown table; got {cols:?}"
        );
    }

    #[test]
    fn indexed_columns_dedup_prefers_non_partial() {
        let mut cat = Catalog::new();
        apply_ddl_str(&mut cat, "CREATE TABLE t (id TEXT, x INTEGER)");
        apply_ddl_str(&mut cat, "CREATE INDEX idx_t_x_partial ON t(x) WHERE x=1");
        apply_ddl_str(&mut cat, "CREATE INDEX idx_t_x_full ON t(x)");

        let cols = cat.indexed_columns("t");
        let entry = cols.iter().find(|(c, _)| c == "x");
        assert!(entry.is_some(), "expected \"x\" in indexed_columns");
        assert!(
            !entry.unwrap().1,
            "non-partial index must win dedup; got is_partial=true"
        );
        assert_eq!(
            cols.iter().filter(|(c, _)| c == "x").count(),
            1,
            "dedup: only one entry for x"
        );
    }
}
