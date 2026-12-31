use std::cell::RefCell;
use std::collections::BTreeMap;

use lillibrain::btree::cursor::init_root_leaf;
use lillibrain::btree::page::page_kind;
use lillibrain::{decode_record, encode_record, Store, Value};

use crate::catalog::Catalog;
use crate::error::{EngineError, Result};
use crate::exec::TxnScope;
use crate::lexer::{tokenize, Token};

pub const META_TABLE_PAGE: u32 = 3;

pub struct MetaTable {
    hwm: RefCell<BTreeMap<String, i64>>,
    hwm_key: RefCell<BTreeMap<String, i64>>,
    colgen: RefCell<BTreeMap<String, i64>>,
    colgen_key: RefCell<BTreeMap<String, i64>>,
}

impl MetaTable {
    pub fn open(store: &Store) -> Result<MetaTable> {
        let pager = store.pager();
        let page = pager.read_page(META_TABLE_PAGE).map_err(store_err)?;
        if page_kind(&page).is_err() {
            store.begin_write().map_err(store_err)?;
            init_root_leaf(pager, META_TABLE_PAGE).map_err(store_err)?;
            store.commit().map_err(store_err)?;
        }
        Ok(MetaTable {
            hwm: RefCell::new(BTreeMap::new()),
            hwm_key: RefCell::new(BTreeMap::new()),
            colgen: RefCell::new(BTreeMap::new()),
            colgen_key: RefCell::new(BTreeMap::new()),
        })
    }

    fn next_key(&self, store: &Store) -> Result<i64> {
        let max = store.tree(META_TABLE_PAGE).max_key().map_err(store_err)?;
        Ok(max.map_or(1, |k| k + 1))
    }

    fn read_rows(&self, store: &Store) -> Result<Vec<Vec<Value>>> {
        let raw = store.tree(META_TABLE_PAGE).full_scan().map_err(store_err)?;
        let mut out = Vec::with_capacity(raw.len());
        for (_key, payload) in raw {
            let (values, _) = decode_record(&payload, 0).map_err(store_err)?;
            out.push(values);
        }
        Ok(out)
    }

    fn append_row(&self, store: &Store, values: &[Value], scope: TxnScope) -> Result<i64> {
        let key = self.next_key(store)?;
        let payload = encode_record(values);
        if scope == TxnScope::Own {
            store.begin_write().map_err(store_err)?;
        }
        store
            .tree(META_TABLE_PAGE)
            .insert(key, &payload)
            .map_err(store_err)?;
        if scope == TxnScope::Own {
            store.commit().map_err(store_err)?;
        }
        Ok(key)
    }

    pub fn create_table(
        &self,
        store: &Store,
        catalog: &mut Catalog,
        root_map: &mut BTreeMap<String, u32>,
        ddl: &str,
    ) -> Result<u32> {
        self.create_table_scoped(store, catalog, root_map, ddl, TxnScope::Own)
    }

    pub fn create_table_scoped(
        &self,
        store: &Store,
        catalog: &mut Catalog,
        root_map: &mut BTreeMap<String, u32>,
        ddl: &str,
        scope: TxnScope,
    ) -> Result<u32> {
        let table_name = extract_table_name(ddl)?;
        if let Some(existing) = root_map.get(&table_name) {
            if ddl_has_if_not_exists(ddl)? {
                return Ok(*existing);
            }
            return Err(EngineError::parse(format!(
                "table {table_name} already exists"
            )));
        }

        let rows = self.read_rows(store)?;
        let seq = next_ddl_seq(&rows);

        let own = scope == TxnScope::Own;
        if own {
            store.begin_write().map_err(store_err)?;
        }
        let persisted = (|| -> Result<u32> {
            let root_page = store.create_tree().map_err(store_err)?;
            self.append_row(
                store,
                &[
                    Value::Text("ddl".to_string()),
                    Value::Int(seq),
                    Value::Text(ddl.to_string()),
                ],
                TxnScope::Suppressed,
            )?;
            self.append_row(
                store,
                &[
                    Value::Text("root".to_string()),
                    Value::Text(table_name.clone()),
                    Value::Int(i64::from(root_page)),
                ],
                TxnScope::Suppressed,
            )?;
            Ok(root_page)
        })();
        let root_page = match persisted {
            Ok(rp) => rp,
            Err(e) => {
                if own {
                    let _ = store.rollback();
                }
                return Err(e);
            }
        };
        if own {
            store.commit().map_err(store_err)?;
        }

        let stmt = crate::parser::parse(ddl)?;
        catalog.apply_ddl(&stmt)?;
        catalog.set_rootpage(&table_name, i64::from(root_page));
        root_map.insert(table_name, root_page);
        Ok(root_page)
    }

    pub fn record_ddl(&self, store: &Store, ddl: &str, scope: TxnScope) -> Result<()> {
        let rows = self.read_rows(store)?;
        let seq = next_ddl_seq(&rows);
        self.append_row(
            store,
            &[
                Value::Text("ddl".to_string()),
                Value::Int(seq),
                Value::Text(ddl.to_string()),
            ],
            scope,
        )?;
        Ok(())
    }

    pub fn record_root(
        &self,
        store: &Store,
        table: &str,
        root_page: u32,
        scope: TxnScope,
    ) -> Result<()> {
        self.append_row(
            store,
            &[
                Value::Text("root".to_string()),
                Value::Text(table.to_string()),
                Value::Int(i64::from(root_page)),
            ],
            scope,
        )?;
        Ok(())
    }

    pub fn replay(
        &self,
        store: &Store,
        catalog: &mut Catalog,
        root_map: &mut BTreeMap<String, u32>,
    ) -> Result<()> {
        let raw = store.tree(META_TABLE_PAGE).full_scan().map_err(store_err)?;

        let mut ddl_rows: Vec<(i64, String)> = Vec::new();
        let mut root_rows: Vec<(String, u32)> = Vec::new();

        for (key, payload) in raw {
            let (values, _) = decode_record(&payload, 0).map_err(store_err)?;
            match row_kind(&values) {
                Some("ddl") if values.len() >= 3 => {
                    let seq = as_int(&values[1]).unwrap_or(0);
                    if let Value::Text(text) = &values[2] {
                        ddl_rows.push((seq, text.clone()));
                    }
                }
                Some("root") if values.len() >= 3 => {
                    if let (Value::Text(table), Some(root)) = (&values[1], as_int(&values[2])) {
                        root_rows.push((table.clone(), root as u32));
                    }
                }
                Some("hwm") if values.len() >= 3 => {
                    if let (Value::Text(table), Some(v)) = (&values[1], as_int(&values[2])) {
                        self.hwm.borrow_mut().insert(table.clone(), v);
                        self.hwm_key.borrow_mut().insert(table.clone(), key);
                    }
                }
                Some("colgen") if values.len() >= 3 => {
                    if let (Value::Text(table), Some(v)) = (&values[1], as_int(&values[2])) {
                        self.colgen.borrow_mut().insert(table.clone(), v);
                        self.colgen_key.borrow_mut().insert(table.clone(), key);
                    }
                }
                _ => {}
            }
        }

        ddl_rows.sort_by_key(|(seq, _)| *seq);
        let dedup_safe = !ddl_rows.iter().any(|(_, text)| ddl_is_destructive(text));
        let mut seen_ddl: std::collections::HashSet<String> = std::collections::HashSet::new();
        for (_seq, text) in ddl_rows {
            if dedup_safe && !seen_ddl.insert(text.clone()) {
                continue;
            }
            let stmt = crate::parser::parse(&text)?;
            if let Err(e) = catalog.apply_ddl(&stmt) {
                if e.to_string().starts_with("duplicate column name") {
                    continue;
                }
                return Err(e);
            }
        }

        for (table, root) in root_rows {
            root_map.insert(table.clone(), root);
            catalog.set_rootpage(&table, i64::from(root));
            self.colgen.borrow_mut().entry(table).or_insert(0);
        }
        let stale: Vec<String> = root_map
            .keys()
            .filter(|name| catalog.get(name).is_err())
            .cloned()
            .collect();
        for name in stale {
            root_map.remove(&name);
        }
        Ok(())
    }

    pub fn compact_ddl_history(&self, store: &Store) -> Result<usize> {
        let raw = store.tree(META_TABLE_PAGE).full_scan().map_err(store_err)?;
        let mut ddl_rows: Vec<(i64, i64, String)> = Vec::new();
        for (key, payload) in &raw {
            let (values, _) = decode_record(payload, 0).map_err(store_err)?;
            if row_kind(&values) == Some("ddl") && values.len() >= 3 {
                if let (Some(seq), Value::Text(text)) = (as_int(&values[1]), &values[2]) {
                    ddl_rows.push((seq, *key, text.clone()));
                }
            }
        }
        if ddl_rows.iter().any(|(_, _, text)| ddl_is_destructive(text)) {
            return Ok(0);
        }
        ddl_rows.sort_by_key(|(seq, _, _)| *seq);
        let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let doomed: Vec<i64> = ddl_rows
            .iter()
            .filter(|(_, _, text)| !seen.insert(text.as_str()))
            .map(|(_, key, _)| *key)
            .collect();
        if doomed.is_empty() {
            return Ok(0);
        }
        store.begin_write().map_err(store_err)?;
        for key in &doomed {
            if let Err(e) = store.tree(META_TABLE_PAGE).delete(*key) {
                let _ = store.rollback();
                return Err(store_err(e));
            }
        }
        store.commit().map_err(store_err)?;
        Ok(doomed.len())
    }

    pub fn next_vec_label(&self, store: &Store, table: &str) -> Result<i64> {
        self.bump_vec_label(store, table, true)
    }

    pub fn next_vec_label_in_txn(&self, store: &Store, table: &str) -> Result<i64> {
        self.bump_vec_label(store, table, false)
    }

    fn bump_vec_label(&self, store: &Store, table: &str, own_txn: bool) -> Result<i64> {
        let current = *self.hwm.borrow().get(table).unwrap_or(&0);
        let next = current + 1;
        let existing_key = self.hwm_key.borrow().get(table).copied();

        let payload = encode_record(&[
            Value::Text("hwm".to_string()),
            Value::Text(table.to_string()),
            Value::Int(next),
        ]);
        let key = match existing_key {
            Some(k) => k,
            None => self.next_key(store)?,
        };
        if own_txn {
            store.begin_write().map_err(store_err)?;
        }
        store
            .tree(META_TABLE_PAGE)
            .insert(key, &payload)
            .map_err(store_err)?;
        if own_txn {
            store.commit().map_err(store_err)?;
        }

        self.hwm.borrow_mut().insert(table.to_string(), next);
        self.hwm_key.borrow_mut().insert(table.to_string(), key);
        Ok(next)
    }

    pub fn set_vec_label_hwm(&self, store: &Store, table: &str, value: i64) -> Result<()> {
        if !self.hwm.borrow().contains_key(table) {
            self.load_hwm_from_disk(store, table)?;
        }
        let current = *self.hwm.borrow().get(table).unwrap_or(&0);
        if value <= current {
            return Ok(());
        }
        let existing_key = self.hwm_key.borrow().get(table).copied();
        let payload = encode_record(&[
            Value::Text("hwm".to_string()),
            Value::Text(table.to_string()),
            Value::Int(value),
        ]);
        let key = match existing_key {
            Some(k) => k,
            None => self.next_key(store)?,
        };
        store.begin_write().map_err(store_err)?;
        store
            .tree(META_TABLE_PAGE)
            .insert(key, &payload)
            .map_err(store_err)?;
        store.commit().map_err(store_err)?;

        self.hwm.borrow_mut().insert(table.to_string(), value);
        self.hwm_key.borrow_mut().insert(table.to_string(), key);
        Ok(())
    }

    fn load_hwm_from_disk(&self, store: &Store, table: &str) -> Result<()> {
        let raw = store.tree(META_TABLE_PAGE).full_scan().map_err(store_err)?;
        for (key, payload) in raw {
            let (values, _) = decode_record(&payload, 0).map_err(store_err)?;
            if values.len() >= 3
                && row_kind(&values) == Some("hwm")
                && matches!(&values[1], Value::Text(t) if t == table)
            {
                if let Some(v) = as_int(&values[2]) {
                    self.hwm.borrow_mut().insert(table.to_string(), v);
                    self.hwm_key.borrow_mut().insert(table.to_string(), key);
                }
            }
        }
        Ok(())
    }

    /// The mirror must never sit BELOW the committed value, so a table not yet seen by this
    /// handle is seeded from disk first (mirroring [`Self::load_hwm_from_disk`]).
    pub fn bump_col_generation(&self, store: &Store, table: &str) -> Result<i64> {
        if !self.colgen.borrow().contains_key(table) {
            self.load_col_generation_from_disk(store, table)?;
        }
        let current = *self.colgen.borrow().get(table).unwrap_or(&0);
        let next = current + 1;
        let existing_key = self.colgen_key.borrow().get(table).copied();

        let payload = encode_record(&[
            Value::Text("colgen".to_string()),
            Value::Text(table.to_string()),
            Value::Int(next),
        ]);
        let key = match existing_key {
            Some(k) => k,
            None => self.next_key(store)?,
        };
        store
            .tree(META_TABLE_PAGE)
            .insert(key, &payload)
            .map_err(store_err)?;

        self.colgen.borrow_mut().insert(table.to_string(), next);
        self.colgen_key.borrow_mut().insert(table.to_string(), key);
        Ok(next)
    }

    pub fn col_generation(&self, store: &Store, table: &str) -> Result<i64> {
        if !self.colgen.borrow().contains_key(table) {
            self.load_col_generation_from_disk(store, table)?;
        }
        Ok(*self.colgen.borrow().get(table).unwrap_or(&0))
    }

    fn load_col_generation_from_disk(&self, store: &Store, table: &str) -> Result<()> {
        let raw = store.tree(META_TABLE_PAGE).full_scan().map_err(store_err)?;
        let mut found = false;
        for (key, payload) in raw {
            let (values, _) = decode_record(&payload, 0).map_err(store_err)?;
            if values.len() >= 3
                && row_kind(&values) == Some("colgen")
                && matches!(&values[1], Value::Text(t) if t == table)
            {
                if let Some(v) = as_int(&values[2]) {
                    self.colgen.borrow_mut().insert(table.to_string(), v);
                    self.colgen_key.borrow_mut().insert(table.to_string(), key);
                    found = true;
                }
            }
        }
        if !found {
            self.colgen.borrow_mut().insert(table.to_string(), 0);
        }
        Ok(())
    }
}

fn ddl_is_destructive(text: &str) -> bool {
    let upper = text.trim_start().to_ascii_uppercase();
    let squished: String = upper.split_whitespace().collect::<Vec<_>>().join(" ");
    squished.starts_with("DROP ")
        || (squished.starts_with("ALTER TABLE")
            && (squished.contains(" DROP ") || squished.contains(" RENAME ")))
}

fn next_ddl_seq(rows: &[Vec<Value>]) -> i64 {
    rows.iter()
        .filter(|r| r.first() == Some(&Value::Text("ddl".to_string())))
        .filter_map(|r| r.get(1).and_then(as_int))
        .max()
        .map_or(0, |m| m + 1)
}

fn row_kind(values: &[Value]) -> Option<&str> {
    match values.first() {
        Some(Value::Text(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn as_int(value: &Value) -> Option<i64> {
    match value {
        Value::Int(v) => Some(*v),
        _ => None,
    }
}

fn extract_table_name(ddl: &str) -> Result<String> {
    let tokens = tokenize(ddl)?;
    let mut i = 0;
    let val = |t: &Token| match t {
        Token::Keyword(s) | Token::Ident(s) => s.clone(),
        _ => String::new(),
    };
    let up = |t: &Token| val(t).to_ascii_uppercase();

    if i >= tokens.len() || up(&tokens[i]) != "CREATE" {
        return Err(EngineError::parse(format!(
            "cannot extract table name from DDL: {ddl:?}"
        )));
    }
    i += 1;
    if i >= tokens.len() || up(&tokens[i]) != "TABLE" {
        return Err(EngineError::parse(format!(
            "cannot extract table name from DDL: {ddl:?}"
        )));
    }
    i += 1;
    if i + 2 < tokens.len()
        && up(&tokens[i]) == "IF"
        && up(&tokens[i + 1]) == "NOT"
        && up(&tokens[i + 2]) == "EXISTS"
    {
        i += 3;
    }
    let name = tokens.get(i).map(val).unwrap_or_default();
    if name.is_empty() {
        return Err(EngineError::parse(format!(
            "cannot extract table name from DDL: {ddl:?}"
        )));
    }
    Ok(name)
}

fn ddl_has_if_not_exists(ddl: &str) -> Result<bool> {
    let tokens = tokenize(ddl)?;
    let up = |t: &Token| match t {
        Token::Keyword(s) | Token::Ident(s) => s.to_ascii_uppercase(),
        _ => String::new(),
    };
    let mut i = 0;
    if i >= tokens.len() || up(&tokens[i]) != "CREATE" {
        return Ok(false);
    }
    i += 1;
    if i < tokens.len() && matches!(up(&tokens[i]).as_str(), "TEMP" | "TEMPORARY") {
        i += 1;
    }
    if i >= tokens.len() || up(&tokens[i]) != "TABLE" {
        return Ok(false);
    }
    i += 1;
    Ok(i + 2 < tokens.len()
        && up(&tokens[i]) == "IF"
        && up(&tokens[i + 1]) == "NOT"
        && up(&tokens[i + 2]) == "EXISTS")
}

fn store_err(e: lillibrain::StoreError) -> EngineError {
    EngineError::parse(format!("meta-table storage error: {e}"))
}

#[cfg(test)]
mod ddl_history_tests {
    use super::{MetaTable, META_TABLE_PAGE};
    use crate::catalog::Catalog;
    use crate::exec::TxnScope;
    use lillibrain::Store;
    use std::collections::BTreeMap;

    fn open_store() -> (tempfile::TempDir, Store) {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("m.lilli")).unwrap();
        (dir, store)
    }

    fn ddl_row_count(store: &Store) -> usize {
        store
            .tree(META_TABLE_PAGE)
            .full_scan()
            .unwrap()
            .iter()
            .filter(|(_, p)| {
                let (values, _) = lillibrain::decode_record(p, 0).unwrap();
                matches!(values.first(), Some(lillibrain::Value::Text(t)) if t == "ddl")
            })
            .count()
    }

    #[test]
    fn compaction_keeps_first_occurrence_and_replay_matches() {
        let (_dir, store) = open_store();
        let meta = MetaTable::open(&store).unwrap();
        let mut catalog = Catalog::default();
        let mut root_map = BTreeMap::new();
        meta.create_table_scoped(
            &store,
            &mut catalog,
            &mut root_map,
            "CREATE TABLE t (a TEXT)",
            TxnScope::Own,
        )
        .unwrap();
        let idx = "CREATE INDEX IF NOT EXISTS ix_a ON t (a)";
        for _ in 0..5 {
            meta.record_ddl(&store, idx, TxnScope::Own).unwrap();
        }
        assert_eq!(ddl_row_count(&store), 6);

        let removed = meta.compact_ddl_history(&store).unwrap();
        assert_eq!(removed, 4);
        assert_eq!(ddl_row_count(&store), 2);
        assert_eq!(meta.compact_ddl_history(&store).unwrap(), 0, "idempotent");

        let meta2 = MetaTable::open(&store).unwrap();
        let mut catalog2 = Catalog::default();
        let mut root_map2 = BTreeMap::new();
        meta2.replay(&store, &mut catalog2, &mut root_map2).unwrap();
        assert!(catalog2.has_index("t", "ix_a"));
        assert!(root_map2.contains_key("t"));
    }

    #[test]
    fn destructive_history_disables_dedup_and_compaction() {
        let (_dir, store) = open_store();
        let meta = MetaTable::open(&store).unwrap();
        let mut catalog = Catalog::default();
        let mut root_map = BTreeMap::new();
        meta.create_table_scoped(
            &store,
            &mut catalog,
            &mut root_map,
            "CREATE TABLE t (a TEXT)",
            TxnScope::Own,
        )
        .unwrap();
        meta.record_ddl(&store, "DROP TABLE t", TxnScope::Own)
            .unwrap();
        meta.record_ddl(&store, "CREATE TABLE t (a TEXT)", TxnScope::Own)
            .unwrap();

        let before = ddl_row_count(&store);
        assert_eq!(
            meta.compact_ddl_history(&store).unwrap(),
            0,
            "a history holding destructive DDL must refuse compaction"
        );
        assert_eq!(ddl_row_count(&store), before);

        let meta2 = MetaTable::open(&store).unwrap();
        let mut catalog2 = Catalog::default();
        let mut root_map2 = BTreeMap::new();
        meta2.replay(&store, &mut catalog2, &mut root_map2).unwrap();
        assert!(
            catalog2.get("t").is_ok(),
            "text-dedup must not erase a table re-created after a DROP"
        );
    }

    #[test]
    fn post_compaction_seq_never_collides() {
        let (_dir, store) = open_store();
        let meta = MetaTable::open(&store).unwrap();
        let mut catalog = Catalog::default();
        let mut root_map = BTreeMap::new();
        meta.create_table_scoped(
            &store,
            &mut catalog,
            &mut root_map,
            "CREATE TABLE t (a TEXT)",
            TxnScope::Own,
        )
        .unwrap();
        for _ in 0..4 {
            meta.record_ddl(
                &store,
                "CREATE INDEX IF NOT EXISTS ix_a ON t (a)",
                TxnScope::Own,
            )
            .unwrap();
        }
        meta.record_ddl(
            &store,
            "CREATE INDEX IF NOT EXISTS ix_b ON t (a)",
            TxnScope::Own,
        )
        .unwrap();
        meta.compact_ddl_history(&store).unwrap();
        meta.record_ddl(
            &store,
            "CREATE INDEX IF NOT EXISTS ix_c ON t (a)",
            TxnScope::Own,
        )
        .unwrap();
        let meta2 = MetaTable::open(&store).unwrap();
        let mut catalog2 = Catalog::default();
        let mut root_map2 = BTreeMap::new();
        meta2.replay(&store, &mut catalog2, &mut root_map2).unwrap();
        for ix in ["ix_a", "ix_b", "ix_c"] {
            assert!(catalog2.has_index("t", ix), "{ix} must survive replay");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ddl_has_if_not_exists;

    #[test]
    fn if_not_exists_detected_only_at_the_anchored_clause_position() {
        assert!(ddl_has_if_not_exists("CREATE TABLE IF NOT EXISTS t ( id TEXT )").unwrap());
        assert!(
            ddl_has_if_not_exists("create table if not exists t ( id TEXT )").unwrap(),
            "the clause is case-insensitive"
        );
        assert!(ddl_has_if_not_exists("CREATE TEMP TABLE IF NOT EXISTS t ( id TEXT )").unwrap());
        assert!(
            ddl_has_if_not_exists("CREATE TEMPORARY TABLE IF NOT EXISTS t ( id TEXT )").unwrap()
        );

        assert!(!ddl_has_if_not_exists("CREATE TABLE t ( id TEXT )").unwrap());

        assert!(
            !ddl_has_if_not_exists("CREATE INDEX IF NOT EXISTS ix ON t ( c )").unwrap(),
            "an IF NOT EXISTS run outside the CREATE TABLE anchor must not false-trigger"
        );
        assert!(
            !ddl_has_if_not_exists("DROP TABLE IF NOT EXISTS t").unwrap(),
            "the clause is detected only after CREATE TABLE, not any DDL verb"
        );
    }
}
