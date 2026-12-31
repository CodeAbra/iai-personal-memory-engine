use std::collections::{BTreeMap, HashMap};

use lillibrain::{Store, Value};

use crate::ast::Stmt;
use crate::catalog::Catalog;
use crate::error::{EngineError, Result};
use crate::exec::{
    execute_delete, execute_insert, execute_insert_many, execute_select, execute_update,
    ColIndex, ConflictIndex, IdIndex, OrderedColIndex, TxnScope, WriteOutcome,
};
use crate::meta::MetaTable;
use crate::parser::parse;
use crate::plan::{plan_select, ScanType};

pub const READONLY_WRITE_ERR: &str = "attempt to write a readonly database";

const PARSE_CACHE_CAP: usize = 256;

const COL_INDEX_SIDECAR_NAME: &str = "records.colindex";

const COL_INDEX_FORMAT_VERSION: u32 = 3;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PersistedColIndexes {
    pub format_version: u32,
    pub tables: Vec<PersistedTableIndex>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PersistedTableIndex {
    pub table: String,
    pub columns: Vec<String>,
    pub generation: i64,
    pub row_count: u64,
    pub index: ColIndex,
    #[serde(default)]
    pub id_index: IdIndex,
    #[serde(default)]
    pub ordered_index: OrderedColIndex,
}

#[derive(Debug, Clone, Default)]
pub struct IndexSnapshot {
    tables: Vec<(String, i64, ColIndex, IdIndex, OrderedColIndex)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnDesc {
    pub name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub values: Vec<Value>,
    pub columns: std::sync::Arc<Vec<String>>,
}

impl Row {
    pub fn get_index(&self, i: usize) -> Option<&Value> {
        self.values.get(i)
    }

    pub fn get_name(&self, name: &str) -> Option<&Value> {
        self.columns
            .iter()
            .position(|c| c == name)
            .and_then(|i| self.values.get(i))
    }
}

#[derive(Debug, Clone)]
pub struct CursorState {
    columns: std::sync::Arc<Vec<String>>,
    rows: Vec<Row>,
    pos: usize,
    pub lastrowid: Option<i64>,
    pub rowcount: i64,
}

impl CursorState {
    pub fn empty() -> CursorState {
        CursorState {
            columns: std::sync::Arc::new(Vec::new()),
            rows: Vec::new(),
            pos: 0,
            lastrowid: None,
            rowcount: -1,
        }
    }

    fn from_rows(columns: Vec<String>, value_rows: Vec<Vec<Value>>) -> CursorState {
        let cols = std::sync::Arc::new(columns);
        let rows = value_rows
            .into_iter()
            .map(|values| Row {
                values,
                columns: std::sync::Arc::clone(&cols),
            })
            .collect();
        CursorState {
            columns: cols,
            rows,
            pos: 0,
            lastrowid: None,
            rowcount: -1,
        }
    }

    pub fn query_only_report(value: bool) -> CursorState {
        CursorState::from_rows(
            vec!["query_only".to_string()],
            vec![vec![Value::Int(i64::from(value))]],
        )
    }

    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    pub fn description(&self) -> Vec<ColumnDesc> {
        self.columns
            .iter()
            .map(|name| ColumnDesc { name: name.clone() })
            .collect()
    }

    pub fn fetchone(&mut self) -> Option<Row> {
        if self.pos >= self.rows.len() {
            return None;
        }
        let row = self.rows[self.pos].clone();
        self.pos += 1;
        Some(row)
    }

    pub fn fetchall(&mut self) -> Vec<Row> {
        let out = self.rows[self.pos..].to_vec();
        self.pos = self.rows.len();
        out
    }

    pub fn fetchmany(&mut self, size: usize) -> Vec<Row> {
        let end = (self.pos + size).min(self.rows.len());
        let out = self.rows[self.pos..end].to_vec();
        self.pos = end;
        out
    }
}

pub struct Connection {
    store: Store,
    meta: MetaTable,
    catalog: Catalog,
    root_map: BTreeMap<String, u32>,
    in_transaction: bool,
    /// ROLLBACK always clears unconditionally (reverted rows must never survive in the
    /// cache regardless of error state).
    txn_tainted: bool,
    query_only: bool,
    is_readonly_mount: bool,
    busy_timeout: i64,
    id_caches: HashMap<String, IdIndex>,
    conflict_caches: HashMap<String, ConflictIndex>,
    col_caches: HashMap<String, ColIndex>,
    ordered_caches: HashMap<String, OrderedColIndex>,
    bare_count_cache: HashMap<String, (i64, i64)>,
    filtered_count_cache: HashMap<(String, String), (i64, i64, i64)>,
    /// Do not merge the two counters: `col_generation` also fences RO index adoption, which
    /// must not re-adopt on every non-indexed UPDATE.
    content_generation: HashMap<String, i64>,
    parse_cache: HashMap<String, Stmt>,
    #[cfg(test)]
    pub(crate) post_walk_hook: Option<Box<dyn FnMut(&mut Connection) + Send>>,
}

impl Connection {
    fn catalog_ordered_index_column(
        &self,
        table: &str,
        query_order_col: Option<&str>,
    ) -> Option<String> {
        let target = query_order_col?;
        let cols = self.catalog.indexed_columns(table);
        cols.into_iter()
            .find(|(col, is_partial)| !is_partial && col == target)
            .map(|(col, _)| col)
    }

    fn catalog_col_index_columns(&self, table: &str) -> Vec<String> {
        catalog_col_index_columns(&self.catalog, table)
    }

    pub fn open(path: &str, _embed_dim: i64) -> Result<Connection> {
        let store = Store::open(path).map_err(open_err)?;
        Self::from_store(store, false)
    }

    /// The caller must read a checkpointed store (the maintenance pass checkpoints the WAL
    /// before spawning the reader).
    pub fn open_read_only(path: &str, _embed_dim: i64) -> Result<Connection> {
        let store = Store::open_read_only(path).map_err(open_err)?;
        Self::from_store(store, true)
    }

    fn from_store(store: Store, read_only: bool) -> Result<Connection> {
        let meta = MetaTable::open(&store)?;
        let mut catalog = Catalog::new();
        let mut root_map: BTreeMap<String, u32> = BTreeMap::new();
        meta.replay(&store, &mut catalog, &mut root_map)?;
        let (mut col_caches, mut id_caches, mut ordered_caches) =
            load_col_indexes(&store, &meta, &catalog, &root_map);
        if !read_only {
            for idx in col_caches.values_mut() {
                idx.unshare();
            }
            for idx in id_caches.values_mut() {
                idx.unshare();
            }
            for idx in ordered_caches.values_mut() {
                idx.unshare();
            }
        }
        let mut conn = Connection {
            store,
            meta,
            catalog,
            root_map,
            in_transaction: false,
            txn_tainted: false,
            query_only: read_only,
            is_readonly_mount: read_only,
            busy_timeout: 0,
            id_caches,
            conflict_caches: HashMap::new(),
            col_caches,
            ordered_caches,
            bare_count_cache: HashMap::new(),
            filtered_count_cache: HashMap::new(),
            content_generation: HashMap::new(),
            parse_cache: HashMap::new(),
            #[cfg(test)]
            post_walk_hook: None,
        };
        if read_only {
            conn.adopt_from_built_cache_or_demand();
        }
        Ok(conn)
    }

    fn adopt_from_built_cache_or_demand(&mut self) {
        let cache = built_index_cache();
        let tables: Vec<String> = self.root_map.keys().cloned().collect();
        for table in tables {
            let cols = catalog_col_index_columns(&self.catalog, &table);
            if cols.is_empty() {
                continue;
            }
            let col_built = self
                .col_caches
                .get(&table)
                .map(|c| c.is_built())
                .unwrap_or(false);
            let id_built = self
                .id_caches
                .get(&table)
                .map(|i| i.is_built())
                .unwrap_or(false);
            let ordered_built = self
                .ordered_caches
                .get(&table)
                .map(|o| o.is_built())
                .unwrap_or(false);
            let count_known = self.bare_count_cache.contains_key(&table);
            if !col_built || !id_built || !ordered_built || !count_known {
                let Ok(generation) = self.meta.col_generation(&self.store, &table) else {
                    continue;
                };
                let key = (self.store.path().to_path_buf(), table.clone(), generation);
                if let Ok(guard) = cache.lock() {
                    if let Some((cidx, iidx, row_count, oidx)) = guard.get(&key) {
                        if !col_built && same_column_set(&cols, cidx.columns()) {
                            self.col_caches.insert(table.clone(), cidx.clone());
                        }
                        if !id_built && iidx.is_built() {
                            self.id_caches.insert(table.clone(), iidx.clone());
                        }
                        if !ordered_built {
                            if let Some(oidx) = oidx {
                                let still_declared = self
                                    .catalog
                                    .indexed_columns(&table)
                                    .into_iter()
                                    .any(|(col, is_partial)| !is_partial && col == oidx.column());
                                if oidx.is_built() && still_declared {
                                    self.ordered_caches.insert(table.clone(), oidx.clone());
                                }
                            }
                        }
                        if let Some(count) = row_count {
                            let gen_still = self
                                .meta
                                .col_generation(&self.store, &table)
                                .map(|g| g == generation)
                                .unwrap_or(false);
                            if gen_still {
                                self.bare_count_cache
                                    .insert(table.clone(), (generation, *count));
                            }
                        }
                    }
                }
            }
            record_ro_index_demand(self.store.path(), &table);
        }
    }

    pub fn refresh_read_view(&mut self) -> Result<bool> {
        if !self.is_readonly_mount {
            return Err(EngineError::parse(
                "refresh_read_view: connection is not read-only".to_string(),
            ));
        }
        let mut pre_generations: HashMap<String, i64> = HashMap::new();
        for table in self.root_map.keys() {
            if let Ok(g) = self.meta.col_generation(&self.store, table) {
                pre_generations.insert(table.clone(), g);
            }
        }
        if !self.store.refresh_read_only().map_err(EngineError::from)? {
            return Ok(false);
        }
        self.meta = MetaTable::open(&self.store)?;
        let mut catalog = Catalog::new();
        let mut root_map: BTreeMap<String, u32> = BTreeMap::new();
        self.meta.replay(&self.store, &mut catalog, &mut root_map)?;
        self.catalog = catalog;
        self.root_map = root_map;
        self.bare_count_cache.clear();
        self.filtered_count_cache.clear();
        let live_tables: std::collections::HashSet<String> =
            self.root_map.keys().cloned().collect();
        let mut stale: Vec<String> = Vec::new();
        for table in &live_tables {
            if catalog_col_index_columns(&self.catalog, table).is_empty() {
                stale.push(table.clone());
                continue;
            }
            match (
                pre_generations.get(table),
                self.meta.col_generation(&self.store, table),
            ) {
                (Some(before), Ok(now)) if *before == now => {}
                _ => stale.push(table.clone()),
            }
        }
        for table in &stale {
            self.col_caches.remove(table);
            self.id_caches.remove(table);
            self.ordered_caches.remove(table);
        }
        self.col_caches.retain(|t, _| live_tables.contains(t));
        self.id_caches.retain(|t, _| live_tables.contains(t));
        self.ordered_caches.retain(|t, _| live_tables.contains(t));
        self.adopt_from_built_cache_or_demand();
        Ok(true)
    }

    fn publish_indexes_on_demand(&mut self) {
        let demanded: Vec<String> = self
            .root_map
            .keys()
            .filter(|table| !catalog_col_index_columns(&self.catalog, table).is_empty())
            .filter(|table| ro_index_demand_active(self.store.path(), table))
            .cloned()
            .collect();
        for table in demanded {
            let warm_republish = !self.read_model_needs_build(&table);
            if warm_republish || ro_index_commit_spacing_allows(self.store.path(), &table) {
                if self.ensure_read_model_built(&table).is_err() {
                    continue;
                }
                self.maybe_publish_built_indexes(&table);
                clear_publish_pending(self.store.path(), &table);
            } else {
                record_publish_pending(self.store.path(), &table);
            }
        }
    }

    fn read_model_needs_build(&self, table: &str) -> bool {
        let col_built = self
            .col_caches
            .get(table)
            .map(|c| c.is_built())
            .unwrap_or(false);
        if !col_built {
            return true;
        }
        if let Ok(col_names) = self.catalog.column_names(table) {
            if col_names.iter().any(|c| c == "id") {
                let id_built = self
                    .id_caches
                    .get(table)
                    .map(|i| i.is_built())
                    .unwrap_or(false);
                if !id_built {
                    return true;
                }
            }
        }
        if let Some(demanded_col) = ro_ordered_demand_column(self.store.path(), table) {
            let ordered_built = self
                .ordered_caches
                .get(table)
                .map(|o| o.column() == demanded_col && o.is_built())
                .unwrap_or(false);
            if !ordered_built {
                return true;
            }
        }
        false
    }

    /// Must not run inside an open transaction — the built index would include uncommitted
    /// rows.
    fn ensure_read_model_built(&mut self, table: &str) -> Result<()> {
        if self.in_transaction || self.is_readonly_mount {
            return Ok(());
        }
        let Some(root) = self.root_map.get(table).copied() else {
            return Ok(());
        };
        let cols = catalog_col_index_columns(&self.catalog, table);
        if cols.is_empty() {
            return Ok(());
        }
        let col_names = self.catalog.column_names(table)?;
        let tree = self.store.tree(root);
        {
            let entry = self
                .col_caches
                .entry(table.to_string())
                .or_insert_with(|| ColIndex::new(cols));
            entry.ensure_built(&tree, &col_names)?;
        }
        if col_names.iter().any(|c| c == "id") {
            let id_entry = self.id_caches.entry(table.to_string()).or_default();
            id_entry.ensure_built(&tree, &col_names)?;
        }
        if let Some(demanded_col) = ro_ordered_demand_column(self.store.path(), table) {
            let entry = self
                .ordered_caches
                .entry(table.to_string())
                .or_insert_with(|| OrderedColIndex::new(demanded_col.clone()));
            if entry.column() != demanded_col {
                *entry = OrderedColIndex::new(demanded_col);
            }
            entry.ensure_built(&tree, &col_names)?;
        } else if let Some(ordered_entry) = self.ordered_caches.get_mut(table) {
            ordered_entry.ensure_built(&tree, &col_names)?;
        }
        Ok(())
    }

    pub fn publish_read_models(&mut self) -> Result<()> {
        if self.is_readonly_mount {
            return Err(EngineError::parse(
                "publish_read_models: connection is not read-write".to_string(),
            ));
        }
        if self.in_transaction {
            return Err(EngineError::parse(
                "publish_read_models: cannot run inside an open transaction".to_string(),
            ));
        }
        let tables: Vec<String> = self
            .root_map
            .keys()
            .filter(|table| !catalog_col_index_columns(&self.catalog, table).is_empty())
            .cloned()
            .collect();
        for table in tables {
            self.ensure_read_model_built(&table)?;
            self.maybe_publish_built_indexes(&table);
        }
        Ok(())
    }

    /// Must not run inside an open transaction — the in-memory indexes may then include
    /// uncommitted rows, which must never leak into another connection's view.
    fn flush_suppressed_publishes(&mut self) {
        if self.is_readonly_mount || self.in_transaction {
            return;
        }
        let tables = publish_pending_for(self.store.path());
        for table in tables {
            if !ro_index_demand_active(self.store.path(), &table) {
                clear_publish_pending(self.store.path(), &table);
                continue;
            }
            if ro_index_publish_allowed(self.store.path(), &table) {
                if self.ensure_read_model_built(&table).is_err() {
                    continue;
                }
                self.maybe_publish_built_indexes(&table);
                clear_publish_pending(self.store.path(), &table);
            }
        }
    }

    pub fn col_index_ready(&self, table: &str) -> bool {
        self.col_caches
            .get(table)
            .map(|c| c.is_built())
            .unwrap_or(false)
    }

    pub fn id_index_ready(&self, table: &str) -> bool {
        self.id_caches
            .get(table)
            .map(|i| i.is_built())
            .unwrap_or(false)
    }

    fn maybe_publish_built_indexes(&self, table: &str) {
        let cidx_built = self
            .col_caches
            .get(table)
            .map(|c| c.is_built())
            .unwrap_or(false);
        let iidx_built = self
            .id_caches
            .get(table)
            .map(|i| i.is_built())
            .unwrap_or(false);
        let oidx_built = self
            .ordered_caches
            .get(table)
            .map(|o| o.is_built())
            .unwrap_or(false);
        if !cidx_built && !iidx_built && !oidx_built {
            return;
        }
        let Ok(generation) = self.meta.col_generation(&self.store, table) else {
            return;
        };
        let row_count: Option<i64> = if !self.is_readonly_mount {
            let counted = self
                .root_map
                .get(table)
                .and_then(|root| self.store.tree(*root).count_cells().ok())
                .map(|c| c as i64);
            match self.meta.col_generation(&self.store, table) {
                Ok(gen_after) if gen_after == generation => counted,
                _ => None,
            }
        } else {
            self.bare_count_cache
                .get(table)
                .and_then(|(g, c)| (*g == generation).then_some(*c))
        };
        let key = (
            self.store.path().to_path_buf(),
            table.to_string(),
            generation,
        );
        let new_cidx = self
            .col_caches
            .get(table)
            .cloned()
            .unwrap_or_else(|| ColIndex::new(Vec::new()));
        let new_iidx = self.id_caches.get(table).cloned().unwrap_or_default();
        let new_oidx = self.ordered_caches.get(table).cloned();

        let cache = built_index_cache();
        if let Ok(mut guard) = cache.lock() {
            let existing = guard.get(&key).cloned();
            let (merged_cidx, merged_iidx, merged_count, merged_oidx) = match &existing {
                Some((ex_cidx, ex_iidx, ex_count, ex_oidx)) => {
                    let m_cidx = if new_cidx.is_built() || !ex_cidx.is_built() {
                        new_cidx.clone()
                    } else {
                        ex_cidx.clone()
                    };
                    let m_iidx = if new_iidx.is_built() || !ex_iidx.is_built() {
                        new_iidx.clone()
                    } else {
                        ex_iidx.clone()
                    };
                    let m_count = row_count.or(*ex_count);
                    let m_oidx = match (&new_oidx, ex_oidx) {
                        (Some(n), _) if n.is_built() => Some(n.clone()),
                        (_, Some(e)) if e.is_built() => Some(e.clone()),
                        (Some(n), _) => Some(n.clone()),
                        (None, existing_o) => existing_o.clone(),
                    };
                    (m_cidx, m_iidx, m_count, m_oidx)
                }
                None => (new_cidx.clone(), new_iidx.clone(), row_count, new_oidx.clone()),
            };
            let unchanged = existing
                .as_ref()
                .map(|(ec, ei, ecnt, eo)| {
                    ec.is_built() == merged_cidx.is_built()
                        && ei.is_built() == merged_iidx.is_built()
                        && ecnt.is_some() == merged_count.is_some()
                        && eo.as_ref().map(|o| (o.is_built(), o.column()))
                            == merged_oidx.as_ref().map(|o| (o.is_built(), o.column()))
                })
                .unwrap_or(false);
            if unchanged {
                return;
            }
            if existing.is_none() && guard.len() >= BUILT_INDEX_CACHE_CAP {
                guard.clear();
            }
            guard.insert(key, (merged_cidx, merged_iidx, merged_count, merged_oidx));
        }
    }

    /// Returns an EMPTY snapshot while a transaction is open: the in-memory indexes may
    /// then include uncommitted rows, which must never leak into another connection's view.
    pub fn export_built_indexes(&self) -> IndexSnapshot {
        let mut tables = Vec::new();
        if self.in_transaction {
            return IndexSnapshot { tables };
        }
        for (table, cidx) in &self.col_caches {
            if !cidx.is_built() {
                continue;
            }
            let Ok(generation) = self.meta.col_generation(&self.store, table) else {
                continue;
            };
            let iidx = self.id_caches.get(table).cloned().unwrap_or_default();
            let oidx = self.ordered_caches.get(table).cloned().unwrap_or_default();
            tables.push((table.clone(), generation, cidx.clone(), iidx, oidx));
        }
        IndexSnapshot { tables }
    }

    pub fn adopt_built_indexes(&mut self, snapshot: &IndexSnapshot) {
        for (table, generation, cidx, iidx, oidx) in &snapshot.tables {
            let already_built = self
                .col_caches
                .get(table)
                .map(|c| c.is_built())
                .unwrap_or(false);
            if already_built {
                continue;
            }
            let cols = catalog_col_index_columns(&self.catalog, table);
            if cols.is_empty() || !same_column_set(&cols, cidx.columns()) {
                continue;
            }
            let Ok(current) = self.meta.col_generation(&self.store, table) else {
                continue;
            };
            if current != *generation {
                continue;
            }
            self.col_caches.insert(table.clone(), cidx.clone());
            if iidx.is_built()
                && !self
                    .id_caches
                    .get(table)
                    .map(|i| i.is_built())
                    .unwrap_or(false)
            {
                self.id_caches.insert(table.clone(), iidx.clone());
            }
            if oidx.is_built()
                && !self
                    .ordered_caches
                    .get(table)
                    .map(|o| o.is_built())
                    .unwrap_or(false)
            {
                self.ordered_caches.insert(table.clone(), oidx.clone());
            }
        }
    }

    pub fn ordered_index_is_built(&self, table: &str) -> bool {
        self.ordered_caches
            .get(table)
            .map(|o| o.is_built())
            .unwrap_or(false)
    }

    fn parse_cached(&mut self, sql: &str) -> Result<Stmt> {
        if let Some(stmt) = self.parse_cache.get(sql) {
            return Ok(stmt.clone());
        }
        let stmt = parse(sql)?;
        if self.parse_cache.len() >= PARSE_CACHE_CAP {
            self.parse_cache.clear();
        }
        self.parse_cache.insert(sql.to_string(), stmt.clone());
        Ok(stmt)
    }

    pub fn in_transaction(&self) -> bool {
        self.in_transaction
    }

    pub fn full_scan_count(&self) -> u64 {
        self.store.full_scan_count()
    }

    pub fn reset_full_scan_count(&self) {
        self.store.reset_full_scan_count();
    }

    pub fn cells_visited_count(&self) -> u64 {
        self.store.cells_visited_count()
    }

    pub fn reset_cells_visited_count(&self) {
        self.store.reset_cells_visited_count();
    }

    pub fn set_vec_label_hwm(&self, table: &str, value: i64) -> Result<()> {
        self.meta.set_vec_label_hwm(&self.store, table, value)
    }

    pub fn persist_col_indexes(&mut self) -> Result<()> {
        if self.in_transaction {
            return Err(EngineError::parse(
                "persist_col_indexes: cannot persist while a transaction is open".to_string(),
            ));
        }
        if self.is_readonly_mount {
            return Ok(());
        }

        let mut tables: Vec<PersistedTableIndex> = Vec::new();
        let targets: Vec<(String, u32)> =
            self.root_map.iter().map(|(t, r)| (t.clone(), *r)).collect();
        for (table, root) in targets {
            let cols = self.catalog_col_index_columns(&table);
            if cols.is_empty() {
                continue;
            }
            let col_names = match self.catalog.column_names(&table) {
                Ok(names) => names,
                Err(_) => continue,
            };
            let tree = self.store.tree(root);
            let col_snapshot = {
                let entry = self
                    .col_caches
                    .entry(table.clone())
                    .or_insert_with(|| ColIndex::new(cols.clone()));
                entry.ensure_built(&tree, &col_names)?;
                entry.clone()
            };
            let id_snapshot = if col_names.iter().any(|c| c == "id") {
                let id_entry = self.id_caches.entry(table.clone()).or_default();
                id_entry.ensure_built(&tree, &col_names)?;
                id_entry.clone()
            } else {
                IdIndex::new()
            };
            let ordered_snapshot = self
                .ordered_caches
                .get(&table)
                .filter(|o| o.is_built())
                .cloned()
                .unwrap_or_default();
            let generation = self.meta.col_generation(&self.store, &table)?;
            let row_count = tree.count_cells().map_err(open_err)?;
            if self.meta.col_generation(&self.store, &table)? != generation {
                continue;
            }
            tables.push(PersistedTableIndex {
                table,
                columns: cols,
                generation,
                row_count,
                index: col_snapshot,
                id_index: id_snapshot,
                ordered_index: ordered_snapshot,
            });
        }

        let envelope = PersistedColIndexes {
            format_version: COL_INDEX_FORMAT_VERSION,
            tables,
        };
        let sidecar = col_index_sidecar_path(self.store.path());
        let tmp = sidecar.with_extension("colindex.tmp");
        let mut bytes: Vec<u8> = Vec::new();
        ciborium::ser::into_writer(&envelope, &mut bytes)
            .map_err(|e| EngineError::parse(format!("persist_col_indexes: encode error: {e}")))?;
        std::fs::write(&tmp, &bytes)
            .map_err(|e| EngineError::parse(format!("persist_col_indexes: write error: {e}")))?;
        std::fs::rename(&tmp, &sidecar)
            .map_err(|e| EngineError::parse(format!("persist_col_indexes: rename error: {e}")))?;
        Ok(())
    }

    fn bump_content_generation(&mut self, table: &str) {
        *self
            .content_generation
            .entry(table.to_string())
            .or_insert(0) += 1;
    }

    fn scope(&self) -> TxnScope {
        if self.in_transaction {
            TxnScope::Suppressed
        } else {
            TxnScope::Own
        }
    }

    pub fn execute(&mut self, sql: &str, params: Vec<Value>) -> Result<CursorState> {
        self.execute_inner(sql, params, None)
    }

    pub fn execute_named(
        &mut self,
        sql: &str,
        named: HashMap<String, Value>,
    ) -> Result<CursorState> {
        self.execute_inner(sql, Vec::new(), Some(named))
    }

    fn execute_inner(
        &mut self,
        sql: &str,
        params: Vec<Value>,
        named: Option<HashMap<String, Value>>,
    ) -> Result<CursorState> {
        let trimmed = sql.trim();
        let upper = trimmed.to_ascii_uppercase();

        self.flush_suppressed_publishes();

        if self.is_readonly_mount {
            self.store
                .pager()
                .revalidate_ro_snapshot_fence()
                .map_err(open_err)?;
        }

        if (self.is_readonly_mount || self.query_only) && is_write_sql(&upper) {
            return Err(EngineError::parse(READONLY_WRITE_ERR.to_string()));
        }

        if matches!(
            upper.as_str(),
            "BEGIN" | "BEGIN DEFERRED" | "BEGIN IMMEDIATE" | "BEGIN EXCLUSIVE"
        ) {
            if self.in_transaction {
                return Err(EngineError::parse(
                    "cannot start a transaction within a transaction".to_string(),
                ));
            }
            self.store.begin_write().map_err(open_err)?;
            self.in_transaction = true;
            self.txn_tainted = false;
            return Ok(CursorState::empty());
        }
        if upper == "COMMIT" {
            if !self.in_transaction {
                return Err(EngineError::parse(
                    "cannot commit - no transaction is active".to_string(),
                ));
            }
            self.store.commit().map_err(open_err)?;
            self.in_transaction = false;
            if self.txn_tainted {
                self.conflict_caches.clear();
                self.id_caches.clear();
                self.col_caches.clear();
                self.ordered_caches.clear();
                self.bare_count_cache.clear();
                self.filtered_count_cache.clear();
            } else {
                self.publish_indexes_on_demand();
            }
            self.txn_tainted = false;
            return Ok(CursorState::empty());
        }
        if upper == "ROLLBACK" {
            if !self.in_transaction {
                return Err(EngineError::parse(
                    "cannot rollback - no transaction is active".to_string(),
                ));
            }
            let result = self.store.rollback();
            self.in_transaction = false;
            self.txn_tainted = false;
            self.conflict_caches.clear();
            self.id_caches.clear();
            self.col_caches.clear();
            self.ordered_caches.clear();
            self.bare_count_cache.clear();
            self.filtered_count_cache.clear();
            result.map_err(open_err)?;
            return Ok(CursorState::empty());
        }

        let maint_head = upper
            .trim_end_matches(';')
            .trim_end()
            .split_whitespace()
            .next()
            .unwrap_or("");
        if matches!(maint_head, "VACUUM" | "ANALYZE" | "REINDEX") {
            if maint_head == "VACUUM" && !self.is_readonly_mount && !self.in_transaction {
                self.meta.compact_ddl_history(&self.store)?;
            }
            return Ok(CursorState::empty());
        }

        if upper.starts_with("PRAGMA ") {
            return self.execute_pragma(trimmed, &upper);
        }

        if upper.starts_with("CREATE TABLE") {
            self.run_create_table(trimmed)?;
            return Ok(CursorState::empty());
        }
        if upper.starts_with("CREATE INDEX") || upper.starts_with("CREATE UNIQUE INDEX") {
            self.run_ddl_passthrough(trimmed)?;
            return Ok(CursorState::empty());
        }
        if upper.starts_with("ALTER TABLE") || upper.starts_with("DROP TABLE") {
            self.run_ddl_passthrough(trimmed)?;
            return Ok(CursorState::empty());
        }

        let stmt = self.parse_cached(trimmed)?;
        match stmt {
            Stmt::Select(select) => {
                let plan = plan_select(&select, &self.catalog, params, named)?;
                let col_cols = self.catalog_col_index_columns(&plan.table);
                let bare_count_shape = plan.scan_type == ScanType::Full
                    && plan.aggregate.as_deref() == Some("count")
                    && plan.where_clause.is_none()
                    && plan.group_by_col.is_none()
                    && plan.order_by.is_none()
                    && plan.select_exprs.is_empty()
                    && !col_cols.is_empty();
                if bare_count_shape && !self.in_transaction {
                    if let (Some(&(cached_gen, cached_count)), Ok(current_gen)) = (
                        self.bare_count_cache.get(&plan.table),
                        self.meta.col_generation(&self.store, &plan.table),
                    ) {
                        if cached_gen == current_gen {
                            let label = plan
                                .count_alias
                                .clone()
                                .unwrap_or_else(|| "COUNT(*)".to_string());
                            let mut cur = CursorState::from_rows(
                                vec![label],
                                vec![vec![Value::Int(cached_count)]],
                            );
                            cur.rowcount = -1;
                            return Ok(cur);
                        }
                    }
                }
                let filtered_count_shape = plan.scan_type == ScanType::Full
                    && plan.aggregate.as_deref() == Some("count")
                    && plan.where_clause.is_some()
                    && plan.params.is_empty()
                    && plan.named_params.is_none()
                    && plan.group_by_col.is_none()
                    && plan.order_by.is_none()
                    && plan.select_exprs.is_empty()
                    && !col_cols.is_empty();
                let filtered_count_key = if filtered_count_shape {
                    Some((plan.table.clone(), trimmed.to_string()))
                } else {
                    None
                };
                if let Some(key) = &filtered_count_key {
                    if !self.in_transaction {
                        if let (
                            Some(&(cached_col_gen, cached_content_gen, cached_count)),
                            Ok(current_col_gen),
                        ) = (
                            self.filtered_count_cache.get(key),
                            self.meta.col_generation(&self.store, &plan.table),
                        ) {
                            let current_content_gen = self
                                .content_generation
                                .get(&plan.table)
                                .copied()
                                .unwrap_or(0);
                            if cached_col_gen == current_col_gen
                                && cached_content_gen == current_content_gen
                            {
                                let label = plan
                                    .count_alias
                                    .clone()
                                    .unwrap_or_else(|| "COUNT(*)".to_string());
                                let mut cur = CursorState::from_rows(
                                    vec![label],
                                    vec![vec![Value::Int(cached_count)]],
                                );
                                cur.rowcount = -1;
                                return Ok(cur);
                            }
                        }
                    }
                }
                let order_col = if plan.limit.is_some() || plan.limit_is_param {
                    plan.order_by.as_ref().map(|k| k.col.as_str())
                } else {
                    None
                };
                let minmax_col = match plan.aggregate.as_deref() {
                    Some("min") | Some("max") => plan.aggregate_column.as_deref(),
                    _ => None,
                };
                let ordered_col =
                    self.catalog_ordered_index_column(&plan.table, order_col.or(minmax_col));
                if let Some(col) = &ordered_col {
                    record_ro_ordered_demand(self.store.path(), &plan.table, col);
                }
                let id_ref = self.id_caches.entry(plan.table.clone()).or_default();
                let col_ref = if col_cols.is_empty() {
                    None
                } else {
                    Some(
                        self.col_caches
                            .entry(plan.table.clone())
                            .or_insert_with(|| ColIndex::new(col_cols)),
                    )
                };
                let ord_ref = ordered_col.map(|col| {
                    let entry = self
                        .ordered_caches
                        .entry(plan.table.clone())
                        .or_insert_with(|| OrderedColIndex::new(col.clone()));
                    if entry.column() != col {
                        *entry = OrderedColIndex::new(col);
                    }
                    entry
                });
                let count_gen_before = if (bare_count_shape || filtered_count_key.is_some())
                    && !self.in_transaction
                {
                    self.meta.col_generation(&self.store, &plan.table).ok()
                } else {
                    None
                };
                let rs = execute_select(
                    &plan,
                    &self.store,
                    &self.catalog,
                    &self.root_map,
                    Some(id_ref),
                    col_ref,
                    ord_ref,
                )?;
                #[cfg(test)]
                if let Some(mut hook) = self.post_walk_hook.take() {
                    hook(self);
                    self.post_walk_hook = Some(hook);
                }
                if bare_count_shape && !self.in_transaction {
                    if let (Some(row), Ok(current_gen)) = (
                        rs.rows.first(),
                        self.meta.col_generation(&self.store, &plan.table),
                    ) {
                        if count_gen_before == Some(current_gen) {
                            if let Some((_, Value::Int(count))) = row.first() {
                                self.bare_count_cache
                                    .insert(plan.table.clone(), (current_gen, *count));
                            }
                        }
                    }
                }
                if let Some(key) = filtered_count_key {
                    if !self.in_transaction {
                        if let (Some(row), Ok(current_col_gen)) = (
                            rs.rows.first(),
                            self.meta.col_generation(&self.store, &plan.table),
                        ) {
                            if count_gen_before == Some(current_col_gen) {
                                if let Some((_, Value::Int(count))) = row.first() {
                                    let current_content_gen = self
                                        .content_generation
                                        .get(&plan.table)
                                        .copied()
                                        .unwrap_or(0);
                                    const FILTERED_COUNT_CACHE_CAP: usize = 64;
                                    if self.filtered_count_cache.len() >= FILTERED_COUNT_CACHE_CAP {
                                        self.filtered_count_cache.clear();
                                    }
                                    self.filtered_count_cache
                                        .insert(key, (current_col_gen, current_content_gen, *count));
                                }
                            }
                        }
                    }
                }
                if self.is_readonly_mount && !self.in_transaction {
                    self.maybe_publish_built_indexes(&plan.table);
                }
                let mut cur = CursorState::from_rows(rs.columns, into_value_rows(rs.rows));
                cur.rowcount = -1;
                Ok(cur)
            }
            Stmt::Insert(insert) => {
                let table = insert.table.clone();
                let scope = self.scope();
                let insert_cols = self.catalog_col_index_columns(&table);
                let result = {
                    let idx = self.id_caches.entry(table.clone()).or_default();
                    let cidx = self.conflict_caches.entry(table.clone()).or_default();
                    let colx = if insert_cols.is_empty() {
                        None
                    } else {
                        Some(
                            self.col_caches
                                .entry(table.clone())
                                .or_insert_with(|| ColIndex::new(insert_cols)),
                        )
                    };
                    let ordx = self.ordered_caches.get_mut(&table);
                    execute_insert(
                        &insert,
                        &self.store,
                        &self.meta,
                        &self.catalog,
                        &self.root_map,
                        params,
                        named,
                        scope,
                        Some(idx),
                        Some(cidx),
                        colx,
                        ordx,
                    )
                };
                match result {
                    Ok(outcome) => {
                        if outcome.rowcount > 0 {
                            self.bump_content_generation(&table);
                        }
                        Ok(write_cursor(outcome))
                    }
                    Err(e) => {
                        if self.in_transaction {
                            self.txn_tainted = true;
                        }
                        Err(e)
                    }
                }
            }
            Stmt::Update(update) => {
                let table = update.table.clone();
                let scope = self.scope();
                let update_cols = self.catalog_col_index_columns(&table);
                let result = {
                    let idx = self.id_caches.entry(table.clone()).or_default();
                    let cidx = self.conflict_caches.get_mut(&table);
                    let colx = if update_cols.is_empty() {
                        None
                    } else {
                        Some(
                            self.col_caches
                                .entry(table.clone())
                                .or_insert_with(|| ColIndex::new(update_cols)),
                        )
                    };
                    let ordx = self.ordered_caches.get_mut(&table);
                    execute_update(
                        &update,
                        &self.store,
                        &self.meta,
                        &self.catalog,
                        &self.root_map,
                        params,
                        named,
                        scope,
                        Some(idx),
                        cidx,
                        colx,
                        ordx,
                    )
                };
                match result {
                    Ok(outcome) => {
                        if outcome.rowcount > 0 {
                            self.bump_content_generation(&table);
                        }
                        Ok(write_cursor(outcome))
                    }
                    Err(e) => {
                        if self.in_transaction {
                            self.txn_tainted = true;
                        }
                        Err(e)
                    }
                }
            }
            Stmt::Delete(delete) => {
                let table = delete.table.clone();
                let scope = self.scope();
                let delete_cols = self.catalog_col_index_columns(&table);
                let result = {
                    let idx = self.id_caches.entry(table.clone()).or_default();
                    let cidx = self.conflict_caches.get_mut(&table);
                    let colx = if delete_cols.is_empty() {
                        None
                    } else {
                        Some(
                            self.col_caches
                                .entry(table.clone())
                                .or_insert_with(|| ColIndex::new(delete_cols)),
                        )
                    };
                    let ordx = self.ordered_caches.get_mut(&table);
                    execute_delete(
                        &delete,
                        &self.store,
                        &self.meta,
                        &self.catalog,
                        &self.root_map,
                        params,
                        named,
                        scope,
                        Some(idx),
                        cidx,
                        colx,
                        ordx,
                    )
                };
                match result {
                    Ok(outcome) => {
                        if outcome.rowcount > 0 {
                            self.bump_content_generation(&table);
                        }
                        Ok(write_cursor(outcome))
                    }
                    Err(e) => {
                        if self.in_transaction {
                            self.txn_tainted = true;
                        }
                        Err(e)
                    }
                }
            }
            Stmt::Ddl(_) => {
                self.catalog.apply_ddl(&stmt)?;
                Ok(CursorState::empty())
            }
        }
    }

    pub fn executemany(&mut self, sql: &str, seq: Vec<Vec<Value>>) -> Result<CursorState> {
        if seq.is_empty() {
            return Ok(CursorState::empty());
        }
        let trimmed = sql.trim();
        let upper = trimmed.to_ascii_uppercase();
        if self.query_only && is_write_sql(&upper) {
            return Err(EngineError::parse(READONLY_WRITE_ERR.to_string()));
        }

        if upper.starts_with("INSERT") && !self.in_transaction {
            let stmt = self.parse_cached(trimmed)?;
            let Stmt::Insert(insert) = stmt else {
                return Err(EngineError::parse(
                    "executemany: expected an INSERT statement".to_string(),
                ));
            };
            let table = insert.table.clone();
            self.id_caches.remove(&table);
            self.col_caches.remove(&table);
            self.ordered_caches.remove(&table);
            self.bare_count_cache.remove(&table);
            self.filtered_count_cache.retain(|(t, _), _| t != &table);
            let mut bump_only_col_index = if catalog_col_index_columns(&self.catalog, &table).is_empty() {
                None
            } else {
                Some(ColIndex::new(Vec::new()))
            };
            let outcome = {
                let cidx = self.conflict_caches.entry(table.clone()).or_default();
                execute_insert_many(
                    &insert,
                    &self.store,
                    &self.meta,
                    &self.catalog,
                    &self.root_map,
                    seq,
                    None,
                    Some(cidx),
                    bump_only_col_index.as_mut(),
                    None,
                )?
            };
            return Ok(write_cursor(outcome));
        }

        let opened = !self.in_transaction;
        if opened {
            self.store.begin_write().map_err(open_err)?;
            self.in_transaction = true;
        }
        let mut total: i64 = 0;
        for params in seq {
            match self.execute_inner(trimmed, params, None) {
                Ok(cur) => {
                    if cur.rowcount > 0 {
                        total += cur.rowcount;
                    }
                }
                Err(e) => {
                    if opened {
                        let _ = self.store.rollback();
                        self.in_transaction = false;
                        self.txn_tainted = false;
                        self.conflict_caches.clear();
                        self.id_caches.clear();
                        self.col_caches.clear();
                        self.ordered_caches.clear();
                        self.bare_count_cache.clear();
                        self.filtered_count_cache.clear();
                    } else {
                        self.txn_tainted = true;
                    }
                    return Err(e);
                }
            }
        }
        if opened {
            self.store.commit().map_err(open_err)?;
            self.in_transaction = false;
            if self.txn_tainted {
                self.conflict_caches.clear();
                self.id_caches.clear();
                self.col_caches.clear();
                self.ordered_caches.clear();
                self.bare_count_cache.clear();
                self.filtered_count_cache.clear();
            }
            self.txn_tainted = false;
        }
        let mut cur = CursorState::empty();
        cur.rowcount = total;
        Ok(cur)
    }

    pub fn commit(&mut self) -> Result<()> {
        if self.in_transaction {
            self.store.commit().map_err(open_err)?;
            self.in_transaction = false;
        }
        if self.txn_tainted {
            self.conflict_caches.clear();
            self.id_caches.clear();
            self.col_caches.clear();
            self.ordered_caches.clear();
            self.bare_count_cache.clear();
            self.filtered_count_cache.clear();
        } else {
            self.publish_indexes_on_demand();
        }
        self.txn_tainted = false;
        Ok(())
    }

    pub fn rollback(&mut self) -> Result<()> {
        // Clear speculative caches UNCONDITIONALLY — reverted rows must never survive
        // in the cache regardless of error state or taint.
        let result = if self.in_transaction {
            let r = self.store.rollback();
            self.in_transaction = false;
            r
        } else {
            Ok(())
        };
        self.txn_tainted = false;
        self.conflict_caches.clear();
        self.id_caches.clear();
        self.col_caches.clear();
        self.ordered_caches.clear();
        self.bare_count_cache.clear();
        self.filtered_count_cache.clear();
        result.map_err(open_err)
    }

    pub fn is_open(&self) -> bool {
        self.store.is_open()
    }

    pub fn flush_only(&mut self) -> Result<()> {
        if self.in_transaction {
            let _ = self.store.rollback();
            self.in_transaction = false;
        }
        self.store.flush().map_err(open_err)?;
        Ok(())
    }

    pub fn release_file(&mut self) -> Result<()> {
        self.store.unlock().map_err(open_err)?;
        Ok(())
    }

    pub fn close(&mut self) -> Result<()> {
        self.flush_only()?;
        self.release_file()?;
        Ok(())
    }

    fn execute_pragma(&mut self, raw: &str, upper: &str) -> Result<CursorState> {
        if upper.starts_with("PRAGMA JOURNAL_MODE") {
            if upper.contains('=') {
                let rhs = pragma_rhs(upper);
                if rhs == "WAL" {
                    self.store.enable_wal_mode().map_err(open_err)?;
                }
            }
            return Ok(CursorState::from_rows(
                vec!["journal_mode".to_string()],
                vec![vec![Value::Text("wal".to_string())]],
            ));
        }
        if upper == "PRAGMA FOREIGN_KEYS" {
            return Ok(CursorState::from_rows(
                vec!["foreign_keys".to_string()],
                vec![vec![Value::Int(1)]],
            ));
        }
        if upper.starts_with("PRAGMA CACHE_SIZE") {
            if upper.contains('=') {
                let rhs = pragma_rhs(upper);
                if let Ok(value) = rhs.parse::<i64>() {
                    let pages = if value < 0 {
                        let page_size = lillibrain::consts::PAGE_SIZE as u64;
                        Some(((value.unsigned_abs() * 1024) / page_size).max(1) as usize)
                    } else if value > 0 {
                        Some(value as usize)
                    } else {
                        None
                    };
                    self.store.set_cache_pages(pages);
                }
            }
            return Ok(CursorState::empty());
        }
        if upper.starts_with("PRAGMA WAL_CHECKPOINT") {
            self.store.checkpoint().map_err(open_err)?;
            return Ok(CursorState::empty());
        }
        if upper.starts_with("PRAGMA QUERY_ONLY") {
            if upper.contains('=') {
                let rhs = pragma_rhs(upper);
                self.query_only = matches!(rhs.as_str(), "ON" | "1" | "TRUE");
                return Ok(CursorState::empty());
            }
            return Ok(CursorState::from_rows(
                vec!["query_only".to_string()],
                vec![vec![Value::Int(i64::from(self.query_only))]],
            ));
        }
        if upper.starts_with("PRAGMA INDEX_LIST") {
            let table = pragma_paren_arg(raw);
            let rows = self
                .catalog
                .index_list(&table)
                .into_iter()
                .map(|(seq, name, unique, origin, partial)| {
                    vec![
                        Value::Int(seq),
                        Value::Text(name),
                        Value::Int(i64::from(unique)),
                        Value::Text(origin),
                        Value::Int(i64::from(partial)),
                    ]
                })
                .collect();
            return Ok(CursorState::from_rows(
                vec![
                    "seq".to_string(),
                    "name".to_string(),
                    "unique".to_string(),
                    "origin".to_string(),
                    "partial".to_string(),
                ],
                rows,
            ));
        }
        if upper.starts_with("PRAGMA TABLE_INFO") {
            let table = pragma_paren_arg(raw);
            let rows = self
                .catalog
                .table_info(&table)
                .unwrap_or_default()
                .into_iter()
                .map(|(cid, name, type_, notnull, dflt, pk)| {
                    vec![
                        Value::Int(cid),
                        Value::Text(name),
                        Value::Text(type_),
                        Value::Int(notnull),
                        dflt,
                        Value::Int(pk),
                    ]
                })
                .collect();
            return Ok(CursorState::from_rows(
                vec![
                    "cid".to_string(),
                    "name".to_string(),
                    "type".to_string(),
                    "notnull".to_string(),
                    "dflt_value".to_string(),
                    "pk".to_string(),
                ],
                rows,
            ));
        }
        if upper.starts_with("PRAGMA BUSY_TIMEOUT") {
            if upper.contains('=') {
                let rhs = pragma_rhs(upper);
                if let Ok(value) = rhs.parse::<i64>() {
                    self.busy_timeout = value;
                }
            }
            return Ok(CursorState::from_rows(
                vec!["busy_timeout".to_string()],
                vec![vec![Value::Int(self.busy_timeout)]],
            ));
        }
        Ok(CursorState::empty())
    }

    fn run_create_table(&mut self, ddl: &str) -> Result<()> {
        let scope = self.scope();
        self.meta.create_table_scoped(
            &self.store,
            &mut self.catalog,
            &mut self.root_map,
            ddl,
            scope,
        )?;
        Ok(())
    }

    fn run_ddl_passthrough(&mut self, ddl: &str) -> Result<()> {
        let stmt = parse(ddl)?;
        let Stmt::Ddl(_) = &stmt else {
            return Err(EngineError::parse(format!(
                "expected a DDL statement, got: {ddl:?}"
            )));
        };

        let ddl_upper: String = ddl
            .trim_start()
            .to_ascii_uppercase()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if ddl_upper.starts_with("CREATE INDEX") || ddl_upper.starts_with("CREATE UNIQUE INDEX") {
            let decl = Catalog::parse_create_index(ddl)?;
            if self.catalog.has_index(&decl.table, &decl.index) {
                if decl.if_not_exists {
                    return Ok(());
                }
                return Err(EngineError::parse(format!(
                    "index {} already exists",
                    decl.index
                )));
            }
        }

        let rename = rename_names(ddl);
        let drop_name = drop_table_name(ddl);
        let scope = self.scope();

        self.catalog.apply_ddl(&stmt)?;
        self.meta.record_ddl(&self.store, ddl, scope)?;

        if let Some((old, new)) = rename {
            if let Some(root) = self.root_map.remove(&old) {
                self.root_map.insert(new.clone(), root);
                self.meta.record_root(&self.store, &new, root, scope)?;
            }
            self.id_caches.remove(&old);
            self.col_caches.remove(&old);
            self.conflict_caches.remove(&old);
            self.ordered_caches.remove(&old);
            self.bare_count_cache.remove(&old);
            self.filtered_count_cache.retain(|(t, _), _| t != &old);
        }
        if let Some(name) = drop_name {
            self.root_map.remove(&name);
            self.id_caches.remove(&name);
            self.col_caches.remove(&name);
            self.conflict_caches.remove(&name);
            self.ordered_caches.remove(&name);
            self.bare_count_cache.remove(&name);
            self.filtered_count_cache.retain(|(t, _), _| t != &name);
        }
        Ok(())
    }
}

pub struct RawConn {
    read_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawAction {
    Delegate(String),
    Empty,
    ReportQueryOnly(bool),
    Reject,
}

impl RawConn {
    pub fn new(read_only: bool) -> RawConn {
        RawConn { read_only }
    }

    pub fn read_only(&self) -> bool {
        self.read_only
    }

    pub fn gate(&mut self, sql: &str) -> RawAction {
        let trimmed = sql.trim();
        let upper = trimmed.to_ascii_uppercase();
        if upper.starts_with("PRAGMA QUERY_ONLY") {
            if upper.contains('=') {
                let rhs = pragma_rhs(&upper);
                self.read_only = matches!(rhs.as_str(), "ON" | "1" | "TRUE");
                return RawAction::Empty;
            }
            return RawAction::ReportQueryOnly(self.read_only);
        }
        if self.read_only && is_write_sql(&upper) {
            return RawAction::Reject;
        }
        RawAction::Delegate(trimmed.to_string())
    }
}

fn write_cursor(outcome: WriteOutcome) -> CursorState {
    let mut cur = CursorState::empty();
    cur.lastrowid = outcome.lastrowid;
    cur.rowcount = outcome.rowcount;
    cur
}

fn into_value_rows(rows: Vec<crate::exec::OutRow>) -> Vec<Vec<Value>> {
    rows.into_iter()
        .map(|r| r.into_iter().map(|(_, v)| v).collect())
        .collect()
}

fn is_write_sql(upper: &str) -> bool {
    upper.starts_with("INSERT ")
        || upper.starts_with("UPDATE ")
        || upper.starts_with("DELETE ")
        || upper.starts_with("CREATE ")
        || upper.starts_with("ALTER ")
        || upper.starts_with("DROP ")
        || upper == "INSERT"
        || upper == "UPDATE"
        || upper == "DELETE"
}

fn pragma_rhs(upper: &str) -> String {
    upper
        .split_once('=')
        .map(|(_, rhs)| rhs.trim().trim_end_matches(';').trim().to_string())
        .unwrap_or_default()
}

fn pragma_paren_arg(raw: &str) -> String {
    if let (Some(open), Some(close)) = (raw.find('('), raw.rfind(')')) {
        if close > open {
            return raw[open + 1..close]
                .trim()
                .trim_matches(|c| c == '"' || c == '\'' || c == '[' || c == ']')
                .to_string();
        }
    }
    String::new()
}

fn rename_names(ddl: &str) -> Option<(String, String)> {
    let toks: Vec<String> = ddl.split_whitespace().map(|s| s.to_string()).collect();
    let upper: Vec<String> = toks.iter().map(|s| s.to_ascii_uppercase()).collect();
    if upper.first().map(String::as_str) != Some("ALTER") {
        return None;
    }
    let rename_pos = upper.iter().position(|t| t == "RENAME")?;
    if upper.get(rename_pos + 1).map(String::as_str) != Some("TO") {
        return None;
    }
    let old = toks
        .get(2)?
        .trim_matches(|c| c == '[' || c == ']' || c == '"')
        .to_string();
    let new = toks
        .get(rename_pos + 2)?
        .trim_matches(|c| c == '[' || c == ']' || c == '"' || c == ';')
        .to_string();
    Some((old, new))
}

fn drop_table_name(ddl: &str) -> Option<String> {
    let toks: Vec<String> = ddl.split_whitespace().map(|s| s.to_string()).collect();
    let upper: Vec<String> = toks.iter().map(|s| s.to_ascii_uppercase()).collect();
    if upper.first().map(String::as_str) != Some("DROP")
        || upper.get(1).map(String::as_str) != Some("TABLE")
    {
        return None;
    }
    let mut i = 2;
    if upper.get(i).map(String::as_str) == Some("IF")
        && upper.get(i + 1).map(String::as_str) == Some("EXISTS")
    {
        i += 2;
    }
    toks.get(i).map(|s| {
        s.trim_matches(|c| c == '[' || c == ']' || c == '"' || c == ';')
            .to_string()
    })
}

fn open_err(e: lillibrain::StoreError) -> EngineError {
    EngineError::from(e)
}

fn catalog_col_index_columns(catalog: &Catalog, table: &str) -> Vec<String> {
    catalog
        .indexed_columns(table)
        .into_iter()
        .filter_map(|(col, is_partial)| {
            if !is_partial || col == "embedding_pending" {
                Some(col)
            } else {
                None
            }
        })
        .collect()
}

fn same_column_set(a: &[String], b: &[String]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut a_sorted = a.to_vec();
    let mut b_sorted = b.to_vec();
    a_sorted.sort();
    b_sorted.sort();
    a_sorted == b_sorted
}

fn col_index_sidecar_path(store_path: &std::path::Path) -> std::path::PathBuf {
    let parent = store_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    parent.join(COL_INDEX_SIDECAR_NAME)
}

fn load_col_indexes(
    store: &Store,
    meta: &MetaTable,
    catalog: &Catalog,
    root_map: &BTreeMap<String, u32>,
) -> (
    HashMap<String, ColIndex>,
    HashMap<String, IdIndex>,
    HashMap<String, OrderedColIndex>,
) {
    let empty = || (HashMap::new(), HashMap::new(), HashMap::new());
    let sidecar = col_index_sidecar_path(store.path());
    let Some(envelope) = cached_sidecar_envelope(&sidecar) else {
        return empty();
    };
    if envelope.format_version != COL_INDEX_FORMAT_VERSION {
        return empty();
    }
    let mut loaded: HashMap<String, ColIndex> = HashMap::new();
    let mut loaded_ids: HashMap<String, IdIndex> = HashMap::new();
    let mut loaded_ordered: HashMap<String, OrderedColIndex> = HashMap::new();
    for entry in &envelope.tables {
        let Some(&root) = root_map.get(&entry.table) else {
            continue;
        };
        let current_columns = catalog_col_index_columns(catalog, &entry.table);
        if !same_column_set(&current_columns, &entry.columns) {
            continue;
        }
        let current_generation = match meta.col_generation(store, &entry.table) {
            Ok(g) => g,
            Err(_) => continue,
        };
        if current_generation != entry.generation {
            continue;
        }
        let current_count = match gated_count_cells(store, root, &entry.table, current_generation) {
            Ok(c) => c,
            Err(_) => continue,
        };
        if current_count != entry.row_count {
            continue;
        }
        if entry.id_index.is_built() {
            loaded_ids.insert(entry.table.clone(), entry.id_index.clone());
        }
        if entry.ordered_index.is_built() {
            loaded_ordered.insert(entry.table.clone(), entry.ordered_index.clone());
        }
        loaded.insert(entry.table.clone(), entry.index.clone());
    }
    (loaded, loaded_ids, loaded_ordered)
}

const SIDECAR_CACHE_CAP: usize = 4;

const GATE_COUNT_MEMO_CAP: usize = 64;

const BUILT_INDEX_CACHE_CAP: usize = 32;

type BuiltIndexEntry = (ColIndex, IdIndex, Option<i64>, Option<OrderedColIndex>);

static BUILT_INDEX_CACHE: std::sync::OnceLock<
    std::sync::Mutex<HashMap<(std::path::PathBuf, String, i64), BuiltIndexEntry>>,
> = std::sync::OnceLock::new();

fn built_index_cache(
) -> &'static std::sync::Mutex<HashMap<(std::path::PathBuf, String, i64), BuiltIndexEntry>> {
    BUILT_INDEX_CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

static RO_INDEX_DEMAND: std::sync::OnceLock<
    std::sync::Mutex<HashMap<(std::path::PathBuf, String), std::time::Instant>>,
> = std::sync::OnceLock::new();

fn ro_index_demand_ttl() -> std::time::Duration {
    static TTL: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *TTL.get_or_init(|| {
        let secs = std::env::var("LILLI_INDEX_DEMAND_TTL_SEC")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(900);
        std::time::Duration::from_secs(secs)
    })
}

const RO_INDEX_DEMAND_CAP: usize = 32;

fn ro_index_demand(
) -> &'static std::sync::Mutex<HashMap<(std::path::PathBuf, String), std::time::Instant>> {
    RO_INDEX_DEMAND.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

fn record_ro_index_demand(path: &std::path::Path, table: &str) {
    if let Ok(mut guard) = ro_index_demand().lock() {
        let key = (path.to_path_buf(), table.to_string());
        if !guard.contains_key(&key) && guard.len() >= RO_INDEX_DEMAND_CAP {
            if let Some(oldest) = guard.iter().min_by_key(|(_, at)| **at).map(|(k, _)| k.clone())
            {
                guard.remove(&oldest);
            }
        }
        guard.insert(key, std::time::Instant::now());
    }
}

fn ro_index_demand_active(path: &std::path::Path, table: &str) -> bool {
    if let Ok(guard) = ro_index_demand().lock() {
        if let Some(at) = guard.get(&(path.to_path_buf(), table.to_string())) {
            return at.elapsed() < ro_index_demand_ttl();
        }
    }
    false
}

static RO_ORDERED_DEMAND: std::sync::OnceLock<
    std::sync::Mutex<HashMap<(std::path::PathBuf, String), (String, std::time::Instant)>>,
> = std::sync::OnceLock::new();

fn ro_ordered_demand(
) -> &'static std::sync::Mutex<HashMap<(std::path::PathBuf, String), (String, std::time::Instant)>>
{
    RO_ORDERED_DEMAND.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

fn record_ro_ordered_demand(path: &std::path::Path, table: &str, column: &str) {
    if let Ok(mut guard) = ro_ordered_demand().lock() {
        let key = (path.to_path_buf(), table.to_string());
        if !guard.contains_key(&key) && guard.len() >= RO_INDEX_DEMAND_CAP {
            if let Some(oldest) = guard.iter().min_by_key(|(_, (_, at))| *at).map(|(k, _)| k.clone())
            {
                guard.remove(&oldest);
            }
        }
        guard.insert(key, (column.to_string(), std::time::Instant::now()));
    }
}

fn ro_ordered_demand_column(path: &std::path::Path, table: &str) -> Option<String> {
    if let Ok(guard) = ro_ordered_demand().lock() {
        if let Some((col, at)) = guard.get(&(path.to_path_buf(), table.to_string())) {
            if at.elapsed() < ro_index_demand_ttl() {
                return Some(col.clone());
            }
        }
    }
    None
}

fn ro_index_publish_interval() -> std::time::Duration {
    static INTERVAL: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *INTERVAL.get_or_init(|| {
        let ms = std::env::var("LILLI_INDEX_PUBLISH_MIN_INTERVAL_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(250);
        std::time::Duration::from_millis(ms)
    })
}

static RO_INDEX_LAST_PUBLISH: std::sync::OnceLock<
    std::sync::Mutex<HashMap<(std::path::PathBuf, String), std::time::Instant>>,
> = std::sync::OnceLock::new();

static RO_TABLE_LAST_COMMIT: std::sync::OnceLock<
    std::sync::Mutex<HashMap<(std::path::PathBuf, String), std::time::Instant>>,
> = std::sync::OnceLock::new();

fn ro_index_commit_spacing_allows(path: &std::path::Path, table: &str) -> bool {
    let registry = RO_TABLE_LAST_COMMIT.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    if let Ok(mut guard) = registry.lock() {
        let key = (path.to_path_buf(), table.to_string());
        let ok = publish_spacing_ok(
            guard.get(&key).map(|at| at.elapsed()),
            ro_index_publish_interval(),
        );
        if guard.len() >= RO_INDEX_DEMAND_CAP {
            guard.clear();
        }
        guard.insert(key, std::time::Instant::now());
        return ok;
    }
    false
}

fn publish_spacing_ok(
    since_last: Option<std::time::Duration>,
    interval: std::time::Duration,
) -> bool {
    match since_last {
        None => true,
        Some(age) => age >= interval,
    }
}

static RO_INDEX_PUBLISH_PENDING: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashSet<(std::path::PathBuf, String)>>,
> = std::sync::OnceLock::new();

fn ro_index_publish_pending(
) -> &'static std::sync::Mutex<std::collections::HashSet<(std::path::PathBuf, String)>> {
    RO_INDEX_PUBLISH_PENDING.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
}

fn record_publish_pending(path: &std::path::Path, table: &str) {
    if let Ok(mut guard) = ro_index_publish_pending().lock() {
        if guard.len() >= RO_INDEX_DEMAND_CAP {
            guard.clear();
        }
        guard.insert((path.to_path_buf(), table.to_string()));
    }
}

fn clear_publish_pending(path: &std::path::Path, table: &str) {
    if let Ok(mut guard) = ro_index_publish_pending().lock() {
        guard.remove(&(path.to_path_buf(), table.to_string()));
    }
}

fn publish_pending_for(path: &std::path::Path) -> Vec<String> {
    match ro_index_publish_pending().lock() {
        Ok(guard) => guard
            .iter()
            .filter(|(p, _)| p == path)
            .map(|(_, t)| t.clone())
            .collect(),
        Err(_) => Vec::new(),
    }
}

fn ro_index_publish_allowed(path: &std::path::Path, table: &str) -> bool {
    let registry = RO_INDEX_LAST_PUBLISH.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    if let Ok(mut guard) = registry.lock() {
        let key = (path.to_path_buf(), table.to_string());
        let ok = publish_spacing_ok(
            guard.get(&key).map(|at| at.elapsed()),
            ro_index_publish_interval(),
        );
        if ok {
            if guard.len() >= RO_INDEX_DEMAND_CAP {
                guard.clear();
            }
            guard.insert(key, std::time::Instant::now());
        }
        return ok;
    }
    false
}

#[cfg(test)]
mod count_pair_fence_tests {
    use super::Connection;
    use lillibrain::Value;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use tempfile::tempdir;

    const DDL: &str = "CREATE TABLE IF NOT EXISTS records ( \
        vec_label INTEGER PRIMARY KEY AUTOINCREMENT , id TEXT NOT NULL UNIQUE , \
        n INTEGER , label TEXT )";

    fn bare_count(conn: &mut Connection) -> i64 {
        let mut cur = conn
            .execute("SELECT COUNT(*) FROM records", vec![])
            .unwrap();
        let row = cur.fetchone().unwrap();
        match row.get_name("COUNT(*)") {
            Some(Value::Int(n)) => *n,
            other => panic!("bare count returned {other:?}"),
        }
    }

    fn insert_row(conn: &mut Connection, id: &str) {
        conn.execute(
            "INSERT INTO records (id, n, label) VALUES (?, ?, ?)",
            vec![
                Value::Text(id.to_string()),
                Value::Int(1),
                Value::Text("x".to_string()),
            ],
        )
        .unwrap();
    }

    #[test]
    fn commit_across_the_walk_never_caches_a_stale_count() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("t.lilli");
        let mut conn = Connection::open(path.to_str().unwrap(), 384).unwrap();
        conn.execute(DDL, vec![]).unwrap();
        conn.execute("CREATE INDEX idx_n ON records ( n )", vec![])
            .unwrap();
        for i in 0..3 {
            insert_row(&mut conn, &format!("seed-{i}"));
        }

        let fired = Arc::new(AtomicBool::new(false));
        let fired_in_hook = Arc::clone(&fired);
        conn.post_walk_hook = Some(Box::new(move |c: &mut Connection| {
            if !fired_in_hook.swap(true, Ordering::SeqCst) {
                insert_row(c, "landed-across-the-walk");
            }
        }));

        assert_eq!(bare_count(&mut conn), 3);
        assert!(
            fired.load(Ordering::SeqCst),
            "the interleave hook must have fired"
        );

        assert_eq!(bare_count(&mut conn), 4);
        assert_eq!(bare_count(&mut conn), 4);
    }
}

#[cfg(test)]
mod publish_spacing_tests {
    use super::publish_spacing_ok;
    use std::time::Duration;

    #[test]
    fn first_publish_always_allowed() {
        assert!(publish_spacing_ok(None, Duration::from_millis(1500)));
    }

    #[test]
    fn within_interval_blocked_past_interval_allowed() {
        let interval = Duration::from_millis(1500);
        assert!(!publish_spacing_ok(
            Some(Duration::from_millis(10)),
            interval
        ));
        assert!(publish_spacing_ok(
            Some(Duration::from_millis(1501)),
            interval
        ));
    }
}

#[cfg(test)]
mod ro_index_demand_cap_evict_tests {
    use super::{
        record_ro_index_demand, ro_index_demand, ro_index_demand_active, RO_INDEX_DEMAND_CAP,
    };
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::time::Instant;

    struct DemandMapRestore {
        snapshot: HashMap<(PathBuf, String), Instant>,
    }

    impl Drop for DemandMapRestore {
        fn drop(&mut self) {
            if let Ok(mut guard) = ro_index_demand().lock() {
                *guard = std::mem::take(&mut self.snapshot);
            }
        }
    }

    fn seed_to_len(seed_len: usize, filler_path: &std::path::Path) -> DemandMapRestore {
        let snapshot = {
            let guard = ro_index_demand().lock().unwrap();
            guard.clone()
        };
        {
            let mut guard = ro_index_demand().lock().unwrap();
            guard.clear();
            for i in 0..seed_len {
                guard.insert(
                    (filler_path.to_path_buf(), format!("__test_filler_{i}")),
                    Instant::now(),
                );
            }
        }
        DemandMapRestore { snapshot }
    }

    #[test]
    fn cap_boundary_must_not_evict_same_sweep_demand() {
        let filler_path =
            PathBuf::from("/nonexistent/ro_index_demand_cap_evict_test/filler.lilli");
        let store_path = PathBuf::from("/nonexistent/ro_index_demand_cap_evict_test/store.lilli");

        let _restore = seed_to_len(RO_INDEX_DEMAND_CAP - 1, &filler_path);
        {
            let guard = ro_index_demand().lock().unwrap();
            assert_eq!(
                guard.len(),
                RO_INDEX_DEMAND_CAP - 1,
                "precondition: registry must sit at exactly CAP-1 before the \
                 sweep, or the boundary this test drives is not the one under \
                 test (another thread inserted into RO_INDEX_DEMAND concurrently)"
            );
        }

        record_ro_index_demand(&store_path, "edges");
        record_ro_index_demand(&store_path, "records");

        let edges_active = ro_index_demand_active(&store_path, "edges");
        let records_active = ro_index_demand_active(&store_path, "records");

        assert!(
            edges_active,
            "RO_INDEX_DEMAND cap-eviction defect: the same sweep's earlier \
             'edges' registration was wiped by the immediately-following \
             'records' call's cap-triggered blanket clear before \
             publish_indexes_on_demand could ever see it as demanded"
        );
        assert!(
            records_active,
            "'records' registers after the boundary and is expected to survive"
        );
    }
}

static GATE_COUNT_MEMO: std::sync::OnceLock<
    std::sync::Mutex<HashMap<(std::path::PathBuf, String, i64), u64>>,
> = std::sync::OnceLock::new();

fn gated_count_cells(
    store: &Store,
    root: u32,
    table: &str,
    generation: i64,
) -> lillibrain::Result<u64> {
    let memo = GATE_COUNT_MEMO.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    let key = (store.path().to_path_buf(), table.to_string(), generation);
    if let Ok(guard) = memo.lock() {
        if let Some(&count) = guard.get(&key) {
            return Ok(count);
        }
    }
    let count = store.tree(root).count_cells()?;
    if let Ok(mut guard) = memo.lock() {
        if guard.len() >= GATE_COUNT_MEMO_CAP && !guard.contains_key(&key) {
            guard.clear();
        }
        guard.insert(key, count);
    }
    Ok(count)
}

struct SidecarCacheEntry {
    len: u64,
    mtime: std::time::SystemTime,
    envelope: std::sync::Arc<PersistedColIndexes>,
}

static SIDECAR_DECODE_CACHE: std::sync::OnceLock<
    std::sync::Mutex<HashMap<std::path::PathBuf, SidecarCacheEntry>>,
> = std::sync::OnceLock::new();

fn cached_sidecar_envelope(
    sidecar: &std::path::Path,
) -> Option<std::sync::Arc<PersistedColIndexes>> {
    let meta = std::fs::metadata(sidecar).ok()?;
    let len = meta.len();
    let mtime = meta.modified().ok()?;
    let cache = SIDECAR_DECODE_CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));

    if let Ok(guard) = cache.lock() {
        if let Some(entry) = guard.get(sidecar) {
            if entry.len == len && entry.mtime == mtime {
                return Some(std::sync::Arc::clone(&entry.envelope));
            }
        }
    }

    let bytes = std::fs::read(sidecar).ok()?;
    let envelope: PersistedColIndexes = ciborium::de::from_reader(bytes.as_slice()).ok()?;
    let envelope = std::sync::Arc::new(envelope);

    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= SIDECAR_CACHE_CAP && !guard.contains_key(sidecar) {
            guard.clear();
        }
        guard.insert(
            sidecar.to_path_buf(),
            SidecarCacheEntry {
                len,
                mtime,
                envelope: std::sync::Arc::clone(&envelope),
            },
        );
    }
    Some(envelope)
}
