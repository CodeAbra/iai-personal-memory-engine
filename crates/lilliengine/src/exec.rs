use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use lillibrain::{Store, Value};

use crate::ast::{DeleteStmt, Expr, InsertStmt, UpdateStmt};
use crate::catalog::{coerce_affinity, Catalog, ColumnMeta};
use crate::error::{EngineError, Result};
use crate::eval::{
    eval_predicate, eval_scalar, order_key, sort_value, sql_compare, DirectedKey, Row, RowSchema,
    SortKey,
};
use crate::meta::MetaTable;
use crate::plan::{too_few_bindings_error, too_many_bindings_error, ScanType, SelectPlan};
use crate::rowcodec::{decode_row, encode_row};

const ROWID: &str = "rowid";
const ROWID_SOURCE: &str = "vec_label";
const ROWKEY: &str = "_rowkey";

pub type OutRow = Vec<(String, Value)>;

#[derive(Debug, Clone, PartialEq)]
pub struct ResultSet {
    pub rows: Vec<OutRow>,
    pub columns: Vec<String>,
}

#[derive(Debug, Clone, Copy)]
pub struct ScanStats {
    pub decoded_rows: bool,
}

pub fn execute_select(
    plan: &SelectPlan,
    store: &Store,
    catalog: &Catalog,
    root_map: &std::collections::BTreeMap<String, u32>,
    id_index: Option<&mut IdIndex>,
    col_index: Option<&mut ColIndex>,
    ordered_index: Option<&mut OrderedColIndex>,
) -> Result<ResultSet> {
    let (rs, _) = execute_select_instrumented(
        plan,
        store,
        catalog,
        root_map,
        id_index,
        col_index,
        ordered_index,
    )?;
    Ok(rs)
}

pub fn execute_select_instrumented(
    plan: &SelectPlan,
    store: &Store,
    catalog: &Catalog,
    root_map: &std::collections::BTreeMap<String, u32>,
    mut id_index: Option<&mut IdIndex>,
    col_index: Option<&mut ColIndex>,
    mut ordered_index: Option<&mut OrderedColIndex>,
) -> Result<(ResultSet, ScanStats)> {
    if plan.scan_type == ScanType::Constant {
        return Ok((
            execute_constant(plan, store)?,
            ScanStats {
                decoded_rows: false,
            },
        ));
    }
    if plan.scan_type == ScanType::SqliteMaster {
        return Ok((
            execute_sqlite_master(plan, catalog)?,
            ScanStats { decoded_rows: true },
        ));
    }

    let table = &plan.table;
    let root = *root_map
        .get(table)
        .ok_or_else(|| EngineError::parse(format!("execute: unknown table {table:?}")))?;
    let col_names = catalog.column_names(table)?;
    let cols = catalog.get(table)?;
    let vec_label_is_rowid_alias = has_autoincrement_vec_label(cols);
    let schema = full_row_schema(&col_names);

    let mut binder = Binder::new(plan.params.clone(), plan.named_params.clone());
    let bound_select_exprs: Vec<(Expr, String)> = plan
        .select_exprs
        .iter()
        .map(|se| Ok((binder.bind(&se.expr)?, se.output_name.clone())))
        .collect::<Result<_>>()?;
    let bound_where = match &plan.where_clause {
        Some(w) => Some(binder.bind(w)?),
        None => None,
    };
    let effective_limit = binder.resolve_limit(plan.limit, plan.limit_is_param)?;
    let effective_offset = binder.resolve_limit(plan.offset, plan.offset_is_param)?;
    binder.finish()?;

    if !bound_select_exprs.is_empty() {
        let indexed_rows = match (&bound_where, col_index) {
            (Some(where_expr), Some(cidx)) => {
                indexed_candidate_rows(store, root, &col_names, where_expr, cidx)?
            }
            _ => None,
        };
        let rs = execute_select_exprs(
            store,
            root,
            &col_names,
            &bound_select_exprs,
            &bound_where,
            effective_limit,
            effective_offset,
            indexed_rows,
            plan,
            vec_label_is_rowid_alias,
        )?;
        return Ok((rs, ScanStats { decoded_rows: true }));
    }

    if plan.group_by_col.is_some() {
        let rs = execute_group_by(
            plan,
            store,
            root,
            &col_names,
            &bound_where,
            effective_limit,
            effective_offset,
        )?;
        return Ok((rs, ScanStats { decoded_rows: true }));
    }

    if plan.aggregate.as_deref() == Some("count")
        && plan.group_by_col.is_none()
        && plan.order_by.is_none()
    {
        let label = plan
            .count_alias
            .clone()
            .unwrap_or_else(|| "COUNT(*)".to_string());
        if bound_where.is_none() {
            let count = count_rows_no_decode(store, root)?;
            return Ok((
                ResultSet {
                    rows: vec![vec![(label.clone(), Value::Int(count))]],
                    columns: vec![label],
                },
                ScanStats {
                    decoded_rows: false,
                },
            ));
        }
        let where_expr = bound_where.as_ref().unwrap();
        let pred_cols = predicate_columns(Some(where_expr));
        let pred_mask = mask_from_names(&col_names, &pred_cols);
        let mut count = 0i64;
        store
            .tree(root)
            .scan_cells_with(|key, payload| {
                let vals = crate::rowcodec::decode_row_columns(&payload, &pred_mask)?;
                let mut row = row_from_schema(&schema, vals);
                row.set(ROWKEY, Value::Int(key));
                if eval_predicate(where_expr, &row) == Some(true) {
                    count += 1;
                }
                Ok(())
            })
            .map_err(|e: EngineError| e)?;
        return Ok((
            ResultSet {
                rows: vec![vec![(label.clone(), Value::Int(count))]],
                columns: vec![label],
            },
            ScanStats { decoded_rows: true },
        ));
    }

    if let Some(agg) = plan.aggregate.as_deref() {
        if (agg == "min" || agg == "max") && plan.group_by_col.is_none() {
            if let (Some(col), Some(oidx)) = (
                plan.aggregate_column.as_deref(),
                ordered_index.as_deref_mut(),
            ) {
                if col == oidx.column() {
                    let tree = store.tree(root);
                    oidx.ensure_built(&tree, &col_names)?;
                    let null_tag = order_key(&Value::Null);
                    let lower = ordered_walk_lower_bound(bound_where.as_ref(), col);
                    let mut matched: Vec<Row> = Vec::new();
                    'minmax: for (tag, keys) in oidx.walk_buckets(agg == "max", lower.as_ref()) {
                        if *tag == null_tag {
                            continue;
                        }
                        for &key in keys.iter() {
                            if let Some(payload) = tree.get(key).map_err(store_err)? {
                                let mut row = decode_to_row(&payload, &schema)?;
                                row.set(ROWKEY, Value::Int(key));
                                let pass = bound_where
                                    .as_ref()
                                    .map(|w| eval_predicate(w, &row) == Some(true))
                                    .unwrap_or(true);
                                if pass {
                                    matched.push(row);
                                    break 'minmax;
                                }
                            }
                        }
                    }
                    let rs = aggregate_scalar(
                        agg,
                        plan.aggregate_column.as_deref(),
                        &matched,
                        effective_limit,
                        plan.count_alias.as_deref(),
                    );
                    return Ok((rs, ScanStats { decoded_rows: true }));
                }
            }
        }
    }

    if let (Some(where_expr), Some(lim)) = (&bound_where, effective_limit) {
        if lim >= 1 {
            if let Some(id_val) = extract_id_eq(where_expr) {
                let tree = store.tree(root);
                let matched: Vec<Row> = if let Some(idx) = id_index.as_mut() {
                    idx.ensure_built(&tree, &col_names)?;
                    match idx.lookup(&id_val) {
                        Some(row_key) => match tree.get(row_key).map_err(store_err)? {
                            Some(payload) => {
                                let mut row = decode_to_row(&payload, &schema)?;
                                row.set(ROWKEY, Value::Int(row_key));
                                if eval_predicate(where_expr, &row) == Some(true) {
                                    vec![row]
                                } else {
                                    Vec::new()
                                }
                            }
                            None => first_id_match_by_scan(
                                store, root, &col_names, &id_val, where_expr,
                            )?,
                        },
                        None => Vec::new(),
                    }
                } else {
                    first_id_match_by_scan(store, root, &col_names, &id_val, where_expr)?
                };
                let out = project_rows(
                    matched,
                    &plan.columns,
                    &col_names,
                    vec_label_is_rowid_alias,
                );
                let cols = output_columns(&plan.columns, &col_names);
                return Ok((
                    ResultSet {
                        rows: out,
                        columns: cols,
                    },
                    ScanStats { decoded_rows: true },
                ));
            }
        }
    }

    if let (Some(where_expr), Some(idx)) = (&bound_where, id_index.as_mut()) {
        if let Some(id_vals) = extract_id_in(where_expr) {
            let tree = store.tree(root);
            idx.ensure_built(&tree, &col_names)?;
            let mut seen_keys: std::collections::HashSet<i64> = std::collections::HashSet::new();
            let mut candidate_keys: Vec<(String, i64)> = Vec::new();
            for id_val in &id_vals {
                if let Some(row_key) = idx.lookup(id_val) {
                    if seen_keys.insert(row_key) {
                        candidate_keys.push((id_val.clone(), row_key));
                    }
                }
            }
            let mut rows: Vec<Row> = Vec::with_capacity(candidate_keys.len());
            for (id_val, key) in candidate_keys {
                match tree.get(key).map_err(store_err)? {
                    Some(payload) => {
                        let mut row = decode_to_row(&payload, &schema)?;
                        row.set(ROWKEY, Value::Int(key));
                        if eval_predicate(where_expr, &row) == Some(true) {
                            rows.push(row);
                        }
                    }
                    None => {
                        let fallback =
                            first_id_match_by_scan(store, root, &col_names, &id_val, where_expr)?;
                        rows.extend(fallback);
                    }
                }
            }
            let rs = finish_row_pipeline(
                rows,
                plan,
                &col_names,
                effective_limit,
                effective_offset,
                vec_label_is_rowid_alias,
            );
            return Ok((rs, ScanStats { decoded_rows: true }));
        }
    }

    if let (Some(where_expr), Some(cidx)) = (&bound_where, col_index) {
        if let Some(in_cols) = indexed_in_columns(where_expr, cidx) {
            let tree = store.tree(root);
            cidx.ensure_built(&tree, &col_names)?;
            let mut seen: std::collections::HashSet<i64> = std::collections::HashSet::new();
            let mut candidate_keys: Vec<i64> = Vec::new();
            for (col, value) in &in_cols {
                for &k in cidx.probe(col, value) {
                    if seen.insert(k) {
                        candidate_keys.push(k);
                    }
                }
            }
            candidate_keys.sort_unstable();
            let fetched = tree.get_many(&candidate_keys).map_err(store_err)?;
            let mut rows: Vec<Row> = Vec::with_capacity(fetched.len());
            for (key, payload) in fetched {
                let mut row = decode_to_row(&payload, &schema)?;
                row.set(ROWKEY, Value::Int(key));
                if eval_predicate(where_expr, &row) == Some(true) {
                    rows.push(row);
                }
            }
            let rs = finish_row_pipeline(
                rows,
                plan,
                &col_names,
                effective_limit,
                effective_offset,
                vec_label_is_rowid_alias,
            );
            return Ok((rs, ScanStats { decoded_rows: true }));
        }
    }

    if let Some(oidx) = ordered_index.as_deref_mut() {
        if let Some(spec) = extract_ordered_topk(plan, oidx, effective_limit, effective_offset) {
            let tree = store.tree(root);
            oidx.ensure_built(&tree, &col_names)?;
            let limit_usize = spec.limit_hint;
            let candidate_keys = oidx.candidates_desc(limit_usize, spec.ge_bound.as_deref());
            let mut rows: Vec<Row> = Vec::with_capacity(candidate_keys.len());
            for key in candidate_keys {
                if let Some(payload) = tree.get(key).map_err(store_err)? {
                    let mut row = decode_to_row(&payload, &schema)?;
                    row.set(ROWKEY, Value::Int(key));
                    if bound_where
                        .as_ref()
                        .map(|w| eval_predicate(w, &row) == Some(true))
                        .unwrap_or(true)
                    {
                        rows.push(row);
                    }
                }
            }
            let rs = finish_row_pipeline(
                rows,
                plan,
                &col_names,
                effective_limit,
                effective_offset,
                vec_label_is_rowid_alias,
            );
            return Ok((rs, ScanStats { decoded_rows: true }));
        }
    }

    if let Some(oidx) = ordered_index.as_deref_mut() {
        if let (Some(k1), Some(lim)) = (plan.order_by.as_ref(), effective_limit) {
            if k1.col == oidx.column()
                && !k1.datetime
                && plan.order_by2.is_none()
                && plan.aggregate.is_none()
                && lim > 0
            {
                let target = lim as usize + effective_offset.unwrap_or(0).max(0) as usize;
                let tree = store.tree(root);
                oidx.ensure_built(&tree, &col_names)?;
                let lower = ordered_walk_lower_bound(bound_where.as_ref(), &k1.col);
                let mut rows: Vec<Row> = Vec::new();
                for (_tag, keys) in oidx.walk_buckets(k1.desc, lower.as_ref()) {
                    for &key in keys.iter() {
                        if let Some(payload) = tree.get(key).map_err(store_err)? {
                            let mut row = decode_to_row(&payload, &schema)?;
                            row.set(ROWKEY, Value::Int(key));
                            let pass = bound_where
                                .as_ref()
                                .map(|w| eval_predicate(w, &row) == Some(true))
                                .unwrap_or(true);
                            if pass {
                                rows.push(row);
                            }
                        }
                    }
                    if rows.len() >= target {
                        break;
                    }
                }
                let rs = finish_row_pipeline(
                    rows,
                    plan,
                    &col_names,
                    effective_limit,
                    effective_offset,
                    vec_label_is_rowid_alias,
                );
                return Ok((rs, ScanStats { decoded_rows: true }));
            }
        }
    }

    if effective_limit == Some(0) && plan.aggregate.is_none() {
        return Ok((
            ResultSet {
                rows: Vec::new(),
                columns: output_columns(&plan.columns, &col_names),
            },
            ScanStats {
                decoded_rows: false,
            },
        ));
    }

    let use_selective =
        !plan.columns.is_empty() && plan.columns != ["*"] && plan.aggregate.is_none();
    let use_fast_project = use_selective && plan.order_by.is_none();
    let mut rows: Vec<Row> = Vec::new();
    let mut projected: Vec<OutRow> = Vec::new();
    if use_fast_project {
        let mut needed: std::collections::HashSet<String> = predicate_columns(bound_where.as_ref());
        for c in &plan.columns {
            if c != "*" && c != ROWID {
                needed.insert(c.clone());
            }
        }
        let mask = mask_from_names(&col_names, &needed);
        let wants_rowid = plan.columns.iter().any(|c| c == ROWID);
        store
            .tree(root)
            .scan_cells_with(|key, payload| {
                let vals = crate::rowcodec::decode_row_columns(&payload, &mask)?;
                let mut row = row_from_schema(&schema, vals);
                row.set(ROWKEY, Value::Int(key));
                if let Some(where_expr) = &bound_where {
                    if eval_predicate(where_expr, &row) != Some(true) {
                        return Ok(());
                    }
                }
                if wants_rowid {
                    resolve_rowid(&mut row, vec_label_is_rowid_alias);
                }
                let out_row: OutRow = plan
                    .columns
                    .iter()
                    .map(|c| (c.clone(), row.get_or_null(c)))
                    .collect();
                projected.push(out_row);
                Ok(())
            })
            .map_err(|e: EngineError| e)?;
    } else if use_selective {
        let mut needed: std::collections::HashSet<String> = predicate_columns(bound_where.as_ref());
        for c in &plan.columns {
            if c != "*" && c != ROWID {
                needed.insert(c.clone());
            }
        }
        if let Some(k) = &plan.order_by {
            if k.col != ROWID {
                needed.insert(k.col.clone());
            }
        }
        if let Some(k) = &plan.order_by2 {
            if k.col != ROWID {
                needed.insert(k.col.clone());
            }
        }
        let mask = mask_from_names(&col_names, &needed);
        let mut out: Vec<Row> = Vec::new();
        store
            .tree(root)
            .scan_cells_with(|key, payload| {
                let vals = crate::rowcodec::decode_row_columns(&payload, &mask)?;
                let mut row = row_from_schema(&schema, vals);
                row.set(ROWKEY, Value::Int(key));
                out.push(row);
                Ok(())
            })
            .map_err(|e: EngineError| e)?;
        if let Some(where_expr) = &bound_where {
            out.retain(|r| eval_predicate(where_expr, r) == Some(true));
        }
        rows = out;
    } else {
        let mut r = scan_rows(store, root, &col_names)?;
        if let Some(where_expr) = &bound_where {
            r.retain(|r| eval_predicate(where_expr, r) == Some(true));
        }
        rows = r;
    };

    if let Some(agg) = plan.aggregate.as_deref() {
        let rs = aggregate_scalar(
            agg,
            plan.aggregate_column.as_deref(),
            &rows,
            effective_limit,
            plan.count_alias.as_deref(),
        );
        return Ok((rs, ScanStats { decoded_rows: true }));
    }

    if plan.order_by.is_some() {
        order_rows(&mut rows, plan, &col_names);
    }

    if plan.columns.iter().any(|c| c == ROWID) {
        for r in &mut rows {
            resolve_rowid(r, vec_label_is_rowid_alias);
        }
    }

    if use_fast_project {
        if let Some(off) = effective_offset {
            if off > 0 {
                let off = off as usize;
                projected = if off >= projected.len() {
                    Vec::new()
                } else {
                    projected.split_off(off)
                };
            }
        }
        if let Some(lim) = effective_limit {
            if lim > 0 && (lim as usize) < projected.len() {
                projected.truncate(lim as usize);
            }
        }
    } else {
        if let Some(off) = effective_offset {
            if off > 0 {
                let off = off as usize;
                rows = if off >= rows.len() {
                    Vec::new()
                } else {
                    rows.split_off(off)
                };
            }
        }
        if let Some(lim) = effective_limit {
            if lim > 0 && (lim as usize) < rows.len() {
                rows.truncate(lim as usize);
            }
        }
    }

    let out = if use_fast_project {
        projected
    } else {
        project_rows(rows, &plan.columns, &col_names, vec_label_is_rowid_alias)
    };
    let cols = output_columns(&plan.columns, &col_names);
    Ok((
        ResultSet {
            rows: out,
            columns: cols,
        },
        ScanStats { decoded_rows: true },
    ))
}

#[allow(clippy::too_many_arguments)]
fn finish_row_pipeline(
    mut rows: Vec<Row>,
    plan: &SelectPlan,
    col_names: &[String],
    effective_limit: Option<i64>,
    effective_offset: Option<i64>,
    vec_label_is_alias: bool,
) -> ResultSet {
    if plan.order_by.is_some() {
        order_rows(&mut rows, plan, col_names);
    }
    if effective_limit == Some(0) {
        return ResultSet {
            rows: Vec::new(),
            columns: output_columns(&plan.columns, col_names),
        };
    }
    if plan.columns.iter().any(|c| c == ROWID) {
        for r in &mut rows {
            resolve_rowid(r, vec_label_is_alias);
        }
    }
    if let Some(off) = effective_offset {
        if off > 0 {
            let off = off as usize;
            rows = if off >= rows.len() {
                Vec::new()
            } else {
                rows.split_off(off)
            };
        }
    }
    if let Some(lim) = effective_limit {
        if lim > 0 && (lim as usize) < rows.len() {
            rows.truncate(lim as usize);
        }
    }
    let out = project_rows(rows, &plan.columns, col_names, vec_label_is_alias);
    let cols = output_columns(&plan.columns, col_names);
    ResultSet {
        rows: out,
        columns: cols,
    }
}

struct OrderedTopkSpec {
    limit_hint: usize,
    ge_bound: Option<String>,
}

fn extract_ordered_topk(
    plan: &SelectPlan,
    oidx: &OrderedColIndex,
    effective_limit: Option<i64>,
    effective_offset: Option<i64>,
) -> Option<OrderedTopkSpec> {
    let order = plan.order_by.as_ref()?;
    if !order.desc || order.col != oidx.column() {
        return None;
    }
    if plan.order_by2.is_some() {
        return None;
    }
    if effective_offset.unwrap_or(0) > 0 {
        return None;
    }
    let lim = effective_limit.or(plan.limit)?;
    if lim <= 0 {
        return None;
    }
    let limit_hint = lim as usize;

    let ge_bound = match &plan.where_clause {
        None => None,
        Some(w) => strict_ordered_lower_bound(w, oidx.column())?,
    };

    Some(OrderedTopkSpec {
        limit_hint,
        ge_bound,
    })
}

fn strict_ordered_lower_bound(expr: &Expr, ordered_col: &str) -> Option<Option<String>> {
    match expr {
        Expr::BinOp { op, left, right } if op == ">=" || op == ">" => {
            if let (Expr::Column(col), Expr::Literal(Value::Text(s))) =
                (left.as_ref(), right.as_ref())
            {
                if col == ordered_col {
                    return Some(Some(s.clone()));
                }
            }
            None
        }
        Expr::BinOp { op, left, right } if op == "AND" => {
            let lb = strict_ordered_lower_bound(left, ordered_col)?;
            let rb = strict_ordered_lower_bound(right, ordered_col)?;
            let merged = match (lb, rb) {
                (Some(a), Some(b)) => Some(if a >= b { a } else { b }),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            };
            Some(merged)
        }
        _ => None,
    }
}

fn indexed_in_columns(expr: &Expr, idx: &ColIndex) -> Option<Vec<(String, Value)>> {
    let mut out: Vec<(String, Value)> = Vec::new();
    if collect_indexed_in(expr, idx, &mut out) && !out.is_empty() {
        Some(out)
    } else {
        None
    }
}

fn collect_indexed_in(expr: &Expr, idx: &ColIndex, out: &mut Vec<(String, Value)>) -> bool {
    match expr {
        Expr::InList { operand, items, .. } => {
            if let Expr::Column(col) = operand.as_ref() {
                if idx.indexes(col) {
                    let mut vals: Vec<(String, Value)> = Vec::with_capacity(items.len());
                    for it in items {
                        match it {
                            Expr::Literal(v) => vals.push((col.clone(), v.clone())),
                            _ => return false,
                        }
                    }
                    out.extend(vals);
                    return true;
                }
            }
            false
        }
        Expr::BinOp { op, left, right } if op == "=" || op == "==" => {
            if let (Expr::Column(col), Expr::Literal(v)) = (left.as_ref(), right.as_ref()) {
                if idx.indexes(col) {
                    out.push((col.clone(), v.clone()));
                    return true;
                }
            }
            if let (Expr::Literal(v), Expr::Column(col)) = (left.as_ref(), right.as_ref()) {
                if idx.indexes(col) {
                    out.push((col.clone(), v.clone()));
                    return true;
                }
            }
            false
        }
        Expr::BinOp { op, left, right } if op == "OR" => {
            let mut l: Vec<(String, Value)> = Vec::new();
            let mut r: Vec<(String, Value)> = Vec::new();
            if collect_indexed_in(left, idx, &mut l) && collect_indexed_in(right, idx, &mut r) {
                out.extend(l);
                out.extend(r);
                true
            } else {
                false
            }
        }
        Expr::BinOp { op, left, right } if op == "AND" => {
            let mut l: Vec<(String, Value)> = Vec::new();
            if collect_indexed_in(left, idx, &mut l) {
                out.extend(l);
                return true;
            }
            let mut r: Vec<(String, Value)> = Vec::new();
            if collect_indexed_in(right, idx, &mut r) {
                out.extend(r);
                return true;
            }
            false
        }
        _ => false,
    }
}

fn collect_expr_columns(expr: &Expr, out: &mut std::collections::HashSet<String>) {
    match expr {
        Expr::Column(c) | Expr::Excluded(c) => {
            out.insert(c.clone());
            if let Some((_, tail)) = c.rsplit_once('.') {
                out.insert(tail.to_string());
            }
        }
        Expr::BinOp { left, right, .. } => {
            collect_expr_columns(left, out);
            collect_expr_columns(right, out);
        }
        Expr::UnaryOp { operand, .. } | Expr::IsNull { operand, .. } => {
            collect_expr_columns(operand, out);
        }
        Expr::InList { operand, items, .. } => {
            collect_expr_columns(operand, out);
            for it in items {
                collect_expr_columns(it, out);
            }
        }
        Expr::Coalesce(args) | Expr::FuncCall { args, .. } => {
            for a in args {
                collect_expr_columns(a, out);
            }
        }
        Expr::Literal(_) | Expr::Placeholder | Expr::NamedParam(_) => {}
    }
}

fn mask_from_names(col_names: &[String], names: &std::collections::HashSet<String>) -> Vec<bool> {
    col_names
        .iter()
        .map(|c| names.contains(c) || c == ROWID_SOURCE)
        .collect()
}

fn predicate_columns(where_expr: Option<&Expr>) -> std::collections::HashSet<String> {
    let mut names = std::collections::HashSet::new();
    if let Some(w) = where_expr {
        collect_expr_columns(w, &mut names);
    }
    names
}

fn projection_columns(projected: &[(Expr, String)]) -> std::collections::HashSet<String> {
    let mut names = std::collections::HashSet::new();
    for (e, _) in projected {
        collect_expr_columns(e, &mut names);
    }
    names
}

fn scan_rows_two_phase(
    store: &Store,
    root: u32,
    col_names: &[String],
    pred_cols: &std::collections::HashSet<String>,
    proj_cols: &std::collections::HashSet<String>,
    where_expr: Option<&Expr>,
    early_limit: Option<usize>,
) -> Result<Vec<Row>> {
    let schema = full_row_schema(col_names);
    let pred_mask = mask_from_names(col_names, pred_cols);
    let mut proj_only = proj_cols.clone();
    for c in pred_cols {
        proj_only.remove(c);
    }
    let proj_mask = mask_from_names(col_names, &proj_only);
    let need_second_pass = proj_mask.iter().any(|&b| b);

    let mut rows: Vec<Row> = Vec::new();
    const EARLY_LIMIT_SENTINEL: &str = "__scan_early_limit__";

    let scan_result: Result<()> = store.tree(root).scan_cells_with(|key, payload| {
        let vals = crate::rowcodec::decode_row_columns(&payload, &pred_mask)?;
        let mut row = row_from_schema(&schema, vals);
        row.set(ROWKEY, Value::Int(key));
        if let Some(w) = where_expr {
            if eval_predicate(w, &row) != Some(true) {
                return Ok(());
            }
        }
        if need_second_pass {
            let proj_vals = crate::rowcodec::decode_row_columns(&payload, &proj_mask)?;
            for (i, name) in col_names.iter().enumerate() {
                if proj_mask.get(i).copied().unwrap_or(false) {
                    if let Some(v) = proj_vals.get(i) {
                        row.set(name.clone(), v.clone());
                    }
                }
            }
        }
        rows.push(row);
        if let Some(n) = early_limit {
            if rows.len() >= n {
                return Err(EngineError::parse(EARLY_LIMIT_SENTINEL));
            }
        }
        Ok(())
    });

    match scan_result {
        Ok(()) => {}
        Err(ref e) if e.to_string() == EARLY_LIMIT_SENTINEL => {}
        Err(e) => return Err(e),
    }
    Ok(rows)
}

fn scan_rows(store: &Store, root: u32, col_names: &[String]) -> Result<Vec<Row>> {
    let raw = store.tree(root).full_scan().map_err(store_err)?;
    let schema = full_row_schema(col_names);
    let mut rows = Vec::with_capacity(raw.len());
    for (key, payload) in raw {
        let mut row = decode_to_row(&payload, &schema)?;
        row.set(ROWKEY, Value::Int(key));
        rows.push(row);
    }
    Ok(rows)
}

fn count_rows_no_decode(store: &Store, root: u32) -> Result<i64> {
    let n = store.tree(root).count_cells().map_err(store_err)?;
    Ok(n as i64)
}

fn aggregate_scalar(
    agg: &str,
    agg_col: Option<&str>,
    rows: &[Row],
    effective_limit: Option<i64>,
    count_alias: Option<&str>,
) -> ResultSet {
    let label = match agg {
        "count" => count_alias.unwrap_or("COUNT(*)").to_string(),
        "sum" => format!("SUM({})", agg_col.unwrap_or("")),
        "min" => format!("MIN({})", agg_col.unwrap_or("")),
        "max" => format!("MAX({})", agg_col.unwrap_or("")),
        _ => agg.to_string(),
    };
    if effective_limit == Some(0) {
        return ResultSet {
            rows: Vec::new(),
            columns: vec![label],
        };
    }
    let value = match agg {
        "count" => Value::Int(rows.len() as i64),
        "sum" => sum_aggregate(agg_col.unwrap_or(""), rows),
        "min" | "max" => {
            let col = agg_col.unwrap_or("");
            let want_max = agg == "max";
            let mut best: Value = Value::Null;
            let mut best_key: Option<(u8, crate::eval::SortKey)> = None;
            for r in rows {
                let v = r.get_or_null(col);
                if matches!(v, Value::Null) {
                    continue;
                }
                let k = order_key(&v);
                let take = match &best_key {
                    None => true,
                    Some(bk) => {
                        if want_max {
                            k > *bk
                        } else {
                            k < *bk
                        }
                    }
                };
                if take {
                    best_key = Some(k);
                    best = v;
                }
            }
            best
        }
        _ => Value::Null,
    };
    ResultSet {
        rows: vec![vec![(label.clone(), value)]],
        columns: vec![label],
    }
}

fn sum_aggregate(col: &str, rows: &[Row]) -> Value {
    let mut int_total: i64 = 0;
    let mut sum: f64 = 0.0;
    let mut c: f64 = 0.0;
    let mut is_float = false;
    let mut saw_any = false;

    fn neumaier_add(sum: &mut f64, c: &mut f64, v: f64) {
        let t = *sum + v;
        if sum.abs() >= v.abs() {
            *c += (*sum - t) + v;
        } else {
            *c += (v - t) + *sum;
        }
        *sum = t;
    }

    for r in rows {
        let addend: Option<(f64, bool)> = match r.get(col) {
            None | Some(Value::Null) => None,
            Some(Value::Int(i)) => Some((*i as f64, false)),
            Some(Value::Float(f)) => Some((*f, true)),
            Some(Value::Text(s)) => {
                if let Ok(i) = s.parse::<i64>() {
                    Some((i as f64, false))
                } else if let Ok(f) = s.parse::<f64>() {
                    Some((f, true))
                } else {
                    Some((0.0, false))
                }
            }
            Some(Value::Blob(_)) => Some((0.0, false)),
        };
        let Some((v, addend_is_float)) = addend else {
            continue;
        };
        saw_any = true;
        if addend_is_float && !is_float {
            is_float = true;
            sum = int_total as f64;
            c = 0.0;
        }
        if is_float {
            neumaier_add(&mut sum, &mut c, v);
        } else {
            int_total += v as i64;
        }
    }

    if !saw_any {
        Value::Null
    } else if is_float {
        Value::Float(sum + c)
    } else {
        Value::Int(int_total)
    }
}

fn order_rows(rows: &mut [Row], plan: &SelectPlan, col_names: &[String]) {
    let resolve = |c: &str| -> String {
        if c != ROWID {
            return c.to_string();
        }
        if col_names.iter().any(|n| n == ROWID_SOURCE) {
            ROWID_SOURCE.to_string()
        } else {
            ROWKEY.to_string()
        }
    };
    let k1 = plan.order_by.as_ref().unwrap();
    let col1 = resolve(&k1.col);
    let (desc1, dt1) = (k1.desc, k1.datetime);

    if let Some(k2) = &plan.order_by2 {
        let col2 = resolve(&k2.col);
        let (desc2, dt2) = (k2.desc, k2.datetime);
        rows.sort_by(|a, b| {
            let ka = composite_key(a, &col1, desc1, dt1, &col2, desc2, dt2);
            let kb = composite_key(b, &col1, desc1, dt1, &col2, desc2, dt2);
            ka.cmp(&kb)
        });
    } else {
        rows.sort_by(|a, b| {
            let ka = sort_value(&a.get_or_null(&col1), desc1, dt1);
            let kb = sort_value(&b.get_or_null(&col1), desc1, dt1);
            ka.cmp(&kb)
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn composite_key(
    r: &Row,
    col1: &str,
    desc1: bool,
    dt1: bool,
    col2: &str,
    desc2: bool,
    dt2: bool,
) -> (DirectedKey, DirectedKey) {
    (
        sort_value(&r.get_or_null(col1), desc1, dt1),
        sort_value(&r.get_or_null(col2), desc2, dt2),
    )
}

fn project_rows(
    rows: Vec<Row>,
    columns: &[String],
    col_names: &[String],
    vec_label_is_alias: bool,
) -> Vec<OutRow> {
    let select_star = columns == ["*"] || columns.is_empty();
    let mut out = Vec::with_capacity(rows.len());
    for mut row in rows {
        if select_star {
            let mut pairs: Vec<(String, Value)> = Vec::with_capacity(col_names.len());
            for name in col_names {
                pairs.push((name.clone(), row.get_or_null(name)));
            }
            out.push(pairs);
        } else {
            if columns.iter().any(|c| c == ROWID) {
                resolve_rowid(&mut row, vec_label_is_alias);
            }
            let pairs: Vec<(String, Value)> = columns
                .iter()
                .map(|c| (c.clone(), row.get_or_null(c)))
                .collect();
            out.push(pairs);
        }
    }
    out
}

fn output_columns(columns: &[String], col_names: &[String]) -> Vec<String> {
    if columns == ["*"] || columns.is_empty() {
        col_names.to_vec()
    } else {
        columns.to_vec()
    }
}

/// Gated on PK-alias-ness, never column presence — a plain non-PK `vec_label` column must not
/// shadow the real rowid.
fn resolve_rowid(row: &mut Row, vec_label_is_alias: bool) {
    let v = if vec_label_is_alias {
        row.get_or_null(ROWID_SOURCE)
    } else {
        row.get_or_null(ROWKEY)
    };
    row.set(ROWID, v);
}

fn first_id_match_by_scan(
    store: &Store,
    root: u32,
    col_names: &[String],
    id_val: &str,
    where_expr: &Expr,
) -> Result<Vec<Row>> {
    for row in scan_rows(store, root, col_names)? {
        if row.get("id") == Some(&Value::Text(id_val.to_string()))
            && eval_predicate(where_expr, &row) == Some(true)
        {
            return Ok(vec![row]);
        }
    }
    Ok(Vec::new())
}

fn extract_id_in(expr: &Expr) -> Option<Vec<String>> {
    if let Expr::InList { operand, items, .. } = expr {
        if let Expr::Column(col) = operand.as_ref() {
            if col == "id" && !items.is_empty() {
                let mut ids: Vec<String> = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        Expr::Literal(Value::Text(s)) => ids.push(s.clone()),
                        _ => return None,
                    }
                }
                return Some(ids);
            }
        }
    }
    None
}

fn extract_id_eq(expr: &Expr) -> Option<String> {
    if let Expr::BinOp { op, left, right } = expr {
        if op == "=" || op == "==" {
            if let (Expr::Column(name), Expr::Literal(Value::Text(s))) =
                (left.as_ref(), right.as_ref())
            {
                if name == "id" {
                    return Some(s.clone());
                }
            }
            if let (Expr::Literal(Value::Text(s)), Expr::Column(name)) =
                (left.as_ref(), right.as_ref())
            {
                if name == "id" {
                    return Some(s.clone());
                }
            }
        }
    }
    None
}

fn indexed_candidate_rows(
    store: &Store,
    root: u32,
    col_names: &[String],
    where_expr: &Expr,
    cidx: &mut ColIndex,
) -> Result<Option<Vec<Row>>> {
    let in_cols = match indexed_in_columns(where_expr, cidx) {
        Some(c) => c,
        None => return Ok(None),
    };
    let tree = store.tree(root);
    cidx.ensure_built(&tree, col_names)?;
    let mut seen: std::collections::HashSet<i64> = std::collections::HashSet::new();
    let mut candidate_keys: Vec<i64> = Vec::new();
    for (col, value) in &in_cols {
        for &k in cidx.probe(col, value) {
            if seen.insert(k) {
                candidate_keys.push(k);
            }
        }
    }
    candidate_keys.sort_unstable();
    let fetched = tree.get_many(&candidate_keys).map_err(store_err)?;
    let schema = full_row_schema(col_names);
    let mut rows: Vec<Row> = Vec::with_capacity(fetched.len());
    for (key, payload) in fetched {
        let mut row = decode_to_row(&payload, &schema)?;
        row.set(ROWKEY, Value::Int(key));
        rows.push(row);
    }
    Ok(Some(rows))
}

#[allow(clippy::too_many_arguments)]
fn execute_select_exprs(
    store: &Store,
    root: u32,
    col_names: &[String],
    bound_select_exprs: &[(Expr, String)],
    bound_where: &Option<Expr>,
    effective_limit: Option<i64>,
    effective_offset: Option<i64>,
    indexed_rows: Option<Vec<Row>>,
    plan: &SelectPlan,
    vec_label_is_alias: bool,
) -> Result<ResultSet> {
    let aliases: Vec<String> = bound_select_exprs.iter().map(|(_, a)| a.clone()).collect();
    let has_order_by = plan.order_by.is_some();
    let mut rows: Vec<Row> = match indexed_rows {
        Some(mut r) => {
            if let Some(w) = bound_where {
                r.retain(|row| eval_predicate(w, row) == Some(true));
            }
            r
        }
        None => {
            let mut pred_cols = predicate_columns(bound_where.as_ref());
            let proj_cols = projection_columns(bound_select_exprs);
            if has_order_by {
                for key in [plan.order_by.as_ref(), plan.order_by2.as_ref()]
                    .into_iter()
                    .flatten()
                {
                    if key.col != ROWID {
                        pred_cols.insert(key.col.clone());
                    }
                }
            }
            let early_limit = if has_order_by {
                None
            } else {
                effective_limit.and_then(|lim| {
                    if lim <= 0 {
                        None
                    } else {
                        let off = effective_offset.filter(|o| *o > 0).unwrap_or(0);
                        Some((lim + off) as usize)
                    }
                })
            };
            scan_rows_two_phase(
                store,
                root,
                col_names,
                &pred_cols,
                &proj_cols,
                bound_where.as_ref(),
                early_limit,
            )?
        }
    };
    for r in &mut rows {
        resolve_rowid(r, vec_label_is_alias);
    }

    if has_order_by {
        order_rows(&mut rows, plan, col_names);
    }

    if effective_limit == Some(0) {
        return Ok(ResultSet {
            rows: Vec::new(),
            columns: aliases,
        });
    }

    let mut out: Vec<OutRow> = rows
        .iter()
        .map(|r| {
            bound_select_exprs
                .iter()
                .map(|(expr, alias)| (alias.clone(), eval_scalar(expr, r)))
                .collect()
        })
        .collect();

    if let Some(off) = effective_offset {
        if off > 0 {
            let off = off as usize;
            out = if off >= out.len() {
                Vec::new()
            } else {
                out.split_off(off)
            };
        }
    }
    if let Some(lim) = effective_limit {
        if lim > 0 && (lim as usize) < out.len() {
            out.truncate(lim as usize);
        }
    }
    Ok(ResultSet {
        rows: out,
        columns: aliases,
    })
}

fn execute_group_by(
    plan: &SelectPlan,
    store: &Store,
    root: u32,
    col_names: &[String],
    bound_where: &Option<Expr>,
    effective_limit: Option<i64>,
    effective_offset: Option<i64>,
) -> Result<ResultSet> {
    let group_col = plan.group_by_col.as_ref().unwrap();
    let mut rows: Vec<Row> = scan_rows(store, root, col_names)?;
    if let Some(w) = bound_where {
        rows.retain(|r| eval_predicate(w, r) == Some(true));
    }

    let projection: Vec<(String, String, String)> = if !plan.group_select.is_empty() {
        plan.group_select
            .iter()
            .map(|g| (g.kind.clone(), g.output_name.clone(), g.source_name.clone()))
            .collect()
    } else {
        plan.columns
            .iter()
            .map(|c| ("col".to_string(), c.clone(), c.clone()))
            .collect()
    };
    let out_names: Vec<String> = projection.iter().map(|(_, o, _)| o.clone()).collect();

    let mut buckets: Vec<((u8, crate::eval::SortKey), Row, i64)> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for row in rows {
        let key = order_key(&row.get_or_null(group_col));
        let key_repr = format!("{:?}", key);
        match index.get(&key_repr) {
            Some(&i) => buckets[i].2 += 1,
            None => {
                index.insert(key_repr, buckets.len());
                buckets.push((key, row, 1));
            }
        }
    }
    buckets.sort_by(|a, b| a.0.cmp(&b.0));

    let mut grouped: Vec<(OutRow, i64)> = Vec::with_capacity(buckets.len());
    for (_key, first_row, n) in &buckets {
        let mut out_row: OutRow = Vec::with_capacity(projection.len());
        for (kind, out_name, src_name) in &projection {
            if kind == "count" {
                out_row.push((out_name.clone(), Value::Int(*n)));
            } else {
                out_row.push((out_name.clone(), first_row.get_or_null(src_name)));
            }
        }
        grouped.push((out_row, *n));
    }

    if let (Some(op), Some(rhs)) = (&plan.having_op, plan.having_value) {
        grouped.retain(|(_, n)| compare_int(op, *n, rhs));
    }

    let mut out_rows: Vec<OutRow> = grouped.into_iter().map(|(r, _)| r).collect();

    if let Some(k1) = &plan.order_by {
        let col1 = k1.col.clone();
        let (desc1, dt1) = (k1.desc, k1.datetime);
        if let Some(k2) = &plan.order_by2 {
            let col2 = k2.col.clone();
            let (desc2, dt2) = (k2.desc, k2.datetime);
            out_rows.sort_by(|a, b| {
                let ka = (
                    sort_value(&out_get(a, &col1), desc1, dt1),
                    sort_value(&out_get(a, &col2), desc2, dt2),
                );
                let kb = (
                    sort_value(&out_get(b, &col1), desc1, dt1),
                    sort_value(&out_get(b, &col2), desc2, dt2),
                );
                ka.cmp(&kb)
            });
        } else {
            out_rows.sort_by(|a, b| {
                sort_value(&out_get(a, &col1), desc1, dt1).cmp(&sort_value(
                    &out_get(b, &col1),
                    desc1,
                    dt1,
                ))
            });
        }
    }

    if effective_limit == Some(0) {
        return Ok(ResultSet {
            rows: Vec::new(),
            columns: out_names,
        });
    }
    if let Some(off) = effective_offset {
        if off > 0 {
            let off = off as usize;
            out_rows = if off >= out_rows.len() {
                Vec::new()
            } else {
                out_rows.split_off(off)
            };
        }
    }
    if let Some(lim) = effective_limit {
        if lim > 0 && (lim as usize) < out_rows.len() {
            out_rows.truncate(lim as usize);
        }
    }
    Ok(ResultSet {
        rows: out_rows,
        columns: out_names,
    })
}

fn out_get(row: &OutRow, name: &str) -> Value {
    row.iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .unwrap_or(Value::Null)
}

fn compare_int(op: &str, lhs: i64, rhs: i64) -> bool {
    match op {
        "=" | "==" => lhs == rhs,
        "!=" | "<>" => lhs != rhs,
        "<" => lhs < rhs,
        "<=" => lhs <= rhs,
        ">" => lhs > rhs,
        ">=" => lhs >= rhs,
        _ => false,
    }
}

const SCHEMA_COLS: &[&str] = &["type", "name", "tbl_name", "rootpage", "sql"];

fn execute_sqlite_master(plan: &SelectPlan, catalog: &Catalog) -> Result<ResultSet> {
    let col_names: Vec<String> = SCHEMA_COLS.iter().map(|s| s.to_string()).collect();

    let mut rows: Vec<Row> = catalog
        .sqlite_master_rows()
        .into_iter()
        .map(|r| {
            Row::from_pairs(vec![
                ("type".to_string(), Value::Text(r.object_type)),
                ("name".to_string(), Value::Text(r.name)),
                ("tbl_name".to_string(), Value::Text(r.tbl_name)),
                ("rootpage".to_string(), Value::Int(r.rootpage)),
                ("sql".to_string(), r.sql),
            ])
        })
        .collect();

    let mut binder = Binder::new(plan.params.clone(), plan.named_params.clone());
    let bound_where = match &plan.where_clause {
        Some(w) => Some(binder.bind(w)?),
        None => None,
    };
    let effective_limit = binder.resolve_limit(plan.limit, plan.limit_is_param)?;
    let effective_offset = binder.resolve_limit(plan.offset, plan.offset_is_param)?;
    binder.finish()?;

    if let Some(where_expr) = &bound_where {
        rows.retain(|r| eval_predicate(where_expr, r) == Some(true));
    }

    if let Some(agg) = plan.aggregate.as_deref() {
        return Ok(aggregate_scalar(
            agg,
            plan.aggregate_column.as_deref(),
            &rows,
            effective_limit,
            plan.count_alias.as_deref(),
        ));
    }

    Ok(finish_row_pipeline(
        rows,
        plan,
        &col_names,
        effective_limit,
        effective_offset,
        false,
    ))
}

fn execute_constant(plan: &SelectPlan, store: &Store) -> Result<ResultSet> {
    const PAGE_SIZE: i64 = 4096;
    let page_count = store.db_size().map(i64::from).unwrap_or(0);
    let estimate = page_count * PAGE_SIZE;
    let col = plan
        .aggregate_column
        .clone()
        .unwrap_or_else(|| "pgsize".to_string());
    Ok(ResultSet {
        rows: vec![vec![(col.clone(), Value::Int(estimate))]],
        columns: vec![col],
    })
}

struct Binder {
    params: std::collections::VecDeque<Value>,
    named: Option<HashMap<String, Value>>,
    seen_positional: bool,
    seen_named: bool,
}

impl Binder {
    fn new(params: Vec<Value>, named: Option<HashMap<String, Value>>) -> Self {
        Binder {
            params: params.into_iter().collect(),
            named,
            seen_positional: false,
            seen_named: false,
        }
    }

    fn bind(&mut self, expr: &Expr) -> Result<Expr> {
        match expr {
            Expr::Placeholder => {
                self.seen_positional = true;
                self.reject_mixed()?;
                let v = self.params.pop_front().ok_or_else(too_few_bindings_error)?;
                Ok(Expr::Literal(v))
            }
            Expr::NamedParam(name) => {
                self.seen_named = true;
                self.reject_mixed()?;
                let named = self.named.as_ref().ok_or_else(|| {
                    EngineError::ProgrammingError(format!(
                        "a :name placeholder requires a dict param (none supplied for {name:?})"
                    ))
                })?;
                let v = named.get(name).cloned().ok_or_else(|| {
                    EngineError::ProgrammingError(format!(
                        "no value supplied for named parameter {name:?}"
                    ))
                })?;
                Ok(Expr::Literal(v))
            }
            Expr::Literal(v) => Ok(Expr::Literal(v.clone())),
            Expr::Column(n) => Ok(Expr::Column(n.clone())),
            Expr::Excluded(n) => Ok(Expr::Excluded(n.clone())),
            Expr::BinOp { op, left, right } => Ok(Expr::BinOp {
                op: op.clone(),
                left: Box::new(self.bind(left)?),
                right: Box::new(self.bind(right)?),
            }),
            Expr::UnaryOp { op, operand } => Ok(Expr::UnaryOp {
                op: op.clone(),
                operand: Box::new(self.bind(operand)?),
            }),
            Expr::IsNull { operand, negated } => Ok(Expr::IsNull {
                operand: Box::new(self.bind(operand)?),
                negated: *negated,
            }),
            Expr::InList { operand, items, .. } => {
                let bound_items: Vec<Expr> =
                    items.iter().map(|i| self.bind(i)).collect::<Result<_>>()?;
                let text_set = if bound_items.len() >= 16
                    && bound_items
                        .iter()
                        .all(|i| matches!(i, Expr::Literal(Value::Text(_))))
                {
                    Some(std::sync::Arc::new(
                        bound_items
                            .iter()
                            .filter_map(|i| match i {
                                Expr::Literal(Value::Text(s)) => Some(s.clone()),
                                _ => None,
                            })
                            .collect::<std::collections::HashSet<String>>(),
                    ))
                } else {
                    None
                };
                Ok(Expr::InList {
                    operand: Box::new(self.bind(operand)?),
                    items: bound_items,
                    text_set,
                })
            }
            Expr::Coalesce(args) => Ok(Expr::Coalesce(
                args.iter().map(|a| self.bind(a)).collect::<Result<_>>()?,
            )),
            Expr::FuncCall { name, args } => Ok(Expr::FuncCall {
                name: name.clone(),
                args: args.iter().map(|a| self.bind(a)).collect::<Result<_>>()?,
            }),
        }
    }

    fn resolve_limit(&mut self, literal: Option<i64>, is_param: bool) -> Result<Option<i64>> {
        if !is_param {
            return Ok(literal);
        }
        self.seen_positional = true;
        self.reject_mixed()?;
        match self.params.pop_front() {
            Some(Value::Null) | None => Ok(None),
            Some(Value::Int(i)) => Ok(Some(i)),
            Some(Value::Float(f)) => Ok(Some(f as i64)),
            Some(Value::Text(s)) => Ok(s.parse::<i64>().ok()),
            Some(_) => Ok(None),
        }
    }

    fn reject_mixed(&self) -> Result<()> {
        if self.seen_positional && self.seen_named {
            return Err(EngineError::ProgrammingError(
                "cannot mix named (:name) and positional (?) parameters in one statement"
                    .to_string(),
            ));
        }
        Ok(())
    }

    fn finish(&self) -> Result<()> {
        if !self.params.is_empty() {
            return Err(too_many_bindings_error(self.params.len()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WriteOutcome {
    pub lastrowid: Option<i64>,
    pub rowcount: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxnScope {
    Own,
    Suppressed,
}

impl TxnScope {
    fn owns(self) -> bool {
        matches!(self, TxnScope::Own)
    }
}

#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct IdIndex {
    map: std::sync::Arc<HashMap<String, i64>>,
    built: bool,
}

impl IdIndex {
    pub fn new() -> Self {
        IdIndex::default()
    }

    pub fn ensure_built(&mut self, tree: &lillibrain::Tree, col_names: &[String]) -> Result<()> {
        if self.built {
            return Ok(());
        }
        let mut fresh: HashMap<String, i64> = HashMap::new();
        let Some(id_pos) = col_names.iter().position(|c| c == "id") else {
            self.map = std::sync::Arc::new(fresh);
            self.built = true;
            return Ok(());
        };
        let mut needed: std::collections::HashSet<String> = std::collections::HashSet::new();
        needed.insert("id".to_string());
        let mask = mask_from_names(col_names, &needed);
        tree.scan_cells_with(|key, payload| {
            let vals = crate::rowcodec::decode_row_columns(&payload, &mask)?;
            if let Some(Value::Text(id)) = vals.get(id_pos) {
                fresh.insert(id.clone(), key);
            }
            Ok(())
        })
        .map_err(|e: EngineError| e)?;
        self.map = std::sync::Arc::new(fresh);
        self.built = true;
        Ok(())
    }

    pub fn is_built(&self) -> bool {
        self.built
    }

    pub fn unshare(&mut self) {
        std::sync::Arc::make_mut(&mut self.map);
    }

    pub fn lookup(&self, id: &str) -> Option<i64> {
        self.map.get(id).copied()
    }

    fn insert(&mut self, id: String, key: i64) {
        if self.built {
            std::sync::Arc::make_mut(&mut self.map).insert(id, key);
        }
    }

    fn remove(&mut self, id: &str) {
        std::sync::Arc::make_mut(&mut self.map).remove(id);
    }

    fn invalidate(&mut self) {
        self.map = std::sync::Arc::new(HashMap::new());
        self.built = false;
    }
}

#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct ColIndex {
    columns: Vec<String>,
    map: std::sync::Arc<HashMap<(String, String), Vec<i64>>>,
    built: bool,
}

impl ColIndex {
    pub fn new(columns: Vec<String>) -> Self {
        ColIndex {
            columns,
            map: std::sync::Arc::new(HashMap::new()),
            built: false,
        }
    }

    pub fn is_built(&self) -> bool {
        self.built
    }

    pub fn map_is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn into_postings(self) -> HashMap<(String, String), Vec<i64>> {
        std::sync::Arc::try_unwrap(self.map).unwrap_or_else(|shared| (*shared).clone())
    }

    pub fn unshare(&mut self) {
        std::sync::Arc::make_mut(&mut self.map);
    }

    pub fn ensure_built(&mut self, tree: &lillibrain::Tree, col_names: &[String]) -> Result<()> {
        if self.built {
            return Ok(());
        }
        let mut fresh: HashMap<(String, String), Vec<i64>> = HashMap::new();
        let needed: std::collections::HashSet<String> = self.columns.iter().cloned().collect();
        let mask = mask_from_names(col_names, &needed);
        let positions: Vec<(usize, &String)> = self
            .columns
            .iter()
            .filter_map(|col| col_names.iter().position(|c| c == col).map(|p| (p, col)))
            .collect();
        tree.scan_cells_with(|key, payload| {
            let vals = crate::rowcodec::decode_row_columns(&payload, &mask)?;
            for &(pos, col) in &positions {
                let v = vals.get(pos).cloned().unwrap_or(Value::Null);
                if let Some(tag) = scalar_index_tag(&v) {
                    fresh.entry((col.clone(), tag)).or_default().push(key);
                }
            }
            Ok(())
        })
        .map_err(|e: EngineError| e)?;
        self.map = std::sync::Arc::new(fresh);
        self.built = true;
        Ok(())
    }

    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    pub fn indexes(&self, col: &str) -> bool {
        self.columns.iter().any(|c| c == col)
    }

    pub fn built(&self) -> bool {
        self.built
    }

    fn probe(&self, col: &str, value: &Value) -> &[i64] {
        match scalar_index_tag(value) {
            Some(tag) => self
                .map
                .get(&(col.to_string(), tag))
                .map(|v| v.as_slice())
                .unwrap_or(&[]),
            None => &[],
        }
    }

    fn insert_row(&mut self, row: &Row, key: i64) {
        if !self.built {
            return;
        }
        let map = std::sync::Arc::make_mut(&mut self.map);
        for col in &self.columns {
            let v = row.get_or_null(col);
            if let Some(tag) = scalar_index_tag(&v) {
                let bucket = map.entry((col.clone(), tag)).or_default();
                if !bucket.contains(&key) {
                    bucket.push(key);
                }
            }
        }
    }

    fn remove_row(&mut self, row: &Row, key: i64) {
        if !self.built {
            return;
        }
        let map = std::sync::Arc::make_mut(&mut self.map);
        for col in &self.columns {
            let v = row.get_or_null(col);
            if let Some(tag) = scalar_index_tag(&v) {
                let map_key = (col.clone(), tag);
                if let Some(bucket) = map.get_mut(&map_key) {
                    bucket.retain(|&k| k != key);
                    if bucket.is_empty() {
                        map.remove(&map_key);
                    }
                }
            }
        }
    }

    fn invalidate(&mut self) {
        self.map = std::sync::Arc::new(HashMap::new());
        self.built = false;
    }
}

fn scalar_index_tag(v: &Value) -> Option<String> {
    match v {
        Value::Null => None,
        Value::Int(i) => Some(format!("i{i}")),
        Value::Float(f) => Some(format!("f{}", f.to_bits())),
        Value::Text(s) => Some(format!("t{s}")),
        Value::Blob(b) => Some(format!("b{}", hex_lower(b))),
    }
}

#[derive(Debug, Default, Clone)]
pub struct ConflictIndex {
    per_keyset: HashMap<Vec<String>, KeysetMap>,
}

#[derive(Debug, Default, Clone)]
struct KeysetMap {
    map: HashMap<String, i64>,
    built: bool,
}

impl ConflictIndex {
    fn ensure_built(
        &mut self,
        tree: &lillibrain::Tree,
        conflict_keys: &[String],
        col_names: &[String],
    ) -> Result<()> {
        let slot = self.per_keyset.entry(conflict_keys.to_vec()).or_default();
        if slot.built {
            return Ok(());
        }
        let needed: std::collections::HashSet<String> = conflict_keys.iter().cloned().collect();
        let mask = mask_from_names(col_names, &needed);
        let positions: Vec<(usize, &String)> = conflict_keys
            .iter()
            .filter_map(|ck| col_names.iter().position(|c| c == ck).map(|p| (p, ck)))
            .collect();
        let map = &mut slot.map;
        tree.scan_cells_with(|key, payload| {
            let vals = crate::rowcodec::decode_row_columns(&payload, &mask)?;
            let mut src: HashMap<String, Value> = HashMap::with_capacity(conflict_keys.len());
            for &(pos, ck) in &positions {
                src.insert(ck.clone(), vals.get(pos).cloned().unwrap_or(Value::Null));
            }
            if let Some(ckey) = conflict_key_string(conflict_keys, &src) {
                map.insert(ckey, key);
            }
            Ok(())
        })
        .map_err(|e: EngineError| e)?;
        slot.built = true;
        Ok(())
    }

    fn built_for(&self, keyset: &[String]) -> bool {
        self.per_keyset.get(keyset).is_some_and(|s| s.built)
    }

    fn lookup(&self, keyset: &[String], ckey: &str) -> Option<i64> {
        self.per_keyset.get(keyset)?.map.get(ckey).copied()
    }

    fn insert(&mut self, keyset: &[String], ckey: String, key: i64) {
        self.per_keyset
            .entry(keyset.to_vec())
            .or_default()
            .map
            .insert(ckey, key);
    }

    fn remove(&mut self, keyset: &[String], ckey: &str) {
        if let Some(slot) = self.per_keyset.get_mut(keyset) {
            slot.map.remove(ckey);
        }
    }

    fn invalidate(&mut self) {
        self.per_keyset.clear();
    }
}

type OrderedTag = (u8, SortKey);

#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct OrderedColIndex {
    column: String,
    map: std::sync::Arc<BTreeMap<OrderedTag, Vec<i64>>>,
    built: bool,
}

impl OrderedColIndex {
    pub fn new(column: impl Into<String>) -> Self {
        OrderedColIndex {
            column: column.into(),
            map: std::sync::Arc::new(BTreeMap::new()),
            built: false,
        }
    }

    pub fn column(&self) -> &str {
        &self.column
    }

    pub fn is_built(&self) -> bool {
        self.built
    }

    pub fn unshare(&mut self) {
        std::sync::Arc::make_mut(&mut self.map);
    }

    pub fn ensure_built(&mut self, tree: &lillibrain::Tree, col_names: &[String]) -> Result<()> {
        if self.built {
            return Ok(());
        }
        let Some(col_pos) = col_names.iter().position(|c| c == &self.column) else {
            self.map = std::sync::Arc::new(BTreeMap::new());
            self.built = true;
            return Ok(());
        };
        let mut needed: std::collections::HashSet<String> = std::collections::HashSet::new();
        needed.insert(self.column.clone());
        let mask = mask_from_names(col_names, &needed);
        let mut fresh: BTreeMap<OrderedTag, Vec<i64>> = BTreeMap::new();
        tree.scan_cells_with(|key, payload| {
            let vals = crate::rowcodec::decode_row_columns(&payload, &mask)?;
            let v = vals.get(col_pos).cloned().unwrap_or(Value::Null);
            fresh.entry(order_key(&v)).or_default().push(key);
            Ok(())
        })
        .map_err(|e: EngineError| e)?;
        self.map = std::sync::Arc::new(fresh);
        self.built = true;
        Ok(())
    }

    /// The caller must decode each key, re-apply the full bound predicate, then run
    /// `order_rows` + truncate to produce the final byte-identical result.
    pub fn candidates_desc(&self, limit: usize, ge_bound: Option<&str>) -> Vec<i64> {
        let mut out: Vec<i64> = Vec::new();
        let iter: Box<dyn Iterator<Item = (&OrderedTag, &Vec<i64>)>> = match ge_bound {
            Some(lo) => Box::new(self.map.range(order_key(&Value::Text(lo.to_string()))..)),
            None => Box::new(self.map.iter()),
        };
        let buckets: Vec<(&OrderedTag, &Vec<i64>)> = iter.collect();
        for (_, keys) in buckets.iter().rev() {
            out.extend_from_slice(keys);
            if out.len() >= limit {
                break;
            }
        }
        out
    }

    pub fn insert_row(&mut self, row: &Row, key: i64) {
        if !self.built {
            return;
        }
        let tag = order_key(&row.get_or_null(&self.column));
        let map = std::sync::Arc::make_mut(&mut self.map);
        let bucket = map.entry(tag).or_default();
        let pos = bucket.partition_point(|&k| k < key);
        if bucket.get(pos) != Some(&key) {
            bucket.insert(pos, key);
        }
    }

    pub fn remove_row(&mut self, row: &Row, key: i64) {
        if !self.built {
            return;
        }
        let tag = order_key(&row.get_or_null(&self.column));
        let map = std::sync::Arc::make_mut(&mut self.map);
        if let Some(bucket) = map.get_mut(&tag) {
            bucket.retain(|&k| k != key);
            if bucket.is_empty() {
                map.remove(&tag);
            }
        }
    }

    fn walk_buckets(
        &self,
        desc: bool,
        lower: Option<&OrderedTag>,
    ) -> Vec<(&OrderedTag, &Vec<i64>)> {
        let iter: Box<dyn Iterator<Item = (&OrderedTag, &Vec<i64>)>> = match lower {
            Some(lo) => Box::new(self.map.range(lo.clone()..)),
            None => Box::new(self.map.iter()),
        };
        let mut buckets: Vec<(&OrderedTag, &Vec<i64>)> = iter.collect();
        if desc {
            buckets.reverse();
        }
        buckets
    }

    pub fn invalidate(&mut self) {
        self.map = std::sync::Arc::new(BTreeMap::new());
        self.built = false;
    }
}

fn ordered_walk_lower_bound(where_expr: Option<&Expr>, col: &str) -> Option<OrderedTag> {
    fn bound_tag(v: &Value) -> Option<OrderedTag> {
        match v {
            Value::Int(_) | Value::Float(_) => Some(order_key(v)),
            Value::Text(s) => {
                if let Ok(i) = s.parse::<i64>() {
                    Some(order_key(&Value::Int(i)))
                } else if let Ok(f) = s.parse::<f64>() {
                    Some(order_key(&Value::Float(f)))
                } else {
                    Some(order_key(v))
                }
            }
            _ => None,
        }
    }
    fn collect(e: &Expr, col: &str, best: &mut Option<OrderedTag>) {
        match e {
            Expr::BinOp { op, left, right } if op == "AND" => {
                collect(left, col, best);
                collect(right, col, best);
            }
            Expr::BinOp { op, left, right } if op == ">=" || op == ">" => {
                if let (Expr::Column(c), Expr::Literal(v)) = (left.as_ref(), right.as_ref()) {
                    if c == col {
                        if let Some(tag) = bound_tag(v) {
                            if best.as_ref().map(|b| tag > *b).unwrap_or(true) {
                                *best = Some(tag);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let mut best: Option<OrderedTag> = None;
    if let Some(w) = where_expr {
        collect(w, col, &mut best);
    }
    best
}

const CKEY_SEP: char = '\u{0}';

fn conflict_key_string(keys: &[String], source: &HashMap<String, Value>) -> Option<String> {
    let mut parts: Vec<String> = Vec::with_capacity(keys.len());
    for k in keys {
        match source.get(k).cloned().unwrap_or(Value::Null) {
            Value::Null => return None,
            Value::Int(i) => parts.push(format!("i{i}")),
            Value::Float(f) => parts.push(format!("f{}", f.to_bits())),
            Value::Text(s) => parts.push(format!("t{s}")),
            Value::Blob(b) => parts.push(format!("b{}", hex_lower(&b))),
        }
    }
    Some(parts.join(&CKEY_SEP.to_string()))
}

fn row_conflict_key(keys: &[String], row: &Row) -> Option<String> {
    let mut src: HashMap<String, Value> = HashMap::with_capacity(keys.len());
    for k in keys {
        src.insert(k.clone(), row.get_or_null(k));
    }
    conflict_key_string(keys, &src)
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

struct TxnGuard<'a> {
    store: &'a Store,
    scope: TxnScope,
    done: bool,
}

impl<'a> TxnGuard<'a> {
    fn begin(store: &'a Store, scope: TxnScope) -> Result<TxnGuard<'a>> {
        if scope.owns() {
            store.begin_write().map_err(store_err)?;
        }
        // A suppressed scope owns no transaction, so the guard is inert from the start
        // — it must never touch the caller's outer batch.
        let done = !scope.owns();
        Ok(TxnGuard { store, scope, done })
    }

    fn commit(mut self) -> Result<()> {
        if self.scope.owns() {
            self.store.commit().map_err(store_err)?;
        }
        self.done = true;
        Ok(())
    }
}

impl Drop for TxnGuard<'_> {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let _ = self.store.rollback();
    }
}

fn store_err(e: lillibrain::StoreError) -> EngineError {
    EngineError::from(e)
}

fn full_row_schema(col_names: &[String]) -> Arc<RowSchema> {
    let mut names: Vec<String> = col_names.to_vec();
    names.push(ROWKEY.to_string());
    names.push(ROWID.to_string());
    Arc::new(RowSchema::new(names))
}

fn row_from_schema(schema: &Arc<RowSchema>, mut vals: Vec<Value>) -> Row {
    if vals.len() < schema.len() {
        vals.reserve_exact(schema.len() - vals.len());
        while vals.len() < schema.len() {
            vals.push(Value::Null);
        }
    }
    Row::from_schema(schema.clone(), vals)
}

fn decode_to_row(payload: &[u8], schema: &Arc<RowSchema>) -> Result<Row> {
    let vals = decode_row(payload)?;
    Ok(row_from_schema(schema, vals))
}

fn has_autoincrement_vec_label(cols: &[ColumnMeta]) -> bool {
    cols.iter().any(|c| {
        c.name.eq_ignore_ascii_case("vec_label") && c.primary_key && c.affinity == "INTEGER"
    })
}

fn build_payload(
    cols: &[ColumnMeta],
    value_map: &HashMap<String, Value>,
    table: &str,
) -> Result<Vec<Value>> {
    let mut out: Vec<Value> = Vec::with_capacity(cols.len());
    for cm in cols {
        let supplied = value_map.get(&cm.name).cloned();
        let mut val = match supplied {
            Some(Value::Null) | None => cm.default.clone().unwrap_or(Value::Null),
            Some(v) => v,
        };
        val = coerce_affinity(val, &cm.affinity);
        out.push(val);
    }
    enforce_not_null(cols, &out, table)?;
    Ok(out)
}

fn enforce_not_null(cols: &[ColumnMeta], vals: &[Value], table: &str) -> Result<()> {
    for (cm, val) in cols.iter().zip(vals.iter()) {
        if !cm.nullable && matches!(val, Value::Null) {
            return Err(EngineError::parse(format!(
                "NOT NULL constraint failed: {table}.{}",
                cm.name
            )));
        }
    }
    Ok(())
}

pub(crate) fn resolve_conflict_keys(stmt: &InsertStmt, cols: &[ColumnMeta]) -> Vec<String> {
    if !stmt.conflict_keys.is_empty() {
        return stmt.conflict_keys.clone();
    }
    if stmt.or_ignore || stmt.or_replace {
        let pk: Vec<String> = cols
            .iter()
            .filter(|c| c.primary_key)
            .map(|c| c.name.clone())
            .collect();
        if !pk.is_empty() {
            return pk;
        }
        if let Some(first) = cols.first() {
            return vec![first.name.clone()];
        }
    }
    Vec::new()
}

fn is_auto_injected_only_keyset(keyset: &[String], names_vec_label: bool) -> bool {
    !names_vec_label && keyset.len() == 1 && keyset[0].eq_ignore_ascii_case("vec_label")
}

#[allow(clippy::too_many_arguments)]
pub fn execute_insert(
    stmt: &InsertStmt,
    store: &Store,
    meta: &MetaTable,
    catalog: &Catalog,
    root_map: &std::collections::BTreeMap<String, u32>,
    params: Vec<Value>,
    named: Option<HashMap<String, Value>>,
    scope: TxnScope,
    id_index: Option<&mut IdIndex>,
    mut conflict_index: Option<&mut ConflictIndex>,
    mut col_index: Option<&mut ColIndex>,
    mut ordered_index: Option<&mut OrderedColIndex>,
) -> Result<WriteOutcome> {
    let table = &stmt.table;
    let root = *root_map
        .get(table)
        .ok_or_else(|| EngineError::parse(format!("insert: unknown table {table:?}")))?;
    let cols = catalog.get(table)?.to_vec();
    let col_names: Vec<String> = cols.iter().map(|c| c.name.clone()).collect();
    let schema = full_row_schema(&col_names);
    let has_col_index = col_index.is_some();

    let mut binder = Binder::new(params, named);
    let mut bound_values: Vec<Value> = Vec::with_capacity(stmt.values.len());
    for v in &stmt.values {
        bound_values.push(eval_scalar(&binder.bind(v)?, &Row::new()));
    }
    binder.finish()?;

    let mut insert_cols: Vec<String> = stmt.columns.clone();
    let names_vec_label = insert_cols
        .iter()
        .any(|c| c.eq_ignore_ascii_case("vec_label"));
    let mut lastrowid: Option<i64> = None;
    if !names_vec_label && has_autoincrement_vec_label(&cols) {
        let label = match scope {
            TxnScope::Own => meta.next_vec_label(store, table)?,
            TxnScope::Suppressed => meta.next_vec_label_in_txn(store, table)?,
        };
        insert_cols.insert(0, "vec_label".to_string());
        bound_values.insert(0, Value::Int(label));
        lastrowid = Some(label);
    }

    let mut value_map: HashMap<String, Value> = HashMap::new();
    for (i, col) in insert_cols.iter().enumerate() {
        let v = bound_values.get(i).cloned().unwrap_or(Value::Null);
        value_map.insert(col.clone(), v);
    }

    let conflict_keys = resolve_conflict_keys(stmt, &cols);
    let needs_conflict_scan = (stmt.conflict_action.is_some() || stmt.or_ignore || stmt.or_replace)
        && !conflict_keys.is_empty();

    let tree = store.tree(root);

    let attempted_ckey = conflict_key_string(&conflict_keys, &value_map);

    let conflict_hit: Option<(i64, Row)> = if !needs_conflict_scan {
        None
    } else if let Some(idx) = conflict_index.as_deref_mut() {
        idx.ensure_built(&tree, &conflict_keys, &col_names)?;
        match attempted_ckey
            .as_deref()
            .and_then(|ck| idx.lookup(&conflict_keys, ck))
        {
            Some(key) => {
                let payload = tree.get(key).map_err(store_err)?;
                match payload {
                    Some(p) => Some((key, decode_to_row(&p, &schema)?)),
                    None => scan_conflict(&tree, &conflict_keys, &value_map, &col_names)?,
                }
            }
            None => None,
        }
    } else {
        scan_conflict(&tree, &conflict_keys, &value_map, &col_names)?
    };

    let next_key = tree.max_key().map_err(store_err)?.map_or(1, |k| k + 1);

    if needs_conflict_scan {
        if let Some((key, row)) = conflict_hit {
            let old_id = match row.get("id") {
                Some(Value::Text(s)) => Some(s.clone()),
                _ => None,
            };
            let old_ckey = row_conflict_key(&conflict_keys, &row);
            let new_ckey: Option<String>;
            let new_id: Option<String>;
            if stmt.conflict_action.as_deref() == Some("update") {
                let mut updated = row.clone();
                for (set_col, set_expr) in &stmt.set_clauses {
                    let new_val = match set_expr {
                        Expr::Excluded(col) => value_map.get(col).cloned().unwrap_or(Value::Null),
                        other => eval_scalar(other, &row),
                    };
                    updated.set(set_col.clone(), new_val);
                }
                new_id = match updated.get("id") {
                    Some(Value::Text(s)) => Some(s.clone()),
                    _ => None,
                };
                new_ckey = row_conflict_key(&conflict_keys, &updated);
                if new_ckey != old_ckey {
                    if let Some(nk) = &new_ckey {
                        if let Some(owner) = existing_owner_of_ckey(
                            &tree,
                            conflict_index.as_deref(),
                            &conflict_keys,
                            &col_names,
                            nk,
                        )? {
                            if owner != key {
                                return Err(integrity_unique_error(table, &conflict_keys));
                            }
                        }
                    }
                }
                let payload_vals: Vec<Value> =
                    col_names.iter().map(|cn| updated.get_or_null(cn)).collect();
                let guard = TxnGuard::begin(store, scope)?;
                enforce_not_null(&cols, &payload_vals, table)?;
                tree.insert(key, &encode_row(&payload_vals))
                    .map_err(store_err)?;
                if has_col_index {
                    meta.bump_col_generation(store, table)?;
                }
                guard.commit()?;
                if let Some(cidx) = col_index.as_deref_mut() {
                    cidx.remove_row(&row, key);
                    cidx.insert_row(&updated, key);
                }
                if let Some(oidx) = ordered_index.as_deref_mut() {
                    oidx.remove_row(&row, key);
                    oidx.insert_row(&updated, key);
                }
            } else if stmt.or_replace {
                let payload_vals = build_payload(&cols, &value_map, table)?;
                new_id = match value_map.get("id") {
                    Some(Value::Text(s)) => Some(s.clone()),
                    _ => None,
                };
                let replacement = Row::from_pairs(
                    col_names
                        .iter()
                        .cloned()
                        .zip(payload_vals.iter().cloned())
                        .collect(),
                );
                new_ckey = row_conflict_key(&conflict_keys, &replacement);
                let guard = TxnGuard::begin(store, scope)?;
                tree.insert(key, &encode_row(&payload_vals))
                    .map_err(store_err)?;
                if has_col_index {
                    meta.bump_col_generation(store, table)?;
                }
                guard.commit()?;
                if let Some(cidx) = col_index.as_deref_mut() {
                    cidx.remove_row(&row, key);
                    cidx.insert_row(&replacement, key);
                }
                if let Some(oidx) = ordered_index.as_deref_mut() {
                    oidx.remove_row(&row, key);
                    oidx.insert_row(&replacement, key);
                }
            } else {
                new_id = old_id.clone();
                new_ckey = old_ckey.clone();
            }
            if let Some(idx) = id_index {
                if new_id != old_id {
                    if let Some(old) = &old_id {
                        idx.remove(old);
                    }
                    if let Some(new) = &new_id {
                        idx.insert(new.clone(), key);
                    }
                }
            }
            if let Some(cidx) = conflict_index.as_deref_mut() {
                if cidx.built_for(&conflict_keys) && new_ckey != old_ckey {
                    if let Some(old) = &old_ckey {
                        cidx.remove(&conflict_keys, old);
                    }
                    if let Some(new) = &new_ckey {
                        cidx.insert(&conflict_keys, new.clone(), key);
                    }
                }
            }
            return Ok(WriteOutcome {
                lastrowid,
                rowcount: 0,
            });
        }
    }

    let mut enforced_keysets: Vec<(Vec<String>, Option<String>)> = Vec::new();
    if !needs_conflict_scan {
        for keyset in catalog.unique_keysets(table)? {
            if is_auto_injected_only_keyset(&keyset, names_vec_label) {
                continue;
            }
            if let Some(idx) = conflict_index.as_deref_mut() {
                idx.ensure_built(&tree, &keyset, &col_names)?;
            }
            let ck = conflict_key_string(&keyset, &value_map);
            if let Some(ck) = &ck {
                if existing_owner_of_ckey(&tree, conflict_index.as_deref(), &keyset, &col_names, ck)?
                    .is_some()
                {
                    return Err(integrity_unique_error(table, &keyset));
                }
            }
            enforced_keysets.push((keyset, ck));
        }
    }

    let payload_vals = build_payload(&cols, &value_map, table)?;
    let guard = TxnGuard::begin(store, scope)?;
    tree.insert(next_key, &encode_row(&payload_vals))
        .map_err(store_err)?;
    if has_col_index {
        meta.bump_col_generation(store, table)?;
    }
    guard.commit()?;

    if let Some(idx) = id_index {
        if let Some(Value::Text(id)) = value_map.get("id") {
            idx.insert(id.clone(), next_key);
        }
    }
    if let (Some(idx), Some(ck)) = (conflict_index.as_deref_mut(), attempted_ckey) {
        if idx.built_for(&conflict_keys) {
            idx.insert(&conflict_keys, ck, next_key);
        }
    }
    if let Some(idx) = conflict_index.as_deref_mut() {
        for (keyset, ck) in &enforced_keysets {
            if idx.built_for(keyset) {
                if let Some(ck) = ck {
                    idx.insert(keyset, ck.clone(), next_key);
                }
            }
        }
    }
    if let Some(cidx) = col_index.as_deref_mut() {
        let inserted = Row::from_pairs(
            col_names
                .iter()
                .cloned()
                .zip(payload_vals.iter().cloned())
                .collect(),
        );
        cidx.insert_row(&inserted, next_key);
    }
    if let Some(oidx) = ordered_index {
        let inserted = Row::from_pairs(
            col_names
                .iter()
                .cloned()
                .zip(payload_vals.iter().cloned())
                .collect(),
        );
        oidx.insert_row(&inserted, next_key);
    }

    Ok(WriteOutcome {
        lastrowid,
        rowcount: 1,
    })
}

fn existing_owner_of_ckey(
    tree: &lillibrain::Tree,
    conflict_index: Option<&ConflictIndex>,
    conflict_keys: &[String],
    col_names: &[String],
    ckey: &str,
) -> Result<Option<i64>> {
    if let Some(idx) = conflict_index {
        if idx.built_for(conflict_keys) {
            return Ok(idx.lookup(conflict_keys, ckey));
        }
    }
    let schema = full_row_schema(col_names);
    for (k, payload) in tree.full_scan().map_err(store_err)? {
        let row = decode_to_row(&payload, &schema)?;
        if row_conflict_key(conflict_keys, &row).as_deref() == Some(ckey) {
            return Ok(Some(k));
        }
    }
    Ok(None)
}

fn integrity_unique_error(table: &str, keyset: &[String]) -> EngineError {
    let cols = keyset
        .iter()
        .map(|c| format!("{table}.{c}"))
        .collect::<Vec<_>>()
        .join(", ");
    EngineError::Integrity(format!("UNIQUE constraint failed: {cols}"))
}

fn scan_conflict(
    tree: &lillibrain::Tree,
    conflict_keys: &[String],
    value_map: &HashMap<String, Value>,
    col_names: &[String],
) -> Result<Option<(i64, Row)>> {
    let schema = full_row_schema(col_names);
    for (key, payload) in tree.full_scan().map_err(store_err)? {
        let row = decode_to_row(&payload, &schema)?;
        let matched = conflict_keys.iter().all(|ck| {
            let lhs = row.get_or_null(ck);
            let rhs = value_map.get(ck).cloned().unwrap_or(Value::Null);
            sql_compare("=", lhs, rhs) == Some(true)
        });
        if matched {
            return Ok(Some((key, row)));
        }
    }
    Ok(None)
}

fn set_rhs_wraps_rowid(expr: &Expr) -> bool {
    match expr {
        Expr::Column(name) => name.eq_ignore_ascii_case(ROWID),
        Expr::Coalesce(args) => args.iter().any(set_rhs_wraps_rowid),
        Expr::FuncCall { args, .. } => args.iter().any(set_rhs_wraps_rowid),
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn execute_update(
    stmt: &UpdateStmt,
    store: &Store,
    meta: &MetaTable,
    catalog: &Catalog,
    root_map: &std::collections::BTreeMap<String, u32>,
    params: Vec<Value>,
    named: Option<HashMap<String, Value>>,
    scope: TxnScope,
    id_index: Option<&mut IdIndex>,
    conflict_index: Option<&mut ConflictIndex>,
    col_index: Option<&mut ColIndex>,
    ordered_index: Option<&mut OrderedColIndex>,
) -> Result<WriteOutcome> {
    let table = &stmt.table;
    let root = *root_map
        .get(table)
        .ok_or_else(|| EngineError::parse(format!("update: unknown table {table:?}")))?;
    let col_names = catalog.column_names(table)?;
    let schema = full_row_schema(&col_names);
    let tree = store.tree(root);
    let has_col_index = col_index.is_some();

    let mut binder = Binder::new(params, named);
    let mut bound_set: Vec<(String, Expr)> = Vec::with_capacity(stmt.set_clauses.len());
    for (set_col, set_expr) in &stmt.set_clauses {
        let bound = binder.bind(set_expr)?;
        if !matches!(&bound, Expr::Column(name) if name.eq_ignore_ascii_case(ROWID))
            && set_rhs_wraps_rowid(&bound)
        {
            return Err(EngineError::unsupported(
                "rowid is only supported as a bare SET RHS, not wrapped in an expression",
            ));
        }
        bound_set.push((set_col.clone(), bound));
    }
    let bound_where = match &stmt.where_clause {
        Some(w) => Some(binder.bind(w)?),
        None => None,
    };
    binder.finish()?;

    let mut to_update: Vec<(i64, Row)> = Vec::new();
    let mut skip_scan = false;
    let mut resolved_via_id_index = false;
    let mut id_index = id_index;
    let mut col_index = col_index;

    if let (Some(w), Some(idx)) = (&bound_where, id_index.as_deref_mut()) {
        if let Some(id_val) = extract_id_eq(w) {
            skip_scan = true;
            resolved_via_id_index = true;
            idx.ensure_built(&tree, &col_names)?;
            if let Some(row_key) = idx.lookup(&id_val) {
                if let Some(payload) = tree.get(row_key).map_err(store_err)? {
                    let row = decode_to_row(&payload, &schema)?;
                    if eval_predicate(w, &row) == Some(true) {
                        to_update.push((row_key, row));
                    }
                }
            } else {
                return Ok(WriteOutcome {
                    lastrowid: None,
                    rowcount: 0,
                });
            }
        }
    }

    if !skip_scan {
        if let (Some(w), Some(idx)) = (&bound_where, id_index.as_deref_mut()) {
            if let Some(id_vals) = extract_id_in(w) {
                idx.ensure_built(&tree, &col_names)?;
                skip_scan = true;
                resolved_via_id_index = true;
                let mut seen: std::collections::HashSet<i64> = std::collections::HashSet::new();
                for id_val in &id_vals {
                    match idx.lookup(id_val) {
                        Some(row_key) => {
                            if !seen.insert(row_key) {
                                continue;
                            }
                            match tree.get(row_key).map_err(store_err)? {
                                Some(payload) => {
                                    let row = decode_to_row(&payload, &schema)?;
                                    if eval_predicate(w, &row) == Some(true) {
                                        to_update.push((row_key, row));
                                    }
                                }
                                None => {
                                    for row in
                                        first_id_match_by_scan(store, root, &col_names, id_val, w)?
                                    {
                                        let matched_key = match row.get(ROWKEY) {
                                            Some(Value::Int(k)) => Some(*k),
                                            _ => None,
                                        };
                                        if let Some(k) = matched_key {
                                            if seen.insert(k) {
                                                to_update.push((k, row));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        None => {}
                    }
                }
                to_update.sort_by_key(|(k, _)| *k);
            }
        }
    }

    if !skip_scan {
        if let (Some(w), Some(cidx)) = (&bound_where, col_index.as_deref_mut()) {
            if let Some(in_cols) = indexed_in_columns(w, cidx) {
                cidx.ensure_built(&tree, &col_names)?;
                let mut seen: std::collections::HashSet<i64> = std::collections::HashSet::new();
                let mut candidate_keys: Vec<i64> = Vec::new();
                for (col, value) in &in_cols {
                    for &k in cidx.probe(col, value) {
                        if seen.insert(k) {
                            candidate_keys.push(k);
                        }
                    }
                }
                candidate_keys.sort_unstable();
                let fetched = tree.get_many(&candidate_keys).map_err(store_err)?;
                if fetched.len() != candidate_keys.len() {
                    cidx.invalidate();
                } else {
                    skip_scan = true;
                    for (key, payload) in fetched {
                        let row = decode_to_row(&payload, &schema)?;
                        if eval_predicate(w, &row) == Some(true) {
                            to_update.push((key, row));
                        }
                    }
                }
            }
        }
    }

    if !skip_scan {
        for (key, payload) in tree.full_scan().map_err(store_err)? {
            let row = decode_to_row(&payload, &schema)?;
            let pass = match &bound_where {
                None => true,
                Some(w) => eval_predicate(w, &row) == Some(true),
            };
            if pass {
                to_update.push((key, row));
            }
        }
    }

    if to_update.is_empty() {
        return Ok(WriteOutcome {
            lastrowid: None,
            rowcount: 0,
        });
    }

    let cols = catalog.get(table)?.to_vec();
    let touches_indexed_col = col_index
        .as_ref()
        .map(|cidx| bound_set.iter().any(|(c, _)| cidx.indexes(c)))
        .unwrap_or(false);
    let touches_ordered_col = ordered_index
        .as_ref()
        .map(|oidx| bound_set.iter().any(|(c, _)| c.eq_ignore_ascii_case(oidx.column())))
        .unwrap_or(false);
    let mut col_refile: Vec<(Row, Row, i64)> = Vec::new();
    let mut ordered_refile: Vec<(Row, Row, i64)> = Vec::new();
    let guard = TxnGuard::begin(store, scope)?;
    for (key, row) in &to_update {
        let mut updated = row.clone();
        for (set_col, set_expr) in &bound_set {
            let set_val = match set_expr {
                Expr::Column(name) if name.eq_ignore_ascii_case(ROWID) => Value::Int(*key),
                other => eval_scalar(other, row),
            };
            let aff = cols
                .iter()
                .find(|c| &c.name == set_col)
                .map(|c| c.affinity.as_str())
                .unwrap_or("TEXT");
            updated.set(set_col.clone(), coerce_affinity(set_val, aff));
        }
        let payload_vals: Vec<Value> = col_names.iter().map(|cn| updated.get_or_null(cn)).collect();
        tree.insert(*key, &encode_row(&payload_vals))
            .map_err(store_err)?;
        if touches_indexed_col {
            col_refile.push((row.clone(), updated.clone(), *key));
        }
        if touches_ordered_col {
            ordered_refile.push((row.clone(), updated, *key));
        }
    }
    if has_col_index && touches_indexed_col {
        meta.bump_col_generation(store, table)?;
    }
    guard.commit()?;

    if let Some(cidx) = col_index {
        for (before, after, key) in &col_refile {
            cidx.remove_row(before, *key);
            cidx.insert_row(after, *key);
        }
    }
    if let Some(oidx) = ordered_index {
        for (before, after, key) in &ordered_refile {
            oidx.remove_row(before, *key);
            oidx.insert_row(after, *key);
        }
    }

    if let Some(cidx) = conflict_index {
        cidx.invalidate();
    }

    let touched_id = bound_set.iter().any(|(c, _)| c.eq_ignore_ascii_case("id"));
    if let Some(idx) = id_index {
        if !resolved_via_id_index || touched_id {
            idx.invalidate();
        }
    }

    Ok(WriteOutcome {
        lastrowid: None,
        rowcount: to_update.len() as i64,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn execute_delete(
    stmt: &DeleteStmt,
    store: &Store,
    meta: &MetaTable,
    catalog: &Catalog,
    root_map: &std::collections::BTreeMap<String, u32>,
    params: Vec<Value>,
    named: Option<HashMap<String, Value>>,
    scope: TxnScope,
    id_index: Option<&mut IdIndex>,
    conflict_index: Option<&mut ConflictIndex>,
    col_index: Option<&mut ColIndex>,
    ordered_index: Option<&mut OrderedColIndex>,
) -> Result<WriteOutcome> {
    let table = &stmt.table;
    let root = *root_map
        .get(table)
        .ok_or_else(|| EngineError::parse(format!("delete: unknown table {table:?}")))?;
    let col_names = catalog.column_names(table)?;
    let schema = full_row_schema(&col_names);
    let tree = store.tree(root);

    let mut binder = Binder::new(params, named);
    let bound_where = match &stmt.where_clause {
        Some(w) => Some(binder.bind(w)?),
        None => None,
    };
    binder.finish()?;

    let maintain_col = col_index.as_ref().map(|cidx| cidx.built()).unwrap_or(false);
    let maintain_ordered = ordered_index.as_ref().map(|o| o.is_built()).unwrap_or(false);
    let has_col_index = col_index.is_some();

    let mut to_delete: Vec<i64> = Vec::new();
    let mut deleted_ids: Vec<String> = Vec::new();
    let mut deleted_rows: Vec<(Row, i64)> = Vec::new();
    for (key, payload) in tree.full_scan().map_err(store_err)? {
        let row = decode_to_row(&payload, &schema)?;
        let pass = match &bound_where {
            None => true,
            Some(w) => eval_predicate(w, &row) == Some(true),
        };
        if pass {
            to_delete.push(key);
            if let Value::Text(id) = row.get_or_null("id") {
                deleted_ids.push(id);
            }
            if maintain_col || maintain_ordered {
                deleted_rows.push((row, key));
            }
        }
    }

    if to_delete.is_empty() {
        return Ok(WriteOutcome {
            lastrowid: None,
            rowcount: 0,
        });
    }

    let guard = TxnGuard::begin(store, scope)?;
    for key in &to_delete {
        tree.delete(*key).map_err(store_err)?;
    }
    if has_col_index {
        meta.bump_col_generation(store, table)?;
    }
    guard.commit()?;

    if let Some(idx) = id_index {
        for id in deleted_ids {
            idx.remove(&id);
        }
    }
    if let Some(cidx) = col_index {
        for (row, key) in &deleted_rows {
            cidx.remove_row(row, *key);
        }
    }
    if let Some(oidx) = ordered_index {
        for (row, key) in &deleted_rows {
            oidx.remove_row(row, *key);
        }
    }
    if let Some(cidx) = conflict_index {
        cidx.invalidate();
    }

    Ok(WriteOutcome {
        lastrowid: None,
        rowcount: to_delete.len() as i64,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn execute_insert_many(
    stmt: &InsertStmt,
    store: &Store,
    meta: &MetaTable,
    catalog: &Catalog,
    root_map: &std::collections::BTreeMap<String, u32>,
    seq_of_params: Vec<Vec<Value>>,
    mut id_index: Option<&mut IdIndex>,
    mut conflict_index: Option<&mut ConflictIndex>,
    mut col_index: Option<&mut ColIndex>,
    mut ordered_index: Option<&mut OrderedColIndex>,
) -> Result<WriteOutcome> {
    if seq_of_params.is_empty() {
        return Ok(WriteOutcome {
            lastrowid: None,
            rowcount: 0,
        });
    }

    store.begin_write().map_err(store_err)?;
    let mut last: WriteOutcome = WriteOutcome::default();
    let mut total: i64 = 0;
    for params in seq_of_params {
        let idx = id_index.as_deref_mut();
        let cidx = conflict_index.as_deref_mut();
        let colx = col_index.as_deref_mut();
        let ordx = ordered_index.as_deref_mut();
        let outcome = match execute_insert(
            stmt,
            store,
            meta,
            catalog,
            root_map,
            params,
            None,
            TxnScope::Suppressed,
            idx,
            cidx,
            colx,
            ordx,
        ) {
            Ok(o) => o,
            Err(e) => {
                // Roll the whole batch back: a partial write must not survive.
                let _ = store.rollback();
                if let Some(idx) = id_index.as_deref_mut() {
                    idx.invalidate();
                }
                if let Some(cidx) = conflict_index.as_deref_mut() {
                    cidx.invalidate();
                }
                if let Some(colx) = col_index.as_deref_mut() {
                    colx.invalidate();
                }
                if let Some(oidx) = ordered_index.as_deref_mut() {
                    oidx.invalidate();
                }
                return Err(e);
            }
        };
        total += outcome.rowcount;
        last = outcome;
    }
    store.commit().map_err(store_err)?;

    Ok(WriteOutcome {
        lastrowid: last.lastrowid,
        rowcount: total,
    })
}
