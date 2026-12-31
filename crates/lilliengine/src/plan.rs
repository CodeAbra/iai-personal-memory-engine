use lillibrain::Value;

use crate::ast::{Expr, GroupSelectItem, OrderKey, SelectExpr, SelectStmt};
use crate::catalog::Catalog;
use crate::error::{EngineError, Result};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ScanType {
    #[default]
    Full,
    Constant,
    SqliteMaster,
}

#[derive(Debug, Clone, Default)]
pub struct SelectPlan {
    pub table: String,
    pub scan_type: ScanTypeField,
    pub columns: Vec<String>,
    pub where_clause: Option<Expr>,
    pub limit: Option<i64>,
    pub limit_is_param: bool,
    pub offset: Option<i64>,
    pub offset_is_param: bool,
    pub params: Vec<Value>,
    pub named_params: Option<std::collections::HashMap<String, Value>>,
    pub aggregate: Option<String>,
    pub aggregate_column: Option<String>,
    pub count_alias: Option<String>,
    pub order_by: Option<OrderKey>,
    pub order_by2: Option<OrderKey>,
    pub select_exprs: Vec<SelectExpr>,
    pub group_by_col: Option<String>,
    pub group_select: Vec<GroupSelectItem>,
    pub having_op: Option<String>,
    pub having_value: Option<i64>,
}

pub type ScanTypeField = ScanType;

const VIRTUAL_TABLES: &[&str] = &["dbstat"];

const SCHEMA_TABLES: &[&str] = &["sqlite_master", "sqlite_schema"];

pub fn plan_select(
    stmt: &SelectStmt,
    catalog: &Catalog,
    params: Vec<Value>,
    named_params: Option<std::collections::HashMap<String, Value>>,
) -> Result<SelectPlan> {
    let table = stmt.table.clone();
    let is_virtual = VIRTUAL_TABLES
        .iter()
        .any(|v| v.eq_ignore_ascii_case(&table));
    let is_schema = SCHEMA_TABLES.iter().any(|v| v.eq_ignore_ascii_case(&table));

    let scan_type = if is_virtual {
        ScanType::Constant
    } else if is_schema {
        ScanType::SqliteMaster
    } else {
        catalog.column_names(&table)?;
        ScanType::Full
    };

    Ok(SelectPlan {
        table,
        scan_type,
        columns: stmt.columns.clone(),
        where_clause: stmt.where_clause.clone(),
        limit: stmt.limit,
        limit_is_param: stmt.limit_is_param,
        offset: stmt.offset,
        offset_is_param: stmt.offset_is_param,
        params,
        named_params,
        aggregate: stmt.aggregate.clone(),
        aggregate_column: stmt.aggregate_column.clone(),
        count_alias: stmt.count_alias.clone(),
        order_by: stmt.order_by.clone(),
        order_by2: stmt.order_by2.clone(),
        select_exprs: stmt.select_exprs.clone(),
        group_by_col: stmt.group_by_col.clone(),
        group_select: stmt.group_select.clone(),
        having_op: stmt.having_op.clone(),
        having_value: stmt.having_value,
    })
}

pub fn too_few_bindings_error() -> EngineError {
    EngineError::ProgrammingError(
        "Incorrect number of bindings supplied: too few parameters for '?' placeholders"
            .to_string(),
    )
}

pub fn too_many_bindings_error(surplus: usize) -> EngineError {
    EngineError::ProgrammingError(format!(
        "Incorrect number of bindings supplied: {surplus} surplus parameter(s)"
    ))
}
