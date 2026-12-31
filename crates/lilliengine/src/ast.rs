use lillibrain::Value;

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Literal(Value),
    Placeholder,
    NamedParam(String),
    Column(String),
    Excluded(String),
    BinOp {
        op: String,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    UnaryOp {
        op: String,
        operand: Box<Expr>,
    },
    IsNull {
        operand: Box<Expr>,
        negated: bool,
    },
    InList {
        operand: Box<Expr>,
        items: Vec<Expr>,
        text_set: Option<std::sync::Arc<std::collections::HashSet<String>>>,
    },
    Coalesce(Vec<Expr>),
    FuncCall {
        name: String,
        args: Vec<Expr>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrderKey {
    pub col: String,
    pub desc: bool,
    pub datetime: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SelectExpr {
    pub expr: Expr,
    pub output_name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GroupSelectItem {
    pub kind: String,
    pub output_name: String,
    pub source_name: String,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct SelectStmt {
    pub table: String,
    pub columns: Vec<String>,
    pub where_clause: Option<Expr>,
    pub limit: Option<i64>,
    pub limit_is_param: bool,
    pub offset: Option<i64>,
    pub offset_is_param: bool,
    pub aggregate: Option<String>,
    pub aggregate_column: Option<String>,
    pub count_alias: Option<String>,
    pub order_by: Option<OrderKey>,
    pub order_by2: Option<OrderKey>,
    pub select_exprs: Vec<SelectExpr>,
    pub group_by_col: Option<String>,
    pub group_count_alias: Option<String>,
    pub group_select: Vec<GroupSelectItem>,
    pub having_op: Option<String>,
    pub having_value: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct InsertStmt {
    pub table: String,
    pub columns: Vec<String>,
    pub values: Vec<Expr>,
    pub or_ignore: bool,
    pub or_replace: bool,
    pub conflict_keys: Vec<String>,
    pub conflict_action: Option<String>,
    pub set_clauses: Vec<(String, Expr)>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct UpdateStmt {
    pub table: String,
    pub set_clauses: Vec<(String, Expr)>,
    pub where_clause: Option<Expr>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct DeleteStmt {
    pub table: String,
    pub where_clause: Option<Expr>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DdlStmt {
    pub kind: String,
    pub raw: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Select(SelectStmt),
    Insert(InsertStmt),
    Update(UpdateStmt),
    Delete(DeleteStmt),
    Ddl(DdlStmt),
}
