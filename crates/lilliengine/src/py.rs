use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyRuntimeError, PyStopIteration};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyModule, PyTuple};
use pyo3::{create_exception, import_exception};

use lillibrain::Value;

use crate::conn::{self, ColumnDesc, CursorState, RawAction};
use crate::error::EngineError;

import_exception!(iai_mcp.errors, ProgrammingError);
import_exception!(iai_mcp.errors, OperationalError);

create_exception!(
    iai_mcp_native.engine,
    SnapshotFenceError,
    OperationalError,
    "A read-only snapshot fence tripped under a concurrent checkpoint; retry the read. \
     Subclasses iai_mcp.errors.OperationalError so a broad `except OperationalError` \
     still catches it, while new code matches this exact class structurally."
);

type SharedConn = Arc<Mutex<conn::Connection>>;

fn to_pyerr(py: Python<'_>, e: EngineError) -> PyErr {
    let msg = e.to_string();
    if matches!(e, EngineError::SnapshotFence(_)) {
        return SnapshotFenceError::new_err(msg);
    }
    let errors_mod = match py.import("iai_mcp.errors") {
        Ok(m) => m,
        Err(_) => return PyRuntimeError::new_err(msg),
    };
    let exc_name = match &e {
        EngineError::ProgrammingError(_) => "ProgrammingError",
        EngineError::Corruption { .. } => "DatabaseError",
        EngineError::Integrity(_) => "IntegrityError",
        _ => "OperationalError",
    };
    match errors_mod.getattr(exc_name) {
        Ok(exc) => match exc.call1((msg.clone(),)) {
            Ok(inst) => PyErr::from_value(inst),
            Err(_) => PyRuntimeError::new_err(msg),
        },
        Err(_) => PyRuntimeError::new_err(msg),
    }
}

fn py_to_value(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = obj.extract::<bool>() {
        if obj.is_instance_of::<pyo3::types::PyBool>() {
            return Ok(Value::Int(i64::from(b)));
        }
    }
    if obj.is_instance_of::<pyo3::types::PyFloat>() {
        if let Ok(f) = obj.extract::<f64>() {
            return Ok(Value::Float(f));
        }
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(Value::Int(i));
    }
    if let Ok(f) = obj.extract::<f64>() {
        return Ok(Value::Float(f));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok(Value::Text(s));
    }
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(Value::Blob(b.as_bytes().to_vec()));
    }
    if let Some(text) = datetime_to_iso(obj)? {
        return Ok(Value::Text(text));
    }
    Err(PyRuntimeError::new_err(format!(
        "unsupported bind parameter type: {}",
        obj.get_type().name()?
    )))
}

fn datetime_to_iso(obj: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    let py = obj.py();
    let dt_mod = py.import("datetime")?;
    let datetime_cls = dt_mod.getattr("datetime")?;
    let date_cls = dt_mod.getattr("date")?;
    if obj.is_instance(&datetime_cls)? {
        let iso = obj.call_method1("isoformat", (" ",))?;
        return Ok(Some(iso.extract::<String>()?));
    }
    if obj.is_instance(&date_cls)? {
        let iso = obj.call_method0("isoformat")?;
        return Ok(Some(iso.extract::<String>()?));
    }
    Ok(None)
}

fn value_to_py<'py>(py: Python<'py>, value: &Value) -> Bound<'py, PyAny> {
    match value {
        Value::Null => py.None().into_bound(py),
        Value::Int(i) => i.into_pyobject(py).unwrap().into_any(),
        Value::Float(f) => f.into_pyobject(py).unwrap().into_any(),
        Value::Text(s) => s.into_pyobject(py).unwrap().into_any(),
        Value::Blob(b) => PyBytes::new(py, b).into_any(),
    }
}

enum Binds {
    Positional(Vec<Value>),
    Named(std::collections::HashMap<String, Value>),
}

fn extract_binds(params: Option<&Bound<'_, PyAny>>) -> PyResult<Binds> {
    let Some(p) = params else {
        return Ok(Binds::Positional(Vec::new()));
    };
    if p.is_none() {
        return Ok(Binds::Positional(Vec::new()));
    }
    if let Ok(dict) = p.cast::<pyo3::types::PyDict>() {
        let mut map = std::collections::HashMap::new();
        for (key, val) in dict.iter() {
            let key: String = key.extract()?;
            map.insert(key, py_to_value(&val)?);
        }
        return Ok(Binds::Named(map));
    }
    let mut out = Vec::new();
    for item in p.try_iter()? {
        out.push(py_to_value(&item?)?);
    }
    Ok(Binds::Positional(out))
}

#[pyclass(name = "Row", module = "iai_mcp_native.engine")]
pub struct Row {
    inner: conn::Row,
}

#[pymethods]
impl Row {
    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Ok(i) = key.extract::<isize>() {
            let len = self.inner.values.len() as isize;
            let idx = if i < 0 { len + i } else { i };
            if idx < 0 || idx >= len {
                return Err(pyo3::exceptions::PyIndexError::new_err(
                    "row index out of range",
                ));
            }
            return Ok(value_to_py(py, &self.inner.values[idx as usize]));
        }
        if let Ok(name) = key.extract::<String>() {
            return match self.inner.get_name(&name) {
                Some(v) => Ok(value_to_py(py, v)),
                None => Err(pyo3::exceptions::PyKeyError::new_err(name)),
            };
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "row index must be an int or a column name",
        ))
    }

    fn __len__(&self) -> usize {
        self.inner.values.len()
    }

    fn __iter__<'py>(slf: PyRef<'py, Self>, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let vals: Vec<Bound<'py, PyAny>> = slf
            .inner
            .values
            .iter()
            .map(|v| value_to_py(py, v))
            .collect();
        let list = pyo3::types::PyList::new(py, &vals)?;
        Ok(list.as_any().try_iter()?.into())
    }

    fn keys(&self) -> Vec<String> {
        self.inner.columns.as_ref().clone()
    }
}

fn description_tuple<'py>(py: Python<'py>, desc: &[ColumnDesc]) -> Bound<'py, PyTuple> {
    let cols: Vec<Bound<'py, PyTuple>> = desc
        .iter()
        .map(|c| {
            let slots: Vec<Bound<'py, PyAny>> = vec![
                c.name.clone().into_pyobject(py).unwrap().into_any(),
                py.None().into_bound(py),
                py.None().into_bound(py),
                py.None().into_bound(py),
                py.None().into_bound(py),
                py.None().into_bound(py),
                py.None().into_bound(py),
            ];
            PyTuple::new(py, &slots)
                .expect("PyTuple::new: allocation failure building description slot")
        })
        .collect();
    PyTuple::new(py, &cols).expect("PyTuple::new: allocation failure building description tuple")
}

const CLOSED_CURSOR_ERR: &str = "Cannot operate on a closed cursor.";

const CLOSED_CONN_ERR: &str = "Cannot operate on a closed database.";

#[pyclass(name = "Cursor", module = "iai_mcp_native.engine")]
pub struct Cursor {
    conn: Option<SharedConn>,
    state: CursorState,
}

#[pymethods]
impl Cursor {
    #[pyo3(signature = (sql, params=None))]
    fn execute<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        sql: &str,
        params: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let conn = match slf.conn.as_ref() {
            Some(c) => Arc::clone(c),
            None => return Err(ProgrammingError::new_err(CLOSED_CURSOR_ERR)),
        };
        let state = run_execute(py, &conn, sql, params)?;
        slf.state = state;
        Ok(slf)
    }

    fn executemany<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        sql: &str,
        seq_of_params: &Bound<'py, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let conn = match slf.conn.as_ref() {
            Some(c) => Arc::clone(c),
            None => return Err(ProgrammingError::new_err(CLOSED_CURSOR_ERR)),
        };
        let state = run_executemany(py, &conn, sql, seq_of_params)?;
        slf.state = state;
        Ok(slf)
    }

    fn fetchone(&mut self, py: Python<'_>) -> PyResult<Option<Py<Row>>> {
        match self.state.fetchone() {
            Some(r) => Ok(Some(Py::new(py, Row { inner: r })?)),
            None => Ok(None),
        }
    }

    fn fetchall(&mut self, py: Python<'_>) -> PyResult<Vec<Py<Row>>> {
        self.state
            .fetchall()
            .into_iter()
            .map(|r| Py::new(py, Row { inner: r }))
            .collect()
    }

    fn fetchmany(&mut self, py: Python<'_>, size: usize) -> PyResult<Vec<Py<Row>>> {
        self.state
            .fetchmany(size)
            .into_iter()
            .map(|r| Py::new(py, Row { inner: r }))
            .collect()
    }

    #[getter]
    fn description<'py>(&self, py: Python<'py>) -> Bound<'py, PyTuple> {
        description_tuple(py, &self.state.description())
    }

    #[getter]
    fn rowcount(&self) -> i64 {
        self.state.rowcount
    }

    #[getter]
    fn lastrowid(&self) -> Option<i64> {
        self.state.lastrowid
    }

    fn close(&mut self) {
        if let Some(arc) = self.conn.take() {
            release_if_last(arc);
        }
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Py<Row>> {
        match self.state.fetchone() {
            Some(r) => Ok(Py::new(py, Row { inner: r })?),
            None => Err(PyStopIteration::new_err(())),
        }
    }
}

impl Drop for Cursor {
    fn drop(&mut self) {
        if let Some(arc) = self.conn.take() {
            release_if_last(arc);
        }
    }
}

#[pyclass(name = "RawConn", module = "iai_mcp_native.engine")]
pub struct RawConn {
    conn: Option<SharedConn>,
    gate: conn::RawConn,
    #[pyo3(get, set)]
    row_factory: Option<Py<PyAny>>,
}

#[pymethods]
impl RawConn {
    #[pyo3(signature = (sql, params=None))]
    fn execute<'py>(
        &mut self,
        py: Python<'py>,
        sql: &str,
        params: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<Cursor>> {
        let conn = match self.conn.as_ref() {
            Some(c) => Arc::clone(c),
            None => return Err(ProgrammingError::new_err(CLOSED_CURSOR_ERR)),
        };
        let state = match self.gate.gate(sql) {
            RawAction::Empty => CursorState::empty(),
            RawAction::ReportQueryOnly(ro) => CursorState::query_only_report(ro),
            RawAction::Reject => {
                return Err(to_pyerr(
                    py,
                    EngineError::parse(conn::READONLY_WRITE_ERR.to_string()),
                ));
            }
            RawAction::Delegate(delegated) => run_execute(py, &conn, &delegated, params)?,
        };
        Py::new(
            py,
            Cursor {
                conn: Some(conn),
                state,
            },
        )
    }

    fn commit(&self) {}

    fn refresh(&mut self, py: Python<'_>) -> PyResult<bool> {
        let conn = match self.conn.as_ref() {
            Some(c) => Arc::clone(c),
            None => return Err(ProgrammingError::new_err(CLOSED_CURSOR_ERR)),
        };
        let result = py.detach(|| {
            let mut guard = lock(&conn);
            guard.refresh_read_view()
        });
        result.map_err(|e| to_pyerr(py, e))
    }

    fn col_index_ready(&self, table: &str) -> PyResult<bool> {
        let conn = match self.conn.as_ref() {
            Some(c) => Arc::clone(c),
            None => return Err(ProgrammingError::new_err(CLOSED_CURSOR_ERR)),
        };
        let guard = lock(&conn);
        Ok(guard.col_index_ready(table))
    }

    fn id_index_ready(&self, table: &str) -> PyResult<bool> {
        let conn = match self.conn.as_ref() {
            Some(c) => Arc::clone(c),
            None => return Err(ProgrammingError::new_err(CLOSED_CURSOR_ERR)),
        };
        let guard = lock(&conn);
        Ok(guard.id_index_ready(table))
    }

    fn ordered_index_is_built(&self, table: &str) -> PyResult<bool> {
        let conn = match self.conn.as_ref() {
            Some(c) => Arc::clone(c),
            None => return Err(ProgrammingError::new_err(CLOSED_CURSOR_ERR)),
        };
        let guard = lock(&conn);
        Ok(guard.ordered_index_is_built(table))
    }

    fn cells_visited_count(&self) -> PyResult<u64> {
        let conn = match self.conn.as_ref() {
            Some(c) => Arc::clone(c),
            None => return Err(ProgrammingError::new_err(CLOSED_CURSOR_ERR)),
        };
        let guard = lock(&conn);
        Ok(guard.cells_visited_count())
    }

    fn publish_read_models(&self, py: Python<'_>) -> PyResult<()> {
        let conn = match self.conn.as_ref() {
            Some(c) => Arc::clone(c),
            None => return Err(ProgrammingError::new_err(CLOSED_CURSOR_ERR)),
        };
        let result = py.detach(|| {
            let mut guard = lock(&conn);
            guard.publish_read_models()
        });
        result.map_err(|e| to_pyerr(py, e))
    }

    fn close(&mut self) {
        if let Some(arc) = self.conn.take() {
            release_if_last(arc);
        }
    }
}

impl Drop for RawConn {
    fn drop(&mut self) {
        if let Some(arc) = self.conn.take() {
            release_if_last(arc);
        }
    }
}

#[pyclass(name = "Connection", module = "iai_mcp_native.engine")]
pub struct Connection {
    inner: Option<SharedConn>,
    #[pyo3(get, set)]
    row_factory: Option<Py<PyAny>>,
}

impl Connection {
    fn arc(&self) -> PyResult<&SharedConn> {
        self.inner
            .as_ref()
            .ok_or_else(|| ProgrammingError::new_err(CLOSED_CONN_ERR))
    }
}

#[pymethods]
impl Connection {
    #[staticmethod]
    #[pyo3(signature = (path, embed_dim=0))]
    fn open(py: Python<'_>, path: &str, embed_dim: i64) -> PyResult<Connection> {
        let inner = py
            .detach(|| conn::Connection::open(path, embed_dim))
            .map_err(|e| to_pyerr(py, e))?;
        Ok(Connection {
            inner: Some(Arc::new(Mutex::new(inner))),
            row_factory: None,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (path, embed_dim=0))]
    fn open_read_only(py: Python<'_>, path: &str, embed_dim: i64) -> PyResult<Connection> {
        let inner = py
            .detach(|| conn::Connection::open_read_only(path, embed_dim))
            .map_err(|e| to_pyerr(py, e))?;
        Ok(Connection {
            inner: Some(Arc::new(Mutex::new(inner))),
            row_factory: None,
        })
    }

    #[pyo3(signature = (sql, params=None))]
    fn execute<'py>(
        &self,
        py: Python<'py>,
        sql: &str,
        params: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<Cursor>> {
        let inner = self.arc()?;
        let state = run_execute(py, inner, sql, params)?;
        Py::new(
            py,
            Cursor {
                conn: Some(Arc::clone(inner)),
                state,
            },
        )
    }

    fn executemany<'py>(
        &self,
        py: Python<'py>,
        sql: &str,
        seq_of_params: &Bound<'py, PyAny>,
    ) -> PyResult<Py<Cursor>> {
        let inner = self.arc()?;
        let state = run_executemany(py, inner, sql, seq_of_params)?;
        Py::new(
            py,
            Cursor {
                conn: Some(Arc::clone(inner)),
                state,
            },
        )
    }

    fn cursor(&self, py: Python<'_>) -> PyResult<Py<Cursor>> {
        let inner = self.arc()?;
        Py::new(
            py,
            Cursor {
                conn: Some(Arc::clone(inner)),
                state: CursorState::empty(),
            },
        )
    }

    /// The GIL is released while waiting for the connection mutex: a busy writer must never
    /// stall the whole interpreter through this call.
    fn export_built_indexes(&self, py: Python<'_>) -> PyResult<IndexSnapshot> {
        let arc = self.arc()?;
        let inner = py.detach(move || {
            let guard = lock(&arc);
            guard.export_built_indexes()
        });
        Ok(IndexSnapshot { inner })
    }

    fn try_export_built_indexes(&self, _py: Python<'_>) -> PyResult<Option<IndexSnapshot>> {
        let arc = self.arc()?;
        match arc.try_lock() {
            Ok(guard) => Ok(Some(IndexSnapshot {
                inner: guard.export_built_indexes(),
            })),
            Err(std::sync::TryLockError::WouldBlock) => Ok(None),
            Err(std::sync::TryLockError::Poisoned(e)) => Ok(Some(IndexSnapshot {
                inner: e.into_inner().export_built_indexes(),
            })),
        }
    }

    fn adopt_built_indexes(&self, py: Python<'_>, snapshot: &IndexSnapshot) -> PyResult<()> {
        let arc = self.arc()?;
        let inner = snapshot.inner.clone();
        py.detach(move || {
            let mut guard = lock(&arc);
            guard.adopt_built_indexes(&inner);
        });
        Ok(())
    }

    fn share(&self) -> PyResult<Connection> {
        let inner = self.arc()?;
        Ok(Connection {
            inner: Some(Arc::clone(inner)),
            row_factory: None,
        })
    }

    #[pyo3(signature = (read_only=false))]
    fn raw_conn(&self, py: Python<'_>, read_only: bool) -> PyResult<Py<RawConn>> {
        let inner = self.arc()?;
        Py::new(
            py,
            RawConn {
                conn: Some(Arc::clone(inner)),
                gate: conn::RawConn::new(read_only),
                row_factory: None,
            },
        )
    }

    fn commit(&self, py: Python<'_>) -> PyResult<()> {
        let mut guard = lock(self.arc()?);
        guard.commit().map_err(|e| to_pyerr(py, e))
    }

    fn rollback(&self, py: Python<'_>) -> PyResult<()> {
        let mut guard = lock(self.arc()?);
        guard.rollback().map_err(|e| to_pyerr(py, e))
    }

    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        let Some(arc) = self.inner.take() else {
            return Ok(());
        };
        {
            let mut guard = lock(&arc);
            guard.flush_only().map_err(|e| to_pyerr(py, e))?;
            if Arc::strong_count(&arc) == 1 {
                guard.release_file().map_err(|e| to_pyerr(py, e))?;
            }
        }
        Ok(())
    }

    #[getter]
    fn is_closed(&self) -> bool {
        match self.inner.as_ref() {
            None => true,
            Some(inner) => !lock(inner).is_open(),
        }
    }

    fn set_vec_label_hwm(&self, py: Python<'_>, table: &str, value: i64) -> PyResult<()> {
        let guard = lock(self.arc()?);
        guard
            .set_vec_label_hwm(table, value)
            .map_err(|e| to_pyerr(py, e))
    }

    fn persist_col_indexes(&self, py: Python<'_>) -> PyResult<()> {
        let mut guard = lock(self.arc()?);
        guard.persist_col_indexes().map_err(|e| to_pyerr(py, e))
    }

    fn publish_read_models(&self, py: Python<'_>) -> PyResult<()> {
        let inner = Arc::clone(self.arc()?);
        let result = py.detach(|| {
            let mut guard = lock(&inner);
            guard.publish_read_models()
        });
        result.map_err(|e| to_pyerr(py, e))
    }

    fn col_index_ready(&self, table: &str) -> PyResult<bool> {
        let guard = lock(self.arc()?);
        Ok(guard.col_index_ready(table))
    }

    fn id_index_ready(&self, table: &str) -> PyResult<bool> {
        let guard = lock(self.arc()?);
        Ok(guard.id_index_ready(table))
    }

    fn ordered_index_is_built(&self, table: &str) -> PyResult<bool> {
        let guard = lock(self.arc()?);
        Ok(guard.ordered_index_is_built(table))
    }

    #[getter]
    fn in_transaction(&self) -> bool {
        match self.inner.as_ref() {
            None => false,
            Some(inner) => lock(inner).in_transaction(),
        }
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn full_scan_count(&self) -> PyResult<u64> {
        let guard = lock(self.arc()?);
        Ok(guard.full_scan_count())
    }

    fn reset_full_scan_count(&self) -> PyResult<()> {
        let guard = lock(self.arc()?);
        guard.reset_full_scan_count();
        Ok(())
    }

    fn cells_visited_count(&self) -> PyResult<u64> {
        let guard = lock(self.arc()?);
        Ok(guard.cells_visited_count())
    }

    fn reset_cells_visited_count(&self) -> PyResult<()> {
        let guard = lock(self.arc()?);
        guard.reset_cells_visited_count();
        Ok(())
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        exc_type: &Bound<'_, PyAny>,
        _exc_val: &Bound<'_, PyAny>,
        _exc_tb: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let mut guard = lock(self.arc()?);
        if exc_type.is_none() {
            guard.commit().map_err(|e| to_pyerr(py, e))?;
        } else {
            guard.rollback().map_err(|e| to_pyerr(py, e))?;
        }
        Ok(false)
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        if let Some(arc) = self.inner.take() {
            release_if_last(arc);
        }
    }
}

fn lock(conn: &SharedConn) -> std::sync::MutexGuard<'_, conn::Connection> {
    conn.lock().unwrap_or_else(|e| e.into_inner())
}

fn release_if_last(arc: SharedConn) {
    if Arc::strong_count(&arc) == 1 {
        let mut guard = arc.lock().unwrap_or_else(|e| e.into_inner());
        let _ = guard.release_file();
    }
}

fn run_execute(
    py: Python<'_>,
    conn: &SharedConn,
    sql: &str,
    params: Option<&Bound<'_, PyAny>>,
) -> PyResult<CursorState> {
    let binds = extract_binds(params)?;
    let result = py.detach(|| {
        let mut guard = lock(conn);
        match binds {
            Binds::Positional(p) => guard.execute(sql, p),
            Binds::Named(m) => guard.execute_named(sql, m),
        }
    });
    result.map_err(|e| to_pyerr(py, e))
}

fn run_executemany(
    py: Python<'_>,
    conn: &SharedConn,
    sql: &str,
    seq_of_params: &Bound<'_, PyAny>,
) -> PyResult<CursorState> {
    let mut seq: Vec<Vec<Value>> = Vec::new();
    for row in seq_of_params.try_iter()? {
        let row = row?;
        let mut params = Vec::new();
        for item in row.try_iter()? {
            params.push(py_to_value(&item?)?);
        }
        seq.push(params);
    }
    let result = py.detach(|| {
        let mut guard = lock(conn);
        guard.executemany(sql, seq)
    });
    result.map_err(|e| to_pyerr(py, e))
}

#[pyclass]
pub struct IndexSnapshot {
    inner: conn::IndexSnapshot,
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Connection>()?;
    m.add_class::<Cursor>()?;
    m.add_class::<Row>()?;
    m.add_class::<RawConn>()?;
    m.add_class::<IndexSnapshot>()?;
    m.add(
        "SnapshotFenceError",
        m.py().get_type::<SnapshotFenceError>(),
    )?;
    Ok(())
}
