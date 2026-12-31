use std::sync::{Mutex, MutexGuard};

use pyo3::import_exception;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyModule};

use crate::store::Store;

import_exception!(iai_mcp.errors, DatabaseError);
import_exception!(iai_mcp.errors, OperationalError);

fn to_pyerr(e: crate::error::StoreError) -> PyErr {
    use crate::error::StoreError as S;
    let msg = e.to_string();
    match e {
        S::Io(_) => pyo3::exceptions::PyOSError::new_err(msg),
        S::SnapshotFence { .. } => OperationalError::new_err(msg),
        S::CrcMismatch { .. }
        | S::FreelistCorruption { .. }
        | S::Integrity { .. }
        | S::PageOutOfBounds { .. } => DatabaseError::new_err(msg),
    }
}

/// Lock a mutex, failing closed if a prior operation panicked while holding it.
fn lock_fail_closed<T>(m: &Mutex<T>) -> PyResult<MutexGuard<'_, T>> {
    m.lock().map_err(|_| {
        pyo3::exceptions::PyRuntimeError::new_err(
            "store poisoned: a prior operation panicked; reopen the store",
        )
    })
}

#[pyclass(name = "Store", module = "iai_mcp_native.store")]
pub struct PyStore {
    inner: Mutex<Store>,
}

impl PyStore {
    /// Lock the inner store, failing closed if a prior call panicked while holding it.
    fn locked(&self) -> PyResult<MutexGuard<'_, Store>> {
        lock_fail_closed(&self.inner)
    }
}

#[pymethods]
impl PyStore {
    #[staticmethod]
    fn open(path: &str) -> PyResult<PyStore> {
        let store = Store::open(path).map_err(to_pyerr)?;
        Ok(PyStore {
            inner: Mutex::new(store),
        })
    }

    fn create_tree(&self) -> PyResult<u32> {
        let store = self.locked()?;
        store.create_tree().map_err(to_pyerr)
    }

    fn enable_wal_mode(&self) -> PyResult<()> {
        let store = self.locked()?;
        store.enable_wal_mode().map_err(to_pyerr)
    }

    fn is_wal_mode(&self) -> PyResult<bool> {
        let store = self.locked()?;
        Ok(store.is_wal_mode())
    }

    fn begin_write(&self) -> PyResult<()> {
        let store = self.locked()?;
        store.begin_write().map_err(to_pyerr)
    }

    fn commit(&self) -> PyResult<()> {
        let store = self.locked()?;
        store.commit().map_err(to_pyerr)
    }

    fn rollback(&self) -> PyResult<()> {
        let store = self.locked()?;
        store.rollback().map_err(to_pyerr)
    }

    fn checkpoint(&self) -> PyResult<()> {
        let store = self.locked()?;
        store.checkpoint().map_err(to_pyerr)
    }

    #[pyo3(signature = (pages=None))]
    fn set_cache_pages(&self, pages: Option<usize>) -> PyResult<()> {
        let store = self.locked()?;
        store.set_cache_pages(pages);
        Ok(())
    }

    fn insert(&self, tree_root: u32, key: i64, value: &[u8]) -> PyResult<()> {
        let store = self.locked()?;
        store.tree(tree_root).insert(key, value).map_err(to_pyerr)
    }

    fn get<'py>(
        &self,
        py: Python<'py>,
        tree_root: u32,
        key: i64,
    ) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let store = self.locked()?;
        let value = store.tree(tree_root).get(key).map_err(to_pyerr)?;
        Ok(value.map(|bytes| PyBytes::new(py, &bytes)))
    }

    fn delete(&self, tree_root: u32, key: i64) -> PyResult<()> {
        let store = self.locked()?;
        store.tree(tree_root).delete(key).map_err(to_pyerr)
    }

    fn max_key(&self, tree_root: u32) -> PyResult<Option<i64>> {
        let store = self.locked()?;
        store.tree(tree_root).max_key().map_err(to_pyerr)
    }

    fn full_scan<'py>(&self, py: Python<'py>, tree_root: u32) -> PyResult<Bound<'py, PyList>> {
        let store = self.locked()?;
        let pairs = store.tree(tree_root).full_scan().map_err(to_pyerr)?;
        pairs_to_pylist(py, pairs)
    }

    fn range_scan<'py>(
        &self,
        py: Python<'py>,
        tree_root: u32,
        lo: i64,
        hi: i64,
    ) -> PyResult<Bound<'py, PyList>> {
        let store = self.locked()?;
        let pairs = store.tree(tree_root).range_scan(lo, hi).map_err(to_pyerr)?;
        pairs_to_pylist(py, pairs)
    }

    fn check_integrity<'py>(
        &self,
        py: Python<'py>,
        tree_root: u32,
    ) -> PyResult<Bound<'py, PyList>> {
        let store = self.locked()?;
        let problems = store.check_integrity(tree_root).map_err(to_pyerr)?;
        PyList::new(py, problems)
    }

    fn db_size(&self) -> PyResult<u32> {
        let store = self.locked()?;
        store.db_size().map_err(to_pyerr)
    }

    fn free_page_count(&self) -> PyResult<u32> {
        let store = self.locked()?;
        store.free_page_count().map_err(to_pyerr)
    }

    fn read_count(&self) -> PyResult<u64> {
        let store = self.locked()?;
        Ok(store.read_count())
    }

    fn reset_read_count(&self) -> PyResult<()> {
        let store = self.locked()?;
        store.reset_read_count();
        Ok(())
    }

    fn full_scan_count(&self) -> PyResult<u64> {
        let store = self.locked()?;
        Ok(store.full_scan_count())
    }

    fn reset_full_scan_count(&self) -> PyResult<()> {
        let store = self.locked()?;
        store.reset_full_scan_count();
        Ok(())
    }
}

fn pairs_to_pylist<'py>(
    py: Python<'py>,
    pairs: Vec<(i64, Vec<u8>)>,
) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<(i64, Bound<'py, PyBytes>)> = pairs
        .into_iter()
        .map(|(key, value)| (key, PyBytes::new(py, &value)))
        .collect();
    PyList::new(py, items)
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStore>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn temp_store() -> (tempfile::TempDir, Store) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("brain.lilli");
        let store = Store::open(&path).unwrap();
        (dir, store)
    }

    #[test]
    fn unpoisoned_lock_hands_back_the_guard() {
        let (_d, store) = temp_store();
        let m = Mutex::new(store);
        assert!(lock_fail_closed(&m).is_ok());
    }

    #[test]
    fn poisoned_lock_fails_closed_instead_of_recovering() {
        let (_d, store) = temp_store();
        let m = Arc::new(Mutex::new(store));

        let m2 = Arc::clone(&m);
        let _ = std::thread::spawn(move || {
            let _guard = m2.lock().unwrap();
            panic!("simulated mid-operation panic across the boundary");
        })
        .join();

        let result = lock_fail_closed(&m);
        assert!(
            result.is_err(),
            "a poisoned store mutex must fail closed, not recover the guard"
        );
    }
}
