use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use thiserror::Error;

use crate::index;
use crate::tokenize::feature_id;
use crate::xref_compaction;
use crate::xref_scan::XrefKind;
use crate::xref_segment::{XrefSegment, XrefSegmentError};

const MANIFEST_MAGIC_V1: &[u8; 8] = b"LXRFMNF1";
const MANIFEST_MAGIC_V2: &[u8; 8] = b"LXRFMNF2";
const MANIFEST_FILE: &str = "manifest.lxman";

#[derive(Debug, Error)]
pub enum XrefIndexError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("xref manifest corrupt: {0}")]
    Corrupt(String),
    #[error(transparent)]
    Segment(#[from] XrefSegmentError),
    #[error(transparent)]
    WholeFile(#[from] index::IndexError),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct XrefHandle {
    pub(crate) id: u32,
    pub(crate) file_name: String,
}

fn manifest_path(store_root: &Path) -> PathBuf {
    store_root.join(MANIFEST_FILE)
}

pub(crate) struct XrefManifestState {
    pub(crate) handles: Vec<XrefHandle>,
    pub(crate) file_index: HashMap<String, (u32, u32, u64)>,
    pub(crate) tombstones: HashSet<(u32, u32)>,
}

pub(crate) fn load_manifest(store_root: &Path) -> Result<Vec<XrefHandle>, XrefIndexError> {
    Ok(load_manifest_full(store_root)?.handles)
}

pub(crate) fn load_manifest_full(store_root: &Path) -> Result<XrefManifestState, XrefIndexError> {
    let path = manifest_path(store_root);
    if !path.exists() {
        return Ok(XrefManifestState {
            handles: Vec::new(),
            file_index: HashMap::new(),
            tombstones: HashSet::new(),
        });
    }
    let raw = fs::read(&path)?;
    if raw.len() < 12 {
        return Err(XrefIndexError::Corrupt("not an xref manifest file".into()));
    }
    let magic: [u8; 8] = raw[..8].try_into().unwrap();
    let is_v2 = if magic == *MANIFEST_MAGIC_V2 {
        true
    } else if magic == *MANIFEST_MAGIC_V1 {
        false
    } else {
        return Err(XrefIndexError::Corrupt("not an xref manifest file".into()));
    };
    let stored_crc = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    let payload = &raw[12..];
    if crc32fast::hash(payload) != stored_crc {
        return Err(XrefIndexError::Corrupt(
            "xref manifest CRC mismatch".into(),
        ));
    }

    let need = |off: usize, len: usize| -> Result<(), XrefIndexError> {
        if off + len > payload.len() {
            Err(XrefIndexError::Corrupt("truncated xref manifest".into()))
        } else {
            Ok(())
        }
    };

    let mut off = 0usize;
    need(off, 4)?;
    let segment_count = u32::from_le_bytes(payload[off..off + 4].try_into().unwrap()) as usize;
    off += 4;
    need(off, segment_count.saturating_mul(6))?;

    let mut handles = Vec::with_capacity(segment_count);
    for _ in 0..segment_count {
        need(off, 4)?;
        let id = u32::from_le_bytes(payload[off..off + 4].try_into().unwrap());
        off += 4;
        need(off, 2)?;
        let name_len = u16::from_le_bytes(payload[off..off + 2].try_into().unwrap()) as usize;
        off += 2;
        need(off, name_len)?;
        let name = std::str::from_utf8(&payload[off..off + name_len])
            .map_err(|_| XrefIndexError::Corrupt("non-utf8 segment name".into()))?
            .to_string();
        off += name_len;
        handles.push(XrefHandle {
            id,
            file_name: name,
        });
    }

    let mut file_index: HashMap<String, (u32, u32, u64)> = HashMap::new();
    let mut tombstones: HashSet<(u32, u32)> = HashSet::new();

    if is_v2 {
        need(off, 4)?;
        let file_index_count =
            u32::from_le_bytes(payload[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        need(off, file_index_count.saturating_mul(18))?;
        for _ in 0..file_index_count {
            need(off, 2)?;
            let path_len = u16::from_le_bytes(payload[off..off + 2].try_into().unwrap()) as usize;
            off += 2;
            need(off, path_len)?;
            let path = std::str::from_utf8(&payload[off..off + path_len])
                .map_err(|_| XrefIndexError::Corrupt("non-utf8 file-index path".into()))?
                .to_string();
            off += path_len;
            need(off, 16)?;
            let segment_id = u32::from_le_bytes(payload[off..off + 4].try_into().unwrap());
            let file_id = u32::from_le_bytes(payload[off + 4..off + 8].try_into().unwrap());
            let content_hash = u64::from_le_bytes(payload[off + 8..off + 16].try_into().unwrap());
            off += 16;
            file_index.insert(path, (segment_id, file_id, content_hash));
        }

        need(off, 4)?;
        let tombstone_count =
            u32::from_le_bytes(payload[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        need(off, tombstone_count.saturating_mul(8))?;
        for _ in 0..tombstone_count {
            need(off, 8)?;
            let segment_id = u32::from_le_bytes(payload[off..off + 4].try_into().unwrap());
            let file_id = u32::from_le_bytes(payload[off + 4..off + 8].try_into().unwrap());
            tombstones.insert((segment_id, file_id));
            off += 8;
        }
    }

    if off != payload.len() {
        return Err(XrefIndexError::Corrupt(
            "trailing bytes after xref manifest payload".into(),
        ));
    }

    Ok(XrefManifestState {
        handles,
        file_index,
        tombstones,
    })
}

fn save_manifest(store_root: &Path, state: &XrefManifestState) -> Result<(), XrefIndexError> {
    let mut payload: Vec<u8> = Vec::new();
    payload.extend_from_slice(&(state.handles.len() as u32).to_le_bytes());
    for h in &state.handles {
        payload.extend_from_slice(&h.id.to_le_bytes());
        let name_bytes = h.file_name.as_bytes();
        payload.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        payload.extend_from_slice(name_bytes);
    }

    let mut file_index_entries: Vec<(&String, &(u32, u32, u64))> =
        state.file_index.iter().collect();
    file_index_entries.sort_by(|a, b| a.0.cmp(b.0));
    payload.extend_from_slice(&(file_index_entries.len() as u32).to_le_bytes());
    for (path, &(segment_id, file_id, content_hash)) in file_index_entries {
        let path_bytes = path.as_bytes();
        payload.extend_from_slice(&(path_bytes.len() as u16).to_le_bytes());
        payload.extend_from_slice(path_bytes);
        payload.extend_from_slice(&segment_id.to_le_bytes());
        payload.extend_from_slice(&file_id.to_le_bytes());
        payload.extend_from_slice(&content_hash.to_le_bytes());
    }

    let mut tombstone_entries: Vec<&(u32, u32)> = state.tombstones.iter().collect();
    tombstone_entries.sort();
    payload.extend_from_slice(&(tombstone_entries.len() as u32).to_le_bytes());
    for &(segment_id, file_id) in tombstone_entries {
        payload.extend_from_slice(&segment_id.to_le_bytes());
        payload.extend_from_slice(&file_id.to_le_bytes());
    }

    let crc = crc32fast::hash(&payload);
    let path = manifest_path(store_root);
    let tmp = path.with_extension("tmp-xrefmanifest");
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(MANIFEST_MAGIC_V2)?;
        f.write_all(&crc.to_le_bytes())?;
        f.write_all(&payload)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, &path)?;
    Ok(())
}

fn segment_file_name(id: u32) -> String {
    format!("xref-{id}.lxidx")
}

fn batch_corpus_root(paths: &[PathBuf]) -> PathBuf {
    let mut root: Option<PathBuf> = None;
    for p in paths {
        let dir = p.parent().unwrap_or_else(|| Path::new(""));
        root = Some(match root {
            None => dir.to_path_buf(),
            Some(prev) => common_ancestor(&prev, dir),
        });
    }
    root.unwrap_or_else(|| PathBuf::from("."))
}

fn common_ancestor(a: &Path, b: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for (ca, cb) in a.components().zip(b.components()) {
        if ca != cb {
            break;
        }
        out.push(ca.as_os_str());
    }
    out
}

pub fn append_batch(store_root: &Path, paths: &[PathBuf]) -> Result<(), XrefIndexError> {
    if paths.is_empty() {
        return Ok(());
    }

    fs::create_dir_all(store_root)?;
    let mut state = load_manifest_full(store_root)?;

    let corpus_root = batch_corpus_root(paths);
    let (segment, new_tombstones) =
        XrefSegment::build_incremental(paths, &corpus_root, &state.file_index)?;
    if segment.files.is_empty() && new_tombstones.is_empty() {
        return Ok(());
    }

    let id = state.handles.iter().map(|h| h.id).max().unwrap_or(0) + 1;
    let file_name = segment_file_name(id);
    let file_hashes = segment.file_hashes();
    segment.save(&store_root.join(&file_name))?;

    state.handles.push(XrefHandle {
        id,
        file_name: file_name.clone(),
    });
    for (slot, (path, hash)) in file_hashes.into_iter().enumerate() {
        state.file_index.insert(path, (id, slot as u32, hash));
    }
    for t in new_tombstones {
        state.tombstones.insert(t);
    }
    save_manifest(store_root, &state)?;

    if xref_compaction::should_compact(state.handles.len()) {
        let prior_handles = state.handles.clone();
        match xref_compaction::compact(store_root, &state.handles, &state.tombstones) {
            Ok((merged_handle, source_ids)) => {
                match XrefSegment::load(&store_root.join(&merged_handle.file_name)) {
                    Ok(merged_seg) => {
                        let mut next_handles: Vec<XrefHandle> = prior_handles
                            .iter()
                            .filter(|h| !source_ids.contains(&h.id))
                            .cloned()
                            .collect();
                        next_handles.push(merged_handle.clone());

                        let mut rebuilt_file_index: HashMap<String, (u32, u32, u64)> =
                            HashMap::new();
                        for (slot, f) in merged_seg.files.iter().enumerate() {
                            rebuilt_file_index
                                .insert(f.path.clone(), (merged_handle.id, slot as u32, f.content_hash));
                        }

                        let remaining_tombstones: HashSet<(u32, u32)> = state
                            .tombstones
                            .into_iter()
                            .filter(|(seg_id, _)| !source_ids.contains(seg_id))
                            .collect();

                        let next_state = XrefManifestState {
                            handles: next_handles,
                            file_index: rebuilt_file_index,
                            tombstones: remaining_tombstones,
                        };
                        save_manifest(store_root, &next_state)?;
                        xref_compaction::delete_sources(store_root, &source_ids, &prior_handles);
                    }
                    Err(err) => {
                        eprintln!(
                            "iai_mcp_tools_core: xref compaction produced an unreadable merged segment ({err}); manifest swap skipped for this round"
                        );
                    }
                }
            }
            Err(err) => {
                eprintln!(
                    "iai_mcp_tools_core: xref compaction skipped for this append ({err}); active segment count remains {}",
                    prior_handles.len()
                );
            }
        }
    }

    Ok(())
}

fn merge_base_with_injections(
    base: &[(String, f64)],
    edges_by_from: &HashMap<String, Vec<String>>,
) -> (Vec<(String, f64)>, usize) {
    let mut seen: HashSet<String> = HashSet::new();
    let mut ranked: Vec<(String, f64)> = Vec::with_capacity(base.len());
    for (path, score) in base {
        if seen.insert(path.clone()) {
            ranked.push((path.clone(), *score));
        }
    }

    let mut injected_count = 0usize;
    for (path, score) in base {
        if let Some(targets) = edges_by_from.get(path) {
            for target in targets {
                if seen.insert(target.clone()) {
                    ranked.push((target.clone(), *score));
                    injected_count += 1;
                }
            }
        }
    }

    (ranked, injected_count)
}

pub fn search(
    store_root: &Path,
    xref_store_root: &Path,
    query: &str,
    k: usize,
) -> Result<Vec<(String, f64)>, XrefIndexError> {
    let base = index::search(store_root, query, k)?;

    let manifest = load_manifest_full(xref_store_root)?;
    let mut edges_by_from: HashMap<String, Vec<String>> = HashMap::new();
    for handle in &manifest.handles {
        let seg = match XrefSegment::load(&xref_store_root.join(&handle.file_name)) {
            Ok(s) => s,
            Err(err) => {
                eprintln!(
                    "iai_mcp_tools_core: skipping unloadable xref segment {} during search: {err}",
                    handle.file_name
                );
                continue;
            }
        };
        for edge in &seg.edges {
            let Some(to_slot) = edge.to_slot else {
                continue;
            };
            if manifest.tombstones.contains(&(handle.id, edge.from_slot))
                || manifest.tombstones.contains(&(handle.id, to_slot))
            {
                continue;
            }
            let from_path = seg.files[edge.from_slot as usize].path.clone();
            let to_path = seg.files[to_slot as usize].path.clone();
            edges_by_from.entry(from_path).or_default().push(to_path);
        }
    }

    let (ranked, _injected_count) = merge_base_with_injections(&base, &edges_by_from);
    Ok(ranked)
}

struct EdgeRow {
    from_path: String,
    to_path: Option<String>,
    name: String,
    kind: XrefKind,
}

struct SymbolCsr {
    token_lookup: HashMap<u32, u32>,
    offsets: Vec<u32>,
    row_ids: Vec<u32>,
}

fn build_symbol_csr(rows: &[EdgeRow]) -> SymbolCsr {
    let mut token_lookup: HashMap<u32, u32> = HashMap::new();
    let mut token_row_count: Vec<u32> = Vec::new();
    let mut raw: Vec<(u32, u32)> = Vec::new();

    for (idx, row) in rows.iter().enumerate() {
        let fid = feature_id(&row.name.to_lowercase());
        let compact_id = match token_lookup.get(&fid) {
            Some(&id) => id,
            None => {
                let id = token_lookup.len() as u32;
                token_lookup.insert(fid, id);
                id
            }
        };
        if compact_id as usize == token_row_count.len() {
            token_row_count.push(0);
        }
        token_row_count[compact_id as usize] += 1;
        raw.push((compact_id, idx as u32));
    }

    let ntokens = token_lookup.len();
    let mut offsets = Vec::with_capacity(ntokens + 1);
    offsets.push(0u32);
    for &c in &token_row_count {
        offsets.push(offsets.last().unwrap() + c);
    }
    let total = raw.len();
    let mut row_ids = vec![0u32; total];
    let mut cursor: Vec<u32> = offsets[..ntokens].to_vec();
    for (compact_id, row_idx) in raw {
        let pos = cursor[compact_id as usize] as usize;
        row_ids[pos] = row_idx;
        cursor[compact_id as usize] += 1;
    }

    SymbolCsr {
        token_lookup,
        offsets,
        row_ids,
    }
}

fn load_all_edge_rows(xref_store_root: &Path) -> Result<Vec<EdgeRow>, XrefIndexError> {
    let manifest = load_manifest_full(xref_store_root)?;
    let mut rows = Vec::new();
    for handle in &manifest.handles {
        let seg = match XrefSegment::load(&xref_store_root.join(&handle.file_name)) {
            Ok(s) => s,
            Err(err) => {
                eprintln!(
                    "iai_mcp_tools_core: skipping unloadable xref segment {} during symbol lookup: {err}",
                    handle.file_name
                );
                continue;
            }
        };
        for edge in &seg.edges {
            if manifest.tombstones.contains(&(handle.id, edge.from_slot))
                || edge
                    .to_slot
                    .is_some_and(|t| manifest.tombstones.contains(&(handle.id, t)))
            {
                continue;
            }
            let from_path = seg.files[edge.from_slot as usize].path.clone();
            let to_path = edge.to_slot.map(|s| seg.files[s as usize].path.clone());
            rows.push(EdgeRow {
                from_path,
                to_path,
                name: edge.name.clone(),
                kind: edge.kind,
            });
        }
    }
    Ok(rows)
}

pub fn definitions_for_reference(
    xref_store_root: &Path,
    name: &str,
) -> Result<Vec<(String, Option<String>, XrefKind)>, XrefIndexError> {
    let rows = load_all_edge_rows(xref_store_root)?;
    let csr = build_symbol_csr(&rows);
    let fid = feature_id(&name.to_lowercase());
    let Some(&cid) = csr.token_lookup.get(&fid) else {
        return Ok(Vec::new());
    };
    let start = csr.offsets[cid as usize] as usize;
    let end = csr.offsets[cid as usize + 1] as usize;
    Ok(csr.row_ids[start..end]
        .iter()
        .map(|&i| {
            let row = &rows[i as usize];
            (row.from_path.clone(), row.to_path.clone(), row.kind)
        })
        .collect())
}

#[allow(dead_code)]
pub fn call_sites_for_definition(
    xref_store_root: &Path,
    def_path: &str,
    name: &str,
) -> Result<Vec<String>, XrefIndexError> {
    let rows = load_all_edge_rows(xref_store_root)?;
    let csr = build_symbol_csr(&rows);
    let fid = feature_id(&name.to_lowercase());
    let Some(&cid) = csr.token_lookup.get(&fid) else {
        return Ok(Vec::new());
    };
    let start = csr.offsets[cid as usize] as usize;
    let end = csr.offsets[cid as usize + 1] as usize;
    Ok(csr.row_ids[start..end]
        .iter()
        .filter_map(|&i| {
            let row = &rows[i as usize];
            match &row.to_path {
                Some(p) if p == def_path => Some(row.from_path.clone()),
                _ => None,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_file(dir: &Path, name: &str, content: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, content).unwrap();
        path
    }

    #[test]
    fn merge_base_with_injections_never_evicts_a_base_hit_below_k() {
        let base = vec![
            ("A".to_string(), 0.9),
            ("B".to_string(), 0.8),
            ("C".to_string(), 0.7),
        ];
        let mut edges_by_from: HashMap<String, Vec<String>> = HashMap::new();
        edges_by_from.insert("A".to_string(), vec!["X".to_string()]);

        let (ranked, injected_count) = merge_base_with_injections(&base, &edges_by_from);

        let base_positions: Vec<&str> = ranked
            .iter()
            .map(|(p, _)| p.as_str())
            .filter(|p| *p != "X")
            .collect();
        assert_eq!(
            base_positions,
            vec!["A", "B", "C"],
            "every base hit must still be present, in its original relative order, got: {ranked:?}"
        );

        let x_pos = ranked
            .iter()
            .position(|(p, _)| p == "X")
            .expect("expected X to be injected into the results");
        let c_pos = ranked.iter().position(|(p, _)| p == "C").unwrap();
        assert!(
            x_pos > c_pos,
            "an injected file must land after every base hit, not between them, got: {ranked:?}"
        );
        assert_eq!(injected_count, 1);
    }

    #[test]
    fn merge_base_with_injections_treats_every_base_hit_as_an_injection_source() {
        let base = vec![("A".to_string(), 0.9), ("B".to_string(), 0.8)];
        let mut edges_by_from: HashMap<String, Vec<String>> = HashMap::new();
        edges_by_from.insert("B".to_string(), vec!["X".to_string()]);

        let (ranked, injected_count) = merge_base_with_injections(&base, &edges_by_from);

        assert!(
            ranked.iter().any(|(p, _)| p == "X"),
            "a base hit other than the first must still be able to inject a file, got: {ranked:?}"
        );
        assert_eq!(injected_count, 1);
    }

    #[test]
    fn search_xref_appends_referenced_file_after_base_hits_without_eviction() {
        let dir = std::env::temp_dir().join(format!("lxrf-adjacency-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let store_root = dir.join("tools");
        let xref_store_root = dir.join("tools-xref");

        let def_file = write_file(&dir, "def_file.py", "def zebracorn_helper():\n    return 1\n");
        let importer_file = write_file(
            &dir,
            "importer_file.py",
            "from def_file import zebracorn_helper\nresult = zebracorn_helper()\nprint('lighthouse beacon signal pattern seven')\n",
        );

        index::append_batch(&store_root, &[def_file.clone(), importer_file.clone()]).unwrap();
        append_batch(&xref_store_root, &[def_file.clone(), importer_file.clone()]).unwrap();

        let hits = search(
            &store_root,
            &xref_store_root,
            "lighthouse beacon signal pattern seven",
            10,
        )
        .unwrap();

        let importer_idx = hits
            .iter()
            .position(|(p, _)| p == &importer_file.to_string_lossy())
            .expect("expected the referencing file to be a base BM25 hit");
        let def_idx = hits
            .iter()
            .position(|(p, _)| p == &def_file.to_string_lossy())
            .expect("expected the referenced definition file to be injected into the results");
        assert_eq!(
            def_idx,
            importer_idx + 1,
            "the referenced file must be appended after the base hits without evicting any of \
             them; with a single base hit here that lands directly after it, got: {hits:?}"
        );
        assert!(def_idx < 10, "the injected file must land inside the top K, got: {hits:?}");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn search_xref_returns_base_hits_unchanged_with_no_xref_store() {
        let dir = std::env::temp_dir().join(format!("lxrf-empty-store-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let store_root = dir.join("tools");
        let xref_store_root = dir.join("tools-xref");

        let a = write_file(&dir, "alpha.py", "def uniquealpha():\n    pass\n");
        index::append_batch(&store_root, &[a.clone()]).unwrap();

        let hits = search(&store_root, &xref_store_root, "uniquealpha", 10).unwrap();
        assert!(hits.iter().any(|(p, _)| p == &a.to_string_lossy()));

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn append_batch_empty_paths_is_a_no_op() {
        let dir = std::env::temp_dir().join(format!("lxrf-empty-batch-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let store_root = dir.join("xref");

        let result = append_batch(&store_root, &[]);
        assert!(result.is_ok());
        assert!(!manifest_path(&store_root).exists());

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn append_batch_persists_across_calls() {
        let dir = std::env::temp_dir().join(format!("lxrf-incr-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let store_root = dir.join("xref");

        let a = write_file(&dir, "one.py", "from two import marker\n");
        append_batch(&store_root, &[a.clone()]).unwrap();
        let b = write_file(&dir, "two.py", "def marker():\n    pass\n");
        append_batch(&store_root, &[b.clone()]).unwrap();

        let handles = load_manifest(&store_root).unwrap();
        assert_eq!(handles.len(), 2, "each batch writes one new segment");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn within_file_call_resolves_to_the_same_file_via_definitions_for_reference() {
        let dir = std::env::temp_dir().join(format!("lxrf-withinfile-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let xref_store_root = dir.join("xref");

        let only = write_file(
            &dir,
            "only.py",
            "def zebracorn_helper():\n    return 1\nresult = zebracorn_helper()\n",
        );
        append_batch(&xref_store_root, &[only.clone()]).unwrap();

        let pairs = definitions_for_reference(&xref_store_root, "zebracorn_helper").unwrap();
        assert_eq!(
            pairs,
            vec![(
                only.to_string_lossy().into_owned(),
                Some(only.to_string_lossy().into_owned()),
                XrefKind::Call,
            )],
            "a within-file call must resolve to its OWN file via an O(1) same-segment lookup, carrying Call kind"
        );

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn definitions_for_reference_carries_the_edge_kind_for_a_cross_file_import() {
        let dir = std::env::temp_dir().join(format!("lxrf-kind-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let xref_store_root = dir.join("xref");

        let def_file = write_file(&dir, "def_file.py", "def zebracornkindmarker():\n    return 1\n");
        let importer_file = write_file(
            &dir,
            "importer_file.py",
            "from def_file import zebracornkindmarker\n",
        );
        append_batch(&xref_store_root, &[def_file.clone(), importer_file.clone()]).unwrap();

        let rows = definitions_for_reference(&xref_store_root, "zebracornkindmarker").unwrap();
        assert_eq!(
            rows,
            vec![(
                importer_file.to_string_lossy().into_owned(),
                Some(def_file.to_string_lossy().into_owned()),
                XrefKind::Import,
            )],
            "the reverse lookup must carry the edge kind alongside from/to paths"
        );

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn definitions_for_reference_reaches_both_a_resolved_and_an_unresolved_candidate() {
        let dir = std::env::temp_dir().join(format!("lxrf-fromsym-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let xref_store_root = dir.join("xref");

        let def_file = write_file(&dir, "def_file.py", "def zebracorn_helper():\n    return 1\n");
        let importer_file = write_file(
            &dir,
            "importer_file.py",
            "from def_file import zebracorn_helper\nfrom ghost_module import ghost_name\n",
        );
        append_batch(&xref_store_root, &[def_file.clone(), importer_file.clone()]).unwrap();

        let resolved = definitions_for_reference(&xref_store_root, "zebracorn_helper").unwrap();
        assert_eq!(
            resolved,
            vec![(
                importer_file.to_string_lossy().into_owned(),
                Some(def_file.to_string_lossy().into_owned()),
                XrefKind::Import,
            )],
            "the from-symbol direction must reach the reference's resolved definition"
        );

        let unresolved = definitions_for_reference(&xref_store_root, "ghost_name").unwrap();
        assert_eq!(
            unresolved,
            vec![(importer_file.to_string_lossy().into_owned(), None, XrefKind::Unresolved)],
            "an unresolved reference must still surface, carrying None rather than vanishing"
        );

        let absent = definitions_for_reference(&xref_store_root, "nothing_ever_named_this").unwrap();
        assert!(absent.is_empty());

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn call_sites_for_definition_surfaces_both_an_internal_and_an_external_reference() {
        let dir = std::env::temp_dir().join(format!("lxrf-tosym-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let xref_store_root = dir.join("xref");

        let def_file = write_file(
            &dir,
            "def_file.py",
            "def zebracorn_helper():\n    return 1\nresult = zebracorn_helper()\n",
        );
        let importer_file = write_file(
            &dir,
            "importer_file.py",
            "from def_file import zebracorn_helper\n",
        );
        append_batch(&xref_store_root, &[def_file.clone(), importer_file.clone()]).unwrap();

        let mut sites = call_sites_for_definition(
            &xref_store_root,
            &def_file.to_string_lossy(),
            "zebracorn_helper",
        )
        .unwrap();
        sites.sort();
        let mut expected = vec![
            def_file.to_string_lossy().into_owned(),
            importer_file.to_string_lossy().into_owned(),
        ];
        expected.sort();
        assert_eq!(
            sites, expected,
            "the to-symbol direction must surface every resolved edge whose target is this definition"
        );

        let elsewhere = call_sites_for_definition(&xref_store_root, "/nonexistent/path.py", "zebracorn_helper")
            .unwrap();
        assert!(elsewhere.is_empty());

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn append_does_not_rewrite_a_prior_segment_file() {
        let dir = std::env::temp_dir().join(format!("lxrf-notouch-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let store_root = dir.join("xref");

        let a = write_file(&dir, "one.py", "from two import marker\n");
        append_batch(&store_root, &[a.clone()]).unwrap();

        let handles_after_first = load_manifest(&store_root).unwrap();
        assert_eq!(handles_after_first.len(), 1);
        let first_segment_path = store_root.join(&handles_after_first[0].file_name);
        let bytes_after_first = fs::read(&first_segment_path).unwrap();

        let b = write_file(&dir, "two.py", "def marker():\n    pass\n");
        append_batch(&store_root, &[b.clone()]).unwrap();

        let bytes_after_second = fs::read(&first_segment_path).unwrap();
        assert_eq!(
            bytes_after_first, bytes_after_second,
            "a later append must never re-read or rewrite an earlier segment's bytes"
        );

        let pairs = definitions_for_reference(&store_root, "marker").unwrap();
        assert!(
            pairs.iter().any(|(from, _, _)| from == &a.to_string_lossy()),
            "the bidirectional index must still reach a reference from the FIRST batch after a second append"
        );

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn common_ancestor_stops_at_the_first_diverging_component() {
        let a = Path::new("/corpus/pkg/sub");
        let b = Path::new("/corpus/pkg/other");
        assert_eq!(common_ancestor(a, b), PathBuf::from("/corpus/pkg"));
    }

    #[test]
    fn batch_corpus_root_is_the_common_parent_of_every_path_in_the_batch() {
        let paths = vec![
            PathBuf::from("/corpus/pkg/a.py"),
            PathBuf::from("/corpus/pkg/sub/b.py"),
        ];
        assert_eq!(batch_corpus_root(&paths), PathBuf::from("/corpus/pkg"));
    }

    #[test]
    fn search_xref_appends_a_relatively_resolved_import_after_base_hits_without_eviction() {
        let dir = std::env::temp_dir().join(format!("lxrf-relative-inject-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let store_root = dir.join("tools");
        let xref_store_root = dir.join("tools-xref");
        let pkg = dir.join("pkg");
        fs::create_dir_all(&pkg).unwrap();

        let def_file = write_file(&pkg, "def_file.py", "def zebracorn_helper():\n    return 1\n");
        let importer_file = write_file(
            &pkg,
            "importer_file.py",
            "from .def_file import zebracorn_helper\nresult = zebracorn_helper()\nprint('nautilus copper harbor signal marker nine')\n",
        );

        index::append_batch(&store_root, &[def_file.clone(), importer_file.clone()]).unwrap();
        append_batch(&xref_store_root, &[def_file.clone(), importer_file.clone()]).unwrap();

        let hits = search(
            &store_root,
            &xref_store_root,
            "nautilus copper harbor signal marker nine",
            10,
        )
        .unwrap();

        let importer_idx = hits
            .iter()
            .position(|(p, _)| p == &importer_file.to_string_lossy())
            .expect("expected the referencing file to be a base BM25 hit");
        let def_idx = hits
            .iter()
            .position(|(p, _)| p == &def_file.to_string_lossy())
            .expect("expected the relatively-imported file to be injected into the results");
        assert_eq!(
            def_idx,
            importer_idx + 1,
            "the relatively-resolved file must be appended after the base hits without evicting \
             any of them; with a single base hit here that lands directly after it, got: {hits:?}"
        );

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn reindexing_unchanged_xref_file_is_a_no_op() {
        let dir = std::env::temp_dir().join(format!("lxrf-noop-reindex-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let store_root = dir.join("xref");

        let only = write_file(
            &dir,
            "only.py",
            "def zebracornuniquenoop():\n    return 1\nresult = zebracornuniquenoop()\n",
        );
        append_batch(&store_root, &[only.clone()]).unwrap();

        let manifest_bytes_before = fs::read(manifest_path(&store_root)).unwrap();
        let segments_before = load_manifest(&store_root).unwrap().len();
        let hits_before = definitions_for_reference(&store_root, "zebracornuniquenoop").unwrap();
        assert_eq!(hits_before.len(), 1);

        crate::xref_segment::reset_segment_load_count();
        append_batch(&store_root, &[only.clone()]).unwrap();
        assert_eq!(
            crate::xref_segment::segment_load_count(),
            0,
            "a no-op re-index of an unchanged xref file must never open a prior segment file"
        );

        let manifest_bytes_after = fs::read(manifest_path(&store_root)).unwrap();
        let segments_after = load_manifest(&store_root).unwrap().len();
        let hits_after = definitions_for_reference(&store_root, "zebracornuniquenoop").unwrap();

        assert_eq!(
            manifest_bytes_before, manifest_bytes_after,
            "re-indexing an unchanged xref file must leave the xref manifest byte-identical"
        );
        assert_eq!(
            segments_before, segments_after,
            "re-indexing an unchanged xref file must add zero net new segments"
        );
        assert_eq!(
            hits_after.len(),
            1,
            "re-indexing an unchanged xref file must not double the edge result count, got: {hits_after:?}"
        );

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn changed_xref_file_replaces_prior_edges() {
        let dir = std::env::temp_dir().join(format!("lxrf-replace-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let store_root = dir.join("xref");

        let def_old = write_file(&dir, "def_old.py", "def zebracornoldtarget():\n    return 1\n");
        let importer = write_file(
            &dir,
            "importer.py",
            "from def_old import zebracornoldtarget\n",
        );
        append_batch(&store_root, &[def_old.clone(), importer.clone()]).unwrap();

        let old_before = definitions_for_reference(&store_root, "zebracornoldtarget").unwrap();
        assert_eq!(
            old_before,
            vec![(
                importer.to_string_lossy().into_owned(),
                Some(def_old.to_string_lossy().into_owned()),
                XrefKind::Import,
            )],
            "sanity: the old target must resolve before the file changes"
        );

        let def_new = write_file(&dir, "def_new.py", "def zebracornnewtarget():\n    return 2\n");
        write_file(
            &dir,
            "importer.py",
            "from def_new import zebracornnewtarget\n",
        );
        append_batch(&store_root, &[def_old.clone(), def_new.clone(), importer.clone()]).unwrap();

        let old_after = definitions_for_reference(&store_root, "zebracornoldtarget").unwrap();
        assert!(
            old_after.is_empty(),
            "the old edge target must not be findable after the file changed, got: {old_after:?}"
        );
        let new_after = definitions_for_reference(&store_root, "zebracornnewtarget").unwrap();
        assert_eq!(
            new_after,
            vec![(
                importer.to_string_lossy().into_owned(),
                Some(def_new.to_string_lossy().into_owned()),
                XrefKind::Import,
            )],
            "the new edge target must resolve to a single current edge set for the file, got: {new_after:?}"
        );

        fs::remove_dir_all(&dir).ok();
    }
}
