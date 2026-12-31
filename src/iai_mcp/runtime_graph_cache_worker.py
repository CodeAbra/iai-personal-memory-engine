from __future__ import annotations


_ASSIGN_CHUNK = 2000


def _worker_entry(conn) -> None:
    import os
    import sys
    import numpy as np
    from uuid import UUID
    from iai_mcp.graph import MemoryGraph
    from iai_mcp.community import detect_communities
    from iai_mcp.centrality_approx import centrality_for_runtime
    from iai_mcp.richclub import rich_club_nodes

    crash_after_env = os.environ.get("IAI_MCP_RGC_WORKER_CRASH_AFTER_N_NODES")
    try:
        crash_after = int(crash_after_env) if crash_after_env is not None else None
    except ValueError:
        crash_after = None
    node_chunks_received = 0

    nodes_buf: list = []
    edges_buf: list = []

    try:
        while True:
            envelope = conn.recv()
            if not (isinstance(envelope, tuple) and len(envelope) == 2):
                raise RuntimeError(f"malformed envelope: {envelope!r}")
            kind, payload = envelope
            if kind == "abort":
                return
            elif kind == "nodes":
                for entry in payload:
                    id_str, emb_blob = entry[0], entry[1]
                    created_at = entry[2] if len(entry) > 2 else ""
                    emb = np.frombuffer(emb_blob, dtype=np.float32).copy()
                    nodes_buf.append((
                        UUID(id_str), None, emb, {"created_at": created_at or ""},
                    ))
                node_chunks_received += 1
                if crash_after is not None and node_chunks_received >= crash_after:
                    sys.stderr.write(
                        f"rgc_worker test-hook crash after "
                        f"{node_chunks_received} node chunks\n"
                    )
                    sys.exit(1)
            elif kind == "nodes_end":
                continue
            elif kind == "edges":
                for edge_row in payload:
                    src_str, dst_str, weight = edge_row[0], edge_row[1], edge_row[2]
                    edge_type = edge_row[3] if len(edge_row) > 3 else "hebbian"
                    edges_buf.append((
                        UUID(src_str),
                        UUID(dst_str),
                        float(weight),
                        str(edge_type or "hebbian"),
                    ))
            elif kind == "edges_end":
                break
            else:
                raise RuntimeError(f"unknown chunk kind: {kind!r}")

        graph = MemoryGraph()
        graph.clear_and_rebuild(nodes_buf, edges_buf)
        assignment = detect_communities(graph, prior=None, prior_mode="cold")
        worker_centrality = centrality_for_runtime(graph)
        rc = rich_club_nodes(graph, centrality=worker_centrality)
        # Ranking degree counts EARNED edges only — same exclusion as the cold recall
        # path: inferred links (similarity seeds, entity anchors) must not inflate hub
        # rank on look-alike corpora.
        _degree_pairs = list(graph.degrees(
            exclude_types=graph.RANKING_DEGREE_EXCLUDED
        ))
        max_degree = max((d for _, d in _degree_pairs), default=0)
        node_degree_map = [(nid.bytes, d) for nid, d in _degree_pairs]

        unique_comms = sorted(set(assignment.node_to_community.values()), key=lambda u: u.bytes)
        comm_index = {cu: i for i, cu in enumerate(unique_comms)}
        community_table_payload = []
        for cu in unique_comms:
            cent = assignment.community_centroids.get(cu)
            if cent is None or len(cent) == 0:
                cent_bytes = None
            else:
                cent_bytes = np.asarray(cent, dtype=np.float32).tobytes()
            community_table_payload.append((cu.bytes, cent_bytes))
        conn.send(("community_table", community_table_payload))

        sorted_nodes = sorted(
            assignment.node_to_community.items(), key=lambda kv: kv[0].bytes
        )
        chunk: list = []
        for node_uuid, comm_uuid in sorted_nodes:
            chunk.append((node_uuid.bytes, comm_index[comm_uuid]))
            if len(chunk) >= _ASSIGN_CHUNK:
                conn.send(("assign", chunk))
                chunk = []
        if chunk:
            conn.send(("assign", chunk))
        conn.send(("assign_end", None))

        conn.send(("backend", str(assignment.backend)))
        conn.send((
            "top_communities",
            [u.bytes for u in assignment.top_communities],
        ))
        mid_payload = [
            (comm.bytes, [m.bytes for m in members])
            for comm, members in assignment.mid_regions.items()
        ]
        conn.send(("mid_regions", mid_payload))
        conn.send(("modularity", float(assignment.modularity)))
        conn.send(("rich_club", [u.bytes for u in rc]))
        conn.send(("max_degree", int(max_degree)))
        _ND_CHUNK = _ASSIGN_CHUNK
        nd_chunk: list = []
        for node_bytes, deg in node_degree_map:
            nd_chunk.append((node_bytes, deg))
            if len(nd_chunk) >= _ND_CHUNK:
                conn.send(("node_degrees", nd_chunk))
                nd_chunk = []
        if nd_chunk:
            conn.send(("node_degrees", nd_chunk))
        cent_chunk: list = []
        for node_uuid, value in sorted(
            worker_centrality.items(), key=lambda kv: kv[0].bytes
        ):
            cent_chunk.append((node_uuid.bytes, float(value)))
            if len(cent_chunk) >= _ASSIGN_CHUNK:
                conn.send(("centrality", cent_chunk))
                cent_chunk = []
        if cent_chunk:
            conn.send(("centrality", cent_chunk))
        conn.send(("done", None))
    except RuntimeError:
        try:
            import traceback
            err = traceback.format_exc(limit=2)[:500]
            conn.send(("error", err))
        except Exception:  # noqa: BLE001
            pass
        raise
    except Exception as exc:  # noqa: BLE001
        try:
            conn.send(("error", repr(exc)[:500]))
        except Exception:  # noqa: BLE001
            pass
        sys.exit(1)
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def _stream_centrality(conn, graph) -> None:
    from iai_mcp.centrality_approx import centrality_for_runtime

    centrality_map = centrality_for_runtime(graph)
    sorted_items = sorted(centrality_map.items(), key=lambda kv: kv[0].bytes)
    chunk: list = []
    for node_uuid, value in sorted_items:
        chunk.append((node_uuid.bytes, float(value)))
        if len(chunk) >= _ASSIGN_CHUNK:
            conn.send(("centrality", chunk))
            chunk = []
    if chunk:
        conn.send(("centrality", chunk))


def _community_only_worker_entry(conn) -> None:
    import sys
    import numpy as np
    from uuid import UUID
    from iai_mcp.graph import MemoryGraph
    from iai_mcp.community import detect_communities

    prior_mode = "seeded"
    with_centrality = False
    centrality_only = False
    nodes_buf: list = []
    edges_buf: list = []

    try:
        while True:
            envelope = conn.recv()
            if not (isinstance(envelope, tuple) and len(envelope) == 2):
                raise RuntimeError(f"malformed envelope: {envelope!r}")
            kind, payload = envelope
            if kind == "config":
                if isinstance(payload, dict):
                    mode = payload.get("prior_mode")
                    if mode in ("seeded", "cold"):
                        prior_mode = mode
                    with_centrality = bool(payload.get("with_centrality", False))
                    centrality_only = bool(payload.get("centrality_only", False))
            elif kind == "abort":
                return
            elif kind == "nodes":
                for id_str, emb_blob in payload:
                    emb = np.frombuffer(emb_blob, dtype=np.float32).copy()
                    nodes_buf.append((UUID(id_str), None, emb, {}))
            elif kind == "nodes_topology":
                for id_str in payload:
                    nodes_buf.append((UUID(id_str), None, [], {}))
            elif kind == "nodes_end":
                continue
            elif kind == "edges":
                for edge_row in payload:
                    src_str, dst_str, weight = edge_row[0], edge_row[1], edge_row[2]
                    edge_type = edge_row[3] if len(edge_row) > 3 else "hebbian"
                    edges_buf.append((
                        UUID(src_str),
                        UUID(dst_str),
                        float(weight),
                        str(edge_type or "hebbian"),
                    ))
            elif kind == "edges_end":
                break
            else:
                raise RuntimeError(f"unknown chunk kind: {kind!r}")

        graph = MemoryGraph()
        graph.clear_and_rebuild(nodes_buf, edges_buf)

        if centrality_only:
            _stream_centrality(conn, graph)
            conn.send(("done", None))
            return

        assignment = detect_communities(
            graph, prior=None, prior_mode=prior_mode
        )

        unique_comms = sorted(
            set(assignment.node_to_community.values()), key=lambda u: u.bytes
        )
        comm_index = {cu: i for i, cu in enumerate(unique_comms)}
        community_table_payload = []
        for cu in unique_comms:
            cent = assignment.community_centroids.get(cu)
            if cent is None or len(cent) == 0:
                cent_bytes = None
            else:
                cent_bytes = np.asarray(cent, dtype=np.float32).tobytes()
            community_table_payload.append((cu.bytes, cent_bytes))
        conn.send(("community_table", community_table_payload))

        sorted_nodes = sorted(
            assignment.node_to_community.items(), key=lambda kv: kv[0].bytes
        )
        chunk: list = []
        for node_uuid, comm_uuid in sorted_nodes:
            chunk.append((node_uuid.bytes, comm_index[comm_uuid]))
            if len(chunk) >= _ASSIGN_CHUNK:
                conn.send(("assign", chunk))
                chunk = []
        if chunk:
            conn.send(("assign", chunk))
        conn.send(("assign_end", None))

        conn.send(("backend", str(assignment.backend)))
        conn.send((
            "top_communities",
            [u.bytes for u in assignment.top_communities],
        ))
        mid_payload = [
            (comm.bytes, [m.bytes for m in members])
            for comm, members in assignment.mid_regions.items()
        ]
        conn.send(("mid_regions", mid_payload))
        conn.send(("modularity", float(assignment.modularity)))

        if with_centrality:
            _stream_centrality(conn, graph)

        conn.send(("done", None))
    except RuntimeError:
        try:
            import traceback
            err = traceback.format_exc(limit=2)[:500]
            conn.send(("error", err))
        except Exception:  # noqa: BLE001
            pass
        raise
    except Exception as exc:  # noqa: BLE001
        try:
            conn.send(("error", repr(exc)[:500]))
        except Exception:  # noqa: BLE001
            pass
        sys.exit(1)
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit("not directly invocable")
