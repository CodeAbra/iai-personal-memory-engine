use std::collections::BTreeMap;

use super::SessionEvent;

const SUMMARY_ITEM_MAX_CHARS: usize = 80;

const SUMMARY_RECENT_ITEMS: usize = 2;

pub fn build_snapshot(events: &[SessionEvent]) -> String {
    let mut by_category: BTreeMap<&str, Vec<&SessionEvent>> = BTreeMap::new();
    for event in events {
        by_category
            .entry(event.category.as_str())
            .or_default()
            .push(event);
    }
    let session_id = events.first().map(|e| e.session_id.as_str()).unwrap_or("");

    let mut out = String::new();
    for (category, evs) in &by_category {
        out.push_str(&format!("{category}: {} event(s)\n", evs.len()));
        for recent in evs.iter().rev().take(SUMMARY_RECENT_ITEMS) {
            out.push_str(&format!(
                "  - {}\n",
                shorten(&recent.data, SUMMARY_ITEM_MAX_CHARS)
            ));
        }
        out.push_str(&format!(
            "  iai_tools_session search --session {session_id} --category {category}\n"
        ));
    }
    out
}

fn shorten(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let truncated: String = s.chars().take(max_chars).collect();
    format!("{truncated}...")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(session_id: &str, category: &str, data: &str) -> SessionEvent {
        SessionEvent {
            seq: 0,
            session_id: session_id.to_string(),
            ts: "2026-01-01T00:00:00Z".to_string(),
            category: category.to_string(),
            event_type: "Edit".to_string(),
            data: data.to_string(),
            priority: 2,
            source_hook: "PostToolUse".to_string(),
            data_hash: String::new(),
        }
    }

    #[test]
    fn one_section_per_non_empty_category_with_exact_follow_up_query_shape() {
        let events = vec![
            event("sess-golden", "file", "src/one.rs"),
            event("sess-golden", "error", "boom"),
            event("sess-golden", "file", "src/two.rs"),
        ];
        let snap = build_snapshot(&events);

        assert!(snap.contains("file: 2 event(s)"));
        assert!(snap.contains("error: 1 event(s)"));
        assert!(!snap.contains("decision:"));
        assert!(!snap.contains("task:"));

        assert!(snap.contains("iai_tools_session search --session sess-golden --category file"));
        assert!(snap.contains("iai_tools_session search --session sess-golden --category error"));

        assert!(snap.contains("src/one.rs"));
        assert!(snap.contains("src/two.rs"));
    }

    #[test]
    fn empty_events_produce_no_sections() {
        assert_eq!(build_snapshot(&[]), "");
    }

    #[test]
    fn long_item_data_is_shortened_only_in_the_summary_text() {
        let long_data = "x".repeat(200);
        let events = vec![event("sess-long", "file", &long_data)];
        let snap = build_snapshot(&events);

        assert!(snap.contains("..."));
        assert!(!snap.contains(&long_data));
        assert!(snap.contains("iai_tools_session search --session sess-long --category file"));
    }
}
