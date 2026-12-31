def continuity_update(next_action, focus, session_id, store, goal=None):
    from iai_mcp import working_tier

    explicit_clear = focus == "" or next_action == ""
    working_tier.update_task(
        goal=goal,
        next_action=next_action,
        focus=focus,
        session_id=session_id or "-",
        store=store,
        explicit_clear=explicit_clear,
    )
