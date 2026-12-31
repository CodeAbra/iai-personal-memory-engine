fn assert_send<T: Send>() {}

#[test]
fn cursor_state_is_send() {
    assert_send::<lilliengine::conn::CursorState>();
}

#[test]
fn engine_error_is_send() {
    assert_send::<lilliengine::error::EngineError>();
}

#[test]
fn value_is_send() {
    assert_send::<lillibrain::Value>();
}

#[test]
fn vec_value_is_send() {
    assert_send::<Vec<lillibrain::Value>>();
}

#[test]
fn hashmap_value_is_send() {
    assert_send::<std::collections::HashMap<String, lillibrain::Value>>();
}

#[test]
fn connection_is_send() {
    assert_send::<lilliengine::conn::Connection>();
}
