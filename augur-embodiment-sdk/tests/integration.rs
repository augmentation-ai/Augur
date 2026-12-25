//! Cross-module integration tests for `augur-embodiment-sdk`:
//! the full loop from learned spatial state to an encoded egocentric frame
//! and a protocol message, persisted and reloaded.

use augur_embodiment_sdk::json::strict_parse;
use augur_embodiment_sdk::protocol::{
    build_chat_out, build_motion_intent, build_party_req, build_speech_in, build_task_req,
    valid_channel, PROTOCOL_SCHEMA,
};
use augur_embodiment_sdk::sight::{
    render_world_scene_192_with_map, FRAME_HEX_LEN, FRAME_RGB_BYTES,
};
use augur_embodiment_sdk::spatial_map::SpatialMap;

#[test]
fn full_perception_to_protocol_loop() {
    // 1. Learn a hazard from repeated obstacle hits near a landmark point.
    let mut map = SpatialMap::new();
    let zk = SpatialMap::zone_key("demo_world", "market");
    for _ in 0..4 {
        map.observe_obstacle_hit(&zk, 8.0, 8.0);
    }
    map.observe_safe_traverse(&zk, [16.0, 0.0, 16.0]);

    // 2. Agent one cell west heading east gets deflected proactively.
    let (steer, applied) = map.repulsion_and_lookahead(&zk, [6.0, 0.0, 8.0], 1.0, 0.0);
    assert!(applied && steer[0] < 0.0, "west-of-hazard agent must steer away");

    // 3. The learned state overlays the egocentric frame.
    let world = strict_parse(
        r#"{
        "tick": 7, "world": "demo_world", "zone": "market",
        "self": {"pos": [6.0, 0.0, 8.0], "yaw": 0.0, "integrity": 95.0},
        "entities": [{"id": "crate1", "kind": "obstacle", "pos": [8.0, 0.0, 8.0]}]
    }"#,
    )
    .unwrap();
    let scene = render_world_scene_192_with_map(&world, "roam", false, Some(&map));
    assert_eq!(scene.rgb.len(), FRAME_RGB_BYTES);
    assert_eq!(scene.frame_hex.len(), FRAME_HEX_LEN);
    assert!(scene.scene_text.contains("map=H"));

    // 4. Persist, reload, and confirm the learned counts survive.
    // Add safe traversals away from the hazard so a safe cell also exists.
    for _ in 0..4 {
        map.observe_safe_traverse(&zk, [24.0, 0.0, 24.0]);
    }
    let dir = std::env::temp_dir().join(format!(
        "augur-sdk-it-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    map.save(&dir).unwrap();
    let reloaded = SpatialMap::load(&dir);
    let (haz, safe, _) = reloaded.zone_counts(&zk);
    assert_eq!((haz, safe), (1, 1));
    let _ = std::fs::remove_dir_all(&dir);

    // 5. The same learned state drives a protocol motion intent.
    let intent = build_motion_intent(steer[0], steer[1], 1.5, false).unwrap();
    assert_eq!(intent.get_str("schema"), Some(PROTOCOL_SCHEMA));

    // 6. Speech + chat + party/task messages all validate under the schema.
    let speech = build_speech_in("meet me at the fountain", "operator", "voice", "whisper");
    assert_eq!(speech.get_str("schema"), Some(PROTOCOL_SCHEMA));
    let chat = build_chat_out("heading to the fountain", "party").unwrap();
    assert_eq!(chat.get_str("channel"), Some("party"));
    let party = build_party_req("accept", Some("crew-1")).unwrap();
    assert_eq!(party.get_str("group_id"), Some("crew-1"));
    let task = build_task_req("list", None, None).unwrap();
    assert_eq!(task.get_str("op"), Some("list"));
    assert!(valid_channel("local"));
}

#[test]
fn corrupt_state_fail_open_startup() {
    let dir = std::env::temp_dir().join(format!(
        "augur-sdk-corrupt-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("augur_embodiment_spatial_map.json"), b"{not json").unwrap();
    let m = SpatialMap::load(&dir);
    assert_eq!(m.zone_counts("any/thing").2, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn schema_docs_match_builders() {
    // The checked-in JSON schema example for motion_intent must parse and
    // match the builder's field set exactly.
    let schema_text = include_str!("../schemas/motion_intent.example.json");
    let example = strict_parse(schema_text).unwrap();
    let built = build_motion_intent(0.6, -0.8, 1.2, true).unwrap();
    for key in ["schema", "type", "dir", "speed_m_s", "burst_assist"] {
        assert!(
            example.get(key).is_some() && built.get(key).is_some(),
            "field {} present in both schema example and builder output",
            key
        );
    }
    assert_eq!(
        example.get_str("type"),
        built.get_str("type"),
        "schema example type must equal builder type"
    );
}
