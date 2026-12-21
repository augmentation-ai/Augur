use super::*;
#[test]
fn test_vm_internet_framing() {
    let parse = |tail: &str| {
        http_response_body(
            format!("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{tail}").as_bytes(),
        )
    };
    assert_eq!(parse("2\r\nok\r\n0\r\n\r\n").unwrap().1, b"ok");
    for raw in [
        "HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\nxx",
        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\nxx",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n0\r\n\r\n",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\n\r\nxx",
    ] {
        assert!(http_response_body(raw.as_bytes()).is_err());
    }
    for bad in [
        "2\r\nok\r\n",
        "2\r\nok\r\n0\r\n",
        "1\r\nx!!0\r\n\r\n",
        "ffffffffffffffff\r\n",
        "0\r\n\r\nextra",
    ] {
        assert!(parse(bad).is_err());
    }
}
