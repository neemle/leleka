//! Where a call ends: quoted tails, and a missing wrapper close.

#[allow(unused_imports)]
use super::*;

#[test]
fn a_value_that_quotes_a_malformed_tail_is_not_cut_when_the_real_close_exists() {
    // `</parameter>\n</tool_call>` inside the value is only a candidate end: a real `</parameter></function>` follows
    let tools = [json!({"name":"write","parameters":{"properties":{"content":{"type":"string"}}}})];
    let content = "a call that lost its closer ends like\n</parameter>\n</tool_call>\nand that is all";
    let text = format!(
        "<tool_call>\n<function=write>\n<parameter=content>\n{content}\n</parameter>\n</function>\n</tool_call>"
    );
    let want = vec![("write".to_owned(), json!({"content": content}))];
    assert_eq!(calls_of(parse_complete(&text, &tools).unwrap()), want);
    for size in [1, 5, text.len()] {
        let (segments, _) = stream(&tools, &text, size, true).unwrap();
        assert_eq!(calls_of(segments), want, "pieces of {size}");
    }
}

#[test]
fn a_missing_wrapper_close_is_confirmed_only_by_the_next_call_or_a_natural_end() {
    let tools = [json!({"name":"read","parameters":{"properties":{"path":{"type":"string"}}}})];
    let open = "<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n</function>";
    let whole = format!("{open}\n</tool_call>");
    let want = vec![("read".to_owned(), json!({"path":"a.txt"}))];
    assert_eq!(calls_of(parse_complete(&whole, &tools).unwrap()), want);
    // ends on `</function>`: whole only when the generation stopped by itself
    assert!(parse_complete(open, &tools).is_err());
    assert!(
        parse_with(
            open,
            &tools,
            Options {
                natural_stop: false,
                ..Options::default()
            }
        )
        .is_err()
    );
    assert_eq!(
        calls_of(
            parse_with(
                open,
                &tools,
                Options {
                    natural_stop: true,
                    ..Options::default()
                }
            )
            .unwrap()
            .segments
        ),
        want
    );
    assert!(stream(&tools, open, 3, false).is_err());
    assert_eq!(calls_of(stream(&tools, open, 3, true).unwrap().0), want);
    // prose after `</function>` does not confirm it
    let prose = format!("{open}\nand then I will");
    assert!(
        parse_with(
            &prose,
            &tools,
            Options {
                natural_stop: true,
                ..Options::default()
            }
        )
        .is_err()
    );
    // the next call's opener does
    let next = format!(
        "{open}\n<tool_call>\n<function=read>\n<parameter=path>\nb.txt\n</parameter>\n</function>\n</tool_call>"
    );
    let both = vec![want[0].clone(), ("read".to_owned(), json!({"path":"b.txt"}))];
    assert_eq!(calls_of(parse_complete(&next, &tools).unwrap()), both);
    for size in [1, 4, next.len()] {
        assert_eq!(
            calls_of(stream(&tools, &next, size, false).unwrap().0),
            both,
            "pieces of {size}"
        );
    }
}
