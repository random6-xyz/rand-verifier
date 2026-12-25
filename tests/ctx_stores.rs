//! Context field stores (#195): replay the pinned selftest corpus'
//! `ctx_skb.c` store programs through mini, the concrete cross-check,
//! the spec and the shared oracle classification.
//!
//! The corpus lives outside the repository (`/tmp/selftest-corpus` on
//! the development host); the test is a no-op when it is not present.

use std::path::Path;

use rand_verifier::diff::{SideVerdict, categorize_mini_reason};
use rand_verifier::env::BpfVerifierEnv;
use rand_verifier::error::Verdict;
use rand_verifier::fuzz::oracle::{Finding, classify_env};
use rand_verifier::klog::categorize_reason;
use rand_verifier::prog_type::ProgType;

/// `(id, expected kernel verdict, kernel errstr, prog_type)`.
const CASES: &[(&str, &str, Option<&str>, Option<&str>)] = &[
    // 6 kernel-ACCEPT programs: mini + concrete + spec must all agree.
    ("ctx_skb__029", "ACCEPT", None, None),
    ("ctx_skb__037", "ACCEPT", None, None),
    ("ctx_skb__046", "ACCEPT", None, None),
    ("ctx_skb__051", "ACCEPT", None, None),
    ("ctx_skb__060", "ACCEPT", None, None),
    (
        "ctx_skb__061",
        "ACCEPT",
        None,
        Some("BPF_PROG_TYPE_SCHED_CLS"),
    ),
    // 19 kernel-REJECT programs: same verdict and reason category.
    (
        "ctx_skb__027",
        "REJECT",
        Some("invalid bpf_context access"),
        None,
    ),
    (
        "ctx_skb__028",
        "REJECT",
        Some("invalid bpf_context access"),
        None,
    ),
    (
        "ctx_skb__030",
        "REJECT",
        Some("invalid bpf_context access"),
        None,
    ),
    (
        "ctx_skb__031",
        "REJECT",
        Some("invalid bpf_context access"),
        None,
    ),
    (
        "ctx_skb__038",
        "REJECT",
        Some("misaligned context access"),
        None,
    ),
    (
        "ctx_skb__039",
        "REJECT",
        Some("invalid bpf_context access"),
        None,
    ),
    (
        "ctx_skb__040",
        "REJECT",
        Some("invalid bpf_context access"),
        None,
    ),
    (
        "ctx_skb__047",
        "REJECT",
        Some("misaligned context access"),
        None,
    ),
    (
        "ctx_skb__048",
        "REJECT",
        Some("misaligned context access"),
        None,
    ),
    (
        "ctx_skb__049",
        "REJECT",
        Some("misaligned context access"),
        None,
    ),
    (
        "ctx_skb__050",
        "REJECT",
        Some("misaligned context access"),
        None,
    ),
    (
        "ctx_skb__052",
        "REJECT",
        Some("misaligned context access"),
        None,
    ),
    (
        "ctx_skb__053",
        "REJECT",
        Some("misaligned context access"),
        None,
    ),
    (
        "ctx_skb__054",
        "REJECT",
        Some("invalid bpf_context access"),
        None,
    ),
    (
        "ctx_skb__056",
        "REJECT",
        Some("invalid bpf_context access"),
        None,
    ),
    (
        "ctx_skb__065",
        "REJECT",
        Some("invalid bpf_context access off=164 size=4"),
        Some("BPF_PROG_TYPE_CGROUP_SKB"),
    ),
    (
        "ctx_skb__069",
        "REJECT",
        Some("invalid bpf_context access off=176 size=4"),
        Some("BPF_PROG_TYPE_CGROUP_SKB"),
    ),
    (
        "ctx_skb__074",
        "REJECT",
        Some("invalid bpf_context access off=184 size=8"),
        Some("BPF_PROG_TYPE_CGROUP_SKB"),
    ),
    (
        "ctx_skb__078",
        "REJECT",
        Some("invalid bpf_context access"),
        Some("BPF_PROG_TYPE_SCHED_CLS"),
    ),
];

#[test]
fn ctx_skb_store_corpus_agrees() {
    let programs = Path::new("/tmp/selftest-corpus/programs");
    if !programs.is_dir() {
        return;
    }
    for &(id, expected, errstr, prog_type) in CASES {
        let path = programs.join(format!("{id}.bin"));
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let prog_type = prog_type
            .and_then(ProgType::parse)
            .unwrap_or(ProgType::SocketFilter);
        let mut env = BpfVerifierEnv::new();
        env.set_prog_type(prog_type);
        env.setup_prog_bytes(&bytes)
            .unwrap_or_else(|e| panic!("{id}: setup failed: {e:#}"));
        let verdict = env
            .verify()
            .unwrap_or_else(|e| panic!("{id}: verify failed: {e:#}"));
        match expected {
            "ACCEPT" => {
                assert!(
                    matches!(verdict, Verdict::Safe),
                    "{id}: expected ACCEPT, got {verdict:?}"
                );
                let finding = classify_env(
                    &env,
                    id,
                    &SideVerdict::Accept,
                    None,
                    &SideVerdict::Accept,
                    None,
                    false,
                );
                assert_eq!(finding, Finding::Agree, "{id}: {finding:?}");
            }
            "REJECT" => {
                let Verdict::Unsafe(failure) = verdict else {
                    panic!("{id}: expected REJECT, got {verdict:?}");
                };
                let errstr = errstr.expect("kernel errstr");
                let mini_cat = categorize_mini_reason(&failure);
                let kernel_cat = categorize_reason(errstr);
                assert_eq!(
                    mini_cat, kernel_cat,
                    "{id}: mini {:?} ({}) vs kernel {:?} ({errstr})",
                    mini_cat, failure.message, kernel_cat
                );
                assert!(
                    failure.message.contains(errstr),
                    "{id}: mini message {:?} lacks kernel wording {errstr:?}",
                    failure.message
                );
                let mini_side = SideVerdict::Reject { category: mini_cat };
                let kernel_side = SideVerdict::Reject {
                    category: kernel_cat,
                };
                let finding = classify_env(
                    &env,
                    id,
                    &mini_side,
                    Some(&failure.message),
                    &kernel_side,
                    Some(errstr),
                    false,
                );
                assert_eq!(finding, Finding::Agree, "{id}: {finding:?}");
            }
            other => panic!("unknown expected verdict {other}"),
        }
    }
}
