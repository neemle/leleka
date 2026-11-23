//! The verification stamps are an injected `VerifyPolicy`, not a process-wide registry: the same open hashes the file
//! under the default policy and trusts a stamp of the policy it is given.
#![cfg(unix)]

use super::{OwnedFixture, VerifiedGgufFile};
use crate::verify_stamp::{FileIdentity, VerifyPolicy, VerifyStamps};
use sha2::Digest;
use std::os::unix::fs::PermissionsExt;

/// A stamp for `digest` on the fixture file as it stands now, in a private directory of its own.
fn stamped(fixture: &OwnedFixture, digest: &[u8; 32]) -> VerifyPolicy {
    let dir = fixture.directory.join("stamps");
    std::fs::create_dir(&dir).unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    let stamps = VerifyStamps::new(&dir, false);
    let identity = FileIdentity::of(&std::fs::metadata(&fixture.path).unwrap()).unwrap();
    stamps.record("gguf", digest, &identity).unwrap();
    VerifyPolicy::new(Some(stamps), false)
}

#[test]
fn a_stamp_of_the_policy_stands_in_for_the_hash_and_the_default_policy_hashes() {
    let fixture = OwnedFixture::new();
    // not the digest of the file: only a stamp can make this open succeed
    let digest = [0xab; 32];
    let pinned = format!("sha256:{}", "ab".repeat(32));
    let policy = stamped(&fixture, &digest);
    assert!(VerifiedGgufFile::open_with(&fixture.path, &pinned, &policy).is_ok(), "the stamp is trusted");
    for hashed in [VerifiedGgufFile::open(&fixture.path, &pinned), {
        VerifiedGgufFile::open_with(&fixture.path, &pinned, &VerifyPolicy::default())
    }] {
        assert!(hashed.unwrap_err().to_string().contains("SHA256 mismatch"), "no policy: the file is hashed");
    }
}

#[test]
fn a_full_hash_records_a_stamp_in_the_policy_it_was_given() {
    let fixture = OwnedFixture::new();
    let dir = fixture.directory.join("stamps");
    std::fs::create_dir(&dir).unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    let policy = VerifyPolicy::new(Some(VerifyStamps::new(&dir, false)), false);
    VerifiedGgufFile::open_with(&fixture.path, &fixture.digest(), &policy).unwrap();
    let identity = FileIdentity::of(&std::fs::metadata(&fixture.path).unwrap()).unwrap();
    let digest: [u8; 32] = sha2::Sha256::digest(&fixture.bytes).into();
    assert!(policy.stamps().unwrap().trusts("gguf", &digest, &identity));
}
