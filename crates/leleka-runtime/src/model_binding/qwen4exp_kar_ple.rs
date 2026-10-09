//! Explicit, immutable experimental PLE source. This module never owns CUDA or sessions.
#![allow(dead_code)]
use super::qwen4exp_input::{BindingIdentity, InputBindingError, InputResult, PLE_ROWS};
use leleka_model_format::kar::{
    KarError, KarPlePartProvenance, KarPleProfile, KarPleProfileSpec, VerifiedKarPleArtifact,
};
use std::cell::RefCell;

pub(crate) struct KarRowPacket {
    payload: [u8; 50],
    partition: u16,
}
impl KarRowPacket {
    pub(crate) fn payload(&self) -> &[u8; 50] {
        &self.payload
    }
    pub(crate) fn partition(&self) -> u16 {
        self.partition
    }
}
pub(crate) struct KarPleBinding {
    identity: BindingIdentity,
    archive: RefCell<VerifiedKarPleArtifact>,
    archive_digest: [u8; 32],
    profile_digest: [u8; 32],
    books: Box<[[u16; 4]]>,
}
impl KarPleBinding {
    pub(crate) fn new(
        identity: &BindingIdentity,
        archive: VerifiedKarPleArtifact,
    ) -> InputResult<Self> {
        // These are the same immutable source pins as Qwen4ExpArtifact. A label is insufficient.
        const NATIVE: [[u8; 32]; 2] = NATIVE_DIGESTS;
        if archive.row_count() != PLE_ROWS || archive.native_shard_sha256() != &NATIVE {
            return Err(InputBindingError::Metadata);
        }
        let mut books = Vec::new();
        books
            .try_reserve_exact(archive.partition_books().len())
            .map_err(|_| InputBindingError::Allocation)?;
        books.extend_from_slice(archive.partition_books());
        if books.is_empty() || books.len() > 65535 {
            return Err(InputBindingError::Geometry);
        }
        Ok(Self {
            identity: identity.clone(),
            archive_digest: *archive.archive_sha256(),
            profile_digest: *archive.profile_sha256(),
            books: books.into_boxed_slice(),
            archive: RefCell::new(archive),
        })
    }
    pub(crate) fn identity(&self) -> BindingIdentity {
        self.identity.clone()
    }
    pub(crate) fn matches(&self, identity: &BindingIdentity) -> bool {
        self.identity.matches(identity)
    }
    pub(crate) fn archive_digest(&self) -> &[u8; 32] {
        &self.archive_digest
    }
    pub(crate) fn profile_digest(&self) -> &[u8; 32] {
        &self.profile_digest
    }
    pub(crate) fn books(&self) -> &[[u16; 4]] {
        &self.books
    }
    pub(crate) fn read_rows(&self, rows: &[u64; 16]) -> InputResult<[KarRowPacket; 16]> {
        let packets = self
            .archive
            .try_borrow_mut()
            .map_err(|_| InputBindingError::Busy)?
            .read_rows(rows)
            .map_err(error)?;
        Ok(packets.map(|p| KarRowPacket {
            payload: *p.payload(),
            partition: p.partition(),
        }))
    }
}
fn error(error: KarError) -> InputBindingError {
    match error {
        KarError::Allocation => InputBindingError::Allocation,
        KarError::Io(_) => InputBindingError::Read,
        KarError::Range(_) => InputBindingError::Range,
        KarError::Format(_) | KarError::Integrity(_) | KarError::Profile(_) => {
            InputBindingError::Metadata
        }
    }
}

const NATIVE_DIGESTS: [[u8; 32]; 2] = [
    [
        76, 30, 178, 206, 180, 145, 94, 17, 146, 244, 243, 134, 2, 24, 151, 189, 229, 106, 151,
        244, 10, 11, 183, 139, 184, 100, 101, 224, 247, 210, 172, 163,
    ],
    [
        49, 107, 70, 243, 162, 219, 214, 140, 144, 15, 67, 19, 106, 185, 68, 159, 157, 204, 55, 37,
        223, 216, 199, 148, 132, 124, 32, 75, 193, 97, 225, 19,
    ],
];

/// Candidate expectations from independently verified v4 conversion receipts
/// d51353be and 0d8a4a52. Construction reads no archive and grants no serving
/// capability: retained immutable-source verification remains mandatory.
pub(crate) fn pinned_profile() -> InputResult<KarPleProfile> {
    KarPleProfile::new(pinned_profile_spec()?).map_err(error)
}

fn pinned_parts() -> InputResult<Vec<KarPlePartProvenance>> {
    let mut parts = Vec::new();
    parts
        .try_reserve_exact(2)
        .map_err(|_| InputBindingError::Allocation)?;
    parts.push(KarPlePartProvenance {
        name: "per_layer_token_embd.weight#strata-part-001-of-002".into(),
        row_base: 0,
        row_count: 200_000_000,
        derived_f32_offset: 502_974_615_040,
        derived_f32_sha256: PART0_F32_DIGEST,
    });
    parts.push(KarPlePartProvenance {
        name: "per_layer_token_embd.weight#strata-part-002-of-002".into(),
        row_base: 200_000_000,
        row_count: 120_001_536,
        derived_f32_offset: 630_974_615_040,
        derived_f32_sha256: PART1_F32_DIGEST,
    });
    Ok(parts)
}

fn pinned_profile_spec() -> InputResult<KarPleProfileSpec> {
    Ok(KarPleProfileSpec {
        archive_bytes: 55_295_529_472,
        archive_sha256: ARCHIVE_DIGEST,
        provenance_sha256: PROVENANCE_DIGEST,
        virtual_f32_bytes: 707_775_598_080,
        virtual_f32_sha256: VIRTUAL_F32_DIGEST,
        native_shard_sha256: NATIVE_DIGESTS,
        parts: pinned_parts()?,
    })
}

const ARCHIVE_DIGEST: [u8; 32] = [
    0x53, 0x6d, 0x61, 0x2c, 0xa6, 0x0e, 0xab, 0x46, 0x0c, 0xb9, 0x78, 0xf5, 0x17, 0x48, 0xfc, 0x6f,
    0xa4, 0xe9, 0xd6, 0x11, 0xd4, 0x60, 0x1e, 0x77, 0x78, 0x84, 0xe8, 0xb5, 0x13, 0x85, 0xaf, 0xa5,
];

const PROVENANCE_DIGEST: [u8; 32] = [
    0x3e, 0xdc, 0xeb, 0x51, 0x2c, 0x38, 0x6e, 0xa4, 0x55, 0x2a, 0x3e, 0x5d, 0x3d, 0x49, 0xfb, 0xd8,
    0x41, 0xf7, 0xbd, 0x1b, 0x31, 0x4a, 0xeb, 0xa8, 0xb2, 0xa8, 0x7a, 0xc8, 0x11, 0xa8, 0xa6, 0xb5,
];

const VIRTUAL_F32_DIGEST: [u8; 32] = [
    0xc8, 0x9b, 0xfc, 0xea, 0x7b, 0x1c, 0x97, 0x9a, 0xd2, 0xe9, 0xe6, 0x4c, 0x59, 0xfc, 0xc3, 0xc0,
    0x3f, 0xc4, 0x14, 0xb3, 0x45, 0xc5, 0xf4, 0x7f, 0x02, 0x7c, 0xe0, 0xba, 0x99, 0x01, 0x54, 0x79,
];

const PART0_F32_DIGEST: [u8; 32] = [
    0x94, 0xf8, 0x3e, 0x0c, 0x08, 0x1f, 0xd9, 0x2a, 0x82, 0x4c, 0xb7, 0x4a, 0x0d, 0x67, 0xc6, 0xfc,
    0x22, 0x61, 0xaf, 0x10, 0x1d, 0xee, 0x25, 0x1a, 0x41, 0x1a, 0x6b, 0xb5, 0xf0, 0x66, 0x46, 0x81,
];

const PART1_F32_DIGEST: [u8; 32] = [
    0x06, 0x62, 0x37, 0x54, 0xd1, 0x37, 0x3d, 0xd5, 0x0f, 0x21, 0xec, 0x99, 0x38, 0x0f, 0xb3, 0xe7,
    0x82, 0x3e, 0xb3, 0xc9, 0x99, 0x37, 0x00, 0xee, 0x07, 0x19, 0x65, 0x24, 0x2d, 0xc7, 0xeb, 0x15,
];

#[cfg(test)]
mod pinned_profile_tests {
    use super::*;

    #[test]
    fn pins_match_independent_conversion_receipts() {
        fn hex(bytes: &[u8; 32]) -> String {
            bytes.iter().map(|byte| format!("{byte:02x}")).collect()
        }
        let spec = pinned_profile_spec().unwrap();
        assert_eq!(spec.archive_bytes, 55_295_529_472);
        assert_eq!(spec.virtual_f32_bytes, 707_775_598_080);
        assert_eq!(
            hex(&spec.archive_sha256),
            "536d612ca60eab460cb978f51748fc6fa4e9d611d4601e777884e8b51385afa5"
        );
        assert_eq!(
            hex(&spec.provenance_sha256),
            "3edceb512c386ea4552a3e5d3d49fbd841f7bd1b314aeba8b2a87ac811a8a6b5"
        );
        assert_eq!(
            hex(&spec.virtual_f32_sha256),
            "c89bfcea7b1c979ad2e9e64c59fcc3c03fc414b345c5f47f027ce0ba99015479"
        );
        assert_eq!(
            hex(&spec.native_shard_sha256[0]),
            "4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3"
        );
        assert_eq!(
            hex(&spec.native_shard_sha256[1]),
            "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"
        );
        assert_eq!(
            hex(&spec.parts[0].derived_f32_sha256),
            "94f83e0c081fd92a824cb74a0d67c6fc2261af101dee251a411a6bb5f0664681"
        );
        assert_eq!(
            hex(&spec.parts[1].derived_f32_sha256),
            "06623754d1373dd50f21ec99380fb3e7823eb3c9993700ee071965242dc7eb15"
        );
        assert_eq!(
            pinned_profile().unwrap().native_shard_sha256(),
            &NATIVE_DIGESTS
        );
    }

    #[test]
    fn partitions_cover_exact_rows_and_contiguous_virtual_bytes() {
        let spec = pinned_profile_spec().unwrap();
        assert_eq!(spec.parts.len(), 2);
        assert_eq!(
            spec.parts[0].name,
            "per_layer_token_embd.weight#strata-part-001-of-002"
        );
        assert_eq!(
            spec.parts[1].name,
            "per_layer_token_embd.weight#strata-part-002-of-002"
        );
        let mut next_row = 0;
        let mut next_byte = 502_974_615_040;
        for part in &spec.parts {
            assert_eq!(part.row_base, next_row);
            assert_eq!(part.derived_f32_offset, next_byte);
            next_row += part.row_count;
            next_byte += part.row_count * 160 * 4;
        }
        assert_eq!(spec.parts[0].row_count, 200_000_000);
        assert_eq!(spec.parts[1].row_count, 120_001_536);
        assert_eq!(next_row, PLE_ROWS);
        assert_eq!(next_byte, spec.virtual_f32_bytes);
    }
}
