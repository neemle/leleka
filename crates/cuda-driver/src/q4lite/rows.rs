//! The pinned images of the Qwen4-35B kernel set, in the order of `ptx-q4lite/MANIFEST.json`. A row names the
//! Flash-Next sm_120 image it stands in for by the SHA-256 of that image's body, and pins length (with its
//! terminal NUL) and body SHA-256 of the sm_120 and sm_86 images.

use super::Row;

pub(super) const ROWS: [Row; 26] = [
    row!(
        append_nul,
        "draft_commit",
        "2a5486dc446f41f582d40503f20a24d33ec2dabbb6a308127153c2cc2fc06396",
        (64553, "e56ddebc048053eac759a508f3d3623abbe29930fa4ff994e347f38592914368"),
        (64552, "0c48b5a22d562dc393f677a4797796a0f429ce82d70d187bfcfc523a75fda828")
    ),
    row!(
        append_nul,
        "gr_native_batch",
        "10a3e836b902e9a387055e980c3ed045e90bdc251ee1e6be576681618f621db2",
        (27380, "8f3d208e4c8b15d112d990d39c1a44529e672a5c9ee73232daace3209d29eb11"),
        (27379, "730bebcbb1052d240e48bdf4c2604bd940d0e10df08cb438ca6c601ce810e85e")
    ),
    row!(
        append_nul,
        "gr_prompt_device",
        "39c4eacc211fa45fe368ee502d3d3ff21241e6fe24d5d1211c6e18ef0d372870",
        (40570, "911f2476173cba6ac302d1b2e318476add8ca18a97d74a20fc7bf8a1ffe8dc64"),
        (40569, "aa4c82ab9436e940ebd93b2ff237c154e6b19e48ae0ac4692a30891f37785efb")
    ),
    row!(
        stored_nul,
        "mmq_original_group_swiglu",
        "a913993600878cedd128bee0f776895119e556e33f2ad70dadf08e9e1a7eb9bd",
        (5995, "1d20b523405ea28b248f298b0de6beb5df826114ab660111493c696ade7cf687"),
        (5994, "fcfbe81dfe3d363c67ead1b3ff6014be30f64a9d56791325c74ac999506f3fa9")
    ),
    row!(
        stored_nul,
        "mtp_original_full_attention",
        "3fb235ca405d24c3b8d0ec46611d9d640103b71a65859923194f02f06b482f6c",
        (50911, "e30ea5793b4d799ad480f48c0d4e6a41043c100052dec96828d897b664538e70"),
        (50910, "2e0df87115d1ad1899f0b5006233f9068b9629c4ee7e48778f80a1380d668dbc")
    ),
    row!(
        stored_nul,
        "mtp_original_full_router",
        "be6e3c91e4f6831464f5993787f0bff969bc5d28395f24226b88676b3069a8cb",
        (63409, "1789709b7bd9dc65ceec734063440507f86d86827556a7f9b763668189e7330e"),
        (63408, "6daa36603f6d8a7c6cab2a33cc1c6893f040d97d5f3e4afe208044974f071925")
    ),
    row!(
        stored_nul,
        "mtp_original_full_s2",
        "fbb917d590ea80338a7bdf07b2ca6d458fa72763ba279e576bcc1eec8836fd55",
        (373615, "7e08399fe854cb9a6c15abd5b279d8b26641ee4da18c39a2b83f1ebe77fe65df"),
        (373614, "ae1ca9624ca798b08b54dd75424f0ee948fa544560db7974a3306426a4f25306")
    ),
    row!(
        stored_nul,
        "mtp_original_prefill",
        "f0a0673d72e2af9baa481464bd2f07042a6698d46413fe6a854cc8301dba675a",
        (64912, "125a7d70061c5d202be57ffed3f965b6916f098774ccc01663fac661eb18e3f4"),
        (64911, "c020537acb1023cc6355b1357a0b1be58fb9b34297dbf22936bccbfaf9f467bc")
    ),
    row!(
        append_nul,
        "offline_gdn_prefill",
        "5cc3a0285db983cebe9e35fac2d53e573268af817f131b2340bd003ae3e164ce",
        (51831, "9c1cc7a7fc34a6e6de0ff607606e3fc5b6ba896f8676fe59f46a20da42b724ab"),
        (51830, "552ad8ccce1173e963a12d567d00fd5bf35609bdaed186876f5a1095b6daa780")
    ),
    row!(
        append_nul,
        "offline_moe_prefill",
        "075ef438cdb621150546dbeff8f5e6fdc4aaebc2e7fa1099e6cc6eff3f5b6f34",
        (44267, "a1c4444ba8750c8ef4855886e4bff67827f626bc7e5c70dba89247c8151087ea"),
        (44266, "c203f0dc30e43e6cf6beea234d3e903c3ab65f9755982d89acba688c63870b32")
    ),
    row!(
        append_nul,
        "ple_native_batch",
        "5fa5c930f40cb49d9e79a35e1911c68581f92c097750eff28c245e2870964a40",
        (18789, "714674e99223591ea12b4e18511c5d15170a525c3bb0fae0a1982b4f87f0a439"),
        (18788, "70c1172a1e20ac8a69c32b70e3c6c07af8291b4f67f9296acf2bfaf66e2722b5")
    ),
    row!(
        append_nul,
        "ple_prompt_device",
        "412ed1dccd1fc62c5cf6c750ad8d2f45205f6d19fafc0023d64a33d312950934",
        (17610, "11cfb56e32d361398fca696a6266ba36e9c46ef7e97d1d2713450c797016e3fd"),
        (17609, "9866b5c013b7a4846846d8d5f523270c87203466bce7f4e54a3d7281250c8062")
    ),
    row!(
        append_nul,
        "prefill_stage",
        "6f8fb3bbd11171c9390297d5d2c9cb9076d4b651f2a7042bf16f4caf89a5b384",
        (146120, "75a95df133b7e639d2aad03a674ff990e49a010956d76ff5cee7a311aa57fde3"),
        (146119, "ca19de366eea7db0a56c95712d7dd1c6518636e3ee49d0ed56249a6c5c99253f")
    ),
    row!(
        stored_nul,
        "qsa_native_decode",
        "7c98e8f008921423e3059f81f9f4e317eb407d15d6b9815ae6dad7920883b0da",
        (50911, "e30ea5793b4d799ad480f48c0d4e6a41043c100052dec96828d897b664538e70"),
        (50910, "2e0df87115d1ad1899f0b5006233f9068b9629c4ee7e48778f80a1380d668dbc")
    ),
    row!(
        stored_nul,
        "qsa_prompt_attention",
        "1c89e6cbc8bb52b46496a1cae3143a8ad6cb8e8db70f4e6d5a874d59fddd4a07",
        (78067, "729a562fc72a85c4577b12760761b626b3cd541cde0ce216d1d70f62a65ec06b"),
        (78066, "213097da73488507fb5e8cc1d8378629f4111616d69da3c2f1079dc56a34d92d")
    ),
    row!(
        stored_nul,
        "qsa_prompt_attention_variants",
        "9041e250f6ffca2f849c20605a3f758c54f7856e7cd015c8a1da6625048d6aac",
        (198456, "3919d27a017320dd21e820dd038b04319c78200c99226936d86f4758060c7b39"),
        (198455, "841d27f3346d5e71087d354cc13bf4a041369cfb84ad749342e617f87a9d4290")
    ),
    row!(
        append_nul,
        "qsa_prompt_device_gate",
        "69f03be17db17aba2f828cf437910a4db66323973daa8b1a459c2418f91145d4",
        (2058, "270062fc98303db45c9f68a3b4951927d7209023af6a661a9107f37b375dd776"),
        (2057, "0f93b8dcb0270b8423eca15bda491f0982dfddedad590b066eb73c1c79a033d0")
    ),
    row!(
        stored_nul,
        "qsa_prompt_postops",
        "486a73b06b3a34f298f57e92c20cc8394dc59d7bd84b5cccf8da53aa5081ac9f",
        (21522, "5623a5a647e2fe947a5641d2cf1b2d808846b2d683458d7d5c07546e0891753e"),
        (21521, "2a6a3fbbbdf948b6938acd45daf1543f30fa361ce2266634e9545d32a99d4c09")
    ),
    row!(
        append_nul,
        "sm120_combine_hits",
        "a7dd059914bb33ff67e3a606a9b38db4e4e18579d1565632068f84aab73470f7",
        (8839, "7d27ce859f062175bb175dc3cc30809d4ef47ff1ba7280a928d3f91bbd42d48d"),
        (8838, "d96c0540dc87383fa076fa448ff93621976ec583f00ea8ce511560d25569518f")
    ),
    row!(
        append_nul,
        "sm120_combine_vec4",
        "0b76676464fb2def53c1baa3a709fb9af16594aeeb285f399d06e09c5b4578a2",
        (4094, "84c1da5c3cd7d0907145ea4b79abbb152e252119b5029aa506b13b685f158cef"),
        (4093, "46d7e44b8c1864d4acf7a08a163bdf52b695b451c2472fe7afde31daa2532010")
    ),
    row!(
        append_nul,
        "sm120_gr_down_fused",
        "c78e94959ab57a695f9c44d2bd5034e765c6f6b86eddb94ec3a3e7ff7fcf177f",
        (179764, "ea4a584ebccf6c002f202534439e7ff035d4ac4e6fa0e999f563e7383e572b3e"),
        (179763, "f922f375c601683e6b42883413df0a5ba10bcfb6ff47d4ff6ff29366dafed3b1")
    ),
    row!(
        stored_nul,
        "mtp_original_full_fused_gr",
        "ac5400a7972b3f242648c2de71ef4f178466d38b1392a83a9591b3b24e92c59b",
        (318266, "5881e1b4caccc2797c1fc4286040d539665449fa5705075872e2c6f47c1e910f"),
        (318265, "e1610fbfed570b240e291566ddacae2ea1a4d6fb87ad9d97d5696cf0702c5dcd")
    ),
    row!(
        stored_nul,
        "mtp_original_scalar_gr",
        "2401606b7eb44af82a8b5748486c72aec9c47a4c7db06e5abfd37db37564886d",
        (317849, "91d90d7a3be6ae7d4ade96ebd590ee393d71abd3533fea034ff7461bce50aba8"),
        (317848, "8e546b41adac54053c6e4fd427c1aa320779b52b0772925db0440eb7f2e79082")
    ),
    row!(
        append_nul,
        "chain_window",
        "a3abdc4186b66d51a80c8ef52f636f1893a2136b887cd6548786fea279ef71ba",
        (1799430, "ab1aa0f082e3625f5d14606595d1e73f840c60b01f076d0eac112d462b8ad63c"),
        (1799449, "cfd0fa1fd1b3c7d5f7af0276b570903442413788b5a67b00eeaf09758937e4bb")
    ),
    row!(
        append_nul,
        "kar_ple_fixed",
        "03c9f663495beaf1dd42025f14809b7bfb8cd7ad4c7fb55e173a79b1a9720c3b",
        (5126, "b6ae282252cd0f84ab25034a9975a597010a22098aea598e3b8451ffe83442dc"),
        (5125, "62c9cbc8ebb5266a28b399cda6cade1490d37b8ad4d22c06b3e51a1f93eacd3e")
    ),
    row!(
        stored_nul,
        "original_verify_window_moe_experts",
        "24d28ccd9c3a5bbedbeb933b4feb376f840a74e21a448217488c06ee23821157",
        (1088072, "5ec3dc9094b639f21f45b888c66572ad31b572b5c676d4962b075228797149d9"),
        (1088071, "5b729056d848a33b70a16c834441e376d4328ddeab55425fea2c80db9f0ae1fb")
    ),
];

/// The modules only this set has: no Flash-Next image names them (the low-bit grouped MMQ pair and the IQ1_M Gate/Up).
pub(super) const ADDED: [Row; 3] = [
    row!(
        stored_nul,
        "mmq_original_group_lowbit_mul",
        "",
        (5013669, "1fff9777fcc15212267cbda4aa31ab22c03c1b3da5c9b09493345117c58a3c4a"),
        (5013668, "e01574868f3f563e5cd7c5701e5276cb2c17c6a1225dd2559ef0f84a1a73e2f4")
    ),
    row!(
        stored_nul,
        "mmq_original_group_lowbit_fixup",
        "",
        (544497, "8256858f381d378128b932fa86fa8f40b29f6d7a55dbc575648e440d170e83db"),
        (544496, "dea3dc24616241ae186239af518acac3eb739acddb93248dbe636e224f1d07d0")
    ),
    row!(
        stored_nul,
        "mmq_original_group_iq1m_gate_up",
        "",
        (121140, "0fc0e5d9568e65b60ca68977d1b2f2924c661a262bc0bf686f834892b6c98463"),
        (121139, "5b719f289302fddfb5221db049f58963dc0fd0b087fbcf270093926eae72f579")
    ),
];
