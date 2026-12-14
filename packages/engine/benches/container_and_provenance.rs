//! Container Framing, Embedded `.dnam-bin` Extraction, ZOH Rescaling & Provenance Criterion
//! Benchmarks (`benches/container_and_provenance.rs`).

#[path = "../tests/sona_test_support/arena_builder.rs"]
mod arena_builder;

use std::hint::black_box;

use arena_builder::build_sona_extended_container;
use dnam_engine::container::DnamContainerView;
use dnam_engine::memory::{AlignedBuffer, CacheLine64};
use dnam_engine::provenance::pqc::{
    composite_verify, hpke_open_cek_pq, hpke_seal_cek_pq, slh_dsa_192s_verify,
};
use dnam_engine::provenance::security::{
    WatermarkSeedScope, derive_watermark_seed_hmac_sha256,
    extract_cabinet_tier_fingerprint_component,
};
use dnam_engine::provenance::{
    DefaultCryptoProvider, RustCryptoProvider, extract_structural_hash_224d,
};
use dnam_engine::{DnamEngine, Tier, extract_dnam_bin};
use dnam_vm::ZohRateContext;
use dnam_vm::bin::DnamBinView;
use dnam_vm::math::DefaultMathBackend;
use hotpath::criterion::{Criterion, Throughput, criterion_group, criterion_main};

fn make_bench_container() -> AlignedBuffer<CacheLine64> {
    let raw = build_sona_extended_container(false, false);
    let mut aligned = AlignedBuffer::<CacheLine64>::new_zeroed(raw.len() / 64);
    aligned.as_bytes_mut().copy_from_slice(&raw);
    aligned
}

fn bench_container_and_zoh(c: &mut Criterion) {
    let container = make_bench_container();
    let crypto = DefaultCryptoProvider::default();
    let mut group = c.benchmark_group("container_and_zoh");
    group.throughput(Throughput::Bytes(container.as_bytes().len() as u64));

    group.bench_function("from_bytes_crc32c", |b| {
        b.iter(|| {
            let view =
                DnamContainerView::from_bytes(black_box(container.as_bytes()), &crypto).unwrap();
            black_box(view.preamble.header_crc32c)
        });
    });

    group.bench_function("extract_and_bind_dnam_bin", |b| {
        b.iter(|| {
            let dbin = extract_dnam_bin(black_box(container.as_bytes())).unwrap();
            let bin_view = DnamBinView::bind_prevalidated(dbin).unwrap();
            black_box(bin_view.retained_tier)
        });
    });

    group.bench_function("zoh_compute_96khz", |b| {
        b.iter(|| {
            let rescaled = ZohRateContext::compute(
                black_box(48_000.0),
                black_box(96_000.0),
                dnam_vm::RenderMode::Live,
            )
            .unwrap();
            black_box(rescaled.k_ctrl)
        });
    });

    let mut engine = DnamEngine::<DefaultMathBackend>::with_max_capacity();
    group.bench_function("hot_swap_reload_in_place", |b| {
        b.iter(|| {
            engine
                .reload_model_in_place(black_box(container.as_bytes()), Tier::Full, 48_000)
                .unwrap();
        });
    });

    group.finish();
}

fn bench_provenance_and_watermark(c: &mut Criterion) {
    let container = make_bench_container();
    let crypto = DefaultCryptoProvider::default();
    let view = DnamContainerView::from_bytes(container.as_bytes(), &crypto).unwrap();
    let arena = view.arena_storage.as_bytes();

    let mut group = c.benchmark_group("provenance_and_watermark");

    group.bench_function("extract_structural_hash_224d", |b| {
        b.iter(|| black_box(extract_structural_hash_224d(black_box(arena)).unwrap()));
    });

    let refl_256b = [0u8; 256];
    let strip_2624b = [0u8; dnam_vm::bin::SONA_V5_STRIP_WIRE_BYTES];
    group.bench_function("extract_cabinet_tier_fingerprint", |b| {
        b.iter(|| {
            black_box(
                extract_cabinet_tier_fingerprint_component(
                    black_box(&refl_256b),
                    black_box(&strip_2624b),
                    black_box(8),
                )
                .unwrap(),
            )
        });
    });

    let wm_key = [0x5Au8; 32];
    let wm_scope = WatermarkSeedScope {
        sig_suite_id: dnam_engine::provenance::SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        marketplace_pubkey: vec![0x11; dnam_engine::provenance::COMPOSITE_SIG_PUBKEY_BYTES],
        watermark_key_id: [0x22; 16],
        creator_signed_manifest_sha256: [0x33; 32],
        model_id: [0x44; 16],
        watermark_profile_sha256: [0x55; 32],
        owning_tier: 1,
    };
    let license_id = [0x66u8; 16];
    let buyer_id = [0x77u8; 16];
    group.bench_function("derive_watermark_seed_hmac_sha256", |b| {
        b.iter(|| {
            black_box(
                derive_watermark_seed_hmac_sha256(
                    black_box(&wm_key),
                    black_box(&wm_scope),
                    Some((black_box(&license_id), black_box(&buyer_id))),
                )
                .unwrap(),
            )
        });
    });

    let c_seed = [0x42u8; 32];
    let c_pk = RustCryptoProvider::composite_pubkey_from_seed(&c_seed).unwrap();
    let msg = b"DNAM-PQC-BENCH-PAYLOAD";
    let c_sig = RustCryptoProvider::composite_sign(&c_seed, msg).unwrap();
    group.bench_function("pqc_composite_verify_rfc10073", |b| {
        b.iter(|| {
            composite_verify(black_box(&c_pk), black_box(msg), black_box(&c_sig)).unwrap();
        });
    });

    let dev_seed = [0x88u8; 32];
    let dev_pk = RustCryptoProvider::hybrid_kem_pubkey_from_seed(&dev_seed).unwrap();
    let cek = [0xABu8; 32];
    let (enc, wrapped) =
        hpke_seal_cek_pq(&[0x55u8; 32], &dev_pk, b"bench-info", b"bench-aad", &cek).unwrap();
    group.bench_function("pqc_hpke_open_mlkem1024_p384", |b| {
        b.iter(|| {
            black_box(
                hpke_open_cek_pq(
                    black_box(&dev_seed),
                    black_box(&enc),
                    black_box(b"bench-info"),
                    black_box(b"bench-aad"),
                    black_box(&wrapped),
                )
                .unwrap(),
            );
        });
    });

    let oem_seed = [0x19u8; 32];
    let oem_pk = RustCryptoProvider::slh_dsa_192s_pubkey_from_seed(&oem_seed);
    let oem_sig = RustCryptoProvider::slh_dsa_192s_sign(&oem_seed, msg);
    group.bench_function("pqc_slh_dsa_192s_verify", |b| {
        b.iter(|| {
            slh_dsa_192s_verify(black_box(&oem_pk), black_box(msg), black_box(&oem_sig)).unwrap();
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_container_and_zoh,
    bench_provenance_and_watermark
);
criterion_main!(benches);
