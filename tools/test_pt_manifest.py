"""Tests for tools/pt_manifest.py.

Run from the repository root:
    python -m unittest discover -s tools -p "test_*.py" -v

`RustCrossCheck` builds a manifest with the Python tool and has the Rust
crate hash, parse and verify it (needs `cargo`; skipped with a message when
cargo is not available).  Extra cargo arguments, for example
`--locked --offline`, can be passed in `PT_CONTRACT_CARGO_ARGS`.
"""
import contextlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pt_manifest as pm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "crates" / "larp-pt-contract"
SHIPPED = CRATE / "manifests"
REGISTRY = CRATE / "src" / "registry.rs"


def run_cli(*args):
    """Runs the CLI in-process; returns (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    raw = io.BytesIO()

    class Stdout(io.StringIO):
        buffer = raw

    stdout = Stdout()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(err):
        code = pm.main([str(a) for a in args])
    out.write(stdout.getvalue() + raw.getvalue().decode("utf-8"))
    return code, out.getvalue(), err.getvalue()


def sample(**changes):
    manifest = pm.build_manifest(
        "unit-sample", "lab/unit/sample", "sharc_v2", ["NO_PROBE_FALLBACK", "SHARC_ARM"],
        [pm.helper_entry("a.dxil", "sharc_update", 3, pm.blake3_hex(b"abc"), pm.sha256_hex(b"abc"))],
        {"manifest.txt": pm.blake3_hex(b"m"), "near/kernels.txt": pm.blake3_hex(b"k")},
    )
    manifest.update(changes)
    return manifest


class Blake3(unittest.TestCase):
    def test_official_vectors(self):
        # Empty input and "abc" from the BLAKE3 reference; the rest are the
        # official test-vector inputs (byte i = i % 251).
        self.assertEqual(pm.blake3_pure(b"").hex(), "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262")
        self.assertEqual(pm.blake3_pure(b"abc").hex(), "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85")
        prefixes = {1: "2d3adedff11b61f1", 1023: "10108970eeda3eb9", 1024: "42214739f095a406", 1025: "d00278ae47eb27b3",
                    2048: "e776b6028c7cd22a", 2049: "5f4d72f40d7a5f82", 3072: "b98cb0ff3623be03"}
        for length, prefix in prefixes.items():
            data = bytes(i % 251 for i in range(length))
            self.assertEqual(pm.blake3_pure(data).hex()[:16], prefix, length)

    def test_blake3_hex_agrees_with_pure_implementation(self):
        for length in (0, 1, 64, 65, 1024, 1025, 4096, 5000):
            data = bytes((7 * i + 3) % 256 for i in range(length))
            self.assertEqual(pm.blake3_hex(data), pm.blake3_pure(data).hex())

    def test_shipped_manifests_hash_to_their_rust_pins(self):
        # The Rust test suite checks the same pins with the `blake3` crate, so
        # this ties the pure-Python implementation to the reference one on 53
        # inputs, most of them longer than one 1024-byte chunk.
        pins = dict(re.findall(r'pin\("([^"]+)", "([0-9a-f]{64})"\)', REGISTRY.read_text(encoding="utf-8")))
        self.assertEqual(len(pins), 57)
        self.assertEqual(sorted(pins), sorted(p.stem for p in SHIPPED.glob("*.json")))
        multi_chunk = 0
        for profile, digest in pins.items():
            data = (SHIPPED / f"{profile}.json").read_bytes()
            multi_chunk += len(data) > 1024
            self.assertEqual(pm.blake3_pure(data).hex(), digest, profile)
        self.assertGreaterEqual(multi_chunk, 10)


class CanonicalJson(unittest.TestCase):
    def test_canonical_bytes_are_sorted_compact_and_stable(self):
        data = pm.canonical_bytes(sample())
        self.assertTrue(data.startswith(b'{"allow_generic_fallback":false,"expected_file_count":2,'))
        self.assertNotIn(b" ", data)
        self.assertNotIn(b"\n", data)
        again = pm.parse_strict(data)
        self.assertEqual(pm.canonical_bytes(pm.canonicalize(again)), data)

    def test_canonicalize_orders_every_array(self):
        manifest = sample()
        shuffled = dict(manifest)
        for field in ("u247_regions", "hm_args_feature_bits", "shader_files"):
            shuffled[field] = list(reversed(manifest[field]))
        with self.assertRaises(pm.ManifestError):
            pm.validate_manifest(shuffled)
        self.assertEqual(pm.canonicalize(shuffled), manifest)

    def test_strict_parser_rejects_what_rust_rejects(self):
        for bad in (b'{"a":1,"a":2}', b'{"a":1.0}', b'{"a":-1}', b'{"a":01}', b'{"a":1e3}', b'{"a":NaN}',
                    b'{"a":18446744073709551616}', b'\xef\xbb\xbf{}', b'\xff', b'{"a":1,}', b''):
            with self.assertRaises(pm.ManifestError, msg=bad):
                pm.parse_strict(bad)
        self.assertEqual(pm.parse_strict(b'{"a":18446744073709551615}'), {"a": 2**64 - 1})


class Validation(unittest.TestCase):
    def assert_rejected(self, manifest, needle):
        with self.assertRaises(pm.ManifestError) as caught:
            pm.validate_manifest(manifest)
        self.assertIn(needle, str(caught.exception))

    def test_sample_is_valid(self):
        self.assertEqual(pm.validate_manifest(sample()), 0x5000)

    def test_generic_fallback_is_impossible(self):
        for value in (True, None, 0, "false"):
            self.assert_rejected(sample(allow_generic_fallback=value), "allow_generic_fallback")
        missing = sample()
        del missing["allow_generic_fallback"]
        self.assert_rejected(missing, "missing field allow_generic_fallback")
        self.assert_rejected(sample(allow_generic_pack=True), "unknown field allow_generic_pack")
        self.assert_rejected(sample(schema_version="pack-manifest.v0"), "schema_version")

    def test_overlapping_regions_are_rejected(self):
        manifest = sample()
        manifest["u247_regions"][2]["offset"] -= 256
        self.assert_rejected(manifest, "overlap")

    def test_unaligned_and_oversized_layouts_are_rejected(self):
        region = {"access": "read_write", "align": 256, "name": "r", "offset": 0, "size": 256}
        self.assert_rejected(sample(u247_total_bytes=5 << 30), "4 GiB")
        self.assert_rejected(sample(u247_total_bytes=0xFFFF_FFFF), "4 GiB")
        self.assert_rejected(sample(u247_regions=[dict(region, offset=384)], u247_total_bytes=4096), "not a multiple of its alignment")
        self.assert_rejected(sample(u247_regions=[dict(region, align=64)], u247_total_bytes=4096), "256-byte D3D12 minimum")
        self.assert_rejected(sample(u247_regions=[dict(region, align=768)], u247_total_bytes=4096), "power of two")
        self.assert_rejected(sample(u247_regions=[dict(region, size=0)], u247_total_bytes=4096), "size 0")
        self.assert_rejected(sample(u247_regions=[dict(region, offset=4096)], u247_total_bytes=4096), "beyond")
        self.assert_rejected(sample(u247_regions=[region], u247_total_bytes=0), "regions are declared")
        self.assert_rejected(sample(u247_regions=[region], u247_total_bytes=258), "multiple of 4")
        ok = sample(u247_regions=[dict(region, align=16, access="sub_header", offset=16, size=48)], u247_total_bytes=4096)
        self.assertEqual(pm.validate_manifest(ok), 0x5000)

    def test_hybridshift_collisions_are_reproduced_and_resolved(self):
        # Offline spec: tail at 0x1644_0800 inside SHaRC v2, arm bit 13.
        total, regions = pm.layout_regions("sharc_v2")
        legacy = regions + [{"access": a, "align": 256, "name": n, "offset": 0x1644_0800 + o, "size": s} for n, o, s, a in pm._HS]
        with self.assertRaises(pm.ManifestError) as caught:
            pm.validate_layout(0x1644_0800 + pm.HS_TOTAL, legacy)
        self.assertIn("overlap", str(caught.exception))
        self.assert_rejected(sample(hm_args_feature_bits=[{"bit": 13, "name": "HS_ARM"}]), "canonical bit 11")
        self.assert_rejected(sample(hm_args_feature_bits=[{"bit": 13, "name": "HS_ARM"}, {"bit": 13, "name": "SHARC_EMISSIVE_NEE"}]),
                             "canonical order")
        with self.assertRaises(pm.ManifestError):
            pm.validate_feature_bits([{"bit": 13, "name": "SHARC_EMISSIVE_NEE"}, {"bit": 13, "name": "HS_ARM"}])
        # Canonical: bit 11 and base 0x1704_9800, right after SHaRC v2.
        total, regions = pm.layout_regions("sharc_v2_hybridshift")
        pm.validate_layout(total, regions)
        self.assertEqual((pm.HS_BASE, total), (0x1704_9800, 0x1B44_E600))
        self.assertEqual(pm.HS_BASE % 256, 0)
        self.assertEqual(next(r for r in regions if r["name"] == "hs_shift_stats_header")["offset"], 0x1704_9800)
        self.assertEqual(pm.CANONICAL_FEATURE_BITS, {"PT_SPECULAR_ARM": 10, "HS_ARM": 11, "NO_PROBE_FALLBACK": 12, "SHARC_EMISSIVE_NEE": 13,
                                                     "SHARC_ARM": 14, "PT_PICTURE": 15, "DIRECT_CHAR_ONLY_LIGHTS": 16})
        self.assertEqual(pm.validate_feature_bits([{"bit": b, "name": n} for n, b in pm.CANONICAL_FEATURE_BITS.items()]), 0x1FC00)

    def test_feature_bits_and_counts(self):
        self.assert_rejected(sample(hm_args_feature_bits=[{"bit": 40, "name": "SHARC_ARM"}]), "outside 0..32")
        self.assert_rejected(sample(hm_args_feature_bits=[{"bit": 3, "name": "TURBO"}]), "not part of the canonical")
        self.assert_rejected(sample(expected_file_count=875), "expected_file_count 875")
        self.assert_rejected(sample(profile_id="Upper"), "profile_id")
        manifest = sample()
        manifest["shader_files"][0]["rel_path"] = "../escape"
        self.assert_rejected(manifest, "rel_path")
        manifest = sample()
        del manifest["required_helpers"][0]["blake3"], manifest["required_helpers"][0]["sha256"]
        self.assert_rejected(manifest, "must pin blake3, sha256 or both")

    def test_every_canonical_layout_is_valid_and_gap_free(self):
        totals = {"none": 0, "near": 0x10B2_0600, "split": 0x1404_0600, "sharc_v1": 373_556_992,
                  "sharc_v2": 386_177_024, "sharc_v2_hybridshift": 0x1B44_E600}
        for name, expected in totals.items():
            total, regions = pm.layout_regions(name)
            self.assertEqual(total, expected, name)
            pm.validate_layout(total, regions)
            at = 0
            for region in regions:
                self.assertEqual(region["offset"], at, region["name"])
                at += region["size"]
            self.assertEqual(at, total)


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="pt-manifest-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.pack = self.tmp / "pack"
        (self.pack / "near").mkdir(parents=True)
        (self.pack / "manifest.txt").write_bytes(b"row\n" * 400)
        (self.pack / "f22a76fcb967ee59.dxil").write_bytes(b"DXBC" + bytes(range(256)) * 9)
        (self.pack / "near" / "kernels.txt").write_bytes(b"Clear DropPending Revalidate Classify\n")
        self.helpers = self.tmp / "helpers"
        self.helpers.mkdir()
        (self.helpers / "sharc_update_v2.dxil").write_bytes(b"DXBC" + b"\x01" * 5220)
        (self.helpers / "sharc_resolve_v2.dxil").write_bytes(b"DXBC" + b"\x02" * 7764)
        self.manifest = self.tmp / "out" / "unit.json"

    def generate(self):
        code, _, err = run_cli(
            "generate", "--profile-id", "unit-cli", "--pack-name", "lab/unit/cli", "--layout", "sharc_v2",
            "--feature-bit", "SHARC_ARM", "--feature-bit", "NO_PROBE_FALLBACK", "--pack-dir", self.pack,
            "--helper", f"sharc_update:sharc_update_v2.dxil={self.helpers / 'sharc_update_v2.dxil'}",
            "--helper", f"sharc_resolve:sharc_resolve_v2.dxil={self.helpers / 'sharc_resolve_v2.dxil'}",
            "-o", self.manifest)
        self.assertEqual(code, 0, err)
        return json.loads(self.manifest.read_bytes())

    def test_generate_validate_hash_and_pin(self):
        manifest = self.generate()
        self.assertEqual(manifest["expected_file_count"], 3)
        self.assertEqual([f["rel_path"] for f in manifest["shader_files"]],
                         ["f22a76fcb967ee59.dxil", "manifest.txt", "near/kernels.txt"])
        self.assertEqual(manifest["required_helpers"][0]["bytes"], 7768)
        self.assertIs(manifest["allow_generic_fallback"], False)
        self.assertEqual(self.manifest.read_bytes(), pm.canonical_bytes(manifest))

        code, out, err = run_cli("validate", self.manifest, "--pack-dir", self.pack, "--helper-dir", self.helpers)
        self.assertEqual(code, 0, err)
        digest = pm.blake3_hex(self.manifest.read_bytes())
        self.assertIn(f"OK unit-cli blake3={digest} u247_total_bytes=386177024 feature_mask=0x5000 files=3 helpers=2", out)
        self.assertEqual(run_cli("hash", self.manifest)[1].strip(), digest)
        code, out, _ = run_cli("rust-pin", self.manifest)
        self.assertEqual(code, 0)
        self.assertEqual([line.strip() for line in out.strip().splitlines()],
                         [pm.BEGIN_MARK.strip(), f'pin("unit-cli", "{digest}"),', pm.END_MARK.strip()])

    def test_validate_detects_tampered_extra_and_missing_files(self):
        self.generate()
        ok = ("validate", self.manifest, "--pack-dir", self.pack, "--helper-dir", self.helpers)
        (self.pack / "near" / "kernels.txt").write_bytes(b"Clear DropPending Revalidate Classifx\n")
        code, _, err = run_cli(*ok)
        self.assertEqual(code, 2)
        self.assertIn("'near/kernels.txt' BLAKE3 does not match", err)
        (self.pack / "near" / "kernels.txt").write_bytes(b"Clear DropPending Revalidate Classify\n")
        self.assertEqual(run_cli(*ok)[0], 0)
        (self.pack / "stray.dxil").write_bytes(b"x")
        self.assertIn("'stray.dxil' is not listed", run_cli(*ok)[2])
        (self.pack / "stray.dxil").unlink()
        (self.pack / "manifest.txt").unlink()
        self.assertIn("'manifest.txt' is missing", run_cli(*ok)[2])
        (self.pack / "manifest.txt").write_bytes(b"row\n" * 400)
        (self.helpers / "sharc_update_v2.dxil").write_bytes(b"DXBC" + b"\x03" * 5220)
        self.assertIn("'sharc_update_v2.dxil' blake3 digest does not match", run_cli(*ok)[2])
        (self.helpers / "sharc_update_v2.dxil").write_bytes(b"DXBC")
        self.assertIn("is 4 bytes; manifest requires 5224", run_cli(*ok)[2])
        (self.helpers / "sharc_update_v2.dxil").unlink()
        self.assertIn("was not found", run_cli(*ok)[2])

    def test_non_canonical_files_are_refused_until_canonicalized(self):
        manifest = self.generate()
        pretty = self.tmp / "pretty.json"
        manifest["shader_files"].reverse()
        pretty.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        code, _, err = run_cli("validate", pretty)
        self.assertEqual(code, 2)
        self.assertIn("canonical", err)
        fixed = self.tmp / "fixed.json"
        self.assertEqual(run_cli("canonicalize", pretty, "-o", fixed)[0], 0)
        self.assertEqual(fixed.read_bytes(), self.manifest.read_bytes())
        self.assertEqual(run_cli("validate", fixed)[0], 0)
        # Tampering with a canonical file changes its hash.
        tampered = self.tmp / "tampered.json"
        tampered.write_bytes(self.manifest.read_bytes().replace(b'"u247_total_bytes":386177024', b'"u247_total_bytes":386177028'))
        self.assertNotEqual(run_cli("hash", tampered)[1], run_cli("hash", self.manifest)[1])

    def test_diff_reports_semantic_changes(self):
        manifest = self.generate()
        self.assertEqual(run_cli("diff", self.manifest, self.manifest)[:2], (0, "identical\n"))
        other = json.loads(json.dumps(manifest))
        other["profile_id"] = "unit-other"
        other["shader_files"][0]["blake3"] = "0" * 64
        other["shader_files"].pop()
        other["hm_args_feature_bits"].append({"bit": 13, "name": "SHARC_EMISSIVE_NEE"})
        other["u247_regions"][0]["access"] = "reserved"
        path = self.tmp / "other.json"
        path.write_bytes(pm.canonical_bytes(other))
        code, out, _ = run_cli("diff", self.manifest, path)
        self.assertEqual(code, 1)
        for expected in ("~ profile_id: 'unit-cli' -> 'unit-other'", "- shader_files[near/kernels.txt]",
                         "~ shader_files[f22a76fcb967ee59.dxil]: blake3", "+ hm_args_feature_bits[SHARC_EMISSIVE_NEE]",
                         "~ u247_regions[pt_material_base]: access 'read_write' -> 'reserved'"):
            self.assertIn(expected, out)

    def test_command_line_entry_point(self):
        self.generate()
        result = subprocess.run([sys.executable, str(Path(pm.__file__)), "validate", str(self.manifest)],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("OK unit-cli", result.stdout)
        result = subprocess.run([sys.executable, str(Path(pm.__file__)), "validate", str(self.tmp / "absent.json")],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("error:", result.stderr)


class ShippedManifests(unittest.TestCase):
    def test_all_shipped_manifests_are_canonical_and_valid(self):
        files = sorted(SHIPPED.glob("*.json"))
        self.assertEqual(len(files), 57)
        for path in files:
            manifest, data = pm.load_manifest(path)
            self.assertEqual(manifest["profile_id"], path.stem)
            self.assertEqual(pm.canonical_bytes(pm.canonicalize(manifest)), data)
        nee = pm.load_manifest(SHIPPED / "second-splitreplaywemissivenee.json")[0]
        self.assertEqual(pm.validate_manifest(nee), 0x7000)
        self.assertEqual(nee["u247_total_bytes"], 0x1704_9800)
        intfix = pm.load_manifest(SHIPPED / "second-splitreplaywemissiveneeintfix.json")[0]
        self.assertEqual(pm.validate_manifest(intfix), 0x7000)
        self.assertEqual(intfix["u247_total_bytes"], 0x1704_9800)
        v3 = pm.load_manifest(SHIPPED / "second-splitreplaywemissivev3intfix.json")[0]
        self.assertEqual(pm.validate_manifest(v3), 0x7000)
        self.assertEqual(v3["u247_total_bytes"], 0x1704_9800)
        self.assertEqual(
            [h["name"] for h in v3["required_helpers"]],
            ["pt_split.dxil", "pt_split_replay.dxil", "sharc_resolve_v3.dxil", "sharc_screen_splat_v3.dxil", "sharc_update_v3.dxil"],
        )
        proposal = pm.load_manifest(SHIPPED / "sharc-v2-hybridshift-proposal.json")[0]
        self.assertEqual((pm.validate_manifest(proposal), proposal["u247_total_bytes"]), (0x7800, 0x1B44_E600))

    def test_seed_reproduces_the_shipped_manifests_from_the_snapshot(self):
        if not (ROOT / "emissive-vodka" / "crates" / "larp-gpu" / "src" / "pt_material.rs").is_file():
            self.skipTest("source snapshot (emissive-vodka/, path-share/) is not next to tools/")
        with tempfile.TemporaryDirectory(prefix="pt-manifest-seed-") as tmp:
            out_dir = Path(tmp) / "manifests"
            registry = Path(tmp) / "registry.rs"
            shutil.copyfile(REGISTRY, registry)
            code, _, err = run_cli("seed", "--snapshot", ROOT, "--out-dir", out_dir, "--update-registry", registry)
            self.assertEqual(code, 0, err)
            self.assertIn("seeded 57 manifest(s)", err)
            self.assertEqual(sorted(p.name for p in out_dir.iterdir()), sorted(p.name for p in SHIPPED.iterdir()))
            for path in out_dir.iterdir():
                self.assertEqual(path.read_bytes(), (SHIPPED / path.name).read_bytes(), path.name)
            self.assertEqual(registry.read_text(encoding="utf-8"), REGISTRY.read_text(encoding="utf-8"))


class RustCrossCheck(unittest.TestCase):
    def test_generated_manifest_parses_and_validates_in_rust(self):
        cargo = shutil.which("cargo") or shutil.which("cargo", path=str(Path.home() / ".cargo" / "bin"))
        if cargo is None:
            self.skipTest("cargo was not found; the Rust cross-check did not run")
        with tempfile.TemporaryDirectory(prefix="pt-manifest-cross-") as tmp:
            tmp = Path(tmp)
            pack, helpers = tmp / "pack", tmp / "helpers"
            (pack / "near").mkdir(parents=True)
            helpers.mkdir()
            files = {"manifest.txt": b"".join(b"%016x W 0 0\n" % i for i in range(300)),
                     "near/manifest.txt": b"near\n", "near/kernels.txt": b"Clear\n", "fresh-v1": b"fresh-split4-v1"}
            files.update({f"{i:016x}.dxil": b"DXBC" + bytes([i]) * (3000 + i) for i in range(24)})
            for rel, data in files.items():
                (pack / rel).write_bytes(data)
            (helpers / "pt_split.dxil").write_bytes(b"DXBC" + b"s" * 7404)
            (helpers / "sharc_update_v2.dxil").write_bytes(b"DXBC" + b"u" * 5220)
            manifest_path = tmp / "cross.json"
            code, _, err = run_cli(
                "generate", "--profile-id", "cross-python", "--pack-name", "lab/cross/python",
                "--layout", "sharc_v2_hybridshift", "--feature-bit", "HS_ARM", "--feature-bit", "SHARC_ARM",
                "--feature-bit", "SHARC_EMISSIVE_NEE", "--feature-bit", "NO_PROBE_FALLBACK", "--pack-dir", pack,
                "--helper", f"split:pt_split.dxil={helpers / 'pt_split.dxil'}",
                "--helper", f"sharc_update:sharc_update_v2.dxil={helpers / 'sharc_update_v2.dxil'}", "-o", manifest_path)
            self.assertEqual(code, 0, err)
            data = manifest_path.read_bytes()
            self.assertGreater(len(data), 4096, "the manifest must span several BLAKE3 chunks")
            digest = pm.blake3_pure(data).hex()

            env = dict(os.environ, PT_CONTRACT_CROSS_MANIFEST=str(manifest_path), PT_CONTRACT_CROSS_BLAKE3=digest,
                       PT_CONTRACT_CROSS_PACK_DIR=str(pack), PT_CONTRACT_CROSS_HELPER_DIR=str(helpers))
            command = [cargo, "test", "--manifest-path", str(CRATE / "Cargo.toml"), "--test", "cross_python",
                       *shlex.split(os.environ.get("PT_CONTRACT_CARGO_ARGS", "")), "--", "--nocapture"]
            result = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 0, output)
            self.assertNotIn("CROSS_SKIPPED", output)
            self.assertIn(f"CROSS_OK {digest} profile=cross-python allocation_bytes=457500160 feature_mask=0x7800 "
                          f"files={len(files)} helpers=2", output)

            # A manifest edited after hashing must fail the Rust side.
            manifest_path.write_bytes(data.replace(b'"pack_name":"lab/cross/python"', b'"pack_name":"lab/cross/pythoN"'))
            result = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Python and Rust disagree on the manifest BLAKE3", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
