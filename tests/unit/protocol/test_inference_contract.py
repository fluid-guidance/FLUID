"""Structural contract tests for the inference drivers.

Not accuracy experiments or real-model smokes: every test runs on a CPU in
well under a second and pins one rule of the causal / measured-clock / sealed-
input contract.
"""
import ast
import json
import os
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch


import fluid

PKG = Path(fluid.__file__).resolve().parent          # the installed package: structural reads below
from fluid.evaluation.protocol.stream_timing import (record_snapshot, sentence_times, arrival_at_char,  # noqa: E402
                                             normalized_sentence_times)
from fluid.data.input_contract import (digest, sha_file, load_contract, asr_identity,  # noqa: E402
                                              verify_asr, SCHEMA, UNSEALED, SEALED, DIAGNOSTIC_ENV, CONTRACT_ENV)
from fluid.evaluation.protocol.realtime_clock import ServerClock, TtsClock  # noqa: E402
from fluid.data.frame_provenance import FrameManifest  # noqa: E402
from fluid.baselines.common import run_provenance  # noqa: E402
from fluid.baselines.common.run_provenance import seal_completion, verify_completion  # noqa: E402

_NO_CONTRACT = {CONTRACT_ENV: "", DIAGNOSTIC_ENV: ""}


def trace(deltas, times):
    rows, text = [], ""
    for delta, ms in zip(deltas, times):
        text += delta
        record_snapshot(rows, text, ms)
    return text, rows


def _env(**kw):
    """patch.dict with unset semantics: value None removes the variable."""
    env = {k: v for k, v in os.environ.items() if k not in kw}
    env.update({k: v for k, v in kw.items() if v is not None})
    return patch.dict(os.environ, env, clear=True)


class TimingTests(unittest.TestCase):
    def test_unequal_deltas_early(self):
        text, rows = trace(["A", ". ", "B" * 20], [10, 20, 30])
        self.assertEqual(sentence_times(text, rows)[0]["t_ms"], 20)

    def test_unequal_deltas_late(self):
        text, rows = trace(["A" * 20, ". ", "B", "."], [10, 20, 30, 40])
        self.assertEqual([s["t_ms"] for s in sentence_times(text, rows)], [20, 40])

    def test_marker_and_answer_same_delta(self):
        text, rows = trace(["  </res", "ponse> 好。 A.", " B."], [1, 3, 9])
        end = text.index(">") + 1
        self.assertEqual(arrival_at_char(text, rows, end), 3)
        spoken = text[end:].strip()
        self.assertEqual(sentence_times(spoken, rows, source_text=text, start=text.index(spoken))[0]["t_ms"], 3)

    def test_whitespace_normalization(self):
        text, rows = trace(["\r\n </response> A", "   B. ", "C."], [1, 4, 7])
        start = text.index(">") + 1
        self.assertEqual([r["t_ms"] for r in normalized_sentence_times("A B. C.", text, rows, start)], [4, 7])

    def test_whitespace_normalization_both_directions(self):
        # ProAssist: the official cleanup may keep " ." where the observed
        # decode (clean_up_tokenization_spaces) wrote "."; both map, nothing else does
        text, rows = trace(["Add the", " water.", " Stir."], [1, 2, 3])
        self.assertEqual([r["t_ms"] for r in normalized_sentence_times("Add the water . Stir.", text, rows, 0)], [2, 3])
        with self.assertRaises(ValueError):
            normalized_sentence_times("Add the milk. Stir.", text, rows, 0)

    def test_official_text_alignment_skips_generated_role_header(self):
        # ProAssist generates its own role header; the official cleanup strips it, the
        # observed stream (skip_special_tokens) keeps "assistant\n\n"
        from fluid.evaluation.protocol.stream_timing import align_normalized_sentence_times
        text, rows = trace(["assistant", "\n\nTo start", ", let's boil water.", " Pour twelve ounces."], [1, 2, 3, 4])
        sents, start = align_normalized_sentence_times("To start, let's boil water. Pour twelve ounces.", text, rows)
        self.assertEqual(start, text.index("To start"))
        self.assertEqual([s["t_ms"] for s in sents], [3, 4])
        with self.assertRaises(ValueError):
            align_normalized_sentence_times("To start, let's boil milk.", text, rows)

    def test_prefix_revision(self):
        rows = []
        record_snapshot(rows, "�", 1)
        record_snapshot(rows, "你.", 2)
        self.assertEqual(sentence_times("你.", rows)[0]["t_ms"], 2)

    def test_missing_trace_is_not_estimated(self):
        with self.assertRaises(ValueError):
            sentence_times("A.", [])

    def test_repeated_sentence(self):
        text, rows = trace(["A. ", "A. ", "A."], [1, 2, 3])
        self.assertEqual([r["t_ms"] for r in sentence_times(text, rows)], [1, 2, 3])


class BackchannelTests(unittest.TestCase):
    """fillers stream, question intent answers."""

    def test_rule(self):
        from fluid.baselines.videollm_online.driver import is_backchannel, has_question_intent
        for filler in ("okay", "yeah okay", "uh-huh", "mm-hmm", "oh right", "got it", "Okay."):
            self.assertTrue(is_backchannel(filler), filler)
            self.assertFalse(has_question_intent(filler), filler)
        for q in ("right?", "good?", "okay?", "like this?", "is this right", "Like this", "this one?",
                  "how's that?", "? Okay enough", "done now"):
            self.assertTrue(has_question_intent(q), q)
            self.assertFalse(is_backchannel(q), q)
        self.assertFalse(is_backchannel("okay I put the filter in"))   # content, not a backchannel


class TemplateMarkerTests(unittest.TestCase):
    """A self-generated chat-template role header ends the turn; the text before it is
    spoken, nothing else is cut. Cases are real driver outputs."""

    def test_split(self):
        from fluid.baselines.videollm_online.driver import split_at_template_marker as split
        # three real driver outputs
        self.assertEqual(split("yep\nAssistant: and then use the whisk to mix the ingredients"), ("yep", "\nAssistant:"))
        self.assertEqual(split(" no it's not jelly it's strawberry or peach\nAssistant: and you can use the same knife"),
                         (" no it's not jelly it's strawberry or peach", "\nAssistant:"))
        self.assertEqual(split("and then the cake\nAssistant: and the cake\nAssistant: and then the cake"),
                         ("and then the cake", "\nAssistant:"))
        self.assertEqual(split("the cake\nUser: what now"), ("the cake", "\nUser:"))
        # a header at the very start = an empty turn (the driver records nothing = silence)
        self.assertEqual(split("\nAssistant: hello"), ("", "\nAssistant:"))
        # never cut: ordinary content, newlines without a header, header words inside a sentence
        for keep in ("Place the cake liner in the microwave-safe mug.", "yes, that's correct. Place one liner inside a mug.",
                     "first line\nsecond line", "the assistant: helps", "Assistant: at start without newline", ""):
            self.assertEqual(split(keep), (keep, None), keep)

    def test_generate_stops_at_marker_and_declares_it(self):
        src = (PKG / "baselines/videollm_online/driver.py").read_text()
        gen = src[src.index("    def generate(self"):src.index("def instructor_turns_by_frame")]
        self.assertIn("_, marker = split_at_template_marker(decoded)", gen)
        self.assertLess(gen.index("if marker is not None:\n                break"), gen.index("embeds = self._embed(torch.tensor([[nxt]]"))
        self.assertIn('"stopped_at_marker": marker', gen)
        self.assertIn('"template_marker_stop": TEMPLATE_MARKER.pattern', src)
        ver = (PKG / "baselines/common/verify.py").read_text()
        self.assertIn("template_marker_stop", ver)


class FrameRuleTests(unittest.TestCase):
    def test_first_frame_becomes_available_at_its_pts(self):
        # grid t shows the latest source frame with pts <= t; ticks before the first
        # decoded frame show it, available only at its pts
        try:
            from PIL import Image
        except ImportError:  # pragma: no cover
            self.skipTest("PIL not installed")
        from fluid.data import prepare_inputs as prep
        from fluid.data import frame_provenance
        pts_list = [0.30, 0.34, 0.40, 0.55, 0.70]                     # first frame at .30 s, ~24 fps then gaps

        def fake_decode(video):
            for p in pts_list:
                yield p, Image.new("RGB", (64, 36), (int(p * 200), 0, 0))
        with tempfile.TemporaryDirectory() as d:
            sess = Path(d) / "sess"; sess.mkdir()
            (sess / "video.mp4").write_bytes(b"not a real video")
            out = Path(d) / "cache"
            with patch.object(frame_provenance, "decode_pts", fake_decode):
                prep.prepare_frames(sess / "video.mp4", 0.8, out, None)
            man = FrameManifest(out)
            rows = man.rows
            self.assertEqual(len(rows), 7)                              # ticks 0 .. 6 (t < 0.8)
            self.assertEqual([r["sample_t"] for r in rows[:3]], [0.0, 0.125, 0.25])
            self.assertEqual([r["source_pts"] for r in rows[:3]], [0.30, 0.30, 0.30])
            self.assertEqual([r["available_t"] for r in rows[:3]], [0.30, 0.30, 0.30])   # not before it exists
            self.assertEqual(rows[3]["source_pts"], 0.34)                # t=.375: latest pts <= .375
            self.assertEqual(rows[4]["source_pts"], 0.40)                # t=.5
            self.assertEqual(rows[5]["source_pts"], 0.55)                # t=.625
            self.assertEqual(rows[6]["source_pts"], 0.70)                # t=.75
            for r in rows:
                self.assertLessEqual(r["source_pts"], r["available_t"] + 1e-9)
                self.assertLessEqual(r["sample_t"], r["available_t"] + 1e-9)
            self.assertTrue(man.get(6, 768)[0].exists())


class ResourceTests(unittest.TestCase):
    def test_tts_does_not_occupy_model_clock(self):
        for synth in (1, 100, 10000):
            gpu, tts = ServerClock(), TtsClock()
            gpu.call(1, 50)
            tts.schedule(1.03, synth, synth)
            self.assertEqual(gpu.start(1), 1.05)

    def test_vllo_transport_after_occupy(self):
        # Structural regression: actual driver must not call transport from
        # record(); queued transport drains AFTER occupancy of this frame.
        tree = ast.parse((PKG / "baselines/videollm_online/driver.py").read_text())
        record = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "record")
        self.assertFalse(any(isinstance(n, ast.Attribute) and n.attr == "speak_rt" for n in ast.walk(record)))

class DecodeOverheadTests(unittest.TestCase):
    """the per-token snapshot decode is instrumentation, not model time."""

    def test_proassist_loop_excludes_decode_overhead(self):
        try:
            import torch
        except ImportError:  # pragma: no cover
            self.skipTest("torch not installed in this environment")
        from fluid.baselines.proassist.decoding import _proassist_greedy_generate_impl
        V, EOS, NT = 8, 7, 6
        n_steps = 5

        class Out:
            def __init__(self, tok):
                self.past_key_values = None
                self.w2t_probs = torch.zeros(1, 1)
                self.logits = torch.full((1, 1, V), -1.0)
                self.logits[0, 0, tok] = 1.0

        class Model:
            device = "cpu"
            config = types.SimpleNamespace(w2t_target_id=NT, eos_token_id=EOS)

            def __init__(self):
                self.i = 0

            def forward(self, **kw):
                tok = 1 + self.i if self.i < n_steps else EOS
                self.i += 1
                return Out(tok)

            def get_input_embeddings(self):
                return lambda ids: ids

        class Tok:
            def decode(self, ids, **kw):
                time.sleep(0.02)           # 20 ms of pure instrumentation per token
                return " ".join(str(int(i)) for i in ids) + "."
        _proassist_greedy_generate_impl(Model(), None, None, 32, 0.0, Tok(), True)   # warm-up (imports, allocs)
        m = Model()
        w0 = time.perf_counter()
        _proassist_greedy_generate_impl(m, None, None, 32, 0.0, Tok(), True)
        wall_ms = (time.perf_counter() - w0) * 1000.0
        gt = m._last_gen_timing
        self.assertEqual(gt["n_tokens"], n_steps)
        self.assertGreaterEqual(gt["decode_overhead_ms"], 0.9 * 20 * n_steps)
        # wall = model time + instrumentation; only the model time is reported
        self.assertLessEqual(gt["total_ms"], wall_ms - 0.9 * gt["decode_overhead_ms"])
        self.assertAlmostEqual(gt["total_ms"] + gt["decode_overhead_ms"], wall_ms, delta=5.0)
        self.assertEqual(gt["tokens_ms"], sorted(gt["tokens_ms"]))
        self.assertLessEqual(gt["tokens_ms"][-1], gt["total_ms"] + 0.2)
        self.assertEqual(len(gt["deltas"]), n_steps)
        self.assertEqual(gt["raw_text"], gt["deltas"][-1]["text"])

    def test_vllo_subtracts_overhead_from_frame_occupancy(self):
        src = (PKG / "baselines/videollm_online/driver.py").read_text()
        self.assertIn('dt = (time.perf_counter() - t0) * 1000 - cur.get("decode_overhead_ms", 0.0)', src)
        pa = (PKG / "baselines/proassist/driver.py").read_text()
        self.assertIn("total_ms -= decode_overhead_ms", pa)


class InputGatingTests(unittest.TestCase):
    """sealed contract or explicit unsealed diagnostics, never a silent default."""

    def _stream(self, root):
        p = Path(root) / "task/sid/asr_stream.jsonl"
        p.parent.mkdir(parents=True)
        rows = [{"ev": "meta", "lookahead_tokens": 6, "end_silence_s": .55},
                {"ev": "chunk", "k": 0, "t_audio_start": 0, "t_audio_end": .5, "t_avail": .7},
                {"ev": "vad", "kind": "onset", "t_audio": .3, "t_avail": .7, "chunk": 0},
                {"ev": "final", "utt": 1, "t_audio_end": 1, "t_avail": 1.1, "text": "A"}]
        p.write_text("\n".join(json.dumps(r) for r in rows))
        return p

    def test_no_contract_no_diagnostic_fails(self):
        with tempfile.TemporaryDirectory() as d, _env(**_NO_CONTRACT):
            p = self._stream(d)
            with self.assertRaises(RuntimeError):
                verify_asr(p)
            with self.assertRaises(RuntimeError):
                load_contract(required=False)

    def test_diagnostic_is_explicit_and_stamped(self):
        with tempfile.TemporaryDirectory() as d, _env(**{CONTRACT_ENV: None, DIAGNOSTIC_ENV: "1"}):
            p = self._stream(d)
            ident = verify_asr(p)
            self.assertEqual(ident["input_mode"], UNSEALED)
            self.assertIsNone(load_contract(required=False))
            with self.assertRaises(RuntimeError):     # required=True never yields to diagnostics
                load_contract(required=True)

    def test_sealed_sha_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); p = self._stream(d)
            inputs = {"asr_root": d, "asr": {"task/sid": asr_identity(p)}, "frames": {}, "knowledge": {}}
            contract = root / "contract.json"
            contract.write_text(json.dumps({"schema": SCHEMA, "inputs": inputs, "sha256": digest(inputs)}))
            with _env(**{CONTRACT_ENV: str(contract), DIAGNOSTIC_ENV: None}):
                ident = verify_asr(p)
                self.assertEqual((ident["n_finals"], ident["input_mode"]), (1, SEALED))
                p.write_text(p.read_text().replace('"A"', '"B"'))
                with self.assertRaises(ValueError):
                    verify_asr(p)

    def test_asr_causality_checks(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._stream(d)
            rows = [json.loads(l) for l in p.read_text().splitlines()]
            rows[3]["t_avail"] = 0.9                      # final before its audio ended
            p.write_text("\n".join(json.dumps(r) for r in rows))
            with self.assertRaises(ValueError):
                asr_identity(p)


class FreezeTests(unittest.TestCase):
    def test_future_pts_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "frame_manifest.json"
            p.write_text(json.dumps({"schema": "causal-frames/1", "frames": [{"index": 0, "source_pts": .2, "available_t": .1}]}))
            with self.assertRaises(ValueError):
                FrameManifest(d)

    def test_completed_artifact_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); run = {"test": 1}
            (p / "freeze_manifest.json").write_text(json.dumps({"run": run, "sha256": digest(run)}))
            (p / "responses.jsonl").write_text("one\n")
            seal_completion(p); self.assertTrue(verify_completion(p))
            extra = p / "unexpected.jsonl"
            extra.touch()
            with self.assertRaises(ValueError):
                verify_completion(p)
            extra.unlink()
            (p / "responses.jsonl").write_text("two\n")
            with self.assertRaises(ValueError):
                verify_completion(p)


    def test_clear_partial_keeps_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "freeze_manifest.json").write_text("{}")
            (p / "responses.jsonl").write_text("x")
            (p / "sub").mkdir(); (p / "sub" / "a").write_text("y")
            removed = run_provenance._clear_partial(p)
            self.assertEqual(sorted(removed), ["responses.jsonl", "sub"])
            self.assertEqual(sorted(q.name for q in p.iterdir()), ["freeze_manifest.json"])

    def test_tts_namespace_and_formal_replay(self):
        from unittest.mock import Mock
        from fluid.speech.tts.tts_client import TtsClient
        for name, fresh in (("one", True), ("two", False)):
            client = TtsClient("http://localhost", namespace=name, fresh=fresh)
            client.server_identity = "server"
            client._http_synth = Mock()
            client.synth("hello")
            client.synth("hello")
            self.assertEqual(client._http_synth.call_count, 2)
            payload = client._http_synth.call_args.args[0]
            self.assertEqual((payload["run_namespace"], payload["fresh"]), (name, fresh))


# ---------------------------------------------------------------------------
# Canonical task knowledge K: its render, FLUID consumption, closure
# ---------------------------------------------------------------------------
_SOURCES = {"knowledge_store": {"path": "/x", "sha256": "a"}}


def _k():
    """The canonical K of a fictional three-step task (no real task content)."""
    from fluid.data import knowledge_canonical as kc
    steps = [{"n": 1, "name": "Fill jug", "instruction": "Fill the blue jug with 12 fluid ounces of water.",
              "done_when": "the blue jug holds 12 fluid ounces of water, poured from the tap.", "prerequisites": []},
             {"n": 2, "name": "Open lid", "instruction": "Open the lid of the box.",
              "done_when": "the lid is open.", "prerequisites": []},
             {"n": 3, "name": "Pour water", "instruction": "Pour the water into the box.",
              "done_when": "water is in the box.", "prerequisites": [1, 2]}]
    return {"schema": kc.SCHEMA, "task": "t", "objects": ["blue jug", "box", "lid"], "steps": steps}


class TestCanonicalKnowledge(unittest.TestCase):
    def test_render_and_validate(self):
        from fluid.data import knowledge_canonical as kc
        K = _k()
        self.assertEqual(kc.validate(K), [])
        text = kc.render_text(K)
        self.assertIn("Objects: blue jug, box, lid", text)
        self.assertIn("Step 3 — Pour water\nInstruction: Pour the water into the box.\nDone when: water is in the box.\n"
                      "Prerequisites: Steps 1 and 2", text)
        self.assertNotIn("water jug", text)                       # only K.objects names are rendered
        self.assertNotIn("[STEPS]", text)
        self.assertEqual(text.count("\nStep "), 3)                # exactly one header per step
        # identity is over the whole K; render changes with any fact
        K2 = json.loads(json.dumps(K)); K2["steps"][0]["done_when"] = "the jug is full."
        self.assertNotEqual(kc.k_digest(K), kc.k_digest(K2))

    def test_pack_from_canonical(self):
        from fluid.data.knowledge_pack import pack_from_canonical, PACK_FORMAT, KnowledgePackError
        from fluid.data import knowledge_canonical as kc
        K = _k()
        pack = pack_from_canonical(K, _SOURCES, sealed=True)
        self.assertEqual((pack.format, pack.n_steps, pack.sealed), (PACK_FORMAT, 3, True))
        self.assertEqual(pack.canonical_sha256, kc.k_digest(K))
        self.assertEqual(pack.pack_text, kc.render_text(K))
        self.assertEqual((pack.source_file, pack.source_sha256), ("/x", "a"))
        bad = dict(_SOURCES, teacher_utterances={"path": "/z", "sha256": "c"})
        with self.assertRaises(KnowledgePackError):
            pack_from_canonical(K, bad, sealed=True)


    def test_contract_canonical_knowledge_is_sha_checked(self):
        from fluid.data import knowledge_canonical as kc
        from fluid.data.knowledge_pack import build as canonical_pack
        K = _k()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            kp = root / "K.json"; kp.write_text(json.dumps(K))
            rec = {"schema": kc.SCHEMA, "path": str(kp), "sha256": sha_file(kp), "canonical_sha256": kc.k_digest(K),
                   "text_sha256": digest(kc.render_text(K)), "compiled_path": None}
            rec["text_sha256"] = __import__("hashlib").sha256(kc.render_text(K).encode()).hexdigest()
            inputs = {"asr_root": d, "asr": {}, "frames": {}, "knowledge": {"t": rec}}
            contract = root / "contract.json"
            contract.write_text(json.dumps({"schema": SCHEMA, "inputs": inputs, "sha256": digest(inputs)}))
            with _env(**{CONTRACT_ENV: str(contract), DIAGNOSTIC_ENV: None}):
                pack = canonical_pack("t")
                self.assertTrue(pack.sealed)
                self.assertEqual(pack.canonical_sha256, rec["canonical_sha256"])
                kp.write_text(json.dumps(dict(K, objects=K["objects"] + ["spoon"])))
                with self.assertRaises(ValueError):
                    canonical_pack("t")


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# Per-session recipe knowledge (knowledge-recipe/1, HoloAssist)
# ---------------------------------------------------------------------------
class TestRecipeKnowledge(unittest.TestCase):
    def _K(self):
        from fluid.data import knowledge_canonical as kc
        pre = [[], [1], [2], []]
        steps = ["Open the side door.", "Remove the battery.", "Close the door.", "Turn the camera on."]
        return {"schema": kc.SCHEMA_RECIPE, "task": "setup_gopro", "session": "R000-test", "task_type": "setup gopro",
                "objects": [], "steps": [{"n": i + 1, "instruction": s, "prerequisites": pre[i]} for i, s in enumerate(steps)]}

    def test_validate_render_and_pack(self):
        from fluid.data import knowledge_canonical as kc
        from fluid.data.knowledge_pack import pack_from_canonical, PACK_FORMAT_RECIPE, KnowledgePackError
        K = self._K()
        self.assertEqual(kc.validate(K), [])
        text = kc.render_text(K)
        self.assertIn("task: setup gopro | 4 steps | source: task recipe", text)
        self.assertNotIn("Objects:", text)
        self.assertNotIn("Done when:", text)
        self.assertEqual(text.count("\nStep "), 4)
        self.assertIn("Step 3\nInstruction: Close the door.\nPrerequisites: Step 2", text)
        self.assertIn("Step 4\nInstruction: Turn the camera on.\nPrerequisites: none", text)
        pack = pack_from_canonical(K, _SOURCES, sealed=True)
        self.assertEqual((pack.format, pack.session, pack.n_steps), (PACK_FORMAT_RECIPE, "R000-test", 4))
        self.assertEqual(pack.canonical_sha256, kc.k_digest(K))
        bad = dict(K, objects=["door"])
        self.assertTrue(kc.validate(bad))
        with self.assertRaises(KnowledgePackError):
            pack_from_canonical(K, {"knowledge_store": {"path": "/x", "sha256": "a"}, "utterances": {"path": "/u", "sha256": "c"}}, sealed=True)

    def test_contract_lookup_prefers_session_entry(self):
        from fluid.data.input_contract import knowledge_record
        doc = {"inputs": {"knowledge": {"coffee": {"schema": "knowledge-canonical/1"},
                                         "setup_gopro/R000-test": {"schema": "knowledge-recipe/1"}}}}
        self.assertEqual(knowledge_record(doc, "coffee", "T23")[0], "coffee")
        self.assertEqual(knowledge_record(doc, "setup_gopro", "R000-test")[0], "setup_gopro/R000-test")
        with self.assertRaises(KeyError):
            knowledge_record(doc, "setup_gopro", "R999")
