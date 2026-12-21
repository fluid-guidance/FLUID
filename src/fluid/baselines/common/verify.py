"""Verify formal session coverage, sealed inputs, model settings and played output."""
import hashlib
import json
import re
import argparse
from pathlib import Path

from fluid.data.knowledge_pack import PACK_FORMAT, PACK_FORMAT_RECIPE  # noqa: E402
from fluid.baselines.common.config import PROASSIST_FORMAL_THRESHOLD  # noqa: E402

# The knowledge text derives from the ONE bench knowledge file (knowledge-canonical/1
# per WTaG task, knowledge-recipe/1 per HoloAssist session): `sources` names only
# `knowledge_store`; a pack that names utterances as a source is not the canonical pack.
KP_SOURCE = "knowledge_store"

def main(argv=None):
    from fluid.data.loader import test_sessions

    parser = argparse.ArgumentParser(prog="fluid baseline verify", description="Verify a complete formal run.")
    parser.add_argument("root", type=Path)
    parser.add_argument("--dataset", choices=("wtag", "holoassist"), required=True)
    parser.add_argument("--allow-subset", action="store_true", help="check smoke sessions without formal certification")
    args = parser.parse_args(argv)
    root = args.root
    expected = {(s["task"], s["sid"]) for s in test_sessions(dataset=args.dataset)}
    present = {(p.parent.parent.name, p.parent.name) for p in root.glob("*/*/.done") if p.is_file()}
    complete = present == expected and len(expected) == {"wtag": 43, "holoassist": 72}[args.dataset]
    if not present or not present <= expected or not (complete or args.allow_subset):
        print(f"INCOMPLETE: missing {sorted(expected-present)}, unexpected {sorted(present-expected)}")
        return 1
    systems = set()
    models = set()
    expect_theta = PROASSIST_FORMAL_THRESHOLD
    from fluid.evaluation.protocol.realtime_clock import TIME_MODEL, check_trace  # noqa: E402
    from fluid.baselines.common.run_provenance import verify_completion  # noqa: E402
    from fluid.evaluation.protocol.stream_timing import VERSION as DELTA_VERSION  # noqa: E402
    sessions = sorted(root / task / sid for task, sid in present)
    contracts, codes = set(), set()
    fails, warns = [], []
    tot_rows = tot_audio = 0
    _sha_cache: dict[str, str] = {}


    def _sha(path: str) -> str | None:
        if path not in _sha_cache:
            p = Path(path)
            _sha_cache[path] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
        return _sha_cache[path]


    def _bench_session(d: Path) -> dict | None:
        """The bench session of a driver directory <root>/<task>/<sid> (fluid.data.loader;
        session ids are unique across the release, the task name is the fallback key)."""
        from fluid.data import loader
        return loader.session_by_id(d.name) or loader.session(d.parent.name, d.name)


    for d in sessions:
        sid = f"{d.parent.name}/{d.name}"
        bench_sess = None
        try:
            bench_sess = _bench_session(d)
        except Exception as e:  # noqa: BLE001
            fails.append(f"{sid}: bench session not resolvable ({e})")
        if bench_sess is None:
            fails.append(f"{sid}: bench session not in the manifest inventory")
        if (d / "error.log").exists():
            fails.append(f"{sid}: error.log present")
        rp, res = d / "run_params.json", d / "responses.jsonl"
        if not rp.exists() or not res.exists():
            fails.append(f"{sid}: missing run_params/responses")
            continue
        try:
            params = json.loads(rp.read_text())
            rows = [json.loads(l) for l in res.read_text().splitlines() if l.strip()]
        except Exception as e:  # noqa: BLE001
            fails.append(f"{sid}: parse error {e}")
            continue
        ts = [r["t_decided"] for r in rows]
        if ts != sorted(ts):
            fails.append(f"{sid}: timestamps out of order")
        if any(not (r.get("text") or "").strip() for r in rows):
            fails.append(f"{sid}: empty text row")
        tot_rows += len(rows)
        stats = params.get("stats", params)
        spst = (stats.get("speech") or {}).get("stats") or {}
        n_audio = sum(1 for r in rows if r.get("audio_start_s") is not None)
        tot_audio += n_audio
        if spst.get("synth_errors", 0):
            fails.append(f"{sid}: synth_errors={spst['synth_errors']}")
        if n_audio != len(rows):
            fails.append(f"{sid}: audio intervals for only {n_audio} of {len(rows)} rows")
        aud = [(r["audio_start_s"], r["audio_end_s"]) for r in rows
               if r.get("audio_start_s") is not None
               and r.get("audio_end_s") is not None]
        for (s0, e0), (s1, e1) in zip(aud, aud[1:]):
            if s1 < e0 - 1e-6:
                fails.append(f"{sid}: overlapping audio intervals {e0}->{s1}")
                break
        ui = (params.get("stats") or {}).get("user_input") or {}
        if ui.get("mode") == "native_audio":
            # a model hearing the separated user audio directly (Gemini Live): the unified-audio gate
            # is met by construction; no ASR tree is involved
            if not ui.get("source", "").endswith("audio_user.wav"):
                fails.append(f"{sid}: native_audio source is not audio_user.wav ({ui.get('source')!r})")
        else:
            if ui.get("mode") != "asr":
                fails.append(f"{sid}: user_input.mode={ui.get('mode')!r} (expected asr)")
            if not (d / "exposure.jsonl").exists():
                fails.append(f"{sid}: missing exposure.jsonl")
            if ui.get("mode") == "asr" and ui.get("n_finals") and not ui.get("exposure_rows"):
                warns.append(f"{sid}: ASR finals present but no exposure rows recorded")
        hist = params.get("history") or {}
        if hist.get("method") != "context_reset" or hist.get("self_outputs_retained"):
            fails.append(f"{sid}: history.method={hist.get('method')!r} (expected context_reset)")
        sha = params.get("gt_source_sha256") or hist.get("gt_source_sha256")
        # the reference is the session's bench utterances.jsonl (manifest-resolved), not the
        # path the run recorded: a sha that differs from the bench file is a FAIL
        ref = bench_sess["files"]["utterances"] if bench_sess else None
        if not sha:
            fails.append(f"{sid}: no gt_source_sha256 recorded")
        elif ref and Path(ref).exists():
            cur = _sha(ref)
            if cur != sha:
                fails.append(f"{sid}: gt_source_sha256 {sha[:12]} != current bench utterances {cur[:12]} (GT changed since the run)")
        else:
            warns.append(f"{sid}: bench utterances not on disk; gt_source_sha256 not re-verified")
        n_cut = sum(1 for r in rows if r.get("history_cutoff_t") is not None)
        if rows and n_cut != len(rows):
            fails.append(f"{sid}: {len(rows) - n_cut}/{len(rows)} rows lack history_cutoff_t")
        # release law: every GT run must carry the shared release table
        try:
            from fluid.evaluation.protocol import history_release as GR
            if hist.get("release_law") != GR.RELEASE_LAW:
                fails.append(f"{sid}: history.release_law={hist.get('release_law')!r} (expected {GR.RELEASE_LAW})")
            elif bench_sess is not None:
                cur_full = GR.build_release_table(bench_sess)
                cur_tab = cur_full["sha256"]
                if hist.get("release_table_sha256") != cur_tab:
                    fails.append(f"{sid}: release_table_sha256 {str(hist.get('release_table_sha256'))[:12]} != current {cur_tab[:12]}")
                # deadline-law invariants of the table every scored event relies on:
                # release >= max(t1, D), non-decreasing, every row released
                for msg in GR.check_table(cur_full)[:5]:
                    fails.append(f"{sid}: release table invariant: {msg}")
            n_prov = sum(1 for r in rows if r.get("t_decided") is not None and "gt_last_release_t" in r)
            if rows and n_prov != len(rows):
                fails.append(f"{sid}: {len(rows) - n_prov}/{len(rows)} rows lack t_decided / gt_last_release_t")
            # strict boundary: the last GT row in the history was released BEFORE the decision
            n_bad = sum(1 for r in rows if r.get("gt_last_release_t") is not None and r.get("t_decided") is not None
                        and float(r["gt_last_release_t"]) >= float(r["t_decided"]))
            if n_bad:
                fails.append(f"{sid}: {n_bad} rows decided at or before their gt_last_release_t (boundary leak)")
        except Exception as e:  # noqa: BLE001
            fails.append(f"{sid}: release-law check failed ({e})")
        # measured-rt/1: one strict measured clock — run declares the time model,
        # the TTS device is recorded, every spoken row carries a monotone
        # trace whose audio starts no earlier than its text is ready, and the
        # decision stamp (t_decided) is the trace's t_decision (never backfilled)
        tm = params.get("time_model") or {}
        if tm.get("time_model") != TIME_MODEL:
            fails.append(f"{sid}: time_model={tm.get('time_model')!r} (expected {TIME_MODEL})")
        if not tm.get("hardware"):
            fails.append(f"{sid}: time_model.hardware not recorded")
        if tm.get("batch_size") != 1:
            fails.append(f"{sid}: time_model.batch_size={tm.get('batch_size')!r} (expected 1)")
        spm = (params.get("stats") or params).get("speech") or {}
        if tm.get("native_audio_output"):
            # model-native speech (realtime-API systems, fluid.baselines.gemini_live): no Kokoro
            # transport; the run must declare the native output and a bound session identity
            if spm.get("mode") != "model_native" or not spm.get("server_identity"):
                fails.append(f"{sid}: native-audio run without speech.mode=model_native / server_identity")
            if params.get("user_input_mode") != "native_audio":
                fails.append(f"{sid}: native-audio-output run with user_input_mode={params.get('user_input_mode')!r}")
            if (spm.get("stats") or {}).get("untranscribed_spoken"):
                fails.append(f"{sid}: {spm['stats']['untranscribed_spoken']} spoken outputs without a transcript "
                             "(audible but unscorable)")
        elif not spm.get("engine_device"):
            fails.append(f"{sid}: missing TTS device")
        if spm.get("time_model") != TIME_MODEL:
            fails.append(f"{sid}: speech.time_model={spm.get('time_model')!r}")
        # per-system official-config invariants
        _sysname = str(params.get("system") or "")
        _stats = params.get("stats") or {}
        if _sysname == "proassist_8b":
            if list(_stats.get("frame_shape") or []) != [3, 384, 384]:
                fails.append(f"{sid}: ProAssist frame_shape={_stats.get('frame_shape')} (expected [3, 384, 384], official crop)")
            if params.get("max_new_tokens") != 100 or params.get("sentence_stop"):
                fails.append(f"{sid}: ProAssist generation not official (max_new_tokens={params.get('max_new_tokens')}, "
                             f"sentence_stop={params.get('sentence_stop')!r})")
            if params.get("knowledge_placement") != "user_open":
                fails.append(f"{sid}: ProAssist knowledge_placement={params.get('knowledge_placement')!r} (expected user_open)")
            # theta = config.PROASSIST_FORMAL_THRESHOLD
            _th = params.get("not_talk_threshold")
            if _th is None or abs(float(_th) - expect_theta) > 1e-9:
                fails.append(f"{sid}: ProAssist not_talk_threshold={_th!r} (expected {expect_theta})")
        elif _sysname == "videollm_online_8b":
            if "user_turns_backchannel_stream" not in _stats:
                fails.append(f"{sid}: VLLO run without the backchannel->stream rule (stats key missing)")
            if params.get("backchannel") not in (None, "stream"):
                fails.append(f"{sid}: VLLO backchannel={params.get('backchannel')!r} (expected stream; question intent -> answer)")
            # template-marker stop: the chat template's role headers are
            # never spoken; the run must declare the rule and no spoken row may contain one
            if not (params.get("decoding") or {}).get("template_marker_stop") or "marker_stops" not in _stats:
                fails.append(f"{sid}: VLLO run without the template-marker stop (decoding.template_marker_stop / stats.marker_stops)")
            for _r in rows:
                if re.search(r"\n(?:Assistant|User):", _r.get("text") or ""):
                    fails.append(f"{sid}: VLLO spoken text contains a template role header: {(_r.get('text') or '')[:60]!r}")
                    break
            for rr in (params.get("context_resets") or []):
                if rr.get("mode") != "batched_prefill":
                    fails.append(f"{sid}: VLLO context reset not batched ({rr.get('mode')!r})"); break
            _dec = params.get("decoding") or {}
            if _dec.get("max_new_tokens") != 100 or _dec.get("sentence_stop"):
                fails.append(f"{sid}: VLLO generation not official ({_dec})")
        elif _sysname == "joyai_vl_recon":
            if params.get("image_max_pixels") != 262144:
                fails.append(f"{sid}: JoyAI image_max_pixels={params.get('image_max_pixels')!r} (expected 262144)")
            _dec = params.get("decoding") or {}
            # official start_adapter.sh sampling with a fixed seed
            _want = {"temperature": 0.8, "top_p": 0.9, "top_k": 40, "repetition_penalty": 1.05,
                     "presence_penalty": 0.4, "max_tokens": 256}
            _bad = {k: _dec.get(k) for k, v in _want.items() if _dec.get(k) != v}
            if _bad or not isinstance(_dec.get("seed"), int):
                fails.append(f"{sid}: JoyAI decoding not the official sampling with a fixed seed ({_bad or 'seed missing'})")
            if "not the official JoyAI runtime" not in str(params.get("system_identity") or ""):
                fails.append(f"{sid}: JoyAI run without the declared system_identity (checkpoint + FLUID adapter)")
        for r in rows:
            tr = r.get("timing")
            if not tr:
                fails.append(f"{sid}: row @{r.get('t_decided')} without a measured-rt trace")
                break
            bad = check_trace(tr)
            if bad:
                fails.append(f"{sid}: trace not monotone @{r.get('t_decided')}: {bad[0]}")
                break
            if abs(float(r["t_decided"]) - float(tr["t_decision"])) > 1e-3:
                fails.append(f"{sid}: t_decided {r['t_decided']} != t_decision {tr['t_decision']}")
                break
            if r.get("audio_start_s") is not None and tr.get("t_text_ready") is not None \
                    and float(r["audio_start_s"]) + 1e-6 < float(tr["t_text_ready"]):
                fails.append(f"{sid}: audio starts {r['audio_start_s']} before text ready {tr['t_text_ready']}")
                break
            if tr.get("t_infer_start") is not None and tr.get("t_input_avail") is not None \
                    and float(tr["t_infer_start"]) + 1e-6 < float(tr["t_input_avail"]):
                fails.append(f"{sid}: inference before its input @{r.get('t_decided')}")
                break
        kp = params.get("knowledge_pack") or {}
        recipe = kp.get("format") == PACK_FORMAT_RECIPE
        if kp.get("format") not in (PACK_FORMAT, PACK_FORMAT_RECIPE):
            fails.append(f"{sid}: knowledge_pack.format={kp.get('format')!r} (expected {PACK_FORMAT} or {PACK_FORMAT_RECIPE})")
        if recipe and kp.get("session") != d.name:
            fails.append(f"{sid}: recipe knowledge pack belongs to session {kp.get('session')!r}, not this one")
        if not kp.get("n_steps"):
            fails.append(f"{sid}: empty knowledge pack (n_steps={kp.get('n_steps')})")
        if not kp.get("canonical_sha256"):
            fails.append(f"{sid}: knowledge pack without canonical_sha256 (not derived from the sealed task knowledge)")
        srcs = kp.get("sources") or {}
        if any(k in srcs for k in ("teacher_utterances", "utterances", "session_utterances")):
            fails.append(f"{sid}: knowledge pack derives from utterances (not the canonical knowledge file)")
        rec = srcs.get(KP_SOURCE) or {}
        if not rec.get("sha256"):
            fails.append(f"{sid}: knowledge pack without source provenance for {KP_SOURCE}")
        else:
            cur = _sha(rec.get("path", "")) if rec.get("path") else None
            if cur is None:
                warns.append(f"{sid}: knowledge pack source {KP_SOURCE} not on disk; sha not re-verified")
            elif cur != rec["sha256"]:
                fails.append(f"{sid}: knowledge pack source {KP_SOURCE} changed since the run "
                             f"({rec['sha256'][:12]} -> {cur[:12]})")
        # fail-closed run identity — freeze + completion receipt, sealed
        # inputs, and every spoken row timed from observed deltas (never estimated)
        fz, cp = d / "freeze_manifest.json", d / "completion.json"
        if not fz.exists() or not cp.exists():
            fails.append(f"{sid}: freeze_manifest.json / completion.json missing (unsealed run)")
        else:
            try:
                verify_completion(d)
                run = json.loads(fz.read_text())["run"]
            except Exception as e:  # noqa: BLE001
                fails.append(f"{sid}: completion receipt invalid: {e}")
                run = {}
            if run:
                from fluid.data.loader import inference_horizon
                systems.add(run["system"])
                if bench_sess and run["horizon_s"] != inference_horizon(bench_sess):
                    fails.append(f"{sid}: changed inference horizon")
                if params["system"] != run["system"]:
                    fails.append(f"{sid}: conflicting driver identity")
                if run["system"] in ("proassist_8b", "videollm_online_8b", "joyai_vl_recon"):
                    models.add(json.dumps([run["extra"]["model"], tm["precision"]], sort_keys=True))
                if run["system"] != "gemini_live_38" and ui.get("stream_sha256") != run["asr"]["stream_sha256"]:
                    fails.append(f"{sid}: ASR identity mismatch")
                if run["system"] == "gemini_live_38" and params.get("gt_mode") != "rebuild":
                    fails.append(f"{sid}: expected Gemini history reconstruction")
                if run["task"] != d.parent.name or run["sid"] != d.name:
                    fails.append(f"{sid}: session identity mismatch")
                if run["system"] not in ("gemini_live_38", "joyai_vl_recon", "videollm_online_8b", "proassist_8b"):
                    fails.append(f"{sid}: unknown model")
                if not args.allow_subset and (params.get("mock") or params.get("duration_cap_s") is not None):
                    fails.append(f"{sid}: mock or partial session")
                if run.get("input_mode") != "sealed":
                    fails.append(f"{sid}: input_mode={run.get('input_mode')!r} (UNSEALED runs are diagnostics)")
                if (run.get("frames") or {}).get("input_mode") != "sealed":
                    fails.append(f"{sid}: frames not from a sealed PTS manifest")
                if not args.allow_subset and run.get("run_purpose") != "formal":
                    fails.append(f"{sid}: run_purpose={run.get('run_purpose')!r} (not a formal run)")
                contracts.add(run["input_contract"]["sha256"] if run.get("input_contract") else None)
                codes.add(run["code_sha256"])
        spm = (params.get("stats") or params).get("speech") or {}
        if rows and spm and not spm.get("server_identity"):
            fails.append(f"{sid}: TTS server identity not recorded")
        for r in rows:
            tr = r.get("timing") or {}
            if tr.get("deltas") is None or tr.get("raw_text") is None:
                fails.append(f"{sid}: row @{r.get('t_decided')} without observed delta trace")
                break
            bad_src = [s_ for s_ in (tr.get("sentences") or []) if isinstance(s_, dict)
                       and s_.get("timing_source") not in (None, DELTA_VERSION)]
            if bad_src:
                fails.append(f"{sid}: row @{r.get('t_decided')} sentence timing not {DELTA_VERSION}")
                break

    if len(contracts) > 1:
        fails.append("mixed input contracts")
    if len(codes) > 1:
        fails.append(f"root: {len(codes)} different code snapshots in one run root")

    print(f"root: {root}")
    print(f"sessions done: {len(sessions)}  total rows: {tot_rows}  rows with audio: {tot_audio}")
    if len(models) > 1:
        fails.append("mixed model weights or configurations")
    if len(systems) != 1:
        fails.append("mixed systems")
    for w in warns:
        print("WARN", w)
    for f in fails:
        print("FAIL", f)

    print("SMOKE ONLY:" if args.allow_subset else "VERDICT:", "FAIL" if fails else "PASS")
    return int(bool(fails))
