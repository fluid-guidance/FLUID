"""ProAssist's greedy generation loop with per-token timing.

`proassist_greedy_generate` is ProAssist's own loop
(mmassist/model/modeling_proact.py::fast_greedy_generate, float-threshold path; Apache-2.0)
re-implemented so that every generated token gets a wall-clock stamp for the measured real-time
clock: the gate step is the decision, each sentence-completing token is its text-ready time.
The generation is the official one token for token: greedy to <|eot_id|>, `max_length` 100; the
KV cache keeps exactly the emitted tokens. The snapshot decodes used as timing evidence are
instrumentation and are measured separately (`decode_overhead_ms`), never counted as GPU time.
"""
from __future__ import annotations


def proassist_greedy_generate(model, inputs_embeds, past_key_values, max_length: int,
                              not_talk_threshold: float, tokenizer,
                              drop_generated_kv_cache: bool = False):
    import torch
    with torch.no_grad():        # the vendor loop runs under no_grad too (else the graph accumulates -> OOM)
        return _proassist_greedy_generate_impl(model, inputs_embeds, past_key_values, max_length,
                                               not_talk_threshold, tokenizer, drop_generated_kv_cache)


def _proassist_greedy_generate_impl(model, inputs_embeds, past_key_values, max_length,
                                    not_talk_threshold, tokenizer, drop_generated_kv_cache):
    import torch
    if (not hasattr(model, "inplace_output_ids")
            or model.inplace_output_ids.shape[1] < max_length):
        model.inplace_output_ids = torch.full((1, max_length), -100, dtype=torch.long,
                                              device=model.device)
    past_to_return = past_key_values
    not_talk_id = model.config.w2t_target_id
    n = 0
    # measured-rt/1 timing: wall-clock of the gate step (first forward = the speak
    # decision) and of every generated token, relative to this call's start
    import time as _time
    _t0 = _time.perf_counter()
    from fluid.evaluation.protocol.stream_timing import record_snapshot
    first_step_ms, tokens_ms, deltas = None, [], []
    # the per-token snapshot decode (observed-deltas/1 evidence) is
    # instrumentation, not model work: its wall time is measured and EXCLUDED
    # from every token / total time (reported as decode_overhead_ms).
    _overhead_ms = 0.0
    for i in range(max_length):
        outputs = model.forward(inputs_embeds=inputs_embeds, past_key_values=past_key_values,
                                use_cache=True, return_dict=True)
        past_key_values = outputs.past_key_values
        if i == 0:
            past_to_return = past_key_values
            not_talk_prob = outputs.w2t_probs[0, -1]
            if not_talk_threshold > 0:
                v = 1e4 if not_talk_prob > not_talk_threshold else -1e4
                outputs.logits[:, -1, not_talk_id] = v
            model.last_not_talk_prob = not_talk_prob
        new_token_id = outputs.logits[:, -1:].argmax(dim=-1)
        model.inplace_output_ids[:, i] = new_token_id
        n = i + 1
        _is_stop = bool(new_token_id == model.config.eos_token_id) or (i == 0 and bool(new_token_id == not_talk_id))
        # the comparison above synced the device: the token exists NOW
        _ms = (_time.perf_counter() - _t0) * 1000.0 - _overhead_ms
        if first_step_ms is None:
            first_step_ms = _ms
        if not _is_stop:
            tokens_ms.append(round(_ms, 1))
            _d0 = _time.perf_counter()
            decoded = tokenizer.decode(model.inplace_output_ids[0, :n], skip_special_tokens=True,
                                       clean_up_tokenization_spaces=True)
            record_snapshot(deltas, decoded, tokens_ms[-1])
            _overhead_ms += (_time.perf_counter() - _d0) * 1000.0
        if _is_stop:
            break
        inputs_embeds = model.get_input_embeddings()(new_token_id)
    model._last_gen_timing = {"first_step_ms": round(first_step_ms or 0.0, 1), "tokens_ms": tokens_ms,
                              "deltas": deltas, "raw_text": deltas[-1]["text"] if deltas else "",
                              "decode_overhead_ms": round(_overhead_ms, 1),
                              "total_ms": round((_time.perf_counter() - _t0) * 1000.0 - _overhead_ms, 1),
                              "n_tokens": len(tokens_ms)}
    if not drop_generated_kv_cache:
        past_to_return = past_key_values
    return model.inplace_output_ids[:, :n], past_to_return
