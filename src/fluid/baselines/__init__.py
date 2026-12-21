"""The four baselines of the paper and what they share.

    common/            configuration, bench access, the shared prompt pieces, decoding, output
                       normalisation, the ASR input, the speech transport, run provenance, the
                       run verifier and the prediction exporter
    proassist/         ProAssist 8B                         fluid baseline proassist
    videollm_online/   VideoLLM-online 8B v1+               fluid baseline videollm-online
    joyai/             JoyAI-VL-Interaction reconstruction  fluid baseline joyai
    gemini_live/       Gemini Live (native audio)           fluid baseline gemini-live

Every driver consumes the same prepared inputs, is timed on the measured real-time clock, records
its identity (`common.run_provenance`) and writes one directory per session that
`fluid baseline verify` checks and `fluid baseline export` turns into predictions.
"""
