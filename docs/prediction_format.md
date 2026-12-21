# Prediction interface

Pass a directory with one UTF-8 JSONL file per test session, named `<session_id>.jsonl` or `<task>_<session_id>.jsonl` using manifest identifiers. Choose one name per session. An empty file means no speech. A missing file omits the session, yielding a subset run. An empty directory, duplicate aliases or unknown IDs fail.

Each row describes one played utterance. Times are finite real seconds from the start of the recording. The following example is fictional.

```json
{"t":3.42,"t_end":4.21,"text":"Turn the handle."}
```

- `t` is the first audible sample. `t_end` is playback end, strictly after onset. Provide it for all metrics including Speech Overlap Ratio. It may be omitted when that metric is disabled.
- Use a single ordered, non-overlapping playback channel. Pending speech can drain after the feed ends. Include only the words actually heard. Exclude silent decisions, discarded generations and unheard suffixes.
- `text` must be nonempty after trimming. Optional `kind` and `src_kind` never create additional channels.

## Teacher-forced systems

Supply all four additional fields on **every** utterance for `--teacher-forced`. Before any instructor line has entered the actual input use explicit nulls.

```json
{"t":3.42,"t_end":4.21,"text":"Turn the handle.","history_cutoff_t":2.5,"t_decided":2.9,"gt_last_uid":null,"gt_last_release_t":null}
```

`history_cutoff_t` is the input cutoff, `t_decided` is the decision time. Require cutoff ≤ decision ≤ audible onset. `gt_last_uid` identifies the last instructor utterance in the supplied transcript prefix. When non-null it must be an integer UID in the session release table and `gt_last_release_t` must equal its release time strictly before the cutoff. Queueing, discrete frames and reconstruction may delay history. Record the prefix actually delivered, even when a longer prefix was available. Never substitute the theoretical latest UID. A missing UID is different from null. Both matching procedures use the recorded prefix to exclude already seen references. The cutoff alone cannot establish which references were seen.

For example, if instructor UID 17 was released at 2.2 s and the model received that prefix before the cutoff, report the actual release time.

```json
{"t":3.42,"t_end":4.21,"text":"Turn the handle.","history_cutoff_t":2.5,"t_decided":2.9,"gt_last_uid":17,"gt_last_release_t":2.2}
```

Use `fluid eval build-events --dataset wtag` and inspect `release_tables/<session_id>.json` under the generated event directory. Validation checks internal consistency. Proving what a third-party model received requires its exposure logs. For ordinary systems omit the history fields and the flag. These scores cannot enter the teacher-forced paper reports.
