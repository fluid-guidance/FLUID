"""GT history for the Gemini Live backend (pure, no network).

The human instructor's utterances under the shared deadline release law
(`fluid.evaluation.protocol.history_release`: release_t = max(t1, D); a decision at t
sees a row iff release_t < t, STRICT) — the same table every baseline gets.

  rebuild     strict teacher-forced without any cache: every time a row is
              released the current session is DISCARDED and a FRESH session is
              opened whose initial history (`HistoryConfig.initial_history_in_
              client_content`, the documented no-model-call seeding path) is
              rebuilt from the record — the real user audio / frames as inline
              parts of user turns and every released instructor row as a
              `model` text turn, in the real order — after which the realtime
              feed continues from the cut (`history.method = context_reset`,
              `self_outputs_retained = false`). Nothing the model said in an
              earlier segment is ever in a later segment's history. The
              planner here (`plan_restore` / `build_seed`) is what that mode
              runs while the media clock is paused at the cut:
                * inline part = media up to the quiet-point boundary t_q (the
                  last user activity that no decision of the discarded segment
                  handled yet is NOT inlined: its span since the preceding quiet
                  instant is re-streamed as realtime input so the server's own
                  activity detection rebuilds the current turn natively);
                * instructor rows at their SPOKEN position (t1: the user heard
                  the line then; `--seed-gt-placement release` puts them at
                  release_t instead) — released rows only (release_t < t_cut);
                * a token budget (`--seed-max-tokens`, default = the vendor
                  compression trigger) bounds the media part from below: the
                  oldest media is left out first, instructor text is never
                  dropped (a history fact, not a window) unless asked.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


from fluid.evaluation.protocol import history_release as GR  # noqa: E402

from fluid.baselines.gemini_live.media import MediaItem, _maybe_downscale  # noqa: E402

AUDIO_TOK_PER_S = 32          # token-count assumptions of the seed budget (inline audio is billed
FRAME_TOKENS = {None: 271, "low": 64, "medium": 271, "high": 1032, 384: 271, 768: 520}   # 384-px inline: 271 measured
                              # per second incl. silence); usage.jsonl of a run gives the truth
SEED_MSG_BYTES_DEFAULT = 3_000_000   # payload cap per client_content message
_SEED_FRAME_CACHE: dict[tuple[int, int], bytes] = {}


@dataclass
class GtRow:
    k: int
    uid: int
    idx: int | None
    t0: float
    t1: float
    release_t: float
    text: str

    def as_row(self) -> dict:
        return {"k": self.k, "uid": self.uid, "idx": self.idx, "t0": self.t0, "t1": self.t1,
                "release_t": self.release_t}


class GtRelease:
    """The human instructor's utterances under the deadline release law
    (one table per session, `gt_release.build_release_table`). A row is in the
    history of a decision at t iff release_t < t (strict)."""

    def __init__(self, session: dict):
        """`session` = the bench session dict (fluid.data.loader)."""
        self.session = session
        self.table = GR.build_release_table(session)
        bad = GR.check_table(self.table)
        if bad:
            raise ValueError("release table invariants violated: " + "; ".join(bad[:3]))
        self.rows: list[GtRow] = [GtRow(k=r["k"], uid=int(r["uid"]), idx=r.get("idx"), t0=float(r["t0"]),
                                        t1=float(r["t1"]), release_t=float(r["release_t"]), text=r["text"])
                                  for r in self.table["rows"]]
        self.cursor = 0                       # next row not yet handed to the session

    @property
    def sha256(self) -> str:
        return self.table["sha256"]

    def released(self, t: float) -> list[GtRow]:
        """Rows in the history of a decision at t: release_t < t (strict)."""
        return [r for r in self.rows if r.release_t < t]

    def pop_due(self, now: float) -> list[GtRow]:
        """Rows released by `now` (release_t < now, strict) not yet handed out, in order."""
        out = []
        while self.cursor < len(self.rows) and self.rows[self.cursor].release_t < now:
            out.append(self.rows[self.cursor])
            self.cursor += 1
        return out

    def advance_to(self, t: float) -> int:
        """After a rebuild at cut t every row with release_t < t is in the seeded history."""
        before = self.cursor
        while self.cursor < len(self.rows) and self.rows[self.cursor].release_t < t:
            self.cursor += 1
        return self.cursor - before

    def remaining(self) -> int:
        return len(self.rows) - self.cursor

    def meta(self) -> dict:
        return {**GR.history_meta(self.table), "n_instructor": len(self.rows)}

    def write(self, out_dir: str | Path) -> str:
        return GR.write_table(self.table, str(out_dir))


# ---------------------------------------------------------------- seed frames
def seed_frame_bytes(it: MediaItem, max_edge: int | None) -> bytes:
    """Frame bytes of an INLINE seed part. Realtime video frames are down-sampled by
    the server (measured ≈ 162 tokens / 768-px frame) while an inline
    `image/jpeg` part is tiled at full resolution (≈ 520 tokens / 768-px frame), so
    seed frames are re-encoded to `max_edge` (default 384 = one tile, 258 tokens)."""
    if not max_edge:
        return it.payload
    key = (it.idx, max_edge)
    if key not in _SEED_FRAME_CACHE:
        if len(_SEED_FRAME_CACHE) > 4000:
            _SEED_FRAME_CACHE.clear()
        _SEED_FRAME_CACHE[key] = _maybe_downscale(it.payload, max_edge)
    return _SEED_FRAME_CACHE[key]


def frame_tokens(max_edge: int | None, res: str | None) -> int:
    if res and res != "unset":
        return FRAME_TOKENS.get(res, 258)
    return FRAME_TOKENS.get(max_edge or 768, 258)


# ---------------------------------------------------------------- quiet point
def quiet_point(levels: list[tuple[float, float]], floor_dbfs: float, t_floor: float,
                t_cut: float, hang_s: float, busy_marks: list[float] | None = None,
                busy_recent_s: float = 1.0) -> float | None:
    """Latest chunk end t1 in [t_floor, t_cut] at which the user is quiet:
    every chunk ending within (t1 - hang_s, t1] is at or below the floor and
    no busy mark (input transcription / API interruption) fell in (t1 - busy_recent_s, t1]."""
    lv = sorted((t1, x) for t1, x in levels if t1 <= t_cut + 1e-9)
    marks = sorted(busy_marks or [])
    for i in range(len(lv) - 1, -1, -1):
        t1 = lv[i][0]
        if t1 < t_floor - 1e-9:
            break
        loud = any(t1 - hang_s < tj <= t1 + 1e-9 and x > floor_dbfs for tj, x in lv[:i + 1])
        if loud:
            continue
        if any(t1 - busy_recent_s < m <= t1 + 1e-9 for m in marks):
            continue
        return t1
    return None


def first_activity(levels: list[tuple[float, float]], floor_dbfs: float, t_floor: float,
                   t_cut: float, busy_marks: list[float] | None = None) -> float | None:
    """Earliest chunk end (or busy mark) in [t_floor, t_cut] with the user active."""
    best = None
    for t1, x in levels:
        if t_floor - 1e-9 <= t1 <= t_cut + 1e-9 and x > floor_dbfs:
            best = t1 if best is None else min(best, t1)
    for m in (busy_marks or []):
        if t_floor - 1e-9 <= m <= t_cut + 1e-9:
            best = m if best is None else min(best, m)
    return best


def settle_seconds(base_s: float, per_mb: float, nbytes: int, max_s: float) -> float:
    return round(min(max_s, base_s + per_mb * nbytes / 1e6), 3)


# ---------------------------------------------------------------- seed plan
@dataclass
class SeedTurn:
    role: str                       # "user" | "model"
    parts: list = field(default_factory=list)   # [{"kind": "audio"|"frame"|"text", ...}]
    t_first: float = 0.0
    t_last: float = 0.0
    nbytes: int = 0

    def add(self, part: dict) -> None:
        self.parts.append(part)
        self.nbytes += len(part.get("data", b"")) + len(part.get("text", ""))
        t = part.get("t", 0.0)
        if not self.parts[:-1]:
            self.t_first = t
        self.t_last = max(self.t_last, t)


@dataclass
class SeedPlan:
    t_hi: float                     # upper bound of the inline media part (t_inl)
    messages: list                  # list[list[SeedTurn]]
    stats: dict
    gt_rows: list = field(default_factory=list)   # GtRow s carried by the seed (in the history)

    def to_sdk_messages(self, types, frame_res: str | None = None) -> list[list]:
        """google-genai `types.Content` lists, one per client_content message."""
        out = []
        res = None
        if frame_res and frame_res != "unset":
            res = types.PartMediaResolution(level=f"MEDIA_RESOLUTION_{frame_res.upper()}")
        for msg in self.messages:
            contents = []
            for turn in msg:
                parts = []
                for p in turn.parts:
                    if p["kind"] == "text":
                        parts.append(types.Part(text=p["text"]))
                    elif p["kind"] == "audio":
                        parts.append(types.Part(inline_data=types.Blob(data=p["data"], mime_type=p["mime"])))
                    else:
                        part = types.Part(inline_data=types.Blob(data=p["data"], mime_type="image/jpeg"))
                        if res is not None:
                            part.media_resolution = res
                        parts.append(part)
                contents.append(types.Content(role=turn.role, parts=parts))
            out.append(contents)
        return out

    def manifest(self) -> list[dict]:
        """Payload-free description of every seeded turn (reseeds.jsonl)."""
        rows = []
        for mi, msg in enumerate(self.messages):
            for ti, turn in enumerate(msg):
                rows.append({
                    "msg": mi, "turn": ti, "role": turn.role,
                    "t_first": round(turn.t_first, 3), "t_last": round(turn.t_last, 3),
                    "n_audio_parts": sum(1 for p in turn.parts if p["kind"] == "audio"),
                    "audio_s": round(sum(p.get("dur_s", 0.0) for p in turn.parts if p["kind"] == "audio"), 3),
                    "n_frames": sum(1 for p in turn.parts if p["kind"] == "frame"),
                    "texts": [p["text"] for p in turn.parts if p["kind"] == "text"],
                    "gt_uids": [p["uid"] for p in turn.parts if p.get("uid") is not None],
                    "bytes": turn.nbytes})
        return rows


def _frame_keep(n_frame: int, t: float, t_hi: float, seed_fps: float, full_fps_s: float) -> bool:
    """Which inline frames survive the thinning: every fed frame within `full_fps_s`
    of the cut, every k-th older one (k = round(1 / seed_fps))."""
    if not seed_fps or seed_fps >= 1.0 or t > t_hi - full_fps_s + 1e-9:
        return True
    every = max(1, int(round(1.0 / seed_fps)))
    return (n_frame - 1) % every == 0


def build_seed(schedule_sent: list[MediaItem], gt_released: list[GtRow], t_hi: float, *,
               audio_rate: int = 16000, t_lo: float | None = None, keep_old_text: bool = True,
               msg_bytes: int = SEED_MSG_BYTES_DEFAULT, gt_placement: str = "spoken",
               seed_fps: float = 1.0, seed_frame_max_edge: int | None = 384,
               frame_tok: int = 258, full_fps_s: float = 0.0) -> SeedPlan:
    """Reconstruct the inline history for the interval (t_lo, t_hi].

    Ordering: media items by send time; an instructor row at its placement time
    (`spoken` = t1, the instant the user heard it; `release` = release_t) after
    the audio chunk ending at that instant. Consecutive parts of the same role
    merge into one turn (user: audio blobs flushed at every frame so the parts
    stay in time order; model: the row texts). Every row with release_t < t_cut
    is in the history: a row whose placement time lies beyond t_hi (a row spoken
    inside the realtime tail, or released after it) is appended after the inline
    media — the seed then ends with model content, which the documented history
    path allows. `t_lo` (exclusive) bounds the MEDIA part from below (token
    budget); rows older than t_lo are kept as text unless keep_old_text is False.
    `seed_fps` < the feed rate thins the inline frames (every k-th 1-Hz frame).
    """
    events: list[tuple[float, int, str, object]] = []
    n_media_skipped = n_frames_thinned = 0
    n_frame = 0
    for it in schedule_sent:
        if it.t > t_hi + 1e-9:
            continue
        if it.kind == "frame":
            n_frame += 1
        if t_lo is not None and it.t <= t_lo + 1e-9:
            n_media_skipped += 1
            continue
        if it.kind == "frame" and not _frame_keep(n_frame, it.t, t_hi, seed_fps, full_fps_s):
            n_frames_thinned += 1
            continue
        events.append((it.t, 0 if it.kind == "audio" else 1, it.kind, it))
    n_gt_dropped = n_gt_old_kept = n_gt_after = 0
    for u in gt_released:
        t_place = u.t1 if gt_placement == "spoken" else u.release_t
        if t_lo is not None and t_place <= t_lo + 1e-9:
            if not keep_old_text:
                n_gt_dropped += 1
                continue
            n_gt_old_kept += 1
        if t_place > t_hi + 1e-9:
            n_gt_after += 1
            events.append((t_hi, 4, "gt", u))          # after every inline media item
        else:
            events.append((t_place, 2, "gt", u))
    events.sort(key=lambda e: (e[0], e[1]))

    turns: list[SeedTurn] = []
    cur: SeedTurn | None = None
    abuf = bytearray()
    a_t0 = a_t1 = None
    gt_rows: list[GtRow] = []

    def flush_audio():
        nonlocal abuf, a_t0, a_t1, cur
        if abuf:
            assert cur is not None and cur.role == "user"
            cur.add({"kind": "audio", "data": bytes(abuf), "mime": f"audio/pcm;rate={audio_rate}",
                     "t": a_t1, "t0": a_t0, "t1": a_t1, "dur_s": len(abuf) / (2 * audio_rate)})
            abuf = bytearray()
            a_t0 = a_t1 = None

    def ensure(role: str):
        nonlocal cur
        if cur is None or cur.role != role:
            flush_audio()
            cur = SeedTurn(role=role)
            turns.append(cur)

    for t, _, kind, obj in events:
        if kind == "audio":
            ensure("user")
            it: MediaItem = obj
            if not abuf:
                a_t0 = it.t0
            abuf += it.payload
            a_t1 = it.t1
        elif kind == "frame":
            ensure("user")
            flush_audio()
            it = obj
            cur.add({"kind": "frame", "data": seed_frame_bytes(it, seed_frame_max_edge), "t": it.t, "idx": it.idx})
        else:
            u: GtRow = obj
            ensure("model")
            cur.add({"kind": "text", "text": u.text, "t": t, "uid": u.uid, "k": u.k})
            gt_rows.append(u)
    flush_audio()
    turns = [tn for tn in turns if tn.parts]

    # pack turns into messages under the byte cap; an oversized user turn is split
    # into consecutive user turns
    messages: list[list[SeedTurn]] = []
    cur_msg: list[SeedTurn] = []
    cur_bytes = 0
    n_split = 0
    for tn in turns:
        pieces = [tn]
        if tn.nbytes > msg_bytes and tn.role == "user":
            pieces, piece = [], SeedTurn(role="user")
            for p in tn.parts:
                if p["kind"] == "audio" and len(p["data"]) > msg_bytes:
                    # one audio blob longer than the cap: split it by time
                    step = (msg_bytes // (2 * audio_rate)) * 2 * audio_rate
                    for off in range(0, len(p["data"]), step):
                        chunk = p["data"][off:off + step]
                        if piece.parts:
                            pieces.append(piece)
                            piece = SeedTurn(role="user")
                        t0 = p["t0"] + off / (2 * audio_rate)
                        t1 = t0 + len(chunk) / (2 * audio_rate)
                        piece.add({"kind": "audio", "data": chunk, "mime": p["mime"], "t": t1, "t0": t0, "t1": t1,
                                   "dur_s": len(chunk) / (2 * audio_rate)})
                    continue
                if piece.parts and piece.nbytes + len(p.get("data", b"")) > msg_bytes:
                    pieces.append(piece)
                    piece = SeedTurn(role="user")
                piece.add(p)
            if piece.parts:
                pieces.append(piece)
            n_split += len(pieces) - 1
        for pc in pieces:
            if cur_msg and cur_bytes + pc.nbytes > msg_bytes:
                messages.append(cur_msg)
                cur_msg, cur_bytes = [], 0
            cur_msg.append(pc)
            cur_bytes += pc.nbytes
    if cur_msg:
        messages.append(cur_msg)

    audio_s = sum(p.get("dur_s", 0.0) for tn in turns for p in tn.parts if p["kind"] == "audio")
    n_frames = sum(1 for tn in turns for p in tn.parts if p["kind"] == "frame")
    text_chars = sum(len(p["text"]) for tn in turns for p in tn.parts if p["kind"] == "text")
    stats = {"t_hi": round(t_hi, 3), "t_lo": round(t_lo, 3) if t_lo is not None else None,
             "gt_placement": gt_placement, "seed_fps": seed_fps, "full_fps_s": full_fps_s,
             "seed_frame_max_edge": seed_frame_max_edge,
             "n_messages": len(messages), "n_turns": len(turns), "n_turns_split": n_split,
             "audio_s": round(audio_s, 3), "n_frames": n_frames, "n_frames_thinned": n_frames_thinned,
             "n_media_skipped": n_media_skipped, "n_gt_text": len(gt_rows), "n_gt_after": n_gt_after,
             "n_gt_text_dropped": n_gt_dropped, "n_gt_old_kept": n_gt_old_kept,
             "bytes": sum(tn.nbytes for tn in turns),
             "est_tokens": int(audio_s * AUDIO_TOK_PER_S + n_frames * frame_tok + text_chars / 4),
             "ends_with": turns[-1].role if turns else None}
    return SeedPlan(t_hi=t_hi, messages=messages, stats=stats, gt_rows=gt_rows)


def media_window_for_budget(schedule_sent: list[MediaItem], t_hi: float, max_tokens: int, *,
                            seed_fps: float, frame_tok: int, text_tokens: int,
                            full_fps_s: float = 0.0) -> float | None:
    """Lower bound t_lo (exclusive) of the media part so that its token estimate
    (audio 32 tok/s + frames) plus the instructor text stays under `max_tokens`:
    the oldest media is left out first. None = everything fits."""
    if max_tokens <= 0:
        return None
    items = [it for it in schedule_sent if it.t <= t_hi + 1e-9]
    cost = []
    n_frame = 0
    for it in items:
        if it.kind == "audio":
            cost.append((it.t, (it.t1 - it.t0) * AUDIO_TOK_PER_S))
        else:
            n_frame += 1
            cost.append((it.t, float(frame_tok) if _frame_keep(n_frame, it.t, t_hi, seed_fps, full_fps_s) else 0.0))
    budget = max_tokens - text_tokens
    total = 0.0
    t_lo = None
    for t, c in reversed(cost):
        if total + c > budget:
            t_lo = t
            break
        total += c
    return t_lo


# ---------------------------------------------------------------- restore plan
@dataclass
class RestorePlan:
    """Everything one rebuild needs, computed while the clock is paused at t_cut."""
    reason: str
    t_cut: float
    t_lo: float | None
    t_q: float                      # quiet-point boundary (user activity handled up to here)
    t_inl: float                    # inline / realtime boundary (<= t_q)
    seed: SeedPlan
    tail: list                      # MediaItem s with t_inl < t <= t_cut, in send order
    tail_reason: str | None = None  # why the tail was skipped / limited
    cut_uids: list = field(default_factory=list)   # rows whose release triggered this cut
    quiet_floor: float = 0.0

    def stats(self) -> dict:
        tail_audio = sum(1 for it in self.tail if it.kind == "audio")
        return {"reason": self.reason, "t_cut": round(self.t_cut, 3),
                "t_lo": round(self.t_lo, 3) if self.t_lo is not None else None,
                "t_q": round(self.t_q, 3), "t_inl": round(self.t_inl, 3),
                "tail_s": round(self.t_cut - self.t_inl, 3), "tail_audio_chunks": tail_audio,
                "tail_frames": len(self.tail) - tail_audio, "tail_reason": self.tail_reason,
                "cut_uids": list(self.cut_uids), "quiet_floor": round(self.quiet_floor, 3),
                "seed": self.seed.stats}


def plan_restore(*, reason: str, schedule_sent: list[MediaItem], gt: GtRelease, t_cut: float,
                 cut_rows: list[GtRow], levels: list[tuple[float, float]], floor_dbfs: float,
                 hang_s: float, busy_marks: list[float], handled_until: float | None,
                 tail_on: bool, tail_max_s: float, max_tokens: int, text_tokens: int,
                 keep_old_text: bool, msg_bytes: int, audio_rate: int, gt_placement: str,
                 seed_fps: float, seed_frame_max_edge: int | None, frame_tok: int,
                 end_with_cut_rows: bool = True, full_fps_s: float = 0.0) -> RestorePlan:
    """Decide the rebuild (pure; the clock is paused at t_cut).

    The realtime tail = the user activity AFTER the discarded segment's last
    decision (`handled_until`: the first server event of its last response or its
    last empty turn_complete) — activity no decision has covered yet — starting at
    the last quiet instant before it; everything earlier is inline. With
    `end_with_cut_rows` the inline media also stops before the earliest row whose
    release triggered this cut, so those rows close the seed as model content
    (the media after them, at most the deferral of the cut, joins the tail).
    """
    floor = handled_until if handled_until is not None else 0.0
    t_q, tail_reason = t_cut, None
    if tail_on:
        t_first = first_activity(levels, floor_dbfs, floor, t_cut, busy_marks)
        if t_first is None:
            tail_reason = "no_unhandled_activity"
        else:
            # the tail starts at the last quiet instant BEFORE the first activity no decision
            # covered (taking the last activity instead can inline a question asked 2 s
            # before the cut); none -> from the floor itself
            q = quiet_point(levels, floor_dbfs, floor, t_first - 1e-6, hang_s, busy_marks)
            if q is None:
                q = max(0.0, floor)
                tail_reason = "from_last_decision"
            if t_cut - q > tail_max_s:
                # too long to replay: keep the last tail_max_s from a quiet instant (disclosed)
                q2 = quiet_point(levels, floor_dbfs, t_cut - tail_max_s, t_cut, hang_s, busy_marks)
                q = q2 if q2 is not None else t_cut - tail_max_s
                tail_reason = f"tail_truncated_to_{tail_max_s}s"
            t_q = q
    else:
        tail_reason = "tail_replay_off"
    t_inl = t_q
    if end_with_cut_rows and cut_rows and tail_on:
        t_first = min(r.t1 if gt_placement == "spoken" else r.release_t for r in cut_rows)
        if t_cut - t_first <= tail_max_s:
            t_inl = min(t_inl, t_first)
    released = gt.released(t_cut)
    t_lo = media_window_for_budget(schedule_sent, t_inl, max_tokens, seed_fps=seed_fps,
                                   frame_tok=frame_tok, text_tokens=text_tokens, full_fps_s=full_fps_s)
    seed = build_seed(schedule_sent, released, t_inl, audio_rate=audio_rate, t_lo=t_lo,
                      keep_old_text=keep_old_text, msg_bytes=msg_bytes, gt_placement=gt_placement,
                      seed_fps=seed_fps, seed_frame_max_edge=seed_frame_max_edge, frame_tok=frame_tok,
                      full_fps_s=full_fps_s)
    tail = [it for it in schedule_sent if t_inl + 1e-9 < it.t <= t_cut + 1e-9]
    return RestorePlan(reason=reason, t_cut=t_cut, t_lo=t_lo, t_q=t_q, t_inl=t_inl, seed=seed, tail=tail,
                       tail_reason=tail_reason, cut_uids=[r.uid for r in cut_rows], quiet_floor=floor)
