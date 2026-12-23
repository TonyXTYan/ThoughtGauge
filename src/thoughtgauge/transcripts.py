"""Read agent transcripts into rows and turns, and build a scoring set.

Row:   {tool, session_id, ts, role: user|assistant, kind, text, sub}
       kind for user rows: typed, approval (a short yes/go-on), pasted, other (artifact comment,
       voice transcript, a superseded edit); assistant rows are visible replies only.
Turn:  {id, surface, session, context, human, reply, kind}
       one run of consecutive user rows (typed or approval) and the visible replies after it.
Scoring set rows add `shuffled_human`, a user turn from another session, as the
wrong-prompt control used by ngram, pmi and ncd.

Readers here are read-only on the logs. Secrets that look like keys, tokens, passwords,
private IPs and email addresses are replaced by [REDACTED ...] before anything is kept.
"""
import collections
import glob
import json
import os
import random
import re
import sys

# ---------------------------------------------------------------- redaction
SECRET = [(re.compile(p, f), n) for p, n, f in [
    (r"sk-[A-Za-z0-9_-]{16,}", "KEY", 0),
    (r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|hf_[A-Za-z0-9]{20,}", "TOKEN", 0),
    (r"AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|xox[abprs]-[\w-]{10,}|ya29\.[\w-]{20,}", "KEY", 0),
    (r"eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{5,}", "JWT", 0),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", "PRIVATE KEY", re.S),
    (r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{16,}", "BEARER", 0),
    (r"(?i)\b(?:password|passwd|passphrase|api[_-]?key|secret|access[_-]?token|auth[_-]?token)\b\s*(?:is|[:=])\s*[\"']?[^\s\"',;]{6,}",
     "CREDENTIAL", 0),
    (r"https?://[^\s/:@]+:[^\s/@]+@", "URL-CREDENTIAL ", 0),
    (r"\b(?:100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])|10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,5}){1,2}\b",
     "PRIVATE-IP", 0),
    (r"\b[\w.+-]+@[\w-]+\.[\w.-]*[A-Za-z]{2,}\b", "EMAIL", 0)]]
REDACTED = collections.Counter()


def redact(t):
    for p, n in SECRET:
        t, k = p.subn(f"[REDACTED {n}]", t)
        if k:
            REDACTED[n] += k
    return t


# ---------------------------------------------------------------- user-turn clean-up
WRAP = re.compile(r"<(system-reminder|artifact-view-context|task-notification|browser_instruction|local-command-caveat|"
                  r"local-command-stdout|session-notification|ide_selection|ide_opened_file)\b[^>]*>.*?</\1>", re.S)
PASTE = re.compile(r"<pasted_content\b[^>]*>(.*?)</pasted_content[^>]*>", re.S)
CMD = re.compile(r"<command-(name|message|args|contents)>.*?</command-\1>", re.S)
APPROVE = re.compile(r"^(yes|yep|ya|ok|okay|sure|continue|go ahead|keep going|commit|push|do it|both|no|status)\b", re.I)


def is_approval(t):
    return len(t.split()) <= 8 and len(t) <= 60 and "\n" not in t and "?" not in t and bool(APPROVE.match(t))


def _text(content):
    if isinstance(content, str):
        return content
    return "\n".join(x.get("text", "") for x in content or [] if isinstance(x, dict) and x.get("type") == "text")


def user_rows(tool, sid, ts, raw, **k):
    """Split one user message into typed / approval / pasted / artifact-comment rows."""
    out = []

    def add(role, kind, text, **kk):
        text = redact(text.strip())
        if text:
            out.append(dict(tool=tool, session_id=sid, ts=ts, role=role, kind=kind, text=text, **kk))

    if raw.startswith("[Artifact comment sent to Claude]"):
        q = re.search(r"=== BEGIN ARTIFACT COMMENT \w+ ===\n(.*?)\n=== END", raw, re.S)
        body = "\n".join(re.sub(r"^> ?", "", l) for l in q.group(1).split("\n")) if q else ""
        add("user", "other", body, sub="artifact_comment")
        return out
    pasted = "\n\n".join(PASTE.findall(raw))
    raw = PASTE.sub("", raw)
    cmd = CMD.search(raw)
    args = re.search(r"<command-args>(.*?)</command-args>", raw, re.S)
    raw = CMD.sub("", WRAP.sub("", raw)).replace("[Request interrupted by user]", "").strip()
    if cmd:
        raw = args.group(1) if args else ""
    if pasted.strip():
        add("user", "pasted", pasted, **k)
    if raw:
        add("user", "approval" if is_approval(raw) else "typed", raw, **k)
    return out


# ---------------------------------------------------------------- readers
def written_text(name, a):
    """New text in one Write/Edit call: whole files, or the lines an edit adds."""
    if name == "Write":
        return a.get("content") or ""
    if name not in ("Edit", "MultiEdit", "NotebookEdit"):
        return ""
    eds = a.get("edits") or [{"old_string": a.get("old_string"), "new_string": a.get("new_string", a.get("new_source"))}]
    out = []
    for e in eds:
        old = collections.Counter((e.get("old_string") or "").splitlines())
        for ln in (e.get("new_string") or "").splitlines():
            if old[ln]:
                old[ln] -= 1
            else:
                out.append(ln)
    return "\n".join(out)


def read_claude_code(paths, include_sidechains=False, files=False):
    """Claude Code session logs (~/.claude/projects/<project>/<session>.jsonl) -> rows.

    Only user messages with origin 'human' (or no origin, older logs) count as the person's;
    tool results, meta messages and subagent (sidechain) traffic are skipped. A '_mark' row
    records a non-human user event (a notification, a hook) that ends the reply before it.
    With files=True, text the model wrote to files (Write/Edit calls) gives assistant rows too, sub 'file'."""
    rows, seen, bad = [], set(), 0
    for f in paths:
        for line in open(f, errors="replace"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            t, u = r.get("type"), r.get("uuid")
            if u is None or u in seen or t not in ("user", "assistant", "attachment"):
                continue
            seen.add(u)
            if r.get("isSidechain") and not include_sidechains:
                continue
            sid, ts = r.get("sessionId") or os.path.basename(f)[:-6], r.get("timestamp", "")
            if t == "user":
                c = r["message"]["content"]
                if isinstance(c, list) and any(isinstance(x, dict) and x.get("type") == "tool_result" for x in c):
                    continue
                o = (r.get("origin") or {}).get("kind") if isinstance(r.get("origin"), dict) else r.get("origin")
                if (o in (None, "human")) and not r.get("isMeta"):
                    rows += user_rows("Claude Code", sid, ts, _text(c))
                elif not r.get("isMeta"):
                    rows.append(dict(_mark=o or "system", session_id=sid, ts=ts, tool="Claude Code"))
            elif t == "attachment" and (r.get("attachment") or {}).get("type") == "queued_command":
                a = r["attachment"]
                o = a.get("origin")
                o = o.get("kind") if isinstance(o, dict) else o
                if o in (None, "human"):
                    p = a.get("prompt")
                    rows += user_rows("Claude Code", sid, ts, p if isinstance(p, str) else _text(p), sub="sent_mid_turn")
            elif t == "assistant" and not r.get("isApiErrorMessage"):
                x = _text(r["message"]["content"])
                if x.strip():
                    rows.append(dict(tool="Claude Code", session_id=sid, ts=ts, role="assistant", kind="other",
                                     text=redact(x.strip()), sub="visible_reply"))
                for b in r["message"]["content"] if files and isinstance(r["message"]["content"], list) else []:
                    if isinstance(b, dict) and b.get("type") == "tool_use":
                        w = written_text(b.get("name"), b.get("input") or {}).strip()
                        if w:
                            rows.append(dict(tool="Claude Code", session_id=sid, ts=ts, role="assistant", kind="other",
                                             text=redact(w), sub="file"))
    if bad:
        print(f"skipped {bad} unreadable lines", file=sys.stderr)
    return rows


def read_codex(paths):
    """Codex CLI session logs (~/.codex/sessions/**/*.jsonl) -> rows (typed turns and visible replies)."""
    rows, seen = [], set()
    for p in paths:
        sid = os.path.basename(p)[:-6]
        for line in open(p, errors="replace"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            y = r.get("payload") or {}
            if r.get("type") != "response_item" or y.get("type") != "message" or y.get("role") not in ("user", "assistant"):
                continue
            x = "\n".join(c.get("text", "") for c in y.get("content") or [])
            ts = r.get("timestamp", "")
            if y["role"] == "user":
                if x.startswith(("# AGENTS.md", "<environment_context>", "<user_instructions>", "<turn_aborted>")):
                    continue
                x = re.sub(r"<(environment_context|image)\b.*?</\1>", "", x, flags=re.S)
                if ("u", sid, x.strip()) in seen:
                    continue
                seen.add(("u", sid, x.strip()))
                rows += user_rows("Codex", sid, ts, x)
            elif x.strip() and ("a", sid, x.strip()) not in seen:
                seen.add(("a", sid, x.strip()))
                rows.append(dict(tool="Codex", session_id=sid, ts=ts, role="assistant", kind="other",
                                 text=redact(x.strip()), sub="visible_reply"))
    return rows


def read_any(paths, files=False):
    cc = [p for p in paths if "/.codex/" not in p]
    cx = [p for p in paths if "/.codex/" in p]
    return read_claude_code(cc, files=files) + read_codex(cx)


# ---------------------------------------------------------------- turns and scoring set
def to_turns(rows, context_chars=6000, min_reply=300, max_reply=12000, pasted_as_context=False):
    """Group rows into turns, per session, with the earlier conversation as context.

    pasted_as_context=True puts pasted material in the context, so a reply that reuses it
    earns the person nothing; by default pasted rows are left out altogether."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["session_id"]].append(r)
    out = []
    for s, rs in by.items():
        rs.sort(key=lambda r: r["ts"])
        hist, i, n = "", 0, 0
        while i < len(rs):
            r = rs[i]
            if "_mark" in r or r["role"] != "user" or r["kind"] not in ("typed", "approval"):
                if "_mark" not in r and r["role"] == "assistant":
                    hist += "\n\nAssistant: " + r["text"]
                elif pasted_as_context and "_mark" not in r and r["kind"] == "pasted":
                    hist += "\n\nPasted: " + r["text"]
                i += 1
                continue
            hum = []
            while i < len(rs) and "_mark" not in rs[i] and rs[i]["role"] == "user" and rs[i]["kind"] in ("typed", "approval"):
                hum.append(rs[i])
                i += 1
            rep = []
            while i < len(rs) and "_mark" not in rs[i] and rs[i]["role"] == "assistant":
                rep.append(rs[i]["text"])
                i += 1
            human, reply = "\n\n".join(h["text"] for h in hum), "\n\n".join(rep)
            if len(reply) >= min_reply:
                out.append(dict(id=f"{r['tool']}|{s}|{n}", surface=r["tool"], session=s,
                                kind="typed" if any(h["kind"] == "typed" for h in hum) else "approval",
                                ts=r["ts"], context=hist[-context_chars:], human=human, reply=reply[:max_reply], reply_chars=len(reply)))
                n += 1
            hist += "\n\nUser: " + human + ("\n\nAssistant: " + reply if reply else "")
    return out


def add_controls(turns, seed=20261213):
    """Give each turn a user turn from a different session as the wrong-prompt control."""
    rng = random.Random(seed)
    for t in turns:
        others = [o for o in turns if o["id"].split("|")[1] != t["id"].split("|")[1]] or [o for o in turns if o is not t]
        t["shuffled_human"] = rng.choice(others)["human"] if others else ""
    return turns


# ---------------------------------------------------------------- final deliverable from file writes
def replay_writes(paths, skip=r"scratchpad|^/tmp/|\\Temp\\"):
    """Replay Write/Edit/MultiEdit tool calls in Claude Code logs; return {path: surviving text}.

    An edit whose old text was never seen (the file existed before the session) keeps only its new text."""
    evs, seen = [], set()
    for f in paths:
        for line in open(f, errors="replace"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("type") != "assistant" or r.get("isSidechain"):
                continue
            for b in r["message"].get("content") or []:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    key = (r["message"].get("id"), b.get("id"))
                    if key not in seen:
                        seen.add(key)
                        evs.append((r.get("timestamp", ""), b))
    evs.sort(key=lambda x: x[0])
    files = collections.OrderedDict()
    for _, b in evs:
        n, a = b.get("name"), b.get("input") or {}
        if n == "Write":
            files[a.get("file_path")] = [a.get("content", "")]
        elif n in ("Edit", "MultiEdit", "NotebookEdit"):
            eds = a.get("edits") or [{"old_string": a.get("old_string", ""), "new_string": a.get("new_string", a.get("new_source", ""))}]
            segs = files.setdefault(a.get("file_path") or a.get("notebook_path"), [])
            for ed in eds:
                old, new = ed.get("old_string", "") or "", ed.get("new_string", "") or ""
                for j, s in enumerate(segs):
                    if old and old in s:
                        segs[j] = s.replace(old, new, 1)
                        break
                else:
                    segs[:] = [s for s in segs if not (s and s in old)]
                    segs.append(new)
    return {p: "\n".join(g) for p, g in files.items() if p and not re.search(skip, p)}


# ---------------------------------------------------------------- CLI
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="thoughtgauge extract",
                                 description="Agent logs -> scoring set (JSONL, one turn per line, with controls).")
    ap.add_argument("logs", nargs="+", help="session .jsonl files or folders (Claude Code or Codex)")
    ap.add_argument("--out", required=True, help="output JSONL")
    ap.add_argument("--rows", help="also write every row (typed, approval, pasted, replies) here")
    ap.add_argument("--context-chars", type=int, default=6000)
    ap.add_argument("--min-reply", type=int, default=300)
    a = ap.parse_args(argv)
    paths = []
    for p in a.logs:
        paths += sorted(glob.glob(os.path.join(p, "**", "*.jsonl"), recursive=True)) if os.path.isdir(p) else [p]
    rows = read_any(paths)
    if a.rows:
        with open(a.rows, "w") as f:
            for r in rows:
                if "_mark" not in r:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    turns = add_controls(to_turns(rows, a.context_chars, a.min_reply))
    with open(a.out, "w") as f:
        for t in turns:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"{len(paths)} logs, {len(rows)} rows, {len(turns)} turns -> {a.out}; redactions {dict(REDACTED)}", file=sys.stderr)


if __name__ == "__main__":
    main()
