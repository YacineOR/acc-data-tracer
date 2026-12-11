#!/usr/bin/env python3
# Yacine Ould Rouis - BSC
#
# Clean reconstruction — conservative baseline.
#
# Key invariants:
#   - rank is a hard constraint: events of different ranks never correspond.
#   - Every create from an acc enter data directive produces a track, even if
#     no matching alloc exists and no reuse candidate can be found.  In that
#     case the track is emitted with addr=None and inferred_confidence="low".
#   - Explicit create<->alloc matching is primary and is never weakened.
#   - Reuse is inferred in two stages: strict-local first, global fallback
#     second (with confidence downgrade).
#   - No session-based logic, no duplicate main(), no mixed old/new paths.

import sys
import re
import json
from collections import defaultdict

# ── timestamp / rank / event regexes ─────────────────────────────────────────
# Accept:  [11:45:20.123] …   [11:45:20] …   [123.456] …
TIME_RE  = re.compile(
    r'^\[(?:(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,3}))?|(\d+(?:\.\d+)?))\]'
)
RANK_RE  = re.compile(r'^\[rank=(\d+|[^\]]+)\]\s*')
EVENT_RE = re.compile(r'^(create|alloc|upload|download|delete|attach)\s+CUDA data\s+(.*)$')
KV_RE    = re.compile(r'(\w+)=([^\s]+)')
SD_RE    = re.compile(r'\$sd\d+')
CLAUSE_RE = re.compile(
    r'\b('
    r'copyin|create|copyout|copy|present|deviceptr|attach|no_create|'
    r'present_or_copyin|present_or_create|present_or_copy|present_or_copyout'
    r')\s*\(',
    re.IGNORECASE,
)

source_cache    = {}
directive_cache = {}


# ─────────────────────────────────────────────────────────────────────────────
# Parsing helpers
# ─────────────────────────────────────────────────────────────────────────────

def parse_time_prefix(line):
    m = TIME_RE.match(line)
    if not m:
        return None, line
    if m.group(1) is not None:
        hh   = int(m.group(1))
        mm   = int(m.group(2))
        ss   = int(m.group(3))
        frac = m.group(4) or "0"
        t    = hh * 3600 + mm * 60 + ss + float("0." + frac)
    else:
        t = float(m.group(5))
    return t, line[m.end():]


def parse_rank_prefix(line):
    m = RANK_RE.match(line)
    if not m:
        return None, line
    rank_txt = m.group(1)
    try:
        rank = int(rank_txt)
    except Exception:
        rank = rank_txt
    return rank, line[m.end():]


def parse_kv(text):
    out = {}
    for k, v in KV_RE.findall(text):
        out[k] = v
    return out


def short_file(path):
    parts = path.split("/")
    return "/".join(parts[-2:]) if len(parts) >= 2 else path


def site_label(file_, line, fn):
    return f"{short_file(file_)}:{line} ({fn})"


def site_key_of(rank, file_, line, fn):
    return f"{rank}|{file_}|{line}|{fn}"


def burst_key_of(ev):
    return (ev["rank"], ev["file"], ev["line"], ev["function"])


def is_metadata_name(name):
    if not name:
        return True
    return (
        name == "descriptor"
        or name == ".attach."
        or SD_RE.search(name) is not None
        or name.startswith("_")
    )


def split_hierarchy(name):
    if not name or name.startswith("site:"):
        return [name]
    clean = re.sub(r'\(.*$', '', name)
    parts = clean.split("%")
    out = []
    for i in range(1, len(parts) + 1):
        out.append("%".join(parts[:i]).strip())
    return out


def load_source_lines(path):
    if path in source_cache:
        return source_cache[path]
    try:
        with open(path, "r", errors="ignore") as f:
            lines = f.readlines()
    except Exception:
        lines = None
    source_cache[path] = lines
    return lines


def split_variables(var_string):
    variables = []
    cur   = []
    depth = 0
    for ch in var_string:
        if ch == ',' and depth == 0:
            s = ''.join(cur).strip()
            if s:
                variables.append(s)
            cur = []
            continue
        cur.append(ch)
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth = max(0, depth - 1)
    s = ''.join(cur).strip()
    if s:
        variables.append(s)
    return variables


def _normalize_acc_line_piece(s):
    s = s.rstrip("\n").strip()
    s = re.sub(r'^\s*!\$acc\b', '', s, flags=re.IGNORECASE).strip()
    if s.startswith("&"):
        s = s[1:].lstrip()
    if s.endswith("&"):
        s = s[:-1].rstrip()
    return s


def _is_acc_line(s):
    return re.match(r'^\s*!\$acc\b', s, flags=re.IGNORECASE) is not None


def _extract_acc_directive_block(lines, start_idx):
    pieces = []
    i = start_idx
    n = len(lines)
    while i < n:
        raw     = lines[i].rstrip("\n")
        stripped = raw.strip()
        if i == start_idx:
            if not _is_acc_line(stripped):
                break
        else:
            if not _is_acc_line(stripped):
                break
        pieces.append(_normalize_acc_line_piece(raw))
        current_has_cont = stripped.rstrip().endswith("&")
        next_is_acc      = i + 1 < n and _is_acc_line(lines[i + 1])
        if current_has_cont and next_is_acc:
            i += 1
            continue
        text_so_far   = " ".join(pieces)
        paren_balance = 0
        for ch in text_so_far:
            if ch == '(':
                paren_balance += 1
            elif ch == ')':
                paren_balance -= 1
        if paren_balance > 0 and next_is_acc:
            i += 1
            continue
        break
    directive = " ".join(p for p in pieces if p)
    directive = re.sub(r'\s+', ' ', directive).strip()
    return directive, i


def extract_variables_from_directive(directive):
    out = []
    pos = 0
    while True:
        m = CLAUSE_RE.search(directive, pos)
        if not m:
            break
        i     = m.end()
        depth = 1
        j     = i
        while j < len(directive) and depth > 0:
            if directive[j] == '(':
                depth += 1
            elif directive[j] == ')':
                depth -= 1
            j += 1
        if depth == 0:
            clause_content = directive[i:j - 1]
            out.extend(split_variables(clause_content))
        pos = j
    dedup = []
    seen  = set()
    for x in out:
        k = re.sub(r'\s+', ' ', x).strip()
        if k and k not in seen:
            dedup.append(k)
            seen.add(k)
    return dedup


def read_acc_directive_near(file_path, line_num, back=12, forward=20):
    key = (file_path, line_num)
    if key in directive_cache:
        return directive_cache[key]
    lines = load_source_lines(file_path)
    if not lines or not line_num:
        out = {"vars": [], "directive_text": "", "directive_line": None, "directive_end_line": None}
        directive_cache[key] = out
        return out
    idx_target = max(0, min(len(lines) - 1, line_num - 1))
    idx0       = max(0, idx_target - back)
    idx1       = min(len(lines) - 1, idx_target + forward)
    candidates = []
    i = idx0
    while i <= idx1:
        if _is_acc_line(lines[i]):
            directive, end_i = _extract_acc_directive_block(lines, i)
            vars_ = extract_variables_from_directive(directive)
            if i <= idx_target <= end_i:
                dist = 0
            elif idx_target < i:
                dist = i - idx_target
            else:
                dist = idx_target - end_i
            candidates.append({
                "vars":              vars_,
                "directive_text":    directive,
                "directive_line":    i + 1,
                "directive_end_line": end_i + 1,
                "dist":              dist,
            })
            i = end_i + 1
        else:
            i += 1
    if not candidates:
        out = {"vars": [], "directive_text": "", "directive_line": None, "directive_end_line": None}
        directive_cache[key] = out
        return out
    candidates.sort(key=lambda c: (c["dist"], abs(c["directive_line"] - line_num)))
    best = {
        "vars":              candidates[0]["vars"],
        "directive_text":    candidates[0]["directive_text"],
        "directive_line":    candidates[0]["directive_line"],
        "directive_end_line": candidates[0]["directive_end_line"],
    }
    directive_cache[key] = best
    return best


def compress_var_list_for_name(vars_):
    cleaned = [re.sub(r'\s+', ' ', v).strip() for v in vars_ if v and not is_metadata_name(v)]
    if not cleaned:
        return None
    return ", ".join(cleaned)


def choose_name_from_source_or_hints(ev, create_ev=None, hint_ev=None):
    src            = read_acc_directive_near(ev["file"], ev["line"])
    src_vars       = src["vars"]
    directive_text = src["directive_text"]
    directive_line = src["directive_line"]
    if src_vars:
        non_meta = [v for v in src_vars if not is_metadata_name(v)]
        if len(non_meta) == 1:
            return non_meta[0], "source_single", directive_text, directive_line
        if hint_ev and hint_ev.get("variable"):
            hint_var = hint_ev["variable"]
            if hint_var in src_vars:
                return hint_var, "source_hint_match", directive_text, directive_line
        if create_ev and create_ev.get("variable"):
            create_var = create_ev["variable"]
            if create_var in src_vars:
                return create_var, "source_create_match", directive_text, directive_line
        if len(non_meta) > 1:
            return compress_var_list_for_name(non_meta), "source_list", directive_text, directive_line
    if hint_ev and hint_ev.get("variable") and not is_metadata_name(hint_ev["variable"]):
        return hint_ev["variable"], "upload_match", directive_text, directive_line
    if create_ev and create_ev.get("variable") and not is_metadata_name(create_ev["variable"]):
        return create_ev["variable"], "create_variable", directive_text, directive_line
    if hint_ev and hint_ev.get("variable"):
        return hint_ev["variable"], "upload_match_metadata", directive_text, directive_line
    if create_ev and create_ev.get("variable"):
        return create_ev["variable"], "create_variable_metadata", directive_text, directive_line
    return f"site:{ev['site_label']}", "site_fallback", directive_text, directive_line


def directive_kind_of_text(directive_text):
    txt = (directive_text or "").lower()
    if "enter data" in txt:
        return "enter"
    if "exit data" in txt:
        return "exit"
    return "other"


def classify_event_scope(ev):
    src               = read_acc_directive_near(ev["file"], ev["line"], back=0, forward=0)
    directive_text    = src.get("directive_text", "")
    directive_line    = src.get("directive_line")
    directive_end_line = src.get("directive_end_line")
    kind = directive_kind_of_text(directive_text)
    # The event line must sit directly inside the OpenACC directive block.
    # This holds for both enter-like and exit-like events: the runtime fires
    # the notification at the source line of the directive itself (or a line
    # within its continuation block), even when the actual memory operation is
    # dispatched through a generic helper routine.  That helper's own body lines
    # are NOT the acc directive line, so they correctly fail this check.
    points_directly = (
        directive_line is not None
        and directive_end_line is not None
        and directive_line <= ev["line"] <= directive_end_line
    )
    if ev["action"] in ("create", "alloc", "upload", "attach"):
        return points_directly and kind == "enter", kind, directive_text, directive_line
    if ev["action"] in ("delete", "download"):
        return points_directly and kind == "exit",  kind, directive_text, directive_line
    return False, kind, directive_text, directive_line


# ─────────────────────────────────────────────────────────────────────────────
# Event parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_log(path):
    events          = []
    first_time      = None
    synthetic       = 0
    has_timestamps  = False
    same_time_count = defaultdict(int)

    with open(path, "r", errors="ignore") as f:
        for idx, raw in enumerate(f):
            raw = raw.rstrip("\n")
            if not raw.strip():
                continue

            t_abs, body = parse_time_prefix(raw)
            rank, body  = parse_rank_prefix(body)
            if t_abs is not None:
                has_timestamps = True

            m = EVENT_RE.match(body)
            if not m:
                continue

            action   = m.group(1)
            kv       = parse_kv(m.group(2))
            file_    = kv.get("file", "")
            fn       = kv.get("function", "")
            line     = int(kv["line"]) if "line" in kv and kv["line"].isdigit() else None
            devaddr  = kv.get("devaddr")
            variable = kv.get("variable")
            bytes_   = int(kv["bytes"]) if "bytes" in kv and kv["bytes"].isdigit() else None

            if t_abs is None:
                t_eff   = float(synthetic)
                synthetic += 1
            else:
                k       = same_time_count[t_abs]
                same_time_count[t_abs] += 1
                t_eff   = float(t_abs) + 1e-9 * k

            if first_time is None:
                first_time = t_eff

            ev = {
                "idx":          idx,
                "raw":          raw,
                "action":       action,
                "rank":         rank,
                "file":         file_,
                "function":     fn,
                "line":         line,
                "site_key":     site_key_of(rank, file_, line, fn),
                "site_label":   site_label(file_, line, fn),
                "burst_key":    (rank, file_, line, fn),
                "devaddr":      devaddr,
                "variable":     variable,
                "bytes":        bytes_,
                "t_abs":        t_eff,
                "t_rel":        t_eff - first_time,
            }

            in_scope, directive_kind, directive_text, directive_line = classify_event_scope(ev)
            ev["directive_scope_included"] = in_scope
            ev["directive_kind"]           = directive_kind
            ev["directive_text_near"]      = directive_text
            ev["directive_line_near"]      = directive_line
            ev["directive_end_line_near"]  = (
                read_acc_directive_near(ev["file"], ev["line"], back=0, forward=0)
                .get("directive_end_line")
            )

            if in_scope:
                events.append(ev)

    return events, has_timestamps


# ─────────────────────────────────────────────────────────────────────────────
# Tracking logic
# ─────────────────────────────────────────────────────────────────────────────

def is_enter_like(ev):
    return ev["action"] in ("create", "alloc", "upload", "attach")


def is_exit_like(ev):
    return ev["action"] in ("delete", "download")


def build_bursts(events):
    """Group consecutive enter-like events that share the same burst key."""
    bursts  = []
    cur     = []
    cur_key = None
    for ev in events:
        if is_enter_like(ev):
            key = burst_key_of(ev)
            if cur and key != cur_key:
                bursts.append(cur)
                cur = []
            cur.append(ev)
            cur_key = key
        else:
            if cur:
                bursts.append(cur)
                cur = []
            cur_key = None
    if cur:
        bursts.append(cur)
    return bursts


def choose_best_create_for_alloc(unmatched_creates, alloc_ev):
    """
    Conservative explicit matching:
      - alloc_size >= create_size  (strictly)
      - minimise alloc_size - create_size
      - tie-break: earlier create wins (list order)
    """
    best_idx   = None
    best_slack = None
    alloc_size = alloc_ev.get("bytes")
    if alloc_size is None:
        return None
    for i, create_ev in enumerate(unmatched_creates):
        create_size = create_ev.get("bytes")
        if create_size is None:
            continue
        if alloc_size < create_size:
            continue
        slack = alloc_size - create_size
        if best_idx is None or slack < best_slack:
            best_idx   = i
            best_slack = slack
    if best_idx is None:
        return None
    return unmatched_creates.pop(best_idx)


def choose_best_hint(events_in_burst, create_ev, alloc_ev):
    """Find the best upload/attach event between create and alloc for name inference."""
    candidates = []
    for ev in events_in_burst:
        if ev["action"] not in ("upload", "attach"):
            continue
        if ev["idx"] < create_ev["idx"]:
            continue
        if ev["idx"] > alloc_ev["idx"]:
            continue
        score = 0
        if ev.get("bytes") == create_ev.get("bytes"):
            score -= 20
        if ev.get("variable") and not is_metadata_name(ev["variable"]):
            score -= 10
        elif ev.get("variable"):
            score -= 2
        score += abs(ev["idx"] - create_ev["idx"])
        candidates.append((score, ev))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]["idx"]))
    return candidates[0][1]


def make_track_base(track_id, name, name_source, directive_text, directive_line,
                    create_ev, size, addr, kind, confidence):
    return {
        "id":                 track_id,
        "name":               name,
        "file":               create_ev["file"],
        "function":           create_ev["function"],
        "line":               create_ev["line"],
        "rank":               create_ev["rank"],
        "create_size":        create_ev.get("bytes"),
        "size":               size,
        "addr":               addr,
        "start":              create_ev["t_rel"],
        "end":                None,
        "directive_text":     directive_text,
        "track_kind":         kind,
        "inferred_confidence": confidence,
        "warnings":           [],
    }


def overlap(a0, a1, b0, b1):
    return not (a1 <= b0 or b1 <= a0)


def reuse_key_of(rank, file_, fn, line, create_size):
    return (rank, file_, fn, line, create_size)


def infer_reuse_candidates(closed_first_by_key, reserved_reuse_addrs,
                            live_exact_by_addr, create_ev):
    """
    Strict-local reuse: same rank / file / function / line / create_size.
    Only returns tracks whose address is a plain string, not currently live,
    and not already reserved for another reuse inference.
    """
    key   = reuse_key_of(create_ev["rank"], create_ev["file"],
                         create_ev["function"], create_ev["line"],
                         create_ev.get("bytes"))
    prior  = closed_first_by_key.get(key, [])
    viable = []
    for tr in prior:
        addr = tr.get("addr")
        if not isinstance(addr, str):
            continue
        if addr in live_exact_by_addr:
            continue
        if addr in reserved_reuse_addrs:
            continue
        viable.append(tr)
    return viable


def _reuse_delete_match_priority(tr):
    addr = tr.get("addr")
    cand_len = len(addr) if isinstance(addr, list) else 1
    return (cand_len, tr.get("start", 0.0), tr.get("id", 10**18))


def reconcile_ambiguous_delete(delete_ev, active_reuse_ambiguous, reserved_reuse_addrs):
    """
    When a delete address hits an ambiguous reuse track (one whose addr is a
    candidate list rather than a resolved string), pin the winner and prune
    the address from other ambiguous tracks.
    Returns True if a track was resolved.
    """
    daddr  = delete_ev.get("devaddr")
    dbytes = delete_ev.get("bytes")
    drank  = delete_ev.get("rank")

    matches = []
    for tr in active_reuse_ambiguous:
        if tr["rank"] != drank:
            continue
        addr = tr.get("addr")
        if not isinstance(addr, list):
            continue
        if daddr not in addr:
            continue
        if tr.get("size") is not None and dbytes is not None and tr["size"] != dbytes:
            continue
        matches.append(tr)

    if not matches:
        return False

    matches.sort(key=_reuse_delete_match_priority)
    winner              = matches[0]
    winner["addr"]      = daddr
    winner["end"]       = delete_ev["t_rel"]
    winner["inferred_confidence"] = "high"
    reserved_reuse_addrs.add(daddr)

    if winner in active_reuse_ambiguous:
        active_reuse_ambiguous.remove(winner)

    # Remove the now-reserved address from other ambiguous tracks.
    for other in list(active_reuse_ambiguous):
        addr = other.get("addr")
        if not isinstance(addr, list):
            continue
        if daddr in addr:
            other["addr"] = [x for x in addr if x != daddr]
            if len(other["addr"]) == 0:
                other["inferred_confidence"] = "low"
                other["warnings"].append(
                    f"candidate address {daddr} was assigned to another reuse track "
                    f"and no alternatives remain"
                )
    return True


def finalize_singleton_candidates(active_reuse_ambiguous, reserved_reuse_addrs):
    """Collapse any ambiguous list that has shrunk to exactly one address."""
    changed = True
    while changed:
        changed = False
        for tr in list(active_reuse_ambiguous):
            addr = tr.get("addr")
            if not isinstance(addr, list):
                continue
            filtered = [a for a in addr if a not in reserved_reuse_addrs]
            if len(filtered) != len(addr):
                tr["addr"] = filtered
                addr       = filtered
                changed    = True
            if isinstance(addr, list) and len(addr) == 0:
                tr["inferred_confidence"] = "low"
                continue
            if isinstance(addr, list) and len(addr) == 1:
                tr["addr"]                = addr[0]
                tr["inferred_confidence"] = "high"
                reserved_reuse_addrs.add(addr[0])
                if tr in active_reuse_ambiguous:
                    active_reuse_ambiguous.remove(tr)
                changed = True


def prepare_tracks(events):
    tracks              = []
    burst_warnings      = []
    live_exact_by_addr  = {}

    # Global reuse pool per rank.  Used only as a fallback when strict
    # same-directive reuse finds nothing.  Matching is by rank + create_size.
    free_pool_by_rank       = defaultdict(list)
    active_reuse_ambiguous  = []
    reserved_reuse_addrs    = set()
    closed_first_by_key     = defaultdict(list)
    next_track_id           = 0

    bursts     = build_bursts(events)
    burst_iter = iter(bursts)
    current_burst = next(burst_iter, None)

    # ── helpers that close over tracking state ────────────────────────────

    def register_live_exact_track(track):
        daddr = track["addr"]
        if not isinstance(daddr, str):
            return
        try:
            b0 = int(daddr, 16)
            b1 = b0 + (track["size"] or 0)
            for other in live_exact_by_addr.values():
                oaddr = other.get("addr")
                if not isinstance(oaddr, str):
                    continue
                a0 = int(oaddr, 16)
                a1 = a0 + (other.get("size") or 0)
                if overlap(a0, a1, b0, b1):
                    track["warnings"].append(
                        f"exact live allocation at address {daddr} overlaps another "
                        f"exact live allocation; suggests parser drift"
                    )
                    other["warnings"].append(
                        f"exact live allocation at address {oaddr} overlaps another "
                        f"exact live allocation; suggests parser drift"
                    )
        except Exception:
            pass
        if daddr in live_exact_by_addr:
            track["warnings"].append(
                f"address {daddr} seen as a new live exact allocation while still "
                f"considered live; suggests parser drift or inconsistent NV_ACC_NOTIFY ordering"
            )
        live_exact_by_addr[daddr] = track

    def reserve_reuse_track(track):
        addr = track["addr"]
        if isinstance(addr, str):
            if addr in reserved_reuse_addrs:
                track["warnings"].append(
                    f"reuse address {addr} was inferred twice while still reserved "
                    f"by another reuse track; suggests parser drift"
                )
                track["inferred_confidence"] = "low"
            reserved_reuse_addrs.add(addr)
            return
        if isinstance(addr, list):
            filtered = [a for a in addr
                        if a not in reserved_reuse_addrs and a not in live_exact_by_addr]
            track["addr"] = filtered
            if len(filtered) == 1:
                track["addr"] = filtered[0]
                reserved_reuse_addrs.add(filtered[0])
                if track["inferred_confidence"] == "medium":
                    track["inferred_confidence"] = "high"
            elif len(filtered) == 0:
                track["warnings"].append(
                    "all reuse candidates were already reserved or live; "
                    "dropping this reuse inference would be safer"
                )
                track["inferred_confidence"] = "low"

    # ── burst processor ───────────────────────────────────────────────────

    def process_burst(burst):
        nonlocal next_track_id

        creates          = [ev for ev in burst if ev["action"] == "create"]
        allocs           = [ev for ev in burst if ev["action"] == "alloc"]
        unmatched_creates = list(creates)
        explicit_pairs   = []
        burst_invalid_size = False

        # ── 1. Explicit create↔alloc matching (primary, conservative) ────
        for alloc_ev in allocs:
            chosen = choose_best_create_for_alloc(unmatched_creates, alloc_ev)
            if chosen is None:
                larger_remaining = [
                    c.get("bytes")
                    for c in unmatched_creates
                    if c.get("bytes") is not None
                    and alloc_ev.get("bytes") is not None
                    and c["bytes"] > alloc_ev["bytes"]
                ]
                if larger_remaining:
                    burst_invalid_size = True
                continue
            explicit_pairs.append((chosen, alloc_ev))

        if burst_invalid_size:
            burst_warnings.append({
                "rank":         burst[0]["rank"],
                "file":         burst[0]["file"],
                "function":     burst[0]["function"],
                "line":         burst[0]["line"],
                "create_sizes": [ev.get("bytes") for ev in creates],
                "alloc_sizes":  [ev.get("bytes") for ev in allocs],
                "warning":      "alloc_size < create_size would be required for some local "
                                "burst matches; matching was left conservative",
            })

        for create_ev, alloc_ev in explicit_pairs:
            hint_ev = choose_best_hint(burst, create_ev, alloc_ev)
            name, name_source, directive_text, directive_line = \
                choose_name_from_source_or_hints(alloc_ev, create_ev=create_ev, hint_ev=hint_ev)
            track = make_track_base(
                next_track_id, name, name_source, directive_text, directive_line,
                create_ev, alloc_ev.get("bytes"), alloc_ev.get("devaddr"),
                "first_alloc", "high",
            )
            next_track_id += 1
            tracks.append(track)
            register_live_exact_track(track)

        # ── 2. Alloc-less creates → reuse inference ───────────────────────
        #
        # Every create that was NOT matched to an alloc must still produce a
        # track.  We attempt to infer the device address in three stages:
        #
        #   Stage 0 – present-reuse:  a live first_alloc at the exact same
        #             (rank, file, fn, line, create_size) is currently on device.
        #             The create is an OpenACC "present" reuse of that live block.
        #             The addr is shared with the first_alloc; we do NOT reserve it.
        #             Confidence: high (1 candidate) or medium (multiple).
        #
        #   Stage A – closed-local:   same key, from closed history.
        #             The block was previously freed and reallocated fresh.
        #             High confidence.
        #
        #   Stage B – global fallback: same rank + same create_size anywhere.
        #             Medium/low confidence.
        #
        # If no stage finds anything, a track is still emitted with addr=None
        # and inferred_confidence="low" so no valid enter-data create disappears.

        # IMPORTANT: snapshot live_exact_by_addr NOW — after explicit pairs have
        # been registered — but we must exclude the blocks allocated in THIS burst
        # from Stage 0.  Those blocks are already paired with their creates via
        # explicit matching; any remaining unmatched creates with the same size are
        # for PRE-EXISTING blocks (present-reuse of blocks allocated before this
        # burst), not for the freshly allocated ones.
        #
        # We identify "this burst's new allocs" by the set of addrs just registered.
        this_burst_alloc_addrs = {
            alloc_ev.get("devaddr")
            for _, alloc_ev in explicit_pairs
            if alloc_ev.get("devaddr")
        }

        # Build Stage-0 index: live first_alloc tracks by (rank,file,fn,line,create_size),
        # excluding blocks allocated in this burst (they are not candidates for present-reuse).
        live_fa_by_key: dict = {}
        for addr_str, live_tr in live_exact_by_addr.items():
            if live_tr.get("track_kind") != "first_alloc":
                continue
            if addr_str in this_burst_alloc_addrs:
                continue
            lk = reuse_key_of(live_tr["rank"], live_tr["file"],
                              live_tr["function"], live_tr["line"],
                              live_tr.get("create_size"))
            live_fa_by_key.setdefault(lk, []).append(live_tr)

        for create_ev in unmatched_creates:
            candidates          = []
            seen_candidate_addr = set()
            reuse_mode          = None
            present_reuse       = False   # Stage-0 match: addr shared with live FA

            # Stage 0 – present-reuse from a currently-live first_alloc.
            # Only valid when there is EXACTLY ONE live FA at this key.
            # Multiple live FAs at the same (rank, file, fn, line, create_size)
            # mean a generic routine called for different variables — we cannot
            # tell which live block the unmatched create corresponds to, so we
            # fall through to Stage A/B rather than producing a misleading list.
            stage0_key = reuse_key_of(create_ev["rank"], create_ev["file"],
                                      create_ev["function"], create_ev["line"],
                                      create_ev.get("bytes"))
            stage0_live = [
                tr for tr in live_fa_by_key.get(stage0_key, [])
                if isinstance(tr.get("addr"), str)
                and tr.get("addr") not in seen_candidate_addr
            ]
            if len(stage0_live) == 1:
                candidates.append(stage0_live[0])
                seen_candidate_addr.add(stage0_live[0]["addr"])
                reuse_mode    = "present"
                present_reuse = True
            # If 0 or >=2 live FAs: Stage 0 is inconclusive — fall to Stage A.

            if not candidates:
                # Stage A – strict local from closed history (high confidence)
                strict_candidates = infer_reuse_candidates(
                    closed_first_by_key, reserved_reuse_addrs, live_exact_by_addr, create_ev
                )
                for tr in strict_candidates:
                    addr = tr.get("addr")
                    if isinstance(addr, str) and addr not in seen_candidate_addr:
                        candidates.append(tr)
                        seen_candidate_addr.add(addr)
                if candidates:
                    reuse_mode = "local"

            if not candidates:
                # Stage B – global fallback (lower confidence)
                for tr in free_pool_by_rank.get(create_ev.get("rank"), []):
                    addr = tr.get("addr")
                    if not isinstance(addr, str):
                        continue
                    if addr in seen_candidate_addr:
                        continue
                    if addr in live_exact_by_addr:
                        continue
                    if addr in reserved_reuse_addrs:
                        continue
                    # Match on create_size only (intentionally broader)
                    if tr.get("create_size") is None or create_ev.get("bytes") is None:
                        continue
                    if tr.get("create_size") != create_ev.get("bytes"):
                        continue
                    candidates.append(tr)
                    seen_candidate_addr.add(addr)
                if candidates:
                    reuse_mode = "global"

            # Build the candidate address list (may be empty → addr=None)
            candidate_addrs = []
            candidate_sizes = []
            seen_addr       = set()
            for tr in candidates:
                addr = tr.get("addr")
                if not isinstance(addr, str) or addr in seen_addr:
                    continue
                seen_addr.add(addr)
                candidate_addrs.append(addr)
                candidate_sizes.append(tr.get("size"))

            # Size: use exact value only when all candidates agree
            unique_sizes = sorted({s for s in candidate_sizes if s is not None})
            if len(unique_sizes) == 1:
                size = unique_sizes[0]
            else:
                # Fall back to create_size when ambiguous or no candidates
                size = create_ev.get("bytes")

            # Resolved address
            if len(candidate_addrs) == 0:
                addr_out = None
            elif len(candidate_addrs) == 1:
                addr_out = candidate_addrs[0]
            else:
                addr_out = candidate_addrs   # list → ambiguous

            # Confidence
            if addr_out is None:
                confidence = "low"
            elif isinstance(addr_out, str):
                if reuse_mode in ("present", "local"):
                    confidence = "high"
                else:
                    confidence = "medium"
            else:  # list
                confidence = "medium" if reuse_mode in ("present", "local") else "low"

            name, name_source, directive_text, directive_line = \
                choose_name_from_source_or_hints(create_ev, create_ev=create_ev, hint_ev=None)

            track = make_track_base(
                next_track_id, name, name_source, directive_text, directive_line,
                create_ev, size, addr_out, "reuse", confidence,
            )
            track["reuse_from_closed_history"] = [
                tr.get("addr") for tr in candidates if isinstance(tr.get("addr"), str)
            ]
            track["reuse_mode"] = reuse_mode  # "present" | "local" | "global" | None

            if len(unique_sizes) > 1:
                track["warnings"].append(
                    f"candidate explicit history for create_size={create_ev.get('bytes')} "
                    f"had multiple alloc sizes {unique_sizes}; size is conservative"
                )
                if track["inferred_confidence"] == "high":
                    track["inferred_confidence"] = "medium"

            # Stage-0 (present-reuse): the addr belongs to the live first_alloc;
            # do NOT reserve it — the first_alloc track remains the sole owner.
            # Stages A/B: reserve as usual so no two reuse tracks fight over it.
            if addr_out is not None and not present_reuse:
                reserve_reuse_track(track)

            # Normalise: reserve_reuse_track may have emptied a candidate list when all
            # addresses were already reserved or live.  Treat addr=[] as addr=None and
            # enforce conf=low — an empty address is no address.
            if track["addr"] == [] or track["addr"] is None:
                track["addr"] = None
                track["inferred_confidence"] = "low"

            # Always append — even addr=None tracks must not be silently dropped.
            next_track_id += 1
            tracks.append(track)

            if isinstance(track["addr"], list):
                active_reuse_ambiguous.append(track)

        finalize_singleton_candidates(active_reuse_ambiguous, reserved_reuse_addrs)

    # ── main event loop ───────────────────────────────────────────────────

    for ev in events:
        # Flush any bursts that ended before this event
        while current_burst is not None and current_burst[-1]["idx"] < ev["idx"]:
            process_burst(current_burst)
            current_burst = next(burst_iter, None)

        if ev["action"] != "delete":
            continue

        daddr = ev.get("devaddr")
        if not daddr:
            continue

        # Case 1: exact live allocation (first_alloc or live-present-reuse sharing its addr)
        if daddr in live_exact_by_addr:
            tr     = live_exact_by_addr[daddr]
            tr["end"] = ev["t_rel"]
            del live_exact_by_addr[daddr]
            if tr["track_kind"] == "first_alloc":
                key_strict = reuse_key_of(
                    tr["rank"], tr["file"], tr["function"], tr["line"], tr.get("create_size")
                )
                closed_first_by_key[key_strict].append(tr)
                if isinstance(tr.get("addr"), str):
                    free_pool_by_rank[tr.get("rank")].append(tr)
                # Bug 3 fix: co-close any present-reuse tracks that share this addr.
                # These tracks have reuse_mode="present" and point to the same device
                # block; when the owning first_alloc closes, they close too.
                for other in tracks:
                    if (other["track_kind"] == "reuse"
                            and other.get("reuse_mode") == "present"
                            and other["end"] is None
                            and other.get("addr") == daddr):
                        other["end"] = ev["t_rel"]
            continue

        # Case 2: previously reserved reuse address
        if daddr in reserved_reuse_addrs:
            reserved_reuse_addrs.discard(daddr)
            for tr in tracks:
                if tr["track_kind"] == "reuse" and tr["end"] is None and tr.get("addr") == daddr:
                    tr["end"] = ev["t_rel"]
                    if isinstance(tr.get("addr"), str):
                        free_pool_by_rank[tr.get("rank")].append(tr)
                        # Bug 2 fix: also feed closed_first_by_key so the next
                        # iteration's Stage A can find this addr via strict-local reuse.
                        key_strict = reuse_key_of(
                            tr["rank"], tr["file"], tr["function"], tr["line"],
                            tr.get("create_size")
                        )
                        closed_first_by_key[key_strict].append(tr)
                    break
            finalize_singleton_candidates(active_reuse_ambiguous, reserved_reuse_addrs)
            continue

        # Case 3: ambiguous reuse candidate
        if reconcile_ambiguous_delete(ev, active_reuse_ambiguous, reserved_reuse_addrs):
            # reconcile_ambiguous_delete added daddr to reserved_reuse_addrs so that
            # finalize_singleton_candidates can prune it from other ambiguous tracks.
            # Now that the winner track is fully closed we must REMOVE daddr from reserved —
            # otherwise it poisons every future Stage A/B lookup for this site (the address
            # would be skipped as "reserved" forever, forcing subsequent creates to pick a
            # different candidate and causing the alternating-address bug).
            reserved_reuse_addrs.discard(daddr)
            for tr in tracks:
                if (tr["track_kind"] == "reuse"
                        and tr["end"] == ev["t_rel"]
                        and tr.get("addr") == daddr):
                    if isinstance(tr.get("addr"), str):
                        free_pool_by_rank[tr.get("rank")].append(tr)
                        # Bug 2 fix: feed closed_first_by_key for next-iteration Stage A.
                        key_strict = reuse_key_of(
                            tr["rank"], tr["file"], tr["function"], tr["line"],
                            tr.get("create_size")
                        )
                        closed_first_by_key[key_strict].append(tr)
                    break
            finalize_singleton_candidates(active_reuse_ambiguous, reserved_reuse_addrs)
            continue

        # Case 4: unresolved delete — log a warning, do not crash
        burst_warnings.append({
            "rank":        ev["rank"],
            "file":        ev["file"],
            "function":    ev["function"],
            "line":        ev["line"],
            "delete_addr": daddr,
            "delete_size": ev.get("bytes"),
            "warning":     "delete event did not match any currently live exact allocation "
                           "and did not resolve any ambiguous reuse candidate; "
                           "suggests parser drift or unsupported log structure",
        })

    # Flush remaining bursts
    while current_burst is not None:
        process_burst(current_burst)
        current_burst = next(burst_iter, None)

    finalize_singleton_candidates(active_reuse_ambiguous, reserved_reuse_addrs)

    # ── post-processing ───────────────────────────────────────────────────

    for tr in tracks:
        if tr["end"] is None and tr["track_kind"] == "reuse":
            if isinstance(tr.get("addr"), str):
                reserved_reuse_addrs.discard(tr["addr"])
                if tr["inferred_confidence"] == "high":
                    tr["warnings"].append(
                        "reuse track inferred from prior closed history but not "
                        "later confirmed by delete"
                    )
            elif isinstance(tr.get("addr"), list):
                if len(tr["addr"]) == 1:
                    tr["addr"]                = tr["addr"][0]
                    tr["inferred_confidence"] = "high"
                else:
                    tr["inferred_confidence"] = "medium"

    tracks.sort(key=lambda x: (x["start"], x["id"]))

    end_t = max((ev["t_rel"] for ev in events), default=1.0)
    return tracks, burst_warnings, end_t


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) not in (2, 3):
        print("usage: python3 acc_pipeline_prepare.py in.log [timeline.json]",
              file=sys.stderr)
        sys.exit(1)

    infile  = sys.argv[1]
    outfile = sys.argv[2] if len(sys.argv) == 3 else "timeline.json"

    events, has_timestamps = parse_log(infile)
    tracks, burst_warnings, end_t = prepare_tracks(events)

    payload = {
        "meta": {
            "source_file":    infile,
            "has_timestamps": has_timestamps,
            "num_events":     len(events),
            "num_tracks":     len(tracks),
            "end_t":          end_t,
        },
        "groups":              [],
        "tracks":              tracks,
        "burst_warnings":      burst_warnings,
    }

    with open(outfile, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Wrote {outfile}")
    print(f"events={len(events)}  tracks={len(tracks)}  timestamps={has_timestamps}")


if __name__ == "__main__":
    main()