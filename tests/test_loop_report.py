"""Tests for src/loop/report.py — summary + heartbeat text, paused suppression."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from loop import report


def _metrics(fp_rate=0.38, fn="unmeasured"):
    return {
        "date": "2026-06-10",
        "total_triggers": 42,
        "labeled_triggers": 30,
        "fp_count": 11,
        "fp_rate": fp_rate,
        "fp_ci": (0.30, 0.46),
        "fn_rate": fn,
        "fn_ci": None if fn == "unmeasured" else (0.05, 0.18),
    }


def test_summary_includes_active_experiment_and_totals():
    """Updated for Task 3: plain-English format no longer emits FP/FN/CI jargon."""
    text = report.render_summary(
        metrics=_metrics(), state={"active_experiment_id": 1, "paused": False},
        active_experiment={"slug": "notification-gate-live", "status": "running"},
    )
    assert "42 images captured" in text
    assert "notification-gate-live" in text


def test_summary_suppresses_tuning_lines_when_paused():
    text = report.render_summary(
        metrics=_metrics(), state={"active_experiment_id": 1, "paused": True},
        active_experiment={"slug": "notification-gate-live", "status": "running"},
    )
    assert "PAUSED" in text
    # When paused we do not advertise active tuning as if it's progressing.
    assert "tuning frozen" in text.lower() or "paused" in text.lower()


def test_heartbeat_text_mentions_alive_and_timestamp():
    text = report.render_heartbeat(last_tick_iso="2026-06-10T23:14:00")
    assert "alive" in text.lower()
    assert "2026-06-10T23:14:00" in text


# ---------------------------------------------------------------------------
# Defect 2: --no-send flag renders without calling Telegram
# ---------------------------------------------------------------------------

def test_report_main_no_send_renders_without_telegram(tmp_path, monkeypatch):
    """--no-send must print the rendered text and NOT call send()."""
    import json
    import sys

    from loop import state as state_mod

    state_path = tmp_path / "state.json"
    lm = {
        "date": state_mod.loop_day(),
        "total_triggers": 10,
        "labeled_triggers": 8,
        "fp_count": 3,
        "fp_rate": 0.375,
        "fp_ci": [0.1, 0.65],
        "fn_rate": "unmeasured",
        "fn_ci": None,
    }
    from loop import state as state_mod
    state_mod.save_state(state_path, {
        "paused": False,
        "active_experiment_id": None,
        "backlog": [],
        "last_metrics": lm,
    })

    # Ensure send() is NOT called (it would fail without real credentials).
    send_called = []
    monkeypatch.setattr(report, "send", lambda text: send_called.append(text) or (_ for _ in ()).throw(AssertionError("send() called with --no-send")))

    monkeypatch.setattr(sys, "argv", [
        "loop.report", "--mode", "summary",
        "--state", str(state_path),
        "--no-send",
    ])

    import io
    original_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        report.main()
    finally:
        output = sys.stdout.getvalue()
        sys.stdout = original_stdout

    assert send_called == [], "send() must not be called when --no-send is used"
    parsed = json.loads(output.strip())
    assert parsed["sent"] is False
    assert "rendered" in parsed
    # Updated for Task 3: plain-English format — check "images captured" instead of legacy "Wildlife loop"/"FP"
    assert "images captured" in parsed["rendered"]
    assert "labelled" in parsed["rendered"]


# ---------------------------------------------------------------------------
# Fix #2: untrustworthy FP alert in summary
# ---------------------------------------------------------------------------

def _metrics_with_trust(fp_trustworthy: bool, error_count: int = 3, total: int = 10):
    return {
        "date": "2026-06-10",
        "total_triggers": total,
        "labeled_triggers": total - error_count,
        "fp_count": 2,
        "fp_rate": 0.2,
        "fp_ci": (0.05, 0.45),
        "fn_rate": "unmeasured",
        "fn_ci": None,
        "error_count": error_count,
        "error_rate": error_count / total if total else 0.0,
        "fp_trustworthy": fp_trustworthy,
    }


def test_summary_includes_untrustworthy_alert_when_fp_not_trustworthy():
    """When fp_trustworthy is False, summary must include a clear alert line."""
    text = report.render_summary(
        metrics=_metrics_with_trust(fp_trustworthy=False, error_count=3, total=10),
        state={"paused": False},
        active_experiment={},
    )
    assert "UNTRUSTWORTHY" in text or "untrustworthy" in text.lower()
    assert "error_rate" in text or "30%" in text or "3/10" in text


def test_summary_does_not_include_untrustworthy_alert_when_trustworthy():
    """When fp_trustworthy is True, no alert line must appear."""
    text = report.render_summary(
        metrics=_metrics_with_trust(fp_trustworthy=True, error_count=0, total=10),
        state={"paused": False},
        active_experiment={},
    )
    assert "UNTRUSTWORTHY" not in text
    # "untrustworthy" must not appear in the normal good-case output
    assert "untrustworthy" not in text.lower()


def test_summary_backward_compat_without_fp_trustworthy():
    """render_summary must not crash when fp_trustworthy is absent (old state)."""
    m = {
        "date": "2026-06-10",
        "total_triggers": 5,
        "labeled_triggers": 5,
        "fp_count": 1,
        "fp_rate": 0.2,
        "fp_ci": (0.05, 0.5),
        "fn_rate": "unmeasured",
        "fn_ci": None,
        # No fp_trustworthy, no error_rate, no error_count — old shape
    }
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    # Updated for Task 3: assert basic render works, not legacy FP line
    assert "images captured" in text


def test_report_main_no_send_does_not_require_telegram_credentials(tmp_path, monkeypatch):
    """--no-send must not import or instantiate Config with Telegram tokens."""
    import json
    import sys

    from loop import state as state_mod
    state_path = tmp_path / "state.json"
    lm = {
        "date": state_mod.loop_day(),
        "total_triggers": 5,
        "labeled_triggers": 4,
        "fp_count": 1,
        "fp_rate": 0.25,
        "fp_ci": [0.05, 0.57],
        "fn_rate": "unmeasured",
        "fn_ci": None,
    }
    from loop import state as state_mod
    state_mod.save_state(state_path, {
        "paused": False,
        "active_experiment_id": None,
        "backlog": [],
        "last_metrics": lm,
    })

    # Remove Telegram env vars to prove they aren't needed.
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)

    monkeypatch.setattr(sys, "argv", [
        "loop.report", "--mode", "summary",
        "--state", str(state_path),
        "--no-send",
    ])

    import io
    original_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        report.main()
    finally:
        output = sys.stdout.getvalue()
        sys.stdout = original_stdout

    parsed = json.loads(output.strip())
    assert parsed["sent"] is False
    # Updated for Task 3: plain-English format — "images captured" instead of legacy "FP"
    assert "images captured" in parsed["rendered"]


# ---------------------------------------------------------------------------
# latest_journal_entry: unit tests
# ---------------------------------------------------------------------------

def _write_journal(path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def test_latest_journal_entry_returns_last_bullet(tmp_path):
    """Returns the last top-level bullet, not the first."""
    j = tmp_path / "JOURNAL.md"
    _write_journal(j, """\
# Loop Journal

Some prose header.

- 2026-06-08 — First entry, single line.
- 2026-06-09 — Second entry
  with a continuation line.
- 2026-06-10 — Third entry
  spanning two
  continuation lines.
""")
    result = report.latest_journal_entry(j)
    assert result is not None
    assert "Third entry" in result
    assert "spanning two" in result
    # Must NOT include earlier entries.
    assert "First entry" not in result
    assert "Second entry" not in result


def test_latest_journal_entry_missing_file_returns_none(tmp_path):
    result = report.latest_journal_entry(tmp_path / "nonexistent.md")
    assert result is None


def test_latest_journal_entry_no_bullets_returns_none(tmp_path):
    """A header-only file with no top-level bullets returns None."""
    j = tmp_path / "JOURNAL.md"
    _write_journal(j, """\
# Loop Journal

Just some prose, no bullet entries yet.
""")
    result = report.latest_journal_entry(j)
    assert result is None


def test_latest_journal_entry_returns_full_entry(tmp_path):
    """latest_journal_entry returns the raw full string without truncating."""
    j = tmp_path / "JOURNAL.md"
    long_body = "x" * 5000
    _write_journal(j, f"- 2026-06-10 — {long_body}\n")
    result = report.latest_journal_entry(j)
    assert result is not None
    assert len(result) > 4000


def test_latest_journal_entry_single_entry(tmp_path):
    """Works correctly when there is exactly one bullet entry."""
    j = tmp_path / "JOURNAL.md"
    _write_journal(j, """\
# Loop Journal

- 2026-06-10 — Only entry here.
""")
    result = report.latest_journal_entry(j)
    assert result is not None
    assert "Only entry here" in result


# ---------------------------------------------------------------------------
# main() summary + nightly_verdict: --no-send / real-send tests
# ---------------------------------------------------------------------------

def _make_state(tmp_path, extra: dict | None = None):
    """Helper: write a minimal state.json and return its path."""
    from loop import state as state_mod
    state_path = tmp_path / "state.json"
    lm = {
        "date": state_mod.loop_day(),
        "total_triggers": 10,
        "labeled_triggers": 8,
        "fp_count": 3,
        "fp_rate": 0.375,
        "fp_ci": [0.1, 0.65],
        "fn_rate": "unmeasured",
        "fn_ci": None,
    }
    payload = {
        "paused": False,
        "active_experiment_id": None,
        "backlog": [],
        "last_metrics": lm,
    }
    if extra:
        payload.update(extra)
    state_mod.save_state(state_path, payload)
    return state_path


def _capture_main(monkeypatch, argv):
    """Run report.main() with the given argv, capturing stdout."""
    import io
    import sys
    monkeypatch.setattr(sys, "argv", argv)
    buf = io.StringIO()
    original = sys.stdout
    sys.stdout = buf
    try:
        report.main()
    finally:
        sys.stdout = original
    return buf.getvalue()


def test_no_send_summary_includes_nightly_verdict(tmp_path, monkeypatch):
    """--no-send JSON exposes 'nightly_verdict' key when state contains one."""
    import json
    verdict = "All clear tonight — only 2 real animals, 40 false alarms. No change needed."
    state_path = _make_state(tmp_path, extra={"nightly_verdict": verdict})

    monkeypatch.setattr(report, "send", lambda t: (_ for _ in ()).throw(AssertionError("send() must not be called")))

    output = _capture_main(monkeypatch, [
        "loop.report", "--mode", "summary",
        "--state", str(state_path),
        "--no-send",
    ])
    parsed = json.loads(output.strip())
    assert parsed["sent"] is False
    assert "rendered" in parsed
    assert "nightly_verdict" in parsed
    assert parsed["nightly_verdict"] == verdict


def test_no_send_summary_no_verdict_when_absent(tmp_path, monkeypatch):
    """--no-send JSON has nightly_verdict=null when state lacks the key; no crash."""
    import json
    state_path = _make_state(tmp_path)  # no nightly_verdict

    monkeypatch.setattr(report, "send", lambda t: (_ for _ in ()).throw(AssertionError("send() must not be called")))

    output = _capture_main(monkeypatch, [
        "loop.report", "--mode", "summary",
        "--state", str(state_path),
        "--no-send",
    ])
    parsed = json.loads(output.strip())
    assert parsed["sent"] is False
    assert parsed.get("nightly_verdict") is None


def test_real_send_summary_calls_send_twice_with_verdict(tmp_path, monkeypatch):
    """In real-send mode with nightly_verdict, send() is called twice."""
    import json
    verdict = "High false alarm rate tonight. Recommend reviewing motion threshold."
    state_path = _make_state(tmp_path, extra={"nightly_verdict": verdict})

    send_calls = []

    async def fake_send(text):
        send_calls.append(text)
        return True

    monkeypatch.setattr(report, "send", fake_send)

    output = _capture_main(monkeypatch, [
        "loop.report", "--mode", "summary",
        "--state", str(state_path),
    ])
    parsed = json.loads(output.strip())
    assert parsed["sent"] is True
    assert len(send_calls) == 2
    assert "images captured" in send_calls[0]
    assert "High false alarm rate" in send_calls[1]


def test_real_send_summary_sends_once_when_no_verdict(tmp_path, monkeypatch):
    """In real-send mode without nightly_verdict, send() is called exactly once."""
    import json
    state_path = _make_state(tmp_path)  # no nightly_verdict

    send_calls = []

    async def fake_send(text):
        send_calls.append(text)
        return True

    monkeypatch.setattr(report, "send", fake_send)

    output = _capture_main(monkeypatch, [
        "loop.report", "--mode", "summary",
        "--state", str(state_path),
    ])
    parsed = json.loads(output.strip())
    assert parsed["sent"] is True
    assert len(send_calls) == 1


def test_no_send_empty_verdict_treated_as_absent(tmp_path, monkeypatch):
    """--no-send: nightly_verdict="" collapses to null in JSON output (empty == absent)."""
    import json
    state_path = _make_state(tmp_path, extra={"nightly_verdict": ""})

    monkeypatch.setattr(report, "send", lambda t: (_ for _ in ()).throw(AssertionError("send() must not be called")))

    output = _capture_main(monkeypatch, [
        "loop.report", "--mode", "summary",
        "--state", str(state_path),
        "--no-send",
    ])
    parsed = json.loads(output.strip())
    assert parsed["sent"] is False
    assert parsed.get("nightly_verdict") is None


def test_real_send_empty_verdict_sends_once(tmp_path, monkeypatch):
    """Real-send: nightly_verdict="" is treated as absent; send() called exactly once."""
    import json
    state_path = _make_state(tmp_path, extra={"nightly_verdict": ""})

    send_calls = []

    async def fake_send(text):
        send_calls.append(text)
        return True

    monkeypatch.setattr(report, "send", fake_send)

    output = _capture_main(monkeypatch, [
        "loop.report", "--mode", "summary",
        "--state", str(state_path),
    ])
    parsed = json.loads(output.strip())
    assert parsed["sent"] is True
    assert len(send_calls) == 1


# ---------------------------------------------------------------------------
# Task 3: plain-English per-tier render_summary (8 TDD test cases)
# ---------------------------------------------------------------------------

def _tier_metrics(
    total=42,
    n_human=2, fp_human=1,
    n_claude=0, fp_claude=0,
    n_md=40, fp_md=38,
):
    """Metrics with per-tier keys (Tasks 1/2 shape)."""
    return {
        "date": "2026-06-27",
        "total_triggers": total,
        "n_human": n_human,
        "fp_human_count": fp_human,
        "n_claude": n_claude,
        "fp_claude_count": fp_claude,
        "n_md": n_md,
        "fp_md_count": fp_md,
        "fp_trustworthy": True,
    }


def test_summary_per_tier_lines():
    """Output contains total and per-tier lines with correct counts."""
    text = report.render_summary(
        metrics=_tier_metrics(), state={"paused": False}, active_experiment={},
    )
    assert "42 images captured" in text
    assert "You labelled 2" in text
    assert "1 false alarm" in text
    assert "Claude labelled 0" in text
    assert "MegaDetector" in text
    assert "38 false alarms" in text


def test_summary_md_line_marked_unverified():
    """MegaDetector line must contain both 'auto' and 'unverified'."""
    text = report.render_summary(
        metrics=_tier_metrics(), state={"paused": False}, active_experiment={},
    )
    md_lines = [line for line in text.splitlines() if "MegaDetector" in line]
    assert len(md_lines) == 1
    assert "auto" in md_lines[0]
    assert "unverified" in md_lines[0]


def test_summary_no_ci_or_jargon():
    """Output must not contain CI notation or aHash jargon."""
    text = report.render_summary(
        metrics=_tier_metrics(), state={"paused": False}, active_experiment={},
    )
    assert "CI" not in text
    assert "aHash" not in text


def test_summary_zero_tiers_still_listed():
    """A tier with n==0 still renders its line."""
    m = _tier_metrics(n_human=0, fp_human=0, n_claude=0, fp_claude=0)
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "You labelled 0" in text
    assert "Claude labelled 0" in text


def test_summary_remainder_line_when_unlabelled():
    """'Not yet labelled' line present when remainder>0; absent when 0."""
    # Remainder = 42 - (2 + 0 + 38) = 2 → line present
    m = _tier_metrics(total=42, n_human=2, fp_human=0, n_claude=0, fp_claude=0, n_md=38, fp_md=0)
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "Not yet labelled: 2" in text

    # Remainder = 42 - (2 + 0 + 40) = 0 → line absent
    m2 = _tier_metrics(total=42, n_human=2, fp_human=0, n_claude=0, fp_claude=0, n_md=40, fp_md=0)
    text2 = report.render_summary(metrics=m2, state={"paused": False}, active_experiment={})
    assert "Not yet labelled" not in text2


def test_summary_paused_banner_preserved():
    """Paused banner is still emitted in the new plain-English format."""
    text = report.render_summary(
        metrics=_tier_metrics(), state={"paused": True}, active_experiment={},
    )
    assert "PAUSED" in text
    assert "tuning frozen" in text.lower() or "paused" in text.lower()


def test_summary_untrustworthy_alert_preserved():
    """Untrustworthy alert is still emitted in the new plain-English format."""
    m = _tier_metrics()
    m["fp_trustworthy"] = False
    m["error_rate"] = 0.3
    m["error_count"] = 3
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "UNTRUSTWORTHY" in text or "untrustworthy" in text.lower()
    assert "3/" in text or "30%" in text


def test_summary_cant_tell_line_when_present():
    """A dedicated line renders when n_cant_tell > 0, distinct from 'not yet labelled'."""
    m = _tier_metrics()
    m["n_cant_tell"] = 3
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "Can't tell (unusable image): 3" in text


def test_summary_cant_tell_line_absent_when_zero():
    m = _tier_metrics()
    m["n_cant_tell"] = 0
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "Can't tell" not in text


def test_summary_cant_tell_line_absent_when_key_missing():
    """Old last_metrics dicts lack n_cant_tell entirely — must not crash or render the line."""
    m = _tier_metrics()  # no n_cant_tell key
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "Can't tell" not in text


def test_summary_remainder_excludes_cant_tell():
    """'Not yet labelled' remainder must subtract n_cant_tell too, so human
    cant_tell verdicts don't misread as unlabelled."""
    # remainder = 42 - (2+0+38+2) = 0 -> line absent
    m = _tier_metrics(total=42, n_human=2, fp_human=0, n_claude=0, fp_claude=0, n_md=38, fp_md=0)
    m["n_cant_tell"] = 2
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "Not yet labelled" not in text

    # remainder = 42 - (2+0+38+1) = 1 -> line present with corrected count
    m2 = _tier_metrics(total=42, n_human=2, fp_human=0, n_claude=0, fp_claude=0, n_md=38, fp_md=0)
    m2["n_cant_tell"] = 1
    text2 = report.render_summary(metrics=m2, state={"paused": False}, active_experiment={})
    assert "Not yet labelled: 1" in text2


def test_summary_cant_tell_line_order():
    """Can't-tell line appears after the tier lines and before 'Not yet labelled'."""
    m = _tier_metrics(total=50, n_human=2, fp_human=0, n_claude=0, fp_claude=0, n_md=38, fp_md=0)
    m["n_cant_tell"] = 5
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    lines = text.splitlines()
    md_idx = next(i for i, l in enumerate(lines) if "MegaDetector" in l)
    cant_tell_idx = next(i for i, l in enumerate(lines) if "Can't tell" in l)
    remainder_idx = next(i for i, l in enumerate(lines) if "Not yet labelled" in l)
    assert md_idx < cant_tell_idx < remainder_idx


def test_summary_sampled_out_line_when_present():
    """A dedicated line renders when n_sampled_out > 0, distinct from 'not yet labelled'."""
    m = _tier_metrics()
    m["n_sampled_out"] = 4
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "Not sent (review sampling): 4" in text


def test_summary_sampled_out_line_absent_when_zero():
    m = _tier_metrics()
    m["n_sampled_out"] = 0
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "review sampling" not in text


def test_summary_sampled_out_line_absent_when_key_missing():
    """Old last_metrics dicts lack n_sampled_out entirely — must not crash or render the line."""
    m = _tier_metrics()  # no n_sampled_out key
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "review sampling" not in text


def test_summary_remainder_excludes_sampled_out():
    """'Not yet labelled' remainder must subtract n_sampled_out too, so
    unsent review-sampled rows don't misread as unlabelled."""
    # remainder = 42 - (2+0+38+2) = 0 -> line absent
    m = _tier_metrics(total=42, n_human=2, fp_human=0, n_claude=0, fp_claude=0, n_md=38, fp_md=0)
    m["n_sampled_out"] = 2
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "Not yet labelled" not in text

    # remainder = 42 - (2+0+38+1) = 1 -> line present with corrected count
    m2 = _tier_metrics(total=42, n_human=2, fp_human=0, n_claude=0, fp_claude=0, n_md=38, fp_md=0)
    m2["n_sampled_out"] = 1
    text2 = report.render_summary(metrics=m2, state={"paused": False}, active_experiment={})
    assert "Not yet labelled: 1" in text2


def test_summary_sampled_out_line_order():
    """Sampled-out line appears after the tier lines and before 'Not yet labelled'."""
    m = _tier_metrics(total=50, n_human=2, fp_human=0, n_claude=0, fp_claude=0, n_md=38, fp_md=0)
    m["n_sampled_out"] = 5
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    lines = text.splitlines()
    md_idx = next(i for i, l in enumerate(lines) if "MegaDetector" in l)
    sampled_idx = next(i for i, l in enumerate(lines) if "review sampling" in l)
    remainder_idx = next(i for i, l in enumerate(lines) if "Not yet labelled" in l)
    assert md_idx < sampled_idx < remainder_idx


def test_summary_backward_compat_missing_per_tier_keys():
    """Old metrics lacking n_*/fp_*_count keys render without crashing (.get defaults)."""
    m = {
        "date": "2026-06-10",
        "total_triggers": 5,
        "fp_trustworthy": True,
        # No n_human, n_claude, n_md, fp_*_count — old shape
    }
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "5 images captured" in text
    assert "You labelled 0" in text
    assert "Claude labelled 0" in text
    assert "MegaDetector" in text


def test_summary_privacy_gate_line_when_present():
    """HUMAN-status bursts nobody was shown get their own line (backlog #19)."""
    m = _tier_metrics()
    m["n_human_suppressed"] = 9
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "Not sent (privacy gate): 9" in text


def test_summary_privacy_gate_line_absent_when_zero_or_missing():
    m = _tier_metrics()
    m["n_human_suppressed"] = 0
    assert "privacy gate" not in report.render_summary(
        metrics=m, state={"paused": False}, active_experiment={}
    )
    m2 = _tier_metrics()  # key absent entirely (pre-backlog-#19 state file)
    assert "privacy gate" not in report.render_summary(
        metrics=m2, state={"paused": False}, active_experiment={}
    )


def test_summary_remainder_uses_n_unlabeled_when_present():
    """When metrics supplies n_unlabeled, the remainder is taken from it verbatim
    rather than re-derived by arithmetic (which double-subtracted sampled-out rows)."""
    m = _tier_metrics(total=22, n_human=0, fp_human=0, n_claude=3, fp_claude=2, n_md=0, fp_md=0)
    m["n_sampled_out"] = 2
    m["n_human_suppressed"] = 19
    m["n_unlabeled"] = 0
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "Not yet labelled" not in text
    assert "Not sent (privacy gate): 19" in text

    m2 = dict(m, n_unlabeled=4)
    text2 = report.render_summary(metrics=m2, state={"paused": False}, active_experiment={})
    assert "Not yet labelled: 4" in text2


# ---------------------------------------------------------------------------
# Backlog #38: person line in render_summary
# ---------------------------------------------------------------------------

def test_summary_person_line_when_present():
    """A dedicated line renders when n_person > 0, distinct from a false alarm."""
    m = _tier_metrics()
    m["n_person"] = 29
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "Person (not counted as a false alarm): 29" in text


def test_summary_person_line_absent_when_zero_or_missing():
    m = _tier_metrics()
    m["n_person"] = 0
    assert "Person (not counted" not in report.render_summary(
        metrics=m, state={"paused": False}, active_experiment={}
    )
    m2 = _tier_metrics()  # key absent entirely (backward compat, old last_metrics shape)
    assert "Person (not counted" not in report.render_summary(
        metrics=m2, state={"paused": False}, active_experiment={}
    )


def test_summary_remainder_fallback_excludes_person():
    """Legacy arithmetic fallback (no n_unlabeled key) must subtract n_person
    too, so person-labelled rows don't misread as unlabelled."""
    # remainder = 42 - (2+0+38+2) = 0 -> line absent
    m = _tier_metrics(total=42, n_human=2, fp_human=0, n_claude=0, fp_claude=0, n_md=38, fp_md=0)
    m["n_person"] = 2
    assert "n_unlabeled" not in m
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    assert "Not yet labelled" not in text

    # remainder = 42 - (2+0+38+1) = 1 -> line present with corrected count
    m2 = _tier_metrics(total=42, n_human=2, fp_human=0, n_claude=0, fp_claude=0, n_md=38, fp_md=0)
    m2["n_person"] = 1
    text2 = report.render_summary(metrics=m2, state={"paused": False}, active_experiment={})
    assert "Not yet labelled: 1" in text2


def test_summary_person_line_order():
    """Person line sits after the tier lines and before 'Not yet labelled'."""
    m = _tier_metrics(total=50, n_human=2, fp_human=0, n_claude=0, fp_claude=0, n_md=38, fp_md=0)
    m["n_person"] = 5
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    lines = text.splitlines()
    md_idx = next(i for i, l in enumerate(lines) if "MegaDetector" in l)
    person_idx = next(i for i, l in enumerate(lines) if "Person (not counted" in l)
    remainder_idx = next(i for i, l in enumerate(lines) if "Not yet labelled" in l)
    assert md_idx < person_idx < remainder_idx


def test_summary_privacy_gate_line_order():
    """Privacy-gate line sits after the tier lines and before 'Not yet labelled'."""
    m = _tier_metrics(total=50, n_human=2, fp_human=0, n_claude=0, fp_claude=0, n_md=38, fp_md=0)
    m["n_human_suppressed"] = 5
    m["n_unlabeled"] = 5
    text = report.render_summary(metrics=m, state={"paused": False}, active_experiment={})
    lines = text.splitlines()
    md_idx = next(i for i, l in enumerate(lines) if "MegaDetector" in l)
    priv_idx = next(i for i, l in enumerate(lines) if "privacy gate" in l)
    rem_idx = next(i for i, l in enumerate(lines) if "Not yet labelled" in l)
    assert md_idx < priv_idx < rem_idx


# ---------------------------------------------------------------------------
# Stale last_metrics (no_data night): don't replay yesterday's numbers
# ---------------------------------------------------------------------------

def test_summary_stale_metrics_renders_no_new_images_message():
    """last_metrics.date != current loop day -> stale message, no tier breakdown."""
    text = report.render_summary(
        metrics=_metrics(),  # date 2026-06-10
        state={"paused": False},
        active_experiment={"slug": "notification-gate-live", "status": "running"},
        current_loop_day="2026-06-11",
    )
    assert "No new images today" in text
    assert "2026-06-10" in text
    assert "images captured" not in text
    assert "You labelled" not in text
    assert "Active experiment: notification-gate-live [running]" in text


def test_summary_stale_metrics_paused_keeps_paused_line():
    text = report.render_summary(
        metrics=_metrics(), state={"paused": True}, active_experiment={},
        current_loop_day="2026-06-11",
    )
    assert "No new images today" in text
    assert "PAUSED" in text
    assert "Active experiment" not in text


def test_summary_fresh_metrics_unchanged_when_date_matches():
    text = report.render_summary(
        metrics=_metrics(), state={"paused": False}, active_experiment={},
        current_loop_day="2026-06-10",
    )
    assert "42 images captured" in text
    assert "No new images" not in text


def test_summary_post_midnight_tick_is_not_stale():
    # metrics stamps the calendar date; after midnight that is loop_day + 1.
    text = report.render_summary(
        metrics=_metrics(), state={"paused": False}, active_experiment={},
        current_loop_day="2026-06-09",
    )
    assert "42 images captured" in text
    assert "No new images" not in text


def test_summary_without_date_keeps_current_behaviour():
    m = _metrics()
    del m["date"]
    text = report.render_summary(
        metrics=m, state={"paused": False}, active_experiment={},
        current_loop_day="2026-06-11",
    )
    assert "42 images captured" in text


# ---------------------------------------------------------------------------
# Send retry: the verdict used to be lost silently on a transient ConnectError
# ---------------------------------------------------------------------------

def test_real_send_retries_failed_verdict_and_reports_it(tmp_path, monkeypatch):
    """A verdict send that fails once is retried; JSON reports verdict_sent."""
    import json
    state_path = _make_state(tmp_path, extra={"nightly_verdict": "Quiet night."})
    monkeypatch.setattr(report, "SEND_RETRY_DELAYS", (0.0, 0.0))
    results = iter([True, False, True])  # metrics ok, verdict fails then succeeds
    calls = []

    async def fake_send(text):
        calls.append(text)
        return next(results)

    monkeypatch.setattr(report, "send", fake_send)
    parsed = json.loads(_capture_main(monkeypatch, [
        "loop.report", "--mode", "summary", "--state", str(state_path),
    ]).strip())
    assert parsed["sent"] is True
    assert parsed["verdict_sent"] is True
    assert calls[1:] == ["Quiet night.", "Quiet night."]


def test_real_send_verdict_gives_up_after_retries(tmp_path, monkeypatch):
    """Exceptions and False results are retried, then verdict_sent is False."""
    import json
    state_path = _make_state(tmp_path, extra={"nightly_verdict": "Quiet night."})
    monkeypatch.setattr(report, "SEND_RETRY_DELAYS", (0.0, 0.0))
    calls = []

    async def fake_send(text):
        calls.append(text)
        if len(calls) == 1:
            return True
        raise RuntimeError("ConnectError")

    monkeypatch.setattr(report, "send", fake_send)
    parsed = json.loads(_capture_main(monkeypatch, [
        "loop.report", "--mode", "summary", "--state", str(state_path),
    ]).strip())
    assert parsed["sent"] is True
    assert parsed["verdict_sent"] is False
    assert len(calls) == 4  # 1 metrics + 3 verdict attempts


def test_real_send_no_verdict_reports_null(tmp_path, monkeypatch):
    import json
    state_path = _make_state(tmp_path)

    async def fake_send(text):
        return True

    monkeypatch.setattr(report, "send", fake_send)
    parsed = json.loads(_capture_main(monkeypatch, [
        "loop.report", "--mode", "summary", "--state", str(state_path),
    ]).strip())
    assert parsed["verdict_sent"] is None
