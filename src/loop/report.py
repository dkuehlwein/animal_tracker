"""Build + send the Telegram daily summary (FP+FN) and heartbeat.

Send-only: reuses NotificationService (no getUpdates → no conflict with the
feedback sidecar). The daily summary IS the deadman ping; render_heartbeat is the
terse fallback for no-op resume ticks. /pause and /rollback are handled by the
feedback sidecar, not here.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

def latest_journal_entry(journal_path: str | Path) -> str | None:
    """Return the last top-level bullet entry from JOURNAL.md, or None.

    A top-level entry line starts with ``- `` at column 0.  Continuation
    lines (indented or blank within a block) are collected until the next
    top-level bullet or EOF.  Returns the raw block text, trimmed of leading/
    trailing whitespace, or ``None`` if the file is missing or has no bullets.
    """
    path = Path(journal_path)
    if not path.exists():
        return None

    lines = path.read_text(encoding="utf-8").splitlines()

    last_entry_lines: list[str] = []
    current: list[str] = []

    for line in lines:
        if line.startswith("- "):
            # Start of a new top-level entry — save previous block, open new one.
            last_entry_lines = current
            current = [line]
        elif current:
            # Continuation of the current top-level entry.
            current.append(line)
        # Lines before the first bullet (header prose) are ignored.

    # After the loop `current` holds the last started entry (or [] if none).
    if current:
        last_entry_lines = current

    if not last_entry_lines:
        return None

    text = "\n".join(last_entry_lines).strip()
    return text if text else None


def _experiment_line(active_experiment: dict, paused: bool) -> str | None:
    """Trailing "Active experiment" line; None when paused."""
    if active_experiment and not paused:
        return (
            f"Active experiment: {active_experiment['slug']} "
            f"[{active_experiment['status']}]"
        )
    if not paused:
        return "Active experiment: none"
    return None


def render_summary(
    metrics: dict,
    state: dict,
    active_experiment: dict,
    current_loop_day: str | None = None,
) -> str:
    """Daily summary: per-tier labelling breakdown. Plain English, no CI/jargon.

    When current_loop_day is given and last_metrics.date is older than it, the
    night had no new detections (loop.metrics returns no_data and leaves
    last_metrics untouched), so render a short stale message instead of
    replaying the previous night's numbers as tonight's.
    """
    paused = bool(state.get("paused", False))
    total = metrics.get("total_triggers", 0)

    metrics_date = metrics.get("date")
    # "<" not "!=": metrics stamps the calendar date, so a post-midnight tick
    # writes loop_day + 1, which is fresh, not stale.
    if current_loop_day and metrics_date and metrics_date < current_loop_day:
        lines = [f"🦊 No new images today (last capture report: {metrics_date})."]
        if paused:
            lines.append("⏸️ PAUSED — tuning frozen until resumed")
        exp_line = _experiment_line(active_experiment, paused)
        if exp_line:
            lines.append(exp_line)
        return "\n".join(lines)

    lines = [f"🦊 Last night: {total} images captured."]

    if paused:
        lines.append("⏸️ PAUSED — tuning frozen until resumed")

    # Alert when FP rate is untrustworthy due to high error rate.
    # fp_trustworthy may be absent in old state.json shapes — default to True.
    fp_trustworthy = metrics.get("fp_trustworthy", True)
    if not fp_trustworthy:
        error_rate = metrics.get("error_rate", 0.0)
        error_count = metrics.get("error_count", "?")
        lines.append(
            f"⚠️ FP rate UNTRUSTWORTHY this period — "
            f"error_rate {error_rate:.0%} ({error_count}/{metrics.get('total_triggers', '?')})"
        )

    # Per-tier lines — backward-compat: .get defaults to 0 for old metrics shapes.
    n_human = metrics.get("n_human", 0)
    fp_human = metrics.get("fp_human_count", 0)
    n_claude = metrics.get("n_claude", 0)
    fp_claude = metrics.get("fp_claude_count", 0)
    n_md = metrics.get("n_md", 0)
    fp_md = metrics.get("fp_md_count", 0)

    def _tier_line(label: str, n: int, fp: int) -> str:
        if n == 0:
            return f"• {label} 0"
        alarm_word = "false alarm" if fp == 1 else "false alarms"
        return f"• {label} {n} — {fp} {alarm_word}"

    lines.append(_tier_line("You labelled", n_human, fp_human))
    lines.append(_tier_line("Claude labelled", n_claude, fp_claude))

    # MegaDetector always tagged (auto, unverified).
    lines.append(_tier_line("MegaDetector (auto, unverified):", n_md, fp_md))

    # Human "can't tell" (unusable image) verdicts — someone looked, the
    # image just wasn't usable. Surfaced distinctly so it doesn't read as
    # "nobody looked at these" in the remainder line below.
    n_cant_tell = metrics.get("n_cant_tell", 0)
    if n_cant_tell > 0:
        lines.append(f"• Can't tell (unusable image): {n_cant_tell}")

    # Person-labelled rows (backlog #38, 2026-09-24): a person trigger is
    # neither a false alarm nor a wildlife detection — the privacy gate
    # handles it on its own path — so it's excluded from fp_rate's
    # denominator (metrics.compute_metrics) and surfaced here distinctly,
    # same treatment as cant_tell above, so a person-heavy night (e.g.
    # 2026-09-23's 29 person / 3 false_positive night) doesn't read as
    # either "unlabelled" or as diluting the false-alarm rate.
    n_person = metrics.get("n_person", 0)
    if n_person > 0:
        lines.append(f"• Person (not counted as a false alarm): {n_person}")

    # REVIEW-sampling gate (wildlife_system.is_review_sampled_out): these
    # review-class rows were muted for notification-volume reasons only and
    # never reached Telegram, so no human ever saw them to label. Surfaced
    # distinctly, same as cant_tell above, so they don't read as "nobody
    # looked at these" in the remainder line below — they were never sent,
    # not skipped.
    n_sampled_out = metrics.get("n_sampled_out", 0)
    if n_sampled_out > 0:
        lines.append(f"• Not sent (review sampling): {n_sampled_out}")

    # Human/privacy gate: HUMAN-status bursts are suppressed entirely
    # (suppress_human_alerts=true), so nobody was ever shown them either.
    # Same treatment as the sampling line above.
    n_human_suppressed = metrics.get("n_human_suppressed", 0)
    if n_human_suppressed > 0:
        lines.append(f"• Not sent (privacy gate): {n_human_suppressed}")

    # Remainder: images not yet labelled by any tier (cant_tell rows were
    # labelled — just unusable — person rows were labelled — just not a false
    # alarm — and sampled-out / privacy-gated rows were never sent for a
    # human to label — so all are excluded here too). metrics.compute_metrics
    # counts this directly when available (n_unlabeled already excludes
    # person rows, since a person-labelled row carries a tier label and so
    # fails compute_metrics's own _unlabeled() check); the arithmetic
    # fallback is for last_metrics dicts written before backlog #19
    # (2026-09-07), which lack the key — n_person must be added to it too
    # (backlog #38) or a person-heavy night would double-count those rows
    # into this remainder despite them having a real tier label.
    if "n_unlabeled" in metrics:
        remainder = metrics["n_unlabeled"]
    else:
        remainder = total - (
            n_human + n_claude + n_md + n_cant_tell + n_person + n_sampled_out
        )
    if remainder > 0:
        lines.append(f"• Not yet labelled: {remainder}")

    exp_line = _experiment_line(active_experiment, paused)
    if exp_line:
        lines.append(exp_line)

    return "\n".join(lines)


def render_heartbeat(last_tick_iso: str) -> str:
    """Terse 'alive' ping for a no-op resume tick (no full summary)."""
    return f"💓 Wildlife loop alive, last tick OK @ {last_tick_iso}"


async def send(text: str) -> bool:
    """Send `text` to the configured Telegram chat via NotificationService."""
    from config import Config
    from notification_service import NotificationService

    service = NotificationService(Config())
    return await service.send_text_message(text)


# Back-off between Telegram send attempts. The nightly report lands right on
# wlan0's daily ~18:01 DHCP renew, and NotificationService returns False (it
# does not raise) on httpx.ConnectError, so a single attempt silently lost the
# verdict on 2 of 3 nights (2026-12-21, 2026-12-23). A failed connect delivered
# nothing, so retrying it cannot duplicate.
SEND_RETRY_DELAYS: tuple[float, ...] = (15.0, 45.0)


def send_with_retry(text: str) -> bool:
    """Send `text`, retrying after each delay in SEND_RETRY_DELAYS on failure."""
    import time

    for delay in (0.0, *SEND_RETRY_DELAYS):
        if delay:
            time.sleep(delay)
        try:
            if asyncio.run(send(text)):
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def main() -> None:
    import argparse
    from loop import state as state_mod

    parser = argparse.ArgumentParser(description="Send the loop's Telegram report")
    parser.add_argument("--mode", choices=["summary", "heartbeat"], default="summary")
    parser.add_argument("--state", default="experiments/state.json")
    parser.add_argument("--last-tick", default="")
    parser.add_argument(
        "--no-send", "--dry-run",
        dest="no_send",
        action="store_true",
        default=False,
        help="Render the report text and print it to stdout; do NOT call Telegram.",
    )
    args = parser.parse_args()
    try:
        st = state_mod.load_state(args.state)
        if args.mode == "heartbeat":
            text = render_heartbeat(args.last_tick)
            if args.no_send:
                print(json.dumps({"sent": False, "mode": args.mode, "rendered": text}))
            else:
                ok = asyncio.run(send(text))
                print(json.dumps({"sent": ok, "mode": args.mode}))
            return

        # --- summary mode ---
        metrics = st.get("last_metrics")
        if metrics is None:
            raise RuntimeError("state.json has no last_metrics to report")
        # Tuples were serialised to lists in state.json; restore CI shape if present
        # (old state shapes have fp_ci/fn_ci; new per-tier shapes may not).
        metrics = dict(metrics)
        if "fp_ci" in metrics:
            metrics["fp_ci"] = tuple(metrics["fp_ci"])
        if metrics.get("fn_ci") is not None:
            metrics["fn_ci"] = tuple(metrics["fn_ci"])
        active_id = st.get("active_experiment_id")
        active = next(
            (e for e in st.get("backlog", []) if e.get("id") == active_id), {}
        )
        text = render_summary(
            metrics, st, active, current_loop_day=state_mod.loop_day()
        )

        # Read the agent's plain-English verdict (may be absent in older state shapes).
        verdict = st.get("nightly_verdict") or None  # treat empty string as absent

        if args.no_send:
            print(json.dumps({
                "sent": False,
                "mode": args.mode,
                "rendered": text,
                "nightly_verdict": verdict,
            }))
        else:
            ok = send_with_retry(text)
            verdict_sent = send_with_retry(verdict) if verdict else None
            print(json.dumps(
                {"sent": ok, "verdict_sent": verdict_sent, "mode": args.mode}
            ))
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"error": str(e)}))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
