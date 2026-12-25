---
id: 45
slug: motion-threshold-400
status: active
validation: live   # env delta; replay stub
hypothesis: "MOTION_THRESHOLD=800 truncates the animal distribution: small/distant birds produce sub-800 foreground and never trigger. Halving it to 400 catches part of that tail at an acceptable FP/volume cost in winter's low-volume regime."
created: 2026-12-25
promoted_from: "timelapse FN audit 2026-12-25: first direct sub-threshold animal FNs"
confidence: medium   # FN evidence is direct (2 birds, frames inspected) + corpus truncation shape; FP cost below 800 is extrapolated, not measured
delta: {"MOTION_THRESHOLD": 400}   # was 800 (.env, human-set); now loop-managed via deployed_config.env
commit: none   # env-only
restart_at: 2026-12-26T03:25+01:00
---

## Evidence

**Direct FN (timelapse audit 2026-12-25, frames inspected):**
- 11:15:48–11:17:49: a **magpie** walks across the lawn for ~2 min (seen in 6 timelapse frames, path x 0.12 → 0.09 → 0.64 → 0.62,
  y ≈ 0.5–0.65). No trigger (nearest trigger 6054 at 13:32). Crude median-diff blob 180–350 px (640×480), split into 2–3 components.
  Part of the visit is outside the central region (x<0.1), but at 11:17:29/49 the bird is central, so the central-region rule does not
  explain the whole miss. The motion area is the likely cause.
- 09:35:43: a dark bird (likely a blackbird) at (0.50, 0.62), one frame, blob ~100 px. No trigger.
- Cross-check, same crude metric: this week's TRIGGERED birds (6047 12-22, 6050 12-23) measure 570–950 px. The two missed birds sit clearly below.
- Cooldown, warm-up and night are all ruled out: the camera has been up since 12-19, there was no trigger within 1 h, and both times are in daylight. Non-trigger frames
  log `motion_area=0` by construction (motion_detector returns 0 on the no-detection path), so the "Monitoring..." log carries no information here.

**Corpus truncation (all human-labelled rows):** the animal motion_area histogram peaks AT the floor:
[800,900) 97 · [900,1000) 50 · [1000,1200) 93 · [1200,1600) 77 · … (n=356). FP: 187 · 127 · 167 · 130 · … (n=844).
Since 10-01 the floor bin holds 43 animals vs 37 FP, so the animal:FP ratio at the floor is ≥1 in the current scene regime.
The density is highest at the cut, which means part of the animal tail is below it (the JOURNAL already noted on 09-04 that "animals sit exactly on the floor").

## Decision

Guardrails: slot empty (no active experiment); not paused; no feedback freeze (last human label 12-24); in BOUNDS (200–8000).
FN-veto N/A: lowering the threshold only adds triggers, it cannot remove one. Volume guard is the live risk. Winter volume is ~2–3/day vs a 27/night baseline,
so a several-fold rise stays far below explosion, and this is the cheapest season to measure the [400,800) band.
OFAT: one parameter, halved. MOTION_MIN_CONTOUR_AREA (50), CONSECUTIVE_REQUIRED (2) and the central region are unchanged.
Note: 400 may still miss the magpie (its crude-metric blob is ~350). The value of this step is to MEASURE the band [400,800) for animal:FP
ratio, which has never been observed.

## Prediction / exit criteria (observe ≥14 daylight days, to ~2027-01-09)

- Deploy check: camera restarted 12-26 ~03:30 (systemctl); new rows with motion_area in [400,800) appear.
- Prediction: triggers rise to ~4–8/day; the [400,800) band carries animals at a ratio of at least ~1 animal : 2 FP (human labels).
- KEEP if the band yields ≥1 human-confirmed animal visit that would otherwise have been missed, and volume stays < baseline (27/day).
- ROLLBACK to 800 on a volume explosion (≥27/day on 2 days), a feedback-starved freeze caused by ping fatigue, `/rollback`,
  or if the band is ≥90% FP with 0 animals after 14 days.
- Step to 300 only if the band shows animals ≥ FP AND the timelapse audit still finds sub-400 birds.
- Spring re-check: foliage and wind volume rise in March–April. Re-measure the band's FP share then, even if kept.

## Observations
