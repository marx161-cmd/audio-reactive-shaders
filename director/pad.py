"""director/pad.py -- the d-pad as CLICKS, merged across the two namespaces (2026-11-14).

The renderer merges the phone / Easy Effects remote (widgets named xb_*, arriving through pad.json) into the same
u_xb_* the controller's hat drives, so a shader maps Xbox ONCE (scope.md 2026-11-01 "ONE INPUT MAP"). Sims do not
get that merge -- inputs["xb"] is gamepad.json as-is, {} when the controller is gone, and the remote's presses only
exist as inputs["pad_press"] impulses by widget id -- so this module rebuilds the merge CPU side, for sims.

The remote's buttons are press COUNTERS (bin/droidpad-shader-bridge derived.trigger), which the renderer diffs into
one-frame impulses, so they are already edges. The controller's hat is a HELD direction (x negated right), so its
edge is tracked here, in api.state. Returns (left, right) click counts for this frame -- 0, 1, or 2 when the two
surfaces were both pressed in the same frame.
"""


def dpad(api):
    s = api.state
    press = api.inputs.get("pad_press") or {}
    left = float(press.get("xb_left", 0.0) or 0.0)
    right = float(press.get("xb_right", 0.0) or 0.0)
    hat = (api.inputs.get("xb") or {}).get("hat") or (0.0, 0.0)
    hx = float(hat[0]) if len(hat) > 0 else 0.0
    hl, hr = (1 if hx < -0.5 else 0), (1 if hx > 0.5 else 0)
    pl, pr = s.get("pad_dpad_prev", (0, 0))
    if hl and not pl:
        left += 1.0
    if hr and not pr:
        right += 1.0
    s["pad_dpad_prev"] = (hl, hr)
    return left, right
