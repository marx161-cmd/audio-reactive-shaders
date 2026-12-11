"""director -- the shared beat-locked auto-camera for the orrery family (scope.md 2026-11-09 "DIRECTOR GENERALISED").

pose.py    quaternions + world-space poses (ctr, view, d, roll) and their interpolation
engine.py  the phase machine: beat clock, plan -> lead -> slide -> glide -> rest, readback resync, uniforms
align.py   the alignment-event solver (occultations, rows), any ephemeris with the orrery's body API
A shader's sim.py builds Director(eph, solver, cfg) and forwards setup()/step().
"""
