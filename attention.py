"""Decide whether speech heard during a call is meant for the assistant.

The decision is a pure function so the thresholds can be tuned and tested
without any model. Voiceprint similarity (cosine, 0..1) and loudness are
compared with the speaker that woke the assistant up.
"""
import os

import numpy as np


def _number(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


SAME = _number("SPEAKER_SAME", .55)        # clearly the same voice
MID = _number("SPEAKER_MID", .47)          # probably the same voice if the volume matches too
LOW = _number("SPEAKER_DIFFERENT", .35)    # clearly someone else
MIXED = _number("SPEAKER_MIXED", .20)      # utterance parts that disagree this much come from different people
VOLUME_DB = _number("VOLUME_TOLERANCE_DB", 9)
MIN_ENROLL_SECONDS = 1.2
CROWD_CHECK_SECONDS = 2.5
NOISY_EVENTS = {"BGM", "Applause"}
IGNORED_EVENTS = {"Cough", "Sneeze", "Laughter", "Breath", "Cry"}


class Profile:
    """Voice of the person who is talking with the assistant."""

    def __init__(self):
        self.vector = None
        self.db = None

    def similarity(self, vector):
        if self.vector is None or vector is None:
            return None
        return float(self.vector @ vector)

    def gap(self, db):
        return None if self.db is None else float(db - self.db)

    def update(self, vector, db, *, replace=False):
        if vector is None:
            return
        if self.vector is None or replace:
            self.vector, self.db = vector, db
            return
        mixed = .7 * self.vector + .3 * vector
        self.vector = mixed / np.linalg.norm(mixed)
        self.db = .7 * self.db + .3 * db


def decide(*, mode, active, sim, gap, named, noisy, garbled, seconds, mixed=None):
    """Return (verdict, reason). Verdict: addressed, other, unclear, classify or check."""
    if named:
        return "other", "named"
    if mode == "direct":
        return ("unclear", "noise") if noisy or garbled else ("addressed", "direct")
    near = sim is not None and (sim >= SAME or (sim >= MID and abs(gap or 0) <= VOLUME_DB))
    if near:
        return ("unclear", "garbled") if garbled else ("addressed", "voice")
    unsure = noisy or garbled
    if sim is not None and sim < LOW and not (unsure and active):
        return "other", "voice"
    if unsure:
        return ("unclear", "noise") if active or sim is not None else ("other", "noise")
    if sim is not None and seconds >= CROWD_CHECK_SECONDS:
        if mixed is None:
            return "check", ""
        if mixed:
            return "unclear", "crowd"
    return "classify", ""
