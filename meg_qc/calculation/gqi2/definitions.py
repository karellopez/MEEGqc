"""What GQI 2 is made of (plan section 9): its families, the two groups they
form, the measures each family is scored by, the modalities each family
applies to, and the words its outputs use. Pure data: no module of MEEGqc is
imported here.

GQI 2 is a QC product computed from QA-type measurements (9.0): each family
is measured in a unit that means the same on every system, site, duration,
channel count and sampling rate (percent of channels, percent of time, dB
above the recording's own background, percent of a channel's variance), and
the decision is made once, in the family's two anchors (9.6c).
"""
from __future__ import annotations

from typing import Dict, Tuple

#: The version of the family measures' definitions, stored with them: a
#: change in how a family is measured raises it.
MEASURES_VERSION = 1
#: The GQI version these measures and this scoring make.
GQI_VERSION = 2

#: The families, in the order every output lists them.
FAMILIES: Tuple[str, ...] = ("channels", "segments", "line_noise", "cardiac", "ocular", "muscle",
                             "head_motion")
#: How the families read.
FAMILY_NAMES: Dict[str, str] = {
    "channels": "Channels", "segments": "Segments", "line_noise": "Line noise", "cardiac": "Cardiac",
    "ocular": "Ocular", "muscle": "Muscle", "head_motion": "Head motion",
}
#: The two groups shown beside the whole score (9.6b); a group's score is
#: made of its families only.
GROUPS: Dict[str, Tuple[str, ...]] = {
    "signal_integrity": ("channels", "segments", "line_noise"),
    "physiological_artifacts": ("cardiac", "ocular", "muscle", "head_motion"),
}
GROUP_NAMES: Dict[str, str] = {"signal_integrity": "Signal integrity",
                               "physiological_artifacts": "Physiological artifacts"}
#: The families of each modality's definition: head motion is a MEG family
#: (cHPI); on EEG it is not part of the definition, neither scored nor missing.
DEFINITION: Dict[str, Tuple[str, ...]] = {
    "meg": FAMILIES,
    "eeg": tuple(f for f in FAMILIES if f != "head_motion"),
}
#: The measures each family is scored by: each its two anchors; a family of
#: two measures scores their geometric mean (line noise: its typical level
#: and its extent, 9.4).
SCORED: Dict[str, Tuple[str, ...]] = {
    "channels": ("channels",),
    "segments": ("segments",),
    "line_noise": ("line_noise", "line_noise_extent"),
    "cardiac": ("cardiac",),
    "ocular": ("ocular",),
    "muscle": ("muscle",),
    "head_motion": ("head_motion",),
}
#: Every scored measure, in order.
MEASURES: Tuple[str, ...] = tuple(m for family in FAMILIES for m in SCORED[family])
#: Each scored measure's unit (lower is better for every one).
UNITS: Dict[str, str] = {
    "channels": "percent of channels",
    "segments": "percent of time",
    "line_noise": "dB above the background",
    "line_noise_extent": "percent of channel-segments",
    "cardiac": "percent of variance",
    "ocular": "percent of variance",
    "muscle": "percent of time",
    "head_motion": "percent of time",
}

#: The columns GQI 2's measures have in its tables (an attempt's GQI 2
#: table, and with ``gqi2_`` before them the dataset's DatasetRecordings):
#: each scored measure's, named by its unit (dB of power above the
#: background is the same number as of the amplitude).
MEASURE_COLUMNS: Dict[str, str] = {
    "channels": "channels_percent", "segments": "segments_percent", "line_noise": "line_noise_level_db",
    "line_noise_extent": "line_noise_extent_percent", "cardiac": "cardiac_percent", "ocular": "ocular_percent",
    "muscle": "muscle_percent", "head_motion": "head_motion_percent",
}
#: Each channel type's own columns: (family, the type record's key, the
#: column's ending; the column is ``<family>_<type>_<ending>``).
TYPE_COLUMNS: Tuple[Tuple[str, str, str], ...] = (
    ("channels", "percent", "percent"), ("channels", "percent_flat", "flat_percent"),
    ("channels", "percent_unusually_variable", "unusually_variable_percent"),
    ("segments", "percent", "percent"), ("line_noise", "level_db", "level_db"),
    ("line_noise", "extent_percent", "extent_percent"), ("cardiac", "percent", "percent"),
    ("ocular", "percent", "percent"),
)
#: Single values of a family's record in the tables: (family, key, column).
EXTRA_COLUMNS: Tuple[Tuple[str, str, str], ...] = (
    ("line_noise", "line_frequency", "line_frequency_hz"),
    ("cardiac", "reference_source", "cardiac_reference_source"),
    ("ocular", "reference_source", "ocular_reference_source"),
    ("ocular", "blink_time_percent", "ocular_blink_time_percent"),
    ("muscle", "seconds", "muscle_seconds"),
    ("head_motion", "max_displacement_mm", "head_motion_max_displacement_mm"),
    ("head_motion", "fd_mean_mm", "head_motion_fd_mean_mm"),
)

#: A family's status in a recording.
MEASURED = "measured"
#: Applicable but not computed (its metric off or failed, no reference, no
#: cHPI): never scored as perfect (9.6).
MISSING = "missing"
#: Measured, but the settings leave it out (a synthetic ECG or EOG reference
#: with ``exclude_synthetic_references``): scored as a missing family.
LEFT_OUT = "left_out"
#: Not part of the recording's modality's definition (head motion on EEG).
NOT_APPLICABLE = "not_applicable"
STATUSES = (MEASURED, MISSING, LEFT_OUT, NOT_APPLICABLE)

#: The channel types GQI 2 measures, in the order its outputs list them.
CHANNEL_TYPES: Tuple[str, ...] = ("mag", "grad", "eeg")

#: The band each physiological artifact's share of a channel's variance is
#: measured in: the band MNE finds the artifact's events in
#: (mne.preprocessing.find_ecg_events 5 to 35 Hz, find_eog_events 1 to 10 Hz).
ARTIFACT_BANDS: Dict[str, Tuple[float, float]] = {"cardiac": (5.0, 35.0), "ocular": (1.0, 10.0)}
#: The window around each event an artifact is averaged over (seconds): a
#: heartbeat's P wave to its T wave, a blink's rise and return.
ARTIFACT_WINDOWS: Dict[str, Tuple[float, float]] = {"cardiac": (-0.2, 0.4), "ocular": (-0.2, 0.4)}
#: How many draws of random event times the share is debiased by.
RANDOM_DRAWS = 5
#: Fewer events than this and no share is measured (an average of a handful
#: of events is mostly noise).
MIN_EVENTS = 5

#: The line noise spectra's resolution (Hz): Welch's windows of 1 / it
#: seconds, half overlapping. Fixed, so that a line's dB above the background
#: means the same at every sampling rate.
LINE_RESOLUTION = 0.5
#: A peak is the strongest bin within this of its frequency (Hz).
PEAK_HALF_WIDTH = 0.5
#: The background is fitted on the bins this far from the frequency (Hz).
FLANK = (2.0, 5.0)
#: Bins this near another frequency measured (or a cHPI coil's) are left out
#: of a background (Hz).
FLANK_GUARD = 1.0

#: A run of a channel's identical consecutive samples this long (seconds, at
#: least :data:`STUCK_MIN_SAMPLES`) in the recording as recorded is a stuck
#: or saturated stretch: an analog signal sampled with its noise never repeats
#: a value for that long.
STUCK_MIN_SECONDS = 0.05
STUCK_MIN_SAMPLES = 5
#: A channel type needs this many working channels before "many of them at
#: once" can lose a segment: a MEG recording's few EEG-typed channels (often
#: EOG and ECG leads) would otherwise lose every blink.
MIN_CHANNELS_AT_ONCE = 8
#: The headline's time grid (seconds).
GRID_STEP = 0.1

#: The settings of ``[GlobalQualityIndex]`` the family measures are computed
#: with at calculation (and stored with them), with their defaults (a
#: settings file of 1.2.0 and earlier has none of them).
MEASURE_SETTINGS: Dict[str, object] = {
    # Channels: a channel is unusually variable when its robust amplitude
    # as analyzed (the median over the segments of its interquartile range
    # scaled to a standard deviation) is this many robust standard deviations
    # (1.4826 MAD) above the median of its type's channels not flat: PREP's
    # deviation criterion (Bigdely-Shamlo et al. 2015).
    "channel_outlier_k": 5.0,
    # Channels: a channel is flat when its robust amplitude as recorded
    # (before reference and filters) is below the floor of what it measures
    # (a third of the quietest sensors' own noise over 10 Hz of bandwidth):
    # magnetic field in tesla (magnetometers, CTF's axial gradiometers), field
    # gradient in tesla per meter (planar gradiometers), EEG in volts; or when
    # its samples repeat the previous one more than half of the time.
    "flat_floor_field": 1e-14,
    "flat_floor_gradient": 1e-12,
    "flat_floor_eeg": 1e-7,
    # Segments: their length (seconds).
    "segment_length": 2.0,
    # Segments: a channel is unusually variable (or flat) in a segment when
    # its STD there is this many times above (or below) its median segment's.
    "segment_variable_ratio": 3.0,
    # Segments: ... and a segment is lost when at least this percent of a
    # type's channels are so at once.
    "segment_channel_share": 50.0,
    # Segments: a jump: a sample-to-sample step this many times the
    # channel's median segment's largest step.
    "jump_ratio": 10.0,
    # Line noise: the length of the pieces its spectra are measured on (seconds).
    "line_noise_segment_length": 10.0,
    # Line noise: a channel-segment is contaminated above this (dB above the
    # background): the extent counts them.
    "line_noise_threshold_db": 10.0,
    # Line noise: other frequencies of the environment to measure (Hz).
    "environmental_frequencies": (),
}
#: ``[GlobalQualityIndex] missing``: what a missing family counts as.
MISSING_RULES = ("typical", "ignore")
#: ``[GlobalQualityIndex] version``: which GQI the reports show as the GQI.
VERSIONS = (1, 2)
