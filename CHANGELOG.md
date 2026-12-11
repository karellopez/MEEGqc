# Changelog

What changed in MEEGqc, newest first. Each entry says what a user notices and, for a fix,
what was wrong before. Releases before 1.2.0 are described on the documentation's
Updates page.

## Unreleased

### Fixed

- GQI 2's Ocular family of a recording whose EOG channels carry no blinks is missing, and says why: "no EOG channel
  carries blinks: the peaks found on the EOG are not blinks". The EOG measure keeps such a channel's peaks for
  inspection, and the family measured them as blinks (a synthetic recording with peaks of 0.2 µV: 7.40 % of the
  variance "explained by blinks", and their intervals taken from the usable time). The BIDS layout's events file and
  GQI 2 now read the EOG reference by one rule. Every recording of the test datasets without blinks found no peak at
  all, so no stored value moves.
- Two lines of the calculation's log name the settings as the settings file names them: "Using the settings file:
  <path>" (it said "Using config file"), and, for a subject with MEG and EEG files, "[GENERAL] ch_types names both
  MEG and EEG channels: processing all files." and "Set [GENERAL] ch_types = eeg in the settings file to process EEG
  instead." (they said "Config requests" and "in config").
- A recording with none of the channel types `[GENERAL] ch_types` names (an EEG recording analyzed with `ch_types
  = mag, grad`, a MEG recording without EEG with `ch_types = eeg`) is computed without a failure, and every
  measure says it measured nothing: "Peak-to-peak amplitude not measured: the recording has none of the channel
  types [GENERAL] ch_types names.", and so for STD, PSD, muscle artifacts and drift. The peak-to-peak measure failed
  (UnboundLocalError), the drift failed (MNE refused to read no channel), GQI 2's family measures failed as a whole
  on a MEG recording, the muscle measure said the recording had no magnetometers, gradiometers or EEG channels at
  all, and STD and PSD said nothing. The ECG and EOG still analyze the recording's reference and say that no
  channel is ranked against it; GQI 2's families of channels are missing with that reason, and the usable share of
  the recording's time is unknown, not 100 %. Head motion reads no channel of those types and is unchanged.
- An EOG channel whose peaks are not blinks (peaks of 0.2 µV, "too small for blinks") but whose mean
  has the shape of a blink no longer makes the EOG measure fail (AttributeError): no EOG channel carries blinks, so
  the channel is shown for inspection, no channel is ranked, and MEGnet stands in where its settings ask
  ("No recorded EOG channel carries blinks."). The record lists `eog_without_blinks` in `reference_problems`, also
  where no EOG channel carries blinks otherwise (it listed nothing for channels without a blink-shaped peak); GQI
  1's values do not move (it does not count the new code).
- The note of a recording that could not be epoched names the settings as the settings file names them:
  "2) naming the stimulus channel in [Epoching] stim_channel, 3) a different event duration in [Epoching]
  event_dur"; it said "in the config file" twice.
- The app's settings editor takes a decimal for every setting the settings file declares as a decimal number
  ("l_freq (int or float)", the GQI 2 weights, `channel_outlier_k`, `segment_length`, `epoch_tmax`, ...), whatever
  its value: a whole value (`l_freq = 1` or `0` in a user's settings file) gave a box of whole numbers, so 0.1 could
  not be typed. A setting declared a whole number keeps its box of whole numbers, and a blank `h_freq` (no low-pass
  filter) stays blank.
- A recording none of whose channels the calculation measured (none of the channel types `[GENERAL] ch_types`
  names: an EEG recording with `ch_types = mag, grad`) shows, at every report level, what the calculation noted
  where the measure's figures would be ("STD not measured: the recording has none of the channel types [GENERAL]
  ch_types names."), and no figure, number or flag of a type it did not measure. Its channels are in the tables
  without a value, and the reports counted them as measured: "0 of 129 channels noisy by STD", maps and numbers of
  no value, the PSD's "The calculation found no noise peak", the recording's quality metrics "ptp, std". The subject
  report has no channel switch when no type was measured, its What to look at says there is nothing to rank, and
  its Muscle page says what the calculation noted; a GQI measure the recording has no value of reads "not measured"
  (it read "None").
- The dataset and multi-dataset reports name, beside a measure's distribution, the recordings without a value of
  it and what the calculation noted of each (a recording too short for drift, a recording none of whose channels
  was measured, a reference against which no channel is ranked); a page without any value says what the
  calculation noted of every recording, for every measure (it did for ECG and EOG only).
- A recording whose recorded EOG channels carry no blinks (its record's `eog_without_blinks`) is said so from the
  record: in the subject report's EOG reference card, in the dataset report's references (with the recordings) and
  in the multi-dataset report's (counted by dataset): "No recorded EOG channel carries blinks: the peaks found on
  each are not blinks (...)".
- Every line of what the calculation noted is in the reports. An ECG or EOG reference card showed the first ten
  lines of the calculation's notes, the Overview's notes and a measure's note card the first twelve, and said
  nothing of the rest (MOUS A2004's ECG notes hold twelve lines: that EEG060 is not ranked against the mean
  heartbeat, and why MEGnet gave no ECG reference, were left out). A note of more than twelve lines shows its first
  ten and folds the rest under a line saying how many more ("3 more lines"), opened with a click in Dashboard and
  always open in Read mode and in print.
- A subject's metric log is named by its modality, as its reports are: an EEG subject's was named
  `sub-X_desc-MetricLog_meg.json` (and `.txt`) in its `eeg` folder. One written under the old name is still read as
  the subject's EEG log, and the next build of the subject's reports replaces it; in the BIDS layout the names were
  right already.
- A hover label of a figure no longer stays on a dataset report's Overview after the window is resized: the label a
  pointer had left on a summary strip (a box's quartile, a recording's value) was drawn again where its point no
  longer was, over the axis title.
- `--config_per_dataset ::settings.ini` (an entry naming no dataset) is refused with a sentence naming the entry
  ("The --config_per_dataset entry "::settings.ini" names no dataset: give it as
  <dataset_path>::<path/to/settings.ini>."); it gave the current folder, ".", those settings. `--subs_per_dataset`
  and an entry naming no settings file say the entry too.
- A head motion table without its framewise displacement threshold (`fd_threshold_mm`, which the calculation always
  writes; outputs of other versions or layouts may lack it) no longer stops the summaries with an error: no share of
  seconds above a threshold is counted, and the subject report's head motion results say why ("Not counted: the
  head motion table holds no framewise displacement threshold (its column fd_threshold_mm)"). A threshold column
  holding no number is read the same way; it was taken as 1 mm. A table without framewise displacement (`fd`) gives
  no mean framewise displacement either, where it stopped with an error.
- The note naming the channels typed from `channels.tsv`, or by their names where `channels.tsv` gives no type
  (n/a), names every channel, grouped by the type each became ("ecg (EKG1, EKG2); emg (Chin1, LLeg); misc (DC1,
  ...)"). It named ten and ended in "...", so the reports, which show it, never said the rest (ds007347 sub-005
  types 70 channels by their names).
- A recording that lacks a channel type `[GENERAL] ch_types` names, while another type it names is analyzed, says
  nothing of it. A MEG recording without EEG channels said "There are no EEG channels in this data set: check
  parameter ch_types in config file. Analysis will be done for: magnetometers, gradiometers.", as if it were a
  mistake: the default names all three types so that one settings file serves MEG and EEG datasets, a missing type
  is ordinary (a CTF system has no planar gradiometers), and MEEGqc reads a settings file, not a config file. A
  recording with none of the types named says so in one sentence that names the setting and every type ("The
  recording has none of the channel types [GENERAL] ch_types names (magnetometers, gradiometers): none of its
  channels is analyzed."); before, only the last type looked at was named.
- An ECG reconstructed from magnetometers that are flat is said to hold no heartbeat ("No heartbeat: the
  magnetometers it is reconstructed from are flat (their average does not vary), so it holds only the rounding of
  the filter; its peaks, breaks and bursts are not judged."), and no heartbeat is counted on it. Held at one value
  other than zero they gave an ECG made of the rounding of MNE's filter, whose "peaks" were counted as heartbeats
  and judged by the three conditions: the verdict (bad) was right, the words were those of peaks. The ECG's text
  names the channels MNE reconstructs it from: the gradiometers where MEEGqc types a CTF system's axial gradiometers
  so (MOUS, ds000247 and ds_007353 without a usable ECG lead: "The ECG is reconstructed from the gradiometers.") or a
  recording has no magnetometers; it said magnetometers whatever they were.
- An EDF (or BDF, GDF) recording whose channels have different rates, analyzed cropped, has its slower channels in
  place. MNE upsamples them to the fastest rate in each read, and a read that does not start and end at a data
  record placed them wrongly: ds_007181's 120 s (its EEG at 256 Hz beside one channel at 1,024 Hz) held 121 s of
  its EEG squeezed into 120 s, 0.98 s late at the end, and every EEG value of ds_007181's light runs was measured
  on that. The crop, and GQI 2's reads of the recording as recorded, are read from whole records with 5 s more on
  each side, cut off again (MNE's upsampling rings at the ends of a read). Every EEG value of ds_007181 moves: GQI 1
  75.87 to 76.10 and 77.16 to 78.69, GQI 2 86.72 to 86.67 and 71.93 to 77.80 (sub-04's ocular family is measured
  now; it was missing), the median STD 1.149e-05 to 1.152e-05 V; a recording analyzed whole is unchanged.
- A channel whose average over the heartbeats or blinks is flat, in a channel type whose other channels vary, is no
  longer ranked with a correlation of NaN: it has none (Pearson's r divides by its spread). It is left out of the
  ranking's `details`, a new key `not_ranked` beside them names it and says why, and the recording's notes and the
  log say so ("EEG060 is not ranked against the mean ECG wave: flat at the heartbeats ..."). The other channels are
  ranked exactly as before. The simple metrics held `[NaN, NaN]` for it, NaN in a JSON file. GQI 1's ECG and EOG
  percentages counted it among the channels (never among the contaminated ones) and now count the ranked channels:
  MOUS's EEG channels 2 of 8 (25.0 %) are 2 of 7 (28.6 %), GQI 1 65.69 to 65.51 (A2004 rest), 65.32 to 65.14 (V1028
  rest), 79.52 to 79.35 (V1028 visual); ds004837 2221A's gradiometers (MEG0332) and ds005356 M87100403's (MEG0443)
  move GQI 1 by less than 0.02.
- An ECG channel in which no peak rises above the mean + 0.6 standard deviations (`[ECG] height_multiplier`) is said
  to carry no heartbeat ("No heartbeat was found in the ECG channel"), its conditions (the peaks' amplitudes, breaks
  and bursts) not judged. It is dropped and the ECG reconstructed, or for an EEG recording no ECG measure made, as
  for a noisy channel, and GQI 1 judges it as before. It was called too noisy, after numpy warned three times
  computing the spread of no peaks (ds007347 sub-001 ses-2's EKG1, its values mostly at one value, a rail).
- MNE's ECG detection filters with a filter no longer than the data: MNE's own ("10s", made the next power of two of
  10 s of samples: 16,384 at 1,000 Hz) was longer than a 10 s recording, and MNE warned "distortion is likely". A
  recording at least as long as that filter (16.4 s at 1,000 Hz, 13.7 s at 1,200 and 600 Hz) is unchanged. On the
  golden 10 s recordings the ECG MNE reconstructs moves (ds005356 M87100058: one of its 12 heartbeats found at
  5.567 s instead of 5.249 s, GQI 2's cardiac share 0.62 to 0.87; MOUS A2004 auditory: its correlations by up to
  0.36 relative).
- A channel retyped from `channels.tsv` or by its name keeps the unit of its values where its new type's unit would
  be wrong: an ECG lead whose header gives no unit (ds_007262's D1, its values never converted to volts) is not
  called volts, and a lead read in volts that `channels.tsv` types MISC with a voltage unit (ds_007181's RIP ECG,
  mV) stays in volts. MNE's note that the units changed is no longer printed. Only the recording's information
  (`desc-RawInfo`) changes.
- The muscle metric's mirrored ends carry the recording's marks mirrored too: a bad mark within the recording's
  first or last 3 s was copied into the attached end where it lay in the recording, so the z-score left out a
  stretch of the end unlike the one the recording leaves out. No light or golden recording has such a mark; the
  test bundle's 11 s cuts of ds007338 and ds_007181, whose last second is marked BAD_ACQ_SKIP, move by up to 4.4.
- The robust average reference finding one usable EEG channel, or channels exactly alike, no longer makes numpy
  warn: each usable channel counts as deviating and noisy, as before (PyPREP's division by 0).
- The mean ECG wave is aligned with the heartbeat on the channels where the type's channels correlate with it
  best. Two things chose the alignment. The channels' side was one point: the mean of the peaks of the ten channels
  with the largest peaks or, when those did not lie within 10 ms, the latest of the ten peaks (the largest of their
  sample numbers, where the code meant the largest peak); in a channel type with fewer than ten channels carrying
  the heartbeat the ten include channels without it, whose largest noise peak lies anywhere, and the wave was
  shifted onto noise (a synthetic recording at 250 and 1000 Hz: the channels carrying the heartbeat correlated at
  -0.4 to 0.8 instead of above 0.9). And the shift was the one the ten best channels correlated with most, which
  can fit ten channels and not the rest of the type (ds_camcan CC320904's gradiometers). Now every peak of the ten
  channels (and their mean when they lie together) is tried with every peak of the mean wave, and the shift whose
  median correlation over the type's channels is highest is chosen; the point used before is one of them. On the
  light corpus the median correlation moved in 48 rankings and rose in 47 (the 48th, ds000246 run-02's one EEG
  channel, 0.908 to 0.907, moved with its mean heartbeat, below), the shift within 5 ms of the best circular shift
  in 35 of 36 rankings checked (ds005356 M87100403's gradiometers 0.15 to 0.81, ds004837 2218A's EEG channels 0.52
  to 0.97, MOUS's gradiometers, whose alignment had failed, 0.15 to 0.96). The ECG correlations move, with them the
  ECG percentages of GQI 1 and its value (MOUS V1028 visual 84.55 to 79.52, ds004837 2218A 66.04 to 60.74); GQI 2
  does not use them. MEGnet's ECG reference is aligned the same way.
- The ECG and EOG metrics go on when every channel of a type is flat at the heartbeats or blinks: the type is not
  ranked, and its place in the ranking (the simple metrics' `all_channels_ranked_by_ECG_contamination_level` or
  `..._EOG_...`, its `mag`, `grad` or `eeg`), the recording's notes and the log say so ("No magnetometer is ranked
  against the mean ECG wave: every one is flat at the heartbeats (its average over them does not vary)."); the
  other types are ranked as before. The ECG metric failed (a `ValueError` in the alignment of the mean wave) and
  EOG ranked the flat channels with correlations of NaN. No recording of the test data has such a type.
- A wave of a heartbeat whose R peak lies outside the data, found within half a second of either end of the
  recorded or reconstructed ECG, is no longer counted as a heartbeat: lower than half the heartbeats and more than
  twice as wide at half height, it is left out, said in the log. The peak finder keeps a peak only when no taller
  one lies within half a second, which it cannot see beyond the data's ends; a smaller but narrow R wave at an end
  stays a heartbeat. ds_camcan CC320904 counted the T wave of a heartbeat before its first sample (276 uV at 0.044
  s, its heartbeats about 1,100 uV): 130 heartbeats, 65.0 per minute, are now 129 and 64.5; ds000246 run-02,
  ds007347 sub-005 and sub-009's deduction run of ds_1 and ds_meg_example_1 (whole: 1463 to 1462) lose one each. The mean
  heartbeat moves only where the wave's whole window lay in the data (ds000246, ds007347); GQI 2's Cardiac reads
  only whole windows of 0.6 s and does not move.
- The muscle metric's notch filter (6.6 s long) and band-pass filter the recording with the 3 s mirrored at each
  end as one signal, as they were meant to. MNE's concatenation marked both joins as edges, where its filters stop
  and start again, so each attached end was filtered on its own, the notch longer than the end (MNE warned
  "filter_length (3301) is longer than the signal (1500), distortion is likely" for every recording whose power
  line was notched), and the ends were not mirror images: their reversed data were set on copies of a recording
  read lazily, which MNE does not read, so the recording's first and last 3 s were attached as they are. The muscle
  z-scores move, most in the first and last seconds and in short recordings, with them the muscle events, GQI 1's
  muscle count and GQI 2's Muscle.
- The muscle metric's table (`desc-Muscle`) has one row per score: its times kept one sample more than its scores,
  the first sample of the attached end (its score empty), and pandas warned that a table made of columns of unequal
  lengths will raise an error in pandas 4. With the row gone, the muscle summaries' `duration_s` and the simple
  metrics' `total_number_of_events` count the recording's samples (one fewer), and a muscle profile no longer ends
  with a second of that one sample when the recording lasts whole seconds.
- A report card whose choice shows a table or no figure says so in its Download menu: a table is offered as CSV
  (text), and a choice with nothing to draw says "This choice shows no figure: nothing to download." (its Style menu
  likewise). Both menus said "The figure is being drawn." whatever the card showed.
- The settings the calculation used are read as UTF-8 in every report; a file that is not (a comment saved in
  Latin-1) is shown with a sentence naming the file and its first such byte. Characters that did not read as UTF-8
  were replaced without a word.
- The dataset report's muscle rate reads "Muscle events per minute" in the flags card and in each subject across the
  tasks; it read "Muscle events per minute (per minute)".
- The digitization's legend calls an EEG recording's electrodes electrodes ("Electrodes by brain area"); it said
  "Sensors by brain area".
- A report's information (About this report) shows every path of the calculation's command, the report's command and
  the output from the dataset's own folder (`run_megqc --inputdata ds_camcan ...`, a settings file outside the
  dataset by its name), and the Python the calculation ran with by its version: a report is shared, and it showed the
  computer's folders, a user's home folder among them. The calculation's own log and settings files keep the paths
  whole.
- `run-meegqc-plotting` with an `--inputdata` folder that does not exist says so plainly. With `--derivatives_output`
  naming that dataset's calculated outputs it builds every report asked for from them (a report reads nothing else:
  outputs copied without their recordings are reported); without outputs it builds nothing and exits 1. The subject
  reports said "No data found in the given directory path! Check directory path in config file." (plotting reads no
  settings file) while the dataset report was built, and the command exited 0.
- An ECG or EOG page without data says what the calculation noted of each recording (an EEG recording's ECG channel
  in which no heartbeat was found, which cannot be reconstructed without MEG channels), at every level; it said no channel or
  reference was found. The dataset and multi-dataset reports' tables of where the references came from count the
  recordings without a usable reference, and the dataset report says why.
- About > Recording says the EEG reference and the electrode positions once; the calculation's notes under it
  repeated them.
- A recording cut into fixed-length epochs no longer says that a negative number of events was dropped or merged
  ("-180 event(s) dropped or merged", ds000246): fixed-length epochs are cut, not found at events, so none is
  dropped or merged. Their event summary counts them alike before and after, and the log says "Events: 180, all used
  in epochs."
- The EEG reference's sentence (the recording's notes and its simple metrics' `EEG` block) says which data it
  reaches: "Applied to the EEG channels' data before any measure reads them: drift, ECG and EOG read them unfiltered;
  STD, PtP, PSD, the aperiodic slope and muscle filtered." It said "applied to the data before every measure".
- An EEG recording's notes no longer say "There are no gradiometers in this data set: check parameter ch_types in
  config file. Analysis will be done for: EEG channels." (ds007338): an EEG recording has no MEG channels, so the MEG
  types the settings name are passed over without a word while another type is analyzed. A recording that lacks a
  type it could have (a MEG recording without EEG channels) still says so.
- An EEG recording whose ECG channel is found by its name and held by a projector not yet applied (an average EEG
  reference) removes that projector and uses the channel: the removal assigned the projectors, which MNE refuses,
  and the ECG metric failed. A projector already applied cannot be removed; the metric is then skipped, said.
- A QC mark never covers a channel name: in a map with names shown and QC on (STD, PtP, drift, PSD, ECG, EOG,
  muscle; MEG tiles and EEG spheres, 3-D and 2-D), each name goes just under its sensor, or where a mark is drawn
  there, below, beside or above the mark; a name with no free place is left out, and the line under the figure says
  how many are written. Laid out again on every frame of a turn, zoom, resize and QC switch: the names were placed
  as if no mark were drawn, so a flagged channel's mark covered its own name.
- A threshold's label ("noisy above", "flat below", "drifting above") stays inside its figure at every width and
  value: on the side of its line it fits on, else centered and moved inside, labels that would meet on rows of their
  own. A threshold near the edge of a figure put its label past it ("lat below 4,999 fT" cut at the right of a narrow
  amplitude figure).
- The Digitization card of an EEG recording speaks of its electrodes, the head-shape points and the landmarks; it
  spoke of the helmet, flat sensors and head coils of a MEG recording.
- The buttons of the ECG and EOG reference cards name a plugin's reference as its card does ("MEGnet's reference");
  they wrote the plugin's source key ("megnet's reference").
- The channel, epoch and recording summaries of EEG recorded with a surface Laplacian reference give their values'
  unit as µV/m², the unit the values are in; they said µV.
- A 3-D map's channel names and QC marks follow a turn while it is made: they moved only when the drag ended. The
  page now draws them from the camera the turn reports, once a frame, and the marks are drawn over the scene by the
  page (a mark moved inside the scene during a drag stopped the turn: plotly draws a scene again from its own camera).
  Their own drawing takes under a millisecond a frame; the names are made once and moved, never written again.
- The aperiodic view no longer freezes the report. Every channel the pointer crossed redrew the whole figure (102 to
  306 lines, about 75 ms each, for every hover and every leave), and a click in the table redrew every line: six
  sweeps of the pointer over a MEGIN recording's spectrum took 2.8 to 40 s, the page not painting for up to 6 s. The
  channel's fit is now drawn over the figure (a straight line in log-log axes, two points), a click restyles only the
  line chosen before and the one chosen now, and the channels are faint by their color's own transparency (a faint
  trace drawn with an opacity made the browser composite each line on its own at every hover).
- The aperiodic view's "Average power" line is the theme's ink in dark mode too (it was a slate gray lost among the
  channels, lightened from the light theme's ink only to 3:1).
- A MEG helmet's part below its coils is see-through glass in the theme's ink, as BIDS Manager draws it: on a CTF
  helmet in the light theme it was an opaque dark gray (a text color at full opacity) that hid the face. The field
  fades from the coils into that glass, its transparency too.
- The projectors (SSP) a recording's file holds without having applied them (MEGIN recordings carry 3 to 15, the
  empty room's) are applied by no measure: the data are analyzed as recorded. The per-epoch STD and PtP and the EOG
  epochs applied them (MNE's epochs do by default) while the whole-recording values, the spectra, ECG, muscle and
  head motion did not, so a recording's per-epoch STD was about 21 % off its whole-recording STD at the median. The
  new `[GENERAL] apply_projectors = True` applies them to the data before every measure (a plugin's input too); the
  simple metrics' `PROJECTORS` block names the file's projectors and those applied.
- The EEG channels of a MEG recording are high-passed and low-passed like its MEG channels (ds006035, ds000246,
  MOUS). They were left as recorded, so their STD and PtP kept the drift the drift table also reports.
- A channel the dataset's `channels.tsv` types `n/a` keeps the type the recording's file gives it; when that is
  EEG (every EEG reader's default), it is typed by its name: MNE's type words (`ECG`, `EOG`, `EMG`, `RESP`,
  `SaO2`...) and the channel names of polysomnography (`EKG`, `HEOG`, `Chin`, `Leg`, `Chest`, `Flow`, `SpO2`,
  `Pleth`, `Snore`, `Position`, `DC<n>` and the like; `E1`, `E2` when no other `E<number>` channel exists); a name
  that says nothing stays EEG. ds007347, a polysomnography dataset that types every channel `n/a`, had its eye,
  chin, heart, leg and breathing leads in the EEG average reference and among its EEG channels: 26 of 50 channels
  (sub-001) and 70 of 102 (sub-005) are no longer EEG, and its ECG and EOG are now found. The recording's notes
  say which channels were typed how.
- The mean heartbeat and blink, which every channel's ECG and EOG correlation is measured against, average only
  the events whose whole window lies in the data. An event too close to an edge added a window of zeros, pulling
  the mean toward 0. The log says how many events were left out.
- An EEG recording whose ECG channel is too noisy no longer fails its ECG metric ("Generating an artificial ECG
  channel can only be done for MEG data", ds_007262): MNE reconstructs an ECG from MEG channels only, so the metric
  is skipped and says why. GQI 1 then counts the noisy ECG as it does for any recording (half the ECG part's
  penalty), which the failure had hidden.
- An EEG recording whose ECG channel is found by its name no longer fails with an `UnboundLocalError` (ds007347).
- A CTF recording whose header file (`.res4`) is cut short is left out with a sentence that says so, its size and
  MNE's message (ds_MNI: two res4 files of 786,432 and 1,277,952 bytes, where a complete one is about 3.2 MB); it
  was left out with an `IndexError`.
- A `channels.tsv` that retypes a channel an unapplied projector holds removes that projector first, as it meant
  to: the removal assigned the projectors, which MNE refuses, and the recording failed.
- Which EEG file a subject holding two formats is computed from, when the dataset index lists none, no longer
  depends on the hash seed: the formats are looked for in BIDS's order (EDF, BrainVision, EEGLAB, Biosemi), then
  Neuroscan.

- The EEG reference is applied to the data, before every measure reads them. Earlier versions added the average
  reference (`[EEG] reference_method = average`, the default) as an MNE projector that only the epochs applied: the
  whole-recording STD and PtP (and the noisy and flat channels flagged from them), the PSD, the aperiodic slope and
  muscle read the RECORDED reference, while the per-epoch STD and PtP and the ECG and EOG epochs read the average,
  and the report said "common average reference applied" for all of them. EEG outputs of MEEGqc 1.2.0 and earlier
  therefore mix two references; this version's are on one, the one chosen, and the recording's notes say what was
  done (and the reference the dataset states it was recorded against). `REST` always failed (MNE needs a head model,
  none was given) and fell back to the average; it now works (below). Channels marked bad in the dataset's
  `channels.tsv` are left out of computing the reference; they are still measured.
- EEG channel names are matched to a montage ignoring case: `FP1`, `FPZ`, `CZ` are MNE's `Fp1`, `Fpz`, `Cz`.
  ds_007176's 58 electrodes are all placed (48 were, its ten midline and frontal-pole ones without a position, so
  missing from every map). When electrodes stay without a position, the recording's notes name them, and their
  number and names are stored (simple metrics `EEG` / `positions`).
- Numbers in the reports' hovers, axes and color bars are written in plain digits with thousands separators ("STD
  1,440 µV"; it said "1.44e+3 µV"), scientific only below 0.001 or from a million.
- The channel x epoch map's legend tells its two bands apart, the middle 90 % of the channels lighter than the middle
  50 % (both were drawn in one gray), and its right profile names its axis.
- A hover label stays whole inside its card, in every view of every figure: plotly placed a long one (a channel's
  name, kind, brain area and value) beside a point in the middle of a narrow card, and the card's edge cut it ("AF4,
  EEG electrode (Right Frontal): S"). Each label drawn is moved back inside its card, and a window resize takes
  away a label left from before it (it stood where its point no longer was, over the axis title).
- A window resize draws every figure again at its new width at once: each figure was resized in turn, plotly waiting
  100 ms in each, and the page asked several times for each figure, so a page of eight figures took five seconds,
  its figures left meanwhile at the old width (the synthetic dataset's PSD page: a color bar and tick labels past
  their card).
- The subject report's events per ID write every count: an ID seen once drew a bar too short to hold its count, and
  the count was hidden; a count too long for its bar is now written above it.
- An axis title stays clear of its tick labels and inside its figure: a title broken into lines, or a large one in
  a small figure, was drawn over the labels (a vertical title's second line toward them) or past the figure's edge,
  after a card was resized or its text made larger.
- The subject report's Events page counts a stimulus channel's events one way: as the calculation counts them
  (`mne.find_events` with `[Epoching] event_dur`), in the figure, its note and the tables alike. The figure counted
  runs of samples, so a one-sample pulse made ds_meg_example_1 sub-009's STI101 say 369 events (ID 4: 63) where the
  table said 368 (62). A pulse the calculation does not count is drawn dotted and named, with the setting that decides
  it. The figure has no legend under its time axis (its rows name each ID and its count), and the table of events per
  stimulus channel turns (a row per ID, a column per channel) when it has more IDs than channels.
- No table scrolls sideways inside its card: a card holding a table is as wide as its table needs. A number column is
  right-aligned with its header; a column with no value in any row is not drawn (the empty Trial type column); a
  table of many rows scrolls inside its frame, keeps its header in view and says how many rows it holds, one only a
  little longer shows every row.
- Muscle events are said one way on every page, as their count and their rate per minute ("35 events, 1.75 per
  minute"), ranked on What to look at by a rule the page states. What to look at showed a share the report had made
  up (35 events / 1197 s x 100 = "2.9 %"); the Quality index page names its own measure, 100 x events / scored
  samples.
- The aperiodic fit figure names the range the fit used (0.5 to 40 Hz; it said 1 to 40 Hz), labels its frequency
  axis plainly (0.5, 1, 2, 5, 10, 20, 40 Hz; the minor labels "2, 3, 4" after 10 read as 2, 3 and 4 Hz) and its power
  axis by powers of ten, and says when the spectrum drawn (the stored one) is not the one fitted (the calculation's
  own 0.25 Hz spectrum).
- A measure's note is one box, its lines together (the Overview showed each line of the ECG's note as a box of its
  own).
- Cards fill their rows: a card alone in its row, or a row that wraps short, takes the columns left, so no card stands
  beside an empty half row.
- Plotly's mode bar follows the page's theme in light and dark, Dashboard and Read (it was a dark gray block on the
  light pages), and stays off a 3-D scene's data.
- Every brain area keeps a color of its own in both themes and in every palette: in dark mode the midline areas'
  lightened colors fell onto their neighbors' (Face13: Frontal looked as Left Frontal, Parietal as Right Temporal,
  Occipital as Central). Every two areas are now at least 12 apart in CIEDE2000 (the smallest pair 14.95), checked by
  a test over every pair, theme and palette.
- A legend across a figure never lies over its plot area, and no threshold line or shape crosses it (Face13's
  distribution: the dashed thresholds ran through "Right Parietal" and "Left Occipital").
- Shares are percentages across the report: the Overview's mains share is "1.56 %", as on the PSD page, beside the
  noise peaks' share (it showed the ratio, 0.0156).

- A CTF recording's midline sensors (MZF, MZC, MZP and MZO) are in their brain areas, Frontal, Central, Parietal and
  Occipital, in the channel tables (Lobe, and Lobe Color as an EEG recording's midline areas have it), the channel
  summaries and everything drawn by area; they were in "Reference", the area of the reference sensors (ds000246,
  ds000247 and MOUS: 11 sensors each).
- A CTF recording stored as FIF (ds_007353's MEG recordings) is computed as a CTF recording: its axial gradiometers
  are gradiometers (GRAD, in fT) with the CTF brain areas, as in a CTF `.ds` recording of the same system. MEEGqc
  decided the system's family by the file's format, so they stayed magnetometers (MAG) with no brain area ("All
  channels"). The family now comes from the recording's coils; MEGIN, CTF `.ds` and EEG recordings are computed as
  before.
- The electrodes of a cap numbered by banks (BioSemi's A1 to D32, EGI's E1 to E129) get their brain areas from where
  they are on the head, as BIDS Manager's sensor maps give them: Face13's and EEGEyeNet's electrodes are colored by
  frontal, central, temporal, parietal and occipital areas, left, right and on the midline. They were sorted by
  10-20 names they only share by accident: a BioSemi cap's A1 and A2 were "Reference", its whole C bank "Central"
  and most electrodes "Extra". An electrode without a position is Extra, said. A cap named by the 10-20 system keeps
  the areas its names give, as before.
- An EEG recording's notes reach its report again: where its electrodes came from, how it was referenced and which
  channel types its channels.tsv corrected. Reading MEEGqc's temporary copy of the recording replaced them with the
  copy's, which says none. The note that a MEGIN recording was made with internal active shielding (MaxShield) is
  taken from the recording itself (it was kept only because the copy of such a recording said it again) and is
  spelled correctly.
- The memory guard sizes a recording by what it takes in memory, so it no longer lets workers outgrow the memory it
  gives them. It counted a recording's size on disk 4 times: a BrainVision recording counted as its header alone
  (about 0 GB, its `.eeg` data left out), a BIDS split FIF as its first part, and a recording read at a faster rate
  than it is stored (ds_007181's sleep EDF files, one 1024 Hz signal among 256 Hz ones, 14 times their size on disk in
  memory) as a fraction of it: ds_007181's three workers reached 20 GB each on a 32 GB computer. A recording's data
  in memory is now computed from all of its files (a CTF folder, a BrainVision header with its data, an EEGLAB `.set`
  with its `.fdt`, every part of a split FIF), at 8 bytes a sample of every channel whatever the format stores (2, 3
  or 4 bytes; read from the header of a FIF, BrainVision, EDF or BDF file), and a recording is assumed to need 0.5
  GB and 11 times that (measured on the largest recording of every MEG and EEG dataset MEEGqc is tested on: up to
  10.6 times, for a recording whose epochs overlap). The levels: Cautious 13 times, Balanced 11, Permissive 6. The
  `--assume-expansion` number and the GUI's "Each recording needs" are now a multiple of the data in memory, not of
  the file size. The log says what the largest recording needs and, when it alone needs more than the memory the run
  may use, that the recordings run one at a time.
- `settings.ini`: the `psd_step_size` comment says its default is 1 Hz, the value it has (it said 0.5 Hz).
- The channel summary's column description says the sensor positions are in device coordinates for MEG and in head
  coordinates for EEG (it said device coordinates for both).
- The settings editor's list of EEG montages offers the names MNE uses: colin27_1020 and colin27_1005 instead of
  standard_1020 and standard_1005, which MNE renamed and will remove, and no longer standard_1010, which was never
  one of MNE's montages and could not be applied. A settings file holding standard_1020 or standard_1005 is shown
  and saved with the name MNE reads it as, and a calculation given one says what MNE says of it in its log and
  report; a montage the list does not offer is kept as it is.
- The gradiometers of CTF, 4D and KIT systems are stored in femtotesla (fT), 100 times the values stored before, and
  labeled fT. They are axial gradiometers, measured in tesla like magnetometers, but the summaries scaled every
  gradiometer as a MEGIN planar one (by 10^13, in fT/cm): a CTF recording's STD and peak-to-peak values in the
  channel, epoch and recording summaries and in the dataset summaries (DatasetRecordings, DatasetChannels,
  Dataset{STDs,PtPsManual}) were 100 times too small and named in the wrong unit, so the dataset and multi-dataset
  reports drew them beside MEGIN's gradiometers as if they were alike. The subject report already drew them in fT.
  The dataset and multi-dataset reports' GRAD tab now names the unit its values are in (fT for a CTF dataset, both
  when a report holds both kinds). Magnetometers, MEGIN gradiometers, EEG and the Global Quality Index are
  unchanged. Outputs of an earlier version get corrected summaries when their reports are built or with
  `meegqc-summarize`.
- The acquisition system is named as the recording states it: Vectorview, TRIUX (or MEGIN 306 when a MEGIN
  recording does not say which), CTF 275, KIT, 4D Magnes, EEG, ... (the `System` column of the channel tables, and
  the recording's summary). Every MEGIN system with 102 magnetometers and 204 gradiometers was called TRIUX (CamCAN's
  Vectorview too), and while a recording was computed its system was read again from the temporary FIF copy, so
  every CTF recording was taken for a TRIUX one (no output changed by that, but the system now comes from the
  recording itself).
- An EEG recording's electrodes are placed from its BIDS dataset when the recording holds no positions: the
  `*_electrodes.tsv` beside it with its `*_coordsystem.json` (CapTrak, CTF, EEGLAB, or no system stated), turned into
  the head frame. Face13's BioSemi cap (A1 to D32) and EEGEyeNet's EGI cap (E1 to E129) had no positions at all (their
  names are not 10-20 names, so the standard montage placed none), and their topographic maps could not be drawn:
  128 of 128 and 129 of 129 are placed now. A recording's own positions come first (an EEGLAB file's are used as they
  are, no longer replaced by the standard montage), then the dataset's, then the standard montage by the channels'
  names as before, never for a cap numbered by banks; where each came from is stored (the Digitization table).

- A figure drawn again after its tab (or sub-tab) was left keeps the choices made with its buttons, and its buttons
  are marked as it shows them. The dataset QA and QC and the multi-dataset QA and QC reports let the figures of a tab
  that is left go and draw them again when it is opened: the figure came back as the reader had left it (its line
  thickness, axis labels, channel order, variant), but its buttons were marked as the page first had them, so the
  marked button and the figure disagreed. Each figure now remembers the button last chosen for each of its
  controls, with its own buttons or with the Plot settings panel, and a choice of the panel made while the figure
  was not shown is given to it when it is shown again; a choice made on the figure after the panel's is kept. The
  subject report keeps its figures drawn and was right.
- The GUI's "Calculation n_jobs", "Plotting n_jobs" and per-dataset "Calc n_jobs" boxes no longer offer 0, which
  the run refused only once it had started ("n_jobs == 0 in Parallel has no meaning"): one step down from 1 is -1
  (every core), one step up from -1 is 1, a 0 typed in is not taken, and "All cores" works as before. A 0 saved by
  an earlier version is read as 1.
- The descriptions of the simple metrics (desc-SimpleMetrics, shown in the subject report's QC summary) say what
  MEEGqc computes. PtP's described a standard deviation threshold ("if the std of some channel is lower than
  -threshold") and neither the peak-to-peak method nor its noisy and flat rule: it now gives the method (peaks
  standing out by the range divided by `ptp_thresh_lvl`, paired within `max_pair_dist_sec` / 2) and the rules (a
  channel above the mean of its type plus `std_lvl` standard deviations is noisy, below the mean minus them flat;
  in an epoch, against its mean over the epochs times `noisy_channel_multiplier` and `flat_multiplier`; an epoch
  when more than `allow_percent_noisy_flat_epochs` percent of the channels are). STD's said its epochs were
  "stimulus-based" (they are fixed-length windows when no events are used) and pointed to csv files (the tables
  are tsv). PSD's called the per-channel noise frequencies "present only on individual channels" (each channel's
  own peaks are listed, also those of the average) and did not say what an amplitude is (the area under the
  amplitude spectrum within 1 Hz of the peak). The ECG and EOG ranking said "from the highest to lowest
  correlation coefficient" (it is by the absolute value) and named neither the channel's smoothed average nor the
  Pearson correlation. The muscle note said the band's power is compared "to the rest of the signal" (its envelope
  is a z-score over the recording). Only the texts changed: every key and value is as before.
- The channel x epoch maps of the dataset QA and multi-dataset QA reports show what their two rows of buttons say.
  A "Heat" button (Median, Mean, Upper tail) gave its variant with the channels sorted whatever the "Channels"
  buttons showed: after "Channels: Natural order", a click on "Heat: Mean" sorted the rows again while the axis
  still said "Channel index (original)" and "Natural order" stayed marked. A "Channels" button gave the median
  whatever variant was shown: after "Heat: Mean", "Natural order" showed the median's values. Every variant can now
  be seen in either channel order, reached by either button first, with the values, hover texts and axis title of
  that variant and order; the Plot settings panel applies the two choices the same way. A page holds as much data as
  before (each variant in the natural order instead of the sorted median held twice more). The subject report's maps
  have no "Heat" buttons and were right.
- For contributors: `scripts/report_timing.py` samples memory every 5 ms (it was every 50 ms, which missed short
  peaks: one CamCAN dataset QA report's sampled peak was 0.61 GB for a process whose peak was 0.71) and lists the
  processes a report starts every second (it listed every process of the system at each sample, which cost 7 % of a
  report's build time; now no time beyond the noise), and a report's peak is never below the exact peaks `getrusage`
  gives (the process's own, and the largest process it started and waited for); its tables say how the peak is
  measured.
- Opening the Plot settings panel (the button at the top right of every report) no longer reads every figure of
  the report: it read each figure's data to list its controls, so the browser held every figure of the page at
  once and opening it took long on a large report. The page now holds, once, what the panel lists (each figure's
  kind and its controls' titles and labels); the panel lists the same options and every setting changes the
  figures as it did. Measured in headless Chrome: on MOUS's dataset QA report opening it took 0.73 s and the page's
  memory went from 21 to 1,114 MB, now 0.03 s and 22 MB; on CamCAN's 0.21 s and 192 MB, now 0.04 s and 23 MB; on
  MOUS sub-V1028's subject report 0.63 s and 1,527 MB, now 0.006 s and 11 MB.
- The dataset QA, dataset QC and multi-dataset reports show their first figures without waiting in a
  browser that draws WebGL in software (no GPU acceleration: a virtual machine, a remote desktop,
  headless Chrome): their loading screen blurred the whole window again for every turn of its
  spinner, and every WebGL figure the page drew meanwhile waited behind those frames. In headless
  Chrome, MOUS's dataset QA report (736 MB) showed its first figure after 54 to 55 s, now after 4.4
  to 5.3 s, and the multi-dataset QA report across CamCAN, ds_meg_example_1 and MOUS (1.2 GB) after
  56 to 58 s, now 5.8 to 6.8 s: the time it takes to read the page. With a GPU they were fast
  before (MOUS: 3.9 s). The loading screen no longer blurs the page behind it, which showed through
  it at 5 % only.
- `--parts` without `ecg` and `eog` leaves out the "ECG/EOG signal provenance" sub-tab of the
  dataset QA, QC and multi-dataset reports, which belongs to them: it was kept as part of the page's
  frame. With either family it is there as before.
- The subject report's stimulus figures count events, as their legend says: a run of consecutive
  samples holding one ID is one event, as `mne.find_events` counts them. "Total events", each ID's
  "(n=...)" and the hover text's "count" gave the number of samples holding the ID: CamCAN
  sub-CC320904 task-smt said 26,913 events on STI101 for its 257 and 519,389 on STI201 for its 5.
  The figure still draws one marker per sample.
- The dataset QC report of EEG data lists its EEG columns in the "Cohort QC overview" (the summary
  table and the column availability): it listed the magnetometers' and gradiometers' columns, all
  missing, and none of its own. The MEG views list what they listed before.
- A conversion to the other file layout checks each report it changes by reading it a block at a
  time: it read the whole page and held a second copy with its settings row changed. For the
  fixture's 402 MB subject report the check takes 15 MB instead of 0.81 GB, in the same time and
  with the same verdict.
- The dataset QA, QC and multi-dataset reports draw their figures without a network connection
  (an archived report, an offline computer): each holds the plotly.js of the installed plotly, as
  the subject report does (plotly.js 4.1.1 with plotly 7.2.0, the one plotly makes its figures
  for), instead of loading plotly.js 2.35.2 from cdn.plot.ly, two major versions older than the
  figures. A report is 4.8 MB larger for it.
- A conversion to the other file layout (`meegqc-convert-layout`) checks each pair of tables without
  reading them whole: tables of the same bytes are equal, others are compared in pieces of 100,000
  rows, and only tables whose text differs are read whole, with the same verdict as before. Converting
  the fixture's 20-minute recording with MEGnet's references peaked at 2.5 GB in that check, now
  1.7 GB for the whole conversion, in 16 s instead of 21.
- The Global Quality Index summaries and tables give no ECG or EOG high-correlation count for a
  channel type a recording does not have (the magnetometers of CTF data, EEG on a MEG recording
  without EEG, MEG types on EEG data): they gave 0 of 0 channels, so the dataset QC report showed
  a MAG tab for data without magnetometers. It shows none now. The subject report's ECG and EOG
  summary says "-" where the table holds no count (it wrote " (%)", also for a run without ECG or
  EOG). The Global Quality Index itself is unchanged. GQI tables written before keep their zeros
  until the GQI is computed again.
- The dataset QC report's cards count every recording's channels, from the dataset summaries:
  a recording without an ECG or EOG reference and without a noisy or flat channel was left out
  of "N channels" (the card said n/a when no recording had a count). A card whose recordings'
  channels are not all known says n/a.
- A settings file without `[Filtering] downsample_to_hz` stops the run before any recording with
  "[Filtering] downsample_to_hz is missing"; every recording failed with a TypeError.
- Lines by lobe of a metric the plotting code does not know name that metric and draw no figure;
  they stopped with an UnboundLocalError.
- The dataset QA, QC and multi-dataset reports give the axis-label size control to a figure that
  draws on x and y axes its layout does not name, as the subject report does; such figures had
  none.
- A sub-tab label holding `<` or `&` (a task or dataset name) is shown as written in the dataset
  QA, QC and multi-dataset reports; it was read as HTML.
- Writing the files a BIDS rule defines (the BIDS layout, and a conversion to it) reads a
  recording's tables of one row per sample in pieces: for a 20-minute recording with MEGnet's
  references it took 1.3 GB above what the process held before, now 0.35 GB, the same files.
- A recording sampled at or below `[Filtering] downsample_to_hz` (1000 Hz by default) is no
  longer resampled to it: MEEGqc never resamples to a higher rate. Most EEG recordings (500,
  256 or 250 Hz) were upsampled to 1000 Hz with the default settings, so their standard
  deviation and peak-to-peak over the whole recording were computed on samples interpolated
  between those recorded, two to four times as many (a 20-minute recording at 500 Hz took
  twice the memory and 1.6 times the time). Their peak-to-peak values change (by a few
  percent on most channels), their standard deviations very little, and with them the noisy
  and flat channels, the summaries, the reports and the Global Quality Index: compute such
  recordings again. The spectra, the per-epoch standard deviations, ECG, EOG and muscle
  are unchanged. The log and the report say why a recording was not resampled, for example
  "Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for." A
  recording sampled at exactly the rate asked for says "its sampling rate is already the
  1000 Hz asked for" (its data were never changed). Recordings sampled above the rate asked
  for are resampled as before.
- A blank `[Filtering] h_freq` means no low-pass filter, as a blank `l_freq` means no
  high-pass filter; every recording failed with it. The data are then resampled to
  `downsample_to_hz` (never to a higher rate), with no floor of five times `h_freq`. With
  neither a low-pass filter nor a high-pass filter (a blank or 0 `l_freq`) the data are not
  filtered, and the log says so.
- A subject list (`--subs`, the GUI's subjects) that names subjects the dataset does not
  have names them, and when none of them is there the run says that nothing was computed;
  it said all requested subjects were already processed.
- A recording sampled too slowly for `[Filtering] h_freq` (below 282 Hz with the default 140
  Hz) is low-pass filtered at its own Nyquist frequency less 1 Hz, as before, and only it.
  That lower edge was written into the run's settings, so every recording computed after it
  in the same process was filtered at it too: with one job (`--n_jobs 1`, or when the memory
  guard lowers the jobs to one) every later recording of the run, other datasets of the run
  included; rarely also with more jobs. Those later recordings' standard deviation,
  peak-to-peak, spectra and muscle values change, and with them their noisy and flat
  channels, summaries, reports and Global Quality Index: compute such datasets again.
- With a `[PTP_manual] max_pair_dist_sec` shorter than an epoch, the peak-to-peak amplitude
  per epoch of a recording that is resampled (sampled above `[Filtering] downsample_to_hz`)
  pairs its peaks within the time the setting gives. Its epochs were measured with the
  resampled rate, which shortened that time: to 1000/1200 of it on a 1200 Hz recording and
  1000/2400 on a 2400 Hz one with the default `downsample_to_hz`. Those values change; with
  the default `max_pair_dist_sec` (20 s, longer than any epoch) nothing changes.
- `[Filtering] downsample_to_hz = 0` skips resampling, as `False` does; it was read as 0 Hz,
  so with filtering the recording was resampled to five times `h_freq`, and without filtering
  or with a blank `h_freq` every recording failed. A negative value stops the run with a
  sentence that names the setting.
- A subject index beyond the dataset's subjects (the Python function's `sub_list`, for
  example `[0, 5]`) is named as a subject the dataset does not have, with how many subjects
  it has, and the run goes on with the others; it stopped the run with an `IndexError`. A
  negative index still counts from the last subject.
- The tables of noisy and flat epochs (`desc-NoisyEpochsOnSTDBase<type>`,
  `desc-FlatEpochsOnPtPBase<type>`, ...) give in their `mean` column the share (0 to 1) of
  the epochs in which the channel is noisy (or flat). It held True (1.0 with pandas 2) for
  every channel. No report, summary or Global Quality Index reads that column: they are
  unchanged.
- A settings file with a value MEEGqc cannot use stops the run with a sentence that names
  the setting, its value and why, for example `[Filtering] downsample_to_hz = abc: it must be a
  whole number of hertz (1000, for example), or False to skip resampling`; a missing section
  or setting is named too. Any such value was reported as a problem of `ch_types`.
- A filter frequency that is not a number (`[Filtering] l_freq` or `h_freq`, for example
  `abc`) stops the run with such a sentence; it was read as no filter at that edge without a
  word. A blank one is still read as no filter at that edge.
- An epoching strategy MEEGqc does not know (`[Epoching] epoching_strategy`) stops the run
  with a sentence that lists the strategies it knows (auto, events, fixed); it was read as
  `auto` without a word. A blank one is still read as `auto`.
- `--output_report` (and the GUI's output report) may name a folder for every dataset-level
  report: each report goes into it under its usual name. The dataset QC and multi-dataset QC
  reports failed on a folder, or wrote a file named like it. The report of both modalities
  that those two also write goes only to a file path, as without `--output_report`.
- A hidden folder in `profiles/` (its name starts with a dot) is not a profile: the GUI's
  list of profiles, `latest-profile` and the QC Viewer took it for one.
- In the BIDS layout, a file or folder at the top of the MEEGqc folder that MEEGqc did not
  write is listed in that folder's `.bidsignore`, as such files in `calculation/` are in its
  own; a BIDS validator reported it.
- `run-meegqc-plotting` and `globalqualityindex` end with exit status 1 when they refuse the
  outputs of 1.0.7 or earlier (a `Meg_QC` folder); they ended with 0, so a script could not
  tell. In the GUI, the GQI then ends with "GQI error ...: Process exited with code 1" below
  the lines that say how to convert the folder, instead of "GQI finished".
- The cards of an EEG dataset's QC report count its channels; they said "N channels=0",
  taking the ECG metric's count of 0 for a recording without an ECG reference.
- Outputs that 1.0.7 and 1.1.0 named with `run-1` for a raw file named `run-01` (through
  ancpbids) are matched to the settings they were computed with: `meegqc-summarize` and a
  layout conversion wrote their summaries without the settings' hash.
- A calculation that finds no subject to compute records the time spent reading the settings
  and listing the recordings as the "Settings and the list of recordings" stage; it was
  counted as "Description and temporary files".
- With `MEEGQC_SETTINGS_DIR` set (tests, scripts), the GUI keeps its copies of the settings in
  that folder too, and does not move the old `~/.config/MEGqc` folder; they went to the user's
  own configuration folder.
- The peak-to-peak amplitude (PtP manual) follows the documented method again. The default,
  `numba_version = True`, counted a sample as a peak when it was above its two neighbors and
  above the threshold measured from zero (a negative peak: below minus the threshold). A
  channel whose signal sits away from zero therefore had no peaks on one side and got 0.0:
  most EEG channels and nearly every CTF gradiometer (on MEEGqc's test recordings 902 of
  1,286 EEG channels and 1,626 of 1,630 CTF gradiometers). Every other channel got another
  value too, since every small wiggle above the threshold counted. Peaks are now the samples
  that stand out from the signal around them by the threshold, for every channel type, as
  `numba_version = False` computed them. Results computed with `numba_version = True` (the
  default until now) should be computed again: the peak-to-peak tables, the noisy and flat
  channels and epochs found from them, the summaries, the reports and the Global Quality
  Index.
- MEEGqc installs on Intel Macs. numba publishes no build for them since 0.63 and failed to
  build, so `pip install meg-qc` and installer 2.0.0 stopped there. MEEGqc no longer needs
  numba.
- The PSD noise pie chart no longer shows an "other frequencies: 0" slice. Its parts add up
  to 100 % by construction, and on Python 3.12 and later the sum can land 1e-14 % short.
- The dataset report's topographies and channel-by-epoch maps now show each channel's own
  value. Recordings were averaged row by row, and every recording lists its channels in its
  own order, so a channel showed the mean of other channels' values (and a different one from
  run to run). Values are now averaged by channel name; a channel missing from some
  recordings shows the mean of the recordings that have it, and the figure says so.
- Two runs on the same data now write the same outputs. The rows of the per-channel tables,
  the order of the metrics in the metric logs and subject reports, the order of the subjects,
  the mixing of the traces and the spread of the dots in the subject reports, and the colors of
  channels from systems other than MEGIN and CTF changed from run to run.
- The EventSummary stores the recording's `events.tsv` relative to the dataset
  (`sub-01/meg/sub-01_task-x_events.tsv`), and `profile_manifest.json` stores the settings
  copy the run saved (`config/desc-UsedSettings..._settings.ini`) with the given file's name
  in the new `config_file_name`. Both held an absolute path of the computer that ran
  MEEGqc. Outputs written by earlier versions still open.
- The Global Quality Index tables list the recordings in sorted order, not in the order the
  file system happened to return them.
- Subject reports name the files they were drawn from relative to MEEGqc's output folder
  (`calculation/sub-01/meg/...`), not by an absolute path of the computer that made them.
- Reports can again be written to a folder apart from the calculation, from the command line
  and from the GUI: with the calculation in the dataset and `--derivatives_output` (or the
  GUI's output folder) set to another folder, the subject, dataset QA and dataset QC reports
  read the dataset's results and go into that folder. The reports stopped with "it has no
  calculated results", and wrote a `dataset_description.json` into the folder while refusing;
  a dataset that cannot be reported now leaves the folder as it found it.
- The dataset QA, dataset QC and multi-dataset reports name their sources relative to the
  dataset's MEEGqc folder (`calculation/sub-01/meg/...`,
  `summary_reports/group_metrics/meg/...`), and the datasets of a multi-dataset report by
  their folder names, not by absolute paths of the computer that made them.
- The dataset QA report gives the same result with any number of jobs. With several jobs it
  added the recordings in another order (`sub-10` before or after `sub-1`), so its values
  could differ in their last digits and the recording shown as representative could change.
- The Global Quality Index tells MEG from EEG by the recording, not by the folder it is in: on
  macOS and Linux, the recordings of a MEG dataset kept in a folder named `eeg` went into the
  EEG table.
- The Settings editor no longer rounds small numbers. Values such as `ptp_top_limit = 1e-12`
  or `muscle_end = 0.0001` were shown in a box with three decimals, and pressing OK without
  editing anything saved them as 0. They are now edited exactly as written.
- On Windows, MEEGqc no longer closes the console it prints to. The calculation and the GUI's
  worker replaced the console streams with new ones, which closed the original when they were
  dropped (the test suite stopped at 123 of 631 tests). The console is now switched to UTF-8
  in place.
- The ECG and EOG texts no longer say a reference was reconstructed when it was not.
- Recordings that store ECG or EOG on channels typed EEG (for example MOUS) now get their
  ECG and EOG found and named by their channel label.
- No empty figure is drawn for a channel type a recording does not have.
- In profile mode, the `derivatives/MEEGqc/` folder gets MEEGqc's own
  `dataset_description.json` instead of a copy of the raw dataset's.
- The `existing_config_policy` options never found a saved settings file: they looked for a
  name MEEGqc has never written, so `latest_saved` always ran with the settings given and
  `stop` never stopped. `latest_saved` now runs with the newest settings copy the analysis
  holds (the one whose name carries the latest date and time) and `stop` stops when there is
  one.
- The scripts `meg_qc/create_plots.py`, `create_dataset_plots.py`,
  `create_dataset_qc_plots.py`, `create_multi_dataset_plots.py`, the example
  `run_plotting_module.py` and the Python functions behind them work again when no analysis
  mode is given: they stopped with "Invalid analysis_mode 'legacy'". Their default is now
  `non-profile`, as on the command line.
- `python -m meg_qc` runs the calculation's command line, the same as `run-meegqc`. It
  stopped with "No module named 'meg_qc.calculating'". On Python 3.14 its help names the
  program `run-meegqc` (it said `python -m meg_qc`), and every command's help names that
  command as it was typed.
- The comments of the `[PTP_manual]` settings name `ptp_thresh_lvl` and say what it and
  `max_pair_dist_sec` do (the comment named `thresh_lvl` and said the distance was not
  decided yet).
- The dataset QC report draws the table given with `--input_tsv`. When the analysis held a
  Global Quality Index table of the same attempt (or, for a name without an attempt, any
  table), the report showed the analysis's table while naming the given one.
- A settings file that cannot be read stops the calculation before any dataset starts, with a
  message that names the file and says why (no such file, a missing section or setting, no
  channel type MEEGqc analyzes). A file naming no channel type MEEGqc analyzes used to set up
  the first dataset's folders and silently skip every other dataset; a missing file or setting
  stopped with a Python error (`KeyError: 'ch_types'`) after the first dataset's folders were
  made.
- `run-meegqc` says where the results are: the profile's folder in a profile mode
  (`derivatives/MEEGqc/profiles/<analysis_id>`). It always named `derivatives/MEEGqc`.
- With the reports apart from the calculation, a subject report shows the Global Quality
  Index rows of one folder, as the QC report does (the output folder's own, else the
  dataset's): after a Global Quality Index computed into the output folder it listed both
  folders' attempts.
- Importing MEEGqc no longer adds the current folder and folders around it to Python's
  import path, and `make_derivative_meg_qc` called from a script makes a Windows console
  print UTF-8 as the command line does.
- A Settings tab shows a settings copy saved in a Windows encoding (it came out empty when
  the file was not UTF-8).
- The QC Viewer loads the annotations of the recording you open. It looked for MEEGqc's
  results in the wrong place and, when it found some, showed the first recording of the first
  subject. It now finds them in the dataset's MEEGqc folder and its profiles, and in the output
  folder given to the calculation, also for split recordings (`split-01`), recordings with
  `acq`, `proc` or other parts in their name, and recordings in session folders. When several
  analyses hold results of the recording, the viewer asks which to show, newest first.
- "Load Annotations..." in the QC Viewer takes a subject folder, a session folder, the
  calculation folder or the MEEGqc folder, and says so; it loads the open recording's
  annotations when they are in the folder. "Scan for Annotations" finds recordings in session
  folders and split recordings. When nothing is found, the viewer says so under the
  annotations' heading, and what it searched.
- The subject list of a dataset (Scan... in the per-dataset table) no longer freezes the
  window while it reads a large dataset: the list opens at once and shows that it is reading,
  and a folder that cannot be read is said in a sentence.
- `globalqualityindex` (and the GUI's Global Quality Index) with a settings file that cannot
  be read stops before it makes anything, with the message the calculation gives (it names
  the file and says why). It stopped with a Python error (`KeyError: 'ch_types'`), or said
  nothing for a file naming no channel type MEEGqc analyzes, after making the first dataset's
  MEEGqc folder and a log.
- The QC Viewer loads the annotations of a recording even when one of its result files
  cannot be read (a SimpleMetrics file cut short by a crash): that file's annotations are left
  out and the line under the annotations' heading names it. One unreadable SimpleMetrics file
  used to leave every annotation of the recording out.
- Clicking QC Viewer in the main window while the viewer is open brings that window to the
  front with its recording and annotations. It opened a new window and dropped the open one
  without closing it, so the local server that shows a large report kept running. Closing
  the viewer now also frees that server's port.
- The QC Viewer recognizes a CTF recording (a `.ds` folder) opened after another recording;
  it looked at the name of the recording opened before.
- The QC Viewer no longer says that the stimulus file of a recording without a stimulus
  channel "could not be read": MEEGqc up to 1.2.0 wrote an empty one, which means no stimulus
  channel.
- The scripts `meg_qc/create_plots.py`, `create_dataset_plots.py` and
  `create_dataset_qc_plots.py` name the MEEGqc folder they read (the dataset's own when the
  output folder holds no calculation) and make no folder before the report starts; they
  named `<output>/<dataset>/derivatives` and made it, and its `dataset_description.json`,
  first.

### Changed

- For developers: `scripts/mutation.py` runs mutmut with `JOBLIB_MULTIPROCESSING=0` (and says so in the command
  `--prepare-only` prints): a test that starts joblib's worker processes in mutmut's own process made mutmut 3.10.0
  stop with a KeyError when they exited (`CONTRIBUTING.md`, "Mutation testing").
- For developers: `ECG_EOG_meg_qc.get_ECG_data_choose_method` and `_reconstructed_ecg` return the problems met
  (`reference_problems`) as a last value, `reconstruct_ecg_and_check` too; new `ECG_EOG_meg_qc.REFERENCE_PROBLEMS`
  and its codes, `mean_wave_problems`, `reconstruction_source`, `flat_average`, `flat_source_words`;
  `summary_report_GQI.noisy_reference`, `NOISY_REFERENCE_PROBLEMS`; `initial_meg_qc._absent_types_sentence`
  replaces `_absent_type_sentence` and `_meg_type_of_eeg_recording`.
- For developers: `scripts/explain_outputs.py` and `scripts/compare_outputs.py` build each set they look a table's
  rows or columns up in once: a table that gained or lost rows took minutes at 120,000 rows and did not end at the
  golden G2's 1.2 million (a million rows now take under a second), 20,000 columns took 3.5 minutes (now 2 s). New:
  `loading.record_samples`, `read_span`, `crop_of_file`; `channel_types.retype`, `reader_units`, `tsv_units`;
  `physio_leads.ecg_filter_length`, `find_heartbeats`; `ECG_EOG_references.heartbeat_epochs` (MNE's
  `create_ecg_epochs` with that filter); `ECG_EOG_meg_qc.is_flat`, `flat_channels_note`, `conditions_words`,
  `NO_HEARTBEAT`, `NOT_RANKED_FLAT`; `filtering._resampled` leaves out MNE's note on the amplitude copy's stimulus
  channels, which MEEGqc never finds events on; `check_3_conditions` gives `None` for each condition of a channel
  without a peak. The tests use the montage `colin27_1020` (`standard_1020` is removed in MNE 1.14).
- For developers: `ECG_EOG_meg_qc.find_t0_channels` returns the candidate points of the channels (a sorted list,
  empty without a peak) instead of one point, `align_mean_rwave` tries each, and `alignment_score` (new) chooses; `ECG_EOG_references._rank_against`
  returns the sentences of the types it did not rank as a third value; `ECG_EOG_meg_qc.without_edge_waves`,
  `unranked_type_note` and `with_type_notes` are new; `muscle_meg_qc.attach_dummy_data` returns the recording with its
  mirrored ends loaded, without marks at the joins.
- The aperiodic slope's figure draws the power spectrum each line was fitted to (the spectra the calculation stores
  with the fit, the type's average the mean of its channels'), the bins the fit left out ringed on the average, and
  its note says which bins were left out and that a straight line cannot follow a spectrum that bends (R squared says
  how well it does). It drew the stored PSD, with a note that the line "can sit a little off the drawn average". The
  whole spectrum stays in the PSD page's spectra figure.
- The subject report's STD and PtP maps open on each channel's value over the whole recording, the value the noisy
  and flat flags are decided on (`[STD] std_lvl`, `[PTP_manual] std_lvl`); each channel's median over the epochs
  (and for PtP its 95th percentile) is one click away. The choices say what they are ("STD of the whole recording",
  "Median STD of the epochs", "95th percentile PtP of the epochs"), the title and the color bar follow the choice, and
  the line under the map says which value the flags use.
- "QC results" replaces "The numbers" as the name of the sections holding the thresholds, the flagged channels and
  epochs and the values they are read from; with QC off these sections are not shown at all. "Quality metrics"
  replaces "Measures" where a reader sees it: the side menu's group, the section titles, "Quality metrics computed",
  the What to look at views and switch, the Overview's table, How to read this and the part descriptions
  (`--list-parts`, the app).
- The report's brand says which MEEGqc wrote it: its version beside the name ("MEEGqc 1.2.0"), "Subject report" or
  "Dataset report" under it, in every theme and at every width.
- The mouse wheel zooms a figure only after a click in it, 2-D and 3-D (3-D figures zoomed by the wheel at all now:
  the wheel was off for every figure without its own setting). Until then the wheel scrolls the page over the figure
  and a hint in the theme says "Click to zoom with the scroll wheel"; once clicked the figure is outlined in the accent
  and zooms until the pointer leaves it or Esc is pressed.
- A 3-D figure's rotation is chosen in the figure only (plotly's own buttons): the figure settings' "Rotation"
  (Turntable, Orbit) is gone.
- The continuous head localization (cHPI) coils' sines are removed, with MNE's `filter_chpi`, from the copies the
  measures read before they are filtered (`[Filtering] remove_chpi = True`; head motion, ECG and EOG read the
  recording with them; the line frequency stays in; a Maxwell-filtered recording, whose sines MaxFilter removed or
  reshaped, is left as it is, as MNE advises). A low-pass filter passed the corner where such a sine is cut
  at the end of the data into its last milliseconds, raising some gradiometers' whole-recording STD by up to 8 %
  (ds_camcan, two minutes: 13 channels more than 1 % off, none after), and the sines leaked into the muscle band
  and the top of the PSD. The simple metrics' `CHPI` block says whether they were removed. Set it to False to keep
  them; settings files of 1.2.0 and earlier get True.
- The aperiodic slope's table (`PSDAperiodic`) holds, after each channel's fit, the power spectrum it was fitted
  on (`Power_Hz_<frequency>`, the slope's own Welch spectrum); the simple metrics' `bins_left_out_hz` lists the
  bins the fit left out. A figure can draw the very spectrum the line was fitted to: drawn over the PSD table's
  spectrum (other bins, from 1 Hz) the line seemed to sit off it. The values of the slope do not change.

- A 0.1 Hz high-pass by default (`[Filtering] l_freq = 0.1`; it was 0, no high-pass). Without it the slow drift
  of a recording (electrode potentials settling, sweat, a sensor's offset creeping) dominated its whole-recording
  STD and PtP: in four of six EEG datasets of the test data the whole-recording STD was 10 to 1,000 times the typical
  STD of two-second pieces (Face13 634 against 6.9 µV), and the channels were ranked by their drift, almost unrelated
  to their noise; MEGIN magnetometers 8 to 16 times. At 0.1 Hz the spectra are untouched where they are read (PSD
  and the aperiodic slope start at 0.5 Hz). `l_freq = 0` keeps the drift, as before. A settings file you saved
  keeps its own `l_freq`: to get the new default, set `l_freq = 0.1` in it (or start from the defaults).
  Both filters pad each channel's ends by mirroring the signal (three periods of the filter's edge, at least a
  second: 30 s for the 0.1 Hz high-pass), because MNE's padding makes a step where a recording ends on a large signal,
  as MEGIN recordings with continuous head localization end on a sine of nanotesla. The high-pass rang with that step
  for tens of seconds: a camcan gradiometer's whole-recording STD was 22 times its value. The low-pass passed it into
  the last milliseconds: up to a third more on the same gradiometers.
- The filters by kind of measure. The amplitude measures (the whole-recording and per-epoch STD and PtP) read the
  recording high-passed at `l_freq`, low-passed at `h_freq` and resampled, and the epochs are cut from that same
  copy (they were cut from the filtered copy before resampling; their events are still found on the stimulus
  channels as recorded, since a resampled stimulus channel is not the one recorded: ds000246's UPPT001 holds no event
  at 2400 Hz and 217 at 1000 Hz). The spectral measures (PSD, the aperiodic slope,
  muscle) read it high-passed only: their own frequency settings choose their range, and the 140 Hz low-pass no
  longer bends the top of the spectrum (it kept 90 % of the power at 100 Hz, 64 % at 120, 25 % at 140, where the PSD
  ends and MEG muscle is scored). ECG, EOG and head motion read the recording unfiltered, as before. Still two
  temporary copies, as before.
- An EEG recording's 3-D map is drawn as BIDS Manager draws one: MNE's average head (fsaverage) with every electrode a
  small dark lit sphere, 4 mm in radius, on its scalp. The head is placed by anatomy, never slid until the electrodes
  touch it: by the recording's fiducials (the drawn nasion and ears are the recorded ones; its height adjusted within
  10 percent so the electrodes reach the scalp), else by its electrodes' 10-20 names (their places on the same head,
  MNE's `standard_1005`; the cap turned, moved and scaled onto them, never warped), else by its cap's own layout
  (MNE's template of the cap matched by its electrodes' names: BioSemi, EGI, Easycap and every cap MNE ships; a
  spherical template carried onto the head through BioSemi 64's 10-20 places). Fiducials that lie on one circle with
  the electrodes (a spherical template's, as EEGLAB writes them) are not taken for a head's. A cap nothing places
  (Face13's own layout: no landmarks, no 10-20 names, not a layout MNE ships) is drawn alone and the figure says why;
  an electrode more than 30 mm from the scalp (an ECG electrode on the chest, EOG electrodes) is drawn where it was
  recorded, said under the figure. Every montage MNE ships, and every dataset of the test data, is checked by the
  10-20 rule: the vertex and the equator (Fpz, T7, Oz, T8) at their places, no electrode by the eyes or the ear
  openings but the ear and mastoid electrodes. The measure is painted over the scalp where the electrodes are, each
  point the weighted mean of its nearest electrodes, and fades smoothly to the skin beyond them (from 0.7 to 1.2 of
  the electrodes' spacing away from the nearest, and beyond the outline the electrodes draw, as MNE's topographic maps
  end), so the face and the neck stay skin, also under a sparse cap of 19 electrodes. The Style menu: Color puts the
  measure on the Head (the default), on the Electrodes (each sphere by its own value, on the plain head) or on both
  (each sphere then rimmed in dark, so it stays outlined on a field of its own color), with one color bar in each;
  Head Hidden shows the montage alone, the electrodes carrying the measure, the camera fitted to them; Names writes
  each electrode's name beside it. Hover an electrode for its name, area and value, the scalp for the value there. The
  QC marks are the MEG maps' rings and squares over a white halo, each on its electrode's middle seen from any side
  (kept in front of it, toward the reader, as the head is turned). The head fills its card at every size and stays
  whole however it is turned about its vertical axis (the camera set for the card's own size, again after a resize or
  a tilt), ends on a straight, closed cut under the chin (fsaverage's own surface ended in a few large, uneven
  triangles) and is lit softly from above, as every head in the report (the light came from one side, which left half
  of a head turned toward the reader dark). The map was an egg-shaped surface fitted to the electrodes, with flat
  discs on it; the digitization draws the electrodes as spheres too. A recording whose electrodes are too few for the
  head shows them alone and says so.
- A MEG recording's 3-D map paints the measure over the helmet where the coils are, a smooth field fading to the
  helmet's own color beyond them, each coil in its own color and outlined (BIDS Manager's map); the Style menu's
  Color puts it on the Helmet, the Coils or both (the default), Helmet Hidden shows the coils alone, Head shows or
  hides the average head inside. That head is placed by the recording's fiducials and its height fitted to the
  digitized head points: it was scaled as a whole from the fiducials and drawn 8 to 23 mm inside the digitized scalp
  (now 4 to 13 mm, the median of each dataset's points; the drawn head keeps the fiducials' width and length, so a
  head wider than the average one still stands a little outside it).
- Every map of a value per channel has Names in its Style menu: each sensor's name beside it (a MEGIN location's
  channels once, "0112/3"; the prefix every name shares left out), on the 2-D map and in 3-D (only the sensors
  facing the reader), none over another or past the figure, and a line under the figure saying how many are written
  and, when some are left out, to zoom in or turn the map to read them. Reverse, beside the Color map, turns the
  colors around. A 3-D map has a button in its top left corner, in the theme's colors and never over what is drawn,
  that turns and zooms it back to where it opened (plotly's own reset buttons are gone from its mode bar).
- The subject report's STD and PtP maps open on each channel's median over the epochs (what the dataset report's STD
  map draws); the whole recording's value, and for PtP the 95th percentile over the epochs (the dataset report's PtP
  map's value), are one click away (the card's Value buttons, remembered with the layout; the title and the color
  bar say which). The whole recording's value holds every slow drift the data keep, so it reads higher.
- A turned 3-D map, a zoomed plot and the zoom of a 3-D map stay as the reader left them through a change of theme,
  reading mode or palette (the figure was drawn again from its first view).
- The aperiodic figure draws the whole stored spectrum, from its first frequency to its last (it stopped a little past
  the fit range), marks the fit range with two lines, and lists every channel's exponent and R squared in a table
  beside it (under it when the card is too narrow for both at their own widths), sorted by a click on a header; a
  click on a row shows that channel's spectrum and its fit. Show offers
  the type's average power with the calculation's fit (the exponent the report states) or the channels' geometric
  mean with the mean of their fits (as BIDS Manager fits it). Its area legend is under the plot, which is taller.
- Boxes by brain area: each area is one outlined zone with its color in the legend (each sensor's cell was outlined
  apart), the zones ending on the boxes' rounded hull, and every QC mark inside its own cell (marks stood over the
  neighbor boxes in MEGIN's dense frontal rows). Their Style menu offers the Color map and Reverse (the boxes'
  colors could not be chosen: the page dropped their Color map).
- With these maps the subject reports of the 21 datasets of the test data take 6.9 GB (6.6 GB before: the STD and
  PtP maps' other values, each in three views) and the dataset reports 527 MB (513 before); the reports build as
  fast as before (MOUS's subject reports 42 s, ds_meg_example_1's 18 s; a sensor layout's boxes and their zones are
  made once).
- A choice with more options than buttons can show is one dropdown: a top bar switch with more than 12 values (a
  dataset's 60 runs, a multi-dataset report's hundreds of datasets), and any row of buttons that would not fit on one
  line of the top bar, or on two of a card. It shows the current choice whole and steps to the previous and the next
  with its arrows (the left and right arrow keys too; the down arrow opens it); its list is searched as one types (a
  run by its number: "5" finds 05 first, then 50 to 59) and walked with the arrow keys, Page Up, Page Down, Home, End
  and Enter. A row that fits stays a row of buttons. A distribution of more than six groups (a dataset's 12 tasks)
  draws no legend: its axis names each group with its count, or the hover does.

- The dataset report is new: one page per dataset and modality holding what the dataset QA report and its QC
  report (a page per GQI attempt) held, QA and QC in one, built from the calculation's summaries, each recording's
  results and every GQI attempt found. It is the subject report's page (the same menu, top bar, cards, Style
  menus, palettes, layouts and "How to read this"). A menu on the left: About this report (the dataset: its
  subjects, recordings, tasks, channel types and systems, the MEEGqc versions and settings that computed them and
  every recording; the settings the calculation used, beside their defaults and descriptions, and each GQI
  attempt's; which columns of each GQI table hold a value; the files the report read; how it was built), Overview
  (the dataset in a few sentences and key numbers, every measure of every recording one dot each, the GQI of every
  recording), What to look at (the subjects ranked by the GQI, any measure or any flag; every recording, or
  subject, by every measure as robust z scores, or by what the thresholds flag; the epochs of the recordings that
  stand out; each subject across the tasks), a page per measure (STD, PtP, PSD, ECG, EOG, Muscle, Head motion) and
  the Quality index (the GQI by task, the points each part took away and the measures it scored, and every
  recording's GQI as a table). A measure's page: its values on the head as the subject report draws them (3-D on
  the helmet, a 2-D map, boxes by brain area), each channel the mean over the task's recordings (a channel missing
  from some recordings said under the map); one distribution figure of the recordings, every channel and every
  epoch, as a box, violin, histogram, density or cumulative distribution, raw or normalized, all made in the page,
  a dot per recording in its task's color (a violin opens as a box when a task has fewer than 10 recordings, too
  few for a density);
  the channel x epoch maps (STD, PtP); the spectrum profile, the power spectrum in log-log axes with the
  recordings' median aperiodic fit, and the aperiodic exponent on the head and as a distribution (PSD); the muscle
  score second by second (Muscle); where the ECG and EOG references came from; each recording's fingerprint (a
  color and a symbol per task, as its legend says); what
  the thresholds flag, one dot per recording; the numbers. The top bar switches the task (and All tasks with two
  tasks or more), the channel type (MAG and GRAD: the two types side by side, never pooled), the GQI attempt and
  QC: every threshold, flagged share, flag figure, GQI card and the Quality index hidden at once, the QA left.
  Measured on the 21 datasets of the test data (22 reports, every one built): 513 MB in all against 2,428 for the
  dataset QA and QC reports (0.14 to 0.47 of them per dataset: CamCAN 19 MB instead of 109, ds_meg_example_1 38
  instead of 222, MOUS 97 instead of 372, ds_eeg_example_1 10 instead of 38), built in 1 to 19 s instead of 8 to 58
  (CamCAN 3 s instead of 26, ds_meg_example_1 8 instead of 40, MOUS 19 instead of 58, ds_eeg_example_1 2 instead
  of 11), with 0.21 to 1.11 GB of memory at most instead of 0.30 to 2.55. In headless Chrome (software
  rendering) the first figure is drawn about 1 s after the page opens and a page of the menu within 20 ms (the
  median of three).
- One report per level, QA and QC in one, each with one flag (`run-meegqc-plotting`, and `run-meegqc --run-all`)
  and one choice in the app: `--subject-report` ("Subject report", `sub-<label>_desc-subjectReport_<meg|eeg>.html`),
  `--dataset-report` ("Dataset report", `desc-datasetReport_<meg|eeg>.html`), `--multi-dataset-report`
  ("Multi-dataset report", `desc-multiDatasetReport<date and time>_<meg|eeg>.html`) and `--all-reports` (every one
  the datasets given allow). With none, the subject reports, as before. The flags of 1.2.0 (`--qa-subject`,
  `--qa-dataset`, `--qc-dataset`, `--qa-multi-dataset`, `--qc-multi-dataset`, `--qa-all`, `--qc-all`, `--all`) stop
  the command with one sentence naming the flag that replaced each, and nothing runs; scripts and job files need the
  new flags. `--attempt N` and `--input_tsv` choose the GQI attempt a dataset report opens on (the latest by default;
  every attempt is in it). The reports MEEGqc 1.2.0 and earlier wrote under their names (`desc-subjectQaReport`,
  `desc-datasetQaReport`, `desc-multiDatasetQaReport`) are still found where those versions put them.
- The subject report is new: one page per subject and modality holding what the subject QA report and its QC
  summary held, built by `--subject-report` and the app's "Subject report"
  (`sub-<label>_desc-subjectReport_<meg|eeg>.html`). A menu on the left: About this report (the recording, its
  digitization in 3-D, the settings the calculation used beside their defaults and descriptions, the files the
  report read and how it was built), Overview, What to look at, a page per measure (STD, PtP, PSD with the
  aperiodic slope, ECG, EOG, Muscle, Head motion, Events) and the Quality index. A bar on top switches the task
  and the run, the channel type (MAG and GRAD together where a recording has both), the GQI attempt and the QC
  marks (thresholds, flagged channels and epochs, noise peaks: hidden at once, nothing drawn again), and offers
  Dashboard or Read, light or dark, the Plot settings (a palette for color vision deficiencies among them),
  grids, the layout and printing. Every figure is in a card that can be resized, moved, hidden or opened large,
  with a Style menu and its "How to read this"; the layout is remembered and can be saved as a file. Each map
  shows a measure on the head three ways: the sensors in 3-D on MNE's helmet with an average head inside (or
  MNE's average head under the EEG electrodes), the field interpolated in 2-D with contour lines, and boxes by brain area;
  every brain area has a color of its own, the midline areas too (the channel tables give a midline area its left
  neighbor's color).
  The channel x epoch maps, the long traces and the boxes are drawn by the page from their values, which the page
  holds once. A report is the same in either file layout but for the settings' output_format, the row
  `meegqc-convert-layout` rewrites. Measured on the 21 datasets of the test data (69 reports, every one built): 6.6 GB instead of 22.2
  (from 0.11 to 1.10 of today's per dataset: CamCAN 106 MB instead of 825, ds_meg_example_1 192 instead of 620,
  MOUS 560 instead of 1,960, ds_eeg_example_1 172 instead of 437), built in 14 s instead of 25 (CamCAN), 19
  instead of 30 (ds_meg_example_1), 41 instead of 104 (MOUS) and 18 instead of 27 (ds_eeg_example_1), with
  less memory (MOUS 3.5 GB instead of 5.7).
- The reports, measured before and after the report work of this release (the reports of three full datasets,
  CamCAN, ds_meg_example_1 and MOUS, built with the default options: every figure drawn the same and nothing left out;
  section 11 of the development plan has the table): subject reports 14 to 43 % smaller (MOUS's three 1,960 MB
  instead of 3,414) and built 61 to 69 % faster (MOUS's in 104 s instead of 341) with about half the memory (MOUS
  sub-V1028 6.2 GB instead of 12.9); dataset QA reports 44 to 60 % smaller (MOUS 363 MB instead of 907) and built in
  19 to 52 s instead of 67 to 138; the multi-dataset QA report across the three 654 MB instead of 1,496, built in 91 s
  instead of 240 with 4.0 GB instead of 8.4; the dataset QC reports built in 6 to 7 s instead of 41 to 44 and the
  multi-dataset QC report in 18 s instead of 77 (the dataset QC reports 2 to 3 MB larger: plotly.js is inside every
  page, so a report opens without a network connection). With `--compact` the subject reports are 84 to 92 % smaller
  than before (CamCAN's 77 MB instead of 962) and the dataset QA reports 61 to 75 %. In headless Chrome
  with WebGL in software (as on a virtual machine or a remote desktop), a dataset QA report shows its first figure
  after 2.7 to 4.2 s instead of 49 to 52 s, and opens its Plot settings panel in 30 to 43 ms instead of 0.3 to 1.2 s
  with 21 MB of memory instead of up to 1.1 GB; MOUS sub-V1028's subject report shows its first figure after 4.9 s
  instead of 6.8 and opens its panel in 6 ms instead of 0.85 s.
- The subject report's mean R wave and mean blink figures hold the rows of the reference table that hold the
  waveform: they held every row of it, one per sample of the recording, while the waveform fills only its first
  few hundred (CamCAN sub-CC320904's ECG figure held 542,000 points, 161 of them with a time). Every point, gap,
  hover text and axis range is the one shown before (a row inside the waveform without a time stays, so a gap
  stays a gap); drawn in headless Chrome, every image is identical. Measured on full datasets: the 31 such figures
  of the subject reports of CamCAN, ds_meg_example_1 and MOUS take 0.4 MB instead of 1,460 (28 % of those reports;
  CamCAN sub-CC320904's ECG figure 10 kB instead of 23 MB).
- A channel x epoch map (the dataset QA and multi-dataset QA reports' maps, the subject report's STD and PtP maps)
  stores each list of its channel names once, instead of a channel's name in every cell of its row, again in every
  variant its "Heat summary variant" and "Channel order" buttons switch to: the page puts the names back before a
  map or a button is drawn, so every hover text and every button does what it did (drawn with every button
  applied in turn, every state and image identical). Measured on full datasets: a dataset QA report 32 to
  51 % smaller (CamCAN 99 MB instead of 146, ds_meg_example_1 211 instead of 349, MOUS 363 instead of 736), the
  multi-dataset QA report across the three 654 MB instead of 1,213, the subject reports' STD and PtP tabs 285 MB
  instead of 576; built in the same time with less memory (MOUS's dataset QA report 2.5 GB instead of 4.5). With
  the change above, the subject reports are 13 to 45 % smaller (CamCAN 275 MB instead of 314, MOUS sub-V1028 745
  instead of 1,339) and take less memory (MOUS sub-V1028 6.2 GB instead of 9.8).
- The subject report's first sentence says what is true of it as one page and as a split folder:
  "This report consolidates all metrics of the subject. Figures are drawn when their tab becomes
  visible." It said "into one HTML file".
- The arrays a figure's controls give its traces (the buttons under a figure that switch its view,
  its heat summary variant or its channel order) are stored in plotly's binary form where that is
  shorter, as the figures' own numbers are since this release; every control does what it did.
  They were most of the numbers still stored as text. Measured on full datasets: a dataset QA
  report 146 MB instead of 174 (CamCAN; ds_meg_example_1 349 instead of 428, MOUS 736 instead of
  904), the multi-dataset QA report across the three 1,213 MB instead of 1,487, a subject report
  1.6 to 4.7 % smaller; the QC reports as they were. Building the dataset QA reports takes less
  memory (CamCAN 0.95 GB instead of 1.09, MOUS 4.5 instead of 5.3, the multi-dataset QA report 6.9
  instead of 8.2).
- A report page stores its figures more compactly and draws every one of them as before: it holds
  each plot style (plotly template) once instead of once per figure, and a figure's numbers kept in
  lists are stored in plotly's binary form. This saves more than the plotly.js every page now holds
  (see Fixed) in the large reports, measured on full datasets: a dataset QA report 174 MB instead of
  178 (CamCAN; MOUS 904 instead of 906), the multi-dataset QA report across CamCAN,
  ds_meg_example_1 and MOUS 1,487 MB instead of 1,496, a subject report about 0.2 % smaller. A
  dataset QC report, small to begin with, grows by plotly.js less what it saves (CamCAN 9.7 MB
  instead of 7.4). Building a subject report takes up to 1.3 GB less memory (CamCAN 2.4 GB instead
  of 2.7, MOUS 5.7 to 9.9 instead of 6.9 to 11.1): its page holds plotly.js with its few characters
  beyond ASCII escaped, so Python holds the page at one byte a character instead of two.
- The reports are built two to six times faster, and nothing in them changes. Measured on full
  datasets: a subject report in 9 s instead of 21 (CamCAN) and in 58 s instead of 192 (a 64-minute
  MOUS recording), with up to 1.8 GB less memory; a dataset QA report in 19 s instead of 67 (CamCAN)
  and in 54 s instead of 138 (MOUS); a dataset QC report in 7 or 8 s instead of 41 to 44 (the report
  of both modalities is now built only when `--output_report` names a file, the only case in which
  it is written); across CamCAN, ds_meg_example_1 and MOUS, the multi-dataset QA report in 94 s
  instead of 240 and the multi-dataset QC report in 19 s instead of 77.
- Messages, logs, report texts, labels and window titles have no em or en dashes (a colon, a
  period, a comma or parentheses instead; a range is written with a hyphen). The QC Viewer's
  window is titled "MEEGqc QC Viewer".
- Report labels say amplitude where they called the values of the PSD tables power: those
  tables hold the amplitude spectral density (the square root of the power spectral density),
  and the mains and harmonics shares, the PSD noise percent and the band shares are made from
  it ("Mains relative amplitude"; the dataset report's PSD profile is drawn against
  "Amplitude spectral density"). The values are unchanged; the column descriptions say so too.
- The column descriptions say what the summary row `noisy < <N> perc` (`flat < <N> perc`) of
  the tables of flagged epochs holds: True when more than N percent of the channels are noisy
  (flat) in the epoch, whatever its name suggests (name and values kept); that the GQI
  table's `Muscle_events_total` counts the samples the muscle z-score was computed at, not
  events (value kept); and that the `Time series`, `Muscle` and `Head` columns of the channel
  tables are not filled by this version, and where those values are.
- The reports and the Global Quality Index still build nothing from outputs of 1.0.7 or
  earlier (a `Meg_QC` folder), and now say how to convert them, with the command for each
  dataset (`meegqc-convert-layout <its Meg_QC folder> --to meegqc --in-place`); they asked for
  the calculation to be run again.
- Results are kept in a folder per subject first, then the modality:
  `calculation/sub-01/[ses-1/]meg/` (up to 1.2.0 `calculation/meg/sub-01/[ses-1/]`), and a
  subject's report and metric logs in `reports/sub-01/meg/` (up to 1.2.0 `reports/meg/sub-01/`).
  This is the order BIDS has, so the folders read
  the same in the MEEGqc and the BIDS output layout. Tools that read MEEGqc's results by their
  path, such as CBRAIN, need the new folders for results computed with this release. MEEGqc
  itself still reads results of earlier versions in the old order: the reports, the Global
  Quality Index, `meegqc-summarize` and the QC Viewer work on them as before, and a summary
  written for them goes beside them.
- A dataset's QA and QC reports are at the top of `reports/`, the modality only in their name
  (`reports/desc-datasetReport_meg.html`), and
  the reports across datasets in `reports/multi-dataset/` of the first dataset's MEEGqc folder
  (in the output folder when one is given). Up to 1.2.0 both were in `reports/meg/` and
  `reports/eeg/`, beside the subjects' folders. Reports of earlier versions in those folders are
  still found.
- With an explicit report path (`run-meegqc-plotting --output_report`, the GUI's report path),
  the multi-dataset QA and QC reports go beside it with the modality in their name
  (`comparison_meg.html`), as a dataset's reports do; they were put in a `meg/` or `eeg/`
  folder beside it. A folder given as the path receives the multi-dataset QA report under its
  usual name; it went to `<parent>/meg/<folder name>_meg.html`, outside the folder. One rule for
  every report: with `--split-output`, each is the folder named like its file
  (`comparison_meg/`); the help of `--output_report` says the rule.
- A conversion to the other file layout (`meegqc-convert-layout`) writes each converted report a
  block at a time: it read the page whole and wrote a copy with its settings row changed. Measured
  on the fixture's 20-minute recording (a 398 MB subject report): the conversion peaks at 0.5 GB
  instead of 1.6, in the same time and with the same files; writing the converted files took
  0.01 GB more than at its start instead of 1.1 GB.
- The GUI's choice of where the MEEGqc folder sits in an output folder is now labeled "Folder
  placement" (it was "Layout"), so that it is not taken for the new "File layout".
- A recording saved in parts (`split-01`, `split-02`) is one recording, as MNE reads it, so its
  results are named without `split`: `sub-01_task-rest_desc-STDs_meg.tsv`, up to 1.2.0
  `sub-01_task-rest_split-01_desc-STDs_meg.tsv`. The same goes for its log, its Global Quality
  Index summary and its name in the summaries' tables and the QC Viewer. Results of earlier
  versions named with `split-01` are read as that recording, and the QC Viewer finds them from
  any part of the recording. `proc` and `recording` stay in the names, since they mark other
  data (a MaxFiltered copy, one of several setups recorded at once).
- MEEGqc runs on Python 3.11 to 3.14. Python 3.10 reached its end of life in October 2026,
  and the libraries MEEGqc now uses need 3.11 or newer.
- The installers (installer 2.1.0) install Python 3.12. Run over an installation on Python
  3.10, installer 2.1.0 builds its environment again on Python 3.12 and installs its plugins
  again.
- Updating an existing installation on Python 3.10: MEEGqc 1.1.2 and earlier offer this
  release, but pip keeps 1.1.2 (it cannot run on Python 3.10) and the offer comes back at
  the next start. Run installer 2.1.0, or install MEEGqc into an environment with Python
  3.11 or newer. From this release on, the update button moves an installer installation to
  Python 3.12, the installers' Python, by itself when a new release needs a newer Python than
  the installation has (to the first Python the release runs on, when that is newer still),
  so running the installer afterwards keeps the environment instead of building it again.
- Every library moves to its newest release: MNE 1.13.2, NumPy 2.5 (2.4 on Python 3.11),
  SciPy 1.18 (1.17 on Python 3.11), pandas 3.1, plotly 7.2 (the reports carry plotly.js 4.1),
  matplotlib 3.11, joblib 1.6 and ancpbids 0.4. NumPy and SciPy are declared, since MEEGqc
  uses them directly. PyQt6 and PyQt6-WebEngine stay at 6.11: their next releases run on
  macOS 14 and later only.
- numba is no longer needed. The peak-to-peak metric has one computation, with NumPy and
  SciPy, which finds the documented peaks (see Fixed). On a 20-minute MEGIN recording (306
  channels, 368 epochs) it takes 16 s, against 55 s with numba and 274 s without; on a
  9-minute one 8 s, against 5 s and 123 s. It no longer copies all the epochs of a recording
  at once. The `numba_version` setting is no longer read: a settings file that still has it
  gets "These settings are not used by this MEEGqc and are ignored: [PTP_manual]
  numba_version.", and the Settings editor no longer shows it. Without numba, MNE computes
  head positions with NumPy instead of numba's faster arithmetic: on MEEGqc's CTF test
  recordings the head-motion values move by up to 6e-10 relative, and rotations that are zero
  up to rounding (about 1e-16 rad) read differently.
- Results agree with those of the earlier libraries to 1e-9 relative, most to 1e-15, and
  no flag, count or index changes on the test datasets. The largest moves come from SciPy
  1.18's FFT, which MNE's filters use: muscle z-scores, reconstructed ECG and EOG traces and
  MEGnet's component time courses by up to 1e-9 relative. Values that are zero up to
  rounding can read 0.0 or about 1e-16. MEGnet's class probabilities move by up to 0.0006,
  because matplotlib 3.11 draws the component maps MEGnet classifies slightly differently;
  every component keeps its class.
- The noisy and flat epoch tables write `True` instead of `1.0` in their `mean` column:
  pandas 3 keeps the column's true-or-false type. It holds the same thing as before (every
  channel's mean read as true or false).
- In CTF gradiometer topographies, two sensors whose positions differ only in the
  seventeenth digit can be drawn in the other order: pandas 3.1 reads numbers exactly.
- `montage = auto` tries MNE 1.13's `colin27_1005` and `colin27_1020`, the positions of
  `standard_1005` and `standard_1020` under their new names, and the log names them so.
- A dataset is always read from its folder: ancpbids 0.4 would load a
  `.ancpbids-dataset.pickle` found in it instead.
- The dataset QA, dataset QC and multi-dataset reports read the summaries the calculation
  stores instead of reading every recording's results and computing them again, so they spend
  their time drawing. The CamCAN dataset QA report (3 recordings) takes 1 min 44 s instead of
  3 min 58 s, of which computing 0.02 s instead of 2 min 9 s; a 10-recording dataset 2 min 27 s
  instead of 12 min 49 s. A dataset report on outputs of an earlier version writes the
  summaries it lacks first (5 s on CamCAN, 26 s on the 10 recordings) and says so in its log.
- The dataset reports' muscle figures show the recordings second by second: for each second,
  the spread over recordings of that second's highest muscle z-score. They lined the
  recordings up by sample, so recordings at different sampling rates, or with a missing
  score, were compared at different times.
- A recording without a stimulus channel gets no stimulus file (`desc-stimulus`). Up to
  1.2.0 an empty one-byte file was written, and the subject report listed it among its
  sources.
- The EOG channel is chosen by the shape of the blinks it carries, not by its position or its
  energy. On 15 benchmark recordings the right channel was chosen 15 times (the first channel:
  5, MNE's energy rule: 13), and recordings without blinks no longer report dozens of false
  blinks per minute. The EOG table gains `blink_polarity`, `blink_amplitude_uV`,
  `blink_times_noise`, `carries_blinks` and `channel_choice`.
- MEGnet has three modes: `off`, `fallback` (the default: only when a recording's own ECG or
  EOG is missing or fails) and `always`. The ECG reference is taken from the recording, then
  from a plugin, then from MNE's reconstruction, and every ECG and EOG result records where its
  reference came from (`reference_source`, also in the GQI tables).
- Recordings are read lazily and a whole recording is no longer copied before processing,
  which lowers memory use.
- The calculation no longer reads its own earlier results when it reads a dataset, and its
  worker processes no longer read the dataset at all, so a run starts faster on a dataset that
  holds many results.
- Subject reports start at once on datasets with many recordings. Before drawing anything they
  searched all the outputs by name thirty times, and each search took longer the more
  recordings there were: the first report started 5 min 46 s after the command on 200
  recordings and about 4 hours after it on 720 (one search took 8 min 19 s there); now after
  1.5 s and 2.3 s.
- The calculation lists a dataset's recordings once for all its subjects instead of searching
  the whole dataset again for each one: on 720 recordings the first recording was computed
  2 min 44 s after the command, now after 1.6 s.
- MEEGqc writes its own `dataset_description.json`, with one `GeneratedBy` entry per version
  that wrote to the folder.
- The GUI uses bundled typefaces on every system: Inter for the interface and JetBrains Mono
  for logs and terminals.
- The active-tasks text in the GUI shortens itself instead of widening the window.
- US spelling throughout texts, figure titles and controls. The "Color map" control was
  renamed with it, so its saved plot setting resets once. Settings keys and output column
  names keep their names.
- `make_derivative_meg_qc` and `run_calculation_dispatch` return the analyses they wrote
  into (`Analysis.root` is where the results are).
- The example scripts `meg_qc/miscellaneous/examples/run_calculation_module.py` and
  `run_plotting_module.py` take the dataset, the output folder and the other choices on their
  command line (`python run_calculation_module.py <dataset> --output <folder>`); they held the
  paths of one developer's computer.
- The subject report's Global Quality Index card says its rows come from the Global Quality
  Index tables (one per attempt and modality) instead of spelling out the folder pattern
  `summary_reports/group_metrics/{meg,eeg}/...`, which named one output layout's places.

### Removed

- Four files of others' that were never part of the package and held machine paths: `docker/nohup.out` (a 2023
  run log), `notebooks/tryout.ipynb`, `notebooks/ancp_err.py` and `summary_statistics/get_mean_STD_list.py` (git
  history keeps them).

- The dataset QA and QC reports' builders, replaced by the dataset report (QA and QC in one,
  `meg_qc.report.dataset_build.make_dataset_reports`): `make_dataset_plots_meg_qc` and
  `make_dataset_qc_plots_meg_qc` and every function of `meg_qc/plotting/meg_qc_dataset_plots.py` and
  `meg_qc_dataset_qc_plots.py` that only they used (2,694 lines).
- The multi-dataset QA and QC reports' builders, replaced by the multi-dataset report
  (`meg_qc.report.multi_build.make_multi_dataset_reports`), and the code only the old reports used: the modules
  `meg_qc/plotting/meg_qc_multi_dataset_plots.py`, `meg_qc_dataset_qc_plots.py`, `meg_qc_dataset_plots.py`,
  `meg_qc_plots.py`, `report_page.py`, `report_split.py`, `lazy_figures.py`, `distribution_figures.py`,
  `figure_help.py`, `row_labels.py`, `settings_panel.py`, `shared_values.py`, `split_style.py`,
  `style_controls.py`, `tab_processes.py`, `control_arrays.py`, `trace_arrays.py` and `topomap_2d.py` (12,447
  lines), and the functions of `page_sections`, `lossy_arrays`, `payload_json`, `universal_plots` and
  `reference_sources` that no report reaches any more.
- `meg_qc/run_megqc.py`, an older copy of `run-meegqc` that no command or document used: it
  named a folder that does not exist and waited for an answer at the keyboard. Use
  `run-meegqc` (or `python -m meg_qc`).
- The `prompt_toolkit` dependency, and with it the subject report's interactive selector
  that nothing called. The per-metric HTML reports of `universal_html_report`
  (`make_joined_report`, `make_joined_report_mne`, `make_summary_qc_report`) and eight
  figure functions of `universal_plots` that nothing called were removed too.
- `.readthedocs.yaml`: the documentation is the site at
  https://ancplaboldenburg.github.io/megqc_documentation/, and the Read the Docs build it
  described could not run any more (its Sphinx sources were removed earlier).

### Added

- The ECG and EOG blocks of a recording's simple metrics list what went wrong in finding their reference,
  `reference_problems` (`[]` when nothing did): `lead_too_noisy` (the recorded ECG failed its checks and is not
  used), `lead_noisy_used` (it failed them and is used, `[ECG] drop_bad_ch = False`), `lead_without_heartbeat`,
  `reconstruction_failed_checks`, `reconstruction_from_flat_channels`, `plugin_failed_checks` (MEGnet's reference
  stood in and failed its checks), `mean_wave_unexpected_shape` (the mean heartbeat or blink of the reference used)
  and `no_eog_channel`. GQI 1 judges a reference noisy by that list instead of by words of the block's description,
  which any rewording changed without a word said; its values are those it had: it counts the problems whose words
  it looked for (a recorded ECG too noisy or without a heartbeat, a mean wave of an unexpected shape, no EOG
  channel), and, as it always did, not a problem met before the channels were ranked against the recording's own
  recorded or reconstructed reference. Outputs written before the list (MEEGqc 1.2.0's among them) are judged by
  their words, as before.
- The reports say how the calculation prepared each recording before its quality metrics read it: the projectors
  (SSP) the file holds and whether they were applied (`[GENERAL] apply_projectors`), the head-localization (cHPI)
  signal removed at its frequencies or why not, each channel type's typical amplitude against what its sensors can
  record, and the channels typed from channels.tsv or by their names (About > Recording; the dataset report's "How
  each recording was read" and counts; the multi-dataset report per dataset). A recording whose typical amplitude is
  implausible (ds_007262: EEG at 62 V, microvolts written as volts) says so at the top of every page that shows its
  amplitudes, with the value as stored and as the report shows it; the dataset and multi-dataset reports name the
  recordings and datasets. Nothing is rescaled.
- The reports show the channels the calculation did not rank against the ECG or EOG reference apart from the ranked
  ones. A channel type none of whose channels was ranked (every one flat at the events) says the calculation's
  sentence where its channel figure, map and numbers would be. A channel left out of its type's ranking (flat at
  the events) is out of the channel figure, the map and the counts, which count the ranked channels, and is named
  with its reason under the figure and the map, in the numbers ("Channels ranked", "Not ranked"), the Overview's
  key numbers and What to look at. The dataset report lists such recordings on its ECG and EOG pages, the
  multi-dataset report counts them per dataset. An ECG channel in which no heartbeat was found makes its line of
  the metric log a warning and its note a warning, as the calculation's former words ("too noisy") did.
- GQI 2, beside the Global Quality Index (GQI 1, unchanged and still the GQI the reports show). Every calculation
  now stores, for each recording, the measures GQI 2 is made of (`desc-FamilyMeasures`, beside its results, with
  the MEEGqc version and the settings that computed them), in units that mean the same on every system, site,
  duration, channel count and sampling rate: Channels (percent of channels flat, their robust amplitude as recorded
  below the floor a working sensor cannot go under or their samples repeating the previous one more than half of
  the time, or unusually variable, their robust amplitude a robust outlier of their type), Segments (percent of the
  recording's 2-second segments lost to jumps, stuck or saturated stretches, or many channels unusually variable or
  flat at once), Line noise (the line frequency, its harmonics and any frequency you list, in dB above each channel's
  own background, per channel and per 10 seconds: the typical level and the extent; the head localization coils'
  frequencies and the brain's peaks are reported, never counted), Cardiac and Ocular (the percent of each
  channel's variance its heartbeats or blinks explain, against the same at random times; the median channel; also
  the percent of time in blinks), Muscle (percent of time in muscle events, in seconds, where GQI 1 counts a switch)
  and Head motion (MEG with head localization: percent of time farther than 5 mm from the start). A family that
  applies but was not measured is marked missing, never perfect; head motion is not part of EEG's GQI 2. Every GQI
  attempt, the calculation's and the `globalqualityindex` command's, scores the stored measures without computing
  the metrics again and writes GQI 2 beside GQI 1: each recording's (`desc-GlobalQualityIndex2Attempt<N>`, JSON)
  and a table per modality (`.tsv`) with GQI 2, its range, its two groups (Signal integrity, Physiological
  artifacts), every family's status, score and measure, every channel type's own columns, and the usable data: the
  percent of time and of channels free of every problem found. Each family scores 1 to 100 between two anchors,
  GQI 2 is their weighted geometric mean (equal weights), and a family that is missing takes its typical score with
  the GQI's range at the corpus' 5th and 95th percentile. New `[GlobalQualityIndex]` settings: `version` (1, the
  default: GQI 1 stays the GQI; 2 for the reports to show GQI 2, once they do), `missing` (typical or ignore),
  `weight_<family>`, `good_<measure>` and `bad_<measure>` (empty: the standard anchors), and the family measures'
  own settings (`channel_outlier_k`, the flat floors, the segments' length and thresholds, `jump_ratio`, the line
  noise pieces and threshold, `environmental_frequencies`). Changing a weight or an anchor makes a "custom" GQI 2,
  written beside the standard one, which is always there. The anchors are provisional: calibrated on two minutes of
  at most two recordings of each local test dataset; the final ones come from the full recalculation before the
  release.
- For developers: GQI 2 lives in `meg_qc/calculation/gqi2/` (`definitions`, the measures by data pass in `amplitude`,
  `line_noise`, `physiology`, `timeline`, their record in `measures`, the scoring in `scoring`, the attempt in
  `attempt`) with its standard anchors in `anchors.json` (package data), written by `scripts/gqi2_calibration.py`
  from stored family measures over a corpus, pooled per modality (the good anchor the corpus' best tenth, the bad
  anchor a stated meaning, how the scores spread, the typical scores, their origin). `scoring.rescore` scores stored
  measures again with any settings or anchors file. Tests: `tests/test_gqi2_*.py` (the formula, the plan's worked
  example, each measure against numpy, SciPy and MNE, a dose-response per family and the invariance to cropping,
  half the channels, resampling and units on synthetic recordings), `tests/realdata/test_gqi2_same_session.py`
  (Signal integrity across runs of one session, on the light corpus runs' outputs, `MEEGQC_LIGHT_OUTPUTS`).
- The summaries hold GQI 2's family measures. A recording's `desc-Summary` has a block `gqi2_measures`: its family
  measures as the calculation stored them (each family's status, value, why it is missing, unit, scored measures and
  each channel type's own values, the usable time and channels, the versions and settings that computed them), with
  the lists left in `desc-FamilyMeasures` (channel names, lost segments, intervals); the dataset's
  `desc-DatasetRecordings` has 33 `gqi2_*` columns beside GQI 1's `gqi_*` ones (every family's status and measures,
  the references' sources, the blink time, the muscle seconds, the head displacement, the usable data, and the
  values of the row's channel type), each described in the table's sidecar. GQI 2's scores are not in the
  summaries: they belong to a GQI attempt, and the `globalqualityindex` command makes new attempts from the same
  measures, so the reports read them from the attempt they show. A Summary is made again when the recording's family
  measures change; summaries made before (form 3) are made again from the stored outputs by the reports or by
  `meegqc-summarize`, nothing computed again. A recording computed before GQI 2 (MEEGqc 1.2.0 or earlier) has
  `gqi2_measures: null` and its columns `n/a`.
- For developers: what GQI 2's reports read and say is defined once for the three report levels.
  `meg_qc/gqi2_reading.py` reads, through `meg_qc.outputs`, a recording's family measures (or its Summary's block),
  its GQI 2 in an attempt (standard and custom, their ranges, groups, families and anchors), a dataset's GQI 2 table
  of an attempt with its versions, anchors' origin and scoring settings, which GQI an attempt shows (`[GlobalQualityIndex]
  version` of its settings, 1 when they name none), and what a comparison of datasets may compare; every absence is
  an `Absence` with a code (released outputs and attempts made before GQI 2 read unchanged). `meg_qc/gqi2_words.py`
  holds every name and sentence those reports show (families, groups, measures, statuses, anchors, custom score,
  provisional anchors, the headline, every absence and difference). `meg_qc/summary_gqi2.py` makes the summaries'
  block and columns; `meg_qc/reference_tables.py` holds the rule by which an EOG reference table holds no blink.
  GQI 2's table columns are defined once in `meg_qc/calculation/gqi2/definitions.py` (`MEASURE_COLUMNS`,
  `TYPE_COLUMNS`, `EXTRA_COLUMNS`), for its attempt tables and DatasetRecordings.
- The multi-dataset report is new: one page per modality across two datasets or more, QA and QC in one, built from
  each dataset's summaries and GQI tables (`--multi-dataset-report`, the app's "Multi-dataset report"; it replaces
  the multi-dataset QA and QC reports). The subject and dataset reports' page (menu, top bar, cards, Style menus,
  palettes, layouts, "How to read this", light and dark, Dashboard and Read). About this report: every dataset (its
  MEEGqc folder, recordings, subjects, tasks, channel types, the MEEGqc versions that computed it, its GQI attempts
  and the one shown, a link to its own report or the command that builds it), each dataset's settings (chosen by
  dataset), the columns of the GQI tables and how the report was built. Overview: the datasets side by side, each
  linked to its report with the median of its recordings' GQI, and each quality metric's mean in every dataset (a dot
  per dataset at the mean of its recordings, a bar over their middle half), with QC on the GQI and each share the
  thresholds flag the same way. What to look at: every recording of every dataset, each quality metric with the
  datasets as groups and pooled. A page per quality metric (STD, PtP, drift, PSD, ECG, EOG, muscle, head motion): its
  distribution with the datasets as groups, or the datasets and their tasks (box, violin, histogram, density or
  cumulative, raw or normalized; more than six groups lie in rows), each recording's fingerprint by dataset, what the
  thresholds flag by dataset and task, the QC results per dataset (each number named: the median of the recordings,
  their 25th to 75th percentile); where each dataset's ECG and EOG references came from (recorded, reconstructed,
  MEGnet's) and how far MEGnet's events agreed; the aperiodic exponent by dataset. The Quality index: the GQI, the
  points each part took away and what it scored, by dataset and task, each dataset in its attempt shown (`--attempt`
  where it has it, else its latest), and each dataset's median GQI and points lost as a table. Numeric axes keep
  their tick labels level at every width (fewer ticks where they would meet). A dataset whose EEG values are in
  another unit (a surface Laplacian) is left out of the amplitude figures, which say so. The dataset reports' own
  figures can be drawn in the report under a dataset switch (`--add-parts per_dataset`, or one page's:
  `--add-parts std.per_dataset`), which makes it one self-contained file; by default it links to each dataset's
  report. Hundreds of datasets: the dataset switch and the settings' choice become a list with search. Measured on
  the light corpus (13 MEG and 10 EEG datasets, two minutes of two subjects each): built in 4.8 s with 0.25 GB of
  memory at most, 11 MB (MEG) and 9 MB (EEG), against 254 s, 4.3 GB and 975 MB for the multi-dataset QA and QC
  reports it replaces; with every dataset report's figures (`--add-parts per_dataset`) 37 s, 1.4 GB, 194 and 28 MB.
- A multi-dataset report builds first the dataset reports it links to that are missing or older than their
  calculation, side by side as the plotting's jobs allow (`--njobs`), each said in the log; a dataset whose folder
  cannot be written gets its report beside the multi-dataset report (`dataset-reports/<dataset>/`), linked there.
  `--no-dataset-reports` builds none: such a dataset is listed without a link, with the command that builds its
  report. The app asks once, before the run, listing each missing report with its modality and about how long it
  takes: "Build them" or "Continue without". On the light corpus the 22 dataset reports were built first in 14 s
  with `--njobs 4`.
- A Download control in every figure's corner: PNG at the screen's resolution, twice and four times it, and SVG for
  the 2-D figures (3-D only PNG). The image is the figure as the reader sees it, in the current theme, with its view
  and its choices, the card's title above it and what the page writes over it (the channel names, a 3-D map's QC
  marks, a channel's aperiodic fit). Its file name says what it is: the dataset, the recording (or the task), the
  figure, its view and channel type, and the resolution (`ds_camcan_sub-CC320904_task-smt_meg_std-map_3d_mag_2x.png`).
- A Drift page in the subject report, under Quality metrics, built like the STD page: each channel's drift size on
  the head (3-D, the 2-D map and boxes by brain area, EEG and every MEG channel type), its distribution over the
  channels with the threshold, each channel's slow part over the recording (centered on its own mean, the channels'
  median bold, the drifting channels drawn over them with QC on) and the QC results; How to read this says what drift
  is, how it is computed and what a drifting channel usually means (EEG: contact, gel, sweat, cable; MEG: a sensor's
  offset, slow field changes). Drift is in the Overview's key numbers and in What to look at. The dataset report has a
  Drift page too (each channel's mean drift over the task's recordings on the head, the recordings' median drift and
  every channel's drift by task, the share of drifting channels, the QC results), a Drift card in its Overview and
  drift in its rankings and recording map. Outputs without drift (MEEGqc 1.2.0's, or `[GENERAL] Drift = False`) have
  no Drift page, and About this report says why.
- About this report states each recording's filters by kind of quality metric (the amplitude band of STD, PtP and
  their epochs, with the low-pass the recording was filtered at when the setting lies above its Nyquist frequency; the
  spectral high-pass of the PSD, the aperiodic slope and muscle; ECG, EOG and head motion unfiltered), the drift's
  cutoff, and for EEG the reference recorded (eeg.json's EEGReference) and the one applied with its details:
  the channels left out of a robust average and why, the bipolar pairs, the electrodes left out or without a
  position, the head model of REST and the surface Laplacian, the unit of the values. The dataset report says the
  same over its recordings. Outputs from before the filters were split are described as they were filtered.
- Maps say when electrodes have no position ("10 of 58 electrodes have no position, so they are not on the map: ..."),
  a bipolar reference's pairs are drawn at the midpoints of their electrodes with their names written, and after a
  surface Laplacian every EEG figure and table is in µV/m² (the data's own unit, V/m²; the summaries' units column
  still says µV).
- A warning when a channel type's typical amplitude (its channels' median STD over the analyzed recording) is
  outside what such a sensor can record: EEG 1e-8 to 1 V, magnetometers 1e-15 to 1e-6 T, gradiometers 1e-14 to
  1e-4 T/m, each with its source in the simple metrics' `AMPLITUDE_CHECK` block, and in the log. Nothing is
  rescaled. ds_007262's EEG is 62 to 73 V: its files hold microvolts written as volts (the header says 0.1 µV per
  unit, the values are a million times too large), which the report can now say.
- `meegqc-convert-layout` names a recording's outputs as its raw file is: MEEGqc 1.0.7 and 1.1.0 named the outputs
  of a raw `run-01` with `run-1` (through ancpbids), so a later calculation named the same recording `run-01` beside
  them and later reports counted it twice. The raw names come from the dataset beside the folder, else from its
  settings snapshot's list; the plan lists what it renamed; the original stays unless `--in-place`.

- Drift, a measure of its own (`[GENERAL] Drift = True`): the slow part of every channel's signal, below `[Drift]
  freq_max` (0.1 Hz, the high-pass: drift is what the high-pass removes from the other measures), measured on the
  referenced recording before the high-pass: each channel's mean over one-second blocks, low-passed (IIR, zero
  phase). Per channel its size (the slow part's standard deviation), range and trend (per minute); a channel drifts
  when its size is above the mean of its type's plus `[Drift] drift_lvl` (1) times their standard deviation. Stored
  as the `desc-Drift` table (the channel table's names, types, brain areas and positions, the three values, and the
  slow part every 2 s) and the SimpleMetrics block `DRIFT`. A recording shorter than three periods of `freq_max` has
  none. The whole-recording STD squared plus the drift size squared is the STD without the high-pass, squared.
- Eight EEG references (`[EEG] reference_method`, read ignoring case): `average` (default), `robust_average`
  (PREP's: broken channels found and left out of the average, again until the set is stable; no channel is
  interpolated; every threshold a `robust_*` setting with PREP's default), `median`, `REST` (with a sphere head model
  fitted to the electrodes, made once per electrode layout), `laplacian` (the surface Laplacian: values in V/m²),
  `bipolar` (`[EEG] bipolar_pairs`: the 10-20 `longitudinal` double banana, `transverse`, `nearest` neighbors for
  numbered caps, or pairs written out; each pair a channel placed between its electrodes), `none`, or channel names
  (`Cz`; `M1, M2`). A choice a recording does not allow keeps its recorded reference, said. What was applied, the
  recorded reference, the channels left out and the unit are stored (SimpleMetrics `EEG` / `reference`). The settings
  editor offers the choices and takes typed channel names and pairs.
- The aperiodic (1/f) slope of the power spectrum, computed with the PSD: per channel, and per recording and channel
  type as the fit of that type's average spectrum (the global value), with the channels' median and interquartile
  range and the number of poor fits; never pooled across channel types. A straight line through log power against
  log frequency from 0.5 to 40 Hz, the line frequency's bins left out (as BIDS Manager fits it), on a power spectrum
  of its own with 0.25 Hz bins, so the PSD's own outputs do not change; specparam's model (fooof's when specparam is
  missing) when `[PSD] slope_method = specparam` and either is installed, said when neither is. Settings `[PSD]
  slope_freq_min`, `slope_freq_max`, `slope_method`, `slope_step_size`, `slope_poor_r_squared`; a filter of
  `[Filtering]` that changes the spectrum's power near the fit's edges has those bins left out, said. Stored as the
  `desc-PSDAperiodic` table (one row per channel), the SimpleMetrics block `PSD_aperiodic`, the channel summary's
  `aperiodic_exponent` and `aperiodic_r_squared`, the recording summary's and DatasetRecordings' `aperiodic_*`
  values and DatasetChannels' exponent means, for the reports.
- The digitization of every recording, stored as the `desc-Digitization` table: the landmarks (NAS, LPA, RPA),
  the head-position coils, the head-shape points, the EEG electrodes, each MEG sensor's position, orientation and coil
  type, and the device-to-head transform, in the head frame, in meters, each with where it came from (the
  recording, its BIDS dataset's files such as a CTF `headshape.pos`, or a standard montage). A CTF recording's coils
  are coils, never taken for its landmarks. The BIDS layout also writes each recording's coordinate system file
  (`desc-meegqc_coordsystem.json`, with its landmarks and head coils) and a MEG recording's head shape
  (`desc-meegqc_headshape.pos`). `meegqc-summarize` and `meegqc-convert-layout` say which recordings of an earlier
  version have none.
- `[GlobalQualityIndex] correlation_threshold` (0.8 by default, the value it always had): a channel counts as highly
  correlated with the ECG or EOG above it, for the GQI's correlation measure and the summaries. It was fixed in the
  code. The GQI tables name the threshold they counted with.
- A line "How to read this" under every figure of the subject QA report (MEG and EEG). It unfolds into four short
  parts: what the figure shows, how to read it, what a problem looks like, and the settings that change it (named
  as `[Section] key` of the settings file). Every text was checked against the code that computes what its figure
  draws. The notes that stood under some figures are these lines now, corrected where they said something else: the
  muscle figure's note said values over the threshold are marked, while it marks the highest peak above it within
  the set distance (`min_distance_between_different_muscle_events`), and said MNE's function computes it, while
  MEEGqc runs its own copy of it. The lines also say what some figures' names do not: the ECG and EOG channels'
  three figures ("Highest correlation-magnitude channels", ...) split the channels by a similarity score, the
  correlation times the channel's amplitude ratio. The line is a standard disclosure element (it opens with the
  keyboard too, and screen readers announce it), collapsed until opened; a page holds each explanation once (each
  file of a split report those of its own figures), and the texts are kept as plain data the documentation can use.
  The dataset-level and multi-dataset-level reports get theirs with the report redesign.
- The GUI's "QA/QC plotting" tab (and Run ALL) has the report options: the preset "Compact", a checkbox per
  option (stimulus channels as events, split into one file per page, long traces as an envelope, long traces and
  heatmaps in 32-bit floats) and the parts of the reports chosen as a tree of checkboxes: each report chosen (Subject,
  Dataset, Multi-dataset), its pages, their parts, made from the one list `--list-parts` prints, each with its
  description on hover. The parts built by default are ticked, those built only when asked for are marked
  "(optional)", and a report's information is always built (not untickable). The tree makes the same choice as
  `--parts`, `--skip-parts` and `--add-parts`, and its reports are those the command line builds with the same flags,
  byte for byte but the time they were built. An option that leaves something out is marked "(lossy)"; "Compact"
  ticks and unticks its options and shows partly ticked when only some are. A run with no part ticked is refused
  with a sentence. The choices are remembered.
- `--trace-envelope` (`run-meegqc-plotting`, and `run-meegqc --run-all`) keeps of each long trace of
  more than 4,000 samples in the subject reports (the ECG and EOG references, the muscle z score) its
  first and last sample and the lowest and the highest sample of each of 2,000 equal spans of its
  samples: every point drawn is a real sample at its real time, so every peak and dip stays and a
  hover shows a true value, but zooming in shows this envelope, not every sample. The card of such a
  trace says so. Measured on subject reports: CamCAN sub-CC320904 18 MB instead of 35, MOUS sub-A2004
  34 instead of 149, ds_007181's eight-hour sleep recording 9 instead of 686; the other reports hold
  no such line. Off by default.
- `--float32-heatmaps` (the same two commands) stores the values of every heatmap (the channel x
  epoch maps, the cohort overviews), and the values their controls switch them to, as 32-bit floats
  instead of 64-bit: a value read from a heatmap has about 7 significant digits instead of 16 (every
  value within float32 rounding, at most 6e-8 of itself; NaN stays NaN). A hover shows the digits it
  showed but for a value on a rounding boundary of those digits, whose last digit can be one apart
  (22 of the 4 million values of MOUS's dataset QA report), and the maps look the same (drawn, at
  most 8 of 1.2 million pixels differ, by 1 of 255 in a color). A page built with it says so.
  Measured on full datasets: dataset QA reports 14 to 18 % smaller (MOUS 606 MB instead of 736), the
  multi-dataset QA report 17 % (1,002 MB instead of 1,213), subject reports 1 to 5 %, in the same
  time and with up to 0.9 GB less memory; the QC reports hold no heatmap. Off by default.
- `--compact` (the same two commands) turns on every option that makes the reports smaller without
  leaving a part out: `--trace-envelope`, `--float32-traces` and `--float32-heatmaps` (each stays a
  flag of its own; a page lists those three). What is lost is what they lose: long traces show their envelope when zoomed in, long traces and heatmap values
  have about 7 significant digits. Combine it with `--split-output` or `--parts` by giving both.
  Measured: subject reports 51 to 99 % smaller (CamCAN sub-CC320904 17 MB instead of 35, MOUS
  sub-A2004 27 instead of 149, ds_007181's sleep recording 8 instead of 686), dataset QA reports 18
  to 20 %, dataset QC reports 7 to 11 %, the multi-dataset QA report 19 % (984 MB instead of 1,213)
  and the multi-dataset QC report 16 %.
- `--parts`, `--skip-parts` and `--add-parts` (`run-meegqc-plotting`, `run-meegqc --run-all` and the plotting's
  Python functions) choose the parts of every report from one list of them, which `--list-parts` prints: a part
  by its id (`subject.std.map`), the start of one (`subject.std`, `std`) or its name (`channel_epoch_map`),
  separated by commas. `--parts` builds only the parts given (every part by default), `--skip-parts` leaves some
  out, `--add-parts` adds some (among them those built only when asked for). A part left out is not read or
  drawn, and each page names what it leaves out, so that a missing part is never read as missing data; a
  report's header, menu and report information are always there. A selector that names no part stops the
  command with the closest ids; one that leaves a report nothing stops it with a sentence. The app's report
  options choose the measures. With `--parts psd`, MOUS sub-A2004's subject report is built in 1.7 s instead
  of 11.5 and is 11 MB instead of 149 (CamCAN sub-CC320904 0.9 s instead of 4.5, 9.5 MB instead of 35).
- `--float32-traces` (the same commands) stores the long traces of the subject reports (the ECG and EOG
  references, the muscle z score) as 32-bit floats instead of 64-bit: a value read from such a trace has about 7
  significant digits instead of 16, the reports smaller (CamCAN sub-CC320904 27 MB instead of 35, MOUS sub-A2004
  91 instead of 149, ds_007181's eight-hour sleep recording 347 instead of 686). Off by default.
- `--split-output` (the same two commands) writes each report as a folder named like its file:
  `index.html` (the header, the first tab, the settings and links to the other pages, with their
  sizes), one page per other top tab (`01-std.html`, `02-ptp-manual.html`, ...) and plotly.js once
  (`plotly-<version>.min.js`), which every page of the folder loads by its name: keep the folder
  whole. Each page has the report's header and links to the index and to the tabs before and after
  it, in the page's own colors (its open tab's blue); every figure is the single page's. A dataset QA
  report's index holds its first tab, its heaviest, and opens as the single page does. The folders
  are the size of the single pages (each page repeats the styles: +0.1 %), built 2 to 10 % slower,
  with 0.1 to 1.6 GB less memory. A subject report's folder holds `index.html` (its Overview), one
  page per entry of its menu (`01-about.html`, `02-findings.html`, ...), plotly.js and the report's
  style sheet and script once; each page holds only its own figures.
  `meegqc-convert-layout` converts a split report, and a report written in one form replaces an
  earlier one of the same name in the other.
- A report built with any report option says so under its header, in one line listing the
  options (made from their definition): "Report options: --parts psd --split-output".
- The outputs can be written in one of two file layouts. `meegqc`, the default, is the layout
  of every earlier version, which tools such as CBRAIN read. `bids` makes `calculation/` a BIDS
  derivative dataset: beside MEEGqc's tables it holds a README, a `.bidsignore` and the files
  BIDS defines, which BIDS tools read: per recording `desc-meegqc_channels.tsv` (each channel
  with its quality measures), `desc-meegqc_events.tsv` (the heartbeats, blinks and muscle
  bursts MEEGqc found), a plugin's synthetic ECG and EOG as `recording-<plugin>_physio.tsv.gz`,
  and a MEG recording's head motion in `motion/`, each with its JSON. Choose it with
  `output_format = bids` in the `[GENERAL]` section of the settings file, with
  `run-meegqc --output_format bids` (which overrides the file), or in the GUI with "File layout"
  under the output folder. The calculation's choice is kept in its settings copy and in
  `profile_manifest.json`; the Global Quality Index, the reports, `meegqc-summarize` and the QC
  Viewer read each analysis in the layout it was calculated in. A value that names no layout
  is refused with a sentence naming the two.
- MEEGqc never writes both layouts into one folder. A calculation in one layout into a folder
  (or profile, or output folder) that holds the other, or a report or Global Quality Index run
  that would, stops before writing anything, with a sentence saying which layout the folder
  holds and what to do: choose that layout, write into another folder, or convert the folder
  with `meegqc-convert-layout`. Profiles of both layouts can sit in one MEEGqc folder.
- `meegqc-convert-layout FOLDER --to meegqc|bids` converts MEEGqc outputs from one file layout
  to the other without computing anything: a MEEGqc folder with all its profiles, or one
  profile's folder. By default it writes a converted copy beside the original
  (`derivatives/MEEGqc-bids`; a profile's as `<id>-bids` beside it) and leaves the original
  as it is; `--output DIR` writes the copy as `DIR/MEEGqc`, which every command reads with
  `--derivatives_output DIR --output_layout literal`; `--in-place` replaces the folder with
  its converted copy; `--dry-run` says per analysis what it holds, what will be converted,
  made, copied unchanged and left out, and where, and writes nothing. The converted folder is
  written into a temporary folder first and checked: every file is read in both layouts and
  must hold the same values, or nothing is put in place and the differences are listed. A
  failure, also while the folder is being swapped in place, leaves the original as it was.
  The converted folder is complete: its settings copies and profile manifest say its layout
  (so a rerun with `existing_config_policy = latest_saved`, the GQI and the reports add to it
  without a refusal), its summaries stay up to date, the summaries outputs of earlier versions
  lack are written, the BIDS layout's channels, events, physio and motion files are made from
  the tables, and each `dataset_description.json` gets a `GeneratedBy` entry for the
  conversion. Files MEEGqc did not write are copied unchanged and listed (in the BIDS layout's
  `calculation/` also in its `.bidsignore`); a run's temporary files are not copied. Files in
  the forms earlier versions wrote that MEEGqc reads (the modality folder before the subject,
  names with `split-01`, the `Meg_QC` folder) are converted to today's places. Each conversion writes its
  log, with its timings, in the converted folder's `logs/`. Exit status 0 converted (or the
  folder is in that layout already), 1 a difference or an error stopped it, 2 refused before
  anything was written (the destination exists, for example).
- `meegqc-convert-layout` converts the outputs of the released versions 0.6.4, 0.7.9, 1.0.7,
  1.1.0, 1.1.2 and 1.2.0 (in the dataset, in an output folder, with profiles) to today's form
  of either layout, every value kept; this was checked on folders those versions wrote. What
  becomes of what only earlier versions wrote: their `dataset_description.json`, a copy of the
  raw dataset's description, is replaced by MEEGqc's own (the version that computed the
  results, the raw dataset's DOI as `SourceDatasets`); the one-byte stimulus file of a
  recording without a stimulus channel is left out; files no command reads any more (0.6.4's
  per-metric reports and GQI figures) are kept unchanged, at their place in the MEEGqc layout
  and in `retired/` in the BIDS layout, named in its `.bidsignore` and README. The conversion
  lists each of these.
- Every table's columns are described: at the top of `calculation/`, one JSON file per kind of
  table (`desc-STDs_meg.json` for the `desc-STDs` tables, `_eeg` for EEG) says what each
  column of those tables holds, with its unit. BIDS applies such a file to every table of that
  name below it. Written at the end of every calculation.
- The calculation stores the summaries its reports derive: for each recording, one row per
  channel (`desc-ChannelSummary`), one row per channel type and epoch (`desc-EpochSummary`),
  the highest muscle z-score of each second (`desc-MuscleProfile`), the PSD over channels at
  each frequency (`desc-PSDProfile`) and its scalars with the MEEGqc version and the settings
  that computed it (`desc-Summary`, JSON); for each dataset,
  at the top of `calculation/`, one row per recording, per channel, per second of muscle
  score and per channel and epoch of each task (`desc-Dataset...`), with an index of what
  they were made from. They are written after each recording's metrics and at the end of
  every run, also a resumed one, and made again when a recording is added, removed or
  computed again. The muscle profile is per second, so recordings at different sampling
  rates line up by time. Every number equals what the reports compute.
- A dataset report says near its top when its recordings were computed by different MEEGqc
  versions or settings, naming how many recordings each version and settings computed.
- A command, `meegqc-summarize <folder>`, writes these summaries for outputs of earlier
  versions from their metric files, without computing any metric again; nothing else in the
  folder changes. `--rebuild` writes them all again.
- Timings: every calculation, report and Global Quality Index log ends with a table of how long
  the work took, and the same in two files beside it, each with every column filled on every
  row: `logs/<log>_timings.tsv`, one row per level (the whole run, the dataset, each subject,
  each recording), saying what it is made of ("2 recordings", "11 stages"), when it started and
  ended, and its elapsed and summed times in seconds and as a duration; and `logs/<log>_stages.tsv`
  (calculation only), one row per stage of the dataset and of each recording, in words
  ("Peak-to-peak") and as MEEGqc names it (`PTP_manual`), with the process that did it. Every level has
  its elapsed time, measured on the clock from its first start to its last end, so
  recordings computed at the same time are not added up: each recording, each subject (from its
  first recording's start to its last one's end), the dataset (its summaries and BIDS files
  included), each subject's report and the subject reports together, the dataset and
  multi-dataset reports, the Global Quality Index, and a whole run over several datasets or
  reports (in the run's last log). Beside it stands the time of its parts added up, which shows
  how much the parallel workers saved.
- Durations show only the units they need (`2.6 s`, `42 s`, `6 min 13 s`, `2 h 05 min 03 s`,
  `1 d 03 h 00 min 12 s`), in the terminal, the logs, the timings files and the GUI, with one
  decimal under ten seconds and whole seconds from ten seconds on. Every unit
  (`0 d 00 h 06 min 13 s`, `0 d 00 h 00 min 02.6 s`) is an option: GUI Settings, Durations,
  Fixed width. The choice holds for the commands run in a terminal too. Without the GUI, write
  `duration_format = fixed` under
  `[display]` in MEEGqc's preferences file (`~/Library/Application Support/MEEGqc/preferences.ini`
  on macOS, `%APPDATA%\MEEGqc\preferences.ini` on Windows, `~/.config/MEEGqc/preferences.ini` on
  Linux). Any other value is refused when a command starts, with a sentence naming the two.
- Code-quality checks for contributors: ruff, codespell, a quality workflow, pre-commit hooks
  and `CONTRIBUTING.md`.
- Code-quality metrics for contributors: `scripts/quality_metrics.py` measures the cyclomatic
  complexity of every function, the maintainability index of every module, the duplication
  ratio with the duplicated blocks, each module's fan-in, fan-out, instability and blast
  radius, each class's coupling, line and branch coverage and the tests, and writes
  `quality/REPORT.md`. CI holds them against the committed `quality/baseline.json`: nothing may
  get worse than the baseline (`CONTRIBUTING.md`, "Code-quality metrics").
- For contributors: `scripts/golden_runs.py` runs five whole analyses (calculation, Global
  Quality Index and reports, in each place an output can go) on a source tree or a commit, and
  `scripts/compare_outputs.py` compares their outputs with a reference run, so a change that
  must not alter any output can be checked (`tests/README.md`).
- For contributors: a stricter code-quality standard for new and changed code, checked in CI
  against the base of each change (`scripts/quality_metrics.py --base`): a new or changed
  function of cyclomatic complexity 10 or less, a new module of 1,000 source lines or less (a
  longer one may not grow), a new class using 15 other classes and modules or fewer, no new
  duplicated block or import cycle, each module's coverage held at its floor, 95 % of the
  changed lines and 90 % of their branches run by the tests, and every exclusion from a
  measurement with its stated reason. The maintainability index is reported, not enforced. The
  report lists the release targets with what each part of the package still lacks, and
  `scripts/mutation.py` runs mutation testing (mutmut, in the `dev` extra) on chosen modules
  with chosen tests (`CONTRIBUTING.md`, "Code-quality metrics" and "Mutation testing").
- For contributors: one light check for every change, `scripts/light_check.py`: ruff, codespell,
  the tests without data (spread over several processes with pytest-xdist, now in the `dev`
  extra) and each GUI test file with coverage measured as CI measures it
  (`scripts/ci_coverage.py`, which hides what the `dev` extra does not install), the quality
  check against the change's base, the golden runs and the light corpus runs (every test
  dataset, two minutes of two subjects, and a MEGnet run; `scripts/corpus_runs.py`) compared
  with the base commit's, and MEGnet's tests; each part's verdict and time, and a sentence for
  each failure. Every difference between two runs' outputs is said by kind
  (`scripts/explain_outputs.py`). `corpus_runs.py --full` is the end phase's before and after.
  Ruff now refuses a `# noqa` that silences nothing, and the quality check counts every `# noqa`
  of the package with its reason (`CONTRIBUTING.md`, "How to test").
- For contributors: the light check's `megnet` part runs every test that skips where MEGnet is not installed,
  found by its own skip (a `pytest.skip`, `skipif` or `importorskip` whose reason names MEGnet, in the test, at
  the top of its module or in a fixture it asks for), besides the test files named for MEGnet; each GUI file in a
  process of its own, and the number run in the summary. It ran three files from a list in the script, which
  missed a test of `tests/test_ecg_eog_reference.py` that needs MEGnet.
- For contributors: the calculation (`meg_qc/calculation/` and its `metrics/`) meets the code-quality standard, its
  values unchanged: no function above cyclomatic complexity 10, no module above 1,000 source lines, no duplicated
  block, no import cycle. Its long modules are split by purpose: the settings file is read in
  `calculation/settings_reading.py`, a recording in `calculation/loading.py`, the filters are
  `calculation/filtering.py`, the brain areas `calculation/lobes.py`, a raw dataset's recordings
  `calculation/raw_recordings.py`, the ECG and EOG measures by their reference
  `calculation/metrics/ECG_EOG_references.py`; the GQI summary's flattening is in `summary_report_GQI.py`. Callers
  import from the new places. Synthetic recordings with heartbeats, blinks, muscle bursts and stimulus pulses of known
  times (`tests/fixtures/synthetic_meeg.py`) test the calculation without data: 97.6 % of its lines and 92.3 % of its
  branches run, measured as CI measures (78.6 % and 67.4 % before). Its functions may not rise above complexity 10
  again (the quality check's owner `Q1` is done). No test opens a browser: `tests/conftest.py` makes Plotly's
  `show()` and the `webbrowser` openers fail the test.
- For contributors: the summaries, the console scripts' module, the run timings and the outputs' folders meet the
  code-quality standard, every output and report unchanged (a pure refactor: the golden and light runs and their
  reports equal those before). `meg_qc/summaries.py` (1,897 source lines) is split by purpose:
  `summary_tables.py` (finite values, the quantiles, a summary table's cells), `summary_records.py` (a recording's
  files and its tables as arrays), `summary_values.py` (what is derived from one recording), `summary_recording.py`
  (a recording's summary files and `SUMMARY_KEYS`), `summary_dataset.py` (a dataset's), `summary_freshness.py`
  (whether summaries are up to date, the settings snapshot of a recording, what earlier outputs lack) and
  `summary_reading.py` (what the dataset reports read: `prepare`, `read_dataset`); `summaries.py` keeps what the
  calculation and the reports call by its name (the measures GQI 1 scores, the mains frequency, `robust_normalize`,
  `numbers`, `Provenance`, `summarize`, `write_recording_summaries`, `record_of`). `meg_qc/test.py` keeps the
  console scripts' functions and the dispatchers the GUI calls; their command lines are in
  `meg_qc/commands/parsers.py` (`memory_guard_kwargs`, renamed from `_memory_guard_kwargs`), the datasets a run is
  given in `meg_qc/commands/datasets.py` (`LegacyOutputs` is there now), the reports a plotting run builds in
  `meg_qc/commands/reports.py`; `create_plots.py` and `create_dataset_plots.py` share their arguments. The import
  cycle of `meg_qc.logs`, `meg_qc.outputs`, `outputs.files`, `outputs.location` and `meg_qc.timing` is gone: the
  folder names and `Analysis` are in `meg_qc/outputs/folders.py`, `outputs.location` imports `outputs.files`, and a
  log's timings files are made by `timing.timings_tsv` and `timing.stage_timings_tsv` (renamed from
  `write_timings` and `write_stage_timings`) and written as bytes by `meg_qc.outputs.write`. Callers import from
  the new places. No function of these modules is above complexity 10 and no module above 1,000 source lines.
