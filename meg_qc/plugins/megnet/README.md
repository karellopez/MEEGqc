# MEGnet for MEEGqc

A MEEGqc plugin. It adds MEGnet's heartbeat and eye-movement components to
MEEGqc's ECG and EOG metrics, as reference signals.

[MEGnet](https://github.com/nih-megcore/MegNet) (Treacher et al., NeuroImage
2021) is a neural network that labels the independent components (ICA) of a MEG
recording as heartbeat (cardiac), blink, eye movement (saccade) or other. This
gives MEEGqc an ECG and an EOG reference from the MEG data itself: analysed on
its own every time (`independent`), standing in for a missing or failing ECG/EOG
channel (`fallback`), or both.

## Install

From the MEEGqc GUI: **Plugins**, then **Install** next to MEGnet. Or:

```bash
meegqc-plugins install megnet
```

MEGnet's own code is part of MEEGqc; this installs the libraries it needs,
`megnet-neuro` (also `pip install meg_qc[megnet]`), which brings PyTorch and Keras
(about 1 GB). On Linux, pip installs the CUDA build of PyTorch (several GB)
unless the CPU build is installed first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

The model weights are downloaded from HuggingFace the first time MEGnet runs.

## Which recordings

MEGnet runs only where it was trained, and says why it skips any other
recording:

- MEG from MEGIN (Vectorview, TRIUX), CTF, 4D/BTi or KIT systems. Not OPM, not
  EEG.
- At least 20 good magnetometer channels (or CTF/KIT axial gradiometers) with
  sensor positions.
- At least 105 s long: MEGnet classifies two 60 s windows that overlap by 15 s.
- Sampled at 250 Hz or more.

## Settings

The `[MEGNET]` section of MEEGqc's settings (**Global settings...** in the GUI):

| Key | Default | Meaning |
|---|---|---|
| `ecg`, `eog` | `independent` | `off`; `fallback` (stands in for the recorded or reconstructed reference when there is none or it fails its checks); `independent` (analysed on its own every time, whatever the recorded or reconstructed reference gave); `both` |
| `ecg_lowpass_h_freq`, `eog_lowpass_h_freq` | `40`, `20` | Low-pass for the component's average heartbeat or blink and its plotted trace, in Hz; `0` = none. Detection uses its own band |
| `combine_components` | `False` | Combine several components of a class (each at unit variance, turned to the sign of the most probable) instead of using the most probable one |
| `max_components_per_class` | `2` | With `combine_components`: at most this many |
| `probability_threshold` | `0.9` | With `combine_components`: a further component must reach this probability |

MEGnet's classes are fixed by its trained model and are not settings.

`MEGQC_MEGNET_GPU=1` runs MEGnet on the GPU. By default it runs on the CPU,
because many recordings in parallel each reserving GPU memory ran out of it.

## How MEEGqc runs it

- **The input is prepared by MEEGqc**, a minute at a time: the MEG channels
  (CTF with third-order gradient compensation), resampled to 250 Hz. megnet-neuro
  would read the whole file again at its own sampling rate (about 11 GB for a
  47-minute CTF recording at 1200 Hz).
- **MEEGqc combines MEGnet's 60 s windows itself**, with the same model and the
  same input scaling: megnet-neuro 0.3.6 leaves out the window that starts at
  0 s and the one that ends the recording, and weighs the windows with a Python
  loop over every sample.
- **Heartbeats and blinks are found in either direction**: an ICA component's
  sign is arbitrary, and a jump in the recording (a CTF file's zero-padded end)
  is a huge step in every component. Heartbeats are found with MNE's QRS
  detector, blinks above a threshold set from one-second maxima.

Checked against recorded channels (2026-11): MOUS (CTF), heartbeats 98 % of
them matching the recorded ECG within 80 ms and 95-99 % of those found, blinks
93 %; CamCAN (MEGIN), heartbeats and blinks 100 %; ds003483 (MEGIN),
heartbeats 96-100 %, blinks of a subject blinking 19 times a minute 89 %.

## Outputs

MEEGqc writes MEGnet's references as `desc-ECGchannelmegnet` and
`desc-EOGchannelmegnet`, every channel ranked against them as
`desc-ECGsmegnet` and `desc-EOGsmegnet`, and every ICA component with its class
probabilities and what it was used for as `desc-ECGcomponentsmegnet`. When the
recording also has a recorded (or reconstructed) reference, the MEGnet reference
table says how far their events agree. The subject report shows all of it in a
MEGnet tab.

## Tests

```bash
pytest tests/test_megnet_plugin_code.py     # needs neither MEGnet nor test data
```

Real-data tests are in MEEGqc's suite (`tests/realdata/test_megnet_plugin.py`)
and run when this plugin is installed.
