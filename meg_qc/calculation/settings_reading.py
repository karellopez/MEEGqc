"""Reading a settings file: every section MEEGqc reads, each key with its
type and its default for files of earlier versions, the snapshot a run
saves of it, and the file layout it chooses. A value MEEGqc cannot use is a
:class:`SettingError` that names its section and key, its value and why."""
import configparser
import os
from typing import List, Optional

import numpy as np

from meg_qc.outputs import analysis_for, find, newest_first
from meg_qc.outputs.location import OUTPUT_FORMAT, output_format_named
from meg_qc.plugins.registry import settings_for_run as plugin_settings_for_run


# Canonical set of channel types the package can process.
SUPPORTED_CH_TYPES = {'mag', 'grad', 'eeg'}


class SettingError(ValueError):
    """A setting of a settings file that MEEGqc cannot use. The message
    names its section and key, its value and why: ``[STD] std_lvl = high:
    it must be a whole number``, ``[Filtering] method is missing``, ``the
    section [STD] is missing``."""


def _setting_error(section: str, key: Optional[str] = None, value: Optional[str] = None,
                   why: str = "") -> SettingError:
    if key is None:
        return SettingError(f"the section [{section}] is missing")
    if value is None:
        return SettingError(f"[{section}] {key} is missing")
    shown = f"[{section}] {key} = {value}" if str(value).strip() else f"[{section}] {key} is empty"
    return SettingError(f"{shown}: {why}")


class _SettingsFile(configparser.ConfigParser):
    """A settings file whose readings name the setting they fail on
    (:class:`SettingError`): a missing section or key, a value that is not
    of its type, a value configparser cannot interpolate."""

    def __getitem__(self, section):
        if section != self.default_section and not self.has_section(section):
            raise _setting_error(section)
        return _Section(self, section)

    def get(self, section, option, **kwargs):
        try:
            return super().get(section, option, **kwargs)
        except configparser.InterpolationError as exc:
            raise _setting_error(section, option, super().get(section, option, raw=True),
                                 f"it cannot be read ({exc.message})") from None

    def _typed(self, read, what: str, section, option, **kwargs):
        try:
            return read(section, option, **kwargs)
        except SettingError:
            raise
        except ValueError:
            raise _setting_error(section, option, self.get(section, option, raw=True),
                                 f"it must be {what}") from None

    def getint(self, section, option, **kwargs):
        return self._typed(super().getint, "a whole number", section, option, **kwargs)

    def getfloat(self, section, option, **kwargs):
        return self._typed(super().getfloat, "a number", section, option, **kwargs)

    def getboolean(self, section, option, **kwargs):
        return self._typed(super().getboolean, "true or false", section, option, **kwargs)


class _Section(configparser.SectionProxy):
    """A section of a :class:`_SettingsFile`: a missing key is a SettingError."""

    def __getitem__(self, key):
        if not self.parser.has_option(self.name, key):
            raise _setting_error(self.name, key)
        return self.parser.get(self.name, key)


def _required_number(section, key: str) -> float:
    """The number ``section[key]`` holds; missing or blank, a SettingError
    (the GQI weights are summed)."""
    value = _number_or(section, key, None)
    if value is None:
        raise _setting_error(section.name, key, "", "it must be a number")
    return value


def _numbers(section_name: str, key: str, text: str) -> List[float]:
    """The comma-separated numbers of a setting's ``text``."""
    try:
        return [float(item) for item in str(text).split(',')]
    except ValueError:
        raise _setting_error(section_name, key, text, "it must be numbers separated by commas") from None


def _number(section_name: str, key: str, text) -> float:
    """The number a setting's ``text`` is."""
    try:
        return float(text)
    except ValueError:
        raise _setting_error(section_name, key, str(text), "it must be a number") from None


def _number_or(section, key: str, empty):
    """The number ``section[key]`` holds; ``empty`` when it is blank."""
    text = section[key]
    return _number(section.name, key, text) if text else empty


def _known_settings() -> configparser.ConfigParser:
    """The settings this MEEGqc reads: its own settings.ini."""
    known = configparser.ConfigParser()
    known.read(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'settings', 'settings.ini'))
    return known


def _plugin_keys() -> dict:
    """Each installed plugin's section and the keys it reads there."""
    from meg_qc.plugins.registry import plugins as installed_plugins

    plugin_keys = {}
    for plugin in installed_plugins():
        if plugin.settings_section:
            own = configparser.ConfigParser()
            own.read_string(plugin.default_settings)
            plugin_keys[plugin.settings_section] = (
                set(own[plugin.settings_section]) if plugin.settings_section in own else set())
    return plugin_keys


def _ignored_settings(config: configparser.ConfigParser, known, plugin_keys: dict) -> List[str]:
    """The sections and keys of ``config`` that neither MEEGqc (``known``)
    nor an installed plugin (``plugin_keys``) reads."""
    shared = set(config.defaults())
    ignored = []
    for section in config.sections():
        if section in plugin_keys:
            ignored += [f'[{section}] {key}' for key in config[section]
                        if key not in plugin_keys[section] and key not in shared]
            continue
        if section not in known:
            ignored.append(f'[{section}]')
            continue
        ignored += [f'[{section}] {key}' for key in config[section]
                    if key not in known[section] and key not in shared]
    return ignored


def _report_ignored_settings(config: configparser.ConfigParser) -> None:
    """Name the settings this MEEGqc does not read, so a changed behavior is
    never silent: a typo, a plugin that is not installed, or an option that
    moved (MEGnet's megnet_* keys in [ECG]/[EOG] are now its plugin's
    [MEGNET] section)."""
    known = _known_settings()
    ignored = _ignored_settings(config, known, _plugin_keys())
    if not ignored:
        return
    print('___MEGqc___: These settings are not used by this MEEGqc and are ignored: '
          + ', '.join(ignored) + '.')
    if any('megnet' in item.lower() and not item.startswith('[MEGNET]') for item in ignored):
        print('___MEGqc___: MEGnet is a plugin now: install it with '
              '`meegqc-plugins install megnet`; its options are its [MEGNET] section '
              '(ecg/eog = off, fallback or always).')


def settings_snapshot(given, output_format: Optional[str] = None) -> bytes:
    """The bytes of the settings snapshot a run on the settings file
    ``given`` writes (``used_settings``): the file, completed with the
    section (or keys) of every installed plugin it lacks (the plugin then ran
    with those defaults, and the copy should say so), and saying the file
    layout the run wrote (``output_format``, when given: the command line or
    the GUI may have chosen another than the file's, or the file may be
    older than the setting). Byte for byte when nothing is missing or other;
    otherwise in the file's own encoding (configparser reads with the
    locale's, so a Windows file saved as ANSI is not UTF-8)."""
    import locale
    from meg_qc.outputs.location import formats
    from meg_qc.plugins.registry import with_plugin_sections

    with open(given, "rb") as src:
        data = src.read()
    # latin-1 decodes any bytes and writes them back unchanged: the last
    # resort, which never fails.
    for encoding in ("utf-8", locale.getpreferredencoding(False), "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    completed = with_plugin_sections(text)
    if output_format is not None:
        completed = formats.recorded(completed, output_format)
    return data if completed == text else completed.encode(encoding)


def output_format_in(config_file_path) -> str:
    """The file layout a settings file chooses: its ``[GENERAL]
    output_format`` (``[DEFAULT]`` in an older file without ``[GENERAL]``),
    the default when it has none (files of 1.2.0 and earlier). A value that
    names no layout is refused with a ValueError naming the accepted ones."""
    config = configparser.ConfigParser()
    config.read(config_file_path)
    section = config["GENERAL"] if "GENERAL" in config else config["DEFAULT"]
    return output_format_named(section.get(OUTPUT_FORMAT), f"{OUTPUT_FORMAT} in {config_file_path}")


def output_format_of_run(chosen: Optional[str], given_settings: dict, config_policy: str, where: tuple) -> str:
    """The file layout one dataset's calculation writes: ``chosen`` for the
    whole run when given (``run-meegqc --output_format``, the GUI's "File
    layout"); else the one the settings it runs with choose: with
    ``existing_config_policy`` "latest_saved" the newest settings snapshot of
    its analysis (``where``: the arguments that name the analysis for
    :func:`meg_qc.outputs.analysis_for`), when there is one; else the given
    settings' (``given_settings``, :func:`get_all_config_params`; the
    default when they name none)."""
    if chosen is not None:
        return output_format_named(chosen, f"{OUTPUT_FORMAT} chosen for this run")
    if str(config_policy or "").strip().lower() == "latest_saved":
        newest = _newest_snapshot(where)
        if newest is not None:
            return output_format_in(newest)
    return output_format_named(given_settings.get("default", {}).get("output_format"))


def _newest_snapshot(where: tuple):
    """The newest settings snapshot of the analysis ``where`` names (read
    only); None when it holds none or is not there yet."""
    try:
        analysis = analysis_for(*where, calculation=True)
    except FileNotFoundError:
        return None
    snapshots = newest_first(find(analysis, "used_settings"))
    return snapshots[0].path if snapshots else None


def _filter_edge(section, key: str, why: str) -> Optional[float]:
    """``[Filtering] l_freq`` or ``h_freq`` in hertz; None when it is blank or
    not there. A value that is not a number is a SettingError saying ``why``
    (it was read as None too)."""
    text = section.get(key, '')
    if not text.strip():
        return None
    try:
        return float(text)
    except ValueError:
        raise _setting_error('Filtering', key, text, why) from None


def _downsample_to_hz(section):
    """``[Filtering] downsample_to_hz``: the whole number of hertz to
    resample to, or False to skip resampling (False, 0, no, none or blank;
    0 was kept as 0 Hz). A negative number or any other value is a
    SettingError, and so is a missing key, as for the section's other keys
    (it was read as None, and every recording failed at the resampling)."""
    why = "it must be a whole number of hertz (1000, for example), or False to skip resampling"
    text = section['downsample_to_hz']
    try:
        rate = section.getint('downsample_to_hz')
    except (ValueError, TypeError):
        if text.strip().lower() in ('false', 'no', 'none', ''):
            return False
        raise _setting_error('Filtering', 'downsample_to_hz', text, why) from None
    if rate < 0:
        raise _setting_error('Filtering', 'downsample_to_hz', text, why)
    return False if rate == 0 else rate


#: The epoching strategies MEEGqc knows, the default first: 'auto' (events,
#: with a fixed-length fallback when too few events are found), 'events'
#: (events only, no fallback), 'fixed' (fixed-length segmentation whatever
#: the events).
_EPOCHING_STRATEGIES = ('auto', 'events', 'fixed')


def _epoching_strategy(section) -> str:
    """``[Epoching] epoching_strategy``, in lower case: one of
    :data:`_EPOCHING_STRATEGIES`, 'auto' when it is blank or not there; any
    other value is a SettingError that names the strategies (it was read as
    'auto' too)."""
    text = section.get('epoching_strategy', '')
    strategy = text.strip().lower() or _EPOCHING_STRATEGIES[0]
    if strategy not in _EPOCHING_STRATEGIES:
        raise _setting_error('Epoching', 'epoching_strategy', text,
                             f"it must be one of {', '.join(_EPOCHING_STRATEGIES)}")
    return strategy


def _eeg_typed_mode(section, kind: str) -> str:
    """``[ECG]``/``[EOG] eeg_typed_channels``: off, suggest (default) or use."""
    from meg_qc.calculation.metrics.physio_leads import MODES
    mode = (section.get('eeg_typed_channels', '') or 'suggest').strip().lower()
    if mode not in MODES:
        raise _setting_error(kind, 'eeg_typed_channels', mode, f"it must be one of {', '.join(MODES)}")
    return mode


def _slope_value(section, key: str, default):
    """One of the slope's settings of ``[PSD]``: its default when missing or
    blank, the method in lower case and one MEEGqc knows, a number positive
    (the poor-fit limit from 0 to 1)."""
    from meg_qc.calculation.metrics.aperiodic import METHODS
    text = str(section.get(key, '') or '').strip()
    if key == 'slope_method':
        if (text.lower() or default) not in METHODS:
            raise _setting_error('PSD', key, text, f"it must be one of {', '.join(METHODS)}")
        return text.lower() or default
    value = _number('PSD', key, text) if text else float(default)
    limits = (0.0, 1.0) if key == 'slope_poor_r_squared' else (1e-12, float('inf'))
    if not limits[0] <= value <= limits[1]:
        raise _setting_error('PSD', key, text, "it must be a number from 0 to 1" if key == 'slope_poor_r_squared'
                             else "it must be a positive number")
    return value


def slope_settings(section) -> dict:
    """The aperiodic slope's settings of ``[PSD]`` (``slope_freq_min``,
    ``slope_freq_max``, ``slope_method``, ``slope_step_size``,
    ``slope_poor_r_squared``), each its default when missing or blank (files
    of MEEGqc 1.2.0 and earlier have none of them); a value MEEGqc cannot use is a
    SettingError."""
    from meg_qc.calculation.metrics.aperiodic import DEFAULTS
    out = {key: _slope_value(section, key, default) for key, default in DEFAULTS.items()}
    if out['slope_freq_max'] <= out['slope_freq_min']:
        raise _setting_error('PSD', 'slope_freq_max', str(out['slope_freq_max']),
                             f"it must be above slope_freq_min ({out['slope_freq_min']:g} Hz)")
    return out


#: ``[GlobalQualityIndex] correlation_threshold`` when a settings file has none
#: (files of MEEGqc 1.2.0 and earlier: the threshold was fixed at it).
DEFAULT_CORRELATION_THRESHOLD = 0.8


def correlation_threshold(section) -> float:
    """``[GlobalQualityIndex] correlation_threshold``: the absolute correlation
    with the ECG or EOG above which a channel counts as highly correlated, a
    number from 0 to 1; :data:`DEFAULT_CORRELATION_THRESHOLD` when the key is
    missing or blank. Anything else is a SettingError."""
    text = section.get('correlation_threshold', '')
    if not str(text).strip():
        return DEFAULT_CORRELATION_THRESHOLD
    value = _number('GlobalQualityIndex', 'correlation_threshold', text)
    if not 0.0 <= value <= 1.0:
        raise _setting_error('GlobalQualityIndex', 'correlation_threshold', text,
                             "it must be a number from 0 to 1 (an absolute correlation)")
    return value


def _switch(section, key: str, default: bool) -> bool:
    """A measure's switch of ``[GENERAL]``: its default when the key is
    missing or blank (a settings file of an earlier version), else True or
    False; anything else is a SettingError."""
    text = str(section.get(key, '') or '').strip()
    if not text:
        return default
    try:
        return section.getboolean(key)
    except ValueError:
        raise _setting_error(section.name, key, text, "it must be True or False") from None


def drift_settings(section) -> dict:
    """``[Drift]``: ``freq_max`` (Hz) and ``drift_lvl``, each its default
    when missing or blank (settings files of 1.2.0 and earlier have no such
    section); a value MEEGqc cannot use is a SettingError."""
    from meg_qc.calculation.metrics.drift_meg_qc import DEFAULTS
    out = {}
    for key, default in DEFAULTS.items():
        text = str(section.get(key, '') or '').strip()
        value = _number('Drift', key, text) if text else float(default)
        if key == 'freq_max' and not value > 0:
            raise _setting_error('Drift', key, text, "it must be a positive number of hertz (0.1, for example)")
        if key == 'drift_lvl' and value < 0:
            raise _setting_error('Drift', key, text, "it must be zero or a positive number")
        out[key] = value
    return out


def _optional_section(config, name: str):
    """A section a settings file may lack (files of earlier versions): the
    section, else an empty one (every key its default)."""
    return config[name] if name in config else {}


def _text(section, key: str, default: str) -> str:
    return str(section.get(key, '') or '').strip() or default


def _robust_settings(section) -> dict:
    """The robust average's thresholds of ``[EEG]`` (``robust_*``), each
    PREP's default when missing or blank; a negative number, or iterations
    that are not a whole number, is a SettingError."""
    from meg_qc.calculation.robust_reference import DEFAULTS as ROBUST
    out = {}
    for key, default in ROBUST.items():
        text = _text(section, key, '')
        value = _number('EEG', key, text) if text else default
        whole = isinstance(default, int)
        if value < 0 or (whole and value != int(value)):
            raise _setting_error('EEG', key, text, "it must be a whole number" if whole else "it must be a positive number")
        out[key] = int(value) if whole else float(value)
    return out


def eeg_settings(section) -> dict:
    """``[EEG]``: the reference (``reference_method``, as written; read by
    :mod:`meg_qc.calculation.eeg_reference`), its bipolar pairs and the
    robust average's thresholds, and the montage; each its default when
    missing or blank. A value MEEGqc cannot use is a SettingError."""
    from meg_qc.calculation.eeg_reference import DEFAULT_METHOD, DEFAULT_PAIRS, parse_pairs
    out = {'reference_method': _text(section, 'reference_method', DEFAULT_METHOD),
           'montage': _text(section, 'montage', 'auto'),
           'bipolar_pairs': _text(section, 'bipolar_pairs', DEFAULT_PAIRS)}
    try:
        parse_pairs(out['bipolar_pairs'])
    except ValueError as why:
        raise _setting_error('EEG', 'bipolar_pairs', out['bipolar_pairs'], str(why)) from None
    return {**out, **_robust_settings(section)}


def _general_params(config, config_file_path: str) -> dict:
    """``[GENERAL]`` (``[DEFAULT]`` in an older file): the channel types,
    the measures' switches, the crop, the projectors and the file layout."""
    # Backward/forward compatible handling:
    # older configs relied on DEFAULT, while newer public configs use [GENERAL].
    if "GENERAL" in config:
        default_section = config["GENERAL"]
    else:
        default_section = config["DEFAULT"]

    m_or_g_chosen = default_section['ch_types']
    if not any(chosen.strip() in SUPPORTED_CH_TYPES for chosen in m_or_g_chosen.split(",")):
        raise _setting_error(default_section.name, 'ch_types', m_or_g_chosen,
                             "it names none of the channel types MEEGqc analyzes ("
                             + ", ".join(sorted(SUPPORTED_CH_TYPES)) + ")")
    m_or_g_chosen = [chosen.strip() for chosen in m_or_g_chosen.split(",")]

    # TODO: save list of mags and grads here and use later everywhere? because for CTF types are messed up.

    run_STD = default_section.getboolean('STD')
    run_PSD = default_section.getboolean('PSD')
    run_PTP_manual = default_section.getboolean('PTP_manual')
    run_ECG = default_section.getboolean('ECG')
    run_EOG = default_section.getboolean('EOG')
    run_Head = default_section.getboolean('Head')
    run_Muscle = default_section.getboolean('Muscle')
    # Drift (absent from settings files of 1.2.0 and earlier: measured).
    run_Drift = _switch(default_section, 'Drift', True)

    tmin = _number_or(default_section, 'data_crop_tmin', 0)
    tmax = _number_or(default_section, 'data_crop_tmax', None)
    # The file layout of the outputs (absent from settings files of 1.2.0 and
    # earlier: the default). A value that names no layout stops the run.
    output_format = output_format_named(default_section.get(OUTPUT_FORMAT),
                                        f"{OUTPUT_FORMAT} in {config_file_path}")
    return dict({
        'm_or_g_chosen': m_or_g_chosen,
        'run_STD': run_STD,
        'run_PSD': run_PSD,
        'run_PTP_manual': run_PTP_manual,
        'run_ECG': run_ECG,
        'run_EOG': run_EOG,
        'run_Head': run_Head,
        'run_Muscle': run_Muscle,
        'run_Drift': run_Drift,
        'crop_tmin': tmin, 'crop_tmax': tmax,
        # The file's unapplied projectors (absent from settings files of 1.2.0
        # and earlier: not applied; meg_qc.calculation.preparation).
        'apply_projectors': _switch(default_section, 'apply_projectors', False),
        'output_format': output_format})


def _filtering_params(filtering_section) -> dict:
    """``[Filtering]``."""
    lfreq = _filter_edge(filtering_section, 'l_freq',
                         "it must be a number of hertz (0, for example), or empty for no high-pass filter")
    hfreq = _filter_edge(filtering_section, 'h_freq',
                         "it must be a number of hertz (140, for example), or empty for no low-pass filter")

    downsample_val = _downsample_to_hz(filtering_section)

    return dict({
        'apply_filtering': filtering_section.getboolean('apply_filtering'),
        'l_freq': lfreq, 'h_freq': hfreq,
        'method': filtering_section['method'],
        # The cHPI coils' sines removed first (absent from settings files of 1.2.0 and earlier: removed).
        'remove_chpi': _switch(filtering_section, 'remove_chpi', True),
        'downsample_to_hz': downsample_val})


def _channel_list(text: str) -> List[str]:
    """A comma-separated list of channel names, each stripped of the spaces
    around it (a space inside a name, "STI 101", is kept); blanks left out."""
    return [c.strip() for c in text.split(',') if c.strip()]


def _epoching_params(epoching_section) -> dict:
    """``[Epoching]``."""
    stim_channel = epoching_section['stim_channel']
    stim_channel = stim_channel.replace(" ", "")
    stim_channel = stim_channel.split(",")
    if stim_channel == ['']:
        stim_channel = None

    # preferred_stim_channels: combined trigger channels preferred over individual bit channels.
    # Split on comma, strip surrounding whitespace from each token, preserve internal spaces
    # (e.g. "STI 101" is a valid channel name with an internal space).
    preferred_stim_channels = _channel_list(epoching_section.get('preferred_stim_channels', ''))

    # noisy_stim_channels: channels known to carry DC-offset noise rather than real events.
    noisy_stim_channels = _channel_list(epoching_section.get('noisy_stim_channels', ''))

    epoching_strategy = _epoching_strategy(epoching_section)

    return dict({
        'event_dur': epoching_section.getfloat('event_dur'),
        'epoch_tmin': epoching_section.getfloat('epoch_tmin'),
        'epoch_tmax': epoching_section.getfloat('epoch_tmax'),
        'stim_channel': stim_channel,
        'preferred_stim_channels': preferred_stim_channels,
        'noisy_stim_channels': noisy_stim_channels,
        'event_repeated': epoching_section['event_repeated'],
        'epoching_strategy': epoching_strategy,
        'fixed_epoch_duration': epoching_section.getfloat('fixed_epoch_duration'),
        'fixed_epoch_overlap': epoching_section.getfloat('fixed_epoch_overlap')})


def _std_params(std_section) -> dict:
    """``[STD]``."""
    return dict({
        'std_lvl': std_section.getint('std_lvl'),
        'allow_percent_noisy_flat_epochs': std_section.getfloat('allow_percent_noisy_flat_epochs'),
        'noisy_channel_multiplier': std_section.getfloat('noisy_channel_multiplier'),
        'flat_multiplier': std_section.getfloat('flat_multiplier'), })


def _psd_params(psd_section) -> dict:
    """``[PSD]``, the aperiodic slope's settings with it."""
    freq_min = _number_or(psd_section, 'freq_min', 0)
    freq_max = _number_or(psd_section, 'freq_max', np.inf)

    return dict({
        'freq_min': freq_min,
        'freq_max': freq_max,
        'psd_step_size': psd_section.getfloat('psd_step_size'),
        **slope_settings(psd_section)})


def _ptp_params(ptp_manual_section) -> dict:
    """``[PTP_manual]``."""
    return dict({
        'max_pair_dist_sec': ptp_manual_section.getfloat('max_pair_dist_sec'),
        'ptp_thresh_lvl': ptp_manual_section.getfloat('ptp_thresh_lvl'),
        'allow_percent_noisy_flat_epochs': ptp_manual_section.getfloat('allow_percent_noisy_flat_epochs'),
        'ptp_top_limit': ptp_manual_section.getfloat('ptp_top_limit'),
        'ptp_bottom_limit': ptp_manual_section.getfloat('ptp_bottom_limit'),
        'std_lvl': ptp_manual_section.getfloat('std_lvl'),
        'noisy_channel_multiplier': ptp_manual_section.getfloat('noisy_channel_multiplier'),
        'flat_multiplier': ptp_manual_section.getfloat('flat_multiplier')})


def _ecg_params(ecg_section) -> dict:
    """``[ECG]``."""
    ecg_fixed_ch = ecg_section.get('fixed_channel_names', '')
    ecg_fixed_ch = [name.strip() for name in ecg_fixed_ch.split(',') if name.strip()]
    return dict({
        'drop_bad_ch': ecg_section.getboolean('drop_bad_ch'),
        'n_breaks_bursts_allowed_per_10min': ecg_section.getint('n_breaks_bursts_allowed_per_10min'),
        'allowed_range_of_peaks_stds': ecg_section.getfloat('allowed_range_of_peaks_stds'),
        'norm_lvl': ecg_section.getfloat('norm_lvl'),
        'gaussian_sigma': ecg_section.getint('gaussian_sigma'),
        'thresh_lvl_peakfinder': ecg_section.getfloat('thresh_lvl_peakfinder'),
        'height_multiplier': ecg_section.getfloat('height_multiplier'),
        'fixed_channel_names': ecg_fixed_ch,
        'eeg_typed_channels': _eeg_typed_mode(ecg_section, 'ECG')})


def _eog_params(eog_section) -> dict:
    """``[EOG]``."""
    eog_fixed_ch = eog_section.get('fixed_channel_names', '')
    eog_fixed_ch = [name.strip() for name in eog_fixed_ch.split(',') if name.strip()]
    return dict({
        'norm_lvl': eog_section.getfloat('norm_lvl'),
        'gaussian_sigma': eog_section.getint('gaussian_sigma'),
        'thresh_lvl_peakfinder': eog_section.getfloat('thresh_lvl_peakfinder'),
        'fixed_channel_names': eog_fixed_ch,
        'eeg_typed_channels': _eeg_typed_mode(eog_section, 'EOG')})


def _head_params(config) -> dict:
    """``[Head_movement]`` (absent from older files: every key its default)."""
    from meg_qc.calculation.metrics.Head_meg_qc import DEFAULTS as _HEAD_DEFAULTS
    head_section = config['Head_movement'] if 'Head_movement' in config else {}
    head = {}
    for key, default in _HEAD_DEFAULTS.items():
        value = _number('Head_movement', key, head_section.get(key, '') or default)
        head[key] = int(value) if isinstance(default, int) else value
    return head


def _muscle_params(muscle_section) -> dict:
    """``[Muscle]``."""
    # separate values in list_thresholds based on coma, remove spaces and convert them to floats:
    list_thresholds = _numbers('Muscle', 'threshold_muscle', muscle_section['threshold_muscle'])
    muscle_freqs = _numbers('Muscle', 'muscle_freqs', muscle_section['muscle_freqs'])
    muscle_freqs_eeg = _numbers('Muscle', 'muscle_freqs_eeg', muscle_section.get('muscle_freqs_eeg', '20, 100'))

    return dict({
        'threshold_muscle': list_thresholds,
        'min_distance_between_different_muscle_events': muscle_section.getfloat(
            'min_distance_between_different_muscle_events'),
        'muscle_freqs': muscle_freqs,
        'muscle_freqs_eeg': muscle_freqs_eeg,
        'min_length_good': muscle_section.getfloat('min_length_good')})


def _gqi_part(gqi_section, name: str, weight: float) -> dict:
    """One part of the GQI: its ``<name>_start`` and ``<name>_end`` and its weight."""
    return {'start': gqi_section.getfloat(f'{name}_start'), 'end': gqi_section.getfloat(f'{name}_end'),
            'weight': weight}


def _gqi_params(gqi_section) -> dict:
    """``[GlobalQualityIndex]``: its switches and each part's range and
    weight (the weights normalized to sum to 1)."""
    compute_gqi = gqi_section.getboolean('compute_gqi', fallback=True)
    include_corr = gqi_section.getboolean('include_ecg_eog', fallback=True)

    weights = {
        'ch': _required_number(gqi_section, 'bad_ch_weight'),
        'corr': _required_number(gqi_section, 'correlation_weight'),
        'mus': _required_number(gqi_section, 'muscle_weight'),
        'psd': _required_number(gqi_section, 'psd_noise_weight'),
    }
    total_w = sum(weights.values())
    if total_w == 0:
        total_w = 1
    weights = {k: v / total_w for k, v in weights.items()}
    return {
        'compute_gqi': compute_gqi,
        'include_ecg_eog': include_corr,
        'exclude_synthetic_references': gqi_section.getboolean('exclude_synthetic_references', fallback=False),
        'correlation_threshold': correlation_threshold(gqi_section),
        'ch': _gqi_part(gqi_section, 'bad_ch', weights['ch']),
        'corr': _gqi_part(gqi_section, 'correlation', weights['corr']),
        'mus': _gqi_part(gqi_section, 'muscle', weights['mus']),
        'psd': _gqi_part(gqi_section, 'psd_noise', weights['psd']),
    }


def _gqi2_number(section, key: str, default, low: float = 0.0, high: float = float('inf')):
    """A number of GQI 2's settings from ``low`` to ``high``: ``default``
    when missing or blank (files of 1.2.0 and earlier have none)."""
    text = _text(section, key, '')
    if not text:
        return default
    value = _number('GlobalQualityIndex', key, text)
    if not low <= value <= high:
        raise _setting_error('GlobalQualityIndex', key, text, f"it must be a number from {low:g} to {high:g}")
    return value


def _gqi2_frequencies(section, key: str) -> tuple:
    """A list of frequencies (Hz) of GQI 2's settings; none when blank."""
    text = _text(section, key, '')
    found = tuple(_numbers('GlobalQualityIndex', key, text)) if text else ()
    if any(f <= 0 for f in found):
        raise _setting_error('GlobalQualityIndex', key, text, "it must be positive frequencies in hertz")
    return found


def _gqi2_measure_settings(section) -> dict:
    """The settings the family measures of GQI 2 are computed with
    (:data:`meg_qc.calculation.gqi2.definitions.MEASURE_SETTINGS`)."""
    from meg_qc.calculation.gqi2.definitions import MEASURE_SETTINGS
    out = {}
    for key, default in MEASURE_SETTINGS.items():
        if isinstance(default, tuple):
            out[key] = _gqi2_frequencies(section, key)
        else:
            out[key] = _gqi2_number(section, key, default, low=1e-30,
                                    high=100.0 if key == 'segment_channel_share' else float('inf'))
    return out


def _gqi2_choice(section, key: str, choices: tuple, default):
    """One of ``choices``: a word read ignoring case, or a whole number."""
    text = _text(section, key, str(default))
    value = text.lower()
    if isinstance(default, int):
        value = int(float(text)) if text.replace('.', '', 1).isdigit() else text
    if value not in choices:
        raise _setting_error('GlobalQualityIndex', key, text, "it must be " + " or ".join(map(str, choices)))
    return value


def _gqi2_anchors(section) -> dict:
    """Each scored measure's anchors as the settings give them (None when
    blank: the standard anchors); equal good and bad is a SettingError."""
    from meg_qc.calculation.gqi2.definitions import MEASURES
    anchors = {measure: {end: _gqi2_number(section, f'{end}_{measure}', None, low=-float('inf'))
                         for end in ('good', 'bad')} for measure in MEASURES}
    for measure, ends in anchors.items():
        if ends['good'] is not None and ends['good'] == ends['bad']:
            raise _setting_error('GlobalQualityIndex', f'bad_{measure}', f"{ends['bad']:g}",
                                 f"it must differ from good_{measure}")
    return anchors


def gqi2_settings(section) -> dict:
    """``[GlobalQualityIndex]``'s settings of GQI 2: ``version`` (which GQI
    the reports show as the GQI), ``missing``, each family's weight
    (``weight_<family>``, equal by default), each measure's anchors as the
    settings give them (``good_<measure>``, ``bad_<measure>``; None when
    blank: the standard anchors), ``exclude_synthetic_references`` and the
    family measures' own settings (``measures``). Each its default when
    missing or blank (files of 1.2.0 and earlier); a value MEEGqc cannot use
    is a SettingError."""
    from meg_qc.calculation.gqi2.definitions import FAMILIES, MISSING_RULES, VERSIONS
    weights = {family: _gqi2_number(section, f'weight_{family}', 1.0) for family in FAMILIES}
    if not any(weights.values()):
        raise _setting_error('GlobalQualityIndex', 'weight_channels', '0', "the weights cannot all be 0")
    return {'version': _gqi2_choice(section, 'version', VERSIONS, 1),
            'missing': _gqi2_choice(section, 'missing', MISSING_RULES, 'typical'),
            'weights': weights, 'anchors': _gqi2_anchors(section),
            'exclude_synthetic_references': _switch(section, 'exclude_synthetic_references', False),
            'measures': _gqi2_measure_settings(section)}


def get_all_config_params(config_file_path: str):
    """
    Parse all the parameters from config and put into a python dictionary
    divided by sections. Parsing approach can be changed here, which
    will not affect working of other functions.


    Parameters
    ----------
    config_file_path: str
        The path to the config file.

    Returns
    -------
    all_qc_params: dict
        A dictionary with all the parameters from the config file.

    Raises
    ------
    SettingError
        For a setting MEEGqc cannot use (a missing section or key, a value
        that is not of its type or names nothing MEEGqc knows), naming its
        section and key, its value and why.

    """

    all_qc_params = {}

    config = _SettingsFile()
    config.read(config_file_path)

    # Each section in the order it has always been read: the first setting
    # MEEGqc cannot use is the one said.
    all_qc_params['default'] = _general_params(config, config_file_path)
    all_qc_params['Filtering'] = _filtering_params(config['Filtering'])
    all_qc_params['Epoching'] = _epoching_params(config['Epoching'])
    all_qc_params['STD'] = _std_params(config['STD'])
    all_qc_params['PSD'] = _psd_params(config['PSD'])
    all_qc_params['PTP_manual'] = _ptp_params(config['PTP_manual'])
    all_qc_params['ECG'] = _ecg_params(config['ECG'])
    all_qc_params['EOG'] = _eog_params(config['EOG'])
    all_qc_params['Head'] = _head_params(config)
    all_qc_params['Muscle'] = _muscle_params(config['Muscle'])
    all_qc_params['Drift'] = drift_settings(_optional_section(config, 'Drift'))

    # ── EEG-specific settings (optional section) ───────────────────────
    all_qc_params['EEG_settings'] = eeg_settings(_optional_section(config, 'EEG'))

    # ── Plugins: each may own one section of settings.ini ─────────────
    all_qc_params['PLUGINS'] = plugin_settings_for_run(config)
    _report_ignored_settings(config)

    all_qc_params['GlobalQualityIndex'] = _gqi_params(config['GlobalQualityIndex'])
    all_qc_params['GQI2'] = gqi2_settings(config['GlobalQualityIndex'])
    return all_qc_params


def get_internal_config_params(config_file_name: str):
    """
    Parse all the parameters from config and put into a python dictionary
    divided by sections. Parsing approach can be changed here, which
    will not affect working of other functions.
    These are internal parameters, NOT to be changed by the user.


    Parameters
    ----------
    config_file_name: str
        The name of the config file.

    Returns
    -------
    internal_qc_params: dict
        A dictionary with all the parameters.

    """

    internal_qc_params = {}

    config = configparser.ConfigParser()
    config.read(config_file_name)

    ecg_section = config['ECG']
    internal_qc_params['ECG'] = dict({
        'max_n_peaks_allowed_for_ch': ecg_section.getint('max_n_peaks_allowed_for_ch'),
        'max_n_peaks_allowed_for_avg': ecg_section.getint('max_n_peaks_allowed_for_avg'),
        'ecg_epoch_tmin': ecg_section.getfloat('ecg_epoch_tmin'),
        'ecg_epoch_tmax': ecg_section.getfloat('ecg_epoch_tmax'),
        'before_t0': ecg_section.getfloat('before_t0'),
        'after_t0': ecg_section.getfloat('after_t0'),
        'window_size_for_mean_threshold_method': ecg_section.getfloat('window_size_for_mean_threshold_method')})

    eog_section = config['EOG']
    internal_qc_params['EOG'] = dict({
        'max_n_peaks_allowed_for_ch': eog_section.getint('max_n_peaks_allowed_for_ch'),
        'max_n_peaks_allowed_for_avg': eog_section.getint('max_n_peaks_allowed_for_avg'),
        'eog_epoch_tmin': eog_section.getfloat('eog_epoch_tmin'),
        'eog_epoch_tmax': eog_section.getfloat('eog_epoch_tmax'),
        'before_t0': eog_section.getfloat('before_t0'),
        'after_t0': eog_section.getfloat('after_t0'),
        'window_size_for_mean_threshold_method': eog_section.getfloat('window_size_for_mean_threshold_method')})

    psd_section = config['PSD']
    internal_qc_params['PSD'] = dict({
        'method': psd_section.get('method'),
        'prominence_lvl_pos_avg': psd_section.getint('prominence_lvl_pos_avg'),
        'prominence_lvl_pos_channels': psd_section.getint('prominence_lvl_pos_channels')})

    return internal_qc_params


def _read_settings(config_file_path: str) -> dict:
    """The settings in ``config_file_path``, or a ValueError that names the
    file and says why it cannot be read (a run cannot do what it was asked
    without them): the setting, its section, its value and why
    (:class:`SettingError`), or what made
    the file unreadable."""
    if not os.path.isfile(config_file_path):
        reason = "there is no such file"
    else:
        try:
            return get_all_config_params(config_file_path)
        except SettingError as exc:
            reason = str(exc)
        except (ValueError, configparser.Error) as exc:
            reason = f"{type(exc).__name__}: {exc}"
    raise ValueError(f"The settings file {config_file_path} could not be read: {reason}.")
