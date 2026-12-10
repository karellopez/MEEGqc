"""Each channel's brain area (its lobe) and the color it is drawn in: by the
system's sensor layout (MEGIN Triux, CTF), by the EEG electrodes' 10-20
names, or by where they are (a cap numbered by banks,
:mod:`meg_qc.calculation.brain_areas`); and the channels grouped by area,
the order of every per-channel table."""
import copy
import zlib

import numpy as np

from meg_qc.calculation.brain_areas import areas_by_position
from meg_qc.calculation.positions import bank_named, has_position


def add_3d_ch_locations(raw, channels_objs):
    """
    Add channel locations to the MEG channels objects.

    Parameters
    ----------
    raw : mne.io.Raw
        MEG data.
    channels_objs : dict
        Dictionary with MEG channels.

    Returns
    -------
    channels_objs : dict
        Dictionary with MEG channels with added locations.

    """

    # Create a dictionary to store the channel locations
    ch_locs = {ch['ch_name']: ch['loc'][:3] for ch in raw.info['chs']}
    # why [:3]?  to Get only the x, y, z coordinates (first 3 values), there are also rotations, etc storred in loc.

    # Iterate through the channel names and add the locations
    for key, value in channels_objs.items():
        for ch in value:
            ch.loc = ch_locs[ch.name]

    return channels_objs


#: The colors of the eight areas left and right of the midline, the same for
#: every system.
_SIDE_COLORS = {
    'Left Frontal': '#1f77b4',
    'Right Frontal': '#ff7f0e',
    'Left Temporal': '#2ca02c',
    'Right Temporal': '#9467bd',
    'Left Parietal': '#e377c2',
    'Right Parietal': '#d62728',
    'Left Occipital': '#bcbd22',
    'Right Occipital': '#17becf',
}


#: A CTF midline sensor's area by the start of its name (MZF frontal, MZC central, MZP parietal, MZO occipital):
#: they are axial gradiometers on the midline, not reference sensors.
_CTF_MIDLINE = {'MZF': 'Frontal', 'MZC': 'Central', 'MZP': 'Parietal', 'MZO': 'Occipital'}


#: A CTF sensor's area by the first three letters of its name: the axial
#: gradiometers named as magnetometers (M...) or gradiometers (G...), left
#: (L) or right (R), frontal, temporal, parietal, occipital or central (Even
#: though they all have to be grads for CTF).
_CTF_PREFIXES = {f'{kind}{side}{area[0]}': (f'{side_name} {area}' if area != 'Central' else 'Central')
                 for kind in 'MG' for side, side_name in (('L', 'Left'), ('R', 'Right'))
                 for area in ('Frontal', 'Temporal', 'Parietal', 'Occipital', 'Central')}
#: The EEG, EOG and ECG channels a CTF recording names so.
_CTF_EEG_NAMES = ('Cz', 'Pz', 'ECG', 'VEOG', 'HEOG')


def _ctf_lobe(name: str) -> str:
    """A CTF channel's area by its name (:data:`_CTF_PREFIXES`, the midline
    sensors :data:`_CTF_MIDLINE`, the EEG/EOG/ECG channels); Extra for any
    other."""
    lobe = _CTF_PREFIXES.get(name[:3]) or _CTF_MIDLINE.get(name[:3])
    if lobe:
        return lobe
    return 'EEG/EOG/ECG' if name in _CTF_EEG_NAMES else 'Extra'


def add_CTF_lobes(channels_objs):
    lobe_colors = {
        **_SIDE_COLORS,
        'Central': '#8c564b',
        'Frontal': EEG_LOBE_COLORS['Frontal'],
        'Parietal': EEG_LOBE_COLORS['Parietal'],
        'Occipital': EEG_LOBE_COLORS['Occipital'],
        'Reference': '#7f7f7f',
        'EEG/EOG/ECG': '#bcbd22',
        'Extra': '#d3d3d3'
    }

    lobes_color_coding_str = 'Color coding by lobe is applied as per CTF system.'
    for key, value in channels_objs.items():
        for ch in value:
            ch.lobe = _ctf_lobe(ch.name)
            ch.lobe_color = lobe_colors[ch.lobe]

    return channels_objs, lobes_color_coding_str


def add_Triux_lobes(channels_objs):
    lobes_treux = {
        'Left Frontal': ['MEG0621', 'MEG0622', 'MEG0623', 'MEG0821', 'MEG0822', 'MEG0823', 'MEG0121', 'MEG0122',
                         'MEG0123', 'MEG0341', 'MEG0342', 'MEG0343', 'MEG0321', 'MEG0322', 'MEG0323', 'MEG0331',
                         'MEG0332', 'MEG0333', 'MEG0643', 'MEG0642', 'MEG0641', 'MEG0611', 'MEG0612', 'MEG0613',
                         'MEG0541', 'MEG0542', 'MEG0543', 'MEG0311', 'MEG0312', 'MEG0313', 'MEG0511', 'MEG0512',
                         'MEG0513', 'MEG0521', 'MEG0522', 'MEG0523', 'MEG0531', 'MEG0532', 'MEG0533'],
        'Right Frontal': ['MEG0811', 'MEG0812', 'MEG0813', 'MEG0911', 'MEG0912', 'MEG0913', 'MEG0921', 'MEG0922',
                          'MEG0923', 'MEG0931', 'MEG0932', 'MEG0933', 'MEG0941', 'MEG0942', 'MEG0943', 'MEG1011',
                          'MEG1012', 'MEG1013', 'MEG1021', 'MEG1022', 'MEG1023', 'MEG1031', 'MEG1032', 'MEG1033',
                          'MEG1211', 'MEG1212', 'MEG1213', 'MEG1221', 'MEG1222', 'MEG1223', 'MEG1231', 'MEG1232',
                          'MEG1233', 'MEG1241', 'MEG1242', 'MEG1243', 'MEG1411', 'MEG1412', 'MEG1413'],
        'Left Temporal': ['MEG0111', 'MEG0112', 'MEG0113', 'MEG0131', 'MEG0132', 'MEG0133', 'MEG0141', 'MEG0142',
                          'MEG0143', 'MEG0211', 'MEG0212', 'MEG0213', 'MEG0221', 'MEG0222', 'MEG0223', 'MEG0231',
                          'MEG0232', 'MEG0233', 'MEG0241', 'MEG0242', 'MEG0243', 'MEG1511', 'MEG1512', 'MEG1513',
                          'MEG1521', 'MEG1522', 'MEG1523', 'MEG1531', 'MEG1532', 'MEG1533', 'MEG1541', 'MEG1542',
                          'MEG1543', 'MEG1611', 'MEG1612', 'MEG1613', 'MEG1621', 'MEG1622', 'MEG1623'],
        'Right Temporal': ['MEG1311', 'MEG1312', 'MEG1313', 'MEG1321', 'MEG1322', 'MEG1323', 'MEG1421', 'MEG1422',
                           'MEG1423', 'MEG1431', 'MEG1432', 'MEG1433', 'MEG1441', 'MEG1442', 'MEG1443', 'MEG1341',
                           'MEG1342', 'MEG1343', 'MEG1331', 'MEG1332', 'MEG1333', 'MEG2611', 'MEG2612', 'MEG2613',
                           'MEG2621', 'MEG2622', 'MEG2623', 'MEG2631', 'MEG2632', 'MEG2633', 'MEG2641', 'MEG2642',
                           'MEG2643', 'MEG2411', 'MEG2412', 'MEG2413', 'MEG2421', 'MEG2422', 'MEG2423'],
        'Left Parietal': ['MEG0411', 'MEG0412', 'MEG0413', 'MEG0421', 'MEG0422', 'MEG0423', 'MEG0431', 'MEG0432',
                          'MEG0433', 'MEG0441', 'MEG0442', 'MEG0443', 'MEG0711', 'MEG0712', 'MEG0713', 'MEG0741',
                          'MEG0742', 'MEG0743', 'MEG1811', 'MEG1812', 'MEG1813', 'MEG1821', 'MEG1822', 'MEG1823',
                          'MEG1831', 'MEG1832', 'MEG1833', 'MEG1841', 'MEG1842', 'MEG1843', 'MEG0631', 'MEG0632',
                          'MEG0633', 'MEG1631', 'MEG1632', 'MEG1633', 'MEG2011', 'MEG2012', 'MEG2013'],
        'Right Parietal': ['MEG1041', 'MEG1042', 'MEG1043', 'MEG1111', 'MEG1112', 'MEG1113', 'MEG1121', 'MEG1122',
                           'MEG1123', 'MEG1131', 'MEG1132', 'MEG1133', 'MEG2233', 'MEG1141', 'MEG1142', 'MEG1143',
                           'MEG2243', 'MEG0721', 'MEG0722', 'MEG0723', 'MEG0731', 'MEG0732', 'MEG0733', 'MEG2211',
                           'MEG2212', 'MEG2213', 'MEG2221', 'MEG2222', 'MEG2223', 'MEG2231', 'MEG2232', 'MEG2233',
                           'MEG2241', 'MEG2242', 'MEG2243', 'MEG2021', 'MEG2022', 'MEG2023', 'MEG2441', 'MEG2442',
                           'MEG2443'],
        'Left Occipital': ['MEG1641', 'MEG1642', 'MEG1643', 'MEG1711', 'MEG1712', 'MEG1713', 'MEG1721', 'MEG1722',
                           'MEG1723', 'MEG1731', 'MEG1732', 'MEG1733', 'MEG1741', 'MEG1742', 'MEG1743', 'MEG1911',
                           'MEG1912', 'MEG1913', 'MEG1921', 'MEG1922', 'MEG1923', 'MEG1931', 'MEG1932', 'MEG1933',
                           'MEG1941', 'MEG1942', 'MEG1943', 'MEG2041', 'MEG2042', 'MEG2043', 'MEG2111', 'MEG2112',
                           'MEG2113', 'MEG2141', 'MEG2142', 'MEG2143'],
        'Right Occipital': ['MEG2031', 'MEG2032', 'MEG2033', 'MEG2121', 'MEG2122', 'MEG2123', 'MEG2311', 'MEG2312',
                            'MEG2313', 'MEG2321', 'MEG2322', 'MEG2323', 'MEG2331', 'MEG2332', 'MEG2333', 'MEG2341',
                            'MEG2342', 'MEG2343', 'MEG2511', 'MEG2512', 'MEG2513', 'MEG2521', 'MEG2522', 'MEG2523',
                            'MEG2531', 'MEG2532', 'MEG2533', 'MEG2541', 'MEG2542', 'MEG2543', 'MEG2431', 'MEG2432',
                            'MEG2433', 'MEG2131', 'MEG2132', 'MEG2133'],
        'Extra': []}  # Add 'Extra' lobe

    # These were just for Aarons presentation:
    # lobes_treux = {
    #         'Left Frontal': ['MEG0621', 'MEG0622', 'MEG0623', 'MEG0821', 'MEG0822', 'MEG0823', 'MEG0121', 'MEG0122', 'MEG0123', 'MEG0341', 'MEG0342', 'MEG0343', 'MEG0321', 'MEG0322', 'MEG0323', 'MEG0331',  'MEG0332', 'MEG0333', 'MEG0643', 'MEG0642', 'MEG0641', 'MEG0541', 'MEG0542', 'MEG0543', 'MEG0311', 'MEG0312', 'MEG0313', 'MEG0511', 'MEG0512', 'MEG0513', 'MEG0521', 'MEG0522', 'MEG0523', 'MEG0531', 'MEG0532', 'MEG0533'],
    #         'Right Frontal': ['MEG0811', 'MEG0812', 'MEG0813', 'MEG0911', 'MEG0912', 'MEG0913', 'MEG0921', 'MEG0922', 'MEG0923', 'MEG0931', 'MEG0932', 'MEG0933', 'MEG0941', 'MEG0942', 'MEG0943', 'MEG1011', 'MEG1012', 'MEG1013', 'MEG1021', 'MEG1022', 'MEG1023', 'MEG1031', 'MEG1032', 'MEG1033', 'MEG1211', 'MEG1212', 'MEG1213', 'MEG1221', 'MEG1222', 'MEG1223', 'MEG1231', 'MEG1232', 'MEG1233', 'MEG1241', 'MEG1242', 'MEG1243', 'MEG1411', 'MEG1412', 'MEG1413'],
    #         'Left Temporal': ['MEG0111', 'MEG0112', 'MEG0113', 'MEG0131', 'MEG0132', 'MEG0133', 'MEG0141', 'MEG0142', 'MEG0143', 'MEG0211', 'MEG0212', 'MEG0213', 'MEG0221', 'MEG0222', 'MEG0223', 'MEG0231', 'MEG0232', 'MEG0233', 'MEG0241', 'MEG0242', 'MEG0243', 'MEG1511', 'MEG1512', 'MEG1513', 'MEG1521', 'MEG1522', 'MEG1523', 'MEG1531', 'MEG1532', 'MEG1533', 'MEG1541', 'MEG1542', 'MEG1543', 'MEG1611', 'MEG1612', 'MEG1613', 'MEG1621', 'MEG1622', 'MEG1623'],
    #         'Right Temporal': ['MEG1311', 'MEG1312', 'MEG1313', 'MEG1321', 'MEG1322', 'MEG1323', 'MEG1421', 'MEG1422', 'MEG1423', 'MEG1431', 'MEG1432', 'MEG1433', 'MEG1441', 'MEG1442', 'MEG1443', 'MEG1341', 'MEG1342', 'MEG1343', 'MEG1331', 'MEG1332', 'MEG1333', 'MEG2611', 'MEG2612', 'MEG2613', 'MEG2621', 'MEG2622', 'MEG2623', 'MEG2631', 'MEG2632', 'MEG2633', 'MEG2641', 'MEG2642', 'MEG2643', 'MEG2411', 'MEG2412', 'MEG2413', 'MEG2421', 'MEG2422', 'MEG2423'],
    #         'Left Parietal': ['MEG0411', 'MEG0412', 'MEG0413', 'MEG0421', 'MEG0422', 'MEG0423', 'MEG0431', 'MEG0432', 'MEG0433', 'MEG0441', 'MEG0442', 'MEG0443', 'MEG0711', 'MEG0712', 'MEG0713', 'MEG0741', 'MEG0742', 'MEG0743', 'MEG1811', 'MEG1812', 'MEG1813', 'MEG1821', 'MEG1822', 'MEG1823', 'MEG1831', 'MEG1832', 'MEG1833', 'MEG1841', 'MEG1842', 'MEG1843', 'MEG0631', 'MEG0632', 'MEG0633', 'MEG1631', 'MEG1632', 'MEG1633', 'MEG2011', 'MEG2012', 'MEG2013'],
    #         'Right Parietal': ['MEG1041', 'MEG1042', 'MEG1043', 'MEG1111', 'MEG1112', 'MEG1113', 'MEG1121', 'MEG1122', 'MEG1123', 'MEG1131', 'MEG1132', 'MEG1133', 'MEG2233', 'MEG1141', 'MEG1142', 'MEG1143', 'MEG2243', 'MEG0721', 'MEG0722', 'MEG0723', 'MEG0731', 'MEG0732', 'MEG0733', 'MEG2211', 'MEG2212', 'MEG2213', 'MEG2221', 'MEG2222', 'MEG2223', 'MEG2231', 'MEG2232', 'MEG2233', 'MEG2241', 'MEG2242', 'MEG2243', 'MEG2021', 'MEG2022', 'MEG2023', 'MEG2441', 'MEG2442', 'MEG2443'],
    #         'Left Occipital': ['MEG1641', 'MEG1642', 'MEG1643', 'MEG1711', 'MEG1712', 'MEG1713', 'MEG1721', 'MEG1722', 'MEG1723', 'MEG1731', 'MEG1732', 'MEG1733', 'MEG1741', 'MEG1742', 'MEG1743', 'MEG1911', 'MEG1912', 'MEG1913', 'MEG1921', 'MEG1922', 'MEG1923', 'MEG1931', 'MEG1932', 'MEG1933', 'MEG1941', 'MEG1942', 'MEG1943', 'MEG2041', 'MEG2042', 'MEG2043', 'MEG2111', 'MEG2112', 'MEG2113', 'MEG2141', 'MEG2142', 'MEG2143', 'MEG2031', 'MEG2032', 'MEG2033', 'MEG2121', 'MEG2122', 'MEG2123', 'MEG2311', 'MEG2312', 'MEG2313', 'MEG2321', 'MEG2322', 'MEG2323', 'MEG2331', 'MEG2332', 'MEG2333', 'MEG2341', 'MEG2342', 'MEG2343', 'MEG2511', 'MEG2512', 'MEG2513', 'MEG2521', 'MEG2522', 'MEG2523', 'MEG2531', 'MEG2532', 'MEG2533', 'MEG2541', 'MEG2542', 'MEG2543', 'MEG2431', 'MEG2432', 'MEG2433', 'MEG2131', 'MEG2132', 'MEG2133'],
    #         'Right Occipital': ['MEG0611', 'MEG0612', 'MEG0613']}

    # #Now add to lobes_treux also the name of each channel with space in the middle:
    for lobe in lobes_treux.keys():
        lobes_treux[lobe] += [channel[:-4] + ' ' + channel[-4:] for channel in lobes_treux[lobe]]

    lobe_colors = {**_SIDE_COLORS, 'Extra': '#d3d3d3'}

    # These were just for Aarons presentation:
    # lobe_colors = {
    #     'Left Frontal': '#2ca02c',
    #     'Right Frontal': '#2ca02c',
    #     'Left Temporal': '#2ca02c',
    #     'Right Temporal': '#2ca02c',
    #     'Left Parietal': '#2ca02c',
    #     'Right Parietal': '#2ca02c',
    #     'Left Occipital': '#2ca02c',
    #     'Right Occipital': '#d62728'}

    # loop over all values in the dictionary:
    lobes_color_coding_str = 'Color coding by lobe is applied as per Treux system. Separation by lobes based on Y. Hu et al. "Partial Least Square Aided Beamforming Algorithm in Magnetoencephalography Source Imaging", 2018. '
    for key, value in channels_objs.items():
        for ch in value:
            categorized = False
            for lobe in lobes_treux.keys():
                if ch.name in lobes_treux[lobe]:
                    ch.lobe = lobe
                    ch.lobe_color = lobe_colors[lobe]
                    categorized = True
                    break
            # If the channel was not categorized, assign it to 'extra' lobe
            if not categorized:
                ch.lobe = 'Extra'
                ch.lobe_color = lobe_colors[lobe]

    return channels_objs, lobes_color_coding_str


#: The colors of the EEG electrodes' brain areas.
EEG_LOBE_COLORS = {
    **_SIDE_COLORS,
    'Central': '#8c564b',
    'Frontal': '#1f77b4',
    'Temporal': '#2ca02c',
    'Parietal': '#e377c2',
    'Occipital': '#bcbd22',
    'Reference': '#7f7f7f',
    'Extra': '#d3d3d3',
}


def _eeg_lobes_by_position(channels_objs):
    """The brain areas of a cap numbered by banks, from where each electrode
    is (:func:`meg_qc.calculation.brain_areas.areas_by_position`); an
    electrode without a position is Extra. Its channels' ``loc`` must be set
    (:func:`add_3d_ch_locations`)."""
    channels = [ch for value in channels_objs.values() for ch in value]
    placed = {ch.name: np.asarray(ch.loc[:3], dtype=float) for ch in channels
              if ch.loc is not None and has_position(ch.loc)}
    areas = areas_by_position(placed)
    for ch in channels:
        ch.lobe = areas.get(ch.name, 'Extra')
        ch.lobe_color = EEG_LOBE_COLORS[ch.lobe]
    unplaced = len(channels) - len(placed)
    lobes_color_coding_str = ('Color coding by brain region from where each electrode is: the cap numbers its '
                              'electrodes by banks, so its names do not say where they are.')
    if unplaced:
        lobes_color_coding_str += (f' {unplaced} of its {len(channels)} electrodes have no position and are '
                                   'colored as Extra.')
    return channels_objs, lobes_color_coding_str


def add_EEG_lobes(channels_objs):
    """
    Assign brain region (lobe) labels to EEG channels based on standard
    10-20 / 10-10 / 10-05 naming conventions; a cap numbered by banks
    (BioSemi's A1..D32, EGI's E1..E129:
    :func:`meg_qc.calculation.positions.bank_named`) by where each electrode
    is instead (:func:`_eeg_lobes_by_position`), never by its accidental
    10-20 names (its A1 is not the left mastoid).

    Electrode naming rules:
    - First 1-3 letters = region prefix (Fp, AF, F, FC, FT, C, CP, T, TP, P, PO, O, I)
    - Trailing digit: odd = left hemisphere, even = right hemisphere
    - Trailing 'z' or 'Z' = midline

    Parameters
    ----------
    channels_objs : dict
        Dictionary with channel objects for each channel type (with their
        locations, for a cap numbered by banks).

    Returns
    -------
    channels_objs : dict
        Updated with lobe and lobe_color set on each channel.
    lobes_color_coding_str : str
        Description string.
    """
    if bank_named([ch.name for value in channels_objs.values() for ch in value]):
        return _eeg_lobes_by_position(channels_objs)

    # Prefix → sub-region mapping (longest prefixes first for matching)
    _prefix_to_region = [
        ('Fp', 'Frontal'),
        ('AF', 'Frontal'),
        ('FC', 'Frontal'),
        ('FT', 'Temporal'),
        ('F',  'Frontal'),
        ('CP', 'Parietal'),
        ('C',  'Central'),
        ('TP', 'Temporal'),
        ('T',  'Temporal'),
        ('PO', 'Occipital'),
        ('P',  'Parietal'),
        ('O',  'Occipital'),
        ('I',  'Occipital'),
    ]

    # Explicit named channels
    _explicit = {
        'Cz': ('Central', ''), 'Fz': ('Frontal', ''), 'Pz': ('Parietal', ''),
        'Oz': ('Occipital', ''), 'Fpz': ('Frontal', ''), 'FCz': ('Frontal', ''),
        'CPz': ('Parietal', ''), 'POz': ('Occipital', ''), 'Iz': ('Occipital', ''),
        'A1': ('Reference', 'Left'), 'A2': ('Reference', 'Right'),
        'M1': ('Reference', 'Left'), 'M2': ('Reference', 'Right'),
        'Nz': ('Reference', ''),
        # Old 10-20 naming: T3/T4 = temporal, T5/T6 = temporal
        'T3': ('Temporal', 'Left'), 'T4': ('Temporal', 'Right'),
        'T5': ('Temporal', 'Left'), 'T6': ('Temporal', 'Right'),
        'T7': ('Temporal', 'Left'), 'T8': ('Temporal', 'Right'),
    }

    def _classify(name):
        """Return (region, laterality) for a channel name."""
        if name in _explicit:
            return _explicit[name]

        # Try prefix match (longest first, handled by ordering)
        region = None
        for prefix, reg in _prefix_to_region:
            if name.startswith(prefix):
                region = reg
                break
        if region is None:
            return ('Extra', '')

        # Determine laterality from trailing characters
        suffix = name.lstrip('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
        if suffix:
            try:
                num = int(suffix)
                return (region, 'Left' if num % 2 == 1 else 'Right')
            except ValueError:
                pass
        if name.endswith('z') or name.endswith('Z'):
            return (region, '')
        return (region, '')

    for key, value in channels_objs.items():
        for ch in value:
            region, laterality = _classify(ch.name)
            if laterality and region not in ('Central', 'Reference', 'Extra'):
                full_lobe = f'{laterality} {region}'
            else:
                full_lobe = region
            ch.lobe = full_lobe
            ch.lobe_color = EEG_LOBE_COLORS.get(full_lobe, EEG_LOBE_COLORS.get(region, '#d3d3d3'))

    lobes_color_coding_str = ('Color coding by brain region based on standard '
                              '10-20/10-10 EEG electrode nomenclature.')
    return channels_objs, lobes_color_coding_str


def _lobes_of_other(channels_full):
    """A MEG system MEEGqc groups no brain areas for: every channel in one
    area, ``All channels``, each with a color picked by its name."""
    lobes_color_coding_str = 'For MEG systems other than MEGIN Triux or CTF color coding by lobe is not applied.'
    lobe_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#e377c2', '#d62728', '#bcbd22', '#17becf']
    print('___MEGqc___: ' + lobes_color_coding_str)

    for key, value in channels_full.items():
        for ch in value:
            ch.lobe = 'All channels'
            # A color from lobe_colors that varies between channels, picked
            # by the channel's name, so a channel has the same color in
            # every run (an unseeded random choice wrote another color
            # into the tables each time).
            ch.lobe_color = lobe_colors[zlib.crc32(ch.name.encode('utf-8')) % len(lobe_colors)]
    return channels_full, lobes_color_coding_str


def _lobes_by_system(channels_full, meg_system: str):
    """Each channel's area and color by the family of its system: MEGIN's
    306-channel Triux by its sensors' names, CTF by its sensors' names, EEG
    by the electrodes' names or positions, any other system one area."""
    if meg_system.upper() == 'TRIUX' and len(channels_full['mag']) == 102 and len(channels_full['grad']) == 204:
        # for 306 channel data in Elekta/Neuromag Treux system
        return add_Triux_lobes(channels_full)
    if meg_system.upper() == 'CTF':
        return add_CTF_lobes(channels_full)
    if meg_system.upper() == 'EEG':
        return add_EEG_lobes(channels_full)
    return _lobes_of_other(channels_full)


def assign_channels_properties(channels_short: dict, meg_system: str, system: str):
    """
    Assign lobe area to each channel according to the lobe area dictionary + the color for plotting + channel location.

    Can later try to make this function a method of the MEG_channels class.
    At the moment not possible because it needs to know the total number of channels to figure which meg system to use for locations. And MEG_channels class is created for each channel separately.

    Parameters
    ----------
    channels : dict
        dict with channels names like: {'mag': [...], 'grad': [...]}
    meg_system: str
        The system's family (:func:`meg_qc.systems.family`: Triux, CTF,
        EEG, OTHER), whose brain areas the channels are grouped by.
    system: str
        The system's name as the recording states it
        (:func:`meg_qc.systems.recording_system`), stored with every channel
        in its ``System`` column.

    Returns
    -------
    channels_objs : dict
        Dictionary with channel names for each channel type: mag, grad. Each channel has assigned lobe area and color for plotting + channel location.
    lobes_color_coding_str : str
        A string with information about the color coding of the lobes.

    """

    channels_full = copy.deepcopy(channels_short)

    # for understanding how the locations are obtained. They can be extracted as:
    # mag_locs = raw.copy().pick('mag').info['chs']
    # mag_pos = [ch['loc'][:3] for ch in mag_locs]
    # (XYZ locations are first 3 digit in the ch['loc']  where ch is 1 sensor in raw.info['chs'])

    # Assign lobe labels to the channels, and the system's name to every channel:
    channels_full, lobes_color_coding_str = _lobes_by_system(channels_full, meg_system)
    for value in channels_full.values():
        for ch in value:
            ch.system = system

    # sort channels by name:
    for key, value in channels_full.items():
        channels_full[key] = sorted(value, key=lambda x: x.name)

    return channels_full, lobes_color_coding_str


def sort_channels_by_lobe(channels_objs: dict):
    """ Sorts channels by lobes.

    Parameters
    ----------
    channels_objs : dict
        A dictionary of channel objects.

    Returns
    -------
    chs_by_lobe : dict
        A dictionary of channels sorted by ch type and lobe.

    """
    chs_by_lobe = {}
    for m_or_g in channels_objs:

        # put all channels into separate lists based on their lobes, in the
        # order each lobe first appears in the channel list (sorted by name
        # in assign_channels_properties). This order sets the rows of every
        # per-channel table; it came from a set before, so it followed string
        # hashing and changed from run to run.
        lobes_names = list(dict.fromkeys(ch.lobe for ch in channels_objs[m_or_g]))

        lobes_dict = {key: [] for key in lobes_names}
        # fill the dict with channels:
        for ch in channels_objs[m_or_g]:
            lobes_dict[ch.lobe].append(ch)

        # Sort the dictionary by lobes names (by the second word in the key, if
        # it exists). The sort is stable: lobes with the same second word
        # ("Left Frontal", "Right Frontal") keep their first-appearance order.
        chs_by_lobe[m_or_g] = dict(
            sorted(lobes_dict.items(), key=lambda x: x[0].split()[1] if len(x[0].split()) > 1 else ''))

    return chs_by_lobe
