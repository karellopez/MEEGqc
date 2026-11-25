# Bundled typefaces

MEEGqc draws its interface in the same two typefaces on macOS, Windows and
Linux, so it looks the same everywhere and no text falls back to a font a
system happens to have.

| Typeface | Files | Version | Source | License |
|---|---|---|---|---|
| Inter | `Inter-Regular.ttf`, `Inter-Medium.ttf`, `Inter-SemiBold.ttf`, `Inter-Bold.ttf` | 4.1 (static TTF from `extras/ttf`) | https://github.com/rsms/inter/releases/tag/v4.1 | SIL Open Font License 1.1, `Inter-OFL.txt` |
| JetBrains Mono NL | `JetBrainsMonoNL-Regular.ttf`, `JetBrainsMonoNL-Bold.ttf` | 2.304 (`fonts/ttf/JetBrainsMonoNL-*.ttf` from `JetBrainsMono-2.304.zip`) | https://github.com/JetBrains/JetBrainsMono/releases/tag/v2.304 | SIL Open Font License 1.1, `JetBrainsMono-OFL.txt` (the release's `OFL.txt`) |

Inter is the interface (`meg_qc.miscellaneous.GUI.typefaces.UI_FAMILY`);
JetBrains Mono NL is for logs, the Live terminal and command output only
(`MONO_FAMILY`). Both are registered with Qt by `typefaces.load()` before the
first window is built. The files are unmodified; the license permits bundling
them with software, and each license file travels with its fonts.

Why the NL ("no ligatures") build: the standard JetBrains Mono joins pairs
such as `->`, `>=`, `<=`, `!=`, `==`, `...` and `::` into one symbol, so a log
would show `mne≥1.6` where pip wrote `mne>=1.6`, and an arrow where a message
wrote `->`. Logs must show the characters that were written. The NL build has
no such substitutions at all; it is the same design otherwise. Turning the
feature off in Qt instead (`QFont.setFeature`) needs Qt 6.7, and MEEGqc
supports PyQt6 from 6.5. `tests/gui/test_typefaces.py` checks that these pairs
are drawn as their separate characters.
