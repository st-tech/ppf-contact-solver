# Localization catalogs

UI translations for the add-on. `__init__.py` registers every catalog at
startup. Users pick a language under **Preferences > Interface > Language**.

## Files

- `en.json`: every translatable English string, mapped to itself. Add new
  strings here and to every locale file in the same change.
  `addon_host_tests/_i18n_catalog_coverage_.py` fails on a shown string missing
  here, and names where it is used.
- `<locale>.json` (`ja_JP.json`, `zh_HANS.json`, `ko_KR.json`, ...): English to
  translation.

## Translating

Edit only the values in `<locale>.json`:

```json
{
  "Contact Solver": "コンタクトソルバー",
  "Connect": "接続",
  "Created pin '{name}' with {count} points": "{count} 点でピン '{name}' を作成しました"
}
```

Rules:

- `""` means untranslated; English shows. Partial catalogs are safe.
- Keep every `{placeholder}` exactly, with braces and format spec
  (`{value:.2f}`). You may move it. Mismatched placeholders make the UI use
  English.
- Do not translate MCP, UUID, SSH, TCP, PC2, Docker, Jupyter, GPU, CUDA, Zozo.
- Keep punctuation, quotes, ellipses and trailing colons.

## Adding a language

1. Copy `en.json` to `<locale>.json`, using a Blender language code (`fr_FR`,
   `de_DE`, `es`, `zh_HANT`).
2. Translate each value, or leave it empty.
3. Restart. No Python change or code review of strings is needed.
