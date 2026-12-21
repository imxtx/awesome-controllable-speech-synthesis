# Controllable Speech Synthesis · Paper Library

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](./LICENSE)

[Browse the library](https://imxtx.github.io/awesome-controllable-speech-synthesis/) · [Edit the curated list](https://github.com/imxtx/awesome-controllable-speech-synthesis/blob/main/README.md) · [Run the update](https://github.com/imxtx/awesome-controllable-speech-synthesis/actions/workflows/update-pages.yml)

This branch holds the Vue application and its paper catalog. The workflow lives on the default branch. GitHub Pages must use **GitHub Actions** as its publishing source.

## License

The application is licensed under [MITNC-1.0 (MIT + NO CLAUDE)](./LICENSE). Third-party dependencies, paper abstracts, and linked resources retain their own terms.

## Maintenance

- Add curated papers to Follow-up Papers in the main README as usual. A push rebuilds the library. The workflow never writes to main.
- The scheduled run starts at 01:17 UTC (09:17 in China). Use **Run workflow** on main to publish UI changes immediately. Check the job log for the last successful arXiv timestamp and any metadata warnings.
- Automatic discovery reads arXiv speech categories and title queries. The first import covers 30 days, later runs overlap the previous successful search by seven days. The site stores descriptive metadata only and links to arXiv. A failed search keeps the previous automatic results and cursor.
- Add a bare arXiv ID such as `2612.12345` or a lower-case DOI to `data/exclude.json` to remove an automatic paper on the next sync. Curated entries always take priority. Adjust the patterns in `scripts/classify.ts` for future discoveries.
- “This week” counts additions since Monday UTC. The initial curated import is the baseline. Publication dates use arXiv first submission for preprints and the curated publication period for other papers.
- Search and filtering run locally. Bookmark the URL to share a filtered list. Multiple resource requirements are cumulative. No source or year selected means all.
- GitHub can disable schedules after 60 days of inactivity in public repositories. If the sync date stops advancing, check **Actions** for failures or a disabled schedule.

## Development

Use Node 22.16+ with npm, Git and curl. Check out `gh-pages` and run `npm ci`, then `npm run dev`. The committed snapshot works offline. To refresh from the local main branch, run `npm run sync` or `npm run sync -- --offline` to skip network requests. Set `README_PATH` to the main README in a separate checkout if needed.

Run `npm test`, `npm run build` and `npm run smoke` before publishing. The browser tests require Chrome and start a temporary loopback preview server. They write screenshots to the system temporary directory. Pull the latest bot commits before editing this branch.
