# 14 GitHub Documentation

Everything that explains the project to a visitor lives in this folder.

| File | What it is for |
|---|---|
| [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) | The full write-up: dataset, every pipeline step, setup, design decisions, limitations, glossary |
| [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md) | All result tables: 14 baseline models, tuning, error analysis |
| [HOW_TO_RUN.md](HOW_TO_RUN.md) | Step-by-step instructions to run the app or the whole project, and fixes for common problems |
| `assets/` | Images used by the main README (charts and the app screenshot) |
| `collect_assets.py` | A small script that copies the chart images from the notebook output folders into `assets/` |

The main [README](../README.md) is in the repository root, because GitHub shows it on the front page.

## Refreshing the images

After re-running the notebooks, run this from the repository root:

```bash
python 14_GitHub_Documentation/collect_assets.py
```

It copies the chart images the README uses and tells you if any file is missing. The app screenshot is not created by the script. Start the app, take a screenshot of the **SMS Analyzer** page with a result showing, and save it as `assets/app_screenshot.png`.
