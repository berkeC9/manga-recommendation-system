# Content-based manga recommendation system

This project ranks five catalog items using textual and categorical metadata from MyAnimeList. A reader can enter a username from the July 2023 snapshot or search by canonical title, English title, short English prefix before a colon, or MAL ID.

## Reproduce the environment

Tested with Python 3.11.5 on Windows. From the project root, run the following commands in PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux or macOS use Python 3.11 and the interpreter in `.venv/bin/python`. The initial preprocessing run needs the NLTK stopwords, WordNet, and OMW resources. On an offline machine provision these corpora via `NLTK_DATA` first.

## Dataset and first launch

Download version 4, dated July 26, 2023, from [Manga 2024 details with Review](https://www.kaggle.com/datasets/ddmasterdon/manga-2023-details-with-review/versions/4). The downloaded ZIP has SHA-256 `7e52437fed86837e6762995f583aef205191e21115716adb07cd573c7943b8e4`.

Place `manga_raw.csv` and `manga_ratinga.csv` together in `data/archive/`. The preprocessing script also checks `data/` and the project root in that order. The publisher's `manga_cleaned.csv` is optional and was used only for the data-quality audit. Large CSVs and the fitted model are excluded from Git.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If using the submission ZIP, extract it first. The ZIP contains the paper, code, executed notebook and presentation assets. Raw data and the fitted model can be regenerated with these instructions.

The first launch builds missing processed CSVs and fits the released configuration using all available ratings. Later launches load `data/processed/recommender_model.joblib`. Use only a model you trained locally or obtained from a trusted source. The sidebar candidate pool applies to user recommendations. Item searches use the full catalog. Try `WRATH`, `Attack on Titan`, `Demon Slayer`, or MAL ID `1`. A username must occur in the dataset. For duplicate titles, use a MAL ID to select an exact edition.

## Repeat the experiments and refresh the paper

```powershell
.\.venv\Scripts\python.exe src/preprocessing.py
.\.venv\Scripts\python.exe src/eda.py
.\.venv\Scripts\python.exe src/evaluate.py
.\.venv\Scripts\python.exe src/model.py
.\.venv\Scripts\python.exe src/architecture_diagram.py
.\.venv\Scripts\python.exe report/prepare_report.py
```

Evaluation uses a per-user 80/20 outer split. A second split inside its training partition selects the field weights and cosine exponent by validation MAP@5. The full-catalog and training-rated results, paired bootstrap intervals, and the validation grid are stored in `outputs/tables/`. The final fit for the GUI uses the selected settings and all observed ratings. Runtime depends on hardware. The notebook in `notebooks/` can generate missing EDA and evaluation outputs and illustrates the same recommendation paths.

The GUI figure is a capture of the running app. To update it after changing the interface, generate a list for `ALIXLEFIFOU` and capture the input, reader summary and five-title table into `outputs/figures/fig5_gui_screenshot.png` before running the report preparation step. Import `report/overleaf_ieee_report.zip` into Overleaf, choose `main.tex`, and compile with pdfLaTeX. The same inputs can be compiled locally by running pdfLaTeX twice from `report/` with the standard IEEEtran conference class installed.
