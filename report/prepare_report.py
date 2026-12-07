"""Refresh the report inputs and package them for Overleaf after running the evaluation."""
import csv
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

REPORT = Path(__file__).resolve().parent
OUTPUTS = REPORT.parent / "outputs"
TABLES = OUTPUTS / "tables"


def main():
    meta = json.loads((TABLES / "evaluation_summary.json").read_text(encoding="utf-8"))
    selection = json.loads((TABLES / "model_selection.json").read_text(encoding="utf-8"))
    with (TABLES / "evaluation_results.csv").open(encoding="utf-8") as source:
        results = list(csv.DictReader(source))
    by_name = {r["Model"]: r for r in results}
    full = by_name["Selected model (full catalog)"]
    pop = by_name["Most popular"]
    metrics = ["Precision@5", "Recall@5", "MAP@5", "HitRate@5"]
    selected = selection["selected"]
    values = {
        "SelGamma": selected["gamma"], "SelScheme": selected["scheme"],
        "InnerTrain": f"{selection['inner_train_ratings']:,}",
        "InnerValid": f"{selection['validation_ratings']:,}",
        "ValidUsers": selection["users"],
        "HitUsers": round(float(full["HitRate@5"]) * meta["evaluated_users"]),
        "PopHitUsers": round(float(pop["HitRate@5"]) * meta["evaluated_users"]),
        "HitSlots": round(float(full["Precision@5"]) * meta["evaluated_users"] * 5),
        "FullTitles": f"{int(full['Distinct titles']):,}",
        "PopTitles": f"{int(pop['Distinct titles']):,}",
        "FullAuthors": f"{float(full['Mean distinct authors']):.2f}",
        "Outside": meta["positive_events_outside_train_pool"],
        "OutsideUsers": meta["users_with_positive_outside_train_pool"],
        "PositiveEvents": f"{meta['positive_test_events']:,}",
    }
    for col, key in zip(metrics, ["Precision", "Recall", "Map", "Hit"]):
        values["Full" + key] = f"{float(full[col]):.4f}"
        values["Pop" + key] = f"{float(pop[col]):.4f}"
    lines = [r"\newcommand{\%s}{%s}" % (name, value) for name, value in values.items()]
    def rows(name, contents):
        lines.append(r"\newcommand{\%s}{%%" % name)
        lines.extend(" & ".join(row) + r" \\" for row in contents)
        lines.append("}")
    rows("BenchmarkRows", [[r["Model"], *[f"{float(r[k]):.4f}" for k in metrics],
                            f"{int(r['Distinct titles']):,}", f"{float(r['Ranking seconds']):.2f}"]
                           for r in results])
    rows("ValidationRows", [[r["scheme"].title(), str(r["gamma"]),
                             f"{r['Precision@5']:.4f}", f"{r['MAP@5']:.4f}"]
                            for r in selection["candidates"]])
    rows("IntervalRows", [[k, f"{float(full[k])-float(pop[k]):+.4f}",
                           f"{meta['model_minus_popularity_ci95'][k][0]:+.4f}",
                           f"{meta['model_minus_popularity_ci95'][k][1]:+.4f}"] for k in metrics])
    (REPORT / "results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figures = REPORT / "figures"
    figures.mkdir(exist_ok=True)
    assets = [REPORT / "main.tex", REPORT / "results.tex"]
    for figure in sorted((OUTPUTS / "figures").glob("fig*.png")):
        target = figures / figure.name
        shutil.copyfile(figure, target)
        assets.append(target)
    with ZipFile(REPORT / "overleaf_ieee_report.zip", "w", ZIP_DEFLATED) as archive:
        for asset in assets:
            archive.write(asset, asset.relative_to(REPORT))


if __name__ == "__main__":
    main()
