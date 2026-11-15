from pathlib import Path

from gsgscales import GSG
from gsgscales.gsg import load_series


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = REPOSITORY_ROOT / "synthetic_data" / "Y_unimodal_1d.csv"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "results" / "gsg_example"
TABLE_DIRECTORY = OUTPUT_DIRECTORY / "tables"
PDF_SETTINGS = {
    "bins": 80,
    "min_count": 1,
    "grid_points": 400,
    "gh_points": 100,
}
PDF_LAG = 15.0

# Preselected MOM_B stable interval for the synthetic series.
STABLE_LAG_INTERVAL = (10.0, 899.0)


def main() -> None:
    data = load_series(INPUT_PATH)
    print(f"Loaded {len(data)} observations")

    model = GSG(
        n_lags=1000,
        lag_step=1.0,
        lag_tolerance=0.5,
        plot_lags=(5.0, 15.0, 30.0),
        structure_orders=(0.5, 1.0, 1.5, 2.0),
    ).fit(data)

    analysis = model.analyze()
    fits = analysis.mom_b_parameters
    stable_lags = fits.loc[
        fits["fit_success"] & fits["lag"].between(*STABLE_LAG_INTERVAL),
        "lag",
    ]
    result = analysis.finalize(
        parameter_method="mom_b",
        stable_lags=stable_lags,
    )

    table_paths = result.export_tables(TABLE_DIRECTORY)
    variable_pdf_path = TABLE_DIRECTORY / "variable_pdf.csv"
    increment_pdf_path = TABLE_DIRECTORY / f"increment_pdf_lag_{PDF_LAG:g}.csv"
    result.variable_pdf_table(**PDF_SETTINGS).to_csv(
        variable_pdf_path, index=False,
    )
    result.increment_pdf_table(PDF_LAG, **PDF_SETTINGS).to_csv(
        increment_pdf_path, index=False,
    )
    metadata_path = result.export_metadata(
        OUTPUT_DIRECTORY / "analysis_metadata.json",
        pdf_settings={
            "variable": {"full_series": PDF_SETTINGS},
            "increments": {"full_series": [{"lag": PDF_LAG, **PDF_SETTINGS}]},
        },
    )

    print("\nGSG final parameters")
    parameter_columns = ["parameter_method", "alpha", "sigmaG2"]
    print(
        result.final_parameters.loc[:, parameter_columns].to_string(index=False)
    )
    print(f"\nWrote {len(table_paths)} tables to {TABLE_DIRECTORY}")
    print(f"Wrote PDF tables to {variable_pdf_path} and {increment_pdf_path}")
    print(f"Wrote analysis metadata to {metadata_path}")


if __name__ == "__main__":
    main()
