from pathlib import Path

from gsgscales import GSGMIX
from gsgscales.gsg import load_point_field


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = REPOSITORY_ROOT / "synthetic_data" / "Y_bimodal.csv"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "results" / "gsg_mix_example"
TABLE_DIRECTORY = OUTPUT_DIRECTORY / "tables"
PDF_SETTINGS = {
    "bins": 80,
    "min_count": 1,
    "grid_points": 400,
    "gh_points": 100,
}
PDF_LAG = 5.0


def main() -> None:
    data = load_point_field(INPUT_PATH)
    mode_1_seed = (
        data["x"].between(24.0, 39.0)
        & data["y"].between(14.0, 29.0)
    ).to_numpy(dtype=bool)
    mode_2_seed = (
        data["x"].between(100.0, 115.0)
        & data["y"].between(0.0, 15.0)
    ).to_numpy(dtype=bool)

    print(
        f"Loaded {len(data)} observations; "
        f"seed counts: {mode_1_seed.sum()} and {mode_2_seed.sum()}"
    )

    model = GSGMIX(
        n_lags=50,
        lag_step=1.0,
        lag_tolerance=0.5,
        plot_lags=(5.0, 15.0, 30.0),
        spatial_layout="regular",
        random_seed=1234,
        regular_sampling_rate_full=0.5,
    )
    model.fit(
        data,
        mode_1_seed=mode_1_seed,
        mode_2_seed=mode_2_seed,
    )
    lag_selection = model.select_lags(
        regular_lag_limit_mode="geometry",
        regular_geometry_method="maximum_inscribed_ball",
        regular_geometry_fraction=0.5,
    )

    analysis = model.analyze()
    result = analysis.finalize(parameter_method="mom_a")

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
            "variable": {"bimodal": PDF_SETTINGS},
            "increments": {"bimodal": [{"lag": PDF_LAG, **PDF_SETTINGS}]},
        },
    )

    print("\nResolved mode lag limits")
    print(
        f"Mode 1: {lag_selection.mode_1_lags[-1]:.4g}; "
        f"Mode 2: {lag_selection.mode_2_lags[-1]:.4g}"
    )
    classifier_result = result.classifier_result
    print(
        "Classifier "
        f"{classifier_result.termination_status} at repetition "
        f"{classifier_result.n_reps}"
    )
    print("\nGSG-MIX final parameters")
    parameter_columns = [
        "parameter_method", "p", "mu1", "mu2", "alpha1", "alpha2",
        "sigmaG1_squared", "sigmaG2_squared",
    ]
    print(
        result.final_parameters.loc[:, parameter_columns].to_string(index=False)
    )
    print(f"\nWrote {len(table_paths)} tables to {TABLE_DIRECTORY}")
    print(f"Wrote PDF tables to {variable_pdf_path} and {increment_pdf_path}")
    print(f"Wrote analysis metadata to {metadata_path}")


if __name__ == "__main__":
    main()
