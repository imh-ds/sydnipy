"""Minimal runnable robustness check example on the bundled `grit` dataset."""

from __future__ import annotations

from sydnipy import load_grit, sydni


def main() -> None:
    grit = load_grit().dropna().reset_index(drop=True)
    openness = [f"o{i}" for i in range(1, 6)]
    extraversion = [f"e{i}" for i in range(1, 6)]

    result = sydni(
        data=grit,
        variables=openness + extraversion,
        covariates=["gs1", "gs2"],
        engine="copula",
        measurement_blocks={"openness": openness, "extraversion": extraversion},
        n_aug=100,
        seed=123,
    )

    meta = result.models["all"]
    print(f"Generated {len(result.data)} rows × {result.data.shape[1]} cols")
    print(f"Auto between_block_shrink: {meta['between_block_shrink']:.4f}")
    print(f"Within-family max corr change: {meta['within_family_correlation_max_change']:.3e}")
    print(
        "Structural corr MAE (raw -> calibrated): "
        f"{meta['structural_correlation_error_raw']:.4f} -> "
        f"{meta['structural_correlation_error_calibrated']:.4f}"
    )


if __name__ == "__main__":
    main()
