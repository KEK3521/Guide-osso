import unittest

from src.htates_cost_model import (
    calculate_htates_costs_thermogis,
    estimate_htates_auxiliary_pump_electricity,
)


class TestHtatesPumpElectricity(unittest.TestCase):
    def test_estimate_uses_total_thermal_energy_moved(self):
        result = estimate_htates_auxiliary_pump_electricity(
            annual_charged_thermal_MWh=158.4,
            annual_discharged_thermal_MWh=94.3,
            thermal_to_pump_electricity_ratio=35.0,
        )

        self.assertAlmostEqual(
            result["annual_thermal_energy_moved_MWh"], 252.7
        )
        self.assertAlmostEqual(
            result["annual_pump_electricity_MWh"], 252.7 / 35.0
        )

    def test_pump_electricity_changes_opex_but_not_capex(self):
        without_pump = calculate_htates_costs_thermogis(
            well_depth_m=700.0,
            installed_capacity_MW=1.2,
            annual_pump_electricity_MWh=0.0,
        )
        with_pump = calculate_htates_costs_thermogis(
            well_depth_m=700.0,
            installed_capacity_MW=1.2,
            annual_pump_electricity_MWh=7.0,
        )

        self.assertEqual(
            without_pump["total_capex_eur"],
            with_pump["total_capex_eur"],
        )
        self.assertAlmostEqual(
            with_pump["annual_opex_eur_per_year"]
            - without_pump["annual_opex_eur_per_year"],
            7.0 * 80.0,
        )
        self.assertAlmostEqual(
            with_pump["total_annualized_cost_eur_per_year"]
            - without_pump["total_annualized_cost_eur_per_year"],
            7.0 * 80.0,
        )

    def test_ratio_must_be_positive(self):
        with self.assertRaises(ValueError):
            estimate_htates_auxiliary_pump_electricity(1.0, 1.0, 0.0)


if __name__ == "__main__":
    unittest.main()
