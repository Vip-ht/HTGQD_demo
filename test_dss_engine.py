"""Unit tests verifying DSS engine formulas against the midterm report and real CSV data."""

import unittest

import numpy as np

from dss_engine import (
    build_saaty_matrix,
    compute_two_level_ahp,
    derive_hierarchy_from_flat_weights,
    evaluate_candidates,
    filter_candidates,
    get_criteria_meta,
    get_midterm_example_data,
    get_preset_weights_for_criteria,
    load_dataset,
    normalize_domain,
    sensitivity_analysis_group,
)


class TestDSSEngine(unittest.TestCase):
    """Verify AHP, SAW, TOPSIS, conjunctive filtering, and simulated criteria toggles."""

    def test_midterm_report_worked_example_tables_b3_to_b6(self) -> None:
        ex = get_midterm_example_data()
        df = ex["df"]
        criteria = get_criteria_meta("Attack", c8_is_benefit=True, enabled_sim_cols=None)

        q_group = build_saaty_matrix(ex["group_names"], ex["group_pairs"])
        local_names = {
            "KQ1": ["c1", "c2"],
            "KQ2": ["c3", "c4", "c5"],
            "KQ3": ["c6"],
            "KQ4": ["c7", "c8"],
        }
        local_mats = {
            g: build_saaty_matrix(cols, ex["local_pairs"][g])
            for g, cols in local_names.items()
        }

        ahp_res = compute_two_level_ahp(
            criteria, q_group, ex["group_names"], local_mats, local_names
        )

        # Table B.4: group weights W = [0.351, 0.189, 0.109, 0.351]
        W_actual = [ahp_res["W_map"][g] for g in ex["group_names"]]
        for act, exp in zip(W_actual, [0.351, 0.189, 0.109, 0.351]):
            self.assertAlmostEqual(act, exp, places=2)
        self.assertLessEqual(ahp_res["group_ahp"]["cr"], 0.10)

        # Table B.5: global weights [0.234, 0.117, 0.102, 0.056, 0.031, 0.109, 0.234, 0.117]
        expected_w = [0.234, 0.117, 0.102, 0.056, 0.031, 0.109, 0.234, 0.117]
        for act, exp in zip(ahp_res["weights"], expected_w):
            self.assertAlmostEqual(float(act), exp, places=2)
        self.assertAlmostEqual(float(np.sum(ahp_res["weights"])), 1.0, places=6)

        # Table B.6: S(i) and Rank
        eval_res = evaluate_candidates(
            df,
            criteria,
            ahp_res["weights"],
            ahp_res["W_map"],
            ahp_res["v_map"],
            topsis_norm_mode="vector",
            primary_method="SAW",
        )
        res_df = eval_res["results_df"].set_index("name")
        expected_scores = {
            "A₁": (0.603, 4),
            "A₂": (0.738, 3),
            "A₃": (0.430, 5),
            "A₄": (0.783, 1),
            "A₅": (0.769, 2),
        }
        for name, (exp_s, exp_rank) in expected_scores.items():
            self.assertAlmostEqual(float(res_df.loc[name, "S_SAW"]), exp_s, places=2)
            self.assertEqual(int(res_df.loc[name, "Rank_SAW"]), exp_rank)
            c_topsis = float(res_df.loc[name, "C_TOPSIS"])
            self.assertGreaterEqual(c_topsis, 0.0)
            self.assertLessEqual(c_topsis, 1.0)

        # Sensitivity check from report: W = (0.80, 0.10, 0.05, 0.05) -> A1 > A2 > A4 > A5 > A3
        W_heavy = {"KQ1": 0.80, "KQ2": 0.10, "KQ3": 0.05, "KQ4": 0.05}
        w_heavy = np.array(
            [W_heavy[c.group] * ahp_res["v_map"][c.col] for c in criteria], dtype=float
        )
        heavy_eval = evaluate_candidates(
            df, criteria, w_heavy, W_heavy, ahp_res["v_map"], primary_method="SAW"
        )
        self.assertEqual(
            heavy_eval["results_df"]["name"].tolist(),
            ["A₁", "A₂", "A₄", "A₅", "A₃"],
        )

    def test_real_dataset_and_position_cost_logic(self) -> None:
        df = load_dataset()
        self.assertEqual(len(df), 2101)

        # Defender: c1 (goals conceded/90') MUST be cost (lower value -> higher normalized r_c1)
        defenders = filter_candidates(
            df,
            position="Defender",
            competitions=["GB1", "ES1", "IT1", "L1", "FR1"],
            budget_range_m=(0.0, 30.0),
            salary_range_m=(0.0, 10.0),
            age_range=(18, 32),
            min_minutes=900,
            contract_missing_policy="drop",
        )
        self.assertGreater(len(defenders), 10)
        criteria_def = get_criteria_meta("Defender", c8_is_benefit=True)
        self.assertTrue(criteria_def[0].is_cost)

        preset_w = get_preset_weights_for_criteria("Cân bằng", criteria_def)
        w_vec, W_map, v_map = derive_hierarchy_from_flat_weights(criteria_def, preset_w)
        eval_def = evaluate_candidates(defenders, criteria_def, w_vec, W_map, v_map)
        rdf = eval_def["results_df"]
        best_c1_idx = rdf["c1"].idxmin()
        self.assertAlmostEqual(float(rdf.loc[best_c1_idx, "r_c1"]), 1.0, places=6)

    def test_simulated_criteria_toggle_on_off(self) -> None:
        df = load_dataset()
        attackers = filter_candidates(
            df,
            position="Attack",
            competitions=["GB1", "ES1"],
            budget_range_m=(0.0, 50.0),
            salary_range_m=(0.0, 10.0),
            age_range=(18, 30),
            min_minutes=1000,
        )
        # Toggle OFF
        crit_off = get_criteria_meta("Attack", c8_is_benefit=True, enabled_sim_cols=[])
        self.assertEqual(len(crit_off), 8)
        w_off_dict = get_preset_weights_for_criteria("Cân bằng", crit_off)
        w_off, W_off, v_off = derive_hierarchy_from_flat_weights(crit_off, w_off_dict)
        res_off = evaluate_candidates(attackers, crit_off, w_off, W_off, v_off)
        self.assertNotIn("KQ5", res_off["results_df"].columns)

        # Toggle ON (all 4 simulated features)
        sim_cols = ["speed", "stamina", "heading", "injury_days"]
        crit_on = get_criteria_meta("Attack", c8_is_benefit=False, enabled_sim_cols=sim_cols)
        self.assertEqual(len(crit_on), 12)
        self.assertTrue(crit_on[7].is_cost)   # c8 switched to cost
        self.assertTrue(crit_on[-1].is_cost)  # injury_days is cost
        w_on_dict = get_preset_weights_for_criteria("Cân bằng", crit_on)
        w_on, W_on, v_on = derive_hierarchy_from_flat_weights(crit_on, w_on_dict)
        self.assertAlmostEqual(float(np.sum(w_on)), 1.0, places=6)
        res_on = evaluate_candidates(attackers, crit_on, w_on, W_on, v_on)
        self.assertIn("KQ5", res_on["results_df"].columns)
        self.assertFalse(res_on["results_df"]["S_SAW"].isna().any())
        self.assertFalse(res_on["results_df"]["C_TOPSIS"].isna().any())

        # Sensitivity analysis works with KQ5
        sens_df = sensitivity_analysis_group(
            res_on["X"],
            res_on["R"],
            res_on["results_df"]["name"].tolist()[:5],
            crit_on,
            W_on,
            v_on,
            target_group="KQ5",
        )
        self.assertFalse(sens_df.empty)

    def test_single_candidate_edge_case(self) -> None:
        df = load_dataset().head(1).copy()
        criteria = get_criteria_meta(str(df.iloc[0]["position"]), c8_is_benefit=True)
        w_dict = get_preset_weights_for_criteria("Cân bằng", criteria)
        w_vec, W_map, v_map = derive_hierarchy_from_flat_weights(criteria, w_dict)
        # Ensure c8 is finite
        df["c8"] = df["c8"].fillna(12.0)
        res = evaluate_candidates(df, criteria, w_vec, W_map, v_map)
        self.assertEqual(len(res["results_df"]), 1)
        self.assertAlmostEqual(float(res["results_df"].iloc[0]["S_SAW"]), 1.0, places=6)
        self.assertAlmostEqual(float(res["results_df"].iloc[0]["C_TOPSIS"]), 1.0, places=6)

        R_single = normalize_domain(np.array([[10.0, 0.0]]), [False, True])
        np.testing.assert_allclose(R_single, np.array([[1.0, 1.0]]))


if __name__ == "__main__":
    unittest.main()
