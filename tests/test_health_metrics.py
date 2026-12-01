"""Unit tests for the deterministic health-metric tools - pure arithmetic,
no LLM/API calls, so these run fast and free. Each test hand-verifies the
formula against known values, and uses .invoke() (not calling the
underlying function directly) to confirm these work as actual LangChain
tools, since that's the whole point of wrapping them this way.
"""
import pytest

from src.tools.health_metrics import calculate_bmr_tdee, calculate_body_metrics, calculate_macro_split


def test_bmr_tdee_male_sedentary():
    result = calculate_bmr_tdee.invoke({
        "age_years": 30, "sex": "male", "height_cm": 180, "weight_kg": 75, "activity_level": "sedentary",
    })
    # Mifflin-St Jeor: 10*75 + 6.25*180 - 5*30 + 5 = 1730
    assert result["bmr_kcal"] == pytest.approx(1730.0)
    assert result["tdee_kcal"] == pytest.approx(1730.0 * 1.2)


def test_bmr_tdee_female_moderately_active():
    result = calculate_bmr_tdee.invoke({
        "age_years": 25, "sex": "female", "height_cm": 165, "weight_kg": 60, "activity_level": "moderately_active",
    })
    # 10*60 + 6.25*165 - 5*25 - 161 = 1345.25 - results are rounded to 1
    # decimal place, so compare with an absolute tolerance, not pytest's
    # default relative one (too tight for a value this close to a rounding
    # boundary).
    assert result["bmr_kcal"] == pytest.approx(1345.25, abs=0.05)
    assert result["tdee_kcal"] == pytest.approx(1345.25 * 1.55, abs=0.1)


def test_macro_split_maintenance():
    result = calculate_macro_split.invoke({"daily_calories": 2000, "weight_kg": 70, "goal": "maintenance"})
    assert result["protein_g"] == pytest.approx(1.6 * 70)
    assert result["fat_g"] == pytest.approx((2000 * 0.30) / 9, abs=0.05)
    expected_carb_kcal = 2000 - (1.6 * 70 * 4) - (2000 * 0.30)
    assert result["carbohydrate_g"] == pytest.approx(expected_carb_kcal / 4)


def test_macro_split_never_goes_negative_on_carbs():
    # An extreme protein target + fat % could overshoot total calories -
    # carbs must clamp to 0, not go negative.
    result = calculate_macro_split.invoke({"daily_calories": 800, "weight_kg": 90, "goal": "muscle_gain"})
    assert result["carbohydrate_g"] >= 0


def test_body_metrics_bmi_and_category_use_asian_cutoffs():
    result = calculate_body_metrics.invoke({
        "height_cm": 170, "weight_kg": 70, "age_years": 30, "sex": "male",
    })
    bmi = 70 / (1.70 ** 2)
    assert result["bmi"] == pytest.approx(round(bmi, 1))
    # 23 <= 24.2 < 25 -> "overweight" under Asian cutoffs (would be "normal" under global WHO)
    assert result["bmi_category"] == "overweight"
    assert result["daily_hydration_liters"] == pytest.approx(70 * 0.033, rel=1e-3)


def test_body_metrics_normal_category_boundary():
    # height/weight chosen to land just under the Asian "overweight" cutoff of 23
    result = calculate_body_metrics.invoke({
        "height_cm": 170, "weight_kg": 65, "age_years": 30, "sex": "female",
    })
    assert result["bmi_category"] == "normal"
