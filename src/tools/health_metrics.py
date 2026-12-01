"""Deterministic health-metric calculators, exposed as LangChain tools so
knowledge_agent can call them when a user explicitly asks for one of these
calculations and has supplied the needed numbers. Pure arithmetic, no LLM
involved in computing the numbers - same reasoning as keeping nutrition
math in Python rather than trusting a model to compute or recall it.

These are personal-metric estimators, not diagnoses - every result here is
a baseline/approximation and should be presented with the same "consult a
professional" framing the rest of the project uses, not as a final answer.
"""
from __future__ import annotations

from typing import Literal

from langchain_core.tools import tool

ActivityLevel = Literal["sedentary", "lightly_active", "moderately_active", "very_active", "extra_active"]
Sex = Literal["male", "female"]
Goal = Literal["weight_loss", "maintenance", "muscle_gain"]

ACTIVITY_MULTIPLIERS: dict[str, float] = {
    "sedentary": 1.2,
    "lightly_active": 1.375,
    "moderately_active": 1.55,
    "very_active": 1.725,
    "extra_active": 1.9,
}

# (protein grams per kg bodyweight, fat as a fraction of total calories) -
# carbohydrates fill whatever calories remain. Evidence-informed defaults,
# not individualized dietetic advice.
GOAL_MACROS: dict[str, tuple[float, float]] = {
    "weight_loss": (2.0, 0.25),
    "maintenance": (1.6, 0.30),
    "muscle_gain": (2.2, 0.25),
}


@tool
def calculate_bmr_tdee(
    age_years: float,
    sex: Sex,
    height_cm: float,
    weight_kg: float,
    activity_level: ActivityLevel,
) -> dict:
    """Compute Basal Metabolic Rate (BMR) and Total Daily Energy Expenditure
    (TDEE) using the Mifflin-St Jeor equation. Use this when the user asks
    for their BMR, TDEE, or daily calorie needs and has given their age,
    sex, height, weight, and activity level - don't estimate this yourself,
    and don't guess at missing inputs; ask the user for whichever of these
    five values is missing instead."""
    sex_term = 5 if sex == "male" else -161
    bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age_years + sex_term
    tdee = bmr * ACTIVITY_MULTIPLIERS[activity_level]
    return {
        "bmr_kcal": round(bmr, 1),
        "tdee_kcal": round(tdee, 1),
        "activity_level": activity_level,
    }


@tool
def calculate_macro_split(
    daily_calories: float,
    weight_kg: float,
    goal: Goal,
) -> dict:
    """Split a daily calorie target into protein/fat/carbohydrate grams for
    a given goal (weight_loss, maintenance, or muscle_gain). Requires:
    daily_calories, weight_kg, goal. The daily_calories value must come
    either directly from the user, or from a calculate_bmr_tdee call you
    already made that itself had every one of ITS required inputs
    (age_years, sex, height_cm, weight_kg, activity_level) explicitly given
    by the user - never from a daily_calories figure you estimated or
    adjusted yourself (e.g. applying your own "weight loss deficit" to a
    TDEE). If you don't have a real daily_calories number from one of those
    two sources, don't call this tool - ask the user for their target
    calories (or the missing BMR/TDEE inputs) instead."""
    protein_g_per_kg, fat_pct = GOAL_MACROS[goal]
    protein_g = protein_g_per_kg * weight_kg
    protein_kcal = protein_g * 4
    fat_kcal = daily_calories * fat_pct
    fat_g = fat_kcal / 9
    carb_kcal = max(daily_calories - protein_kcal - fat_kcal, 0)
    carb_g = carb_kcal / 4
    return {
        "protein_g": round(protein_g, 1),
        "fat_g": round(fat_g, 1),
        "carbohydrate_g": round(carb_g, 1),
        "daily_calories": daily_calories,
        "goal": goal,
    }


@tool
def calculate_body_metrics(
    height_cm: float,
    weight_kg: float,
    age_years: float,
    sex: Sex,
) -> dict:
    """Compute BMI, a rough body-fat percentage estimate, and a baseline
    daily hydration target from height, weight, age, and sex. Use this when
    the user shares their measurements and asks about BMI, body fat, or how
    much water to drink - don't estimate any of these yourself, and don't
    answer from this description either: call the tool and use its actual
    returned numbers, never a number you recall this tool "usually" gives.

    BMI uses India-appropriate cutoffs (lower than global WHO thresholds,
    since global cutoffs under-detect metabolic risk in South Asian
    populations at the same BMI). Body fat % and the hydration target are
    both population-level approximations, not personalized or a substitute
    for an actual measurement."""
    height_m = height_cm / 100
    bmi = weight_kg / (height_m ** 2)

    if bmi < 18.5:
        category = "underweight"
    elif bmi < 23:
        category = "normal"
    elif bmi < 25:
        category = "overweight"
    else:
        category = "obese"

    sex_term = 1 if sex == "male" else 0
    body_fat_pct = 1.20 * bmi + 0.23 * age_years - 10.8 * sex_term - 5.4

    hydration_liters = weight_kg * 0.033

    return {
        "bmi": round(bmi, 1),
        "bmi_category": category,
        "bmi_cutoffs": "Asian/India-specific (WHO Asia-Pacific), not global WHO cutoffs",
        "estimated_body_fat_pct": round(body_fat_pct, 1),
        "daily_hydration_liters": round(hydration_liters, 2),
    }


HEALTH_METRIC_TOOLS = [calculate_bmr_tdee, calculate_macro_split, calculate_body_metrics]
