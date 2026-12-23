"""Known answer sets for the 1940 schedule's single-mark columns.

``templates/1940/layout.json`` flags which columns are ``single_mark`` -- "one or
two characters only ... crop tightly and classify rather than running full
handwriting OCR" -- but it does not enumerate the codes, because the codes are a
property of the *enumerator instructions*, not of the page geometry. They live
here.

Source: "Instructions to Enumerators, Population and Agriculture, 1940"
(US Census Bureau, Form 16-A; the column-by-column instructions reproduced at
https://www.census.gov/history/pdf/1940instructions.pdf, cited by
``templates/1940/layout.json`` -> ``form.column_list_verified_against``).

These sets are used two ways:

1. as an OCR character whitelist, so a single-mark cell cannot come back as a
   punctuation salad; and
2. as a *plausibility* check -- a single-mark read that is not in the set is
   almost certainly wrong however confident the OCR engine claims to be, so its
   confidence is knocked down and the cell escalates to Tier-2.

Column 14 (highest grade completed) is a pattern rather than a set, so it gets a
regex instead.
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Sequence, Tuple

YES_NO = ("Yes", "No", "Y", "N")

#: Keyed by ``layout.json`` column ``name``.
MARK_CODES: Dict[str, Tuple[str, ...]] = {
    # Column 4 -- Home owned or rented
    "home_owned_or_rented": ("O", "R"),
    # Column 6 -- Does this household live on a farm?
    "lives_on_farm": YES_NO,
    # Column 9 -- Sex
    "sex": ("M", "F"),
    # Column 10 -- Color or race
    "color_or_race": ("W", "Neg", "In", "Ch", "Jp", "Fil", "Hin", "Kor", "Mex", "Neg."),
    # Column 12 -- Marital status
    "marital_status": ("S", "M", "Wd", "D"),
    # Column 13 -- Attended school or college since March 1, 1940
    "attended_school_since_mar_1_1940": YES_NO,
    # Column 16 -- Citizenship of the foreign born
    "citizenship_if_foreign_born": ("Na", "Pa", "Al", "AmCit", "NR"),
    # Column 20 -- Residence April 1, 1935: on a farm?
    "residence_1935_on_farm": YES_NO,
    # Columns 21-24 -- employment status battery
    "at_work_for_pay": YES_NO,
    "at_public_emergency_work": YES_NO,
    "seeking_work": YES_NO,
    "had_a_job": YES_NO,
    # Column 25 -- If not working: engaged in Housework / in School / Unable / Other
    "activity_if_not_working": ("H", "S", "U", "Ot"),
    # Column 30 -- Class of worker
    "class_of_worker": ("PW", "GW", "E", "OA", "NP"),
    # Column 33 -- Income other than wages of $50 or more
    "other_income_50_plus": YES_NO,
    # Supplementary 39/40 -- veteran; 42/43/48
    "veteran": YES_NO,
    "veteran_father_dead": YES_NO,
    "has_social_security_number": YES_NO,
    "deductions_made_1939": YES_NO,
    "married_more_than_once": YES_NO,
    # Supplementary 41 -- war or military service
    "war_or_military_service": ("W", "S", "SW", "C", "P", "B", "M", "R", "Ot"),
    # Supplementary 44 -- was the deduction on all/part of wages
    "deduction_share": ("1", "2", "3"),
    # Supplementary 47 -- usual class of worker
    "usual_class_of_worker": ("PW", "GW", "E", "OA", "NP"),
}

#: Column 14 -- highest grade of school completed. "None", grades 1-8,
#: "H-1".."H-4" (high school), "C-1".."C-5" (college, C-5 = 5 or more).
GRADE_PATTERN = re.compile(r"^(None|[1-8]|H-?[1-4]|C-?[1-5])$", re.IGNORECASE)

#: Columns whose answer is a free-form pattern, not a closed set.
PATTERNS: Dict[str, re.Pattern] = {
    "highest_grade_completed": GRADE_PATTERN,
}


def codes_for(column_name: str) -> Optional[Tuple[str, ...]]:
    return MARK_CODES.get(column_name)


def whitelist_for(column_name: str) -> Optional[str]:
    """Tesseract character whitelist for a single-mark column, if it has one."""
    codes = MARK_CODES.get(column_name)
    if not codes:
        return None
    chars = sorted({ch for code in codes for ch in code})
    return "".join(chars)


def _distance(a: str, b: str) -> int:
    """Levenshtein distance (stdlib only -- no third-party edit-distance dep)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
            )
        previous = current
    return previous[-1]


def normalise_mark(column_name: str, text: str) -> Tuple[str, float]:
    """Snap a single-mark OCR read onto the column's code set.

    Returns ``(normalised_text, plausibility)`` where plausibility is 1.0 for an
    exact code, 0.55 for a one-edit match (the read is probably right but the
    engine dropped or added a stroke), and 0.1 for something that is not a legal
    answer for this column at all.
    """
    cleaned = re.sub(r"[^0-9A-Za-z.]", "", text or "").strip()
    if not cleaned:
        return "", 0.0

    pattern = PATTERNS.get(column_name)
    if pattern is not None:
        return (cleaned, 1.0) if pattern.match(cleaned) else (cleaned, 0.1)

    codes = MARK_CODES.get(column_name)
    if not codes:
        return cleaned, 0.5 if len(cleaned) <= 4 else 0.2

    folded = cleaned.casefold()
    for code in codes:
        if folded == code.casefold():
            return _canonical(codes, code), 1.0
    best, best_distance = None, 99
    for code in codes:
        distance = _distance(folded, code.casefold())
        if distance < best_distance:
            best, best_distance = code, distance
    if best is not None and best_distance <= 1:
        return _canonical(codes, best), 0.55
    return cleaned, 0.1


def _canonical(codes: Sequence[str], code: str) -> str:
    """Collapse the Yes/No spelling variants onto ``Yes`` / ``No``."""
    if codes is YES_NO or tuple(codes) == YES_NO:
        return "Yes" if code.casefold().startswith("y") else "No"
    return code
