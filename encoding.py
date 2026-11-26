from enum import Enum

import pandas as pd

FEATURE_ORDER = [
    "Age",
    "work_interfere_ordered",
    "us_resident",
    "benefits_num",
    "wellness_program_num",
    "seek_help_num",
    "anonymity_num",
    "leave_ordered",
    "no_employees_num",
    "gender_numeric",
    "family_history_num",
    "care_options_numeric",
    "phys_health_consequence_num",
    "self_employed_num",
]


class Gender(str, Enum):
    male = "male"
    female = "female"
    other = "other"


class WorkInterfere(str, Enum):
    dont_know = "dont_know"
    never = "never"
    rarely = "rarely"
    sometimes = "sometimes"
    often = "often"


class CompanySize(str, Enum):
    s1_5 = "1-5"
    s6_25 = "6-25"
    s26_100 = "26-100"
    s100_500 = "100-500"
    s500_1000 = "500-1000"
    s1000_plus = "1000+"


class YesNoUnsure(str, Enum):
    yes = "yes"
    no = "no"
    dont_know = "dont_know"


class Leave(str, Enum):
    dont_know = "dont_know"
    very_difficult = "very_difficult"
    somewhat_difficult = "somewhat_difficult"
    somewhat_easy = "somewhat_easy"
    very_easy = "very_easy"


class YesNoMaybe(str, Enum):
    yes = "yes"
    no = "no"
    maybe = "maybe"


GENDER_CODES = {Gender.male: 0, Gender.female: 1, Gender.other: 2}
WORK_INTERFERE_CODES = {WorkInterfere.dont_know: 0, WorkInterfere.never: 1, WorkInterfere.rarely: 2,
                        WorkInterfere.sometimes: 3, WorkInterfere.often: 4}
COMPANY_SIZE_VALUES = {CompanySize.s1_5: 3.0, CompanySize.s6_25: 15.5, CompanySize.s26_100: 63.0,
                       CompanySize.s100_500: 300.0, CompanySize.s500_1000: 750.0, CompanySize.s1000_plus: 1000.0}
YES_ONLY_CODES = {YesNoUnsure.yes: 1, YesNoUnsure.no: 0, YesNoUnsure.dont_know: 0}
CARE_OPTIONS_CODES = {YesNoUnsure.no: 0, YesNoUnsure.dont_know: 1, YesNoUnsure.yes: 2}
LEAVE_CODES = {Leave.dont_know: 0, Leave.very_difficult: 1, Leave.somewhat_difficult: 2,
               Leave.somewhat_easy: 3, Leave.very_easy: 4}
PHYS_HEALTH_CODES = {YesNoMaybe.no: 0, YesNoMaybe.maybe: 1, YesNoMaybe.yes: 2}

LEGACY_GENDER = {0: Gender.female, 1: Gender.male, 2: Gender.other}
LEGACY_WORK_INTERFERE = {0: WorkInterfere.never, 1: WorkInterfere.rarely, 2: WorkInterfere.sometimes,
                         3: WorkInterfere.often, 4: WorkInterfere.dont_know}
LEGACY_COMPANY_SIZE = dict(enumerate(CompanySize))
LEGACY_YES_NO_UNSURE = {0: YesNoUnsure.no, 1: YesNoUnsure.dont_know, 2: YesNoUnsure.yes}
LEGACY_LEAVE = {0: Leave.very_difficult, 1: Leave.somewhat_difficult, 2: Leave.dont_know,
                3: Leave.somewhat_easy, 4: Leave.very_easy}
LEGACY_PHYS_HEALTH = {0: YesNoMaybe.no, 1: YesNoMaybe.maybe, 2: YesNoMaybe.yes}


def encode_answers(answers) -> pd.DataFrame:
    row = {
        "Age": answers.age,
        "work_interfere_ordered": WORK_INTERFERE_CODES[answers.work_interfere],
        "us_resident": int(answers.us_resident),
        "benefits_num": YES_ONLY_CODES[answers.benefits],
        "wellness_program_num": YES_ONLY_CODES[answers.wellness_program],
        "seek_help_num": YES_ONLY_CODES[answers.seek_help],
        "anonymity_num": YES_ONLY_CODES[answers.anonymity],
        "leave_ordered": LEAVE_CODES[answers.leave],
        "no_employees_num": COMPANY_SIZE_VALUES[answers.company_size],
        "gender_numeric": GENDER_CODES[answers.gender],
        "family_history_num": int(answers.family_history),
        "care_options_numeric": CARE_OPTIONS_CODES[answers.care_options],
        "phys_health_consequence_num": PHYS_HEALTH_CODES[answers.phys_health_consequence],
        "self_employed_num": int(answers.self_employed),
    }
    return pd.DataFrame([row], columns=FEATURE_ORDER)


def legacy_to_answers(legacy) -> dict:
    return {
        "age": legacy.Age,
        "gender": LEGACY_GENDER[legacy.gender_numeric],
        "us_resident": bool(legacy.us_resident),
        "family_history": bool(legacy.family_history_num),
        "self_employed": bool(legacy.self_employed_num),
        "work_interfere": LEGACY_WORK_INTERFERE[legacy.work_interfere_ordered],
        "company_size": LEGACY_COMPANY_SIZE[int(legacy.no_employees_ordered)],
        "benefits": LEGACY_YES_NO_UNSURE[legacy.benefits_num],
        "wellness_program": LEGACY_YES_NO_UNSURE[legacy.wellness_program_num],
        "seek_help": LEGACY_YES_NO_UNSURE[legacy.seek_help_num],
        "anonymity": LEGACY_YES_NO_UNSURE[legacy.anonymity_num],
        "leave": LEGACY_LEAVE[legacy.leave_ordered],
        "care_options": LEGACY_YES_NO_UNSURE[legacy.care_options_numeric],
        "phys_health_consequence": LEGACY_PHYS_HEALTH[legacy.phys_health_consequence_num],
    }
