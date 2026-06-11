from __future__ import annotations

import re

_WHITESPACE = re.compile(r"\s+")

_EXPANSIONS = {
    "HLA": "Human Leukocyte Antigen HLA",
    "MUD": "Matched Unrelated Donor MUD",
    "MMUD": "Mismatched Unrelated Donor MMUD",
    "CIBMTR": "Center for International Blood and Marrow Transplant Research CIBMTR",
    "GVHD": "Graft versus Host Disease GVHD",
    "HSCT": "Hematopoietic Stem Cell Transplantation HSCT",
    "PBSC": "Peripheral Blood Stem Cell PBSC",
    "IDM": "Infectious Disease Markers IDM",
    "CMV": "Cytomegalovirus CMV",
}


def preprocess_query(question: str) -> str:
    query = _WHITESPACE.sub(" ", question).strip()
    additions = []
    upper = query.upper()
    for acronym, expansion in _EXPANSIONS.items():
        if acronym in upper:
            additions.append(expansion)
    if additions:
        query = query + " " + " ".join(additions)
    return query
