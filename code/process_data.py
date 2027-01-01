"""Data processing for a controlled study of LLM-based peer review.

Converts the expert reviews and the LLM outputs in data/raw/ into the paper-level
data files in data/, which are the input of analysis.py.
Usage: python code/process_data.py
"""
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
KEY = ["model", "dataset", "group", "paper_id"]
TEXT = dict(dtype=str, keep_default_na=False)

ICLR, F1000, SCIPOST = "ICLR 2025", "F1000 Research", "SciPost Physics"
DIMENSIONS = {
    ICLR: ["soundness", "presentation", "contribution", "confidence"],
    F1000: ["citation", "design", "reproducibility", "statistics", "availability", "support"],
    SCIPOST: ["validity", "significance", "originality", "clarity"],
}
ALL_DIMENSIONS = sum(DIMENSIONS.values(), [])
F1000_QUESTIONS = [
    "clearly and accurately presented", "study design appropriate", "sufficient details of methods",
    "statistical analysis and its interpretation", "source data underlying", "conclusions drawn adequately",
]
ANSWERS = {"no": 0, "partly": 1, "yes": 2}
RECOMMENDATIONS = {"not approved": 0, "approved with reservations": 5, "approved": 10}
SCIPOST_LEVELS = {"poor": 0, "low": 1, "ok": 2, "good": 3, "high": 4, "top": 5}


def read(pattern):
    """Read all raw files that match the pattern as text."""
    files = sorted(RAW.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No file matches data/raw/{pattern}")
    return pd.concat([pd.read_csv(f, **TEXT) for f in files], ignore_index=True)


def mean(values):
    """Mean of the valid values; missing if there is none."""
    values = [v for v in values if v is not None and not math.isnan(v)]
    return sum(values) / len(values) if values else np.nan


# Ratings ---------------------------------------------------------------------

def fields(text):
    """Return the "name": "value" pairs of a rating output in order."""
    return [(k.strip(), v.strip()) for k, v in re.findall(r'"([^"]+)"\s*:\s*"?([^",\n}]+)', text)]


def number(text):
    found = re.search(r"\d+(?:\.\d+)?", text or "")
    return float(found[0]) if found else np.nan


def parse_rating(dataset, text):
    """Return the converted overall score and the dimension ratings of one output."""
    pairs = fields(text)
    named = {k.lower(): v for k, v in pairs}
    if dataset == F1000:
        overall = named.get("overall score", "")
        label = re.sub(r"[^a-z ]", "", overall.lower()).strip()
        score = RECOMMENDATIONS.get(label, (number(overall) - 1) * 5)
        values = []
        for question in F1000_QUESTIONS:
            answer = next((v for k, v in pairs if question in k.lower()), "")
            values.append(ANSWERS.get(re.sub(r"[^a-z]", "", answer.lower()), np.nan))
        return score, values
    values = [number(named.get(k, "")) for k in DIMENSIONS[dataset]]
    if dataset == SCIPOST:
        values = [v - 1 for v in values]
        return sum(values), values
    return number(named.get("overall score", "")), values


def llm_ratings():
    raw = read("llm_ratings_*.csv.zip")
    parsed = [parse_rating(d, t) for d, t in zip(raw.dataset, raw.rating_output)]
    raw["llm_score"] = [p[0] for p in parsed]
    for name in ALL_DIMENSIONS:
        raw[name] = np.nan
    for dataset, names in DIMENSIONS.items():
        rows = np.flatnonzero(raw.dataset == dataset)
        raw.loc[rows, names] = np.array([parsed[i][1] for i in rows], dtype=float)
    return raw.groupby(KEY, sort=False)[["llm_score"] + ALL_DIMENSIONS].mean()


# Key points and matching -----------------------------------------------------

def count_points(text):
    """Number of key points in an extraction output; every point has one "summary" field."""
    return len(re.findall(r'"\s*summary\s*"\s*:', text))


def matched_points(text, limits=None, threshold=7):
    """Number of one-to-one matches with similarity >= threshold, highest similarity first.

    A match is written as "A<expert point>-B<LLM point>" with a "similarity" score. In a few
    outputs the model used another letter than B. Entries without a "similarity" field, such as
    those in which the field name is misspelled, are not counted. If limits is given as
    (number of expert points, number of LLM points), matches that refer to points beyond these
    numbers are ignored.
    """
    keys = list(re.finditer(r'"\s*A(\d+)\s*-\s*[A-Z](\d+)\s*"\s*:', text))
    pairs = {}
    for key, following in zip(keys, keys[1:] + [None]):
        entry = text[key.end():following.start() if following else len(text)]
        score = re.search(r'"similarity"\s*:\s*"?(\d+)', entry)
        if score and (limits is None or (int(key[1]) <= limits[0] and int(key[2]) <= limits[1])):
            pairs[int(key[1]), int(key[2])] = int(score[1])
    used_expert, used_llm = set(), set()
    for (a, b), similarity in sorted(pairs.items(), key=lambda item: -item[1]):
        if similarity >= threshold and a not in used_expert and b not in used_llm:
            used_expert.add(a)
            used_llm.add(b)
    return len(used_expert)


def alignment(k, a, b):
    """Alignment metrics for k matches between a expert points and b LLM points."""
    if a == 0 or b == 0:
        return dict(hit_rate=0.0, expert_coverage=np.nan if a == 0 else 0.0, overlap_coefficient=0.0,
                    jaccard=0.0, dice=0.0, cosine=0.0)
    return dict(hit_rate=k / b, expert_coverage=k / a, overlap_coefficient=k / min(a, b),
                jaccard=k / (a + b - k), dice=2 * k / (a + b), cosine=k / math.sqrt(a * b))


SECTIONS = ["significance, novelty", "potential reasons for acceptance",
            "potential reasons for rejection", "suggestions for improvement"]
ITEM = re.compile(
    r"(?i)^(\W*(key |major |main |primary )?(reason|point|issue|concern|weakness|item)\b"
    r"|\W*[a-z\d]{1,3}[.)\]:]|\W*[a-h]\s*[—–-]|[-•+*–—◦▪#])")


def count_items(review):
    """Numbers of strengths and weaknesses listed in a review.

    Each non-empty line under "Potential reasons for acceptance" or "Potential reasons for
    rejection" is one item. An introductory sentence directly below the second heading, such as
    "(Provide four key reasons ...)", is not an item.
    """
    section, items = -1, {1: [], 2: []}
    for line in review.splitlines():
        line = line.strip()
        if not line:
            continue
        if line[0] not in "-•+":
            title = re.sub(r"^[^A-Za-z]+", "", line).lower()
            found = [i for i, name in enumerate(SECTIONS) if i > section and title.startswith(name)]
            if found:
                section = found[0]
                continue
        if section in items and re.sub(r"[\d\s*\-•.:]", "", line):
            items[section].append(line)
    if items[2] and not ITEM.match(items[2][0]):
        items[2].pop(0)
    return len(items[1]), len(items[2])


def llm_reviews(experts):
    """Point counts, item counts and alignment metrics of each LLM review."""
    reviews = read("llm_reviews_*.csv.zip")
    counts = [count_items(t) for t in reviews.review_text]
    reviews["n_strengths"] = [c[0] for c in counts]
    reviews["n_weaknesses"] = [c[1] for c in counts]
    reviews = reviews.set_index(KEY)
    # Continuation lines and closing remarks that are not separate items
    excluded = read("excluded_lines.csv").groupby(KEY).size()
    reviews.loc[excluded.index, "n_weaknesses"] -= excluded
    points = read("llm_key_points_*.csv.zip")
    points["n_llm_points"] = [count_points(t) for t in points.key_points]
    points = points.set_index(KEY)
    n_llm = points.n_llm_points.to_dict()
    n_expert = {(r.dataset, r.paper_id, r.review_id): count_points(r.key_points) for r in experts.itertuples()}

    matches = read("key_point_matches_*.csv.zip")
    rows = []
    for r in matches.itertuples():
        a = n_expert[r.dataset, r.paper_id, r.review_id]
        b = n_llm[r.model, r.dataset, r.group, r.paper_id]
        # In this group, matches to key-point numbers that do not exist are disregarded (see README)
        limits = (a, b) if (r.model, r.group) == ("GPT-5-mini", "E5") else None
        rows.append(alignment(matched_points(r.match_output, limits), a, b) | {"n_expert_points": a})
    metrics = pd.concat([matches[KEY], pd.DataFrame(rows)], axis=1).groupby(KEY, sort=False).mean()
    return reviews[["n_strengths", "n_weaknesses"]].join(points.n_llm_points).join(metrics)


# Expert reviews --------------------------------------------------------------

def expert_ratings(experts):
    """Mean expert score and dimension ratings of each paper."""
    rows = []
    for r in experts.to_dict("records"):
        row = {"dataset": r["dataset"], "paper_id": r["paper_id"]}
        if r["dataset"] == ICLR:
            row["expert_score"] = float(r["rating"])
            row |= {k: float(r[k]) for k in DIMENSIONS[ICLR]}
        elif r["dataset"] == F1000:
            row["expert_score"] = RECOMMENDATIONS[r["recommendation"].lower()]
            for name, question in zip(DIMENSIONS[F1000], F1000_QUESTIONS):
                found = re.search(question + r"[^?]*\?\s*:?\s*([^\n]+)", r["structured_answers"])
                row[name] = ANSWERS.get(found[1].strip().lower(), np.nan) if found else np.nan
        else:
            row |= {k: SCIPOST_LEVELS.get(r[k], np.nan) for k in DIMENSIONS[SCIPOST]}
        rows.append(row)
    table = pd.DataFrame(rows).groupby(["dataset", "paper_id"], sort=False).mean()
    scipost = table.index.get_level_values(0) == SCIPOST
    table.loc[scipost, "expert_score"] = table.loc[scipost, DIMENSIONS[SCIPOST]].sum(axis=1, skipna=False)
    return table


# Output ----------------------------------------------------------------------

METRICS = ["hit_rate", "expert_coverage", "overlap_coefficient", "jaccard", "dice", "cosine"]


def save(table, name, columns, decimals):
    """Write the selected columns to data/, sorted by the identifying columns."""
    table = table[columns].reset_index()
    if "group" in table:
        table["order"] = table["group"].map(lambda g: ("WABCDE".index(g[0]), g))
        table = table.sort_values(["model", "dataset", "order", "paper_id"]).drop(columns="order")
    else:
        table = table.sort_values(["dataset", "paper_id"])
    table.round(decimals).to_csv(DATA / name, index=False)
    print(f"data/{name}: {len(table):,} rows")


def main():
    experts = read("expert_reviews.csv.zip")
    expert_table = expert_ratings(experts)
    llm_table = llm_ratings().join(llm_reviews(experts))

    papers = pd.read_csv(DATA / "papers.csv", dtype={"paper_id": str})
    scores = expert_table["expert_score"].round(12)
    papers["expert_score"] = [scores[key] for key in zip(papers["dataset"], papers["paper_id"])]
    papers.to_csv(DATA / "papers.csv", index=False)
    print(f"data/papers.csv: {len(papers):,} rows")

    save(expert_table, "expert_dimension_ratings.csv", ALL_DIMENSIONS, 6)
    save(llm_table, "llm_reviews.csv", ["llm_score"] + METRICS + ["n_strengths", "n_weaknesses"], 12)
    save(llm_table, "llm_review_details.csv", ["n_llm_points", "n_expert_points"] + ALL_DIMENSIONS, 6)


if __name__ == "__main__":
    main()
