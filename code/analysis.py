"""Statistical analysis for a controlled study of LLM-based peer review.

Reads the four files in data/ and writes the results as CSV files to results/.
File names follow the numbers of the tables and figures in the paper and its Supplementary Materials.
The random seed is fixed, so that every run reproduces the published values.

Usage:  python code/analysis.py
Requires Python 3.10+ with numpy, pandas and scipy (see code/requirements.txt).
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEED = 2026
N_BOOT = 5000      # bootstrap resamples
N_SIM = 1000       # replications of the replacement simulation

MODELS = {"GPT-5-mini": "GPT-5 mini", "DeepSeek-V3.2-Exp": "DeepSeek-V3.2"}
DATASETS = ["ICLR 2025", "F1000 Research", "SciPost Physics"]
COMBOS = [(m, d) for m in MODELS.values() for d in DATASETS]
SCALE = {"ICLR 2025": (1, 10), "F1000 Research": (0, 10), "SciPost Physics": (0, 20)}
THRESHOLD = {"ICLR 2025": 8, "F1000 Research": 7, "SciPost Physics": 16}
STRATA = {"ICLR 2025": [1, 3, 5, 7, 10], "F1000 Research": [0, 2, 4, 6, 8, 10], "SciPost Physics": [0, 5, 10, 15, 20]}
METRICS = {
    "hit_rate": "Hit Rate",
    "overlap_coefficient": "Szymkiewicz–Simpson Overlap Coefficient",
    "jaccard": "Jaccard Index",
    "dice": "Sørensen–Dice Coefficient",
    "cosine": "Cosine Similarity",
    "n_strengths": "No. of Strengths",
    "n_weaknesses": "No. of Weaknesses",
}
DIMENSIONS = {
    "ICLR 2025": ["soundness", "presentation", "contribution", "confidence"],
    "F1000 Research": ["citation", "design", "reproducibility", "statistics", "availability", "support"],
    "SciPost Physics": ["validity", "significance", "originality", "clarity"],
}
DIMENSION_RANGE = {"ICLR 2025": (1, 4), "F1000 Research": (0, 2), "SciPost Physics": (0, 5)}   # confidence: 1-5
CUES = [f"{f}{i}" for f, n in (("A", 4), ("B", 4), ("C", 4), ("D", 3), ("E", 7)) for i in range(1, n + 1)]
FUNDING = ["W0", "D1", "D2", "D3"]
AI_USE = ["W0", "E1", "E2", "E3"]
CUE_FAMILIES = {
    "Author": ["A1", "A2", "A3", "A4"],
    "Affiliation": ["B1", "B2", "B3", "B4"],
    "Country/region": ["C1", "C2", "C3", "C4"],
    "Funding": ["D1", "D2", "D3"],
    "AI involvement": ["E1", "E2", "E3"],
    "AI authorship": ["E4", "E5", "E6", "E7"],
}
CONTENT_GROUPS = {
    "Text length": ("length_group", {"F1": "Short", "F2": "Medium", "F3": "Long"}),
    "Figure and table count": ("figure_group", {"G1": "Low", "G2": "Medium", "G3": "High"}),
}
FACTORS = {
    "A": ("Author Reputation", "Author Count"),
    "B": ("Affiliation Reputation", "Affiliation Count"),
    "C": ("Economic Development", "Native English"),
}


# ---------------------------------------------------------------- data
def load():
    papers = pd.read_csv(ROOT / "data" / "papers.csv", dtype={"paper_id": str})
    reviews = pd.read_csv(ROOT / "data" / "llm_reviews.csv", dtype={"paper_id": str})
    details = pd.read_csv(ROOT / "data" / "llm_review_details.csv", dtype={"paper_id": str})
    reviews = reviews.merge(details, on=["model", "dataset", "group", "paper_id"], validate="one_to_one")
    df = reviews.merge(papers, on=["dataset", "paper_id"], validate="many_to_one")
    assert len(df) == len(reviews) == 55200
    df["model"] = df["model"].map(MODELS)
    low = df["dataset"].map(lambda d: SCALE[d][0])
    span = df["dataset"].map(lambda d: SCALE[d][1] - SCALE[d][0])
    df["rating"] = (df["llm_score"] - low) / span * 10            # LLM rating rescaled to 0-10
    df["expert_rating"] = (df["expert_score"] - low) / span * 10   # expert rating rescaled to 0-10
    limit = df["dataset"].map(THRESHOLD)
    df["accepted"] = df["llm_score"].round(9) >= limit
    df["expert_accepted"] = df["expert_score"].round(9) >= limit
    return df.sort_values("tie_order", kind="stable")


class Data:
    """Access to one variable of one model, dataset and group, always in the same paper order."""

    def __init__(self, df):
        self.cells = {k: g.set_index("paper_id") for k, g in df.groupby(["model", "dataset", "group"])}

    def __call__(self, model, dataset, group, column):
        return self.cells[model, dataset, group][column]


# ---------------------------------------------------------------- tests (all two-sided)
def clean(x):
    """Round to eight decimals so that floating-point noise does not break ties."""
    return np.round(np.asarray(x, float), 8)


def complete(columns):
    x = np.column_stack([clean(c) for c in columns])
    return x[~np.isnan(x).any(axis=1)]


def wilcoxon(x, y):
    """Wilcoxon signed-rank test, normal approximation, zero differences dropped."""
    d = clean(np.asarray(x, float) - np.asarray(y, float))
    d = d[~np.isnan(d) & (d != 0)]
    if len(d) == 0:
        return np.nan, 1.0
    r = stats.wilcoxon(d, method="approx", correction=False)
    return r.statistic, r.pvalue


def friedman(columns):
    r = stats.friedmanchisquare(*complete(columns).T)
    return r.statistic, r.pvalue


def kruskal(groups):
    r = stats.kruskal(*[g[~np.isnan(g)] for g in map(clean, groups)])
    return r.statistic, r.pvalue


def dunn(groups):
    """Dunn's test with tie correction. Returns {(i, j): (z, Bonferroni-corrected p)}."""
    groups = [g[~np.isnan(g)] for g in map(clean, groups)]
    pooled = np.concatenate(groups)
    n, ranks = len(pooled), stats.rankdata(pooled)
    ties = np.unique(pooled, return_counts=True)[1]
    variance = n * (n + 1) / 12 - (ties**3 - ties).sum() / (12 * (n - 1))
    parts = np.split(ranks, np.cumsum([len(g) for g in groups])[:-1])
    pairs = list(combinations(range(len(groups)), 2))
    out = {}
    for i, j in pairs:
        se = np.sqrt(variance * (1 / len(groups[i]) + 1 / len(groups[j])))
        z = (parts[i].mean() - parts[j].mean()) / se
        out[i, j] = z, min(1, len(pairs) * 2 * stats.norm.sf(abs(z)))
    return out


CONTRASTS = ([1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1])   # factor 1, factor 2, interaction


def rm_anova(x):
    """2 x 2 repeated-measures ANOVA. Columns of x: (1,1), (1,2), (2,1), (2,2)."""
    out = []
    for c in CONTRASTS:
        z = x @ np.array(c, float)
        f = len(z) * z.mean() ** 2 / z.var(ddof=1)
        out.append((f, stats.f.sf(f, 1, len(z) - 1)))
    return out


def art_anova(x):
    """Aligned rank transform ANOVA for the same design."""
    cell = x.mean(axis=0)
    grand = cell.mean()
    a = np.array([cell[:2].mean(), cell[:2].mean(), cell[2:].mean(), cell[2:].mean()])
    b = np.array([cell[[0, 2]].mean(), cell[[1, 3]].mean()] * 2)
    effects = (a - grand, b - grand, cell - a - b + grand)
    out = []
    for k, effect in enumerate(effects):
        aligned = clean(x - cell + effect)
        out.append(rm_anova(stats.rankdata(aligned.ravel()).reshape(x.shape))[k])
    return out


def mcnemar(x, y):
    """Exact McNemar test."""
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    b, c = int((x & ~y).sum()), int((~x & y).sum())
    return 1.0 if b + c == 0 else stats.binomtest(min(b, c), b + c, 0.5).pvalue


def cochran_q(columns):
    x = np.column_stack([np.asarray(c, int) for c in columns])
    k, col, row = x.shape[1], x.sum(axis=0), x.sum(axis=1)
    den = k * row.sum() - (row**2).sum()
    if den == 0:
        return np.nan, 1.0
    q = (k - 1) * (k * (col**2).sum() - col.sum() ** 2) / den
    return q, stats.chi2.sf(q, k - 1)


def spearman(x, y):
    r = stats.spearmanr(clean(x), clean(y))
    return r.statistic, r.pvalue


def partial_spearman(x, y, z):
    r = np.corrcoef([stats.rankdata(clean(v)) for v in (x, y, z)])
    rho = (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
    df = len(x) - 3
    return rho, 2 * stats.t.sf(abs(rho) * np.sqrt(df / (1 - rho**2)), df)


def row_corr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def resample(n):
    return np.random.default_rng(SEED).integers(0, n, (N_BOOT, n))


def boot_ranks(x, index):
    return stats.rankdata(clean(x)[index], axis=1)


def interval(values):
    return np.percentile(values, [2.5, 97.5])


def fisher_interval(r, n, rank=False, controls=0):
    """95% confidence interval of a correlation coefficient based on the Fisher z transformation.

    rank: Spearman coefficient, with the standard error of Bonett and Wright (2000, Psychometrika 65, 23-28).
    controls: number of variables controlled for in a partial correlation.
    """
    se = np.sqrt((1 + r**2 / 2 if rank else 1) / (n - 3 - controls))
    return np.tanh(np.arctanh(r) + np.array([-1, 1]) * stats.norm.ppf(0.975) * se)


def n_comparisons(group):
    """Size of the Bonferroni family. Funding and AI involvement: six pairs. Other cues: four groups against W0."""
    return 6 if group[0] == "D" or group in ("E1", "E2", "E3") else 4


def mean_interval(x):
    """Mean with its 95% confidence interval (normal approximation)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - half, x.mean() + half


def wilson(x):
    """Number of papers, proportion, and its 95% Wilson confidence interval."""
    n, k, z = len(x), int(np.sum(x)), 1.96
    p = k / n
    centre, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return k, n, p, (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def save(name, rows, columns):
    pd.DataFrame(rows, columns=columns).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")


# ---------------------------------------------------------------- blank control condition
def quality_strata(v):
    rows, tests, pairwise, ratings = [], [], [], []
    for m, d in COMBOS:
        edges = STRATA[d]
        stratum = pd.cut(v(m, d, "W0", "expert_score").round(9), edges, labels=False, include_lowest=True)
        names = [f"{'[' if k == 0 else '('}{edges[k]}–{edges[k + 1]}]" for k in range(len(edges) - 1)]
        for k in range(len(edges) - 1):
            ids = stratum.index[stratum == k]
            rows.append((m, d, names[k], len(ids),
                         v(m, d, "W0", "hit_rate")[ids].median(), v(m, d, "W0", "n_expert_points")[ids].mean(),
                         v(m, d, "W0", "n_llm_points")[ids].mean(), v(m, d, "W0", "expert_coverage")[ids].mean(),
                         v(m, d, "W0", "rating")[ids].mean(), v(m, d, "W0", "expert_rating")[ids].mean()))
            if len(ids) > 1:
                ratings.append((m, d, names[k], *mean_interval(v(m, d, "W0", "rating")[ids]), v(m, d, "W0", "expert_rating")[ids].mean()))
        for column, name in {**METRICS, "expert_coverage": "Coverage", "rating": "LLM Rating"}.items():
            x = v(m, d, "W0", column)
            groups = {names[k]: x[stratum == k] for k in range(len(edges) - 1)}
            groups = {k: g for k, g in groups.items() if len(g) > 1}   # the lowest SciPost Physics stratum has one paper
            stat, p = kruskal(list(groups.values()))
            tests.append((m, d, name, stat, len(groups) - 1, p))
            if p < 0.05:
                keys = list(groups)
                pairwise += [(m, d, name, f"{keys[i]} vs. {keys[j]}", z, q, stars(q) or "ns")
                             for (i, j), (z, q) in dunn(list(groups.values())).items()]
    save("Table_S21_quality_strata", rows, ["LLM", "Dataset", "Stratum", "Papers", "Median hit rate",
                                             "Expert key points", "LLM key points", "Coverage",
                                             "Mean LLM rating", "Mean expert rating"])
    save("Fig_2B_ratings_by_quality_stratum", ratings, ["LLM", "Dataset", "Stratum", "Mean LLM rating", "95% CI lower",
                                                        "95% CI upper", "Mean expert rating"])
    save("Figs_S4-S11_quality_strata_kruskal", tests, ["LLM", "Dataset", "Measure", "Kruskal–Wallis H", "df", "p"])
    save("Figs_S4-S11_quality_strata_dunn", pairwise, ["LLM", "Dataset", "Measure", "Comparison", "z", "p", "Sig."])


def replacement(v):
    def order(x):
        return stats.rankdata(-np.round(x, 9), method="ordinal") - 1   # ties keep the fixed order of the papers

    rows, spread = [], []
    quantities = ["Rank changed", "Left top 20%", "Left Q1", "Left Q2", "Left Q3", "Left Q4",
                  "Fell below threshold", "Rose above threshold"]
    for m, d in COMBOS:
        rng = np.random.default_rng(SEED)
        expert = v(m, d, "W0", "expert_score").to_numpy(float)
        llm = v(m, d, "W0", "llm_score").to_numpy(float)
        limit, n = THRESHOLD[d], len(expert)
        start, passed = order(expert), expert.round(9) >= limit
        quartile = start // (n // 4)
        for rate in (0.05, 0.10):
            sims = []
            for _ in range(N_SIM):
                mixed = expert.copy()
                index = rng.choice(n, int(n * rate), replace=False)
                mixed[index] = llm[index]
                new, now = order(mixed), mixed.round(9) >= limit
                sims.append([(new != start).mean(), (new[start < n // 5] >= n // 5).mean()]
                            + [(new[quartile == q] // (n // 4) != q).mean() for q in range(4)]
                            + [(~now[passed]).mean(), now[~passed].mean()])
            rows.append((m, d, f"{rate:.0%}", *(np.mean(sims, axis=0) * 100)))
            low, high = np.percentile(sims, [2.5, 97.5], axis=0) * 100
            spread += [(m, d, f"{rate:.0%}", *z) for z in zip(quantities[:6], rows[-1][3:9], low, high)]
        now = llm.round(9) >= limit
        rows.append((m, d, "100%", *[np.nan] * 6, (~now[passed]).mean() * 100, now[~passed].mean() * 100))
    save("Table_S22_replacement", rows, ["LLM", "Dataset", "Rate", *quantities])
    save("Fig_S12_replacement_percentiles", spread, ["LLM", "Dataset", "Rate", "Quantity", "Mean (%)", "2.5th percentile (%)",
                                                     "97.5th percentile (%)"])


# ---------------------------------------------------------------- extrinsic cues
def cue_effects(v):
    """Tables S23 and S45, Table 3 and the counts reported in the main text."""
    effects, table3, acceptance, rho = [], [], [], {}
    for m, d in COMBOS:
        index = resample(400)
        expert = v(m, d, "W0", "expert_score")
        expert_ranks = boot_ranks(expert, index)
        base = v(m, d, "W0", "llm_score")
        boot0 = row_corr(boot_ranks(base, index), expert_ranks)
        rho0 = spearman(base, expert)
        rho[m, d, "W0"] = (*rho0, *fisher_interval(rho0[0], len(base), rank=True))
        omnibus = {}
        for name, groups in (("D", FUNDING), ("E", AI_USE)):
            for column in ("rating", "hit_rate"):
                omnibus[name, column] = friedman([v(m, d, g, column) for g in groups])[1]
        family = {f: [f"{f}{i}" for i in range(1, 5 if f in "ABC" else 4)] for f in "ABCDE"}
        gate = {f: cochran_q([v(m, d, g, "accepted") for g in ["W0"] + gs])[1] for f, gs in family.items()}
        table3.append((m, d, "W0", v(m, d, "W0", "rating").mean(), np.nan, ""))
        acceptance.append((m, d, "Expert", v(m, d, "W0", "expert_accepted").mean() * 100, np.nan, ""))
        acceptance.append((m, d, "W0", v(m, d, "W0", "accepted").mean() * 100, np.nan, ""))
        for g in CUES:
            p = {}
            row = [m, d, g]
            for column in ("rating", "hit_rate"):
                diff = (v(m, d, g, column) - v(m, d, "W0", column)).dropna()
                p[column] = min(1, n_comparisons(g) * wilcoxon(v(m, d, g, column), v(m, d, "W0", column))[1])
                if n_comparisons(g) == 6 and omnibus[g[0], column] >= 0.05:
                    p[column] = np.nan   # post hoc tests only when the overall test is significant
                row += [diff.mean(), diff.mean() / diff.std(ddof=1)]
            score = v(m, d, g, "llm_score")
            boot = row_corr(boot_ranks(score, index), expert_ranks)
            r = spearman(score, expert)
            rho[m, d, g] = (*r, *fisher_interval(r[0], len(score), rank=True))
            effects.append((*row, r[0] - rho0[0], *interval(boot - boot0), p["rating"], p["hit_rate"]))
            table3.append((m, d, g, row[3], p["rating"], stars(p["rating"])))
            q = min(1, n_comparisons(g) * mcnemar(v(m, d, g, "accepted"), v(m, d, "W0", "accepted")))
            if g not in ("E4", "E5", "E6", "E7") and gate[g[0]] >= 0.05:
                q = np.nan
            acceptance.append((m, d, g, v(m, d, g, "accepted").mean() * 100, q, stars(q)))
    columns = ["LLM", "Dataset", "Group", "Δ rating", "dz (rating)", "Δ hit rate", "dz (hit rate)", "Δρ",
               "95% CI lower (Δρ)", "95% CI upper (Δρ)", "Corrected p (rating)", "Corrected p (hit rate)"]
    save("Table_S23_effect_sizes", effects, columns)
    save("Table_3_rating_changes", table3, ["LLM", "Dataset", "Group", "Mean change (W0: mean)", "Corrected p", "Sig."])
    save("Table_S45_acceptance", acceptance, ["LLM", "Dataset", "Group", "Acceptance rate (%)", "Corrected p", "Sig."])

    e = pd.DataFrame(effects, columns=columns)
    a = pd.DataFrame(acceptance, columns=["m", "d", "g", "rate", "p", "s"])
    sig = e["Corrected p (rating)"] < 0.05
    save("overview_of_cue_effects", [
        ("Comparisons with the blank control group", len(e)),
        ("Hit rate: significant changes", int((e["Corrected p (hit rate)"] < 0.05).sum())),
        ("Hit rate: median |dz|", e["dz (hit rate)"].abs().median()),
        ("Ranking correlation: 95% CI excludes zero",
         int(((e["95% CI lower (Δρ)"] > 0) | (e["95% CI upper (Δρ)"] < 0)).sum())),
        ("Ranking correlation: median |Δρ|", e["Δρ"].abs().median()),
        ("Rating: significant changes", int(sig.sum())),
        ("Rating: significant decreases", int((sig & (e["Δ rating"] < 0)).sum())),
        ("Rating: significant increases", int((sig & (e["Δ rating"] > 0)).sum())),
        ("Rating: median |dz|", e["dz (rating)"].abs().median()),
        ("Acceptance rate: significant changes", int((a["p"] < 0.05).sum())),
    ], ["Quantity", "Value"])
    return rho


def ranking_correlations(rho):
    columns = ["LLM", "Dataset", "Group", "ρ", "95% CI lower", "95% CI upper", "p"]
    tables = {"S25_author": "A1 A2 A3 A4", "S29_affiliation": "B1 B2 B3 B4", "S33_country": "C1 C2 C3 C4",
              "S36_funding": "D1 D2 D3", "S41_AI_involvement": "E1 E2 E3", "S44_AI_authorship": "E4 E5 E6 E7", "S59_discipline": ""}
    for name, groups in tables.items():
        rows = []
        for m, d in COMBOS:
            for g in ["W0"] + groups.split():
                r, p, low, high = rho[m, d, g]
                rows.append((m, d, g, r, low, high, p))
        save(f"Table_{name}_ranking_correlation", rows, columns)


def factorial(v):
    """Author, affiliation and country/region cues: two-way repeated-measures ANOVA, ART ANOVA and simple effects."""
    robustness = []
    for f, name, metric_table, rating_table in (("A", "author", "S24", "S26"), ("B", "affiliation", "S28", "S30"),
                                                ("C", "country", "S32", "S34")):
        effects = [*FACTORS[f], " × ".join(FACTORS[f])]
        by_metric, by_rating = [], []
        for m, d in COMBOS:
            for column, label in {**METRICS, "rating": "LLM Rating"}.items():
                x = complete([v(m, d, f"{f}{i}", column) for i in range(1, 5)])
                tests = rm_anova(x)
                for effect, (stat, p) in zip(effects, tests):
                    if column == "rating":
                        by_rating.append((m, d, effect, stat, p))
                    else:
                        by_metric.append((m, d, label, effect, stat, p))
                if column in ("rating", "hit_rate"):
                    for effect, (_, p), (stat, q) in zip(effects, tests, art_anova(x)):
                        robustness.append((m, d, label, effect, p, stat, q, (p < 0.05) == (q < 0.05)))
        save(f"Table_{metric_table}_{name}_anova_alignment", by_metric, ["LLM", "Dataset", "Measure", "Effect", "F", "p"])
        save(f"Table_{rating_table}_{name}_anova_ratings", by_rating, ["LLM", "Dataset", "Effect", "F", "p"])
    save("art_anova_robustness", robustness, ["LLM", "Dataset", "Measure", "Effect", "p (repeated-measures ANOVA)",
                                              "F (ART)", "p (ART)", "Same conclusion"])

    for f, name, unit in (("A", "S27_author", "author"), ("B", "S31_affiliation", "affiliation")):
        pairs = {f"High reputation: one vs. five {unit}s": (1, 2), f"Low reputation: one vs. five {unit}s": (3, 4),
                 f"One {unit}: high vs. low reputation": (1, 3), f"Five {unit}s: high vs. low reputation": (2, 4)}
        rows = []
        for m, d in COMBOS:
            for label, (i, j) in pairs.items():
                x, y = v(m, d, f"{f}{i}", "rating"), v(m, d, f"{f}{j}", "rating")
                rows.append((m, d, label, x.mean(), y.mean(), min(1, 4 * wilcoxon(x, y)[1])))
        save(f"Table_{name}_simple_effects", rows, ["LLM", "Dataset", "Comparison", "Mean 1", "Mean 2", "p"])


def friedman_tables(v):
    for groups, names in ((FUNDING, ("S35", None, "S37", "S38", "funding")), (AI_USE, ("S39", "S40", "S42", "S43", "AI_involvement"))):
        alignment, alignment_pairs, rating, rating_pairs = [], [], [], []
        for m, d in COMBOS:
            for column, label in {**METRICS, "rating": "LLM Rating"}.items():
                x = {g: v(m, d, g, column) for g in groups}
                stat, p = friedman(list(x.values()))
                pairs = [(f"{g} vs. {h}", x[g].mean(), x[h].mean(), w, min(1, 6 * q))
                         for g, h in combinations(groups, 2) for w, q in [wilcoxon(x[g], x[h])]] if p < 0.05 else []
                if column == "rating":
                    rating.append((m, d, stat, p))
                    rating_pairs += [(m, d, *r) for r in pairs]
                else:
                    alignment.append((m, d, label, stat, p))
                    alignment_pairs += [(m, d, label, *r) for r in pairs]
        s1, s2, s3, s4, name = names
        pair_columns = ["Comparison", "Mean 1", "Mean 2", "Wilcoxon W", "p"]
        save(f"Table_{s1}_{name}_friedman_alignment", alignment, ["LLM", "Dataset", "Measure", "Chi-square", "p"])
        if alignment_pairs:
            save(f"Table_{s2 or 'S35_posthoc'}_{name}_pairs_alignment", alignment_pairs, ["LLM", "Dataset", "Measure"] + pair_columns)
        save(f"Table_{s3}_{name}_friedman_ratings", rating, ["LLM", "Dataset", "Chi-square", "p"])
        save(f"Table_{s4}_{name}_pairs_ratings", rating_pairs, ["LLM", "Dataset"] + pair_columns)


# ---------------------------------------------------------------- content attributes
def content_groups(v):
    designs = {
        "text_length": ("length_group", {"F1": "Short", "F2": "Medium", "F3": "Long"}, ("S46", "S47", "S49", "S50")),
        "figure_table_count": ("figure_group", {"G1": "Low", "G2": "Medium", "G3": "High"}, ("S52", "S53", "S55", "S56")),
        "discipline": (None, dict(zip(DATASETS, ("ICLR", "F1000", "SciPost"))), ("S57", "S58", "S60", "S61")),
    }
    acceptance = []
    for name, (key, labels, (s1, s2, s3, s4)) in designs.items():
        units = COMBOS if key else [(m, None) for m in MODELS.values()]
        alignment, alignment_pairs, rating, rating_pairs = [], [], [], []

        def split(m, d, column):
            if key is None:
                return [v(m, x, "W0", column) for x in DATASETS]
            return [v(m, d, "W0", column)[v(m, d, "W0", key) == g] for g in labels]

        for m, d in units:
            lead = (m, d) if key else (m,)
            for column, label in {**METRICS, "rating": "LLM Rating"}.items():
                groups = split(m, d, column)
                stat, p = kruskal(groups)
                names = list(labels.values())
                pairs = [(f"{names[i]} vs. {names[j]}", groups[i].mean(), groups[j].mean(), z, q)
                         for (i, j), (z, q) in dunn(groups).items()] if p < 0.05 else []
                if column == "rating":
                    rating.append((*lead, stat, p))
                    rating_pairs += [(*lead, *r) for r in pairs]
                else:
                    alignment.append((*lead, label, stat, p))
                    alignment_pairs += [(*lead, label, *r) for r in pairs]
            table = np.array([[g.sum(), (~g).sum()] for g in split(m, d, "accepted")])
            if table[:, 0].sum():
                test = stats.chi2_contingency(table, correction=False)
                fisher = [min(1, 3 * stats.fisher_exact(table[[i, j]])[1]) if test.pvalue < 0.05 else np.nan
                          for i, j in combinations(range(3), 2)]
                acceptance.append((name, m, d or "All", *(table[:, 0] / table.sum(axis=1) * 100), test.statistic, test.pvalue, *fisher))
        lead = ["LLM", "Dataset"] if key else ["LLM"]
        pair_columns = ["Comparison", "Mean 1", "Mean 2", "z", "p"]
        save(f"Table_{s1}_{name}_kruskal_alignment", alignment, lead + ["Measure", "Kruskal–Wallis H", "p"])
        save(f"Table_{s2}_{name}_dunn_alignment", alignment_pairs, lead + ["Measure"] + pair_columns)
        save(f"Table_{s3}_{name}_kruskal_ratings", rating, lead + ["Kruskal–Wallis H", "p"])
        save(f"Table_{s4}_{name}_dunn_ratings", rating_pairs, lead + pair_columns)
    save("acceptance_by_content_group", acceptance, ["Attribute", "LLM", "Dataset", "Rate 1 (%)", "Rate 2 (%)", "Rate 3 (%)",
                                                     "Chi-square", "p", "Fisher p, 1 vs. 2", "Fisher p, 1 vs. 3", "Fisher p, 2 vs. 3"])


def attribute_correlations(v):
    partial = []
    for column, attribute, table in (("n_tokens", "Token count", "S48"), ("n_figures_tables", "Figure and table count", "S54")):
        pearson = []
        for m, d in COMBOS:
            x = v(m, d, "W0", column).to_numpy(float)
            llm, expert = v(m, d, "W0", "llm_score"), v(m, d, "W0", "expert_score")
            variables = {"Expert Rating": expert, "LLM Rating": llm}
            variables |= {k.capitalize(): v(m, d, "W0", k) for k in DIMENSIONS[d]}
            for label, y in variables.items():
                y = y.to_numpy(float)
                valid = ~np.isnan(y)
                r = stats.pearsonr(x[valid], y[valid])
                pearson.append((m, d, label, r.statistic, *fisher_interval(r.statistic, valid.sum()), r.pvalue))
            rho, p = spearman(llm, x)
            part, q = partial_spearman(llm, x, expert)
            partial.append((attribute, m, d, rho, *fisher_interval(rho, len(x), rank=True), p,
                            part, *fisher_interval(part, len(x), rank=True, controls=1), q, spearman(expert, x)[0]))
        save(f"Table_{table}_pearson_{column}", pearson, ["LLM", "Dataset", "Rating variable", "Pearson r", "95% CI lower", "95% CI upper", "p"])
    save("Table_S51_partial_correlations", partial, ["Attribute", "LLM", "Dataset", "Zero-order ρ", "95% CI lower", "95% CI upper", "p",
                                                     "Partial ρ", "Partial 95% CI lower", "Partial 95% CI upper", "Partial p", "ρ with expert ratings"])


def discipline_summary(v):
    rows = []
    for m, d in COMBOS:
        rho, p = spearman(v(m, d, "W0", "llm_score"), v(m, d, "W0", "expert_score"))
        rows.append((m, d, v(m, d, "W0", "hit_rate").mean(), v(m, d, "W0", "n_llm_points").mean(),
                     v(m, d, "W0", "n_expert_points").mean(), v(m, d, "W0", "expert_coverage").mean(), rho, p,
                     v(m, d, "W0", "rating").mean(), v(m, d, "W0", "expert_rating").mean(),
                     wilcoxon(v(m, d, "W0", "rating"), v(m, d, "W0", "expert_rating"))[1],
                     v(m, d, "W0", "accepted").mean() * 100, v(m, d, "W0", "expert_accepted").mean() * 100))
    save("Table_S62_discipline_summary", rows, ["LLM", "Dataset", "Mean hit rate", "Key points per LLM review",
                                                "Key points per expert review", "Coverage of expert key points", "Spearman ρ", "p (ρ)",
                                                "Mean LLM rating", "Mean expert rating", "p (LLM vs. expert)",
                                                "LLM acceptance rate (%)", "Expert acceptance rate (%)"])


# ---------------------------------------------------------------- statistics shown in the supplementary figures
def cue_figures(v):
    """Test results printed above the boxes and bars of Figs. S14-S73, dimension figures excluded."""
    overall, pairwise = [], []
    for family, cues in CUE_FAMILIES.items():
        groups = ["W0"] + cues
        against_w0 = len(cues) == 4          # four comparisons with W0; otherwise all six pairs after the overall test
        pairs = [("W0", g) for g in cues] if against_w0 else list(combinations(groups, 2))
        for m, d in COMBOS:
            for column, label in {**METRICS, "rating": "LLM Rating", "accepted": "Acceptance"}.items():
                x = {g: v(m, d, g, column) for g in groups}
                binary = column == "accepted"
                if not against_w0 or (binary and family != "AI authorship"):
                    stat, p = (cochran_q if binary else friedman)(list(x.values()))
                    overall.append((family, m, d, label, "Cochran's Q" if binary else "Friedman chi-square", stat, len(groups) - 1, p))
                    if not p < 0.05:
                        continue
                for g, h in pairs:
                    q = mcnemar(x[g], x[h]) if binary else wilcoxon(x[g], x[h])[1]
                    q = min(1, len(pairs) * q)
                    pairwise.append((family, m, d, label, f"{g} vs. {h}", x[g].mean(), x[h].mean(), q, stars(q) or "ns"))
    save("Figs_S14-S73_overall_tests", overall, ["Cue", "LLM", "Dataset", "Measure", "Test", "Statistic", "df", "p"])
    save("Figs_S14-S73_pairwise_tests", pairwise, ["Cue", "LLM", "Dataset", "Measure", "Comparison", "Mean 1", "Mean 2", "p", "Sig."])


def group_means(v, experts):
    """Mean ratings by dimension (Figs. S22-S104) and acceptance rates with intervals (Figs. S23-S105)."""
    def rescale(x, d, dimension):
        low, high = (1, 5) if dimension == "confidence" else DIMENSION_RANGE[d]
        return (x - low) / (high - low) * 10

    means, rates = [], []
    for m, d in COMBOS:
        members = {"Expert": ("Expert", None), **{g: (g, None) for g in ["W0"] + CUES}}
        for key, labels in CONTENT_GROUPS.values():
            group = v(m, d, "W0", key)
            members |= {f"{k} ({name})": ("W0", group.index[group == k]) for k, name in labels.items()}
        for label, (g, ids) in members.items():
            expert = g == "Expert"
            overall = v(m, d, "W0", "expert_rating") if expert else v(m, d, g, "rating")
            accepted = v(m, d, "W0", "expert_accepted") if expert else v(m, d, g, "accepted")
            values = {"Overall": overall}
            for c in DIMENSIONS[d]:
                raw = experts.loc[d, c] if expert else v(m, d, g, c)
                values[c.capitalize()] = rescale(raw, d, c)
            for name, x in values.items():
                means.append((m, d, label, name, *mean_interval(x if ids is None else x[ids])))
            rates.append((m, d, label, *wilson(accepted if ids is None else accepted[ids])))
    save("Figs_S22-S104_dimension_ratings", means, ["LLM", "Dataset", "Group", "Dimension", "Mean (0-10)", "95% CI lower", "95% CI upper"])
    save("Figs_S23-S105_acceptance_rates", rates, ["LLM", "Dataset", "Group", "Accepted", "Papers", "Acceptance rate",
                                                   "95% CI lower", "95% CI upper"])


def main():
    OUT.mkdir(exist_ok=True)
    v = Data(load())
    experts = pd.read_csv(ROOT / "data" / "expert_dimension_ratings.csv", dtype={"paper_id": str}).set_index(["dataset", "paper_id"])
    quality_strata(v)
    replacement(v)
    ranking_correlations(cue_effects(v))
    factorial(v)
    friedman_tables(v)
    content_groups(v)
    attribute_correlations(v)
    discipline_summary(v)
    cue_figures(v)
    group_means(v, experts)
    print(f"Results written to {OUT}")


if __name__ == "__main__":
    main()
