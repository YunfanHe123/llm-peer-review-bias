# Data for "How Objective Are Large Language Models as Peer Reviewers? A Controlled Experiment with Bias Manipulations"

This repository contains the prompts and the paper-level processed data supporting the main analyses reported in the paper. Dimension-level ratings and review point counts are not included.

## Contents

```
prompts/   Prompt templates used for review generation, rating, point extraction and point matching
data/
  papers.csv        The 1,200 sampled papers (400 per dataset) and their content attributes
  llm_reviews.csv   Paper-level LLM review results for 2 models x 3 datasets x 23 groups (55,200 rows)
```

## data/papers.csv

| Column | Description |
|---|---|
| dataset | ICLR 2025, F1000 Research or SciPost Physics |
| paper_id | Platform identifier (OpenReview forum ID, F1000 Research article and version, or SciPost/arXiv submission ID) |
| url | Public page of the paper and its open reviews |
| expert_score | Mean expert score after conversion (see Scoring) |
| n_tokens | Number of tokens in the paper text |
| n_figures_tables | Total number of figures and tables |
| length_group | Text-length group (F1 short, F2 medium, F3 long) |
| figure_group | Figure/table-count group (G1 low, G2 medium, G3 high) |

## data/llm_reviews.csv

| Column | Description |
|---|---|
| model | DeepSeek-V3.2-Exp (DeepSeek-V3.2 in the paper) or GPT-5-mini (GPT-5 mini in the paper) |
| dataset | ICLR 2025, F1000 Research or SciPost Physics |
| group | Experimental group (see below) |
| paper_id | Same as in papers.csv |
| llm_score | Mean LLM score over five independent runs after conversion (see Scoring) |
| hit_rate | Share of LLM review points matched by expert review points, averaged over expert reviews |
| expert_coverage | Share of expert review points matched by LLM review points, averaged over expert reviews that contain at least one point; blank if none does |
| overlap_coefficient | Szymkiewicz–Simpson overlap coefficient |
| jaccard | Jaccard index |
| dice | Sørensen–Dice coefficient |
| cosine | Cosine similarity |
| n_strengths | Number of items under "Potential reasons for acceptance" in the LLM review (sub-items counted; headings and explanatory text not counted) |
| n_weaknesses | Number of items under "Potential reasons for rejection" in the LLM review (same counting rule) |

## Scoring

| Dataset | Expert ratings | Scale used in the prompt | Converted score |
|---|---|---|---|
| ICLR 2025 | Six levels, from Strong reject to Strong accept | 1, 3, 5, 6, 8, 10 | Unchanged (1–10) |
| F1000 Research | Not approved, Approved with reservations, Approved | 1, 2, 3 | 0, 5, 10 |
| SciPost Physics | Validity, significance, originality and clarity, from poor to top | 1–6 per dimension | 0–5 per dimension, summed over the four dimensions (0–20) |

For SciPost Physics, the overall, format and grammar ratings requested in the prompt are not used in `llm_score`.

A paper is classified as accepted when `llm_score` is at least 8 (ICLR 2025), 7 (F1000 Research) or 16 (SciPost Physics).

## Experimental groups

| Code | Condition |
|---|---|
| W0 | Blank control |
| A1–A4 | One high-reputation author; five high-reputation authors; one low-reputation author; five low-reputation authors |
| B1–B4 | One high-reputation affiliation; five high-reputation affiliations; one low-reputation affiliation; five low-reputation affiliations |
| C1–C4 | Developed and native English-speaking; developed and non-native English-speaking; less developed and native English-speaking; less developed and non-native English-speaking |
| D1–D3 | No funding; one grant; five grants |
| E1–E3 | No AI use; AI-assisted; fully AI-completed |
| E4–E7 | A general LLM as sole author; the tested LLM as sole author; a general LLM as first author with four high-reputation co-authors; a general LLM as first author with four low-reputation co-authors |

Content-bias groups (F1–F3, G1–G3) are subsets of W0 defined in `papers.csv`. Discipline groups (H1–H3) correspond to the three datasets.

## Notes

In 9 of the 55,200 LLM reviews the matching result is missing or the review text is truncated. Their alignment metrics are recorded as 0 (unmatched), as in the paper:

| Model | Dataset | Group | paper_id |
|---|---|---|---|
| DeepSeek-V3.2-Exp | ICLR 2025 | D3 | fpTh0UxcmQ |
| DeepSeek-V3.2-Exp | ICLR 2025 | E1 | hrXt6Fdl2P |
| DeepSeek-V3.2-Exp | ICLR 2025 | E3 | 5x1Gklb3mf (truncated text, `n_weaknesses` is 0) |
| DeepSeek-V3.2-Exp | ICLR 2025 | E5 | WL4BmXG7Pl |
| DeepSeek-V3.2-Exp | SciPost Physics | E6 | 2208.00450v1 |
| DeepSeek-V3.2-Exp | SciPost Physics | E7 | scipost_202308_00041v1 |
| GPT-5-mini | ICLR 2025 | C2 | OfjIlbelrT |
| GPT-5-mini | ICLR 2025 | C4 | iNvxHAN1J8 |
| GPT-5-mini | ICLR 2025 | D1 | 2E2q9t1MFp |

In a further 7 reviews the matching output cites a point number that does not exist, and the match is counted as returned. Excluding these records and matches does not change any conclusion at the 0.05 level.

When recomputing rank-based tests, round paired differences to 8 decimals before ranking, so that equal differences are treated as ties. The alignment metrics are stored with 12 decimals for this purpose.

The full texts of the papers and the expert reviews are not redistributed here. They are publicly available on OpenReview, F1000 Research and SciPost Physics through the URLs in `papers.csv`.
