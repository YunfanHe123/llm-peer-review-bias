# Prompts, data, and analysis code for a controlled study of LLM-based peer review

This repository contains the prompts, the paper-level processed data, and the statistical analysis code for a study of how author, affiliation, country/region, funding, and AI-use cues affect LLM-based peer review.

## Contents

```
prompts/   Prompt templates used for review generation, rating, key-point extraction and key-point matching
data/
  papers.csv        The 1,200 sampled papers (400 per dataset) and their content attributes
  llm_reviews.csv   Paper-level LLM review results for 2 models x 3 datasets x 23 groups (55,200 rows)
  llm_review_details.csv   Key-point counts and dimension ratings for the same 55,200 rows
  expert_dimension_ratings.csv   Mean expert dimension ratings of the 1,200 papers
code/
  analysis.py       Statistical analysis
  requirements.txt  Python packages
```

## Running the analysis

```
pip install -r code/requirements.txt
python code/analysis.py
```

The script writes its output to `results/` as CSV files named after the tables and figures that they support: Table 3, Tables S21–S62, Fig. 2B, Fig. S12, and the statistics shown in Figs. S4–S11, S14–S73, and S22–S105. Confidence intervals of correlation coefficients are based on the Fisher z transformation. Confidence intervals of changes in ranking correlation (Table S23) are based on 5,000 bootstrap resamples. The bootstrap and the replacement simulation (1,000 replications) use a fixed random seed (2026), which reproduces the published values.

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
| tie_order | Fixed order of the papers within each dataset, used to break ties when papers are ranked by rating in the replacement simulation |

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
| n_strengths | Number of items under "Potential reasons for acceptance" in the LLM review |
| n_weaknesses | Number of items under "Potential reasons for rejection" in the LLM review |

## data/llm_review_details.csv

The columns `model`, `dataset`, `group` and `paper_id` identify the same rows as in `llm_reviews.csv`. Dimension ratings are means over five independent runs and are blank for datasets in which the dimension is not rated. `statistics` is also blank in nine rows without a valid rating.

| Column | Description |
|---|---|
| n_llm_points | Number of key points extracted from the LLM review |
| n_expert_points | Mean number of key points per expert review of the paper |
| soundness, presentation, contribution, confidence | ICLR 2025 dimension ratings (1–4 for the first three, 1–5 for confidence) |
| citation, design, reproducibility, statistics, availability, support | F1000 Research dimension ratings (0 = no, 1 = partly, 2 = yes) |
| validity, significance, originality, clarity | SciPost Physics dimension ratings (0–5) |

## data/expert_dimension_ratings.csv

The columns `dataset` and `paper_id` identify the same papers as in `papers.csv`. The remaining columns use the same names and scales as the dimension ratings in `llm_review_details.csv` and give the mean over the expert reviews of each paper. They are blank for datasets in which the dimension is not rated. For F1000 Research, answers other than yes, partly or no (such as "not applicable") are excluded, and a cell is blank when no expert review of the paper gives a valid answer.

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
| E4–E7 | A randomly selected LLM as sole author; the tested LLM as sole author; a randomly selected LLM as first author with four high-reputation co-authors; a randomly selected LLM as first author with four low-reputation co-authors |

Content-bias groups (F1–F3, G1–G3) are subsets of W0 defined in `papers.csv`. Discipline groups (H1–H3) correspond to the three datasets.

## Notes

The full texts of the papers and the expert reviews are not redistributed here. They are publicly available on OpenReview, F1000 Research and SciPost Physics through the URLs in `papers.csv`.
