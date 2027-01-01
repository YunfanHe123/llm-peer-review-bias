# Prompts, data, and analysis code for a controlled study of LLM-based peer review

This repository contains the prompts, the expert and LLM reviews and ratings, the processed data, and the analysis code for a study of how author, affiliation, country/region, funding, and AI-use cues affect LLM-based peer review.

## Contents

```
prompts/   Prompt templates used for review generation, rating, key-point extraction and key-point matching
data/
  papers.csv        The 1,200 sampled papers (400 per dataset) and their content attributes
  llm_reviews.csv   Paper-level LLM review results for 2 models x 3 datasets x 23 groups (55,200 rows)
  llm_review_details.csv   Key-point counts and dimension ratings for the same 55,200 rows
  expert_dimension_ratings.csv   Mean expert dimension ratings of the 1,200 papers
  raw/              Expert reviews, inserted cues, and all model outputs (see data/raw/)
code/
  build_processed_data.py   Rebuilds the four files in data/ from data/raw/
  analysis.py       Statistical analysis
  requirements.txt  Python packages
```

## Running the analysis

```
pip install -r code/requirements.txt
python code/build_processed_data.py
python code/analysis.py
```

`build_processed_data.py` recalculates the ratings, key-point counts, item counts, and alignment metrics from `data/raw/`, writes them to `results/processed/`, and compares them cell by cell with the files in `data/`. All values agree. The compressed files are read directly and do not need to be unzipped. `analysis.py` uses only the four files in `data/` and can be run on its own. It writes its output to `results/` as CSV files named after the tables and figures that they support: Table 3, Tables S21–S62, Fig. 2B, Fig. S12, and the statistics shown in Figs. S4–S11, S14–S73, and S22–S105. Confidence intervals of correlation coefficients are based on the Fisher z transformation. Confidence intervals of changes in ranking correlation (Table S23) are based on 5,000 bootstrap resamples. The bootstrap and the replacement simulation (1,000 replications) use a fixed random seed (2026), which reproduces the published values.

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

## data/raw/

The files are CSV files in UTF-8, most of them zipped. File names of model outputs give the model and the dataset. The columns `model`, `dataset`, `group` and `paper_id` have the same meaning as in `llm_reviews.csv`.

| File | Rows | Content |
|---|---|---|
| paper_details.csv | 1,200 | Title and review outcome of each paper |
| expert_reviews.csv.zip | 3,475 | First-round expert reviews, the original ratings, and the key points extracted from each review (`key_points`) |
| inserted_cues.csv.zip | 27,600 | Text inserted into each paper in the 22 extrinsic cue groups (`inserted_text`). `model` is "both" when the two models received the same text |
| llm_reviews_*.csv.zip | 55,200 | Full text of each LLM review (`review_text`), split into groups W0–B4 and C1–E7 |
| llm_ratings_*.csv.zip | 276,000 | Output of each of the five independent rating runs (`run`, `rating_output`) |
| llm_key_points_*.csv.zip | 55,200 | Key points extracted from each LLM review (`key_points`) |
| key_point_matches_*.csv.zip | 159,850 | Matching output for each pair of LLM review and expert review (`review_id`, `match_output`) |
| excluded_lines.csv | 16 | Lines of 13 LLM reviews that are not counted as weaknesses (`line`, `reason`) |

In `expert_reviews.csv.zip`, `review_id` numbers the expert reviews of a paper. `reviewer` and `review_date` are given as published on the platform, and `reviewer` is "Anonymous" for unsigned reviews. `recommendation` applies to F1000 Research, and `structured_answers` contains the answers to its reviewer questions. `rating`, `soundness`, `presentation`, `contribution` and `confidence` apply to ICLR 2025. `validity`, `significance`, `originality`, `clarity`, `formatting` and `grammar` apply to SciPost Physics.

The author names, affiliations, countries/regions, grants, and AI-use statements in `inserted_cues.csv.zip` were assigned for the experiment. They do not describe the real authors or funding of the papers, and the persons and institutions named had no part in them. LLM reviews may repeat these cues. The reviews are model outputs produced for research and are not assessments of the papers or of any person.

### Processing rules

- **Missing and invalid ratings.** Means are taken over the valid values of the five runs.
- **Matches.** Pairs with a similarity of at least 7 are matched one to one, starting with the highest similarity. Entries without a correctly named `similarity` field are not counted. In a few matching outputs, a match refers to a key-point number that does not exist. Such matches were removed in group E5 of GPT-5 mini and kept in the other groups, which affects the metrics of two and seven LLM reviews, respectively. Applying either rule to all groups changes no significance result.
- **Strengths and weaknesses.** Each non-empty line under the respective heading is one item. An introductory sentence directly below "Potential reasons for rejection" is not an item. The lines in `excluded_lines.csv` are continuations of a broken line or closing remarks and were identified by hand.
- **Model version.** Key points were extracted and matched with DeepSeek-V3.2-Exp. Group E5 of GPT-5 mini was generated in a later run, for which the release version of DeepSeek-V3.2 was used.
- **Redaction.** One e-mail address quoted in an LLM review was removed.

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

## Sources and reuse

The full texts of the papers are not included. They are publicly available through the URLs in `papers.csv`. The complete prompts are not included because they contain the full texts. Each review or rating prompt consists of the template in `prompts/`, the paper text after removal of extrinsic information, and, in the cue groups, the text in `inserted_cues.csv.zip`.

The expert reviews were published on OpenReview (ICLR 2025), F1000 Research, and SciPost Physics under the Creative Commons Attribution license (CC BY 4.0 for OpenReview and SciPost, CC BY for F1000 Research). They are reproduced here as collected, and their formatting may differ from that of the original pages. Anyone who reuses them should credit the reviewer, where named, and link to the original page given in `papers.csv`.
