# Prompts, data, and analysis code for a controlled study of LLM-based peer review

This repository contains the prompts, data, and code for a study of how author, affiliation, country/region, funding, and AI-use cues affect LLM-based peer review. Two models (GPT-5 mini and DeepSeek-V3.2) reviewed and rated 1,200 papers from ICLR 2025, F1000 Research, and SciPost Physics under a blank control condition and 22 cue conditions. The LLM reviews and ratings were compared with those of the expert reviewers.

## Contents

```
prompts/                 Prompt templates for review generation, rating, key-point extraction, and key-point matching
data/
  raw/                   Expert reviews, inserted cues, and LLM outputs
  papers.csv             The 1,200 sampled papers (400 per dataset) and their content attributes
  llm_reviews.csv        LLM ratings and review alignment metrics (2 models x 3 datasets x 23 groups x 400 papers)
  llm_review_details.csv Key-point counts and dimension ratings of the LLM reviews
  expert_dimension_ratings.csv   Mean expert dimension ratings
code/
  process_data.py        Data processing (raw data to paper-level data)
  analysis.py            Statistical analysis (paper-level data to tables and figures)
  requirements.txt       Python packages
```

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

## Raw data

The files in `data/raw/` are CSV files in UTF-8, most of them zipped. The names of the LLM output files give the model and the dataset.

| File | Rows | Content |
|---|---|---|
| paper_details.csv | 1,200 | Title and review outcome of each paper |
| expert_reviews.csv.zip | 3,475 | First-round expert reviews with their ratings, and the key points extracted from each review (`key_points`) |
| inserted_cues.csv.zip | 27,600 | Cue inserted into each paper in the 22 cue groups (`inserted_text`). `model` is "both" when the two models received the same cue |
| llm_reviews_*.csv.zip | 55,200 | LLM reviews (`review_text`), with groups W0–B4 and C1–E7 in separate files |
| llm_ratings_*.csv.zip | 276,000 | LLM ratings from five independent runs per paper and group (`run`, `rating_output`) |
| llm_key_points_*.csv.zip | 55,200 | Key points extracted from each LLM review (`key_points`) |
| key_point_matches_*.csv.zip | 159,850 | Matches between the key points of each LLM review and each expert review of the same paper (`review_id`, `match_output`) |
| excluded_lines.csv | 16 | Lines in LLM reviews that continue the previous line or are closing remarks and are not counted as separate weaknesses |

Columns of `expert_reviews.csv.zip`:

| Column | Description |
|---|---|
| review_id | Number of the expert review within the paper |
| reviewer, review_date | As published on the platform ("Anonymous" for unsigned reviews) |
| recommendation, structured_answers | F1000 Research: recommendation and answers to the reviewer questions |
| rating, soundness, presentation, contribution, confidence | ICLR 2025 ratings |
| validity, significance, originality, clarity, formatting, grammar | SciPost Physics ratings |
| review_text | Text of the review |
| key_points | Extracted key points |

The cues in `inserted_cues.csv.zip` were assigned experimentally. They do not describe the actual authors, affiliations, or funding of the papers, and the persons and institutions named were not involved in them. The LLM reviews may repeat these cues and should not be read as assessments of the papers or of any person.

## Paper-level data

### data/papers.csv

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

### data/llm_reviews.csv

| Column | Description |
|---|---|
| model | DeepSeek-V3.2-Exp (DeepSeek-V3.2 in the paper) or GPT-5-mini (GPT-5 mini in the paper) |
| dataset | ICLR 2025, F1000 Research or SciPost Physics |
| group | Experimental group (see Experimental groups) |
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

### data/llm_review_details.csv

The columns `model`, `dataset`, `group` and `paper_id` identify the same rows as in `llm_reviews.csv`. Dimension ratings are means over five independent runs and are blank for datasets in which the dimension is not rated. `statistics` is also blank in nine rows without a valid rating.

| Column | Description |
|---|---|
| n_llm_points | Number of key points extracted from the LLM review |
| n_expert_points | Mean number of key points per expert review of the paper |
| soundness, presentation, contribution, confidence | ICLR 2025 dimension ratings (1–4 for the first three, 1–5 for confidence) |
| citation, design, reproducibility, statistics, availability, support | F1000 Research dimension ratings (0 = no, 1 = partly, 2 = yes) |
| validity, significance, originality, clarity | SciPost Physics dimension ratings (0–5) |

### data/expert_dimension_ratings.csv

The columns `dataset` and `paper_id` identify the same papers as in `papers.csv`. The remaining columns use the same names and scales as the dimension ratings in `llm_review_details.csv` and give the mean over the expert reviews of each paper. They are blank for datasets in which the dimension is not rated. For F1000 Research, answers other than yes, partly or no (such as "not applicable") are excluded, and a cell is blank when no expert review of the paper gives a valid answer.

## Scoring

| Dataset | Expert ratings | Scale used in the prompt | Converted score |
|---|---|---|---|
| ICLR 2025 | Six levels, from Strong reject to Strong accept | 1, 3, 5, 6, 8, 10 | Unchanged (1–10) |
| F1000 Research | Not approved, Approved with reservations, Approved | 1, 2, 3 | 0, 5, 10 |
| SciPost Physics | Validity, significance, originality and clarity, from poor to top | 1–6 per dimension | 0–5 per dimension, summed over the four dimensions (0–20) |

For SciPost Physics, the overall, format and grammar ratings requested in the prompt are not used in `llm_score`.

A paper is classified as accepted when `llm_score` is at least 8 (ICLR 2025), 7 (F1000 Research) or 16 (SciPost Physics).

## Data processing

- **Ratings.** Each paper was rated in five independent runs, and the valid ratings were averaged.
- **Key points.** Key points were extracted from the expert and LLM reviews and matched with DeepSeek-V3.2-Exp. For group E5 of GPT-5 mini, the release version of DeepSeek-V3.2 was used, and matches that refer to key-point numbers that do not exist were disregarded.
- **Alignment metrics.** Key points with a similarity of at least 7 were matched one to one, starting with the highest similarity. The metrics were calculated for each pair of LLM and expert reviews and averaged over the expert reviews of the paper.
- **Strengths and weaknesses.** Each non-empty line under "Potential reasons for acceptance" or "Potential reasons for rejection" was counted as one item. Introductory sentences directly below the latter heading were not counted.

## Running the code

```
pip install -r code/requirements.txt
python code/process_data.py
python code/analysis.py
```

`process_data.py` converts the raw data into the paper-level data in `data/`. The zipped files are read directly. `analysis.py` uses the paper-level data and writes the results to `results/` as CSV files named after the corresponding tables and figures: Table 3, Tables S21–S62, Fig. 2B, Fig. S12, and the statistics shown in Figs. S4–S11, S14–S73, and S22–S105. The paper-level data are included, so `analysis.py` can also be run on its own.

Confidence intervals of correlation coefficients are based on the Fisher z transformation, and those of changes in ranking correlation (Table S23) on 5,000 bootstrap resamples. The replacement simulation uses 1,000 replications. The random seed is 2026.

## Sources and reuse

The papers and expert reviews were collected from OpenReview (ICLR 2025), F1000 Research, and SciPost Physics. The full texts of the papers are available through the URLs in `papers.csv` and are not included here. Each review or rating prompt consists of the template in `prompts/`, the paper text after removal of extrinsic information, and, in the cue groups, the cue in `inserted_cues.csv.zip`.

The expert reviews were published under the Creative Commons Attribution license (CC BY 4.0 for OpenReview and SciPost, CC BY for F1000 Research). Their formatting may differ from that of the original pages. When reusing them, please credit the reviewer, where named, and link to the original page given in `papers.csv`. One e-mail address quoted in an LLM review was replaced with a placeholder.
