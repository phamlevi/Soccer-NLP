# Predicting Soccer Match Outcomes from Pre-Match Online Discussion

**Course:** CAI 4304 – Natural Language Processing  
**Institution:** Florida Polytechnic University  
**Authors:** Le Vi Pham, Sri Medha Bathula, Rafael Torres de Andrade

## Overview

This project investigates whether pre-match online discussions can improve soccer match outcome predictions when combined with historical team performance statistics.

Using English Premier League (EPL) match data and Reddit discussions from soccer-related communities, we develop and compare three prediction models. The models predict one of three possible outcomes:

- **H:** Home team wins
- **D:** Draw
- **A:** Away team wins

The central research question is:

> Do contextual features extracted from pre-match Reddit discussions provide additional predictive value beyond historical team performance statistics?

We compare traditional sentiment analysis with Natural Language Inference (NLI) to investigate whether understanding the context of online discussions provides an advantage over general positive or negative sentiment.

## Research Objectives

1. Establish a historical-statistics-only baseline for soccer match prediction.
2. Evaluate whether Reddit sentiment features improve prediction performance.
3. Investigate whether contextual NLI features provide better predictive information than traditional sentiment analysis.
4. Compare all three approaches using identical retained matches and evaluation metrics.

## Dataset

### 1. Historical Match Data

The project uses the [Club Football Match Data](https://github.com/xgabora/Club-Football-Match-Data) repository.

The primary dataset covers the **2025–2026 English Premier League season**.

- Competition: English Premier League (E0)
- Season: 2025–2026
- Expected season matches: 380
- Match date range: August 15, 2025 – May 24, 2026
- Prediction target: Full-time match result (`FTResult`)

**Note:** The current source worksheet contains 370 matches rather than the expected 380. This limitation is retained in the dataset and should be considered when interpreting the results.

Historical performance features include:

| Feature | Description |
|---|---|
| `HomeElo` | Home team's Elo rating |
| `AwayElo` | Away team's Elo rating |
| `Form5Home` | Home team's recent five-match form |
| `Form5Away` | Away team's recent five-match form |
| `EloDiff` | Difference between home and away Elo ratings |
| `Form5Diff` | Difference between home and away recent form |

### 2. Reddit Discussion Data

Reddit comments are collected from soccer-related communities, including:

- `r/soccer`
- Individual English Premier League club subreddits

Comments are aligned with their corresponding matches and filtered to ensure that only discussions available before kickoff are included.

**Collection constraints:**
- Comments must be posted within the 12-hour pre-match collection window.
- A 30-minute buffer before kickoff prevents the inclusion of last-minute or potentially post-match information.
- Match times are handled using UTC to maintain consistent timestamp comparisons.
- Comments are filtered for team relevance using team names and aliases.
- Empty comments, bots, threads, and duplicate comments are removed.
- Matches must have at least five qualifying comments to be retained for the Reddit-based comparison (`m = 5`).

These restrictions help prevent future information from leaking into the prediction models.

## Methodology

We implement three model configurations using the same chronological data split and retained matches.

### Tier 1: Historical Statistics Baseline

The first model uses only historical team performance features.

**Input features:**
- Home and away Elo ratings
- Home and away recent form
- Elo difference
- Recent form difference

**Model:** Multinomial Logistic Regression

A `StandardScaler` is applied to standardize numerical features before classification.

This model establishes the baseline performance without using Reddit information.

### Tier 2: Historical Statistics + VADER

The second model combines historical statistics with sentiment features extracted from Reddit discussions.

**Sentiment analysis:** VADER (Valence Aware Dictionary and sEntiment Reasoner)

VADER calculates sentiment scores for individual comments. The scores are then aggregated by match to produce:

| Feature | Description |
|---|---|
| `SentHome` | Aggregated sentiment toward the home team |
| `SentAway` | Aggregated sentiment toward the away team |
| `SentDiff` | Difference between home and away sentiment |
| `SentAll` | Overall sentiment across qualifying comments |
| `LogDocs` | Log-transformed number of qualifying comments |

These features are combined with the historical statistics and passed to the same Logistic Regression classification approach.

The purpose of this tier is to determine whether general positive and negative sentiment provides additional predictive information.

### Tier 3: Historical Statistics + NLI

The third model uses contextual Natural Language Inference features instead of traditional sentiment scores.

**NLI model:** `cross-encoder/nli-distilroberta-base`

For each Reddit comment, the model evaluates four hypotheses corresponding to possible match-related stances:

- Home team wins
- Match ends in a draw
- Away team wins
- No clear prediction

The model produces NLI scores for each hypothesis. These scores are aggregated across qualifying comments to create match-level features.

**NLI features:**

| Feature | Description |
|---|---|
| `NLI_H` | Aggregated home-win inference score |
| `NLI_D` | Aggregated draw inference score |
| `NLI_A` | Aggregated away-win inference score |
| `NLI_pN` | Aggregated no-prediction inference score |
| `LogComments` | Log-transformed number of qualifying comments |

The NLI features are combined with historical statistics and used for match outcome classification.

Unlike VADER, which evaluates general sentiment, NLI evaluates how strongly a comment supports a specific match outcome hypothesis.

The DistilRoBERTa model is used in a frozen configuration rather than fine-tuned on the match dataset.

## Experimental Design

### Data Splitting

We use a chronological train/dev/test split to simulate predicting future matches using information from past matches.

| Dataset | Purpose |
|---|---|
| Training | Fit the classification models |
| Development | Compare configurations and evaluate model performance during development |
| Testing | Final evaluation of the frozen models |

The development process uses the same retained matches across all three tiers to ensure a fair comparison.

The final configuration uses:

- Minimum qualifying comments: `m = 5`
- Reddit collection window: 12 hours before kickoff
- Kickoff buffer: 30 minutes
- Logistic Regression classifier
- Frozen NLI model
- Chronological data splitting

The held-out test set is reserved for final evaluation and is not used to select model configurations.

### Evaluation Metrics

We evaluate the models using the following metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Percentage of correctly predicted match outcomes |
| Macro-F1 | Average F1-score across home wins, draws, and away wins |
| Log Loss | Measures the quality and confidence of predicted probabilities |
| Class Recall | Measures how effectively the model identifies each outcome class |

Macro-F1 is particularly important because soccer match outcomes are not distributed equally across the three classes.

Log loss also helps evaluate probability quality rather than considering only whether the most likely predicted class is correct.

## Development Results

The following results correspond to the final `m = 5` configuration evaluated on the development set.

| Model | Accuracy | Macro-F1 | Log Loss |
|---|---:|---:|---:|
| Tier 1: Historical Statistics | 0.4561 | 0.3836 | 1.0638 |
| Tier 2: Statistics + VADER | 0.4737 | 0.4010 | 1.1242 |
| Tier 3: Statistics + NLI | **0.4912** | **0.4342** | 1.1246 |

### Preliminary Observations

- Tier 1 establishes the baseline using historical team performance alone.
- Tier 2 achieves a small improvement in accuracy and Macro-F1 over the baseline, but its log loss increases.
- Tier 3 achieves the highest development accuracy and Macro-F1 among the three configurations.
- Both Reddit-based approaches show potential for improving classification performance, although probability quality does not improve according to log loss.

These are development results, not final held-out test results. Improvements should be interpreted cautiously until the final test evaluation and statistical comparisons are considered.

## Statistical Analysis

To investigate whether the differences between models are meaningful, we also use paired bootstrap evaluation.

- Bootstrap resampling is performed on the same held-out match predictions.
- 10,000 bootstrap samples are used.
- Random seed: `0`
- 95% confidence intervals are calculated for the performance differences.

The analysis focuses on whether the improvement in Macro-F1 is statistically supported and whether log loss deteriorates.

## Project Structure

The project is organized into data, source code, and experiment result directories.


Soccer - NLP Project/
│
├── data/
│   ├── EPL_2025_2026_Selected.csv
│   ├── reddit_comments_match_data...
│   ├── reddit_comments.csv
│   └── teams.json
│
├── results/
│
├── results_test/
│
├── src/
│   ├── __pycache__/
│   ├── baseline.py
│   ├── compare_tiers_dev.py
│   ├── error_analysis.py
│   ├── predict_match.py
│   ├── print_result.py
│   ├── run_test.py
│   ├── tier2.py
│   └── tier3.py
│
├── README.md
└── requirements.txt

*Note: This is the main project structure and may be adjusted to reflect the final repository contents.*

## Running the Project

### Requirements

The project uses Python and the following libraries and frameworks:

- pandas
- NumPy
- scikit-learn
- NLTK (VADER)
- Transformers (Hugging Face)
- PyTorch

Install the dependencies:

```bash
pip install pandas numpy scikit-learn nltk transformers torch
```
OR
```bash
pip install -r requirements.txt
```


### Run the Final Test Evaluation

From the project root directory:

```bash
python src/run_test.py \
    selected_matches_with_coverage.csv \
    reddit_comments.csv \
    results_test/ \
    --nli-cache results/tier3_comment_scores.csv
```

This evaluates the frozen configurations and saves the test artifacts in `results_test/`.

### Predict a Match

The prediction script supports generating predictions for an individual fixture using the saved models.

Example:

```bash
python src/predict_match.py \
    --home Arsenal \
    --away Chelsea \
    --models results_test/frozen_models.pkl \
    --matches selected_matches_with_coverage.csv \
    --reddit reddit_comments.csv \
    --date 2026-03-01 \
    --nli-cache results/tier3_comment_scores.csv \
    --teams data/teams.json
```

The date and team names can be changed to predict another supported fixture.

## Limitations

Several limitations should be considered when interpreting the findings:

1. **Incomplete match dataset:** The current source worksheet contains 370 matches rather than the expected 380 for a complete EPL season.
2. **Reddit coverage:** Not every match receives sufficient relevant discussion. Requiring at least five qualifying comments reduces the number of matches available for comparison.
3. **Class imbalance:** Home wins, draws, and away wins are not equally represented, which can affect classification performance.
4. **Social media bias:** Reddit discussions may not represent the opinions of all soccer fans and can be influenced by team popularity and community demographics.
5. **Context interpretation:** NLI scores represent model-inferred relationships between comments and hypotheses, not necessarily the actual intentions or beliefs of commenters.
6. **Limited data window:** The project focuses on one EPL season, which limits the generalizability of the findings to other seasons and competitions.

## Conclusion

This project explores whether pre-match online discussions can provide useful information for predicting soccer match outcomes.

By comparing historical statistics alone, historical statistics combined with VADER sentiment, and historical statistics combined with contextual NLI features, we investigate whether different approaches to understanding online discussions contribute additional predictive value.

The development results suggest that the NLI-based approach achieves the strongest accuracy and Macro-F1 among the three configurations. However, further evaluation on the held-out test set is necessary to determine whether these improvements generalize to unseen matches.

## References

- [Club Football Match Data – GitHub](https://github.com/xgabora/Club-Football-Match-Data)
- [VADER Sentiment Analysis](https://github.com/cjhutto/vaderSentiment)
- [Hugging Face – DistilRoBERTa NLI](https://huggingface.co/cross-encoder/nli-distilroberta-base)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)

