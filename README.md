# Anticipating the Call: Predicting Run vs. Pass in the NFL

Can a defense know before the snap whether the offense will pass? This project predicts **run vs. pass on 1st and 2nd down** using only information available before the snap: game situation and offensive formation.

Integrated Capstone Project, MS in Data Science, Boston University.

## Results at a glance

- **Best model:** gradient boosting, **0.754 ROC-AUC** and **68% accuracy** on 2023–24 games it never saw during training, vs. a 53% majority-class baseline
- **Confidence matters:** on its most confident 20% of predictions the model is **87% accurate**
- **Well calibrated:** predicted pass probabilities fall within 4 percentage points of observed pass rates
- **Strongest signal:** shotgun formation, then game situation (yards to go, time remaining)
- **Team styles:** k-means grouped 192 team-seasons into 3 distinct offensive styles

| Model (situation + formation) | Test AUC | Accuracy |
|---|---|---|
| Majority-class baseline | 0.500 | 0.526 |
| Decision tree (unpruned) | 0.597 | 0.599 |
| Logistic regression | 0.734 | 0.671 |
| Decision tree (tuned) | 0.743 | 0.676 |
| Random forest | 0.753 | 0.682 |
| **Gradient boosting** | **0.754** | **0.683** |

![Pass rate by down and distance](figs/f1_passrate.png)
![ROC curves](figs/f5_roc.png)
![Feature importance](figs/f7_imp.png)

## Data

- [nflverse](https://github.com/nflverse/nflverse-data) play-by-play data, 2019–2024 regular season and postseason
- 293,478 plays, filtered to 161,600 real run or pass plays on 1st and 2nd down from 1,675 games
- The notebook downloads the data automatically (about 20 MB per season) and caches it in `data/`

## Approach

1. **Cleaning:** kept only true run/pass plays (no kicks, kneels, spikes or penalty-nullified plays) on 1st and 2nd down
2. **Features:** 19 pre-snap features, including down, distance, field position, score, time, timeouts, win probability, threshold flags (red zone, two-minute drill, long 2nd down) and formation (shotgun, no-huddle)
3. **Temporal split:** trained on 2019–2022 and tested on 2023–2024, so the model is judged on future seasons
4. **Validation:** 5-fold `GroupKFold` by game, so plays from one game never appear in both training and validation folds
5. **Models:** logistic regression, decision trees, random forest and histogram gradient boosting, tuned by grid or randomized search on ROC-AUC
6. **Evaluation:** AUC, accuracy, F1, log loss, Brier score, bootstrap 95% confidence intervals, calibration curves and error analysis
7. **Interpretation:** permutation importance across model families, plus an ablation test showing win probability is redundant with the other features
8. **Clustering:** k-means on team-season tendencies (pass rate, shotgun rate, no-huddle rate, neutral-situation pass rate), with k chosen by silhouette score and shown on a PCA projection

## Key findings

- Formation is the single strongest pre-snap tell: offenses passed 66% of the time from shotgun and 32% from under center
- Deep trees overfit badly (training AUC 0.83, test AUC 0.70), while depth around 8 generalizes best
- Second down is more predictable than first down (71% vs. 66% accuracy)
- Removing win probability changed test AUC by less than 0.001, because score and time already carry that information

## How to run

```bash
pip install -r requirements.txt
jupyter notebook nfl_run_pass_analysis.ipynb
```

The full run takes about 10–15 minutes on 2 CPUs. Figures are saved to `figs/` and all reported numbers to `results.json`.

## Repository contents

```
nfl_run_pass_analysis.ipynb   full analysis notebook
figs/                         figures used in the report
results.json                  every reported metric
report/                       final technical report (PDF)
requirements.txt
```

## Author

Jack Kennedy · [LinkedIn](https://linkedin.com/in/jbk333) · jbk333@yahoo.com
