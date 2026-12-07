# Tata Play Subscriber Retention \& Support Copilot

> \*\*Synthetic capstone project.\*\* All records, customers, tickets, prices and policies in this repository are fictional and generated locally. The Tata Play name is used only to frame the exercise; this is not real company data or policy.

## Overview

This repository implements a four-part subscriber retention and support workflow:

1. **Part A — Data foundation:** audit and clean subscriber/recharge exports, store them in SQLite and run analytical SQL.
2. **Part B — Churn prediction:** build a leakage-safe classifier, tune it with stratified cross-validation and choose an alert threshold using business costs.
3. **Part C — Segments and revenue at risk:** cluster subscribers, model next-cycle spend and rank test subscribers by expected revenue at risk.
4. **Part D — Support copilot:** classify tickets, validate structured extraction, retrieve policy passages and generate validated retention briefs.

The observation window ends on 31 March 2026. The churn label represents April 2026. Monetary amounts are INR.

## Reproduce

Use **Python 3.11 or 3.12** and SQLite 3.25 or newer. In PowerShell on Windows:

1. `py -3.11 -m venv .venv`
2. `.\\.venv\\Scripts\\Activate.ps1`
3. `python -m pip install --upgrade pip`
4. `pip install -r requirements.txt`
5. `python run\_all.py`

`run\_all.py` executes the stages in dependency order: `generate\_data.py`, `part\_a.py`, `part\_b.py`, `part\_c.py`, `part\_d.py`, then `copilot.py`. The generator's final output line is:

```text
generated: subscribers=2415 recharges\_raw=13055 tickets=150 policy\_files=5
```

For manual execution, run those six commands individually in the same order. The supplied `generate\_data.py` and `mock\_llm.py` are included unmodified. No API key or paid service is required. The default LLM mode always uses the local mock. Optional live mode is disabled by default; to enable it, set `LLM\_MODE=live`, `OPENROUTER\_API\_KEY` and optionally `LLM\_URL` in the environment. Never commit a key or `.env` file.

Dependencies are pinned to the brief's reference versions. Part D creates an in-memory Chroma collection using cosine distance and Chroma's `ONNXMiniLM\_L6\_V2` embedding function. The local execution was verified with Chroma and ONNX MiniLM successfully initialized. The evaluation artifacts therefore contain actual vector-embedding retrieval scores rather than lexical-fallback scores. No external embedding API key is required.

## Part A — Data Foundation: Audit, Clean, Store, Query

### Raw audit

`subscribers.csv` has 2,415 rows and 17 columns, with 15 exact duplicate rows and 2,400 distinct subscriber IDs. `recharges.csv` has 13,055 rows and 6 columns, with 60 exact duplicate rows and 12,995 distinct recharge IDs.

Raw subscriber-column data types and missing counts (percentage of 2,415 rows):

|Column|pandas dtype|Missing|Missing %|
|-|-|-:|-:|
|subscriber\_id|object|0|0.00|
|city|object|0|0.00|
|plan\_id|object|0|0.00|
|tenure\_months|int64|0|0.00|
|age|float64|99|4.10|
|payment\_mode|object|116|4.80|
|auto\_renew|object|0|0.00|
|add\_on\_count|int64|0|0.00|
|monthly\_recharge\_inr|int64|0|0.00|
|hours\_watched\_per\_week|float64|0|0.00|
|hd\_hours\_per\_week|float64|0|0.00|
|sports\_hours\_per\_week|float64|0|0.00|
|channels\_watched|int64|0|0.00|
|support\_calls\_90d|int64|0|0.00|
|closure\_request\_logged|object|0|0.00|
|next\_cycle\_recharge\_inr|float64|516|21.37|
|churned|int64|0|0.00|

Raw recharge-column data types and missing counts (percentage of 13,055 rows):

|Column|pandas dtype|Missing|Missing %|
|-|-|-:|-:|
|recharge\_id|object|0|0.00|
|subscriber\_id|object|0|0.00|
|recharge\_date|object|0|0.00|
|amount\_inr|object|0|0.00|
|status|object|0|0.00|
|channel|object|0|0.00|

Additional raw anomalies: 6 subscriber ages are outside 10–100; 22 raw city spellings; 6 raw `auto\_renew` spellings; 366 recharge amounts are not plain numeric strings; 6 raw recharge-status spellings; and 10 recharge rows reference unknown subscribers.

### Cleaning decisions and results

* Removed 15 exact subscriber duplicates, leaving 2,400 rows.
* Standardised city values by trimming and lower-casing before mapping Bangalore → Bengaluru, Bombay → Mumbai, Madras → Chennai, Calcutta → Kolkata, New Delhi → Delhi and Hyd → Hyderabad. Canonical city counts: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156.
* Mapped `auto\_renew` values (`Yes`, `Y`, `yes`; `No`, `N`, `no`) to `Yes` / `No`: No 1,355; Yes 1,045.
* Converted ages outside 10–100 to missing. Clean subscribers retain 104 missing ages, 114 missing payment modes and 514 missing `next\_cycle\_recharge\_inr` values. There are 514 churners (21.42%).
* Removed 60 exact recharge duplicates and 10 rows for unknown subscribers, leaving 12,985 recharge rows. Lower-cased status and parsed `recharge\_date` to ISO date strings. Converted amounts to numeric; rebuilt 364 non-numeric amounts from the subscriber's `monthly\_recharge\_inr`.
* Clean recharge statuses: success 11,442; failed 1,422; pending 121. Successful recharge amount total: **INR 6,457,573**.
* `plans.csv` is copied unchanged. **No missing values are imputed in Part A**: missing age/payment mode and missing next-cycle recharge are preserved. Imputation belongs inside the training-only Part B preprocessing pipeline, not in cleaning, so test data cannot influence learned fill values.

### SQLite and SQL results

The three clean DataFrames are written with `DataFrame.to\_sql` to `data/tataplay.db` tables `subscribers`, `recharges` and `plans`. The four executable queries are in `sql/queries.sql`.

**Q1 — successful revenue by plan**

|Plan|Revenue (INR)|Average recharge (INR)|Distinct subscribers|
|-|-:|-:|-:|
|Premium|1,471,199|860.35|339|
|Standard|1,323,622|492.60|559|
|Standard HD|1,283,471|645.61|407|
|Premium Plus|1,262,398|1,075.30|228|
|Basic|782,554|326.61|493|
|Basic Lite|334,329|224.83|298|

A pandas groupby on successful recharge rows confirms the Premium sum of INR 1,471,199.

**Q2 — no successful recharge:** 76 subscribers have no successful recharge; 68 have `tenure\_months = 0`. An INNER JOIN would remove subscribers with no matching successful recharge row before the query can identify them. A LEFT JOIN preserves those subscribers and `IS NULL` identifies the missing match.

**Q3 — ranks within city:** subscribers with `RANK() = 1`: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4. `ROW\_NUMBER() = 1` returns exactly one row per city. Kolkata's first four:

|Subscriber|Total (INR)|RANK|DENSE\_RANK|ROW\_NUMBER|
|-|-:|-:|-:|-:|
|TP00074|6,876|1|1|1|
|TP00917|6,876|1|1|2|
|TP00143|6,582|3|2|3|
|TP01355|6,582|3|2|4|

For a single top spender per city, use `ROW\_NUMBER()` and filter to 1; `RANK()` and `DENSE\_RANK()` retain ties and can return multiple subscribers.

**Q4 — TP00010 running total:** five successful recharges; the final cumulative amount is **INR 2,490**.

## Part B — Churn Prediction You Can Trust

### Problem framing and feature construction

|Question|Answer|
|-|-|
|Decision|Which subscribers should receive a retention intervention before the next cycle?|
|Who acts|Retention desk prioritises high-risk subscribers and selects an eligible offer/contact.|
|Target|`churned`|
|Target type|Binary category (0 = stays, 1 = churns).|
|Error cost|Missed churner: INR 1,200; needless offer to a stayer: INR 300.|

Class balance is 514/2,400 churners (21.42%). `features.py` builds `n\_success\_6m`, `n\_failed\_6m` and `recency\_days` from recharge history through 31 March 2026; the recency feature is missing for 76 subscribers. The 12 numeric features are tenure, age, add-on count, monthly recharge, viewing hours, HD hours, sports hours, channels, support calls, successful recharge count, failed recharge count and recency. The four categorical features are city, plan, payment mode and auto-renew.

The split is performed in two steps with stratification and `random\_state=42`: 20% test holdout first, then 25% of the remaining data for validation. Final counts are train 1,440 (308 churners), validation 480 (103), test 480 (103). Training fits preprocessing and model parameters; validation compares models and selects the alert threshold; test is used once for final evaluation and is never used for imputation, scaling, encoding, tuning or threshold selection.

### Leakage experiment and preprocessing

`closure\_request\_logged` is recorded while a subscriber is leaving, and `next\_cycle\_recharge\_inr` is only known after the next cycle. Both are unavailable at prediction time and are excluded from every valid model. The deliberately leaky random forest achieved validation accuracy **0.983** and churn F1 **0.961**; without those two columns the corresponding reference experiment is about 0.82 and 0.51. The leaky score is not deployable: it uses information created by or after the outcome, so it cannot be known when the retention decision is made.

The `ColumnTransformer` imputes numeric values with the training median and standardises them; categorical values use the training most-frequent value and `OneHotEncoder(handle\_unknown='ignore')`. In the leakage demonstration, `closure\_request\_logged` is treated as categorical and `next\_cycle\_recharge\_inr` as numeric with its blanks left missing for the pipeline imputer. It produces **31 transformed columns**, learned median age **38.0**, and learned tenure mean **22.65** versus full-data mean **22.46**. The small difference is expected because the scaler sees training rows only. A finite-value assertion confirms no missing/non-finite values remain after transformation.

### Baselines, overfitting and tuning

|Validation model|Accuracy|Precision (churn)|Recall (churn)|F1 (churn)|
|-|-:|-:|-:|-:|
|Majority class (always stays)|0.785|—|0.000|0.000|
|Logistic regression, C=1 baseline|0.833|0.646|0.495|0.560|

Unrestricted decision tree: training accuracy 1.000, validation F1 0.459. Default random forest: training accuracy 1.000, validation F1 0.514. The decision-tree depth sweep:

|max\_depth|Training accuracy|Validation F1|
|-:|-:|-:|
|1|0.815|0.434|
|2|0.832|0.413|
|3|0.839|0.408|
|4|0.844|0.422|
|5|0.863|0.529|
|6|0.883|0.545|
|7|0.908|0.488|
|8|0.924|0.489|
|9|0.944|0.468|
|10|0.957|0.440|

The widening training/validation gap indicates overfitting: deeper trees memorise idiosyncrasies in the training rows. A greedy tree repeatedly chooses locally useful splits, which can fit noise and small subgroups rather than patterns that generalise.

Both searches use `StratifiedKFold(n\_splits=5, shuffle=True, random\_state=42)` and F1 scoring on training rows only. Logistic regression searches 5 values of C; best C=100, mean CV F1 **0.507**, standard deviation **0.035**. Random forest searches 3 × 5 × 3 = **45 combinations** and **225 fits**; best parameters are `n\_estimators=100`, `max\_depth=8`, `max\_features=5`, mean CV F1 **0.439**, standard deviation **0.061**. Logistic regression is more consistent across folds here because its CV standard deviation is lower; that makes its expected performance less variable across training subsets.

### Cost-sensitive threshold and held-out test

The threshold sweep tests 0.10–0.90 in 0.05 increments on validation only. The random forest's cheapest validation cost is **INR 53,100 at threshold 0.30**; logistic regression's is **INR 56,400 at threshold 0.20**. The random forest is selected because it has the lower validation cost, not because of its test result. It offers a useful balance of predictive performance and a feature-importance explanation that the retention desk can discuss.

|Model (validation-selected threshold)|TN|FP|FN|TP|Precision|Recall|F1|Test cost|
|-|-:|-:|-:|-:|-:|-:|-:|-:|
|Random forest (0.30)|310|67|29|74|0.525|0.718|0.607|INR 54,900|
|Logistic regression (0.20)|275|102|17|86|0.457|0.835|0.591|INR 51,000|

Reference policy costs on the 480-row test set: no action = **INR 123,600**; offer everyone = **INR 113,100**. The selected random forest costs about 44% of the no-action policy, with recall 0.718 and F1 0.607, meeting all required bars. Logistic regression has a lower test cost, but the selection was already made from validation cost as required.

Top random-forest feature importances:

|Feature|Importance|Business reading|
|-|-:|-|
|`num\_\_support\_calls\_90d`|0.196|More recent support calls are the strongest churn signal.|
|`num\_\_recency\_days`|0.091|A longer time since a successful recharge raises risk.|
|`num\_\_tenure\_months`|0.082|Tenure carries a meaningful relationship with churn.|
|`num\_\_n\_success\_6m`|0.079|Recharge consistency contributes to the prediction.|
|`num\_\_hd\_hours\_per\_week`|0.067|Viewing behaviour also helps distinguish subscribers.|

Logistic-regression coefficient signs: support calls **positive** (+1.075), tenure **negative** (−0.511), failed recharges **positive** (+0.211). These signs are directional associations, not causal claims. The selected pipeline is saved as `outputs/churn\_model.joblib`, reloaded and checked for exactly identical test predictions/probabilities. `outputs/test\_scores.csv` has 480 rows and columns `subscriber\_id`, `churn\_probability`, `churned`.

## Part C — Segments, Spend Model and Revenue at Risk

### K-means and segment profiles

The three clustering features are tenure, weekly hours watched and monthly recharge; all are standardised. Each K-means run uses `n\_init=10`, `random\_state=42`.

|K|Inertia|Silhouette|
|-:|-:|-:|
|2|3,728.2|0.420|
|3|2,813.0|0.346|
|4|2,193.9|0.340|
|5|1,781.1|0.343|
|6|1,502.5|0.344|
|7|1,292.8|0.364|
|8|1,191.4|0.336|

K=4 is selected: the elbow begins to flatten and four groups have interpretable retention actions. Inertia always falls as K rises because adding centroids cannot increase within-cluster squared distance. K=2 has the highest silhouette, but it compresses distinct customer behaviours into only two groups; neither metric alone captures business usefulness.

|Segment ID|Business name|Size|Mean tenure (months)|Mean hours/week|Mean recharge (INR)|Churn rate|Suggested action|
|-:|-|-:|-:|-:|-:|-:|-|
|0|Value Seekers|593|23.58|7.08|301.33|22%|Offer low-cost plan guidance and monitor recharge continuity.|
|1|Engaged Families|543|34.16|22.24|559.73|13%|Encourage suitable add-ons and proactive support.|
|2|Premium|480|34.20|33.64|942.32|11%|Protect high-value relationships with priority support.|
|3|At-Risk|784|6.32|14.85|513.51|33%|Prioritise early-tenure retention outreach.|

Premium is the highest-spend segment; At-Risk has the highest churn rate. Cluster numbers are arbitrary identifiers, not ordered ranks. The new subscriber (tenure 4 months, 15 hours/week, INR 520) is assigned to segment 3 / At-Risk: nearest centroid distance **0.153**, next nearest distance **1.708**. The hand-scaled Euclidean calculation agrees with `kmeans.predict`.

### Collinearity and spend prediction

Correlation matrix:

||Hours|HD hours|Sports hours|Channels|
|-|-:|-:|-:|-:|
|Hours|1.000|0.979|0.947|0.938|
|HD hours|0.979|1.000|0.927|0.921|
|Sports hours|0.947|0.927|1.000|0.891|
|Channels|0.938|0.921|0.891|1.000|

Pairs above absolute correlation 0.9: hours–HD (0.979), hours–sports (0.947), hours–channels (0.938), HD–sports (0.927), HD–channels (0.921). Sports–channels (0.891) is below the threshold.

Among the 1,886 subscribers who stayed, the spend target is `next\_cycle\_recharge\_inr`; the random split gives 1,508 training and 378 test rows. All three pipelines standardise the seven specified features.

|Model|Best alpha|Mean CV R²|Test R²|Test MAE (INR)|Test RMSE (INR)|
|-|-:|-:|-:|-:|-:|
|Linear regression|—|0.9941|0.9930|20.16|24.70|
|Ridge|0.01|0.9941|0.9930|20.16|24.70|
|Lasso|0.1|0.9941|0.9930|20.11|24.65|

Lasso sets `tenure\_months`, `hours\_watched\_per\_week` and `channels\_watched` to exactly zero. When predictors are strongly correlated, several columns can explain nearly the same variation; Lasso can retain one representative and shrink redundant coefficients to zero, so a dropped feature is not necessarily unimportant by itself.

Stability experiment (population standard deviation across five 80% training subsamples, coefficient on standardised weekly viewing hours): Linear regression **1.945**; Ridge(alpha=30) **0.896**. Ridge's smaller spread shows that regularisation stabilises coefficients when correlated predictors compete to explain the same signal; individual linear-regression coefficients should therefore be interpreted cautiously.

### Revenue at risk

For each of the 480 test subscribers, the best Ridge spend model predicts next-cycle recharge, including for subscribers who actually churned. Revenue at risk is `churn\_probability × predicted\_next\_recharge\_inr`. The top 15 rows are written to `outputs/retention\_priority.csv` with columns `subscriber\_id`, `churn\_probability`, `predicted\_next\_recharge\_inr`, `revenue\_at\_risk\_inr`, `segment\_name` and `churned`; their combined revenue at risk is **INR 8,716.53**, and **12 of 15** actually churned. This list is constructed from test subscribers whose outcomes are already known; it illustrates the prioritisation method and is not a forward-looking evaluation.

## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

### Reliable LLM client

`llm\_client.py` builds the Bearer and JSON headers and the required model/messages/temperature/max\_tokens payload. It calls `mock\_llm.post` by default, retries HTTP 429 up to three times with 0.05 × 2ⁿ second backoff, and raises immediately for other non-200 statuses. It prints a warning when `finish\_reason="length"`. `LLM\_MODE=live` switches to `requests.post` and reads the key from `OPENROUTER\_API\_KEY`.

Demonstrations: missing Authorization → **401**; wrong URL → **404**; a 3-token response triggers `finish\_reason="length"`; asking “What is my name?” alone returns “I do not know your name.”; including “My name is Asha.” and an assistant reply in the same message list returns “Your name is Asha.” Thirty simple calls recover from **3** rate limits and make **33** total POST calls.

### Ticket classification

The classifier uses `ChatPromptTemplate.from\_messages` and a pipe chain with a plain Python LLM function and `StrOutputParser` when LangChain is installed. The three system prompts were evaluated on 146 readable tickets; four unreadable `...` rows were excluded.

|Prompt|Valid labels|Accuracy|Correct|
|-|-:|-:|-:|
|Weak|0/146|0.00%|0|
|Strong zero-shot|146/146|84.25%|123|
|Few-shot (13 examples)|146/146|97.26%|142|

Each run recovered **18** rate-limited calls. The four few-shot errors are all ambiguous multi-intent tickets:

|Ticket|Text summary|True label|Predicted|
|-|-|-|-|
|T0041|Recharge succeeded; customer now wants Premium plan|plan\_change|billing|
|T0094|Wants cancellation because picture keeps freezing|cancellation|signal|
|T0110|Does not want cancellation, but has no signal|signal|cancellation|
|T0136|Same no-cancel/no-signal combination, with “Please help”|signal|cancellation|

A production classifier should support multi-label or primary-intent-plus-secondary-intent outputs, and the prompt should explicitly prioritise the customer's requested action over incidental issue keywords. Chain-of-thought prompting is worth its token cost when a task requires multi-step reasoning that must be audited or decomposed. It is unnecessary here because the output is a constrained four-class label and few-shot examples already resolve most ambiguity.

### Validated ticket extraction

`TicketRecord` validates optional subscriber ID, a literal category, urgency 1–5 and a boolean refund flag. Pydantic converts urgency string `"3"` to integer 3; urgency 9 raises `less\_than\_equal`; category `refund` raises `literal\_error`. The LangChain `PydanticOutputParser` is used with formatting instructions in a partial prompt when installed; parsing failures append the bad assistant response and a `VALIDATION ERROR:` user message for up to two retries.

|Outcome|Tickets|
|-|-:|
|Valid first attempt|118|
|Valid after one retry|28|
|Manual review after retries|4|

There were 32 first-attempt failures: 16 invalid JSON (12 wrapped in chatty prose and 4 unreadable tickets) and 16 schema failures (6 urgency values of 7 and 10 invalid categories). **23** rate-limited calls were recovered. Of the 146 valid records, 31 request a refund and 75 have a null subscriber ID. In production, `manual\_review` records go to a human agent with the original ticket and validation errors; the system must not invent missing fields.

### Policy RAG

`chunk\_text(text, size=400, overlap=60)` produces 13 chunks: cancellation 2, plan change 3, recharge/refund 3, retention offers 3, technical support 2. The code builds a Chroma cosine collection with unique IDs and `{source, chunk}` metadata using `ONNXMiniLM\_L6\_V2` when Chroma is available; the execution-environment fallback is deterministic lexical ranking with the same chunk metadata.

On the local Chroma/ONNX MiniLM run, top-3 retrieval found the correct policy file for \*\*12/12\*\* answerable questions. The expected facts were retrieved for \*\*12/12\*\* questions, and the keyword baseline was correct for \*\*9/12\*\*. The answerable cosine similarity range was \*\*0.334–0.637\*\*, while unanswerable similarities were \*\*0.069, -0.047, 0.295, and 0.304\*\*. The rejection threshold was \*\*0.319\*\*, separating the answerable and unanswerable evaluation examples. All \*\*4/4\*\* unanswerable questions received the fallback response.



\*\*Chunk-size comparison:\*\* With chunk size 200 and overlap 30, there were \*\*25 chunks\*\*. The expected fact appeared in the retrieved top-three chunks for \*\*11/12\*\* questions, and \*\*8/12\*\* grounded answers contained the expected fact.

Meaning-based embeddings can connect paraphrases such as “top-up money was deducted” with a recharge-failure policy even when the exact words differ. Keyword matching counts literal overlaps and can miss these paraphrases or overvalue common words; the code's lexical fallback therefore adds explicit paraphrase normalisation and stop-word removal.

**Chunk-size comparison:** with size 200 and overlap 30, there are **25 chunks**. The expected fact appeared in the retrieved top-three chunks for **11/12** answerable questions, and only **8/12** grounded answers contained the expected fact. Smaller chunks split policy clauses and separate conditions from their time limits or exceptions; the retriever can return the right topic but omit the exact detail needed for a complete answer.

### Retention Copilot

`copilot.py` reads tenure and failed-recharge count from SQLite, rebuilds the same Part B feature row, re-scores with the saved model and asserts agreement with the saved priority probability to four decimals. It applies High ≥ 0.40, Medium ≥ 0.20, otherwise Low; reads the segment; retrieves three policy chunks; then validates the returned JSON with `RetentionBrief` and checks subscriber ID, risk band and real policy source.

All **15/15** briefs are valid and consistent. This run produced 14 High and 1 Medium subscriber.

|Risk / condition|Policy action|
|-|-|
|High and at least 3 failed recharges in six months|Auto-renew setup call and 7-day grace extension (instead of discount).|
|Otherwise High and tenure at least 12 months|15% loyalty discount on the next three recharges.|
|Otherwise High|Free add-on pack for 2 months.|
|Medium or Low|No retention offer applies.|

Observed action counts: setup call **4**, 15% discount **4**, free add-on **6**, no offer **1**. Every brief cites `retention\_offers\_policy.txt`. Counts can shift when probabilities near the 0.40 boundary move across the threshold on another library build; the recommendation rule itself is checked against the policy context.

## Limitations and Next Steps

1. The dataset and policy files are synthetic and do not represent real subscriber behaviour, company operations or legal commitments.
2. The model observes one six-month feature window and one April 2026 churn label; temporal drift and repeated monthly retraining are not evaluated.
3. The supplied mock LLM is deterministic and cannot establish the quality, safety or latency of a production hosted model.
4. The top-15 revenue-at-risk list is based on a held-out test set whose outcomes are already known; it is a method demonstration, not a live forecast.
5. The policy rejection threshold has a narrow separation between the closest answerable and unanswerable questions; embedding-model/version changes can move borderline scores.
6. Churn probabilities and segment assignments are decision-support signals, not causal explanations; retention offers should be monitored with controlled experiments before operational rollout.
7. The local execution successfully initialized Chroma cosine retrieval with ONNX MiniLM embeddings. The evaluation used a small synthetic policy-question set, so the measured retrieval performance should not be treated as a production guarantee. The rejection threshold was calibrated on a limited set of answerable and unanswerable examples and requires broader validation before deployment.

