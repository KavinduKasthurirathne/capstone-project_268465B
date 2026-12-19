# Milestone 3: answers to RQ1-RQ4 on the final test

Every number here is quoted from reports/m3_test.md: the final test on blocks 5-6 (days 120-179, 170,505
transactions, 5,822 frauds), scored once at step 15.2 after the `m3-freeze` tag. Each answer applies the decision
rule fixed in docs/M3_PLAN.md before the test blocks were opened: blocks 5-6 together, Policy A (each day's top k by
score) unless stated, k = 100, review cost $5, and 95% day-level paired bootstrap intervals (D18) written as
[lower to upper]. A difference is measurable when its interval excludes 0.

## RQ1: How much does LightGBM improve on the logistic baseline under a daily alert budget, and does the gap match ROC-AUC?

LightGBM is better. With 100 alerts a day its mean daily precision is 0.445 against the baseline's 0.362, a
difference of +0.082 [+0.061 to +0.106] (Wilcoxon p 6.4e-09), and over the 60 days it saves 271,919 dollars against
221,492, a difference of +50,426 [+24,910 to +79,284]. The gain is measurable at every budget and is largest at the
smallest one: +0.198 [+0.149 to +0.248] in precision@30, falling to +0.044 [+0.027 to +0.061] in precision@150. It also
holds at card level (card precision@100 +0.065 [+0.044 to +0.090]). By the rule, the ROC-AUC gap matches the budget
gains: ROC-AUC rises from 0.8274 to 0.8583 and closes 17.9% of the room to a perfect ranking, which is inside the
12.2% to 50.1% that precision@k closes across the four budgets. As a relative change, however, ROC-AUC moves by only
+3.7%, against +22.8% for precision@100 and +115.5% for PR-AUC, so reading the raw ROC-AUC values alone would make the
gain look much smaller than it is at a small budget. The baseline also ages worse: its PR-AUC falls from 0.4208 on
block 4 to 0.1675 on block 6, while LightGBM's goes from 0.5310 to 0.4817.

## RQ2: Does an unsupervised anomaly score (Isolation Forest) add measurable lift?

No. Adding the Isolation Forest score to LightGBM as one more feature makes it slightly worse, not better: precision@100
changes by -0.009 [-0.015 to -0.003] (Wilcoxon p 0.001), and PR-AUC, the second measure, by -0.0094 [-0.0134 to
-0.0054]. Both intervals exclude 0, so the difference is measurable, but it is a loss, so there is no lift. At k = 100
the savings change by -24,236 [-37,048 to -12,143] dollars. The validation month pointed the same way (precision@100 0.585 for
LightGBM against 0.568 with the anomaly score), so this is not a result of the test months alone. The score does carry
information about fraud: used on its own as the ranking, Isolation Forest beats a random ranking by +0.192 [+0.163 to
+0.222] in precision@100 (0.227 against 0.035). On these data it adds nothing that the supervised features do not
already give LightGBM. The experiment does not show why the combined model is slightly worse.

## RQ3: Should alerts be ranked by fraud probability or by expected monetary loss?

By expected loss, when the goal is money saved. With the same LightGBM scores, 100 alerts a day and a $5 review cost,
Policy B (each day's top 100 by calibrated p x amount) saves 459,136 dollars over the 60 days against 271,919 for
Policy A, a difference of +187,217 [+140,557 to +235,159]. The interval is above 0, so by the rule Policy B wins. It
wins by catching larger frauds, not more of them: its precision@100 is lower by -0.137 [-0.163 to -0.114] (0.308
against 0.445). The result holds in every sensitivity setting. At every budget and at friction costs of $0, $5 and $20
per false alert the difference stays above 0 (the smallest lower bound is +105,346, at k = 30 with $20 friction), and
the review cost cannot change it, because at a fixed k both policies send the same number of alerts. The cost values
are assumptions, not industry figures. Policy B depends on calibrated probabilities. The Platt calibrator, fitted on
block 4 only, lowers the Brier score on the test days from 0.0593 (raw score) to 0.0233, though it expects 6,269.9
frauds where 5,822 occurred, so it overstates the risk somewhat. Policy C, which has no daily cap, saves more (621,690
at review $5 and friction $0), but it sends 458.5 alerts a day on average (272-665), far above any of the budgets. It
shows what the savings would be without the cap; it is not an option for a team that can review 100 alerts a day.

## RQ4: How fast does a frozen model decay, and how much does retraining recover?

The frozen LightGBM (fitted once on days 0-82) drops between the validation month and the first test month and does
not drop further in the second. Precision@100 goes 0.585 -> 0.429 -> 0.460 over blocks 4, 5 and 6; as a share of the
best precision possible in each month (which allows for each month's fraud rate) it goes 59.9% -> 49.2% -> 51.7%; and
PR-AUC goes 0.5310 -> 0.4593 -> 0.4817. These month-to-month changes compare different transactions, so they have no
interval and only describe the trend. Retraining before each test month, on every labelled day up to the 7-day gap
(days 0-112 for block 5, days 0-142 for block 6), recovers performance. On the same blocks 5-6 rows, retrained - frozen
precision@100 is +0.052 [+0.041 to +0.063] (Wilcoxon p 9.3e-10) and PR-AUC +0.0601 [+0.0490 to +0.0717]. Both
intervals are above 0, so by the rule retraining recovers performance, and the savings at k = 100 change by +112,171 [+86,916 to
+136,726] dollars. Again only as a description, the retrained model reaches 54.2% and 58.4% of the ceiling in
blocks 5 and 6, close to but below the frozen model's 59.9% on block 4. Two drift signals gave little warning of the
drop. The PSI of the frozen model's score against block 4 was 0.0049 in block 5 and 0.0079 in block 6, well under the
0.1 rule of thumb for a small shift. Dropping the 277 features that had already shifted inside the training window (the
stability screen) did not help precision@100 (-0.013 [-0.024 to -0.002] in block 6).
