# Results log

All numbers are on **validation** rescuers (24 Dec 2026). The test split has not been used.
Each query pet is searched among all 1,196 registered pets of its species.

| Correct pet found | Pretrained, top 1 | Trained, top 1 | Pretrained, top 10 | Trained, top 10 |
|---|---|---|---|---|
| All pets | 56.4% | 70.0% | 80.0% | 90.1% |
| Animal pasted onto another background | 46.6% | 66.6% | 71.1% | 88.4% |
| Real scene change (388 pets) | 32.0% | 48.7% | 64.9% | 82.0% |
| Whole photo, not cropped to the animal | 52.3% | 63.0% | 75.3% | 86.4% |
| Dogs | 65.7% | 75.4% | 86.5% | 91.5% |
| Cats | 41.4% | 61.2% | 69.5% | 87.9% |

- Hit rate at 1% false alerts: 10.1% before, 24.8% after. Show a shortlist; never claim a certain match.
- Browser model (int8 ONNX, 24.1 MB): 69.6% top 1 and 89.8% top 10, about 83 ms per photo on 8 laptop CPU threads.
- "Real scene change" is the third of pets whose two backgrounds look least alike to the pretrained model.
- The colour baseline is in `artifacts/gonogo.json`; it used slightly different crops, so compare it only roughly.

## Caveats
- Accuracy falls as more pets register. Report it against gallery size.
- Listing photos are often from the same period; real lost pets change more.
- Some listings show several animals or collages despite Quantity = 1.

## Ablation: does background swapping help?

Top 1, same training otherwise (one seed each):

| Validation test | Without swapping | With swapping |
|---|---|---|
| All pets, cropped | 71.5% | 70.0% |
| Real scene change (388 pets) | 47.7% | 48.7% |
| Whole photo | 67.1% | 63.0% |
| Animal pasted onto another background | 51.3% | 66.6% |

**The gain comes from fine-tuning, not from background swapping.** On real scene changes the 1-point gap is
4 pets, well within noise. Swapping only clearly helps on pasted images, which partly rewards having trained on
pasted images. The swapped model stays the working version until photos of the same pets taken months apart can
decide between the two.

## Certainty and failure cases (`pawid.analysis`, 25 Dec 2026)

95% ranges come from a bootstrap over rescuers; they do not cover training randomness (one seed each).

| Top 1 gap | All pets | Real scene change |
|---|---|---|
| Trained minus pretrained | +13.5 (10.9 to 17.8) | +16.8 (12.4 to 22.4) |
| With minus without background swapping | -1.5 (-3.7 to 0.8) | +1.0 (-3.4 to 6.0) |

| Registered pets of that species | Top 1 | Top 10 |
|---|---|---|
| 10 | 95.0% | 100% |
| 30 | 90.2% | 99.2% |
| 100 | 83.0% | 97.6% |
| 300 | 75.5% | 93.2% |

Hardest groups, top 1: cats 61.2%, plain black coats 61.6%. Narrowing a search by area keeps the list of
registered pets short, which helps more than any model change tried so far.

## Lost-pet test and model choice (25 Dec 2026)

31 pets from Wikimedia Commons, photographed a median of 551 days apart, searched among 307 dogs or 324 cats.
Pairs were picked by eye before scoring, and the decision rule was fixed first.

| Model | Right pet first | In top 10 |
|---|---|---|
| Pretrained | 17 of 31 | 26 of 31 |
| **Trained, no background swapping (chosen)** | **24 of 31** | **28 of 31** |
| Trained with background swapping | 21 of 31 | 27 of 31 |

Limits: 31 pets is few; 24 are cats; the photos are better than phone snaps, and look different from the listing
photos used as decoys, which may make the search easier. The two worst misses (ranks 39 and 40) were kittens matched to their adult photos.


## Final test score (Kaggle version 3, 25 Dec 2026)

Scored once on rescuers never used for training or choices. 956 pets; each query is searched among all test pets of its species.

| Model | Top 1 (95% range) | Top 10 | Dogs top 1 | Cats top 1 |
|---|---|---|---|---|
| Pretrained | 56.4% (52.2 to 60.3) | 80.0% | 64.7% | 46.0% |
| **PawID** | **71.4% (67.7 to 74.8)** | **91.5%** | 76.5% | 65.1% |

By number of registered pets of that species, top 1 / top 10: 10: 95.0 / 100%, 30: 89.9 / 99.4%, 100: 82.8 / 97.7%, 300: 75.1 / 93.7%.

Alerts with 100 registered pets, cut-offs set on validation: "strong" aimed at 1% false alerts and gave 0.6% on test,
catching 42.9% of right pets; "possible" aimed at 20%, gave 17.7%, catching 72.8%.

## The model file the app ships (`pawid.shipped`)

This is that Kaggle model compressed to 24 MB (int8), checked on the laptop.

- Validation: 70.2% top 1, 91.5% top 10 (uncompressed: 71.3% and 91.0%).
- App labels, set on validation with this file: strong 0.67, possible 0.53. No two different pets passed 0.83.
- Lost-pet test: right pet first for **23 of 31**, top 10 for **28 of 31**. The label was "strong" for 8 and at least
  "possible" for 21, so the app shows weak matches too instead of hiding them.
- The 24 of 31 above came from an earlier training run of the same recipe; quote 23 of 31, the shipped file.

## Costs and funds (`node scripts/costs.mjs`, sources read 25 Dec 2026)

- Fees: Stripe Malaysia lists 3% + RM 1.00 for local cards, plus 0.7% for subscriptions.
- One RM 60 yearly payment loses RM 3.22 to fees. Twelve RM 5 payments lose RM 14.28, so memberships are yearly.
- Hosting: Cloudflare Pages serves static files free, with files up to 25 MiB (the model is 24 MB). Matching runs on the phone.
- A shared registry is not built. Cloudflare D1's free plan lists 5 million rows read and 100,000 written a day; the paid Workers plan starts at US$5 a month.
- Conversion benchmarks: RevenueCat 2026 reports 2.1% for freemium apps after 35 days and 1.4% for India and Southeast Asia.
  These are per install and not for pet apps, so our cases are assumptions.

| Per 1,000 active users a year | Members | Paid | To rescues |
|---|---|---|---|
| Low, 0.7% | 7 | RM 420 | RM 378 |
| Middle, 1.4% | 14 | RM 840 | RM 755 |
| High, 2.1% | 21 | RM 1,260 | RM 1,133 |

Weak point: this is modest money per user, and the 5% running share only covers a US$5 a month plan from 89 members.
RevenueCat's median first-year renewal for annual plans is 28%, so income falls without new members.
