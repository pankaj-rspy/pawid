# PetFinder.my - AI Fur Good: brief

Source: Kaggle overview, data and rules pages, read 2026-12-24.

## What it is
A product hackathon with no leaderboard. Build a working digital fundraising system with real ML in it.
Deadline **2027-02-28 23:59 UTC**. The demo must stay online through judging (winners expected 2027-04-30).

## Deliverables
- Kaggle Writeup, max 1,500 words; one submission per team, max 5 people
- Public Kaggle notebook that runs end to end
- Live demo that judges can test on new inputs, plus a public GitHub repo
- YouTube video, max 3 minutes; cover image and screenshots
- Hosting + inference cost per 1,000 active users against expected funds raised

## Scoring
| Category | Weight |
|---|---|
| Data science and modelling | 30 |
| Impact and viability | 30 |
| Functionality and UX | 20 |
| Operating cost and margin | 10 |
| Writeup and video | 10 |

Judges cut to a Top 100 **from the videos alone**, then score the rubric.
Prizes: $20k / $10k / $5k, plus $5k each for Budget Deployment, Community Engagement and Premium Feature.
A team can win a main prize and a category award.

## Hard rules
- Never scrape or send automated requests to PetFinder.my. This disqualifies the entry.
- Digital only: no merchandise or logistics. Payments are simulated.
- Competition data is non-commercial and must not be redistributed: **no dataset photos in the demo or repo**.
- Winning code must be under an OSI licence; docs CC BY 4.0. Check the licence of every model we use.

## Field so far
Read 8 public GitHub READMEs (a sample; there are 226 teams). Seven estimate how long a pet will
wait for adoption and use that to steer donations. None mentions lost pets or matching photos of the same pet.

## Proposed concept: PawID
Owners pay a small membership to register their pet's photos. If the pet goes missing, a finder's photo is
matched against registered pets, on the finder's device. Membership money funds rescues.

- **Who pays:** owners, for their own pet's safety, rather than out of charity. Target: Premium Feature + main track.
- **Real ML:** the model is the product. Several photos per PetID give same-pet labels for free.
- **Cost:** a small ONNX model in the browser and static hosting.

### Risks to test first
1. Photos in one listing are often from one session, so a model can match the *background*. The
   same-rescuer metric checks this; masking out the background is the next control.
2. Near-duplicate photos inflate results. Remove them before reporting numbers.
3. Listing photos are not lost-pet photos. We need a small set of our own later photos to check.
4. Petco Love Lost already offers photo matching for free in the US. Malaysian availability is unchecked, so willingness to pay is an assumption that needs evidence.

**Go/no-go:** if a pretrained embedding does not clearly beat the colour baseline and chance among
same-rescuer pets with backgrounds masked, change the concept.
