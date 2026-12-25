# PawID: a pet safety membership that funds rescues

*Your pet's photos help bring them home. Your membership helps feed the ones still waiting for a home.*

## The problem

A "Donate" button asks people to pay for someone else's animal when nothing has prompted them to act. Pet owners already have a reason to spend a little: keeping their own pet safe. PawID turns that reason into funding for shelters and independent rescuers.

## What it does

1. **Register.** An owner adds up to four photos of their dog or cat. The browser turns each into 384 numbers, a fingerprint.
2. **Report.** If the pet goes missing, the owner marks it missing.
3. **Match.** Someone who finds an animal takes one photo. PawID ranks the missing pets by likeness and labels each match strong, possible or unlikely. If the photo closely matches a member's pet that isn't reported missing, that owner gets an alert.
4. **Fund.** What remains of each membership after costs goes to rescues, and a ledger in the app shows the split of every payment.

Finders never pay or sign in. Their photo stays on their device. **To try it, open the demo and tap an example photo,** or use your own.

**What is simulated:** checkout and payouts; no money moves. The demo keeps pets and messages in one browser. A live service would add a small shared database. Example pets are openly licensed Wikimedia Commons photos, credited in the app; no competition photos appear.

## Model

We start from DINOv2-small, an openly licensed (Apache-2.0) image model, and train it to place two photos of the same pet close together and different pets of the same species far apart. We then compress it from 87 MB to 24 MB, so it runs inside an ordinary web page. After the first load, a search took about 0.4 seconds on our laptop.

## Data

PetFinder.my's starter data has a useful property: many listings hold several photos of one animal, which gives "same pet" labels for free. We kept listings of one dog or cat with at least two photos. We also removed near-identical images, because a reposted photo would make matching look easier than it is. That left 7,999 pets and 34,550 photos.

## Validation

Results are easy to inflate here, so we tried to catch ourselves:

- **Split by rescuer.** Everything one rescuer posted falls in one split, so no test home was seen in training.
- **Backgrounds.** Listing photos often share a room. With the animal hidden, the pretrained model still ranked the right pet first about 23% of the time from the background alone. We therefore crop to the animal, and report separately the third of pets whose two backgrounds differ most.
- **One final test.** The test rescuers were scored once, after every choice was made.

**Final test: 956 pets from unseen rescuers**

| | Right pet first | In top 10 |
|---|---|---|
| Pretrained model | 56.4% | 80.0% |
| **PawID** | **71.4%** (95% range 67.7 to 74.8) | **91.5%** |

On validation pets whose backgrounds changed most, training raised first-place matches from 32.2% to 50.5%.

**Area matters.** With 100 registered pets of that species, the right one is first 82.8% of the time and in the top 10 97.7%. That is why the app asks where the animal was found.

**Pets that aren't registered.** Most found animals won't be. We set the "strong" label so that about 1% of unregistered pets would trigger it among 100 registered pets; on the test it was 0.6%. It is strict: only 42.9% of right pets reach it, so the app always shows the shortlist.

**Real time gaps.** Listing photos are usually taken close together. We collected 31 pets photographed a median of 551 days apart and hid each among about 300 others of its species. The shipped model put the right pet first for 23 of 31 and in the top 10 for 28. The sample is small, and mostly cats.

**What didn't work.** We expected training on swapped backgrounds to help. It made no measurable difference to real scene changes, so we dropped it.

**Where it fails.** Cats (65.1% first) are harder than dogs (76.5%), and plain black coats are among the hardest. Two of the worst misses in the time-gap test were kittens matched to their adult photos.

## Who pays, and what rescues receive

Membership is RM 36, RM 60 or RM 120 a year, and every amount gives the same protection. US lost-pet services already charge yearly memberships, but we have not tested whether Malaysian owners would pay.

Yearly billing is deliberate. At Stripe Malaysia's listed rates, twelve payments of RM 5 lose RM 14.28 to fees; one of RM 60 loses RM 3.22. With 5% kept for running costs, **RM 53.94 of every RM 60 reaches rescues.**

## Cost per 1,000 active users

| Per year | Amount |
|---|---|
| AI inference | RM 0: runs on the user's device |
| Demo hosting (static files, free plan) | RM 0 |
| Shared database, if the free plan is outgrown | About RM 250 (US$60) |

| Members per 1,000 users | Paid | To rescues |
|---|---|---|
| 7 (0.7%) | RM 420 | RM 378 |
| 14 (1.4%) | RM 840 | RM 755 |
| 21 (2.1%) | RM 1,260 | RM 1,133 |

The rates are assumptions, guided by RevenueCat's 2026 app benchmarks: 2.1% for freemium apps and 1.4% for India and Southeast Asia. Because inference costs nothing, costs barely rise with users. The paid database plan is covered by the 5% share from 89 members.

## Preventing abuse

- **False claims.** Anyone contacting an owner must first answer the owner's private question about the pet.
- **Copied listings.** A photo already registered to another pet is rejected.
- **Spam.** Searches are limited to 20 every ten minutes.
- **Payouts.** In a live service, only verified shelters and rescuers could be paid. This is not built.

A live service must enforce these limits on a server; the demo enforces them in the browser.

## Limitations

- A match is a suggestion, never proof. PawID complements a microchip.
- Free photo matching exists in the US, so the case for paying rests partly on funding rescues.
- Dirty, injured or night-time photos are untested.

## Links

- Live demo: https://pankaj-rspy.github.io/pawid/
- Kaggle notebook: [TODO]
- Code (MIT): https://github.com/pankaj-rspy/pawid
- Video: [TODO]
