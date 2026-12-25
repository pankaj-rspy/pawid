// Pure rules, with no browser APIs, so they can be tested in Node.

// Similarity cut-offs measured on validation pets with 100 registered animals:
// 0.67 -> about 1% of unregistered pets reach it; 0.53 -> about 20% (artifacts/shipped.json).
export const STRONG = 0.67;
export const POSSIBLE = 0.53;
// Different validation pets never passed 0.83 and no pet's second photo reached 0.97, so above it is the same photo.
export const SAME_PHOTO = 0.97;

export const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);

export const label = (s) => (s >= STRONG ? "strong" : s >= POSSIBLE ? "possible" : "weak");

const best = (pet, emb) => Math.max(...pet.photos.map((p) => dot(p.emb, emb)));

/** Closest lost pets in an area ("" means anywhere), plus close pets whose owners have not reported them. */
export function search(pets, emb, type, area = "", limit = 10) {
  const scored = pets
    .filter((p) => p.type === type && p.photos.length && (!area || p.area === area))
    .map((pet) => ({ pet, score: best(pet, emb) }))
    .sort((a, b) => b.score - a.score);
  return {
    lost: scored.filter((r) => r.pet.lost && r.pet.plan).slice(0, limit),
    alertOwners: scored.filter((r) => !r.pet.lost && r.pet.plan && r.score >= STRONG),
  };
}

/** A pet already registered with this very photo, which suggests a copied listing. */
export const copiedFrom = (pets, emb) =>
  pets.find((p) => p.photos.some((x) => dot(x.emb, emb) >= SAME_PHOTO)) ?? null;

/** Sliding-window limit. Returns the new history, or null when over the limit. */
export function allow(history, now, max = 20, windowMs = 10 * 60 * 1000) {
  const recent = history.filter((t) => now - t < windowMs);
  return recent.length >= max ? null : [...recent, now];
}

// Fees: Stripe Malaysia's listed domestic card rate (3% + RM 1.00) plus subscription billing (0.7%), read 25 Dec 2026.
// The running-cost share is our own assumption. Amounts are in sen (RM 0.01).
export const FEE_RATE = 0.037;
export const FEE_FIXED = 100;
export const RUNNING_RATE = 0.05;

/** Split one payment so that the parts always add up to what was paid. */
export function split(amount) {
  const fee = Math.min(amount, Math.round(amount * FEE_RATE) + FEE_FIXED);
  const running = Math.round((amount - fee) * RUNNING_RATE);
  return { amount, fee, running, rescue: amount - fee - running };
}

export const rm = (sen) => `RM ${(sen / 100).toFixed(2)}`;
