import assert from "node:assert/strict";
import test from "node:test";
import { allow, copiedFrom, label, search, split } from "../core.js";

const pet = (id, emb, o = {}) => ({ id, type: 1, lost: true, plan: 500, photos: [{ emb }], ...o });

test("search ranks by best photo and keeps species, status and membership apart", () => {
  const pets = [
    pet("far", [0, 1]),
    pet("near", [0, 1], { photos: [{ emb: [0, 1] }, { emb: [1, 0] }] }),
    pet("cat", [1, 0], { type: 2 }),
    pet("home", [1, 0], { lost: false }),
    pet("unpaid", [1, 0], { plan: 0 }),
  ];
  const r = search(pets, [1, 0], 1);
  assert.deepEqual(r.lost.map((x) => x.pet.id), ["near", "far"]);
  assert.deepEqual(r.alertOwners.map((x) => x.pet.id), ["home"]);
});

test("area narrows the search, and empty means anywhere", () => {
  const pets = [pet("here", [0, 1], { area: "Johor" }), pet("there", [1, 0], { area: "Penang" })];
  assert.deepEqual(search(pets, [1, 0], 1, "Johor").lost.map((x) => x.pet.id), ["here"]);
  assert.equal(search(pets, [1, 0], 1).lost.length, 2);
});

test("labels follow the measured cut-offs", () => {
  assert.deepEqual([0.67, 0.53, 0.52].map(label), ["strong", "possible", "weak"]);
});

test("copied photos are caught", () => {
  assert.equal(copiedFrom([pet("a", [1, 0])], [0.99, 0.1]).id, "a");
  assert.equal(copiedFrom([pet("a", [1, 0])], [0.9, 0.4]), null);
});

test("rate limit blocks, then recovers", () => {
  let h = [];
  for (let i = 0; i < 20; i++) h = allow(h, i);
  assert.equal(allow(h, 30), null);
  assert.equal(allow(h, 10 * 60 * 1000 + 20).length, 1);
});

test("every sen is accounted for", () => {
  for (let a = 0; a <= 5000; a++) {
    const s = split(a);
    assert.equal(s.fee + s.running + s.rescue, a);
    assert.ok(s.rescue >= 0 && s.running >= 0);
  }
  assert.deepEqual(split(6000), { amount: 6000, fee: 322, running: 284, rescue: 5394 });
});
