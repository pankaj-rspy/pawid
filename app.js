import { allow, copiedFrom, label, rm, search, split } from "./core.js";
import { Cropper } from "./cropper.js";
import { fingerprint, loadModel, scaled } from "./model.js";

const $ = (s, root = document) => root.querySelector(s);
const KEY = "pawid-v1";
const blank = () => ({ pets: [], messages: [], ledger: [], searches: [] });
let state = blank();
try {
  state = { ...blank(), ...JSON.parse(localStorage.getItem(KEY) ?? "{}") };
} catch (e) {
  console.error("Saved data could not be read", e);
}

/** Apply a change only if it can also be saved. */
function commit(change) {
  const next = structuredClone(state);
  change(next);
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    throw new Error("This browser's storage is full. Remove a pet and try again.");
  }
  state = next;
  render();
}

// Text always goes in as text, never as HTML.
function el(tag, props = {}, ...kids) {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids.filter((k) => k != null));
  return n;
}
const button = (text, onclick, className = "plain") =>
  el("button", { type: "button", onclick, className }, text);

const AREAS = ["Johor", "Kedah", "Kelantan", "Kuala Lumpur", "Labuan", "Melaka", "Negeri Sembilan", "Pahang", "Penang", "Perak", "Perlis", "Putrajaya", "Sabah", "Sarawak", "Selangor", "Terengganu"];
for (const s of document.querySelectorAll("select[name=area]")) s.append(...AREAS.map((a) => el("option", { value: a }, a)));

let examples = [];
async function toCanvas(src) {
  const img = new Image();
  img.src = src;
  await img.decode();
  const c = document.createElement("canvas");
  c.width = c.height = img.naturalWidth;
  c.getContext("2d").drawImage(img, 0, 0);
  return c;
}
/** Example pets, fingerprinted on first use by the same model as everything else. */
async function examplePets(type) {
  const wanted = examples.filter((x) => x.type === type);
  for (const x of wanted) x.emb ??= await fingerprint(await toCanvas(x.registered.src));
  return wanted.map((x) => ({
    id: x.id, name: x.name, area: x.area, type, lost: true, plan: 1, example: true,
    question: "What colour is the collar?", photos: [{ src: x.registered.src, emb: x.emb }],
  }));
}

const LABEL = { strong: "Strong match", possible: "Possible match", weak: "Unlikely match" };
const thumb = (canvas) => scaled(canvas, 280).toDataURL("image/jpeg", 0.8);

function show() {
  const id = ["found", "mine", "fund", "credits"].find((x) => `#${x}` === location.hash) ?? "found";
  for (const s of document.querySelectorAll("main > section")) s.hidden = s.id !== id;
  for (const a of document.querySelectorAll("nav a"))
    a.hash === `#${id}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
}

function say(form, text, error = false) {
  const s = $(".status", form);
  s.textContent = text;
  s.classList.toggle("error", error);
}

/** Wire a form with a photo: preview, crop, then `done(formData, canvas)`. */
function photoForm(form, done) {
  const cropper = new Cropper($(".crop", form));
  form.photo.addEventListener("change", async () => {
    say(form, "");
    if (!form.photo.files[0]) return cropper.close();
    try {
      await cropper.open(form.photo.files[0]);
      loadModel().catch(() => {}); // start early; errors surface on submit
    } catch {
      cropper.close();
      form.photo.value = "";
      say(form, "That file couldn't be opened as a photo. Try a JPG or PNG.", true);
    }
  });
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!cropper.img) return;
    const b = $("button", form);
    b.disabled = true;
    say(form, "Reading the photo. The first time takes longer while the 24 MB model downloads.");
    try {
      const message = await done(new FormData(form), cropper.result());
      form.reset();
      cropper.close();
      say(form, message ?? "");
    } catch (err) {
      console.error(err);
      say(form, err.message?.length < 160 ? err.message : "Something went wrong. Please try again.", true);
    } finally {
      b.disabled = false;
    }
  });
}

const findOwner = (data, canvas) => searchFor(canvas, Number(data.get("type")), data.get("area"));
photoForm($("#foundForm"), findOwner);

async function searchFor(canvas, type, area) {
  const searches = allow(state.searches, Date.now());
  if (!searches) throw new Error("Too many searches. Please wait ten minutes and try again.");
  const emb = await fingerprint(canvas);
  const { lost, alertOwners } = search([...state.pets, ...(await examplePets(type))], emb, type, area);
  commit((s) => {
    s.searches = searches;
    for (const { pet } of alertOwners)
      s.messages.push({ pet: pet.id, at: Date.now(), alert: true });
  });
  const near = lost.filter((r) => label(r.score) !== "weak");
  const box = $("#results");
  box.replaceChildren(
    el("h2", { tabIndex: -1 }, near.length ? "Could it be one of these?" : lost.length ? "No clear match, but check these" : "No match yet"),
    el("p", {}, near.length
      ? "Look closely at markings before you contact anyone. The computer can be wrong."
      : `${lost.length ? "The right pet can still be in this list, so look at each one." : `No missing ${type === 1 ? "dogs" : "cats"} are listed${area ? ` in ${area}. Try searching anywhere` : " here"}.`} A vet can also check for a microchip, and nearby shelters may know the owner.`),
  );
  if (alertOwners.length)
    box.append(el("p", { className: "empty" }, "This also looks like a registered pet that hasn't been reported missing. We've alerted the owner."));
  if (lost.length)
    box.append(el("ul", { className: "cards" }, ...lost.map(({ pet, score }) =>
      el("li", { className: "card" },
        el("img", { src: pet.photos[0].src, alt: `Photo of ${pet.name}` }),
        el("h3", {}, pet.name),
        el("p", {}, `${pet.area ?? "Area not given"}${pet.example ? " (example)" : ""}`),
        el("p", { className: `tag ${label(score)}` }, LABEL[label(score)]),
        button("Contact owner", () => contact(pet), label(score) === "weak" ? "plain" : "")))));
  $("h2", box).focus();
}

photoForm($("#petForm"), async (data, canvas) => {
  const emb = await fingerprint(canvas);
  if (copiedFrom(state.pets, emb))
    throw new Error("This photo is already registered to a pet. Use a different photo.");
  const name = data.get("name").trim();
  const question = data.get("question").trim();
  if (!name || !question) throw new Error("Please fill in the name and the question.");
  const pet = {
    id: crypto.randomUUID(), name, question, area: data.get("area"), type: Number(data.get("type")),
    lost: false, plan: 0, photos: [{ src: thumb(canvas), emb }],
  };
  commit((s) => s.pets.push(pet));
  $("#pets").scrollIntoView();
  return `${name} is saved. Start a membership to switch on matching.`;
});

function ask(dialog) {
  return new Promise((resolve) => {
    dialog.returnValue = "cancel";
    dialog.addEventListener("close", () => resolve(dialog.returnValue), { once: true });
    dialog.showModal();
  });
}

async function contact(pet) {
  const d = $("#contact");
  $("form", d).reset();
  $("h2", d).textContent = `Contact ${pet.name}'s owner`;
  $(".question", d).textContent = pet.question;
  if ((await ask(d)) !== "send") return;
  const sent = (text) => {
    const p = el("p", { className: "empty", role: "status" }, text);
    $("#results").prepend(p);
    p.scrollIntoView({ block: "center" });
  };
  if (pet.example) return sent(`${pet.name} is an example, so nothing was sent. For a pet you register, the message appears under My pets.`);
  const f = new FormData($("form", d));
  commit((s) => s.messages.push({
    pet: pet.id, at: Date.now(), answer: f.get("answer").trim(), text: f.get("text").trim(),
  }));
  sent(`Sent to ${pet.name}'s owner. In this demo, it appears under My pets.`);
}

async function join(pet) {
  const d = $("#join");
  const form = $("form", d);
  const update = () => ($(".share", d).textContent = rm(split(Number(form.plan.value)).rescue));
  form.onchange = update;
  form.reset();
  update();
  $("h2", d).textContent = `Protect ${pet.name}`;
  if ((await ask(d)) !== "pay") return;
  const amount = Number(form.plan.value);
  commit((s) => {
    s.pets.find((p) => p.id === pet.id).plan = amount;
    s.ledger.push({ pet: pet.name, at: Date.now(), ...split(amount) });
  });
}

const edit = (id, fn) => commit((s) => fn(s.pets.find((p) => p.id === id)));

async function addPhoto(pet, input, card) {
  const note = $(".note", card);
  try {
    note.textContent = "Reading the photo…";
    const root = $("#petForm .crop").cloneNode(true);
    const c = new Cropper(root);
    await c.open(input.files[0]);
    const canvas = c.result();
    const emb = await fingerprint(canvas);
    if (copiedFrom(state.pets, emb)) throw new Error("That photo is already registered.");
    edit(pet.id, (p) => p.photos.push({ src: thumb(canvas), emb }));
  } catch (e) {
    note.textContent = e.message?.length < 160 ? e.message : "That photo couldn't be read.";
  }
}

function petCard(pet) {
  const messages = state.messages.filter((m) => m.pet === pet.id);
  const n = pet.photos.length;
  const file = el("input", { type: "file", accept: "image/*" });
  const card = el("li", { className: `card${pet.lost ? " lost" : ""}` },
    el("img", { src: pet.photos[0].src, alt: `Photo of ${pet.name}` }),
    el("h3", {}, pet.lost ? `Missing: ${pet.name}` : pet.name),
    el("p", {}, `${n} photo${n > 1 ? "s" : ""}. ${pet.plan ? `Member, ${rm(pet.plan)} a year.` : "Matching is off."}`),
    ...messages.map((m) => el("p", { className: "msg" }, m.alert
      ? `Someone found a pet that looks like ${pet.name}. If ${pet.name} isn't home, report them missing.`
      : `Answer to your question: ${m.answer}\n${m.text}`)),
    el("p", { className: "note hint", role: "status" }),
    el("div", { className: "row" },
      pet.plan
        ? button(pet.lost ? `${pet.name} is home` : "Report missing", () => edit(pet.id, (p) => (p.lost = !p.lost)), pet.lost ? "plain" : "")
        : button("Start membership", () => join(pet), ""),
      n < 4 ? el("label", { className: "add" }, "Add photo", file) : null,
      button("Remove", (e) => {
        // Two clicks, so a slip doesn't delete a pet.
        if (e.target.dataset.sure)
          commit((s) => {
            s.pets = s.pets.filter((p) => p.id !== pet.id);
            s.messages = s.messages.filter((m) => m.pet !== pet.id);
          });
        else {
          e.target.dataset.sure = 1;
          e.target.textContent = "Remove for good?";
        }
      })));
  file.addEventListener("change", () => file.files[0] && addPhoto(pet, file, card));
  return card;
}

function render() {
  $("#pets").replaceChildren(state.pets.length
    ? el("ul", { className: "cards" }, ...state.pets.map(petCard))
    : el("p", { className: "empty" }, "No pets yet. Register one below. Two or more photos from different days work best."));
  const sum = (k) => state.ledger.reduce((s, x) => s + x[k], 0);
  $("#totals").replaceChildren(...[
    ["Paid by members", "amount"], ["Payment fees", "fee"], ["Running costs", "running"], ["For rescues", "rescue"],
  ].flatMap(([t, k]) => {
    const className = k === "rescue" ? "big" : "";
    return [el("dt", { className }, t), el("dd", { className }, rm(sum(k)))];
  }));
  $("#ledger").replaceChildren(state.ledger.length
    ? el("table", {},
        el("thead", {}, el("tr", {}, el("th", {}, "Membership"), el("th", { className: "n" }, "Paid"), el("th", { className: "n" }, "For rescues"))),
        el("tbody", {}, ...state.ledger.toReversed().map((x) =>
          el("tr", {}, el("td", {}, x.pet), el("td", { className: "n" }, rm(x.amount)), el("td", { className: "n" }, rm(x.rescue))))))
    : el("p", { className: "empty" }, "No payments yet. Start a membership under My pets to see one here."));
}

async function loadExamples() {
  const r = await fetch("examples/examples.json");
  if (!r.ok) throw new Error(`Examples: ${r.status}`);
  examples = await r.json();
  const buttons = examples.map((x) => {
    const b = button("", async () => {
      const all = document.querySelectorAll(".samples button");
      all.forEach((y) => (y.disabled = true));
      $("#results").replaceChildren(el("p", { role: "status" }, "Reading the photo. The first time takes longer while the 24 MB model downloads."));
      try {
        await searchFor(await toCanvas(x.found.src), x.type, "");
      } catch (e) {
        console.error(e);
        $("#results").replaceChildren(el("p", { className: "status error", role: "alert" }, e.message?.length < 160 ? e.message : "Something went wrong. Please try again."));
      } finally {
        all.forEach((y) => (y.disabled = false));
      }
    }, "");
    b.append(el("img", { src: x.found.src, alt: `Search with an example ${x.type === 1 ? "dog" : "cat"} photo` }));
    return b;
  });
  $(".samples").append(...buttons);
  $("#creditList").append(...examples.flatMap((x) => [x.registered, x.found]).map((c) =>
    el("li", {}, el("a", { href: c.page }, c.title), `, by ${c.author}, `,
      c.licenceUrl ? el("a", { href: c.licenceUrl }, c.licence) : c.licence)));
}
loadExamples().catch((e) => {
  console.error(e);
  $("#try").hidden = true;
});

addEventListener("hashchange", () => { show(); scrollTo(0, 0); });
render();
show();
