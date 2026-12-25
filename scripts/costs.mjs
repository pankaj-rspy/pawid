// Yearly funds and running cost per 1,000 active users, using the app's own split().
import { split } from "../app/core.js";
const PRICE = 6000, USERS = 1000, USD = 4.17;
const { fee, running, rescue } = split(PRICE);
const rm = (x) => x.toFixed(0).padStart(6);
console.log(`One RM 60 membership: fees RM ${fee / 100}, running RM ${running / 100}, rescues RM ${rescue / 100}`);
const monthly = split(500);
console.log(`Same RM 60 as 12 x RM 5: fees RM ${(12 * monthly.fee) / 100}, rescues RM ${(12 * monthly.rescue) / 100}`);
for (const [name, rate] of [["low 0.7%", 0.007], ["middle 1.4%", 0.014], ["high 2.1%", 0.021], ["top quartile 4.5%", 0.045]]) {
  const n = USERS * rate;
  console.log(name.padEnd(18), "members", rm(n), "| paid RM", rm((n * PRICE) / 100), "| rescues RM", rm((n * rescue) / 100), "| running share RM", rm((n * running) / 100));
}
console.log(`Free hosting: RM 0. Paid Workers plan: US$60 a year = RM ${60 * USD}; covered by the running share from ${Math.ceil((60 * USD * 100) / running)} members.`);
