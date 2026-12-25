// Lengths the way the page of the Độ Sâu app works them out, with its own code. One photo a line comes in as JSON:
// { room: what the app's server answered, ends: [[place, place], …], true: [metres, …], known: [[which lengths are known], …] }.
// Out goes, also a line for each: the lengths found for each entry of `known`. A line { room, places: [place, …] } is answered with the depths there.
import { createInterface } from "node:readline";
import { Room } from "../../do-sau/do_sau/static/room.js";

for await (const line of createInterface({ input: process.stdin })) {
  const job = JSON.parse(line), room = new Room(job.room);
  if (job.places) {
    console.log(JSON.stringify(job.places.map((place) => Number(room.depth(place).toPrecision(6)))));
    continue;
  }
  // The depth of a place doesn't depend on what is known, so it is looked up once.
  const at = new Map(job.ends.flat().map((place) => [place.join(), room.depth(place)]));
  room.depth = (place) => at.get(place.join());
  const found = job.known.map((some) => {
    room.learn(some.map((i) => ({ ends: job.ends[i], true: job.true[i] })));
    return job.ends.map((ends) => Number(room.length(ends).toPrecision(6)));
  });
  console.log(JSON.stringify(found));
}
