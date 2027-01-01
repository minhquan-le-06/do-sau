// Runs the browser's drawing code in Node, for test_do_sau_web.py. Reads and writes raw arrays in the folder it is given.
import { readFileSync, writeFileSync } from "node:fs";
import { behind } from "../do_sau/static/behind.js";
import * as imaging from "../do_sau/static/imaging.js";
import { backOf } from "../do_sau/static/pick.js";
import { airOf, distanceTo, fogBegins, groundPlane, hidingPlace } from "../do_sau/static/places.js";

const folder = process.argv[2];
const { small, photo, focuses, cutouts, strength, short } = JSON.parse(readFileSync(`${folder}/sizes.json`));
const bytes = (name) => readFileSync(`${folder}/${name}`);
const floats = (name) => new Float32Array(new Uint8Array(bytes(name)).buffer);
const write = (name, array) => writeFileSync(`${folder}/${name}`, new Uint8Array(array.buffer, array.byteOffset, array.byteLength));

const [width, height] = photo;
const pixels = new Uint8ClampedArray(bytes("photo"));
const input = imaging.modelInput({ data: pixels, width, height }, short);
write("input", input.values);
const depth = imaging.fitToPhoto({ data: imaging.normalise(floats("raw")), width: small[0], height: small[1] }, width, height);
write("depth", depth);
write("settled", imaging.settle({ data: floats("fine"), width: 180, height: 140 }, { data: floats("raw"), width: small[0], height: small[1] }).data);
write("spread", imaging.spread(floats("twig")));
writeFileSync(`${folder}/subject.json`, JSON.stringify(imaging.subjectDepth({ width, height, data: new Uint8Array(bytes("subject")) })));
write("cut", imaging.cut(depth, width, height));
write("relief", imaging.relief(depth, width, height));
for (const palette of Object.keys(imaging.PALETTES)) write(`map-${palette}`, imaging.drawMap(depth, width, height, palette, 0));
write("map-lines", imaging.drawMap(depth, width, height, "haido", 20));
const plate = behind(new Uint8ClampedArray(bytes("post-colour")), floats("post"), 160, 120);
write("plate-colour", plate.rgba);
write("plate", plate.depth);
const square = (name) => ({ width: 200, height: 200, data: floats(name), beyond: 0.05 });
const places = Object.fromEntries(["yard", "face", "backdrop"].map((name) => [name, groundPlane(square(name))]));
// Two rows of the photo: a far sky and near earth, by day and by night.
const air = [1, 0.1].map((light) => airOf([[150, 180, 230, 255], [150, 180, 230, 255], [120, 90, 60, 255], [120, 90, 60, 255]].flat().map((c) => c * light), 2, 2, square("yard")));
const distances = [0.01, 0.99].map((share) => distanceTo(share, square("yard")));
const beyonds = ["raw", "fine", "twig"].map((name) => imaging.beyond(floats(name)));
// Where fog begins: over a slope without a sky, and where the upper `sky` of the picture is sky and the rest leads up to the eye.
const under = (sky) => ({ data: Float32Array.from({ length: 1000 }, (_, i) => Math.max(0, (i / 1000 - sky) / (1 - sky))) });
const fogs = [0, 0.7, 1].map((sky) => fogBegins(under(sky)));
writeFileSync(`${folder}/play.json`, JSON.stringify({ ...places, hiding: hidingPlace(square("yard")), air, distances, beyonds, fogs }));
for (const [name, how] of Object.entries(cutouts)) write(`cutout-${name}`, imaging.cutout(pixels, depth, floats("share"), width, height, ...how));
writeFileSync(`${folder}/backs.json`, JSON.stringify(Object.fromEntries(["yard", "backdrop"].map((name) => {
  const { data } = square(name), plane = places[name];
  return [name, { limit: backOf({ width: 200, height: 200, data: Uint8Array.from(data, (value) => Math.round(value * 255)) }, 0.5, 0.5, plane), plane }];
}))));
for (const focus of focuses) write(`focus-${focus}`, imaging.refocus(pixels, depth, floats("share"), width, height, focus, strength));
writeFileSync(`${folder}/depth16.png`, Buffer.from(await (await imaging.greyPng16(depth, width, height)).arrayBuffer()));
