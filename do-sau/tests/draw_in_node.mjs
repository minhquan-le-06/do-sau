// Runs the browser's drawing code in Node, for test_do_sau_web.py. Reads and writes raw arrays in the folder it is given.
import { readFileSync, writeFileSync } from "node:fs";
import { behind } from "../do_sau/static/behind.js";
import * as imaging from "../do_sau/static/imaging.js";
import { groundPlane, hidingPlace } from "../do_sau/static/play.js";

const folder = process.argv[2];
const { small, photo, focus, strength, short } = JSON.parse(readFileSync(`${folder}/sizes.json`));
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
write("relief", imaging.relief(depth, width, height));
for (const palette of Object.keys(imaging.PALETTES)) write(`map-${palette}`, imaging.drawMap(depth, width, height, palette, 0));
write("map-lines", imaging.drawMap(depth, width, height, "haido", 20));
const plate = behind(new Uint8ClampedArray(bytes("post-colour")), floats("post"), 160, 120);
write("plate-colour", plate.rgba);
write("plate", plate.depth);
const square = (name) => ({ width: 200, height: 200, data: floats(name) });
writeFileSync(`${folder}/play.json`, JSON.stringify({ ground: groundPlane(square("yard")), none: groundPlane(square("face")), hiding: hidingPlace(square("yard")) }));
write("focus", imaging.refocus(pixels, depth, width, height, focus, strength));
writeFileSync(`${folder}/depth16.png`, Buffer.from(await (await imaging.greyPng16(depth, width, height)).arrayBuffer()));
