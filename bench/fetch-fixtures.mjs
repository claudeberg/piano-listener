// Downloads the Salamander Grand Piano samples (Yamaha C5, recorded by Alexander Holm, CC-BY 3.0),
// one every 3 semitones A0..C8, as mirrored in the Tone.js audio repo, into bench/fixtures/
// (git-ignored; same source as piano-trainer's tests). Run: npm run fixtures
import { mkdir, writeFile, access } from 'node:fs/promises';
import { join } from 'node:path';

const DIR = new URL('./fixtures/salamander/', import.meta.url).pathname;
const SAL = 'https://raw.githubusercontent.com/Tonejs/audio/master/salamander/';
const names = ['A0'];
for (let o = 1; o <= 7; o++) names.push(`C${o}`, `Ds${o}`, `Fs${o}`, `A${o}`);
names.push('C8');

await mkdir(DIR, { recursive: true });
for (const n of names) {
  const out = join(DIR, `${n}.mp3`);
  try { await access(out); continue; } catch { /* missing: download */ }
  const res = await fetch(`${SAL}${n}.mp3`);
  if (!res.ok) throw new Error(`${n}: HTTP ${res.status}`);
  await writeFile(out, Buffer.from(await res.arrayBuffer()));
  console.log('fetched', n);
}
