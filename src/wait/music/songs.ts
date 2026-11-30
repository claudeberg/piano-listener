import { parseVoice, barLengths, type NoteEvent } from './score.js';

export interface SongSource {
  id: string;
  title: string;
  /** Beats per bar, for validation. */
  beatsPerBar: number;
  /** Rolling speed in beats per minute (learning tempo, not the composer's). Default DEFAULT_BPM. */
  bpm?: number;
  /** Right and left hand voices in the format described in score.ts. */
  rh: string;
  lh: string;
}

export interface Song {
  id: string;
  title: string;
  events: NoteEvent[];
  /** Beat at which each bar starts (for bar lines). */
  barStarts: number[];
  beatsPerBar: number;
  bpm: number;
}

/** Learning tempo for songs that don't set one: quarter note = 80. */
export const DEFAULT_BPM = 80;

// Melodies are public domain. Left-hand parts are simple accompaniments
// (root notes / Beethoven's own arpeggios for Für Elise), kept in the
// C2..C4 range so they don't collide with the melody on screen.
export const SONG_SOURCES: SongSource[] = [
  {
    id: 'c-scale',
    title: 'C major scale',
    beatsPerBar: 4,
    rh: 'C4 D4 E4 F4 | G4 A4 B4 C5 | B4 A4 G4 F4 | E4 D4 C4:2',
    lh: 'C3 D3 E3 F3 | G3 A3 B3 C4 | B3 A3 G3 F3 | E3 D3 C3:2',
  },
  {
    id: 'mary',
    title: 'Mary Had a Little Lamb',
    beatsPerBar: 4,
    rh: 'E4 D4 C4 D4 | E4 E4 E4:2 | D4 D4 D4:2 | E4 G4 G4:2 | ' +
      'E4 D4 C4 D4 | E4 E4 E4 E4 | D4 D4 E4 D4 | C4:4',
    lh: 'C3:4 | C3:4 | G2:4 | C3:4 | C3:4 | C3:4 | G2:4 | C3:4',
  },
  {
    id: 'twinkle',
    title: 'Twinkle Twinkle Little Star',
    beatsPerBar: 4,
    rh: 'C4 C4 G4 G4 | A4 A4 G4:2 | F4 F4 E4 E4 | D4 D4 C4:2 | ' +
      'G4 G4 F4 F4 | E4 E4 D4:2 | G4 G4 F4 F4 | E4 E4 D4:2 | ' +
      'C4 C4 G4 G4 | A4 A4 G4:2 | F4 F4 E4 E4 | D4 D4 C4:2',
    lh: 'C3:4 | F3:2 C3:2 | F3:2 C3:2 | G2:2 C3:2 | ' +
      'C3:2 F3:2 | C3:2 G2:2 | C3:2 F3:2 | C3:2 G2:2 | ' +
      'C3:4 | F3:2 C3:2 | F3:2 C3:2 | G2:2 C3:2',
  },
  {
    id: 'frere-jacques',
    title: 'Frère Jacques',
    beatsPerBar: 4,
    rh: 'C4 D4 E4 C4 | C4 D4 E4 C4 | E4 F4 G4:2 | E4 F4 G4:2 | ' +
      'G4:0.5 A4:0.5 G4:0.5 F4:0.5 E4 C4 | G4:0.5 A4:0.5 G4:0.5 F4:0.5 E4 C4 | ' +
      'C4 G3 C4:2 | C4 G3 C4:2',
    lh: 'C3:4 | C3:4 | C3:4 | C3:4 | C3:4 | C3:4 | C3:2 G2:2 | C3:4',
  },
  {
    id: 'ode-to-joy',
    title: 'Ode to Joy',
    beatsPerBar: 4,
    rh: 'E4 E4 F4 G4 | G4 F4 E4 D4 | C4 C4 D4 E4 | E4:1.5 D4:0.5 D4:2 | ' +
      'E4 E4 F4 G4 | G4 F4 E4 D4 | C4 C4 D4 E4 | D4:1.5 C4:0.5 C4:2 | ' +
      'D4 D4 E4 C4 | D4 E4:0.5 F4:0.5 E4 C4 | D4 E4:0.5 F4:0.5 E4 D4 | C4 D4 G3:2 | ' +
      'E4 E4 F4 G4 | G4 F4 E4 D4 | C4 C4 D4 E4 | D4:1.5 C4:0.5 C4:2',
    lh: 'C3:4 | G2:4 | C3:4 | G2:4 | ' +
      'C3:4 | G2:4 | C3:4 | G2:2 C3:2 | ' +
      'G2:4 | G2:2 C3:2 | G2:2 C3:2 | C3:2 G2:2 | ' +
      'C3:4 | G2:4 | C3:4 | G2:2 C3:2',
  },
  {
    id: 'jingle-bells',
    title: 'Jingle Bells (chorus)',
    beatsPerBar: 4,
    rh: 'E4 E4 E4:2 | E4 E4 E4:2 | E4 G4 C4:1.5 D4:0.5 | E4:4 | ' +
      'F4 F4 F4:1.5 F4:0.5 | F4 E4 E4 E4:0.5 E4:0.5 | E4 D4 D4 E4 | D4:2 G4:2 | ' +
      'E4 E4 E4:2 | E4 E4 E4:2 | E4 G4 C4:1.5 D4:0.5 | E4:4 | ' +
      'F4 F4 F4 F4 | F4 E4 E4 E4:0.5 E4:0.5 | G4 G4 F4 D4 | C4:4',
    lh: 'C3:4 | C3:4 | C3:4 | C3:4 | F3:4 | C3:4 | G2:4 | G2:4 | ' +
      'C3:4 | C3:4 | C3:4 | C3:4 | F3:4 | C3:4 | G2:4 | C3:4',
  },
  {
    id: 'fur-elise',
    title: 'Für Elise (opening)',
    // 3/8 time counted in eighth notes; first bar is the 1-beat pickup,
    // last bar is shortened to the final A.
    beatsPerBar: 3,
    bpm: 90, // eighth = 90: about half the usual concert tempo, for learning
    rh: 'E5:0.5 D#5:0.5 | E5:0.5 D#5:0.5 E5:0.5 B4:0.5 D5:0.5 C5:0.5 | ' +
      'A4 r:0.5 C4:0.5 E4:0.5 A4:0.5 | B4 r:0.5 E4:0.5 G#4:0.5 B4:0.5 | ' +
      'C5 r:0.5 E4:0.5 E5:0.5 D#5:0.5 | E5:0.5 D#5:0.5 E5:0.5 B4:0.5 D5:0.5 C5:0.5 | ' +
      'A4 r:0.5 C4:0.5 E4:0.5 A4:0.5 | B4 r:0.5 E4:0.5 C5:0.5 B4:0.5 | A4:1.5',
    lh: 'r:1 | r:3 | ' +
      'A2:0.5 E3:0.5 A3:0.5 r:1.5 | E2:0.5 E3:0.5 G#3:0.5 r:1.5 | ' +
      'A2:0.5 E3:0.5 A3:0.5 r:1.5 | r:3 | ' +
      'A2:0.5 E3:0.5 A3:0.5 r:1.5 | E2:0.5 E3:0.5 G#3:0.5 r:1.5 | A2:0.5 E3:0.5 A3:0.5',
  },
];

export const SONGS: Song[] = SONG_SOURCES.map((s) => {
  const lengths = barLengths(s.rh);
  const barStarts: number[] = [];
  lengths.reduce((t, len) => (barStarts.push(t), t + len), 0);
  return {
    id: s.id,
    title: s.title,
    events: [...parseVoice(s.rh, 'R'), ...parseVoice(s.lh, 'L')],
    barStarts,
    beatsPerBar: s.beatsPerBar,
    bpm: s.bpm ?? DEFAULT_BPM,
  };
});
