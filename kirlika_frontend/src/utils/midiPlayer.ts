export interface MidiNoteEvent {
  midi: number;
  velocity: number;
  startS: number;
  endS: number;
  trackName: string;
  isBass: boolean;
}

export interface ParsedMidi {
  durationS: number;
  bpm: number;
  notes: MidiNoteEvent[];
  pianoNotesCount: number;
  bassNotesCount: number;
}

function readVarLen(bytes: Uint8Array, offsetRef: { offset: number }): number {
  let value = 0;
  while (offsetRef.offset < bytes.length) {
    const byte = bytes[offsetRef.offset++];
    value = (value << 7) | (byte & 0x7f);
    if ((byte & 0x80) === 0) break;
  }
  return value;
}

function readUint16(bytes: Uint8Array, offset: number): number {
  return (bytes[offset] << 8) | bytes[offset + 1];
}

function readUint32(bytes: Uint8Array, offset: number): number {
  return (
    ((bytes[offset] << 24) >>> 0) |
    (bytes[offset + 1] << 16) |
    (bytes[offset + 2] << 8) |
    bytes[offset + 3]
  );
}

/**
 * Parse a Standard MIDI File (Format 0 or 1) produced by PrettyMIDI into timed note events.
 */
export function parseMidiBuffer(buffer: ArrayBuffer): ParsedMidi {
  const bytes = new Uint8Array(buffer);
  const headerTag = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (headerTag !== "MThd") {
    throw new Error("Invalid MIDI file header.");
  }

  const headerLen = readUint32(bytes, 4);
  const numTracks = readUint16(bytes, 10);
  const division = readUint16(bytes, 12);
  if ((division & 0x8000) !== 0) {
    throw new Error("SMPTE timecode MIDI files are not supported.");
  }
  const ticksPerQuarter = division || 220;

  interface RawEvent {
    tick: number;
    kind: "tempo" | "noteOn" | "noteOff";
    tempoUs?: number;
    midi?: number;
    velocity?: number;
    channel?: number;
    trackIndex: number;
  }

  const rawEvents: RawEvent[] = [];
  const trackNames: Record<number, string> = {};
  let cursor = 8 + headerLen;

  for (let trackIndex = 0; trackIndex < numTracks && cursor + 8 <= bytes.length; trackIndex++) {
    const chunkTag = String.fromCharCode(
      bytes[cursor],
      bytes[cursor + 1],
      bytes[cursor + 2],
      bytes[cursor + 3],
    );
    const chunkLen = readUint32(bytes, cursor + 4);
    const trackStart = cursor + 8;
    const trackEnd = Math.min(bytes.length, trackStart + chunkLen);
    cursor = trackEnd;

    if (chunkTag !== "MTrk") continue;

    const ref = { offset: trackStart };
    let tick = 0;
    let runningStatus = 0;

    while (ref.offset < trackEnd) {
      tick += readVarLen(bytes, ref);
      if (ref.offset >= trackEnd) break;

      let statusByte = bytes[ref.offset];
      if (statusByte < 0x80) {
        statusByte = runningStatus;
      } else {
        ref.offset += 1;
        if (statusByte < 0xf0) {
          runningStatus = statusByte;
        }
      }

      if (statusByte === 0xff) {
        const metaType = bytes[ref.offset++];
        const metaLen = readVarLen(bytes, ref);
        if (metaType === 0x51 && metaLen === 3 && ref.offset + 3 <= trackEnd) {
          const tempoUs =
            (bytes[ref.offset] << 16) |
            (bytes[ref.offset + 1] << 8) |
            bytes[ref.offset + 2];
          rawEvents.push({ tick, kind: "tempo", tempoUs, trackIndex });
        } else if (metaType === 0x03 && ref.offset + metaLen <= trackEnd) {
          const textBytes = bytes.slice(ref.offset, ref.offset + metaLen);
          trackNames[trackIndex] = new TextDecoder().decode(textBytes).trim();
        }
        ref.offset += metaLen;
      } else if (statusByte === 0xf0 || statusByte === 0xf7) {
        const sysexLen = readVarLen(bytes, ref);
        ref.offset += sysexLen;
      } else {
        const eventType = statusByte & 0xf0;
        const channel = statusByte & 0x0f;
        const d1 = bytes[ref.offset++] ?? 0;

        if (eventType === 0xc0 || eventType === 0xd0) {
          // 1-data-byte channel event
          continue;
        }

        const d2 = bytes[ref.offset++] ?? 0;
        if (eventType === 0x90 && d2 > 0) {
          rawEvents.push({
            tick,
            kind: "noteOn",
            midi: d1,
            velocity: d2,
            channel,
            trackIndex,
          });
        } else if (eventType === 0x80 || (eventType === 0x90 && d2 === 0)) {
          rawEvents.push({
            tick,
            kind: "noteOff",
            midi: d1,
            velocity: 0,
            channel,
            trackIndex,
          });
        }
      }
    }
  }

  rawEvents.sort((a, b) => a.tick - b.tick);

  let currentTempoUs = 500000; // 120 BPM default
  let lastTick = 0;
  let currentSeconds = 0;
  let firstBpm = 120;
  let tempoSeen = false;

  const activeNotes = new Map<string, { startS: number; velocity: number; trackIndex: number }>();
  const notes: MidiNoteEvent[] = [];

  for (const ev of rawEvents) {
    const deltaTicks = ev.tick - lastTick;
    if (deltaTicks > 0) {
      currentSeconds += (deltaTicks / ticksPerQuarter) * (currentTempoUs / 1_000_000);
      lastTick = ev.tick;
    }

    if (ev.kind === "tempo" && ev.tempoUs) {
      currentTempoUs = ev.tempoUs;
      if (!tempoSeen) {
        firstBpm = Math.round((60_000_000 / currentTempoUs) * 10) / 10;
        tempoSeen = true;
      }
    } else if (ev.kind === "noteOn" && ev.midi !== undefined) {
      const key = `${ev.trackIndex}:${ev.channel ?? 0}:${ev.midi}`;
      activeNotes.set(key, {
        startS: currentSeconds,
        velocity: ev.velocity ?? 64,
        trackIndex: ev.trackIndex,
      });
    } else if (ev.kind === "noteOff" && ev.midi !== undefined) {
      const key = `${ev.trackIndex}:${ev.channel ?? 0}:${ev.midi}`;
      const started = activeNotes.get(key);
      if (started) {
        activeNotes.delete(key);
        const trackName = trackNames[started.trackIndex] || `Track ${started.trackIndex + 1}`;
        const isBass =
          trackName.toLowerCase().includes("bass") || ev.midi < 48;
        notes.push({
          midi: ev.midi,
          velocity: started.velocity,
          startS: started.startS,
          endS: Math.max(started.startS + 0.05, currentSeconds),
          trackName,
          isBass,
        });
      }
    }
  }

  const durationS = notes.reduce((max, n) => Math.max(max, n.endS), 0);
  const pianoNotesCount = notes.filter((n) => !n.isBass).length;
  const bassNotesCount = notes.filter((n) => n.isBass).length;

  return {
    durationS,
    bpm: firstBpm,
    notes,
    pianoNotesCount,
    bassNotesCount,
  };
}

export function midiToFrequency(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}
