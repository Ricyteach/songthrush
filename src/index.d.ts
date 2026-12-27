export interface Style { pace?: number; /** half steps */ pitch?: number; range?: number; energy?: number; whisper?: number; /** 1 = the voice itself; more = a smaller, younger speaker */ size?: number }
export type Feeling = 'joyful' | 'angry' | 'sad' | 'afraid' | 'surprised' | 'tender' | 'stern' | 'sleepy' | 'bored' | 'shout' | 'whisper';
export const FEELINGS: Record<Feeling, Style>;
export type Voice = string | Record<string, number>;
export type Lang = 'us' | 'gb';
export interface Options { voice?: Voice; style?: Feeling | Style | (Feeling | Style)[]; lang?: Lang; priority?: number; /** needed at once: quick stage, before all other lines */ now?: boolean; fine?: boolean; onsound?(pcm: Float32Array, rate: number, last: boolean): void }
export interface Line { pcm: Float32Array; rate: number; seconds: number; /** milliseconds until the first piece */ first?: number; took: number; cancelled: boolean; fine?: boolean; stored?: boolean }
export interface Job { done: Promise<Line>; cancel(): void }
export interface PlayedJob extends Job { played: Promise<Line> }
export interface LoadOptions { base?: string; worker?: string; onprogress?(got: number, of: number): void; lang?: Lang | 'both'; fine?: boolean | 'auto'; helper?: boolean | 'auto'; store?: boolean; limit?: number; words?: { us?: Record<string, string>; gb?: Record<string, string> }; keep?: boolean }
export class Songthrush {
  static load(o?: LoadOptions): Promise<Songthrush>;
  readonly voices: string[]; readonly relaxed: boolean; readonly fineReady: boolean; readonly helper: boolean; readonly memory: number;
  /** times real time, measured on this computer */ readonly speed: { now: number; fine: number };
  /** settles when the helper and the finer stage are ready, or were left out */ readonly second?: Promise<void>;
  onchange: ((s: Songthrush) => void) | null; readonly trouble?: string;
  make(text: string, o?: Options): Job; speak(text: string, o?: Options): PlayedJob; words(add: Record<string, string>, lang?: Lang): void; close(): void;
  readonly lines: { clear(): Promise<void>; readonly used: number | null } | null;
}
