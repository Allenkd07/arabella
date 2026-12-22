import { useEffect, useRef } from "react";

const WIDTH = 1200;
const HEIGHT = 200;
const STEPS = 120;
const STRANDS = [0, 1, 2, 3, 4];
const REST = 0.34; // height of the still ribbon, as a share of the full swing

/** One strand of the ribbon: a wave that tapers to a point at both ends. */
function strandPath(strand: number, amplitude: number, phase: number): string {
  let path = "";
  for (let i = 0; i <= STEPS; i++) {
    const t = i / STEPS;
    const taper = Math.sin(Math.PI * t) ** 2;
    const wave =
      Math.sin(t * 9 + phase + strand * 0.45) * 0.7 + Math.sin(t * 17 - phase * 1.4 + strand * 0.3) * 0.3 * amplitude;
    const y = HEIGHT / 2 + wave * taper * amplitude * (HEIGHT / 2 - 4) * (1 - strand * 0.13);
    path += `${i ? "L" : "M"}${(t * WIDTH).toFixed(1)} ${y.toFixed(1)}`;
  }
  return path;
}

/** A ribbon that swells with the speaker's voice while active and settles to rest afterwards. Level is 0 to 1. */
export default function VoiceRibbon({ level, active }: { level: number; active: boolean }) {
  const paths = useRef<(SVGPathElement | null)[]>([]);
  const target = useRef(REST);
  const amplitude = useRef(REST);
  const phase = useRef(0);

  useEffect(() => {
    target.current = active ? REST + level * (1 - REST) : REST;
  }, [active, level]);

  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let frame = 0;
    let previous = performance.now();
    const tick = (now: number) => {
      const seconds = Math.min(0.05, Math.max(0, now - previous) / 1000);
      previous = now;
      amplitude.current += (target.current - amplitude.current) * Math.min(1, seconds * 7);
      phase.current += seconds * (1 + amplitude.current * 4);
      paths.current.forEach((path, i) => path?.setAttribute("d", strandPath(i, amplitude.current, phase.current)));
      // At rest nothing moves, so the loop ends until the next recording.
      if (active || Math.abs(amplitude.current - REST) > 0.004) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [active]);

  return (
    <svg className="ribbon" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} preserveAspectRatio="none" aria-hidden focusable="false">
      {STRANDS.map((i) => (
        <path
          key={i}
          ref={(element) => {
            paths.current[i] = element;
          }}
          d={INITIAL_PATHS[i]}
        />
      ))}
    </svg>
  );
}

// Constant, so a re-render never overwrites the shape the animation has set.
const INITIAL_PATHS = STRANDS.map((i) => strandPath(i, REST, 0));
