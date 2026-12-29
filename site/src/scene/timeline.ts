const clamp = (x: number) => Math.max(0, Math.min(1, x));
export function timeline(seconds: number, counts = [5, 6]) {
  const t = ((seconds % 26) + 26) % 26;
  const sentence = t >= 17 && t < 23 ? 1 : 0;
  const progress = sentence ? clamp((t - 17) / 2.8) : clamp((t - 5) / 7.7);
  return {
    t,
    sentence,
    progress,
    word: Math.min(
      counts[sentence] - 1,
      Math.floor(progress * counts[sentence]),
    ),
    line: clamp(t / 1.6),
    fade: t > 25 ? 26 - t : 1,
    phase:
      t < 5
        ? "line"
        : t < 13
          ? "memory"
          : t < 17
            ? "marks"
            : t < 23
              ? "meeting"
              : "rule",
  };
}
