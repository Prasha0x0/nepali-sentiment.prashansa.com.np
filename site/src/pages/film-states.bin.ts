import { readFileSync } from "node:fs";
import { samples } from "../lib/study";
export function GET() {
  const bytes = readFileSync("public/data/states.bin");
  const parts = samples.flatMap((s) =>
    s.arrays.map((a) =>
      bytes.subarray(
        a.sourceOffset,
        a.sourceOffset + s.ids.length * a.width * 4,
      ),
    ),
  );
  return new Response(Buffer.concat(parts), {
    headers: { "Content-Type": "application/octet-stream" },
  });
}
