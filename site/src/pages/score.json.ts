import { samples, models, study, rule } from "../lib/study";
export function GET() {
  return Response.json({
    samples,
    models,
    thresholds: models.map((m) => study.saved[m].thresholds),
    scores: models.map((m) => study.saved[m].metrics["Macro F1"]),
    rule: rule["Macro F1"],
  });
}
