import assert from "node:assert/strict";
import verification from "../../sentiment/verification.json" with { type: "json" };

export function assertClose(actual, expected, name) {
  assert.ok(
    Number.isFinite(actual) && Number.isFinite(expected) &&
      Math.abs(actual - expected) <= verification.absoluteTolerance,
    `${name} must be finite and within ${verification.absoluteTolerance}`,
  );
}

export function compareBrowserReport(measured, reference) {
  for (const key of [
    "comments",
    "examples",
    "testedWords",
    "wordKeys",
    "labelMismatches",
    "float32TestLabelMismatches",
    "float16ChangedTestLabelSets",
  ])
    assert.equal(measured[key], reference[key], key);

  for (const key of ["maxStateError", "maxQuantizationChange", "maxMetricError"])
    assertClose(measured[key], reference[key], key);

  assert.deepEqual(
    Object.keys(measured.metrics).sort(),
    Object.keys(reference.metrics).sort(),
    "models",
  );
  for (const [name, actual] of Object.entries(measured.metrics)) {
    const expected = reference.metrics[name];
    assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort(), name);
    for (const [metric, value] of Object.entries(actual))
      assertClose(value, expected[metric], `${name}/${metric}`);
  }
  assert.deepEqual(
    Object.keys(measured.maxProbabilityError).sort(),
    Object.keys(reference.maxProbabilityError).sort(),
    "probability precision",
  );
  for (const [precision, error] of Object.entries(measured.maxProbabilityError))
    assertClose(error, reference.maxProbabilityError[precision], precision);
}
