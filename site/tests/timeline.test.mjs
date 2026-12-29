import test from "node:test";
import assert from "node:assert/strict";
import { timeline } from "../src/scene/timeline.ts";
test("seek is periodic and independent of seek order", () => {
  for (const t of [0, 2, 5, 12, 13, 17, 20, 23, 25.5]) {
    const expected = timeline(t);
    timeline(8);
    assert.deepEqual(timeline(t + 26), expected);
    assert.deepEqual(timeline(t), expected);
  }
});
test("the second sentence starts fresh and reaches its last real token", () => {
  assert.equal(timeline(13).word, 4);
  assert.equal(timeline(17).word, 0);
  assert.equal(timeline(22).word, 5);
  assert.equal(timeline(23).phase, "rule");
  assert.deepEqual(timeline(26), timeline(0));
});
