import { describe, it } from "node:test";
import { strict as assert } from "node:assert";
import { readFileSync } from "node:fs";
import path from "node:path";

import { dropRelativePythonPath } from "../src/pythonPath.js";

describe("dropRelativePythonPath", () => {
  const lib = path.resolve("/lib-a");
  const other = path.resolve("/lib-b");
  const cases: [string[] | undefined, string[] | undefined][] = [
    [undefined, undefined],
    [["", lib], [lib]],
    [[lib, ""], [lib]],
    [["src", lib, ".", other], [lib, other]],
    [["", "src"], undefined],
  ];
  for (const [given, expected] of cases) {
    it(`${JSON.stringify(given)} becomes ${JSON.stringify(expected)}`, () => {
      const env: NodeJS.ProcessEnv = {};
      if (given) env.PYTHONPATH = given.join(path.delimiter);
      dropRelativePythonPath(env);
      assert.equal(env.PYTHONPATH, expected?.join(path.delimiter));
    });
  }

  for (const server of ["index.ts", "tools-index.ts"]) {
    it(`runs before anything else in ${server}`, () => {
      const source = readFileSync(new URL(`../src/${server}`, import.meta.url), "utf-8");
      assert.match(
        source,
        /async function main\(\): Promise<void> \{\s+dropRelativePythonPath\(process\.env\);/,
      );
    });
  }
});
