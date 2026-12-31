import { describe, it } from "node:test";
import { strict as assert } from "node:assert";
import { EventEmitter } from "node:events";
import type { spawn as SpawnFn, ChildProcess } from "node:child_process";

import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";

import { buildServer } from "../src/tools-index.js";

const CALLS: [string, Record<string, unknown>][] = [
  ["code_search", { query: "anything" }],
  ["code_index", { path: "/nonexistent" }],
  ["execute", { command: "true" }],
  ["execute", { mode: "log" }],
  ["batch_execute", { commands: [{ command: "true" }] }],
  ["session_search", { session_id: "alice" }],
  ["stats", {}],
  ["command_insight", {}],
];

describe("interpreter flags of the tools server", () => {
  it("keeps the project folder off the import path for every tool", async () => {
    const started: string[][] = [];
    const spawnFn = ((_cmd: string, argv: readonly string[]) => {
      started.push([...argv]);
      const stdout = Object.assign(new EventEmitter(), { setEncoding: () => {} });
      const stderr = Object.assign(new EventEmitter(), { setEncoding: () => {} });
      const proc = Object.assign(new EventEmitter(), { stdout, stderr, kill: () => {} });
      queueMicrotask(() => proc.emit("close", 1));
      return proc as unknown as ChildProcess;
    }) as unknown as typeof SpawnFn;
    const { server } = buildServer(spawnFn);
    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    const client = new Client({ name: "test-client", version: "0.0.0" });
    await Promise.all([server.connect(serverTransport), client.connect(clientTransport)]);

    for (const [name, args] of CALLS) {
      await client.callTool({ name, arguments: args });
    }

    assert.equal(started.length, CALLS.length);
    for (const argv of started) {
      assert.deepEqual(argv.slice(0, 3), ["-P", "-m", "iai_mcp.tools_cli"]);
    }
  });
});
