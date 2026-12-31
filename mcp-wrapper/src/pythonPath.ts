import path from "node:path";

export function dropRelativePythonPath(env: NodeJS.ProcessEnv): void {
  if (env.PYTHONPATH === undefined) return;
  const kept = env.PYTHONPATH.split(path.delimiter).filter((entry) => path.isAbsolute(entry));
  if (kept.length > 0) env.PYTHONPATH = kept.join(path.delimiter);
  else delete env.PYTHONPATH;
}
