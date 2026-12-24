/* Python in the browser. This worker holds the visitor's file and trains the models: nothing is sent anywhere.
   Cancelling simply ends the worker, which frees its memory at once. */
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";
const PY = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
let ready;
async function boot() {
  const step = (a) => postMessage({ progress: { kind: "boot", a } });
  step(1); self.py = await loadPyodide({ indexURL: PY });
  step(2); await self.py.loadPackage(["pandas", "scikit-learn"], { messageCallback: () => {} });
  step(3); const src = await fetch(new URL("engine.py", import.meta.url)).then((r) => { if (!r.ok) throw new Error(r.status); return r.text(); });
  self.py.FS.writeFile("engine.py", src);
  self.call = self.py.runPython("import sys; sys.path.insert(0, '.'); import engine; engine.call");
  self.tell = (kind, a, b) => postMessage({ progress: { kind, a, b } });
  self.py.runPython("import js, engine; engine.LAB.progress = lambda kind, a, b=0: js.tell(kind, a, b)");
}
onmessage = async ({ data: { id, name, args } }) => {
  try {
    ready = ready || boot(); try { await ready; } catch (e) { return postMessage({ id, answer: { error: "boot", info: { detail: String(e).slice(0, 200) } } }); }
    if (name === "notebook") await self.py.loadPackage("matplotlib", { messageCallback: () => {} });
    const p = self.py.toPy(args), out = self.call(name, p); p.destroy(); postMessage({ id, answer: JSON.parse(out) });
  } catch (e) { postMessage({ id, answer: { error: /memory/i.test(String(e)) ? "memory" : "unexpected", info: { detail: String(e).slice(-200) } } }); }
};
