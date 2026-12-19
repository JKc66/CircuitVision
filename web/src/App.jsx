import { createSignal, onSettled, Show, Switch, Match } from "solid-js";
import * as api from "./api";
import * as byok from "./byok";
import Home from "./Home";
import WaitScreen from "./WaitScreen";
import Results from "./Results";
import Footer from "./Footer";
import ThemeToggle from "./ThemeToggle";
import { KeyIcon, OpenRouterModal } from "./OpenRouterKey";

const SYNTHETIC_STAGES = [
  { key: "detect", label: "Finding components", sec: 0.55 },
  { key: "segment", label: "Tracing the wires", sec: 1.9 },
  { key: "reclassify", label: "Checking terminals", sec: 0.5 },
  { key: "enrich", label: "Reading directions", sec: 0.5 },
  { key: "annotate", label: "Labelling parts", sec: 0.5 },
  { key: "nodes", label: "Connecting nodes", sec: 0.55 },
  { key: "netlist", label: "Writing the netlist", sec: 0.5 },
];

export default function App() {
  const [view, setView] = createSignal("home"); // home | waiting | result
  const [job, setJob] = createSignal(null);
  const [preview, setPreview] = createSignal(null);
  const [result, setResult] = createSignal(null);
  const [error, setError] = createSignal(null);
  const [busy, setBusy] = createSignal(false);
  const [keyOpen, setKeyOpen] = createSignal(false);
  let pollTimer = null;
  let syntheticRun = 0;
  let objectUrl = null;

  const stopPolling = () => {
    syntheticRun += 1;
    if (pollTimer) clearTimeout(pollTimer);
    pollTimer = null;
  };

  const showResult = (r) => {
    stopPolling();
    setResult(r);
    setView("result");
    const url = new URL(window.location.href);
    url.searchParams.set("r", r.hash);
    window.history.pushState({ r: r.hash }, "", url);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const goHome = () => {
    stopPolling();
    setView("home");
    setJob(null);
    setResult(null);
    setError(null);
    const url = new URL(window.location.href);
    url.searchParams.delete("r");
    window.history.pushState({}, "", url);
  };

  const poll = async (id) => {
    try {
      const j = await api.getJob(id);
      setJob(j);
      if (j.status === "done") return showResult(j.result);
      if (j.status === "error") {
        setError(j.error);
        setView("home");
        return;
      }
      pollTimer = setTimeout(() => poll(id), j.status === "queued" ? 1500 : 350);
    } catch (e) {
      setError(e.message);
      setView("home");
    }
  };

  const runSyntheticWait = (resResult, previewUrl) => {
    stopPolling();
    const runId = syntheticRun;
    const stages = SYNTHETIC_STAGES.map(({ key, label }) => ({ key, label }));
    const expected = SYNTHETIC_STAGES.reduce((sum, s) => sum + s.sec, 0);
    const done = {};
    let idx = 0;

    setPreview(previewUrl);
    setJob({
      status: "running",
      stage: SYNTHETIC_STAGES[0].key,
      stages_done: {},
      stages,
      expected,
      models: "ready",
    });
    setView("waiting");
    window.scrollTo(0, 0);

    const step = () => {
      if (runId !== syntheticRun) return;
      const cur = SYNTHETIC_STAGES[idx];
      done[cur.key] = cur.sec;
      idx += 1;
      if (idx >= SYNTHETIC_STAGES.length) {
        showResult(resResult);
        return;
      }
      setJob({
        status: "running",
        stage: SYNTHETIC_STAGES[idx].key,
        stages_done: { ...done },
        stages,
        expected,
        models: "ready",
      });
      pollTimer = setTimeout(step, SYNTHETIC_STAGES[idx].sec * 1000);
    };

    pollTimer = setTimeout(step, SYNTHETIC_STAGES[0].sec * 1000);
  };

  const handleStart = async (starter, previewUrl, { syntheticWait = false } = {}) => {
    if (busy()) return;
    setBusy(true);
    setError(null);
    try {
      const res = await starter();
      if (res.cached) {
        if (syntheticWait) {
          runSyntheticWait(res.result, previewUrl);
        } else {
          showResult(res.result);
        }
      } else {
        setPreview(previewUrl);
        setJob(res.job);
        setView("waiting");
        window.scrollTo(0, 0);
        poll(res.job.id);
      }
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const onFile = (file) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setError("Please pick an image file, like a JPG or PNG.");
      return;
    }
    if (file.size > 8 * 1024 * 1024) {
      setError("That image is over 8 MB. Try a smaller photo.");
      return;
    }
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    handleStart(() => api.analyzeFile(file), objectUrl);
  };

  const onExample = (ex) => handleStart(() => api.analyzeExample(ex.id), ex.image, { syntheticWait: true });

  const loadFromUrl = async () => {
    const h = new URL(window.location.href).searchParams.get("r");
    if (!h) {
      if (view() !== "home") goHomeQuiet();
      return;
    }
    try {
      const r = await api.getResult(h);
      setResult(r);
      setView("result");
    } catch {
      goHomeQuiet();
    }
  };
  const goHomeQuiet = () => {
    stopPolling();
    setView("home");
    setResult(null);
  };

  onSettled(() => {
    loadFromUrl();
    window.addEventListener("popstate", loadFromUrl);
    return () => {
      window.removeEventListener("popstate", loadFromUrl);
      stopPolling();
    };
  });

  return (
    <div class="app">
      <header class="topbar">
        <a class="brand" href="/" onClick={(e) => { e.preventDefault(); goHome(); }}>
          <svg class="mark" viewBox="0 0 32 32" width="28" height="28" aria-hidden="true">
            <rect x="1.5" y="1.5" width="29" height="29" fill="none" stroke="currentColor" stroke-width="2" />
            <polyline points="5,16 10,16 12,11 15,21 18,11 21,21 23,16 27,16" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" />
          </svg>
          <span>CircuitVision</span>
        </a>
        <nav>
          <a class="nav-wide" href="https://jawadk.me/CircuitVision/" target="_blank" rel="noopener">How it works</a>
          <a class="nav-wide" href="https://jawadk.me/work/circuitvision/" target="_blank" rel="noopener">Case study</a>
          <a href="https://github.com/JKc66/CircuitVision" target="_blank" rel="noopener">GitHub</a>
          <button
            type="button"
            class={["key-toggle", { active: byok.hasOpenrouterKey() }]}
            onClick={() => setKeyOpen(true)}
            aria-label={byok.hasOpenrouterKey() ? "OpenRouter API key (active)" : "Set OpenRouter API key"}
            title={byok.hasOpenrouterKey() ? "Using your OpenRouter key" : "Use your own OpenRouter key"}
          >
            <KeyIcon />
            <span class="key-label">{byok.hasOpenrouterKey() ? "Key on" : "API key"}</span>
            <Show when={byok.hasOpenrouterKey()}><i class="key-dot" aria-hidden="true" /></Show>
          </button>
          <ThemeToggle />
        </nav>
      </header>

      <Show when={error()}>
        <div class="alert" role="alert">
          <span>{error()}</span>
          <button class="link" onClick={() => setError(null)} aria-label="Dismiss">✕</button>
        </div>
      </Show>

      <main>
        <Switch>
          <Match when={view() === "home"}>
            <Home onFile={onFile} onExample={onExample} busy={busy()} />
          </Match>
          <Match when={view() === "waiting"}>
            <WaitScreen job={job()} preview={preview()} onCancel={goHome} />
          </Match>
          <Match when={view() === "result" && result()}>
            <Results result={result()} onNew={goHome} />
          </Match>
        </Switch>
      </main>

      <Footer />
      <Show when={keyOpen()}>
        <OpenRouterModal onClose={() => setKeyOpen(false)} />
      </Show>
    </div>
  );
}
