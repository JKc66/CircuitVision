import { createSignal, onMount, onCleanup, Show, Switch, Match } from "solid-js";
import * as api from "./api";
import Home from "./Home";
import WaitScreen from "./WaitScreen";
import Results from "./Results";

export default function App() {
  const [view, setView] = createSignal("home"); // home | waiting | result
  const [job, setJob] = createSignal(null);
  const [preview, setPreview] = createSignal(null);
  const [result, setResult] = createSignal(null);
  const [error, setError] = createSignal(null);
  const [busy, setBusy] = createSignal(false);
  let pollTimer = null;
  let objectUrl = null;

  const stopPolling = () => {
    if (pollTimer) clearTimeout(pollTimer);
    pollTimer = null;
  };
  onCleanup(stopPolling);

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
      pollTimer = setTimeout(() => poll(id), j.status === "queued" ? 1500 : 700);
    } catch (e) {
      setError(e.message);
      setView("home");
    }
  };

  const handleStart = async (starter, previewUrl) => {
    if (busy()) return;
    setBusy(true);
    setError(null);
    try {
      const res = await starter();
      if (res.cached) {
        showResult(res.result);
      } else {
        setPreview(previewUrl);
        setJob(res.job);
        setView("waiting");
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

  const onExample = (ex) => handleStart(() => api.analyzeExample(ex.id), ex.image);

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

  onMount(() => {
    loadFromUrl();
    window.addEventListener("popstate", loadFromUrl);
  });
  onCleanup(() => window.removeEventListener("popstate", loadFromUrl));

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
          <a href="https://github.com/JKc66/CircuitVision" target="_blank" rel="noopener">GitHub</a>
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

      <footer class="footer">
        <span>YOLOv11 + SAM 2 + a vision LLM + ngspice</span>
        <span>Demo limits apply, so please be gentle.</span>
      </footer>
    </div>
  );
}
