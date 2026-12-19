import { createSignal, onSettled, Show } from "solid-js";
import * as byok from "./byok";

export function KeyIcon() {
  return (
    <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
      <circle cx="8" cy="12" r="4" />
      <path d="M12 12h9M18 12v3M21 12v2" />
    </svg>
  );
}

export function OpenRouterFields(props) {
  const [showKey, setShowKey] = createSignal(false);
  const [defaultModel, setDefaultModel] = createSignal("google/gemini-3.8-flash");
  onSettled(() => {
    byok.loadPromptConfig().then((cfg) => {
      if (cfg?.default_model) setDefaultModel(cfg.default_model);
    }).catch(() => {});
  });

  return (
    <>
      <div class="byok-fields">
        <label class="byok-field">
          <span>API key</span>
          <div class="byok-secret">
            <input
              type={showKey() ? "text" : "password"}
              placeholder="sk-or-v1-..."
              autocomplete="off"
              spellcheck={false}
              value={byok.openrouterKey()}
              onInput={(e) => byok.setOpenrouterKey(e.currentTarget.value)}
            />
            <button
              type="button"
              class="btn secondary small"
              onClick={() => setShowKey((v) => !v)}
              aria-label={showKey() ? "Hide API key" : "Show API key"}
            >
              {showKey() ? "Hide" : "Show"}
            </button>
          </div>
        </label>
        <label class="byok-field">
          <span>Model (optional)</span>
          <input
            type="text"
            placeholder={defaultModel()}
            autocomplete="off"
            spellcheck={false}
            value={byok.openrouterModel()}
            onInput={(e) => byok.setOpenrouterModel(e.currentTarget.value)}
          />
        </label>
        <Show when={props.showRerun}>
          <button
            type="button"
            class="btn secondary small byok-rerun"
            disabled={!byok.hasOpenrouterKey() || props.loading}
            onClick={props.onRerun}
          >
            {props.loading ? "Reading…" : "Re-read with my key"}
          </button>
        </Show>
      </div>
      <p class="muted small byok-note">
        Stored only in this browser and sent straight to OpenRouter — never to this server. Handy for running multiple experiments or bypassing demo limits.
      </p>
    </>
  );
}

export function OpenRouterBar(props) {
  return (
    <section class="card byok" aria-label="OpenRouter API key">
      <div class="byok-head">
        <div class="byok-title">
          <h3>OpenRouter key</h3>
          <span class={["chip", { "byok-on": byok.hasOpenrouterKey() }]}>
            {byok.hasOpenrouterKey() ? "Using your key" : "Demo quota"}
          </span>
        </div>
        <Show when={byok.hasOpenrouterKey() || byok.openrouterModel()}>
          <button type="button" class="link small" onClick={byok.clearOpenrouterConfig}>Clear</button>
        </Show>
      </div>
      <OpenRouterFields showRerun={props.showRerun} loading={props.loading} onRerun={props.onRerun} />
    </section>
  );
}

export function OpenRouterModal(props) {
  const onKeyDown = (e) => {
    if (e.key === "Escape") props.onClose();
  };
  onSettled(() => {
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  return (
    <div
      class="cam-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="OpenRouter API key settings"
      onClick={props.onClose}
    >
      <div class="cam-modal byok-modal" onClick={(e) => e.stopPropagation()}>
        <div class="cam-head">
          <div class="byok-title">
            <strong>OpenRouter key</strong>
            <span class={["chip", { "byok-on": byok.hasOpenrouterKey() }]}>
              {byok.hasOpenrouterKey() ? "Using your key" : "Demo quota"}
            </span>
          </div>
          <button type="button" class="link" aria-label="Close API key settings" onClick={props.onClose}>✕</button>
        </div>
        <OpenRouterFields />
        <div class="cam-foot byok-modal-foot">
          <Show when={byok.hasOpenrouterKey() || byok.openrouterModel()} fallback={<span />}>
            <button type="button" class="link small" onClick={byok.clearOpenrouterConfig}>Clear key</button>
          </Show>
          <button type="button" class="btn primary small" onClick={props.onClose}>Done</button>
        </div>
      </div>
    </div>
  );
}
