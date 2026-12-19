import { createSignal } from "solid-js";
import { getPromptConfig } from "./api";

const KEY_STORAGE = "cv_openrouter_key";
const MODEL_STORAGE = "cv_openrouter_model";
const OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions";

function readStorage(name) {
  try {
    return localStorage.getItem(name) || "";
  } catch {
    return "";
  }
}

function writeStorage(name, value) {
  try {
    if (value) localStorage.setItem(name, value);
    else localStorage.removeItem(name);
  } catch {
    /* storage blocked */
  }
}

const [rawKey, setRawKey] = createSignal(readStorage(KEY_STORAGE));
const [rawModel, setRawModel] = createSignal(readStorage(MODEL_STORAGE));

export const openrouterKey = () => rawKey().trim();
export const openrouterModel = () => rawModel().trim();
export const hasOpenrouterKey = () => openrouterKey().length > 0;

export function setOpenrouterKey(val) {
  const next = val || "";
  setRawKey(next);
  writeStorage(KEY_STORAGE, next.trim());
}

export function setOpenrouterModel(val) {
  const next = val || "";
  setRawModel(next);
  writeStorage(MODEL_STORAGE, next.trim());
}

export function clearOpenrouterConfig() {
  setRawKey("");
  setRawModel("");
  writeStorage(KEY_STORAGE, "");
  writeStorage(MODEL_STORAGE, "");
}

let cachedPrompt = null;
export async function loadPromptConfig() {
  if (!cachedPrompt) cachedPrompt = await getPromptConfig();
  return cachedPrompt;
}

function blobToDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("Could not read the circuit image."));
    reader.readAsDataURL(blob);
  });
}

function tryJson(text) {
  try {
    return JSON.parse(text);
  } catch {
    // Handle Python-style literals (None / single quotes) that the prompt allows.
    const normalized = text
      .replace(/\bNone\b/g, "null")
      .replace(/\bTrue\b/g, "true")
      .replace(/\bFalse\b/g, "false")
      .replace(/'([^'\\]*(?:\\.[^'\\]*)*)'/g, (_, s) => JSON.stringify(s.replace(/\\'/g, "'")));
    return JSON.parse(normalized);
  }
}

export function parseLabels(text) {
  const src = String(text || "");
  const start = src.indexOf("[");
  const end = src.lastIndexOf("]");
  let items = null;

  if (start >= 0 && end > start) {
    try {
      items = tryJson(src.slice(start, end + 1));
    } catch (e) {
      throw new Error(`Could not parse the model's reply as a list: ${e.message}`);
    }
  } else {
    try {
      const obj = tryJson(src);
      if (obj && typeof obj === "object" && !Array.isArray(obj)) {
        items = Object.values(obj).find((v) => Array.isArray(v)) || null;
      }
    } catch {
      items = null;
    }
  }

  if (!Array.isArray(items)) {
    throw new Error("The model did not return a component list.");
  }

  return items
    .filter((i) => i && typeof i === "object" && i.id !== undefined && i.class)
    .map((item) => {
      const clean = (v) => {
        if (v === null || v === undefined) return null;
        const s = String(v).trim();
        return !s || s.toLowerCase() === "null" || s.toLowerCase() === "none" ? null : s;
      };
      return {
        id: String(item.id).trim(),
        class: String(item.class).trim(),
        value: clean(item.value),
        direction: clean(item.direction),
      };
    });
}

export async function readLabelsWithOpenRouter({ imageUrl, apiKey, model }) {
  const key = (apiKey || "").trim();
  if (!key) throw new Error("Add your OpenRouter API key first.");
  if (!imageUrl) throw new Error("No enumerated circuit image is available for this result.");

  const cfg = await loadPromptConfig();
  const chosenModel = (model || "").trim() || cfg.default_model;

  const imgRes = await fetch(imageUrl);
  if (!imgRes.ok) throw new Error("Could not load the image to send to OpenRouter.");
  const dataUrl = await blobToDataUrl(await imgRes.blob());

  const res = await fetch(OPENROUTER_URL, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${key}`,
      "Content-Type": "application/json",
      "HTTP-Referer": "https://circuitvision.jawadk.me",
      "X-OpenRouter-Title": "CircuitVision",
      "X-Title": "CircuitVision",
    },
    body: JSON.stringify({
      model: chosenModel,
      temperature: 0,
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: cfg.prompt },
            { type: "image_url", image_url: { url: dataUrl } },
          ],
        },
      ],
    }),
  });

  let body = null;
  try {
    body = await res.json();
  } catch {
    /* non-json error */
  }
  if (!res.ok) {
    const detail = body?.error?.message || `OpenRouter request failed (${res.status}).`;
    throw new Error(detail);
  }
  const text = body?.choices?.[0]?.message?.content;
  if (!text) throw new Error("OpenRouter returned an empty response.");
  return { labels: parseLabels(text), model: chosenModel, raw: text };
}
