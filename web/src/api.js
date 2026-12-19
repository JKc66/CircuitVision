async function request(url, opts = {}) {
  const res = await fetch(url, opts);
  let body = null;
  try {
    body = await res.json();
  } catch {
    /* not json */
  }
  if (!res.ok) {
    const msg = (body && body.detail) || `Something went wrong (${res.status}).`;
    const err = new Error(typeof msg === "string" ? msg : "Something went wrong.");
    err.status = res.status;
    throw err;
  }
  return body;
}

export const getExamples = () => request("/api/examples");
export const getPromptConfig = () => request("/api/prompt");
export const getJob = (id) => request(`/api/jobs/${id}`);
export const getResult = (hash) => request(`/api/results/${hash}`);

export function analyzeFile(file) {
  const fd = new FormData();
  fd.append("file", file);
  return request("/api/analyze", { method: "POST", body: fd });
}

export function analyzeExample(id) {
  const fd = new FormData();
  fd.append("example_id", id);
  return request("/api/analyze", { method: "POST", body: fd });
}

export const getFinalNetlist = (hash) =>
  request(`/api/results/${hash}/final`, { method: "POST" });

export const applyLabels = (hash, labels) =>
  request(`/api/results/${hash}/apply-labels`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ labels }),
  });

export const simulate = (hash, netlist, frequency, edited) =>
  request(`/api/results/${hash}/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ netlist, frequency, edited }),
  });
