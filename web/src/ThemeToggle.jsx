import { createSignal } from "solid-js";

// index.html sets data-theme before the page draws; this button only switches it.
export default function ThemeToggle() {
  const [theme, setTheme] = createSignal(document.documentElement.dataset.theme || "dark");
  const toggle = () => {
    const next = theme() === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", next === "light" ? "#f5f6f4" : "#121212");
    try {
      localStorage.setItem("cv-theme", next);
    } catch {
      /* private mode */
    }
    setTheme(next);
  };
  return (
    <button
      type="button"
      class="theme-toggle"
      onClick={toggle}
      aria-label={theme() === "light" ? "Switch to dark mode" : "Switch to light mode"}
      title={theme() === "light" ? "Dark mode" : "Light mode"}
    >
      {theme() === "light" ? (
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z" />
        </svg>
      ) : (
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
        </svg>
      )}
    </button>
  );
}
