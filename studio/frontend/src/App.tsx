import { useEffect, useState } from "react";
import { DEFAULT_THEME, type ThemeMode } from "./designSystem";

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(DEFAULT_THEME);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  const toggleTheme = () => {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  };

  return (
    <main
      style={{
        display: "grid",
        placeItems: "center",
        height: "100dvh",
        background: "var(--bg-canvas)",
        color: "var(--text-primary)",
        padding: "var(--space-4)",
      }}
    >
      <section
        style={{
          background: "var(--bg-surface)",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-hud)",
          padding: "var(--space-5)",
          maxWidth: 480,
          width: "100%",
        }}
      >
        <h1 style={{ margin: "0 0 8px", fontSize: 15, fontWeight: 600 }}>
          Bina Değişimi Analiz Stüdyosu
        </h1>
        <p style={{ margin: "0 0 16px", color: "var(--text-secondary)" }}>
          Aşama 2 proje iskeleti ve çevrimdışı tasarım sistemi hazır.
        </p>
        <button
          type="button"
          onClick={toggleTheme}
          style={{
            background: "var(--bg-elevated)",
            color: "var(--text-primary)",
            border: "1px solid var(--border-strong)",
            borderRadius: "var(--radius-control)",
            padding: "6px 12px",
            fontSize: 13,
            fontWeight: 500,
            cursor: "pointer",
          }}
        >
          Tema: {theme === "dark" ? "Koyu" : "Açık"}
        </button>
      </section>
    </main>
  );
}
