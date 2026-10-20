/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: "#1B2A4A",
        parchment: "#F6F1E4",
        crimson: "#8C2F39",
        amber: "#C99A3E",
        ink: "#23262B",
        rule: "#C9C2AE",
      },
      fontFamily: {
        serif: ["Newsreader", "Georgia", "serif"],
        sans: ["IBM Plex Sans", "system-ui", "sans-serif"],
      },
      maxWidth: {
        column: "680px",
      },
    },
  },
  plugins: [],
};
