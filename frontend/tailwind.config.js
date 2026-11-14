/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      fontFamily: {
        display: ["Inter", "system-ui", "sans-serif"],
        sans: ["Inter", "system-ui", "sans-serif"],
      },
      colors: {
        midnight: {
          950: "#102F46",
          900: "#153B55",
          800: "#1C4E6D",
          700: "#315E78",
          600: "#52768B",
        },
        brand: {
          blue: "#1472A5",
          "blue-dark": "#0F5D89",
          green: "#82A044",
          "green-dark": "#617B2F",
          orange: "#EF5030",
          navy: "#102F46",
        },
        surface: {
          DEFAULT: "#F7F9FA",
          raised: "#FFFFFF",
        },
        accent: {
          DEFAULT: "#1472A5",
          bright: "#2689BC",
          dim: "#0F5D89",
        },
        signal: {
          correct: "#638A37",
          incorrect: "#D94B32",
          pending: "#D9A441",
        },
      },
      boxShadow: {
        card: "0 1px 2px rgba(16,47,70,0.04), 0 8px 24px -4px rgba(16,47,70,0.07)",
        cardDark: "0 1px 2px rgba(0,0,0,0.2), 0 8px 24px -4px rgba(0,0,0,0.4)",
      },
      borderRadius: { xl2: "1.25rem" },
    },
  },
  plugins: [],
};
