import coreWebVitals from "eslint-config-next/core-web-vitals";
import typescript from "eslint-config-next/typescript";

const config = [
  { ignores: [".next/**", "next-env.d.ts", "playwright-report/**", "test-results/**"] },
  ...coreWebVitals,
  ...typescript,
  {
    rules: {
      // Flags every effect that sets a loading flag or reads localStorage or the URL after hydration,
      // which is how this page loads its data without a mismatch between server and browser HTML.
      "react-hooks/set-state-in-effect": "off",
    },
  },
];

export default config;
