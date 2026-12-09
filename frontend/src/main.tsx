import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { startEarlyOverviewFetch } from "./earlyOverview";
import App from "./App";
import { ErrorBoundary } from "./components/ErrorBoundary";
import "./styles.css";

startEarlyOverviewFetch();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
  </StrictMode>
);
