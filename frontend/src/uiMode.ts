export type UiMode = "simple" | "pro";

/**
 * `simpleMode`: switched off for now, so everyone gets PRO and the toggles are hidden. Set to `true` to bring it back.
 * An object rather than a constant: tests of the Simple shell flip it without mocking the module.
 */
export const UI_FEATURES = { simpleMode: false };

export const UI_MODE_STORAGE_KEY = "hl_desk_ui_mode";

/** PRO by default; a saved Simple choice counts only while Simple mode is available. */
export function detectInitialUiMode(): UiMode {
  if (!UI_FEATURES.simpleMode) return "pro";
  try {
    if (window.localStorage.getItem(UI_MODE_STORAGE_KEY) === "simple") return "simple";
  } catch {
    // Storage is blocked: keep the default.
  }
  return "pro";
}
