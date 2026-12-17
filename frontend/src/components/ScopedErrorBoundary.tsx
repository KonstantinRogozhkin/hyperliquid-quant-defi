import { Component, type ErrorInfo, type ReactNode } from "react";
import { detectInitialLang, type Lang } from "../i18n";
import { isChunkLoadError, pageReload, tryChunkReload } from "../chunkReload";

type Scope = "root" | "section" | "modal";

const STRINGS: Record<
  Lang,
  {
    title: Record<Scope, string>;
    retry: string;
    home: string;
    close: string;
    chunkTitle: string;
    chunkBody: string;
    reload: string;
  }
> = {
  en: {
    title: {
      root: "Dashboard render error",
      section: "This section failed to render",
      modal: "This window failed to render",
    },
    retry: "Retry",
    home: "Back to Home",
    close: "Close",
    chunkTitle: "A new version of the desk is available",
    chunkBody: "Part of the page could not be loaded, most likely because the desk was just updated. Reload to continue.",
    reload: "Reload",
  },
  ru: {
    title: {
      root: "Ошибка отрисовки дашборда",
      section: "Не удалось отобразить раздел",
      modal: "Не удалось отобразить окно",
    },
    retry: "Повторить",
    home: "На главную",
    close: "Закрыть",
    chunkTitle: "Доступна новая версия дашборда",
    chunkBody: "Часть страницы не загрузилась — скорее всего, дашборд только что обновили. Перезагрузите страницу.",
    reload: "Перезагрузить",
  },
};

interface Props {
  children: ReactNode;
  /** `root` (default) guards the whole app; `section` one workspace; `modal` one dialog. */
  scope?: Scope;
  /** Active language. Defaults to the persisted choice (the root guard sits outside LangProvider). */
  lang?: Lang;
  /** Any change (e.g. the route) clears a caught error, so navigating away recovers the section. */
  resetKeys?: readonly unknown[];
  /** Section fallback: "Back to Home". */
  onHome?: () => void;
  /** Modal fallback: "Close". */
  onClose?: () => void;
}

interface State {
  error: Error | null;
  chunk: boolean;
}

function sameKeys(a: readonly unknown[] | undefined, b: readonly unknown[] | undefined): boolean {
  if (a === b) return true;
  if (!a || !b || a.length !== b.length) return false;
  return a.every((v, i) => Object.is(v, b[i]));
}

/**
 * Render guard. The root instance wraps the app in `main.tsx`; `App` puts scoped ones around the lazy workspace
 * area and each lazy modal so one crash or one missing chunk does not blank the navigation and the topbar.
 */
export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null, chunk: false };

  static getDerivedStateFromError(error: Error): State {
    return { error, chunk: isChunkLoadError(error) };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("UI render error", error, info.componentStack);
    if (isChunkLoadError(error)) tryChunkReload();
  }

  componentDidUpdate(prev: Props) {
    if (this.state.error && !sameKeys(prev.resetKeys, this.props.resetKeys)) {
      this.setState({ error: null, chunk: false });
    }
  }

  private reset = () => this.setState({ error: null, chunk: false });

  render() {
    const { error, chunk } = this.state;
    if (!error) return this.props.children;
    const scope = this.props.scope ?? "root";
    const s = STRINGS[this.props.lang ?? detectInitialLang()];
    const boxStyle = scope === "root" ? { padding: 24 } : undefined;
    const className = scope === "root" ? undefined : "card";

    if (chunk) {
      // React.lazy caches the failed import, so only a page reload can fetch the new chunk.
      return (
        <div role="alert" className={className} style={boxStyle} data-testid="chunk-reload">
          <h2>{s.chunkTitle}</h2>
          <p className="muted">{s.chunkBody}</p>
          <button type="button" className="btn btn-sm" onClick={() => pageReload.reload()}>
            {s.reload}
          </button>
        </div>
      );
    }

    return (
      <div role="alert" className={className} style={boxStyle}>
        <h2>{s.title[scope]}</h2>
        <pre>{error.message}</pre>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button type="button" className="btn btn-sm" onClick={this.reset}>
            {s.retry}
          </button>
          {scope === "section" && this.props.onHome && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                this.reset();
                this.props.onHome?.();
              }}
            >
              {s.home}
            </button>
          )}
          {scope === "modal" && this.props.onClose && (
            <button type="button" className="btn btn-sm" onClick={() => this.props.onClose?.()}>
              {s.close}
            </button>
          )}
        </div>
      </div>
    );
  }
}
