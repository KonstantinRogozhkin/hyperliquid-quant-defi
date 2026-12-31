import { useEffect, useState } from "react";

/** A flag that turns itself off after `ms`, such as "copied". Its timer does not outlive the component. */
export function useFlash(ms: number): [boolean, (on: boolean) => void] {
  const [on, setOn] = useState(false);
  useEffect(() => {
    if (!on) return undefined;
    const timer = window.setTimeout(() => setOn(false), ms);
    return () => window.clearTimeout(timer);
  }, [on, ms]);
  return [on, setOn];
}
