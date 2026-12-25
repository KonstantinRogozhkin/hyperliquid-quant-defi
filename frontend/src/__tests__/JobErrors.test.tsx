import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { JobErrors } from "../components/JobErrors";
import { SystemWorkspace } from "../components/SystemWorkspace";
import { LangProvider } from "../i18n";
import type { OverviewPayload, WorkerJobStatus } from "../types";

const combiner = {
  name: "xs_meta_combiner",
  state: "ok",
  enabled: true,
  last_error: null,
  runs_ok: 5,
  runs_failed: 0,
  partial_runs: {
    "exit-only xs_funding_shock_paper": {
      state: "failed",
      last_error: "HTTP 502",
      last_finished_at_utc: "2026-12-25 09:45:40 UTC",
    },
    "exit-only xs_funding_vr_paper": { state: "ok", last_error: null },
  },
} as unknown as WorkerJobStatus;

describe("JobErrors", () => {
  it("names the part whose off-schedule run failed although the job itself is ok", () => {
    const { container } = render(
      <LangProvider>
        <JobErrors job={combiner} />
      </LangProvider>,
    );
    // The entry stays until the next extra run of the same part, so the time says how old the failure is.
    expect(container).toHaveTextContent("2026-12-25 09:45:40 UTC: exit-only xs_funding_shock_paper · HTTP 502");
    expect(container).not.toHaveTextContent("xs_funding_vr_paper");
  });

  it("is shown in the job table of the system page", () => {
    const data = { worker_status: { jobs: [combiner] } } as unknown as OverviewPayload;
    render(
      <LangProvider>
        <SystemWorkspace data={data} feBuild={null} refreshSec={60} onRefreshSecChange={() => {}} onManualRefresh={() => {}} />
      </LangProvider>,
    );
    expect(screen.getByTestId("system-workspace")).toHaveTextContent("exit-only xs_funding_shock_paper · HTTP 502");
  });
});
