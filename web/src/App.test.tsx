import { fireEvent, render, screen } from "@testing-library/react";
import App from "./App";
import report from "../public/data/report.json";

afterEach(() => vi.restoreAllMocks());

describe("console", () => {
  it("loads, then shows hours, rounds, credit, cases, levers and claims", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify(report)));
    render(<App />);
    expect(screen.getByRole("status")).toBeTruthy();
    expect(await screen.findByRole("group", { name: "Measure" })).toBeTruthy();
    expect(screen.getByText("Who got it wrong")).toBeTruthy();
    expect(screen.getByText("What each piece is worth")).toBeTruthy();
    const b = screen.getByRole("button", { name: "Right on the new style" });
    fireEvent.click(b);
    expect(b.getAttribute("aria-pressed")).toBe("true");
  });

  it("says what to do when results are missing", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("x", { status: 404 }));
    render(<App />);
    expect((await screen.findByRole("alert")).textContent).toMatch(/returned 404/);
  });
});
