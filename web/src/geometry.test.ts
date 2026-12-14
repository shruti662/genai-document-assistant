import { describe, expect, it } from "vitest";
import { scrollTarget, splitCitations, splitSourceIds, toPixels } from "./geometry";

describe("toPixels", () => {
  it("scales PDF points to the rendered width", () => {
    const px = toPixels({ x0: 100, top: 50, x1: 200, bottom: 60 }, 600, 900, 0);
    expect(px).toEqual({ left: 150, top: 75, width: 150, height: 15 });
  });
});

describe("scrollTarget", () => {
  it("scrolls to the highest box, minus a margin", () => {
    const boxes = [
      { x0: 0, top: 400, x1: 10, bottom: 410 },
      { x0: 0, top: 300, x1: 10, bottom: 310 },
    ];
    expect(scrollTarget(boxes, 600, 600, 50)).toBe(250);
    expect(scrollTarget([], 600, 600)).toBe(0);
  });
});

describe("splitCitations", () => {
  it("separates [n] markers from text", () => {
    expect(splitCitations("Yes [1], in the EU [2][3].")).toEqual(["Yes ", 1, ", in the EU ", 2, 3, "."]);
    expect(splitCitations("No citations")).toEqual(["No citations"]);
  });
});

describe("splitSourceIds", () => {
  it("separates [S1] markers from text", () => {
    expect(splitSourceIds("20 days [S1][S12].")).toEqual([{ text: "20 days " }, { id: "S1" }, { id: "S12" }, { text: "." }]);
    expect(splitSourceIds("Plain [1]")).toEqual([{ text: "Plain [1]" }]);
  });
});
