import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { settleAllDecoded, type DecodedImage } from "./imageDecode";

class FakeImageBitmap {
  readonly width = 64;
  readonly height = 64;
  closed = false;

  close(): void {
    this.closed = true;
  }
}

describe("settleAllDecoded", () => {
  beforeEach(() => {
    vi.stubGlobal("ImageBitmap", FakeImageBitmap);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("returns all decoded entries in order when every sibling succeeds", async () => {
    const bmp1 = new FakeImageBitmap();
    const bmp2 = new FakeImageBitmap();
    const controller = new AbortController();

    const result = await settleAllDecoded(
      [
        Promise.resolve({ id: "a", decoded: bmp1 as unknown as DecodedImage }),
        Promise.resolve({ id: "b", decoded: bmp2 as unknown as DecodedImage }),
      ],
      (entry) => entry.decoded,
      controller.signal,
    );

    expect(result?.map((entry) => entry.id)).toEqual(["a", "b"]);
    expect(bmp1.closed).toBe(false);
    expect(bmp2.closed).toBe(false);
  });

  it("closes already-decoded sibling ImageBitmaps and rethrows when one task rejects", async () => {
    const bmp1 = new FakeImageBitmap();
    const bmp3 = new FakeImageBitmap();
    const controller = new AbortController();
    const boom = new Error("decode failed");

    await expect(
      settleAllDecoded(
        [
          Promise.resolve({ id: "a", decoded: bmp1 as unknown as DecodedImage }),
          Promise.reject(boom),
          Promise.resolve({ id: "c", decoded: bmp3 as unknown as DecodedImage }),
        ],
        (entry) => entry.decoded,
        controller.signal,
      ),
    ).rejects.toBe(boom);

    expect(bmp1.closed).toBe(true);
    expect(bmp3.closed).toBe(true);
  });

  it("closes fulfilled ImageBitmaps and returns null when aborted even if a sibling also rejected", async () => {
    const bmp1 = new FakeImageBitmap();
    const controller = new AbortController();
    controller.abort();

    const result = await settleAllDecoded(
      [
        Promise.resolve(bmp1 as unknown as DecodedImage),
        Promise.reject(new Error("late failure")),
      ],
      (img) => img,
      controller.signal,
    );

    expect(result).toBeNull();
    expect(bmp1.closed).toBe(true);
  });
});
