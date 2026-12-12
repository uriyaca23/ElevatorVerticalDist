/**
 * The body of a response as JSON, whether it arrives as plain JSON or gzipped.
 *
 * The sensors route gzips its payload itself (it is above Vercel's 4.5 MB
 * function response limit) and sends it as an opaque binary body. It does not
 * rely on `Content-Encoding`: a CDN that compresses again, or drops the
 * header, would leave the browser holding raw gzip ("Unexpected token '\x1f'"
 * from `response.json()`). The gzip magic bytes say what it is.
 */
export async function readJson(r: Response): Promise<unknown> {
  const buf = new Uint8Array(await r.arrayBuffer());
  const gzipped = buf.length > 2 && buf[0] === 0x1f && buf[1] === 0x8b;
  const text = gzipped
    ? await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).text()
    : new TextDecoder().decode(buf);
  return JSON.parse(text);
}
