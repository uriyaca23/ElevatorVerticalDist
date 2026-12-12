// Reading a whole Supabase table page by page (a response holds at most
// `max_rows` rows, 1000 by default). Pure: no client import, so it is unit-tested.

/** Rows asked for per request (Supabase's default `max_rows`; a lower server cap is handled). */
export const PAGE_ROWS = 1000;

type Page = PromiseLike<{ data: unknown; error: { message: string } | null; count?: number | null }>;

/**
 * Every row of a query, page by page. `page(from, to)` builds the query,
 * ordered on a unique key, with `.range(from, to)` applied; asking it for
 * `{ count: "exact" }` saves the last request. Each page starts where the rows
 * actually returned end, so a server capping responses below PAGE_ROWS loses
 * nothing: reading stops on an empty page, once `count` rows are in, or on a
 * page shorter than the longest one returned so far. Throws on the first error.
 */
export async function selectAll<T>(page: (from: number, to: number) => Page): Promise<T[]> {
  const rows: T[] = [];
  let longest = 0;
  for (;;) {
    const { data, error, count } = await page(rows.length, rows.length + PAGE_ROWS - 1);
    if (error) throw new Error(error.message);
    const got = (data ?? []) as T[];
    rows.push(...got);
    if (!got.length || (count != null && rows.length >= count) || got.length < longest) return rows;
    longest = Math.max(longest, got.length);
  }
}
