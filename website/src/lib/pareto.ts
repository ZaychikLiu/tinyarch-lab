/** Minimize x and maximize y. Equal coordinates remain on the frontier. */
export function paretoFrontier<T>(rows: T[], x: (row: T) => number, y: (row: T) => number): T[] {
  const finite = rows.filter(row => Number.isFinite(x(row)) && Number.isFinite(y(row)));
  return finite.filter(a => !finite.some(b => x(b) <= x(a) && y(b) >= y(a) && (x(b) < x(a) || y(b) > y(a))))
    .sort((a, b) => x(a) - x(b));
}
