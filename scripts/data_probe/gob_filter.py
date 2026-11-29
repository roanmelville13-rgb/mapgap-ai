"""Stream a Google Open Buildings v3 level-6 CSV.gz from stdin; keep rows whose centroid is in a bbox."""
import sys, csv, gzip, io
minx, miny, maxx, maxy = map(float, sys.argv[1:5])
out = csv.writer(open(sys.argv[5], "w", newline=""))
out.writerow(["latitude","longitude","area_in_meters","confidence","geometry","full_plus_code"])
n = k = 0
for row in csv.reader(io.TextIOWrapper(gzip.GzipFile(fileobj=sys.stdin.buffer), encoding="utf-8")):
    n += 1
    lat, lon = float(row[0]), float(row[1])
    if miny <= lat <= maxy and minx <= lon <= maxx:
        out.writerow(row); k += 1
print(f"rows scanned={n} kept={k}", file=sys.stderr)
