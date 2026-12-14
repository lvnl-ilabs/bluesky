"""Makes fix-lvnl.dat: BlueSky's fix.dat (2013) brought up to date with LVNL's points from the iCAS map :)

For every point in the map:
- in BlueSky (fix.dat or nav.dat) at the same spot: kept as it is
- in fix.dat under the same name but somewhere else nearby (moved since 2013): the map's position is used
- not in BlueSky: added as a fix

Run:
    python merge_lvnl_points.py [path to acc_pnts_names.geojson] [output file]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
MAP = HERE / 'acc_pnts_names.geojson'
SAME = 0.05  # [deg] same name this close is the same point
NEARBY = (1.0, 1.5)  # [deg lat, lon] same name this close but further than SAME has moved


def read_map(path):
    points = {}
    for feature in json.loads(path.read_text(encoding='utf8'))['features']:
        name = feature['properties'].get('text', '').strip()
        if feature['geometry']['type'] == 'Point' and name and name not in points:
            lon, lat = feature['geometry']['coordinates'][:2]
            points[name] = (lat, lon)
    return points


def read_navaids(path):
    navaids = {}
    for line in path.read_text(encoding='latin-1').splitlines():
        fields = line.split()
        try:
            navaids.setdefault(fields[7], []).append((float(fields[1]), float(fields[2])))
        except (ValueError, IndexError):
            pass
    return navaids
    

def fix_line(lat, lon, name):
    return f' {lat:09.6f} {lon:011.6f} {name}' if lon < 0 else f' {lat:09.6f}  {lon:010.6f} {name}'


def main():
    map_path = Path(sys.argv[1]) if len(sys.argv) > 1 else MAP
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / 'fix-lvnl.dat'
    points = read_map(map_path)
    navaids = read_navaids(HERE / 'nav.dat')
    lines = (HERE / 'fix.dat').read_text(encoding='latin-1').splitlines()[:-1]  # without the closing 99

    fixes = {}
    for k, line in enumerate(lines):
        fields = line.split()
        try:
            fixes.setdefault(fields[2], []).append((float(fields[0]), float(fields[1]), k))
        except (ValueError, IndexError):
            pass

    same, moved, added = [], [], []
    lines.append('# LVNL points from the iCAS map, added by merge_lvnl_points.py')
    for name, (lat, lon) in sorted(points.items()):
        spots = [(a, b) for a, b, _ in fixes.get(name, [])] + navaids.get(name, [])
        if any(abs(a - lat) < SAME and abs(b - lon) < SAME for a, b in spots):
            same.append(name)
            continue
        nearby = [k for a, b, k in fixes.get(name, []) if abs(a - lat) < NEARBY[0] and abs(b - lon) < NEARBY[1]]
        if nearby:
            for k in nearby:
                lines[k] = fix_line(lat, lon, name)
            moved.append(name)
        else:
            lines.append(fix_line(lat, lon, name))
            added.append(name)

    lines.append('99')
    out_path.write_text('\r\n'.join(lines) + '\r\n', encoding='latin-1')

    print(f'map points: {len(points)}')
    print(f'already in BlueSky at the same spot: {len(same)}')
    print(f'moved, position taken from the map: {len(moved)}: {" ".join(moved)}')
    print(f'added: {len(added)}: {" ".join(added)}')
    print(f'written: {out_path}')


if __name__ == '__main__':
    main()
